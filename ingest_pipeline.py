import os
import sys
import uuid
#import pymupdf as fitz   #PyMUPDF
import docx
import json 
from pptx import Presentation
import chromadb
import pickle
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY")
)

BM25_INDEX_PATH = "bm25_index.pkl"
CHROMA_DIR = "C:/Users/kelvi/dev/projects/Med-500/data/chroma_db"
COLLECTION_NAME = "med_500_database"
STATE_FILE = "./ingest_state.json"       # tracks which source files are fully committed
CHUNKS_LOG = "./all_chunks.jsonl"        # append-only log of every committed chunk, used to rebuild BM25


# ============================================================
# EXTRACTION
# ============================================================

def extract_pdf(path):
    import pdfplumber
    pages = []
    with pdfplumber.open(path) as doc:
        for i, page in enumerate(doc.pages):
            text = page.extract_text()
            if text:
                pages.append({"text": text.strip(), "page": i + 1})
    return pages

def extract_docx(path):
    d = docx.Document(path)
    full_text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
    # treating the docx document as a whole page since docx has no page concept
    return [{"text": full_text, "page": None}]

def extract_pptx(path):
    pps = Presentation(path)
    slides = []
    for i, slide in enumerate(pps.slides):
        texts = []
        for shape in slide.shapes:    
            if shape.has_text_frame:      # to extract normal slide text
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        texts.append(text)
                        
            # extracting tables from slide
            if shape.has_table:
                for row in shape.table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells)
                    if row_text.strip(" | "):
                        texts.append(row_text)
                        
        # including speaker notes that are important in medical insights
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                texts.append(notes)
                
        slide_texts = "\n".join(texts)
        if slide_texts.strip():
            slides.append({"text": slide_texts, "page": i + 1})      
    return slides 

def extract_file(path):
    if path.lower().endswith(".pdf"):
        return extract_pdf(path)
    elif path.lower().endswith(".docx"):
        return extract_docx(path)
    elif path.lower().endswith(".pptx"):
        return extract_pptx(path)
    else:
        return []
    
# ==========================================================================
# CHUNKING
# ==========================================================================
def chunk_text(text, chunk_size=600, overlap=100):
    """Simple word based chunking"""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
        
    return chunks


# ============================================================================
# CONTEXTUAL RETRIEVAL
# ============================================================================
CONTEXT_PROMPT = """Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>
 
Give a short succinct context (1-3 sentences) to situate this chunk within the overall
document for the purposes of improving search retrieval of the chunk. Mention the document
type, the clinical topic/section it belongs to, and any patient population or qualifier that
applies. Answer only with the succinct context, nothing else."""

def contextualize_chunk(full_doc_text, chunk):
    """
    Calls the LLM once per chunk, sequentially, using the OpenAI-compatible client
    (works for DeepSeek's API since it mirrors OpenAI's chat completions format).
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=200,
        temperature=0.3,
        messages=[
            {
                "role": "user",
                "content": f"<document>\n{full_doc_text}\n</document>\n\n{CONTEXT_PROMPT.format(chunk=chunk)}",
            }
        ],
    )
    context = response.choices[0].message.content.strip()
    return f"{context}\n\n{chunk}"


# ===================================================================================
# RESILIENCE
# ===================================================================================

def load_state():
    """Returns the set of filenames that have already been fully processed and committed."""
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return set(json.load(f))
    return set()
 
 
def mark_file_done(filename, completed_set):
    completed_set.add(filename)
    with open(STATE_FILE, "w") as f:
        json.dump(sorted(completed_set), f)
 
 
def append_chunks_to_log(ids, documents, metadatas):
    with open(CHUNKS_LOG, "a", encoding="utf-8") as f:
        for id_, doc, meta in zip(ids, documents, metadatas):
            f.write(json.dumps({"id": id_, "document": doc, "metadata": meta}) + "\n")
 
 
def load_all_chunks_from_log():
    """Rebuilds the full ids/documents/metadatas lists from every committed chunk, across all runs."""
    ids, documents, metadatas = [], [], []
    if not os.path.exists(CHUNKS_LOG):
        return ids, documents, metadatas
    with open(CHUNKS_LOG, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ids.append(row["id"])
            documents.append(row["document"])
            metadatas.append(row["metadata"])
    return ids, documents, metadatas



# ===================================================================================
# BUILDING DOCUMENTS AND METADATA
# ===================================================================================
def process_folder(folder_path):
    completed = load_state()
    all_files = os.listdir(folder_path)
    print(f"Found {len(all_files)} items in folder: {all_files}")
    if completed:
        print(f"Already completed in a previous run, will skip: {sorted(completed)}")
        
    # specialty tag is derived from the folder name itself, e.g. ".../pediatrics" -> "pediatrics"
    specialty = os.path.basename(os.path.normpath(folder_path)).lower()
    print(f"Tagging all chunks from this run with specialty='{specialty}'")
 
    for filename in all_files:
        filepath = os.path.join(folder_path, filename)
        if not os.path.isfile(filepath):
            continue
 
        if filename in completed:
            print(f"  [SKIPPED - already processed] {filename}")
            continue
 
        pages = extract_file(filepath)
        if not pages:
            print(f"  [SKIPPED] {filename} -> no extractable text found (unsupported extension or empty/scanned file)")
            continue
 
        # full doc text used as reference context for the contextualization calls
        full_doc_text = "\n\n".join(p["text"] for p in pages)
 
        print(f"Processing {filename} ({len(pages)} pages/slides)...")
 
        file_ids, file_documents, file_metadatas = [], [], []
        for page_data in pages:
            chunks = chunk_text(page_data["text"])
            for chunk in chunks:
                contextualized = contextualize_chunk(full_doc_text, chunk)
                file_ids.append(str(uuid.uuid4()))
                file_documents.append(contextualized)
                file_metadatas.append({
                    "source": filename,
                    "page": page_data["page"] if page_data["page"] else "N/A",
                })
 
        # Commit this file's chunks right away so a crash on the NEXT file doesn't lose this work
        load_into_chroma(file_ids, file_documents, file_metadatas)
        append_chunks_to_log(file_ids, file_documents, file_metadatas)
        mark_file_done(filename, completed)
        print(f"  [DONE] {filename} -> {len(file_ids)} chunks committed")
 
    # Rebuild BM25 over everything committed so far (this run + any prior runs)
    ids, documents, metadatas = load_all_chunks_from_log()
    if documents:
        build_bm25_index(ids, documents, metadatas)
 
    return ids, documents, metadatas
            
            
# =======================================================================
# BUILDING VECTORSTORE WITH CHROMA DB AND BM25 INDEX FOR WORD SEARCH
# =======================================================================

def load_into_chroma(ids, documents, metadatas):
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i:i + batch_size],
            documents=documents[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
        )
    print(f"Loaded {len(ids)} chunks in chroma collection '{COLLECTION_NAME}'")
    return collection

def build_bm25_index(ids, documents, metadatas):
    tokenized = [doc.lower().split() for doc in documents]
    bm25 = BM25Okapi(tokenized)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump({
            "bm25": bm25,
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
        }, f)
        
    print(f"Built BM25 index over {len(ids)} chunks")
    
    
# ===============================================================================
# HYBRID RETRIEVAL
# ===============================================================================

def hybrid_query(query, n_results=5, k=60, specialty=None, min_score=None):
    """
    Runs vector search (Chroma) and keyword search (BM25) separately, then merges
    rankings via reciprocal rank fusion: score = sum(1 / (k + rank)) across both lists.
    Adds specialty and min-score to improve retrieval quality.
    """
    
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    
    chroma_where = {"specialty": specialty} if specialty else None
    vector_results = collection.query(query_texts=[query], n_results=20, where=chroma_where)
    vector_ids = vector_results["ids"][0]
    vector_docs = vector_results["documents"][0]
    vector_metas = vector_results["metadatas"][0]
    vector_distances = vector_results["distances"][0]  #lower = more similar (cosine similarity)
    
    with open(BM25_INDEX_PATH, "rb") as f:
        bm25_data = pickle.load(f)
    bm25, all_ids, all_documents, all_metadatas = (
        bm25_data["bm25"], bm25_data["ids"], bm25_data["documents"], bm25_data["metadatas"]
    )
    scores = bm25.get_scores(query.lower().split())
    bm25_candidates = range(len(scores))
    if specialty:                 # filtering first
        bm25_candidates = [
            i for i in bm25_candidates
            if all_metadatas[i].get("specialty") == specialty
        ]
        
    bm25_ranked_idx = sorted(
        bm25_candidates,
        key=lambda i: scores[i],
        reverse=True
    )[:20]
    # bm25_ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:20]
    # if specialty:
    #     bm25_ranked_idx = [i for i in bm25_ranked_idx if all_metadatas[i].get("specialty") == specialty]
    # bm25_ranked_idx = bm25_ranked_idx[:20]  
      
    bm25_ids = [all_ids[i] for i in bm25_ranked_idx]
    
    
    # reciprocal rank fusion
    fused_scores = {}
    for rank, doc_id in enumerate(vector_ids):
        fused_scores[doc_id] = fused_scores.get(doc_id, 0) + 1 / (k + rank + 1)
    for rank, doc_id in enumerate(bm25_ids):
        fused_scores[doc_id] = fused_scores.get(doc_id, 0) + 1 / (k + rank + 1)
        
    ranked_ids = sorted(fused_scores.keys(), key=lambda d: fused_scores[d], reverse=True)[:n_results]
    if min_score is not None:
        ranked_ids = [i for i in ranked_ids if fused_scores[i] >= min_score]
    ranked_ids = ranked_ids[:n_results]
    
    id_to_doc = dict(zip(vector_ids, vector_docs))
    id_to_meta = dict(zip(vector_ids, vector_metas))
    id_to_distance = dict(zip(vector_ids, vector_distances))
    id_to_doc.update(dict(zip(all_ids, all_documents)))
    id_to_meta.update(dict(zip(all_ids, all_metadatas)))
    
    results = [
        {
            "id": d, 
            "text": id_to_doc[d], 
            "metadata": id_to_meta[d], 
            "score": fused_scores[d],
            "vector_distance": id_to_distance.get(d), # none if this chunk is only matched via BM25
        } 
        for d in ranked_ids
    ]
    return results


# ================================================================================================================
# MAIN
# ================================================================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:\n  python ingest_pipeline.py /path/to/knowledge_base_folder\n  python ingest_pipeline.py --query \"your question\"")
        sys.exit(1)
 
    if sys.argv[1] == "--query":
        query_text = sys.argv[2]
        specialty_filter = None
        if "--specialty" in sys.argv:
            specialty_filter = sys.argv[sys.argv.index("--specialty") + 1]
        min_score_filter = None
        if "--min-score" in sys.argv:
            min_score_filter = float(sys.argv[sys.argv.index("--min-score") + 1])
        results = hybrid_query(query_text, specialty=specialty_filter, min_score=min_score_filter)
        print("QUERY:", query_text)
        print("SPECIALTY:", specialty_filter)
        print("MIN_SCORE:", min_score_filter)
        print("RESULT_COUNT:", len(results))
        for r in results:
            dist = r["vector_distance"]
            dist_str = f"{dist:.4f}" if dist is not None else "N/A (BM25-only match)"
            print(f"\n--- score={r['score']:.4f} | vector_distance={dist_str} | source={r['metadata']['source']} | page={r['metadata']['page']} | specialty={r['metadata'].get('specialty', 'N/A')} ---")
            print(r["text"][:500])
    else:
        folder = sys.argv[1]
        ids, documents, metadatas = process_folder(folder)
        if not documents:
            print("\nNo chunks were produced — nothing to load. Check the [SKIPPED] lines above:")
            print("  - Is the folder path correct?")
            print("  - Do filenames end in .pdf, .docx, or .pptx (lowercase check happens automatically)?")
            print("  - Are the PDFs scanned images with no text layer? (would need OCR, not covered by this script)")
            sys.exit(1)
        print(f"\nIngestion complete. Total chunks committed across all runs: {len(documents)}")

# python ingest_pipeline.py --query "what is labour care guide"
# python ingest_pipeline.py --query "what is labour care guide"

# C:/Users/kelvi/dev/projects/Med-500/data 
# C:/Users/kelvi/dev/projects/Med-500/data/OG 
# C:/Users/kelvi/dev/projects/Med-500/data/Pedia