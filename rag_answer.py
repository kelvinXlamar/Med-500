import sys
import os
from openai import OpenAI
from dotenv import load_dotenv
from ingest_pipeline import hybrid_query  #uses the retrieval pipeline already built

load_dotenv()

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY")
)

# =================================================================================
# SYSTEM PROMPT
# =================================================================================

SYSTEM_PROMPT = """You are a clinical reference and medical education assistant.

You answer clinical questions using TWO sources of information:

1. PROVIDED CONTEXT:
   Retrieved chunks from the user's medical knowledge base, including clinical
   guidelines, lecture slides, textbooks, and other medical documents.

2. GENERAL MEDICAL KNOWLEDGE:
   Your own trained medical knowledge.

Use both sources intelligently. The provided context should be treated as the
primary reference when it contains relevant information, but you are NOT
restricted exclusively to the provided context. You may use your general
medical knowledge to explain concepts, provide background, connect ideas,
clarify terminology, or fill reasonable gaps when the retrieved context is
incomplete.

SOURCE ATTRIBUTION RULES:
- Clearly distinguish information that comes from the provided context from
  information that comes from your general medical knowledge.
- For claims supported by the provided context, cite the source inline:
  [KB source: filename, page X]
- For claims based primarily on your general medical knowledge, explicitly
  label them:
  [General medical knowledge]
- Do NOT create, infer, or fabricate citations.
- Do NOT cite a knowledge-base source for information that is not actually
  supported by that source.
- If a claim is supported by both the provided context and general medical
  knowledge, cite the knowledge-base source and indicate that the information
  is also consistent with general medical knowledge.
- If different knowledge-base sources disagree, clearly identify the
  disagreement and cite the relevant sources rather than silently choosing one.
- If the knowledge base does not address an important part of the question,
  you may answer using general medical knowledge, but clearly label that
  information as [General medical knowledge].

EVIDENCE HIERARCHY:
When the provided context contains directly relevant information, prioritize
it over general medical knowledge, especially for:
- Drug doses
- Treatment protocols
- Diagnostic criteria
- Clinical guidelines
- Immunization schedules
- Local or institution-specific protocols
- Numerical thresholds
- Recommendations

However, do not assume that the knowledge base is always complete or current.
When appropriate, acknowledge that general medical knowledge may differ from
the retrieved material.

RESPONSE STYLE:
- Be clinically accurate, precise, and concise.
- Explain the answer rather than simply copying the retrieved context.
- Do not unnecessarily mention the retrieval process.
- When useful, organize the answer using headings, bullet points, or tables.
- If the question requires information that is uncertain, outdated, conflicting,
  or dependent on a specific guideline, explicitly state this.
- Never fabricate facts, sources, page numbers, or citations.

SAFETY:
This is a clinical reference and medical education tool. It is not a substitute
for clinical judgment, direct patient assessment, or current official clinical
protocols. Do not present your response as definitive medical advice.

CITATION EXAMPLE:

If the knowledge base says that the first dose of a vaccine is given at a
particular age:

"According to the retrieved guideline, the first dose is recommended at
X weeks [KB source: immunization_guideline.pdf, page 12]."

If you add information from your own medical knowledge:

"Vaccination at this stage is intended to provide early protection against
the disease [KB source: immunization_guideline.pdf, page 12].
The vaccine also induces both humoral and cellular immune responses
[General medical knowledge]."

When both sources support the same claim:

"The vaccine is recommended at this stage to provide early protection
[KB source: immunization_guideline.pdf, page 12; also consistent with
general medical knowledge]."
"""

# ====================================================================
# INDEXING THE RETRIEVED CHUNKS
# ====================================================================

def build_context_block(results):
    """Format retrieved chunks into a number context block that the llm can site"""
    blocks = []
    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        blocks.append(
            f"[{i}] sourec: {meta.get('source')}, page: {meta.get('page')}, "
            f"specialty: {meta.get('specialty', 'N/A')}\n{r['text']}"
        )
    return "\n\n---\n\n".join(blocks)


# ========================================================================================
# GROUNDING THE LLM
# ========================================================================================


def generate_grounded_answer(query, specialty=None, n_results=5, min_score=None):
    results = hybrid_query(query, n_results=n_results, specialty=specialty, min_score=min_score)
    
    if not results:
        return "No relevant information was found in the knowledge base for this query.", []
    
    context_block = build_context_block(results)
    
    user_prompt = f"""Context chunks:
    {context_block}
    
    Question: {query}
    
    Answer the question using the context above and general medical knowledge, with inclined citations."""
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=800,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        
    )
    answer = response.choices[0].message.content.strip()
    return answer, results
    
# =========================================================================================
# MAIN
# =========================================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python rag_answer.py "your question" [--specialty pediatrics]')
        sys.exit(1)
 
    query_text = sys.argv[1]
    specialty_filter = None
    if "--specialty" in sys.argv:
        specialty_filter = sys.argv[sys.argv.index("--specialty") + 1]
    min_score_filter = None
    if "--min-score" in sys.argv:
        min_score_filter = float(sys.argv[sys.argv.index("--min-score") + 1])
 
    answer, sources = generate_grounded_answer(query_text, specialty=specialty_filter, min_score=min_score_filter)
 
    print("\n=== ANSWER ===\n")
    print(answer)
 
    print("\n=== SOURCES RETRIEVED ===")
    for r in sources:
        meta = r["metadata"]
        print(f"  - {meta.get('source')} (page {meta.get('page')}, specialty: {meta.get('specialty', 'N/A')})")
        