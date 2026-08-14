# MED-500 RAG SYSTEM

A local rag system that:
1. built on AE FUNAI 500 level medical courses (Obstetric & Gynaecology, Paediatrics)
2. answers students queries with local context(medical slides) since the llm was not exactly trained on the data
3. grounds the llm output enhancing its consistency and conciseness without hallucinations

## What this version does:

- processes and prepares the local documents
- extracts text from `pptx`, `pdf`, `docx` files
- chunking the texts from the files
- contextualize the chunk by situating it in the document using contextualized retrieval
- use a hybrid retrieval system for search to improve quality of retrieval
- use reciprocal rank fusion to rank the results of the retrieval, outputing the top n_results
- llm uses the top n_results to make a grounded anwsers to the users queries
- hybrid retrieval (
    semantic search (chromadb)
    keyword search (bm25)
)

## Work Flow

- ingests files and stores in knowledge base. it serves as context
- grounding the llm answers on the retrieved context
- answers queries both on local knowledge base(lecture slide, notes) and general medical knowledge
- the general medical knowledge is based on data the llm is trained on

## Setup

1. create and install virtual environment
2. install uv package manager :
`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

3. copy `env.example` to `.env` to fill in your api keys
4. run on powershell:
```uv run ingest_pipeline.py /path/to/knowledge_base_folder``` to ingest and store files in vectorbase
```uv run ingest_pipeline.py --query "your question" ``` to run and view retrieved top 5 contexts
``` uv run rag_answer.py "your question" ``` to generate grounded llm answers

## Environment variable

- `OPENAI_API_KEY`
- model: `gpt-4o-mini`

## Data Source

- Alex Ekwueme Federal University Ndufu Alike, Ikwo, Ebonyi State Nigera. (AEFUNAI)
- AEFUNAI medical lecture slides