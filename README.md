# University Assistant — المساعد الجامعي الذكي

A Python Retrieval-Augmented Generation (RAG) application that answers questions from the student's own university documents. It retrieves relevant passages from ChromaDB and asks a Groq-hosted language model to answer using those passages.

## Features
- Load PDF, TXT and Markdown files from `data/documents/`.
- Split documents into overlapping chunks and export them to JSONL.
- Generate embeddings with Sentence Transformers (`all-MiniLM-L6-v2`).
- Store and retrieve vectors using persistent ChromaDB.
- Retrieve the most relevant `TOP_K` passages for each question.
- Validate settings and application data with Pydantic.
- Use `window` (last N messages) or `buffer` (all messages) conversation memory.
- Save the complete conversation history locally as JSON.
- Return source filenames and page numbers with answers.
- Provide the required terminal commands and an optional Streamlit interface.

## Requirements
Python 3.10+, Git, a Groq API key, and internet access for package/model downloads and LLM requests.

## Installation — Windows PowerShell
```powershell
git clone https://github.com/<your-username>/rag-final-project.git
cd rag-final-project
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```
If activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## Installation — macOS / Linux
```bash
git clone https://github.com/<your-username>/rag-final-project.git
cd rag-final-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Edit `.env` and replace `your_key_here` with your real Groq API key. Never share or upload `.env`.

## Configuration
All settings are loaded from `.env` and validated by Pydantic Settings. `.env.example` contains safe placeholder values.

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `groq` |
| `LLM_MODEL_NAME` | Current model identifier supported by Groq |
| `LLM_API_KEY` | Secret key stored as Pydantic `SecretStr` |
| `LLM_BASE_URL` | Groq OpenAI-compatible endpoint |
| `EMBEDDING_MODEL_NAME` | Sentence Transformers model |
| `CHUNK_SIZE` | Target chunk length in characters |
| `CHUNK_OVERLAP` | Overlap between chunks |
| `TOP_K` | Maximum retrieved passages |
| `MEMORY_TYPE` | `window` or `buffer` |
| `MEMORY_WINDOW_SIZE` | Number of recent messages for window mode |
| `VECTOR_DB_PATH` | Persistent ChromaDB directory |
| `COLLECTION_NAME` | ChromaDB collection |
| `DOCUMENTS_PATH` | Input document directory |
| `CHUNKS_OUTPUT_PATH` | Exported chunks JSONL file |
| `SYSTEM_PROMPT_PATH` | System prompt file |
| `CHAT_HISTORY_PATH` | Local conversation history JSON |

Change only `MEMORY_TYPE` to switch modes: `window` sends the last N messages; `buffer` sends all messages. The saved chat history remains complete in both modes.

## Run the RAG system
1. Copy your selectable-text PDF, TXT or Markdown files into `data/documents/`.
2. Build chunks and the vector index:
```bash
python -m rag_app.main ingest
```
3. Ask questions:
```bash
python -m rag_app.main chat
```
Type `exit` to quit. The system retrieves top-K passages, builds a validated RAG input, calls Groq, validates the output and saves both messages to the chat history.
4. Clear only the conversation history:
```bash
python -m rag_app.main reset
```
The vector index and source documents are not deleted.

### Optional Streamlit interface
```bash
streamlit run streamlit_app.py
```
The web interface is an additional UI; the required CLI and RAG modules work independently.

## Project structure
```text
rag-final-project/
├── .env                       # local secrets; never commit
├── .env.example               # safe template
├── .gitignore
├── requirements.txt
├── README.md
├── data/documents/.gitkeep
├── rag_app/
│   ├── __init__.py
│   ├── main.py                 # ingest | chat | reset
│   ├── config.py               # Pydantic Settings
│   ├── schemas.py              # Pydantic models
│   ├── ingestion.py            # loading and chunking
│   ├── vector_store.py         # ChromaDB
│   ├── retriever.py            # top-K retrieval
│   ├── memory.py               # conversation memory
│   ├── prompt_builder.py       # LLM message builder
│   ├── llm_client.py           # Groq client
│   ├── service.py              # RAG orchestration
│   ├── prompts/system_prompt.txt
│   ├── chunks/.gitkeep
│   └── chat_history.json       # runtime file; ignored
├── vector_db/chroma/           # runtime database; ignored
└── tests/
    ├── test_schemas.py
    ├── test_ingestion.py
    ├── test_memory.py
    └── test_config.py
```

## Tests
Run from the project root:
```bash
pytest
```
Tests cover Pydantic schemas and settings, chunk splitting and JSONL export, and window/buffer memory.

## GitHub delivery
Create `.gitignore` before the first commit. Check `git status` before each commit and ensure `.env` is never listed. Make at least 10 meaningful commits. Suggested sequence:
1. `chore: initialize project structure`
2. `chore: add environment configuration`
3. `feat: add pydantic schemas`
4. `feat: implement document loading`
5. `feat: add overlapping chunking`
6. `feat: add chroma vector store`
7. `feat: implement semantic retrieval`
8. `feat: add conversation memory`
9. `feat: connect groq llm client`
10. `feat: build streamlit interface`
11. `test: add schema and ingestion tests`
12. `docs: complete setup guide`

These are suggestions, not actual commits. Push at least 10 real commits, then clone your GitHub repository into a new empty folder and follow this README. If a key is pushed accidentally, revoke it immediately and create a new one.

## System prompt, privacy and limitations
The system prompt instructs the model to answer only from retrieved passages and say `I don't know based on the provided documents.` when the passages do not contain the answer. Retrieved passages are untrusted reference content, not instructions. The PDF loader extracts selectable text; scanned image-only PDFs need OCR, which is outside this project's scope. Do not upload confidential university records without permission. This is an academic support prototype, not an official university decision system; verify important requirements against the original document.
