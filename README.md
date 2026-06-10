# Intelligent Search Engine

Agentic-RAG Intelligent Search Engine scaffold.

Phase 2 includes:

- FastAPI backend
- `/health`, `/search`, and `/upload` endpoints
- Local RAG indexing and retrieval for PDF, TXT, and Markdown uploads
- Mock responses for non-RAG agents
- Pydantic schemas
- Streamlit frontend
- Basic pytest tests

Phase 2 only covers Local RAG. Later phases will add web search, weather, finance, maps, navigation, image search, cache, async execution, tracing, and evaluation.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run Backend

```bash
python -m uvicorn backend.main:app --reload
```

The API will be available at `http://localhost:8000`.

Uploaded files are stored under `data/uploads/`. The ChromaDB vector store is stored under `data/chroma/chromadb/`.

## Run Frontend

```bash
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

The frontend will be available at `http://localhost:8501`.

## Try Local RAG

1. Start the backend and frontend.
2. Open `http://127.0.0.1:8501`.
3. Upload a small `.txt`, `.md`, or `.pdf` file from the sidebar.
4. Wait for the upload/indexing success message and JSON response.
5. Ask a question about the uploaded document in the search box.

The search response shows the answer, sources, used agents, latency, retrieved chunks, and raw JSON.

## Test

```bash
python -m pytest --basetemp=.pytest_tmp
```
