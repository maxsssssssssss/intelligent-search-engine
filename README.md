# Intelligent Search Engine

Agentic-RAG Intelligent Search Engine scaffold.

Phase 1 includes:

- FastAPI backend
- `/health`, `/search`, and `/upload` endpoints
- Mock router and mock agent responses
- Pydantic schemas
- Streamlit frontend skeleton
- Basic pytest tests

Later phases will add Local RAG, ChromaDB, external APIs, async agents, caching, tracing, and evaluation.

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

## Run Frontend

```bash
python -m streamlit run frontend/app.py
```

The frontend will be available at `http://localhost:8501`.

## Test

```bash
python -m pytest
```
