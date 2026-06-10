# Task Breakdown

## Phase 1: Project Scaffold

Goal: make the project runnable.

Tasks:
- Create FastAPI backend
- Add /health, /search, /upload endpoints
- Add mock router and mock agents
- Add Pydantic schemas
- Add Streamlit frontend skeleton
- Add requirements.txt
- Add .env.example
- Add README.md
- Add basic pytest tests

Do not implement Local RAG or external APIs in Phase 1.

## Phase 2: Local RAG

Tasks:
- Add PDF/TXT/Markdown loader
- Add chunking
- Add embeddings
- Add ChromaDB vector store
- Add top-20 retrieval
- Add CrossEncoder reranking top-5
- Return sources

## Phase 3: Router

Tasks:
- Add rule-based router
- Add LLM fallback
- Add confidence score
- Add fallback source

## Phase 4: Agent Layer

Tasks:
- Web Search Agent
- Weather Agent
- Finance Agent
- Maps Agent
- Navigation Agent
- Image Search Agent

## Phase 5: Engineering Improvements

Tasks:
- Async parallel execution
- Timeout handling
- Partial results
- Cache layer
- Trace logging
- Evaluation scripts