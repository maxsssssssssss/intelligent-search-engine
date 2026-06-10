# Project: Intelligent Search Engine

## Goal
Rebuild an Agentic-RAG intelligent search engine that routes user queries to local documents, web search, weather, finance, maps, navigation, and image search agents, then synthesizes a final answer with sources.

## MVP
Phase 1 focuses on:
- FastAPI backend
- Streamlit frontend
- /health, /search, /upload endpoints
- mock router and mock agents
- Pydantic schemas
- basic tests

## Later Phases
- Local RAG with PDF/TXT/Markdown parsing
- ChromaDB vector store
- all-MiniLM-L6-v2 embeddings
- top-20 retrieval + CrossEncoder reranking top-5
- router confidence and fallback
- async parallel agent execution
- cache layer
- trace logging
- evaluation scripts