# Architecture

## High-level Flow

User Query
→ FastAPI /search
→ Router Agent
→ Selected Agents
→ Data Processing Agent
→ Synthesis Agent
→ Final Answer with Sources

## Core Modules

- FastAPI Backend
- Streamlit Frontend
- Router Agent
- Local RAG Agent
- Web Search Agent
- Weather Agent
- Finance Agent
- Maps Agent
- Navigation Agent
- Image Search Agent
- Data Processing Agent
- Synthesis Agent

## Local RAG Pipeline

Upload Document
→ Parse PDF/TXT/Markdown
→ Clean Text
→ Chunk Text
→ Generate Embeddings
→ Store in ChromaDB
→ Retrieve Top-20
→ CrossEncoder Rerank Top-5
→ Return Evidence Chunks