# Intelligent Search Engine

Agentic-RAG Intelligent Search Engine scaffold.

Phase 4A includes:

- FastAPI backend
- `/health`, `/search`, and `/upload` endpoints
- Local RAG indexing and retrieval for PDF, TXT, and Markdown uploads
- Deterministic Router Agent with confidence, fallback source, and routing reasons
- Web Search Agent for `web_search` routed queries
- Mock responses for non-RAG sources
- Pydantic schemas
- Streamlit frontend
- Basic pytest tests

Phase 4A only adds real web search on top of Local RAG and routing. Later phases will add real weather, finance, maps, navigation, image search, cache, async execution, tracing, and evaluation.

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

## Router Agent

The router is deterministic and rule-based. It returns:

- `selected_sources`
- `confidence`
- `fallback_source`
- `reason`
- `rewritten_query`
- `required_params`

Supported source labels are `local_rag`, `web_search`, `weather`, `finance`, `maps`, `navigation`, `image_search`, and `hybrid`.

Example queries:

- `Summarize my uploaded notes` -> `local_rag`
- `Will it rain tomorrow?` -> `weather`
- `What is Apple's stock price?` -> `finance`
- `Give me driving directions to the airport` -> `navigation`
- `Find a nearby restaurant` -> `maps`
- `Find a photo of the Golden Gate Bridge` -> `image_search`
- `Latest news about electric vehicles` -> `web_search`
- `Latest weather news according to my uploaded notes` -> `hybrid`

Local RAG and Web Search are implemented. Weather, finance, maps, navigation, and image search remain mocked.

## Web Search Agent

The Phase 4A Web Search Agent uses DuckDuckGo search through `duckduckgo-search`. It returns normalized web results with title, snippet, URL, source type, and confidence. Web search answers are deterministic summaries of the top returned snippets; no LLM API calls are used.

Try this query in the frontend:

```text
Search the latest news about AI agents
```

Expected routing: `web_search`. The response should include web result URLs in `sources` and detailed web results in `agent_results`.

Weather, finance, maps, navigation, and image search are still planned for later phases and remain mocked.

## Phase 3.5 Demo Flow

Start the backend:

```bash
python -m uvicorn backend.main:app --reload
```

Start the frontend:

```bash
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`, upload `examples/sample_rag_test.txt`, and wait for the upload/indexing success response in the sidebar.

Sample questions and expected routing:

1. `What does the uploaded document say about the Local RAG pipeline?`
   Expected routing: `local_rag`, because the query asks about an uploaded document and Local RAG.
2. `What agents are included in the system?`
   Expected routing: fallback to `local_rag` plus `web_search` when documents are indexed, because this is a broad low-confidence question.
3. `What does the Router Agent do?`
   Expected routing: fallback to `local_rag` plus `web_search` when documents are indexed, because the uploaded demo file contains the Router Agent description.
4. `What future improvements are planned?`
   Expected routing: fallback to `local_rag` plus `web_search` when documents are indexed, because the uploaded demo file lists future improvements.
5. `What is the weather in New York tomorrow?`
   Expected routing: `weather`, with a mocked later-phase weather response.

## Reset Local Demo Data

Local demo data is stored under `data/`, which is ignored by git. This directory contains uploaded demo files and ChromaDB vector data. If old uploads or duplicate sources appear in answers or retrieved chunks after uploading the same file multiple times, reset the local demo state:

```powershell
Remove-Item -Recurse -Force data
New-Item -ItemType Directory -Force data\uploads
New-Item -ItemType Directory -Force data\chroma
```

After resetting, restart the backend and upload `examples/sample_rag_test.txt` again.

## Test

```bash
python -m pytest --basetemp=.pytest_tmp
```
