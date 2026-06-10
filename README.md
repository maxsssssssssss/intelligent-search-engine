# Intelligent Search Engine

Agentic-RAG Intelligent Search Engine scaffold.

Phase 4C includes:

- FastAPI backend
- `/health`, `/search`, and `/upload` endpoints
- Local RAG indexing and retrieval for PDF, TXT, and Markdown uploads
- Deterministic Router Agent with confidence, fallback source, and routing reasons
- Web Search Agent for `web_search` routed queries
- Weather Agent for `weather` routed queries
- Finance Agent for `finance` routed queries
- Maps Agent for `maps` routed queries
- Navigation Agent for `navigation` routed queries
- Mock responses for non-RAG sources
- Pydantic schemas
- Streamlit frontend
- Basic pytest tests

Phase 4C adds maps and navigation agents on top of Local RAG, routing, web search, weather, and finance. Later phases will add image search, cache, async execution, tracing, and evaluation.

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

Local RAG, Web Search, Weather, Finance, Maps, and Navigation are implemented. Image search remains mocked.

## Web Search Agent

The Phase 4A Web Search Agent uses DuckDuckGo search through `duckduckgo-search`. It returns normalized web results with title, snippet, URL, source type, and confidence. Web search answers are deterministic summaries of the top returned snippets; no LLM API calls are used.

Try this query in the frontend:

```text
Search the latest news about AI agents
```

Expected routing: `web_search`. The response should include web result URLs in `sources` and detailed web results in `agent_results`.

Image search is still planned for a later phase and remains mocked.

## Weather Agent

The Phase 4B Weather Agent uses Open-Meteo. Open-Meteo does not require an API key for the basic weather and geocoding calls used here.

Example queries:

- `What is the weather in New York tomorrow?`
- `What is the temperature in Princeton today?`
- `Will it rain in Jersey City tomorrow?`

The agent extracts a simple location and date hint, calls Open-Meteo geocoding and forecast endpoints, and returns normalized weather results in `agent_results`.

## Finance Agent

The Phase 4B Finance Agent uses Alpha Vantage when `ALPHA_VANTAGE_API_KEY` is configured.

Set the key in your local `.env` or shell environment:

```powershell
$env:ALPHA_VANTAGE_API_KEY="your-key-here"
```

Example queries:

- `What is Apple's stock price?`
- `What is Tesla's stock price?`
- `What are Nvidia earnings?`

Supported built-in company mappings include Apple, Tesla, Nvidia, Microsoft, Google/Alphabet, Amazon, and Meta. If `ALPHA_VANTAGE_API_KEY` is missing, the finance agent returns a graceful fallback message instead of crashing.

## Maps Agent

The Phase 4C Maps Agent uses the Google Places Text Search API when `GOOGLE_MAPS_API_KEY` is configured.

Set the key in your local `.env` or shell environment:

```powershell
$env:GOOGLE_MAPS_API_KEY="your-key-here"
```

Example queries:

- `Find restaurants near Princeton`
- `Find coffee shops near Jersey City`
- `What places are near New York Penn Station?`
- `Find nearby hospitals in Edison NJ`

If `GOOGLE_MAPS_API_KEY` is missing, the maps agent returns a graceful fallback message instead of crashing.

## Navigation Agent

The Phase 4C Navigation Agent uses OpenRouteService when `OPENROUTESERVICE_API_KEY` is configured.

Set the key in your local `.env` or shell environment:

```powershell
$env:OPENROUTESERVICE_API_KEY="your-key-here"
```

Example queries:

- `How do I drive from Princeton to New York?`
- `What is the distance from Jersey City to Manhattan?`
- `Give me directions from Edison NJ to Newark Airport`

If `OPENROUTESERVICE_API_KEY` is missing, the navigation agent returns a graceful fallback message instead of crashing.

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
