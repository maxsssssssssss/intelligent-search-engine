# Intelligent Search Engine

Agentic-RAG Intelligent Search Engine scaffold.

Phase 7 includes:

- FastAPI backend
- `/health`, `/search`, and `/upload` endpoints
- Local RAG indexing and retrieval for PDF, TXT, and Markdown uploads
- Deterministic Router Agent with confidence, fallback source, and routing reasons
- Web Search Agent for `web_search` routed queries
- Weather Agent for `weather` routed queries
- Finance Agent for `finance` routed queries
- Maps Agent for `maps` routed queries
- Navigation Agent for `navigation` routed queries
- Async parallel execution for multi-agent queries
- Per-agent timeout handling and partial results
- Agent execution trace metadata
- Local file cache with source-specific TTLs
- Synthesis Agent for source-grounded final answers
- Optional DeepSeek synthesis mode with deterministic fallback
- Pydantic schemas
- Streamlit frontend
- Basic pytest tests

Phase 7 adds source-grounded answer synthesis on top of Local RAG, routing, web search, weather, finance, maps, navigation, async execution, and caching. Later phases will add image search, evaluation, Docker, and authentication.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Environment Variables

Real API keys belong in a local `.env` file at the project root. `.env.example` is only a template and is not loaded as the active configuration.

Create or edit `.env`:

```env
ALPHA_VANTAGE_API_KEY=your-alpha-vantage-key
GEOAPIFY_API_KEY=your-geoapify-key
WEATHER_PROVIDER=open_meteo
RAG_ALLOW_MODEL_DOWNLOAD=false
SYNTHESIS_MODE=deterministic
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

Do not commit `.env`; it is ignored by git. Restart the backend after changing `.env` so the agents pick up the new values.

## Run Backend

```bash
python -m uvicorn backend.main:app --reload
```

The API will be available at `http://localhost:8000`.

Uploaded files are stored under `data/uploads/`. The ChromaDB vector store is stored under `data/chroma/chromadb/`.
Cached external-agent responses are stored under `data/cache/`.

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

Implemented concrete agents are `local_rag`, `web_search`, `weather`, `finance`, `maps`, `navigation`, and `synthesis_agent`.

`hybrid` is a routing mode, not an agent or concrete source. For multi-intent queries, `routing_mode` is `hybrid` and `selected_sources` contains only concrete sources such as `finance` and `web_search`.

`image_search` may be recognized by the router, but Image Search is planned and not currently implemented. If selected, it is returned as a skipped trace item.

Example queries:

- `Summarize my uploaded notes` -> `local_rag`
- `Will it rain tomorrow?` -> `weather`
- `What is Apple's stock price?` -> `finance`
- `Give me driving directions to the airport` -> `navigation`
- `Find a nearby restaurant` -> `maps`
- `Find a photo of the Golden Gate Bridge` -> `image_search`
- `Latest news about electric vehicles` -> `web_search`
- `Latest weather news according to my uploaded notes` -> `hybrid`

Local RAG, Web Search, Weather, Finance, Maps, Navigation, and Synthesis are implemented. Image search remains planned for a later phase.

## Async Agent Execution

Phase 5 runs selected independent agents concurrently for hybrid queries. Each agent has a per-agent timeout of about 10 seconds. If one agent fails or times out, the `/search` request still returns successful results from the other agents.

The `/search` response includes `agent_trace`, where each item shows:

- `agent_name`
- `status`: `success`, `error`, `timeout`, or `skipped`
- `latency_ms`
- `result_count`
- `error`
- `cache_hit`

Example hybrid query:

```text
According to the uploaded document and latest web search, what are future improvements for AI agents?
```

Expected behavior: Local RAG and Web Search are selected and executed in parallel. If web search fails or times out, Local RAG evidence is still returned, and the web search trace item explains the failure.

## Cache Layer

Phase 6 adds a demo-friendly local file cache for external agents. It stores JSON cache entries under `data/cache/`, which is ignored by git and should not be committed. Cache keys are stable SHA-256 hashes built from the source name, cleaned query, and safe parameters such as ticker, location, or route endpoints. API keys and secrets are never included in cache keys or cache files.

Default TTLs:

- `web_search`: 1800 seconds
- `weather`: 900 seconds
- `finance`: 300 seconds
- `maps`: 86400 seconds
- `navigation`: 86400 seconds
- `local_rag`: not cached by default

Repeated external-agent queries should return faster after the first request. The `agent_trace` table in the frontend shows `cache_hit` plus a safe cache key hash. To force a fresh provider call, enable the `Bypass cache` checkbox in the frontend or send:

```json
{
  "query": "Search the latest news about Nvidia",
  "bypass_cache": true
}
```

## Synthesis Agent

Phase 7 adds a Synthesis Agent that turns retrieved chunks and agent results into a cleaner final answer. The final answer is source-grounded: it only uses `retrieved_chunks`, `agent_results`, `agent_trace`, and `sources`.

Default deterministic mode works without API keys:

- Separates uploaded document findings from live API/tool findings.
- Summarizes web results instead of concatenating raw snippets.
- Presents finance, weather, maps, and navigation results in focused sections.
- Mentions failed, timed-out, skipped, or unavailable sources briefly.
- Does not invent facts or claim failed sources returned information.

Optional DeepSeek mode can be enabled with:

```env
SYNTHESIS_MODE=deepseek
DEEPSEEK_API_KEY=your-deepseek-key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

`DEEPSEEK_MODEL=deepseek-v4-pro` can be used for stronger synthesis if your account supports it. If the DeepSeek key is missing, the API call fails, times out, or returns an empty answer, the system automatically falls back to deterministic synthesis. API keys are never included in responses or synthesis metadata.

The `/search` response includes `synthesis_metadata`:

- `synthesis_mode`
- `provider`
- `model`
- `used_sources_count`
- `fallback_used`
- `warnings`
- `error`

Demo queries:

```text
Search the latest news about Nvidia and tell me Nvidia's current stock price.
```

Expected: finance quote is included; web findings are summarized if available; failed web search is listed under unavailable sources.

```text
According to the uploaded document and latest web search, what are future improvements for AI agents?
```

Expected: uploaded document findings and web findings appear in separate sections.

```text
Find restaurants near Princeton and give me driving directions from Edison NJ to Princeton.
```

Expected: maps and navigation results are combined cleanly, or API-key fallback messages are shown under unavailable sources.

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

## Geoapify Maps Agent

The Maps Agent uses the Geoapify Places API when `GEOAPIFY_API_KEY` is configured.

Set the key in your local `.env` or shell environment:

```powershell
$env:GEOAPIFY_API_KEY="your-key-here"
```

Example queries:

- `Find restaurants near Princeton`
- `Find coffee shops near Jersey City`
- `What places are near New York Penn Station?`
- `Find nearby hospitals in Edison NJ`

If `GEOAPIFY_API_KEY` is missing, the maps agent returns a graceful fallback message instead of crashing.

## Geoapify Navigation Agent

The Navigation Agent uses the Geoapify Routing API when `GEOAPIFY_API_KEY` is configured. `OPENROUTESERVICE_API_KEY` may still be used as an optional legacy fallback if it already exists, but Geoapify is the preferred provider.

Set the key in your local `.env` or shell environment:

```powershell
$env:GEOAPIFY_API_KEY="your-key-here"
```

Example queries:

- `How do I drive from Princeton to New York?`
- `What is the distance from Jersey City to Manhattan?`
- `Give me directions from Edison NJ to Newark Airport`

If `GEOAPIFY_API_KEY` is missing and no legacy `OPENROUTESERVICE_API_KEY` is configured, the navigation agent returns a graceful fallback message instead of crashing.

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
   Expected routing: `weather`, with an Open-Meteo-backed result or a graceful provider error.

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
