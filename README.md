# Intelligent Search Engine

Agentic-RAG Intelligent Search Engine scaffold.

Phase 9 includes:

- FastAPI backend
- `/health`, `/search`, and `/upload` endpoints
- Local RAG indexing and retrieval for PDF, TXT, and Markdown uploads
- Deterministic Router Agent with confidence, fallback source, and routing reasons
- Query Planner for structured per-agent tasks and deterministic query rewriting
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
- Local evaluation and benchmarking runner
- Pydantic schemas
- Streamlit frontend
- Basic pytest tests

Phase 9 adds query understanding, per-agent query rewriting, structured query plans, standardized unavailable/error handling, and richer agent trace metadata on top of Local RAG, routing, web search, weather, finance, maps, navigation, async execution, caching, synthesis, and evaluation. Later phases will add image search, Docker, deployment, and authentication.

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
WEATHER_PROVIDER=qweather
QWEATHER_API_KEY=your-qweather-key
QWEATHER_API_HOST=your-qweather-api-host
RAG_ALLOW_MODEL_DOWNLOAD=false
SYNTHESIS_MODE=deterministic
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_AGENT_PARSING_ENABLED=false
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

## Query Planner

Phase 9 inserts a Query Planner between routing and execution:

```text
Router -> Query Planner -> Async Agent Executor -> Synthesis
```

The planner returns `query_plan` in `/search` responses. It contains:

- `original_query`
- `routing_mode`
- `agent_tasks`
- `warnings`
- `missing_parameters`
- `planner_confidence`
- `planner_provider`
- `planner_fallback_used`
- `planner_validation_error`

Each `agent_task` includes:

- `agent_name`
- `task_query`
- `normalized_query`
- `parameters`
- `priority`
- `required`

The planner deterministically rewrites multi-intent queries so each agent receives only the relevant sub-query. Examples:

- `Search the latest news about Nvidia and tell me Nvidia's current stock price.` -> web search gets `latest news Nvidia`; finance gets `NVDA stock price`.
- `What is the weather in New York tomorrow?` -> weather gets `weather in New York City, NY, USA tomorrow`.
- `Find restaurants near Princeton and give me directions from Edison NJ to Princeton.` -> maps gets `Find restaurants near Princeton, NJ, USA`; navigation gets `directions from Edison, NJ, USA to Princeton, NJ, USA`.

Common demo locations such as New York, NYC, Princeton, Jersey City, Edison NJ, East Brunswick, Manhattan, and Newark Airport are normalized before agent execution. Local RAG keeps the document-related query, especially in hybrid queries.

Phase 9.5 adds planner quality checks. The deterministic planner assigns `planner_confidence` from task completeness and normalized-query quality. Missing parameters are reported by agent, for example:

- finance selected but no ticker extracted -> `missing_parameters.finance=["ticker"]`
- weather selected but no location extracted -> `missing_parameters.weather=["location"]`
- maps selected but no location extracted -> `missing_parameters.maps=["location"]`
- navigation selected but origin or destination is missing -> `missing_parameters.navigation=["origin", "destination"]`

If `DEEPSEEK_AGENT_PARSING_ENABLED=true`, `DEEPSEEK_API_KEY` exists, and the deterministic plan has low confidence or missing parameters, the system may call DeepSeek as a planner fallback. DeepSeek planner fallback must return strict JSON only and is validated before use. Invalid JSON, unsupported agents, empty task queries, or factual live-data fields are rejected and the deterministic plan remains active.

## Reliability Policy

The system does not return fake/example live data. External agents return normalized `AgentResult` objects with `status`:

- `success`
- `unavailable`
- `error`
- `timeout`
- `skipped`

Provider fallback policy:

- Web search: Google News RSS -> DuckDuckGo news/text -> simplified query. If all fail, return `unavailable`.
- Weather: QWeather when `WEATHER_PROVIDER=qweather`, requiring `QWEATHER_API_KEY` and `QWEATHER_API_HOST`; Open-Meteo is legacy only with `WEATHER_PROVIDER=open_meteo`.
- Finance: Alpha Vantage via `ALPHA_VANTAGE_API_KEY`; missing/failed provider returns `unavailable`.
- Maps: Geoapify Places via `GEOAPIFY_API_KEY`; missing/failed provider returns `unavailable`.
- Navigation: Geoapify Routing via `GEOAPIFY_API_KEY`; OpenRouteService is only an optional legacy fallback if configured.

DeepSeek can synthesize answers, but it is not a live-data provider. Optional DeepSeek-based agent parsing is disabled by default with `DEEPSEEK_AGENT_PARSING_ENABLED=false`; if enabled, it may only return structured query plans and parameters such as ticker/location/origin/destination/topic/date. It must not invent weather, stock prices, routes, places, restaurants, or latest news facts.

## Provider Reliability

Phase 9.6 hardens provider calls for demo-critical weather, navigation, and web search queries without adding fake data.

Known demo locations are resolved locally before provider calls:

- New York / New York City / NYC
- Manhattan
- Princeton / Princeton NJ
- Jersey City
- Edison / Edison NJ
- East Brunswick
- Newark Airport

The resolver stores canonical names and coordinates only. It is used to avoid slow or flaky geocoding, not to invent live results.

Weather behavior:

- QWeather remains the preferred weather provider when `WEATHER_PROVIDER=qweather`.
- Known locations call QWeather forecast directly with `longitude,latitude`, skipping QWeather GeoAPI.
- If QWeather forecast fails for a known coordinate, Open-Meteo may be tried as a real fallback provider.
- If no real provider returns usable data, Weather returns `status="unavailable"`.

Navigation behavior:

- Known origins and destinations call Geoapify Routing directly with coordinates.
- Geoapify geocoding is skipped for known demo locations such as `Edison NJ -> Princeton`.
- If Geoapify routing fails and OpenRouteService is configured, it may be used as a real fallback.
- If no real provider returns a route, Navigation returns `status="unavailable"`.

Web search behavior:

- Latest/news/recent queries use short per-provider timeouts.
- Fallback order is Google News RSS -> DuckDuckGo news -> DuckDuckGo text -> simplified text query.
- Search-engine homepages and empty/generic snippets are filtered.
- If no provider returns usable snippets, Web Search returns `status="unavailable"`.

Agent trace includes provider debugging metadata when available: `provider_used`, `provider_attempts`, `fallback_used`, `used_coordinate_resolver`, `failure_reason`, normalized query, and key parameters.

## Synthesis Coverage Guard

Phase 9.7 adds a deterministic coverage guard after DeepSeek synthesis. DeepSeek remains the preferred synthesis writer when `SYNTHESIS_MODE=deepseek`, but the system validates that every successful required agent is represented in the final answer. If DeepSeek omits a successful source, the backend appends a deterministic coverage section for that source instead of letting useful evidence disappear.

The synthesis metadata includes:

- `coverage_guard_applied`
- `omitted_agents`
- `appended_agents`

The guard is source-grounded and only appends content from successful `agent_results` or retrieved Local RAG chunks. It does not invent missing weather, finance, maps, navigation, web, or document facts. Failed, timed-out, skipped, or unavailable sources remain listed as unavailable.

## Local RAG State

Local RAG uses the currently indexed local vector store under `data/chroma/`, which can persist across backend restarts and browser sessions. It is not limited to files uploaded in the current Streamlit session.

When Local RAG is selected, the agent trace reports local document state when available:

- `indexed_document_count`
- `source_filenames`
- `persisted_local_store`

If Local RAG is selected but no documents are indexed, the response marks Local RAG as skipped with `No uploaded documents are currently indexed.` Upload a document or reset/rebuild the local demo data before testing document-grounded queries.

## Async Agent Execution

Phase 5 runs selected independent agents concurrently for hybrid queries. Each agent has a per-agent timeout of about 10 seconds. If one agent fails or times out, the `/search` request still returns successful results from the other agents.

The `/search` response includes `agent_trace`, where each item shows:

- `agent_name`
- `status`: `success`, `unavailable`, `error`, `timeout`, or `skipped`
- `latency_ms`
- `result_count`
- `error`
- `cache_hit`
- `provider_used`
- `fallback_used`
- `normalized_query`
- key `parameters`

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

## Evaluation Framework

Phase 8 includes a lightweight local evaluation runner under `eval/`. It runs representative queries against the existing FastAPI backend and writes results under `eval/results/`, which is ignored by git.

Start the backend:

```bash
python -m uvicorn backend.main:app --reload
```

Run evaluation:

```bash
python eval/run_eval.py --repeat 2
```

Run planner-only evaluation without starting the backend:

```bash
python eval/run_planner_eval.py
```

Useful options:

- `--api-url`
- `--repeat`
- `--bypass-cache`
- `--output-dir`
- `--query-file`
- `--timeout`
- `--upload-sample-doc`

Result files:

- `eval/results/latest_results.json`
- `eval/results/latest_summary.md`
- `eval/results/latest_results.csv`
- `eval/results/latest_planner_results.json`
- `eval/results/latest_planner_summary.md`

Metrics include routing exact accuracy, routing partial match score, routing mode match, query plan presence, agent task count, planned-source match score, missing required agent tasks, agent success/unavailable/error/timeout/skipped counts, cache hit rate, latency average/p50/p95, slowest queries, partial-result behavior, synthesis fallback count, answer length, and source counts. Real API-backed metrics require the backend to be running and relevant API keys in `.env`; tests use mocks and do not require real external APIs.

Planner-only metrics include source exact match, source partial match score, routing mode match, agent task count match, missing task count, extra task count, parameter extraction accuracy, normalized query presence, planner warning count, DeepSeek fallback count, and average planner confidence.

## Web Search Agent

The Phase 4A Web Search Agent uses DuckDuckGo search through `duckduckgo-search`. It returns normalized web results with title, snippet, URL, source type, and confidence. Web search answers are deterministic summaries of the top returned snippets; no LLM API calls are used.

Try this query in the frontend:

```text
Search the latest news about AI agents
```

Expected routing: `web_search`. The response should include web result URLs in `sources` and detailed web results in `agent_results`.

Image search is still planned for a later phase and remains mocked.

## Weather Agent

The Phase 4B Weather Agent uses QWeather/HeWeather when `WEATHER_PROVIDER=qweather` is configured. Set `QWEATHER_API_KEY` and `QWEATHER_API_HOST` in your local `.env`, then restart the backend. The API host comes from your QWeather Console project, for example a host ending in `qweatherapi.com`. Open-Meteo remains available only as a legacy provider when `WEATHER_PROVIDER=open_meteo`.

Example queries:

- `What is the weather in New York tomorrow?`
- `What is the temperature in Princeton today?`
- `Will it rain in Jersey City tomorrow?`

The agent extracts a simple location and date hint, calls QWeather location lookup and 3-day forecast endpoints, and returns normalized weather results in `agent_results`. If `QWEATHER_API_KEY` is missing or the provider fails, the response includes a graceful weather error in `agent_results` and `agent_trace`.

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
   Expected routing: `weather`, with a QWeather-backed result or a graceful provider error.

## Reset Local Demo Data

Local demo data is stored under `data/`, which is ignored by git. This directory contains uploaded demo files and ChromaDB vector data. If old uploads or duplicate sources appear in answers or retrieved chunks after uploading the same file multiple times, reset the local demo state:

```powershell
.\scripts\reset_demo_data.ps1
```

Or run the commands manually:

```powershell
Remove-Item -Recurse -Force data
New-Item -ItemType Directory -Force data\uploads
New-Item -ItemType Directory -Force data\chroma
New-Item -ItemType Directory -Force data\cache
```

After resetting, restart the backend and upload `examples/sample_rag_test.txt` again.

## Test

```bash
python -m pytest --basetemp=.pytest_tmp
```
