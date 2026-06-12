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

## RAG Retrieval Pipeline

Phase 10A upgrades Local RAG retrieval while keeping the existing `/upload` and `/search` API behavior.

```text
Uploaded document
-> chunk profile
-> embeddings
-> versioned vector collection

User question
-> dense retrieval and/or BM25 retrieval
-> candidate merge with Reciprocal Rank Fusion
-> optional CrossEncoder reranking
-> optional MMR diversity
-> final retrieved chunks
-> deterministic source-grounded answer
```

Configuration is controlled by environment variables:

```env
RAG_CHUNK_PROFILE=sentence_500_50
RAG_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RAG_RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RAG_RETRIEVAL_MODE=dense
RAG_DENSE_TOP_K=30
RAG_BM25_TOP_K=30
RAG_RERANK_TOP_K=20
RAG_FINAL_TOP_K=5
RAG_USE_RERANKER=true
RAG_USE_MMR=false
RAG_MMR_LAMBDA=0.7
RAG_SEMANTIC_SENTENCE_SPLITTER=spacy
RAG_SEMANTIC_SIM_THRESHOLD=0.72
RAG_SEMANTIC_MIN_CHARS=250
RAG_SEMANTIC_MAX_CHARS=1000
RAG_SEMANTIC_MIN_SENTENCES=2
RAG_SEMANTIC_MAX_SENTENCES=10
RAG_SEMANTIC_BATCH_SIZE=32
RAG_SEMANTIC_USE_RUPTURES=true
RAG_SEMANTIC_RUPTURES_MODEL=rbf
RAG_SEMANTIC_RUPTURES_PENALTY=3.0
RAG_SEMANTIC_MAX_SENTENCES_FOR_FULL_EMBED=500
RAG_SEMANTIC_COARSE_CHARS=3000
RAG_SEMANTIC_FALLBACK_PROFILE=sentence_500_50
RAG_SEMANTIC_OVERLAP_SENTENCES=1
RAG_ALLOW_MODEL_DOWNLOAD=false
```

Chunk profiles:

- `sentence_300_50`: smaller sentence-aware chunks.
- `sentence_500_50`: default profile, compatible with earlier behavior.
- `sentence_800_100`: larger context chunks.
- `markdown_heading`: splits Markdown by headings first and preserves `heading` metadata.
- `parent_child`: creates simple child chunks with `parent_id` and `parent_text` metadata.
- `semantic_similarity`: groups sentences by semantic/topic shifts instead of fixed character length.

`semantic` and `semantic_ruptures` are accepted aliases for `semantic_similarity`.

Chunk metadata includes `chunk_id`, `parent_id`, `chunk_strategy`, `source_file`, `file_type`, `page_number` when available, `heading` when available, `chunk_index`, and `total_chunks`.

Retrieval modes:

- `dense`: vector search only.
- `bm25`: lightweight local lexical retrieval only.
- `hybrid`: dense plus BM25, merged by Reciprocal Rank Fusion.

Final retrieved chunks may include:

- `dense_score`
- `bm25_score`
- `fusion_score`
- `rerank_score`
- `final_rank`
- `retrieval_sources`

Collection versioning prevents incompatible embeddings from mixing. Chroma collection names include the embedding model and chunk profile, for example:

```text
local_rag_all_minilm_l6_v2_sentence_500_50
```

If you change `RAG_EMBEDDING_MODEL` or `RAG_CHUNK_PROFILE`, re-upload/reindex documents for that configuration.

The frontend agent trace and retrieved chunk table show RAG diagnostics such as `chunk_profile`, `embedding_model`, `collection_name`, `retrieval_mode`, `reranker_used`, score fields, heading, and parent IDs.

## Semantic Chunking

Phase 10B adds `semantic_similarity`, a production-oriented chunk profile for Local RAG. Unlike `sentence_500_50`, which targets a fixed character length, semantic chunking keeps complete sentences together and starts new chunks around topic shifts.

Sentence splitting uses a safe fallback chain:

1. spaCy blank English with a sentencizer, which does not require `en_core_web_sm`.
2. NLTK sentence tokenization only if `punkt` is already available.
3. Regex fallback.

Semantic chunking flow:

```text
document text
-> sentence splitter
-> optional coarse windows for long documents
-> batched sentence embeddings
-> adjacent sentence similarity
-> ruptures breakpoint detection when available
-> threshold fallback
-> sentence-only overlap
-> semantic chunks
```

Long-document handling:

- Large documents are split into coarse windows with `RAG_SEMANTIC_COARSE_CHARS`.
- Sentences are embedded in batches with `RAG_SEMANTIC_BATCH_SIZE`.
- If semantic embedding fails, the system falls back to `RAG_SEMANTIC_FALLBACK_PROFILE`.

Optional ruptures support:

- Enabled by `RAG_SEMANTIC_USE_RUPTURES=true`.
- Uses `RAG_SEMANTIC_RUPTURES_MODEL` and `RAG_SEMANTIC_RUPTURES_PENALTY`.
- If ruptures fails, chunking falls back to similarity-threshold breakpoints without failing upload.

Example semantic config:

```env
RAG_CHUNK_PROFILE=semantic_similarity
RAG_RETRIEVAL_MODE=hybrid
RAG_SEMANTIC_SIM_THRESHOLD=0.72
RAG_SEMANTIC_USE_RUPTURES=true
RAG_USE_RERANKER=true
```

Semantic chunk metadata includes `semantic_chunking_used`, `semantic_fallback_used`, `semantic_break_method`, `semantic_chunk_sentence_count`, `semantic_similarity_threshold`, `ruptures_used`, `semantic_processing_ms`, and `semantic_break_reason`.

Caveats:

- Semantic chunking can slow down upload/indexing because it embeds sentences before chunk creation.
- First embedding model load can be slow.
- If the embedding model is unavailable, semantic chunking falls back to `sentence_500_50`.
- Changing chunk profile requires re-upload/reindex because collection names include the chunk profile.

## RAG Evidence Coverage

Phase 10B.1 improves Local RAG quality for structured documents where semantic chunking alone is not enough. The system now normalizes extracted text, keeps section metadata, expands evidence context, and verifies that the final Local RAG answer covers required subtopics found in the query.

Text normalization fixes common extraction artifacts before chunking:

- `NereusConstructed` -> `Nereus` plus `Constructed`
- `Major Expedition PhasesProject` -> `Major Expedition Phases` plus `Project`
- missing line breaks before `Phase I`, `Phase II`, and `Phase III`
- missing line breaks before labels such as `Hull Composition`, `Dimensions`, `Propulsion`, `Crew Capacity`, `Mission Designation`, `Depth Reached`, and `Outcome Status`

Section-aware semantic chunking preserves:

- `section_title`
- `section_id`
- `section_index`
- `parent_id`

This helps structured sections such as `The Leviathan Class Submersibles`, `The Abyssal Station Nereus`, and `Major Expedition Phases` stay coherent even when child chunks are smaller.

Local RAG query analysis detects required subtopics for known structured-query patterns:

- Leviathan specifications -> `Hull Composition`, `Dimensions`, `Propulsion`, `Crew Capacity`
- Nereus modules -> `Command`, `Research`, `Habitation`, `Power Generation`, `Moon Pool`
- Phase comparison -> `Phase I`, `Phase II`, `Phase III`

Coverage retrieval then checks retrieved evidence for those subtopics. If normal dense/BM25/hybrid retrieval misses one, Local RAG performs targeted lexical coverage retrieval and can expand same-section or neighboring chunks.

Additional Local RAG config:

```env
RAG_EXPAND_NEIGHBOR_CHUNKS=true
RAG_NEIGHBOR_WINDOW=1
RAG_USE_SECTION_CONTEXT=true
RAG_MAX_CONTEXT_CHARS=4000
```

Local RAG answer assembly uses the expanded evidence context. A deterministic coverage guard appends an `Additional retrieved evidence` section if the answer omits required subtopic evidence or contradicts retrieved facts.

Diagnostics include:

- `required_subtopics`
- `covered_subtopics`
- `missing_subtopics`
- `coverage_retrieval_used`
- `expanded_context_used`
- `expanded_chunk_ids`
- `section_context_used`
- `evidence_context_char_count`
- `rag_coverage_guard_applied`
- `rag_appended_subtopics`

Example document-grounded questions:

```text
According to the uploaded document, what were the key specifications of the Leviathan class submersibles?
According to the uploaded document, what was the Abyssal Station Nereus and what modules did it contain?
According to the uploaded document, compare Phase I, Phase II, and Phase III of Project Daedalus.
```

## Dynamic Evidence Top-K

Phase 10B.2 separates the chunks shown to the user from the evidence used to build the Local RAG answer. Fixed `top_k=5` retrieval can be too small for multi-part questions such as Leviathan specifications, Nereus modules, or Phase I/II/III comparisons. The UI can still show the normal top chunks first, while Local RAG may use additional coverage evidence internally.

Local RAG response fields:

- `retrieved_chunks`: normal display chunks, capped by `RAG_FINAL_TOP_K`.
- `coverage_chunks`: chunks added specifically to cover missing required subtopics.
- `evidence_chunks`: final evidence context used to assemble the Local RAG answer.

Recommended config:

```env
RAG_CHUNK_PROFILE=semantic_similarity
RAG_RETRIEVAL_MODE=hybrid
RAG_USE_RERANKER=true
RAG_DYNAMIC_TOP_K=true
RAG_FINAL_TOP_K=5
RAG_MAX_EVIDENCE_CHUNKS=12
RAG_COVERAGE_RETRIEVAL_ENABLED=true
RAG_COVERAGE_TOP_K_PER_SUBTOPIC=2
RAG_MIN_CHUNKS_PER_REQUIRED_SUBTOPIC=1
RAG_USE_SECTION_CONTEXT=true
RAG_EXPAND_NEIGHBOR_CHUNKS=true
```

Coverage retrieval searches indexed chunks directly for missing required subtopics. For example:

- Leviathan specifications: retrieve evidence for `Hull Composition`, `Dimensions`, `Propulsion`, and `Crew Capacity`.
- Nereus modules: retrieve overview facts and module names such as `Command`, `Research`, `Habitation`, `Power Generation`, and `Moon Pool`.
- Phase comparison: retrieve `Phase I`, `Phase II`, and `Phase III` evidence even if only one phase appears in the initial top results.

Each evidence chunk may include `evidence_selection_reason`, such as `top_ranked`, `coverage_subtopic`, `same_section`, or `neighbor`.

The Local RAG coverage guard also repairs false unavailable claims. If evidence contains `Propulsion` or `Crew Capacity`, the answer should not say those specifications are unavailable; the guard appends source-grounded evidence instead.

## Local RAG Evidence Coverage Guard

Phase 10B.3 tightens section parsing and answer coverage for structured documents. Numbered headings such as `6. Current Status and Scientific Legacy` are treated as independent sections, and phase headings preserve roman numerals exactly as `Phase I`, `Phase II`, and `Phase III`. This prevents later sections from being mislabeled as `Phase III`.

For multi-part Local RAG questions, answer assembly uses `evidence_chunks`, not only the displayed `retrieved_chunks`. If evidence contains `Phase I`, `Phase II`, and `Phase III`, the final answer should cover all three. The Local RAG guard follows a no false unavailable policy: it should not say `not explicitly described`, `not provided`, `no evidence`, or `unavailable` for a required subtopic that appears in evidence.

For local-document-only queries, unavailable source wording is limited to sources that were actually selected or attempted. The final answer should not list web search, finance, weather, maps, or navigation as unavailable when only `local_rag` was requested.

Additional diagnostics may appear in the agent trace:

- `coverage_retrieval_used`
- `false_unavailable_repaired`
- `false_unavailable_subtopics`

Duplicate document diagnostics:

- `source_filenames`
- `active_source_filenames`
- `duplicate_source_groups`

`RAG_DEDUPLICATE_DOCUMENTS=true` skips indexing identical content on upload when the same document hash already exists. Existing duplicate files are not deleted automatically; use `scripts/reset_demo_data.ps1` for a fresh demo state.

## RAG Evaluation

Phase 10A adds a Local RAG evaluation runner:

```bash
python eval/run_rag_eval.py --chunk-profile sentence_500_50 --retrieval-mode dense
python eval/run_rag_eval.py --chunk-profile sentence_500_50 --retrieval-mode hybrid
python eval/run_rag_eval.py --chunk-profile parent_child --retrieval-mode hybrid
python eval/run_rag_eval.py --chunk-profile semantic_similarity --retrieval-mode dense
python eval/run_rag_eval.py --chunk-profile semantic_similarity --retrieval-mode hybrid
python eval/run_rag_eval.py --chunk-profile semantic_similarity --retrieval-mode hybrid --use-reranker true
```

The runner reads `eval/rag_test_queries.json` and writes:

- `eval/results/latest_rag_results.json`
- `eval/results/latest_rag_summary.md`

Metrics include Recall@3, Recall@5, MRR, NDCG@5, answer keyword coverage, average latency, reranker-used rate, and retrieval mode.

Example comparison table:

| Profile         | Retrieval | Recall@5 | MRR | Avg latency |
| --------------- | --------- | -------: | --: | ----------: |
| sentence_500_50 | dense     |      TBD | TBD |         TBD |
| sentence_500_50 | hybrid    |      TBD | TBD |         TBD |
| parent_child    | hybrid    |      TBD | TBD |         TBD |
| semantic_similarity | hybrid |      TBD | TBD |         TBD |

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
