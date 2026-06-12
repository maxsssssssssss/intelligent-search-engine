import requests

from backend.agents.synthesis_agent import SynthesisAgent, _system_prompt
from backend.schemas import AgentResult, AgentTask, AgentTrace, QueryPlan, RoutingResult


def routing(*sources: str) -> RoutingResult:
    return RoutingResult(
        selected_sources=list(sources),
        confidence=0.8,
        fallback_source="web_search",
        reason="test",
    )


def synthesize(
    agent: SynthesisAgent,
    agent_results=None,
    retrieved_chunks=None,
    agent_trace=None,
    sources=None,
    used_agents=None,
    query_plan=None,
):
    agent_results = agent_results or []
    retrieved_chunks = retrieved_chunks or []
    agent_trace = agent_trace or [
        AgentTrace(agent_name=result.source_type, status="success", latency_ms=1.0, result_count=1)
        for result in agent_results
    ]
    sources = sources if sources is not None else [result.url for result in agent_results if result.url]
    used_agents = used_agents if used_agents is not None else [trace.agent_name for trace in agent_trace]
    return agent.synthesize(
        original_query="test query",
        routing_result=routing(*used_agents),
        retrieved_chunks=retrieved_chunks,
        agent_results=agent_results,
        agent_trace=agent_trace,
        sources=sources,
        used_agents=used_agents,
        query_plan=query_plan,
    )


def query_plan_for(*agents: str) -> QueryPlan:
    return QueryPlan(
        original_query="test query",
        routing_mode="hybrid" if len(agents) > 1 else "single",
        agent_tasks=[
            AgentTask(
                agent_name=agent,
                task_query=f"{agent} task",
                normalized_query=f"{agent} task",
                priority=index,
                required=True,
            )
            for index, agent in enumerate(agents, start=1)
        ],
    )


def result(source_type: str, snippet: str, title: str | None = None, url: str | None = None, error: str | None = None):
    return AgentResult(
        agent_name=source_type,
        source_type=source_type,
        title=title,
        snippet=snippet,
        content=snippet,
        url=url,
        sources=[url] if url else [],
        confidence=0.8 if not error else 0.0,
        error=error,
    )


def test_deterministic_local_rag_only_produces_clean_answer() -> None:
    synthesis = synthesize(
        SynthesisAgent(mode="deterministic"),
        retrieved_chunks=[
            {
                "text": "The Local RAG pipeline loads documents, chunks text, embeds chunks, and retrieves relevant evidence.",
                "metadata": {"source_file": "demo.txt", "chunk_index": 0},
            }
        ],
        agent_trace=[AgentTrace(agent_name="local_rag", status="success", latency_ms=1.0, result_count=1)],
        used_agents=["local_rag"],
        sources=["demo.txt chunk 0"],
    )

    assert "**Uploaded document findings**" in synthesis.answer
    assert "Local RAG pipeline loads documents" in synthesis.answer
    assert synthesis.metadata.synthesis_mode == "deterministic"


def test_deterministic_web_search_summarizes_results_not_raw_concat() -> None:
    synthesis = synthesize(
        SynthesisAgent(mode="deterministic"),
        agent_results=[
            result("web_search", "Nvidia announced data center updates.", "Nvidia update", "https://example.com/1"),
            result("web_search", "Analysts discussed AI chip demand.", "Chip demand", "https://example.com/2"),
        ],
    )

    assert "**Web search findings**" in synthesis.answer
    assert "- Nvidia update:" in synthesis.answer
    assert "https://example.com/1" in synthesis.answer


def test_deterministic_finance_weather_maps_navigation_sections() -> None:
    synthesis = synthesize(
        SynthesisAgent(mode="deterministic"),
        agent_results=[
            result("finance", "NVDA latest quote: $208.19, change -0.45 (-0.21%).", "NVDA stock quote", "https://finance.example"),
            result("weather", "Forecast for Princeton: high 75F, precipitation probability 20%.", "Weather for Princeton", "https://weather.example"),
            result("maps", "Nassau Grill: 123 Nassau St, rating 4.5.", "Restaurants near Princeton", "https://maps.example"),
            result("navigation", "Driving route from Edison to Princeton: about 35 miles and 50 minutes.", "Route", "https://route.example"),
        ],
    )

    assert "**Finance result**" in synthesis.answer
    assert "NVDA latest quote" in synthesis.answer
    assert "**Weather result**" in synthesis.answer
    assert "**Maps result**" in synthesis.answer
    assert "**Navigation result**" in synthesis.answer


def test_deterministic_hybrid_web_and_finance_combines_sources() -> None:
    synthesis = synthesize(
        SynthesisAgent(mode="deterministic"),
        agent_results=[
            result("web_search", "Nvidia announced AI infrastructure partnerships.", "Nvidia news", "https://news.example"),
            result("finance", "NVDA latest quote: $208.19, change -0.45 (-0.21%).", "NVDA stock quote", "https://finance.example"),
        ],
    )

    assert "**Web search findings**" in synthesis.answer
    assert "**Finance result**" in synthesis.answer


def test_deterministic_hybrid_local_and_web_distinguishes_sections() -> None:
    synthesis = synthesize(
        SynthesisAgent(mode="deterministic"),
        retrieved_chunks=[
            {"text": "The uploaded document says future work includes caching and synthesis.", "metadata": {"source_file": "demo.txt", "chunk_index": 0}}
        ],
        agent_results=[
            result("web_search", "Recent coverage says AI agents are adding tool orchestration.", "AI agents", "https://web.example")
        ],
        agent_trace=[
            AgentTrace(agent_name="local_rag", status="success", latency_ms=1.0, result_count=1),
            AgentTrace(agent_name="web_search", status="success", latency_ms=1.0, result_count=1),
        ],
        used_agents=["local_rag", "web_search"],
    )

    assert synthesis.answer.index("**Uploaded document findings**") < synthesis.answer.index("**Web search findings**")


def test_failed_web_search_does_not_pollute_final_answer() -> None:
    synthesis = synthesize(
        SynthesisAgent(mode="deterministic"),
        agent_results=[
            result("web_search", "Web search failed.", error="No usable web search results after filtering."),
            result("finance", "NVDA latest quote: $208.19.", "NVDA stock quote", "https://finance.example"),
        ],
        agent_trace=[
            AgentTrace(agent_name="web_search", status="success", latency_ms=1.0, result_count=1),
            AgentTrace(agent_name="finance", status="success", latency_ms=1.0, result_count=1),
        ],
    )

    assert "**Finance result**" in synthesis.answer
    assert "**Web search findings**" not in synthesis.answer
    assert "**Unavailable sources**" in synthesis.answer
    assert "No usable web search results" in synthesis.answer


def test_timeout_error_sources_are_mentioned_briefly() -> None:
    synthesis = synthesize(
        SynthesisAgent(mode="deterministic"),
        agent_trace=[AgentTrace(agent_name="web_search", status="timeout", latency_ms=10000, result_count=1, error="timeout")],
        used_agents=["web_search"],
    )

    assert "**Unavailable sources**" in synthesis.answer
    assert "Web search was unavailable: timeout" in synthesis.answer


def test_deepseek_missing_key_uses_deterministic_mode() -> None:
    synthesis = synthesize(
        SynthesisAgent(mode="deepseek", api_key=""),
        agent_results=[result("finance", "NVDA latest quote: $208.19.", "NVDA quote")],
    )

    assert synthesis.metadata.synthesis_mode == "deterministic"
    assert synthesis.metadata.fallback_used is True
    assert "DEEPSEEK_API_KEY" in synthesis.metadata.warnings[0]


class FakeDeepSeekResponse:
    def __init__(self, content: str, status_code: int = 200) -> None:
        self.content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError("HTTP error")

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


def test_deepseek_mode_uses_mocked_llm_output() -> None:
    calls = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        calls["url"] = url
        calls["auth"] = headers["Authorization"]
        calls["payload"] = json
        return FakeDeepSeekResponse("LLM grounded answer with https://finance.example")

    synthesis = synthesize(
        SynthesisAgent(mode="deepseek", api_key="secret-key", http_post=fake_post, model="deepseek-v4-flash"),
        agent_results=[result("finance", "NVDA latest quote: $208.19.", "NVDA quote", "https://finance.example")],
    )

    assert synthesis.answer.startswith("LLM grounded answer with https://finance.example")
    assert "**Finance result**" in synthesis.answer
    assert synthesis.metadata.coverage_guard_applied is True
    assert synthesis.metadata.synthesis_mode == "deepseek"
    assert synthesis.metadata.provider == "deepseek"
    assert calls["auth"] == "Bearer secret-key"


def test_deepseek_omitted_finance_gets_coverage_section_appended() -> None:
    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeDeepSeekResponse("Here is the latest web news only.")

    synthesis = synthesize(
        SynthesisAgent(mode="deepseek", api_key="secret-key", http_post=fake_post),
        agent_results=[
            result("web_search", "Nvidia announced AI infrastructure partnerships.", "Nvidia news", "https://news.example"),
            result("finance", "NVDA latest quote: $208.19, change -0.45 (-0.21%).", "NVDA stock quote", "https://finance.example"),
        ],
    )

    assert synthesis.metadata.coverage_guard_applied is True
    assert synthesis.metadata.omitted_agents == ["web_search", "finance"]
    assert synthesis.metadata.appended_agents == ["web_search", "finance"]
    assert "**Coverage guard additions**" in synthesis.answer
    assert "**Web search findings**" in synthesis.answer
    assert "**Finance result**" in synthesis.answer
    assert "NVDA latest quote" in synthesis.answer


def test_deepseek_omitted_weather_maps_navigation_get_appended() -> None:
    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeDeepSeekResponse("The answer only discusses web updates.")

    synthesis = synthesize(
        SynthesisAgent(mode="deepseek", api_key="secret-key", http_post=fake_post),
        agent_results=[
            result("weather", "Forecast for New York: high 75F and rain possible.", "Weather", "https://weather.example"),
            result("maps", "Nassau Grill: 123 Nassau St, rating 4.5.", "Restaurants", "https://maps.example"),
            result("navigation", "Driving route from Edison to Princeton: 35 miles and 50 minutes.", "Route", "https://route.example"),
        ],
    )

    assert synthesis.metadata.coverage_guard_applied is True
    assert synthesis.metadata.omitted_agents == ["weather", "maps", "navigation"]
    assert "**Weather result**" in synthesis.answer
    assert "**Maps result**" in synthesis.answer
    assert "**Navigation result**" in synthesis.answer


def test_deepseek_task_based_guard_appends_successes_and_unavailable_sources() -> None:
    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeDeepSeekResponse(
            "Uploaded document findings: The document discusses the Local RAG pipeline.\n\n"
            "Web search findings: Recent articles discuss AI agents."
        )

    synthesis = synthesize(
        SynthesisAgent(mode="deepseek", api_key="secret-key", http_post=fake_post),
        retrieved_chunks=[
            {
                "text": "The uploaded document says the system includes Local RAG and a Router Agent.",
                "metadata": {"source_file": "demo.txt", "chunk_index": 0},
            }
        ],
        agent_results=[
            result("web_search", "AI agents are appearing in recent enterprise software news.", "AI agents news", "https://news.example"),
            result("finance", "NVDA latest quote: $200.42, change -7.7700 (-3.7322%).", "NVDA stock quote", "https://www.alphavantage.co/query"),
            result("navigation", "Driving route from Edison, NJ, USA to Princeton, NJ, USA: about 22.0 miles and 29 minutes.", "Route", "https://www.geoapify.com/routing-api/"),
        ],
        agent_trace=[
            AgentTrace(agent_name="local_rag", status="success", latency_ms=1.0, result_count=1),
            AgentTrace(agent_name="web_search", status="success", latency_ms=1.0, result_count=1),
            AgentTrace(agent_name="finance", status="success", latency_ms=1.0, result_count=1),
            AgentTrace(agent_name="maps", status="timeout", latency_ms=10000.0, result_count=1, error="timeout"),
            AgentTrace(agent_name="navigation", status="success", latency_ms=1.0, result_count=1),
        ],
        used_agents=["local_rag", "web_search", "finance", "maps", "navigation"],
        query_plan=query_plan_for("local_rag", "web_search", "finance", "maps", "navigation"),
    )

    assert "NVDA latest quote: $200.42" in synthesis.answer
    assert "Driving route from Edison, NJ, USA to Princeton, NJ, USA" in synthesis.answer
    assert "Maps lookup timed out" in synthesis.answer
    assert synthesis.metadata.coverage_guard_applied is True
    assert synthesis.metadata.omitted_agents == ["finance", "maps", "navigation"]
    assert synthesis.metadata.appended_agents == ["finance", "maps", "navigation"]


def test_deepseek_omitted_unavailable_weather_gets_appended() -> None:
    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeDeepSeekResponse("The answer discusses only the document.")

    synthesis = synthesize(
        SynthesisAgent(mode="deepseek", api_key="secret-key", http_post=fake_post),
        agent_trace=[
            AgentTrace(
                agent_name="weather",
                status="unavailable",
                latency_ms=1.0,
                result_count=1,
                error="weather service failed",
            )
        ],
        used_agents=["weather"],
        query_plan=query_plan_for("weather"),
    )

    assert "**Unavailable sources**" in synthesis.answer
    assert "Weather was unavailable: weather service failed." in synthesis.answer
    assert synthesis.metadata.coverage_guard_applied is True
    assert synthesis.metadata.omitted_agents == ["weather"]


def test_deepseek_local_only_drops_unrequested_external_unavailable_sources() -> None:
    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeDeepSeekResponse(
            "Uploaded document findings: Phase I and Phase II are covered.\n\n"
            "**Unavailable sources**\n"
            "- Web search was unavailable.\n"
            "- Finance was unavailable.\n"
            "- Weather was unavailable.\n"
            "- Maps was unavailable.\n"
            "- Navigation was unavailable."
        )

    synthesis = synthesize(
        SynthesisAgent(mode="deepseek", api_key="secret-key", http_post=fake_post),
        retrieved_chunks=[
            {
                "text": "Phase I: Orbital Mapping and Probing. Phase II: The Vanguard Habitats.",
                "metadata": {"source_file": "aetherius.txt", "chunk_index": 0},
            }
        ],
        agent_trace=[AgentTrace(agent_name="local_rag", status="success", latency_ms=1.0, result_count=1)],
        used_agents=["local_rag"],
        query_plan=query_plan_for("local_rag"),
    )

    assert "Uploaded document findings" in synthesis.answer
    assert "Web search was unavailable" not in synthesis.answer
    assert "Finance was unavailable" not in synthesis.answer
    assert "Weather was unavailable" not in synthesis.answer
    assert "Maps was unavailable" not in synthesis.answer
    assert "Navigation was unavailable" not in synthesis.answer


def test_deepseek_error_falls_back_without_exposing_key() -> None:
    def fake_post(url, headers=None, json=None, timeout=None):
        raise RuntimeError("provider unavailable")

    synthesis = synthesize(
        SynthesisAgent(mode="deepseek", api_key="super-secret-key", http_post=fake_post),
        agent_results=[result("finance", "NVDA latest quote: $208.19.", "NVDA quote")],
    )

    response_text = synthesis.answer + str(synthesis.metadata.model_dump())
    assert synthesis.metadata.fallback_used is True
    assert "super-secret-key" not in response_text
    assert "**Finance result**" in synthesis.answer


def test_deepseek_timeout_falls_back_to_deterministic() -> None:
    def fake_post(url, headers=None, json=None, timeout=None):
        raise TimeoutError("request timed out")

    synthesis = synthesize(
        SynthesisAgent(mode="deepseek", api_key="secret-key", http_post=fake_post),
        agent_results=[result("weather", "Forecast for Princeton: high 75F.", "Weather")],
    )

    assert synthesis.metadata.fallback_used is True
    assert "**Weather result**" in synthesis.answer


def test_deepseek_prompt_emphasizes_source_grounding() -> None:
    prompt = _system_prompt()

    assert "Do not invent facts" in prompt
    assert "infer unsupported entities" in prompt
    assert "Do not claim web results exist if web search failed" in prompt
    assert "You must answer every requested sub-question" in prompt
    assert "Do not omit finance, weather, maps, navigation" in prompt
