from fastapi.testclient import TestClient
import pytest

from backend.api import routes
from backend.agents.synthesis_agent import SynthesisAgent
from backend.main import app
from backend.services.cache_service import CacheService


client = TestClient(app)


@pytest.fixture(autouse=True)
def isolate_route_cache(tmp_path):
    routes.cache_service = CacheService(cache_dir=tmp_path / "cache")
    routes.synthesis_agent = SynthesisAgent(mode="deterministic")
    yield


class FakeLocalRAGService:
    def __init__(self, has_documents: bool = False) -> None:
        self._has_documents = has_documents

    def has_documents(self) -> bool:
        return self._has_documents

    def document_state(self) -> dict:
        return {
            "indexed_document_count": 1 if self._has_documents else 0,
            "source_filenames": ["notes.txt"] if self._has_documents else [],
            "persisted_local_store": self._has_documents,
        }

    def search(self, query: str) -> dict:
        return {
            "answer": f"Fake local answer for {query}",
            "sources": ["notes.txt chunk 0"],
            "used_agents": ["local_rag"],
            "latency_ms": 1.23,
            "retrieved_chunks": [
                {
                    "text": "Local RAG evidence.",
                    "metadata": {
                        "source_file": "notes.txt",
                        "file_type": "txt",
                        "chunk_index": 0,
                        "total_chunks": 1,
                    },
                    "score": 1.0,
                }
            ],
            "document_state": self.document_state(),
        }

    async def index_upload(self, upload_file) -> dict:
        return {
            "filename": upload_file.filename,
            "file_type": "txt",
            "pages_loaded": 1,
            "chunks_indexed": 1,
        }


class FakeWebSearchAgent:
    def __init__(self, should_fail: bool = False, no_usable_results: bool = False) -> None:
        self.should_fail = should_fail
        self.no_usable_results = no_usable_results
        self.last_query = None

    def search(self, query: str):
        from backend.schemas import AgentResult

        self.last_query = query
        if self.no_usable_results:
            return [
                AgentResult(
                    agent_name="web_search",
                    content="Web search did not return usable results for this query.",
                    sources=[],
                    confidence=0.0,
                    source_type="web_search",
                    error="No usable web search results after filtering.",
                )
            ]

        if self.should_fail:
            return [
                AgentResult(
                    agent_name="web_search",
                    content="Web search failed.",
                    sources=[],
                    confidence=0.0,
                    source_type="web_search",
                    error="network unavailable",
                )
            ]

        return [
            AgentResult(
                agent_name="web_search",
                title="AI agents headline",
                snippet="AI agents are being discussed in current technology news.",
                url="https://example.com/ai-agents",
                content="AI agents are being discussed in current technology news.",
                sources=["https://example.com/ai-agents"],
                confidence=0.65,
                source_type="web_search",
            )
        ]


class CountingWebSearchAgent:
    def __init__(self) -> None:
        self.calls = 0

    def search(self, query: str):
        from backend.schemas import AgentResult

        self.calls += 1
        return [
            AgentResult(
                agent_name="web_search",
                title=f"AI agents headline {self.calls}",
                snippet=f"AI agents cache test call {self.calls}.",
                url=f"https://example.com/ai-agents-{self.calls}",
                content=f"AI agents cache test call {self.calls}.",
                sources=[f"https://example.com/ai-agents-{self.calls}"],
                confidence=0.65,
                source_type="web_search",
            )
        ]


class RaisingWebSearchAgent:
    def search(self, query: str):
        raise RuntimeError("web provider exploded")


class FakeWeatherAgent:
    def __init__(self) -> None:
        self.last_query = None

    def search(self, query: str):
        from backend.schemas import AgentResult

        self.last_query = query
        return [
            AgentResult(
                agent_name="weather",
                title="Weather for New York",
                snippet="Forecast for New York: high 75F, low 60F, precipitation probability 80%.",
                url="https://api.open-meteo.com/v1/forecast",
                content="Forecast for New York: high 75F, low 60F, precipitation probability 80%.",
                sources=["https://api.open-meteo.com/v1/forecast"],
                confidence=0.8,
                source_type="weather",
            )
        ]


class FakeFinanceAgent:
    def __init__(self) -> None:
        self.last_query = None

    def search(self, query: str):
        from backend.schemas import AgentResult

        self.last_query = query
        return [
            AgentResult(
                agent_name="finance",
                title="AAPL stock quote",
                snippet="AAPL latest quote: $195.12, change 1.23 (0.63%).",
                url="https://www.alphavantage.co/query",
                content="AAPL latest quote: $195.12, change 1.23 (0.63%).",
                sources=["https://www.alphavantage.co/query"],
                confidence=0.8,
                source_type="finance",
            )
        ]


class FakeMapsAgent:
    def search(self, query: str):
        from backend.schemas import AgentResult

        return [
            AgentResult(
                agent_name="maps",
                title="Restaurants near Princeton",
                snippet="Nassau Grill: 123 Nassau St, Princeton, NJ, rating 4.5.",
                url="https://www.geoapify.com/places/?text=Nassau%20Grill",
                content="Nassau Grill: 123 Nassau St, Princeton, NJ, rating 4.5.",
                sources=["https://www.geoapify.com/places/?text=Nassau%20Grill"],
                confidence=0.75,
                source_type="maps",
            )
        ]


class FakeNavigationAgent:
    def __init__(self) -> None:
        self.last_query = None

    def search(self, query: str):
        from backend.schemas import AgentResult

        self.last_query = query
        return [
            AgentResult(
                agent_name="navigation",
                title="Route from Princeton to New York",
                snippet="Driving route from Princeton to New York: about 50.0 miles and 90 minutes.",
                url="https://www.geoapify.com/routing-api/",
                content="Driving route from Princeton to New York: about 50.0 miles and 90 minutes.",
                sources=["https://www.geoapify.com/routing-api/"],
                confidence=0.75,
                source_type="navigation",
            )
        ]


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search_returns_mock_response() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.web_search_agent = FakeWebSearchAgent()
    routes.weather_agent = FakeWeatherAgent()
    response = client.post("/search", json={"query": "What is the weather today?"})

    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "What is the weather today?"
    assert data["routing"]["routing_mode"] == "hybrid"
    assert "hybrid" not in data["routing"]["selected_sources"]
    assert "weather" in data["routing"]["selected_agents"]
    assert "web_search" in data["routing_result"]["selected_sources"]
    assert data["routing_result"]["fallback_source"] == "web_search"
    assert {result["agent_name"] for result in data["agent_results"]} == {"weather", "web_search"}
    assert set(data["sources"]) == {
        "https://example.com/ai-agents",
        "https://api.open-meteo.com/v1/forecast",
    }
    assert {trace["agent_name"] for trace in data["agent_trace"]} == {"weather", "web_search"}
    assert {trace["status"] for trace in data["agent_trace"]} == {"success"}


def test_image_search_query_is_marked_skipped() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)

    response = client.post("/search", json={"query": "Find a photo of the Golden Gate Bridge"})

    assert response.status_code == 200
    data = response.json()
    assert data["routing_result"]["selected_sources"] == ["image_search"]
    assert data["routing_result"]["routing_mode"] == "single"
    assert data["agent_trace"][0]["agent_name"] == "image_search"
    assert data["agent_trace"][0]["status"] == "skipped"
    assert data["agent_trace"][0]["error"] == "image_search is planned but not implemented"
    assert "Image search was unavailable" in data["answer"]


def test_search_uses_local_rag_for_document_query() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=True)
    routes.web_search_agent = FakeWebSearchAgent()
    response = client.post("/search", json={"query": "Summarize my uploaded notes"})

    assert response.status_code == 200
    data = response.json()
    assert "**Uploaded document findings**" in data["answer"]
    assert "Local RAG evidence" in data["answer"]
    assert data["used_agents"] == ["local_rag"]
    assert data["routing_result"]["selected_sources"] == ["local_rag"]
    assert data["sources"] == ["notes.txt chunk 0"]
    assert data["retrieved_chunks"][0]["metadata"]["source_file"] == "notes.txt"
    assert data["agent_trace"][0]["agent_name"] == "local_rag"
    assert data["agent_trace"][0]["status"] == "success"
    assert data["agent_trace"][0]["indexed_document_count"] == 1
    assert data["agent_trace"][0]["source_filenames"] == ["notes.txt"]
    assert data["agent_trace"][0]["persisted_local_store"] is True
    assert data["synthesis_metadata"]["synthesis_mode"] == "deterministic"


def test_local_rag_selected_with_no_indexed_documents_is_skipped_with_state() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)

    response = client.post(
        "/search",
        json={
            "query": "According to the uploaded document, what does it say?",
            "indexed_documents_available": True,
        },
    )

    assert response.status_code == 200
    data = response.json()
    trace = data["agent_trace"][0]
    assert trace["agent_name"] == "local_rag"
    assert trace["status"] == "skipped"
    assert trace["error"] == "No uploaded documents are currently indexed."
    assert trace["indexed_document_count"] == 0
    assert trace["source_filenames"] == []
    assert trace["persisted_local_store"] is False
    assert "No uploaded documents are currently indexed." in data["answer"]


def test_search_latest_news_query_uses_web_search() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.web_search_agent = FakeWebSearchAgent()

    response = client.post("/search", json={"query": "Search the latest news about AI agents"})

    assert response.status_code == 200
    data = response.json()
    assert data["routing_result"]["selected_sources"] == ["web_search"]
    assert data["agent_results"][0]["agent_name"] == "web_search"
    assert data["agent_results"][0]["url"] == "https://example.com/ai-agents"
    assert data["sources"] == ["https://example.com/ai-agents"]
    assert "**Web search findings**" in data["answer"]


def test_search_weather_query_uses_weather_agent() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    weather_agent = FakeWeatherAgent()
    routes.weather_agent = weather_agent

    response = client.post("/search", json={"query": "What is the weather in New York tomorrow?"})

    assert response.status_code == 200
    data = response.json()
    assert data["routing_result"]["selected_sources"] == ["weather"]
    assert data["agent_results"][0]["agent_name"] == "weather"
    assert data["agent_results"][0]["source_type"] == "weather"
    assert data["sources"] == ["https://api.open-meteo.com/v1/forecast"]
    assert "**Weather result**" in data["answer"]
    assert weather_agent.last_query == "weather in New York City, NY, USA tomorrow"


def test_search_finance_query_uses_finance_agent() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.finance_agent = FakeFinanceAgent()

    response = client.post("/search", json={"query": "What is Apple's stock price?"})

    assert response.status_code == 200
    data = response.json()
    assert data["routing_result"]["selected_sources"] == ["finance"]
    assert data["agent_results"][0]["agent_name"] == "finance"
    assert data["agent_results"][0]["source_type"] == "finance"
    assert data["sources"] == ["https://www.alphavantage.co/query"]
    assert "**Finance result**" in data["answer"]


def test_search_maps_query_uses_maps_agent() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.maps_agent = FakeMapsAgent()

    response = client.post("/search", json={"query": "Find restaurants near Princeton"})

    assert response.status_code == 200
    data = response.json()
    assert data["routing_result"]["selected_sources"] == ["maps"]
    assert data["agent_results"][0]["agent_name"] == "maps"
    assert data["agent_results"][0]["source_type"] == "maps"
    assert data["sources"] == ["https://www.geoapify.com/places/?text=Nassau%20Grill"]
    assert "**Maps result**" in data["answer"]


def test_search_navigation_query_uses_navigation_agent() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    navigation_agent = FakeNavigationAgent()
    routes.navigation_agent = navigation_agent

    response = client.post("/search", json={"query": "How do I drive from Princeton to New York?"})

    assert response.status_code == 200
    data = response.json()
    assert data["routing_result"]["selected_sources"] == ["navigation"]
    assert data["agent_results"][0]["agent_name"] == "navigation"
    assert data["agent_results"][0]["source_type"] == "navigation"
    assert data["sources"] == ["https://www.geoapify.com/routing-api/"]
    assert "**Navigation result**" in data["answer"]
    assert navigation_agent.last_query == "directions from Princeton, NJ, USA to New York City, NY, USA"


def test_search_web_search_failure_does_not_crash() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.web_search_agent = FakeWebSearchAgent(should_fail=True)

    response = client.post("/search", json={"query": "latest news about AI agents"})

    assert response.status_code == 200
    data = response.json()
    assert data["agent_results"][0]["error"] == "network unavailable"
    assert "**Unavailable sources**" in data["answer"]
    assert "network unavailable" in data["answer"]
    assert data["agent_trace"][0]["status"] == "unavailable"


def test_search_web_search_no_usable_results_does_not_include_sources() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.web_search_agent = FakeWebSearchAgent(no_usable_results=True)

    response = client.post("/search", json={"query": "latest news about AI agents"})

    assert response.status_code == 200
    data = response.json()
    assert data["sources"] == []
    assert data["agent_results"][0]["error"] == "No usable web search results after filtering."
    assert "**Unavailable sources**" in data["answer"]
    assert "No usable web search results after filtering." in data["answer"]


def test_search_response_includes_agent_trace() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.finance_agent = FakeFinanceAgent()

    response = client.post("/search", json={"query": "What is Apple's stock price?"})

    assert response.status_code == 200
    data = response.json()
    assert "synthesis_metadata" in data
    assert data["agent_trace"][0]["agent_name"] == "finance"
    assert data["agent_trace"][0]["status"] == "success"
    assert data["agent_trace"][0]["result_count"] == 1
    assert data["agent_trace"][0]["error"] is None
    assert data["agent_trace"][0]["cache_hit"] is False
    assert data["agent_trace"][0]["latency_ms"] >= 0
    assert data["agent_trace"][0]["normalized_query"] == "AAPL stock price"
    assert data["agent_trace"][0]["parameters"]["ticker"] == "AAPL"


def test_search_response_includes_query_plan_and_uses_normalized_queries() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    web_agent = FakeWebSearchAgent()
    finance_agent = FakeFinanceAgent()
    routes.web_search_agent = web_agent
    routes.finance_agent = finance_agent

    response = client.post(
        "/search",
        json={"query": "Search the latest news about Nvidia and tell me Nvidia's current stock price."},
    )

    assert response.status_code == 200
    data = response.json()
    tasks = {task["agent_name"]: task for task in data["query_plan"]["agent_tasks"]}

    assert tasks["web_search"]["normalized_query"] == "latest news Nvidia"
    assert tasks["finance"]["parameters"]["ticker"] == "NVDA"
    assert web_agent.last_query == "latest news Nvidia"
    assert finance_agent.last_query == "NVDA stock price"


def test_repeated_web_search_query_uses_cache_on_second_call() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    agent = CountingWebSearchAgent()
    routes.web_search_agent = agent

    first = client.post("/search", json={"query": "Search the latest news about AI agents"})
    second = client.post("/search", json={"query": "Search the latest news about AI agents"})

    assert first.status_code == 200
    assert second.status_code == 200
    first_data = first.json()
    second_data = second.json()
    assert agent.calls == 1
    assert first_data["agent_trace"][0]["cache_hit"] is False
    assert second_data["agent_trace"][0]["cache_hit"] is True
    assert second_data["agent_trace"][0]["cache_key"] == first_data["agent_trace"][0]["cache_key"]
    assert second_data["agent_results"][0]["url"] == "https://example.com/ai-agents-1"


def test_hybrid_search_keeps_local_result_when_web_search_raises() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=True)
    routes.web_search_agent = RaisingWebSearchAgent()

    response = client.post(
        "/search",
        json={"query": "According to my uploaded notes and latest news, what improved?"},
    )

    assert response.status_code == 200
    data = response.json()
    trace_by_agent = {trace["agent_name"]: trace for trace in data["agent_trace"]}

    assert "**Uploaded document findings**" in data["answer"]
    assert "Local RAG evidence" in data["answer"]
    assert "**Unavailable sources**" in data["answer"]
    assert "web provider exploded" in data["answer"]
    assert data["retrieved_chunks"][0]["text"] == "Local RAG evidence."
    assert trace_by_agent["local_rag"]["status"] == "success"
    assert trace_by_agent["web_search"]["status"] == "error"
    assert trace_by_agent["web_search"]["error"] == "web provider exploded"


def test_hybrid_finance_and_web_keeps_finance_result_when_web_has_no_usable_results() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.finance_agent = FakeFinanceAgent()
    routes.web_search_agent = FakeWebSearchAgent(no_usable_results=True)

    response = client.post(
        "/search",
        json={"query": "Search the latest news about Nvidia and tell me Nvidia's current stock price."},
    )

    assert response.status_code == 200
    data = response.json()

    assert "**Finance result**" in data["answer"]
    assert "**Unavailable sources**" in data["answer"]
    assert "No usable web search results after filtering." in data["answer"]
    assert {result["agent_name"] for result in data["agent_results"]} == {"finance", "web_search"}
    assert "finance" in data["used_agents"]
    assert "web_search" in data["used_agents"]


def test_search_rejects_empty_query() -> None:
    response = client.post("/search", json={"query": ""})

    assert response.status_code == 422


def test_upload_returns_mock_response() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    response = client.post(
        "/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "notes.txt"
    assert data["content_type"] == "text/plain"
    assert "later phase" in data["message"]
    assert data["chunks_indexed"] == 1
