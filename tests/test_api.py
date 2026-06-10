from fastapi.testclient import TestClient

from backend.api import routes
from backend.main import app


client = TestClient(app)


class FakeLocalRAGService:
    def __init__(self, has_documents: bool = False) -> None:
        self._has_documents = has_documents

    def has_documents(self) -> bool:
        return self._has_documents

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

    def search(self, query: str):
        from backend.schemas import AgentResult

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


class FakeWeatherAgent:
    def search(self, query: str):
        from backend.schemas import AgentResult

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
    def search(self, query: str):
        from backend.schemas import AgentResult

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
                url="https://www.google.com/maps/search/Nassau%20Grill",
                content="Nassau Grill: 123 Nassau St, Princeton, NJ, rating 4.5.",
                sources=["https://www.google.com/maps/search/Nassau%20Grill"],
                confidence=0.75,
                source_type="maps",
            )
        ]


class FakeNavigationAgent:
    def search(self, query: str):
        from backend.schemas import AgentResult

        return [
            AgentResult(
                agent_name="navigation",
                title="Route from Princeton to New York",
                snippet="Driving route from Princeton to New York: about 50.0 miles and 90 minutes.",
                url="https://openrouteservice.org/",
                content="Driving route from Princeton to New York: about 50.0 miles and 90 minutes.",
                sources=["https://openrouteservice.org/"],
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
    assert data["routing"]["selected_sources"][0] == "hybrid"
    assert "weather" in data["routing"]["selected_agents"]
    assert "web_search" in data["routing_result"]["selected_sources"]
    assert data["routing_result"]["fallback_source"] == "web_search"
    assert {result["agent_name"] for result in data["agent_results"]} == {"weather", "web_search"}
    assert data["sources"] == ["https://example.com/ai-agents", "https://api.open-meteo.com/v1/forecast"]


def test_search_uses_local_rag_for_document_query() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=True)
    routes.web_search_agent = FakeWebSearchAgent()
    response = client.post("/search", json={"query": "Summarize my uploaded notes"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Fake local answer for Summarize my uploaded notes"
    assert data["used_agents"] == ["local_rag"]
    assert data["routing_result"]["selected_sources"] == ["local_rag"]
    assert data["sources"] == ["notes.txt chunk 0"]
    assert data["retrieved_chunks"][0]["metadata"]["source_file"] == "notes.txt"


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
    assert "top web search snippets" in data["answer"]


def test_search_weather_query_uses_weather_agent() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.weather_agent = FakeWeatherAgent()

    response = client.post("/search", json={"query": "What is the weather in New York tomorrow?"})

    assert response.status_code == 200
    data = response.json()
    assert data["routing_result"]["selected_sources"] == ["weather"]
    assert data["agent_results"][0]["agent_name"] == "weather"
    assert data["agent_results"][0]["source_type"] == "weather"
    assert data["sources"] == ["https://api.open-meteo.com/v1/forecast"]
    assert "Weather:" in data["answer"]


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
    assert "Finance:" in data["answer"]


def test_search_maps_query_uses_maps_agent() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.maps_agent = FakeMapsAgent()

    response = client.post("/search", json={"query": "Find restaurants near Princeton"})

    assert response.status_code == 200
    data = response.json()
    assert data["routing_result"]["selected_sources"] == ["maps"]
    assert data["agent_results"][0]["agent_name"] == "maps"
    assert data["agent_results"][0]["source_type"] == "maps"
    assert data["sources"] == ["https://www.google.com/maps/search/Nassau%20Grill"]
    assert "Maps:" in data["answer"]


def test_search_navigation_query_uses_navigation_agent() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.navigation_agent = FakeNavigationAgent()

    response = client.post("/search", json={"query": "How do I drive from Princeton to New York?"})

    assert response.status_code == 200
    data = response.json()
    assert data["routing_result"]["selected_sources"] == ["navigation"]
    assert data["agent_results"][0]["agent_name"] == "navigation"
    assert data["agent_results"][0]["source_type"] == "navigation"
    assert data["sources"] == ["https://openrouteservice.org/"]
    assert "Navigation:" in data["answer"]


def test_search_web_search_failure_does_not_crash() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.web_search_agent = FakeWebSearchAgent(should_fail=True)

    response = client.post("/search", json={"query": "latest news about AI agents"})

    assert response.status_code == 200
    data = response.json()
    assert data["agent_results"][0]["error"] == "network unavailable"
    assert "Web search was attempted but failed" in data["answer"]


def test_search_web_search_no_usable_results_does_not_include_sources() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    routes.web_search_agent = FakeWebSearchAgent(no_usable_results=True)

    response = client.post("/search", json={"query": "latest news about AI agents"})

    assert response.status_code == 200
    data = response.json()
    assert data["sources"] == []
    assert data["agent_results"][0]["error"] == "No usable web search results after filtering."
    assert data["answer"] == "Web search did not return usable results for this query."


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
