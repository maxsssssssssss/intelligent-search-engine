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


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search_returns_mock_response() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=False)
    response = client.post("/search", json={"query": "What is the weather today?"})

    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "What is the weather today?"
    assert data["routing"]["selected_sources"][0] == "hybrid"
    assert "weather" in data["routing"]["selected_agents"]
    assert "web_search" in data["routing_result"]["selected_sources"]
    assert data["routing_result"]["fallback_source"] == "web_search"
    assert data["agent_results"][0]["agent_name"] == "weather"
    assert data["sources"] == []


def test_search_uses_local_rag_for_document_query() -> None:
    routes.local_rag_service = FakeLocalRAGService(has_documents=True)
    response = client.post("/search", json={"query": "Summarize my uploaded notes"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Fake local answer for Summarize my uploaded notes"
    assert data["used_agents"] == ["local_rag"]
    assert data["routing_result"]["selected_sources"] == ["local_rag"]
    assert data["sources"] == ["notes.txt chunk 0"]
    assert data["retrieved_chunks"][0]["metadata"]["source_file"] == "notes.txt"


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
