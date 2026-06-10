from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search_returns_mock_response() -> None:
    response = client.post("/search", json={"query": "What is the weather today?"})

    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "What is the weather today?"
    assert data["routing"]["selected_agents"] == ["weather"]
    assert data["agent_results"][0]["agent_name"] == "weather"
    assert data["sources"] == []


def test_search_rejects_empty_query() -> None:
    response = client.post("/search", json={"query": ""})

    assert response.status_code == 422


def test_upload_returns_mock_response() -> None:
    response = client.post(
        "/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "notes.txt"
    assert data["content_type"] == "text/plain"
    assert "later phase" in data["message"]
