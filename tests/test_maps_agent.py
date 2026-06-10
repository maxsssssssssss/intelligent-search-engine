from backend.agents.maps_agent import MapsAgent, extract_place_query


class FakeResponse:
    def __init__(self, data, status_code: int = 200) -> None:
        self.data = data
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.data


def test_maps_agent_extracts_place_type_and_location() -> None:
    assert extract_place_query("Find restaurants near Princeton") == ("restaurants", "Princeton")
    assert extract_place_query("Find coffee shops near Jersey City") == ("coffee shops", "Jersey City")
    assert extract_place_query("Find nearby hospitals in Edison NJ") == ("hospitals", "Edison NJ")


def test_maps_agent_missing_api_key_returns_graceful_result() -> None:
    agent = MapsAgent(api_key="")

    results = agent.search("Find restaurants near Princeton")

    assert len(results) == 1
    assert results[0].agent_name == "maps"
    assert results[0].source_type == "maps"
    assert "GOOGLE_MAPS_API_KEY" in results[0].error


def test_maps_agent_returns_normalized_output_with_mocked_http() -> None:
    def fake_get(url, params=None, timeout=15):
        assert params["query"] == "restaurants near Princeton"
        assert params["key"] == "test-key"
        return FakeResponse(
            {
                "status": "OK",
                "results": [
                    {
                        "name": "Nassau Grill",
                        "formatted_address": "123 Nassau St, Princeton, NJ",
                        "rating": 4.5,
                    }
                ],
            }
        )

    agent = MapsAgent(http_get=fake_get, api_key="test-key")

    results = agent.search("Find restaurants near Princeton")

    assert len(results) == 1
    assert results[0].agent_name == "maps"
    assert results[0].source_type == "maps"
    assert results[0].title == "Map result for restaurants near Princeton"
    assert "Nassau Grill" in results[0].snippet
    assert results[0].error is None
