from backend.agents.navigation_agent import NavigationAgent, extract_route


class FakeResponse:
    def __init__(self, data, status_code: int = 200) -> None:
        self.data = data
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.data


def test_navigation_agent_extracts_origin_and_destination() -> None:
    assert extract_route("How do I drive from Princeton to New York?") == ("Princeton", "New York")
    assert extract_route("What is the distance from Jersey City to Manhattan?") == ("Jersey City", "Manhattan")
    assert extract_route("Give me directions from Edison NJ to Newark Airport") == ("Edison NJ", "Newark Airport")


def test_navigation_agent_missing_api_key_returns_graceful_result() -> None:
    agent = NavigationAgent(api_key="", legacy_api_key="")

    results = agent.search("How do I drive from Princeton to New York?")

    assert len(results) == 1
    assert results[0].agent_name == "navigation"
    assert results[0].source_type == "navigation"
    assert "GEOAPIFY_API_KEY" in results[0].error


def test_navigation_agent_returns_normalized_output_with_mocked_geoapify_http() -> None:
    def fake_get(url, params=None, timeout=20):
        assert params["apiKey"] == "test-key"
        if "geocode" in url:
            text = params["text"]
            longitude = -74.0 if text == "Princeton" else -73.9
            latitude = 40.3 if text == "Princeton" else 40.7
            return FakeResponse(
                {
                    "features": [
                        {
                            "properties": {
                                "lon": longitude,
                                "lat": latitude,
                            }
                        }
                    ]
                }
            )

        assert "40.3,-74.0|40.7,-73.9" == params["waypoints"]
        assert params["mode"] == "drive"
        return FakeResponse(
            {
                "features": [
                    {
                        "properties": {
                            "distance": 80467.2,
                            "time": 5400,
                        }
                    }
                ]
            }
        )

    agent = NavigationAgent(http_get=fake_get, api_key="test-key")

    results = agent.search("How do I drive from Princeton to New York?")

    assert len(results) == 1
    assert results[0].agent_name == "navigation"
    assert results[0].source_type == "navigation"
    assert "about 50.0 miles and 90 minutes" in results[0].snippet
    assert results[0].error is None


def test_navigation_agent_reads_geoapify_key_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("GEOAPIFY_API_KEY", "env-geoapify-key")
    monkeypatch.delenv("OPENROUTESERVICE_API_KEY", raising=False)

    def fake_get(url, params=None, timeout=20):
        assert params["apiKey"] == "env-geoapify-key"
        if "geocode" in url:
            text = params["text"]
            longitude = -74.0 if text == "Princeton" else -73.9
            latitude = 40.3 if text == "Princeton" else 40.7
            return FakeResponse(
                {
                    "features": [
                        {
                            "properties": {
                                "lon": longitude,
                                "lat": latitude,
                            }
                        }
                    ]
                }
            )

        return FakeResponse(
            {
                "features": [
                    {
                        "properties": {
                            "distance": 80467.2,
                            "time": 5400,
                        }
                    }
                ]
            }
        )

    agent = NavigationAgent(http_get=fake_get)

    results = agent.search("How do I drive from Princeton to New York?")

    assert results[0].error is None
