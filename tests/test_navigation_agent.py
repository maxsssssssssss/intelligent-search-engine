from backend.agents.navigation_agent import NavigationAgent, extract_route, normalize_route_location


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


def test_navigation_agent_normalizes_demo_locations() -> None:
    assert normalize_route_location("Princeton") == "Princeton, NJ, USA"
    assert normalize_route_location("New York") == "New York City, NY, USA"
    assert normalize_route_location("NYC") == "New York City, NY, USA"
    assert normalize_route_location("Manhattan") == "Manhattan, New York, NY, USA"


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
            raise AssertionError("known locations should not call Geoapify geocoding")

        assert "40.3573,-74.6672|40.7128,-74.006" == params["waypoints"]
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
    assert results[0].metadata["used_coordinate_resolver"] is True
    assert results[0].metadata["provider_attempts"] == "geoapify_routing"


def test_navigation_agent_reads_geoapify_key_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("GEOAPIFY_API_KEY", "env-geoapify-key")
    monkeypatch.delenv("OPENROUTESERVICE_API_KEY", raising=False)

    def fake_get(url, params=None, timeout=20):
        assert params["apiKey"] == "env-geoapify-key"
        if "geocode" in url:
            raise AssertionError("known locations should not call Geoapify geocoding")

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


def test_navigation_agent_warns_on_implausible_known_route_distance() -> None:
    def fake_get(url, params=None, timeout=20):
        if "geocode" in url:
            raise AssertionError("known locations should not call Geoapify geocoding")
        return FakeResponse({"features": [{"properties": {"distance": 427442.0, "time": 16560}}]})

    agent = NavigationAgent(http_get=fake_get, api_key="test-key")

    results = agent.search("How do I drive from Princeton to New York?")

    assert "about 265.6 miles" in results[0].snippet
    assert "Warning:" in results[0].snippet
    assert "unusually high" in results[0].metadata["warning"]


def test_navigation_agent_known_edison_to_princeton_uses_coordinate_resolver() -> None:
    def fake_get(url, params=None, timeout=20):
        if "geocode" in url:
            raise AssertionError("known locations should not call Geoapify geocoding")
        assert params["waypoints"] == "40.5187,-74.4121|40.3573,-74.6672"
        return FakeResponse({"features": [{"properties": {"distance": 32186.9, "time": 2400}}]})

    agent = NavigationAgent(http_get=fake_get, api_key="test-key")

    results = agent.search("Give me directions from Edison NJ to Princeton")

    assert results[0].error is None
    assert "about 20.0 miles and 40 minutes" in results[0].snippet
    assert results[0].metadata["normalized_origin"] == "Edison, NJ, USA"
    assert results[0].metadata["normalized_destination"] == "Princeton, NJ, USA"
    assert results[0].metadata["used_coordinate_resolver"] is True


def test_navigation_agent_routing_timeout_returns_unavailable_without_crashing() -> None:
    def fake_get(url, params=None, timeout=20):
        if "geocode" in url:
            raise AssertionError("known locations should not call Geoapify geocoding")
        raise TimeoutError("routing timeout")

    agent = NavigationAgent(http_get=fake_get, api_key="test-key", legacy_api_key="")

    results = agent.search("Give me directions from Edison NJ to Princeton")

    assert len(results) == 1
    assert results[0].status == "unavailable"
    assert results[0].error == "routing timeout"
    assert results[0].metadata["used_coordinate_resolver"] is True
    assert results[0].metadata["failure_reason"] == "routing timeout"
