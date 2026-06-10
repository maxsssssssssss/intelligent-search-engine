from datetime import date, timedelta

from backend.agents.weather_agent import WeatherAgent, extract_location


class FakeResponse:
    def __init__(self, data, status_code: int = 200) -> None:
        self.data = data
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.data


def test_extract_location_from_weather_query() -> None:
    assert extract_location("What is the weather in New York tomorrow?") == "New York"
    assert extract_location("What is the temperature in Princeton today?") == "Princeton"


def test_weather_agent_returns_normalized_output_with_mocked_http() -> None:
    tomorrow = (date.today() + timedelta(days=1)).isoformat()

    def fake_get(url, params=None, timeout=15):
        if "geocoding" in url:
            return FakeResponse(
                {
                    "results": [
                        {
                            "name": "New York",
                            "admin1": "New York",
                            "country_code": "US",
                            "latitude": 40.71,
                            "longitude": -74.01,
                        }
                    ]
                }
            )
        return FakeResponse(
            {
                "daily": {
                    "time": [date.today().isoformat(), tomorrow],
                    "temperature_2m_max": [70, 75],
                    "temperature_2m_min": [55, 60],
                    "precipitation_probability_max": [20, 80],
                    "precipitation_sum": [0.0, 0.3],
                },
                "current": {"temperature_2m": 68, "precipitation": 0.0, "wind_speed_10m": 8},
            }
        )

    agent = WeatherAgent(http_get=fake_get)

    results = agent.search("Will it rain in New York tomorrow?")

    assert len(results) == 1
    assert results[0].agent_name == "weather"
    assert results[0].source_type == "weather"
    assert results[0].title == "Weather for New York, New York, US"
    assert "precipitation probability 80%" in results[0].snippet
    assert results[0].error is None


def test_weather_agent_returns_graceful_failure() -> None:
    def failing_get(url, params=None, timeout=15):
        raise RuntimeError("weather service unavailable")

    agent = WeatherAgent(http_get=failing_get)

    results = agent.search("What is the weather in New York tomorrow?")

    assert len(results) == 1
    assert results[0].agent_name == "weather"
    assert results[0].error == "weather service unavailable"
