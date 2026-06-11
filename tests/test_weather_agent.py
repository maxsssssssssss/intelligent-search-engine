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

    agent = WeatherAgent(http_get=fake_get, provider="open_meteo")

    results = agent.search("Will it rain in New York tomorrow?")

    assert len(results) == 1
    assert results[0].agent_name == "weather"
    assert results[0].source_type == "weather"
    assert results[0].title == "Weather for New York City, NY, USA"
    assert "precipitation probability 80%" in results[0].snippet
    assert results[0].error is None


def test_weather_agent_returns_graceful_failure() -> None:
    def failing_get(url, params=None, timeout=15):
        raise RuntimeError("weather service unavailable")

    agent = WeatherAgent(http_get=failing_get, provider="open_meteo")

    results = agent.search("What is the weather in New York tomorrow?")

    assert len(results) == 1
    assert results[0].agent_name == "weather"
    assert results[0].error == "forecast_failed"
    assert "weather service unavailable" in results[0].content
    assert results[0].metadata["stage"] == "forecast"


def test_weather_agent_geocoding_timeout_uses_known_location_fallback() -> None:
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    calls = []

    def fake_get(url, params=None, timeout=15):
        calls.append((url, params))
        if "geocoding" in url:
            raise TimeoutError("geocoding timeout")
        assert round(params["latitude"], 4) == 40.7128
        assert round(params["longitude"], 4) == -74.006
        return FakeResponse(
            {
                "daily": {
                    "time": [date.today().isoformat(), tomorrow],
                    "temperature_2m_max": [70, 75],
                    "temperature_2m_min": [55, 60],
                    "precipitation_probability_max": [20, 30],
                    "precipitation_sum": [0.0, 0.1],
                },
                "current": {"temperature_2m": 68, "precipitation": 0.0, "wind_speed_10m": 8},
            }
        )

    agent = WeatherAgent(http_get=fake_get, provider="open_meteo")

    results = agent.search("What is the weather in New York tomorrow?")

    assert results[0].error is None
    assert results[0].title == "Weather for New York City, NY, USA"
    assert "high 75F" in results[0].snippet


def test_weather_agent_unknown_location_returns_graceful_error() -> None:
    def fake_get(url, params=None, timeout=15):
        if "geocoding" in url:
            return FakeResponse({"results": []})
        raise AssertionError("forecast should not be called")

    agent = WeatherAgent(http_get=fake_get, provider="open_meteo")

    results = agent.search("What is the weather in Atlantis tomorrow?")

    assert len(results) == 1
    assert results[0].error == "geocoding_failed"
    assert "No geocoding result found" in results[0].content
    assert results[0].metadata["stage"] == "geocoding"


def test_weather_agent_missing_location_returns_actionable_feedback() -> None:
    agent = WeatherAgent(http_get=lambda *args, **kwargs: None, provider="open_meteo")

    results = agent.search("Will it rain tomorrow?")

    assert len(results) == 1
    assert results[0].error == "missing_location"
    assert "needs a location" in results[0].content
    assert results[0].metadata["stage"] == "parse"


def test_qweather_missing_api_key_returns_clear_error() -> None:
    agent = WeatherAgent(http_get=lambda *args, **kwargs: None, provider="qweather", qweather_api_key="")

    results = agent.search("What is the weather in New York tomorrow?")

    assert len(results) == 1
    assert results[0].error == "missing_api_key"
    assert "QWEATHER_API_KEY" in results[0].content
    assert results[0].metadata["provider"] == "qweather"
    assert results[0].metadata["stage"] == "config"


def test_qweather_missing_api_host_returns_clear_error() -> None:
    agent = WeatherAgent(
        http_get=lambda *args, **kwargs: None,
        provider="qweather",
        qweather_api_key="test-key",
        qweather_api_host="",
    )

    results = agent.search("What is the weather in New York tomorrow?")

    assert len(results) == 1
    assert results[0].error == "missing_api_host"
    assert "QWEATHER_API_HOST" in results[0].content
    assert results[0].metadata["provider"] == "qweather"
    assert results[0].metadata["stage"] == "config"


def test_qweather_returns_normalized_output_with_mocked_http() -> None:
    tomorrow = (date.today() + timedelta(days=1)).isoformat()

    def fake_get(url, params=None, headers=None, timeout=15):
        assert url.startswith("https://test.qweatherapi.com")
        assert headers["X-QW-Api-Key"] == "test-key"
        assert "key" not in params
        assert "city/lookup" not in url
        assert params["location"] == "-74.006,40.7128"
        return FakeResponse(
            {
                "code": "200",
                "daily": [
                    {
                        "fxDate": date.today().isoformat(),
                        "textDay": "Cloudy",
                        "tempMax": "21",
                        "tempMin": "12",
                        "precip": "0.0",
                        "humidity": "50",
                        "windSpeedDay": "9",
                    },
                    {
                        "fxDate": tomorrow,
                        "textDay": "Rain",
                        "tempMax": "19",
                        "tempMin": "10",
                        "precip": "3.2",
                        "humidity": "81",
                        "windSpeedDay": "15",
                    },
                ],
            }
        )

    agent = WeatherAgent(
        http_get=fake_get,
        provider="qweather",
        qweather_api_key="test-key",
        qweather_api_host="test.qweatherapi.com",
    )

    results = agent.search("What is the weather in New York tomorrow?")

    assert len(results) == 1
    assert results[0].error is None
    assert results[0].source_type == "weather"
    assert results[0].title == "Weather for New York City, NY, USA"
    assert f"on {tomorrow}: Rain" in results[0].snippet
    assert "high 19C" in results[0].snippet
    assert results[0].metadata["provider"] == "qweather"
    assert results[0].metadata["used_coordinate_resolver"] is True
    assert results[0].metadata["provider_attempts"] == "qweather_forecast"


def test_qweather_known_princeton_skips_geocoding() -> None:
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    calls = []

    def fake_get(url, params=None, headers=None, timeout=15):
        calls.append(url)
        assert "city/lookup" not in url
        assert params["location"] == "-74.6672,40.3573"
        return FakeResponse(
            {
                "code": "200",
                "daily": [
                    {
                        "fxDate": tomorrow,
                        "textDay": "Sunny",
                        "tempMax": "23",
                        "tempMin": "14",
                        "precip": "0.0",
                        "humidity": "45",
                        "windSpeedDay": "8",
                    }
                ],
            }
        )

    agent = WeatherAgent(
        http_get=fake_get,
        provider="qweather",
        qweather_api_key="test-key",
        qweather_api_host="test.qweatherapi.com",
    )

    results = agent.search("What is the weather in Princeton tomorrow?")

    assert results[0].error is None
    assert "Princeton, NJ, USA" in results[0].title
    assert all("city/lookup" not in call for call in calls)


def test_qweather_api_error_returns_graceful_feedback() -> None:
    def fake_get(url, params=None, headers=None, timeout=15):
        return FakeResponse({"code": "401"})

    agent = WeatherAgent(
        http_get=fake_get,
        provider="qweather",
        qweather_api_key="test-key",
        qweather_api_host="test.qweatherapi.com",
    )

    results = agent.search("What is the weather in Princeton today?")

    assert len(results) == 1
    assert results[0].error == "forecast_failed"
    assert "QWeather API returned code 401" in results[0].content
    assert results[0].metadata["provider"] == "qweather"


def test_qweather_error_message_redacts_legacy_key_from_urls() -> None:
    def fake_get(url, params=None, headers=None, timeout=15):
        raise RuntimeError("failed url https://example.com/path?location=NY&key=secret-value")

    agent = WeatherAgent(
        http_get=fake_get,
        provider="qweather",
        qweather_api_key="test-key",
        qweather_api_host="test.qweatherapi.com",
    )

    results = agent.search("What is the weather in New York tomorrow?")

    assert results[0].error == "forecast_failed"
    assert "secret-value" not in results[0].content
    assert "key=***" in results[0].content
