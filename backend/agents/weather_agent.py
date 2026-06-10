import logging
import re
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

import requests

from backend.schemas import AgentResult


logger = logging.getLogger(__name__)

HttpGet = Callable[..., Any]
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


class WeatherAgent:
    def __init__(self, http_get: HttpGet | None = None, timeout: int = 15) -> None:
        self.http_get = http_get or requests.get
        self.timeout = timeout

    def search(self, query: str) -> list[AgentResult]:
        location = extract_location(query)
        target_date = extract_target_date(query)

        if not location:
            return [_error_result("Could not determine a weather location from the query.")]

        try:
            geocode = self._geocode(location)
            forecast = self._forecast(geocode["latitude"], geocode["longitude"])
            result = self._build_result(query, location, geocode, forecast, target_date)
        except Exception as exc:
            logger.warning("Weather lookup failed for query=%r: %s", query, exc)
            return [_error_result(str(exc))]

        return [result]

    def _geocode(self, location: str) -> dict[str, Any]:
        response = self.http_get(
            GEOCODING_URL,
            params={"name": location, "count": 1, "language": "en", "format": "json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        results = data.get("results") or []
        if not results:
            raise RuntimeError(f"No geocoding result found for '{location}'.")
        return results[0]

    def _forecast(self, latitude: float, longitude: float) -> dict[str, Any]:
        response = self.http_get(
            FORECAST_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,precipitation,rain,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,weather_code",
                "forecast_days": 3,
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "precipitation_unit": "inch",
                "timezone": "auto",
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def _build_result(
        self,
        query: str,
        location_query: str,
        geocode: dict[str, Any],
        forecast: dict[str, Any],
        target_date: date,
    ) -> AgentResult:
        location_name = _format_location(geocode, location_query)
        daily = forecast.get("daily", {})
        date_index = _date_index(daily.get("time", []), target_date)
        current = forecast.get("current", {})

        if date_index is None:
            snippet = _current_weather_snippet(location_name, current)
        else:
            snippet = _daily_weather_snippet(location_name, daily, date_index, target_date)

        return AgentResult(
            agent_name="weather",
            title=f"Weather for {location_name}",
            snippet=snippet,
            url=FORECAST_URL,
            content=snippet,
            sources=[FORECAST_URL],
            confidence=0.8,
            source_type="weather",
        )


def extract_location(query: str) -> str | None:
    cleaned = query.strip().rstrip("?.!")
    patterns = [
        r"\bin\s+(.+?)(?:\s+(?:today|tomorrow|tonight|this week|next week))?$",
        r"\bfor\s+(.+?)(?:\s+(?:today|tomorrow|tonight|this week|next week))?$",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            location = match.group(1).strip(" ,")
            return location or None
    return None


def extract_target_date(query: str) -> date:
    lowered = query.lower()
    if "tomorrow" in lowered:
        return date.today() + timedelta(days=1)
    return date.today()


def _error_result(error: str) -> AgentResult:
    return AgentResult(
        agent_name="weather",
        content="Weather lookup failed.",
        sources=[],
        confidence=0.0,
        source_type="weather",
        error=error,
    )


def _format_location(geocode: dict[str, Any], fallback: str) -> str:
    name = geocode.get("name") or fallback
    admin = geocode.get("admin1")
    country = geocode.get("country_code") or geocode.get("country")
    parts = [part for part in (name, admin, country) if part]
    return ", ".join(parts)


def _date_index(dates: list[str], target_date: date) -> int | None:
    target = target_date.isoformat()
    try:
        return dates.index(target)
    except ValueError:
        return None


def _daily_weather_snippet(location_name: str, daily: dict[str, Any], index: int, target_date: date) -> str:
    high = _value_at(daily, "temperature_2m_max", index)
    low = _value_at(daily, "temperature_2m_min", index)
    precipitation_probability = _value_at(daily, "precipitation_probability_max", index)
    precipitation_sum = _value_at(daily, "precipitation_sum", index)
    return (
        f"Forecast for {location_name} on {target_date.isoformat()}: "
        f"high {high}F, low {low}F, precipitation probability {precipitation_probability}%, "
        f"expected precipitation {precipitation_sum} inches."
    )


def _current_weather_snippet(location_name: str, current: dict[str, Any]) -> str:
    temperature = current.get("temperature_2m")
    precipitation = current.get("precipitation")
    wind = current.get("wind_speed_10m")
    return (
        f"Current weather for {location_name}: temperature {temperature}F, "
        f"precipitation {precipitation} inches, wind {wind} mph."
    )


def _value_at(data: dict[str, Any], key: str, index: int) -> Any:
    values = data.get(key) or []
    if index >= len(values):
        return "unknown"
    return values[index]
