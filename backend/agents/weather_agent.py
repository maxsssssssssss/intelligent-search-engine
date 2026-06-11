import logging
import os
import re
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

import requests

from backend.schemas import AgentResult
from backend.services.location_resolver import ResolvedLocation, resolve_location


logger = logging.getLogger(__name__)

HttpGet = Callable[..., Any]
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
QWEATHER_GEO_PATH = "/geo/v2/city/lookup"
QWEATHER_FORECAST_PATH = "/v7/weather/3d"


class WeatherAgent:
    def __init__(
        self,
        http_get: HttpGet | None = None,
        timeout: int = 15,
        provider: str | None = None,
        qweather_api_key: str | None = None,
        qweather_api_host: str | None = None,
    ) -> None:
        self.http_get = http_get or requests.get
        self.timeout = timeout
        self.provider = (provider or os.getenv("WEATHER_PROVIDER") or "open_meteo").strip().lower()
        self.qweather_api_key = qweather_api_key if qweather_api_key is not None else os.getenv("QWEATHER_API_KEY")
        self.qweather_api_host = qweather_api_host if qweather_api_host is not None else os.getenv("QWEATHER_API_HOST")

    def search(self, query: str) -> list[AgentResult]:
        location = extract_location(query)
        target_date = extract_target_date(query)

        if not location:
            return [
                _error_result(
                    "missing_location",
                    "Weather lookup needs a location. Try a query like 'What is the weather in Princeton tomorrow?'",
                    stage="parse",
                )
            ]

        if self.provider in {"qweather", "heweather", "hefeng"}:
            return self._search_qweather(query, location, target_date)

        try:
            geocode = self._geocode_with_fallback(location)
        except Exception as exc:
            logger.warning("Weather geocoding failed for query=%r location=%r: %s", query, location, exc)
            return [
                _error_result(
                    "geocoding_failed",
                    f"Open-Meteo could not find coordinates for '{location}': {_safe_error_message(exc)}",
                    location=location,
                    stage="geocoding",
                )
            ]

        try:
            forecast = self._forecast(geocode["latitude"], geocode["longitude"])
        except Exception as exc:
            logger.warning("Weather forecast failed for query=%r location=%r: %s", query, location, exc)
            location_name = _format_location(geocode, location)
            return [
                _error_result(
                    "forecast_failed",
                    f"Open-Meteo did not return a usable forecast for {location_name}: {_safe_error_message(exc)}",
                    location=location_name,
                    stage="forecast",
                )
            ]

        return [self._build_result(query, location, geocode, forecast, target_date)]

    def _search_qweather(self, query: str, location: str, target_date: date) -> list[AgentResult]:
        resolved = resolve_location(location)
        if not self.qweather_api_key:
            return [
                _error_result(
                    "missing_api_key",
                    "QWeather API key is not configured. Set QWEATHER_API_KEY to enable weather lookups.",
                    location=location,
                    stage="config",
                    provider="qweather",
                )
            ]
        if not self.qweather_api_host:
            return [
                _error_result(
                    "missing_api_host",
                    "QWeather API host is not configured. Set QWEATHER_API_HOST from your QWeather Console API Host.",
                    location=location,
                    stage="config",
                    provider="qweather",
                )
            ]

        try:
            if resolved:
                forecast = self._qweather_forecast(_qweather_coordinate_location(resolved))
                return [self._build_qweather_result(query, location, resolved, forecast, target_date)]
            geocode = self._qweather_geocode(location)
        except Exception as exc:
            logger.warning("QWeather location/forecast lookup failed for query=%r location=%r: %s", query, location, exc)
            if resolved:
                fallback = self._open_meteo_fallback_result(resolved, target_date, exc)
                if fallback:
                    return [fallback]
            return [
                _error_result(
                    "forecast_failed" if resolved else "geocoding_failed",
                    _provider_failure_message("QWeather", location, exc, resolved=resolved),
                    location=resolved.canonical_name if resolved else location,
                    stage="forecast" if resolved else "geocoding",
                    provider="qweather",
                    provider_attempts="qweather_forecast" if resolved else "qweather_geocoding",
                    normalized_location=resolved.canonical_name if resolved else location,
                    latitude=resolved.latitude if resolved else None,
                    longitude=resolved.longitude if resolved else None,
                    used_coordinate_resolver=bool(resolved),
                    fallback_used=False,
                )
            ]

        try:
            forecast = self._qweather_forecast(geocode["id"])
        except Exception as exc:
            logger.warning("QWeather forecast failed for query=%r location=%r: %s", query, location, exc)
            location_name = _format_qweather_location(geocode, location)
            return [
                _error_result(
                    "forecast_failed",
                    f"QWeather did not return a usable forecast for {location_name}: {_safe_error_message(exc, provider='qweather')}",
                    location=location_name,
                    stage="forecast",
                    provider="qweather",
                    provider_attempts="qweather_geocoding,qweather_forecast",
                    normalized_location=location_name,
                    used_coordinate_resolver=False,
                    fallback_used=False,
                )
            ]

        return [self._build_qweather_result(query, location, geocode, forecast, target_date)]

    def _qweather_geocode(self, location: str) -> dict[str, Any]:
        response = self.http_get(
            self._qweather_url(QWEATHER_GEO_PATH),
            params={"location": location, "number": 1},
            headers=self._qweather_headers(),
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        _raise_for_qweather_code(data)
        locations = data.get("location") or []
        if not locations:
            raise RuntimeError(f"No QWeather location result found for '{location}'.")
        return locations[0]

    def _qweather_forecast(self, location_id: str) -> dict[str, Any]:
        response = self.http_get(
            self._qweather_url(QWEATHER_FORECAST_PATH),
            params={"location": location_id},
            headers=self._qweather_headers(),
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        _raise_for_qweather_code(data)
        return data

    def _open_meteo_fallback_result(
        self,
        resolved: ResolvedLocation,
        target_date: date,
        original_error: Exception,
    ) -> AgentResult | None:
        try:
            forecast = self._forecast(resolved.latitude, resolved.longitude)
            _validate_open_meteo_forecast(forecast)
        except Exception as exc:
            logger.warning("Open-Meteo weather fallback failed for location=%r: %s", resolved.canonical_name, exc)
            return None
        geocode = _geocode_from_resolved_location(resolved)
        result = self._build_result("", resolved.canonical_name, geocode, forecast, target_date)
        result.metadata.update(
            {
                "provider_used": "open_meteo",
                "provider_attempts": "qweather_forecast,open_meteo_forecast",
                "normalized_location": resolved.canonical_name,
                "latitude": resolved.latitude,
                "longitude": resolved.longitude,
                "used_coordinate_resolver": True,
                "fallback_used": True,
                "failure_reason": _safe_error_message(original_error, provider="qweather"),
            }
        )
        return result

    def _qweather_url(self, path: str) -> str:
        host = (self.qweather_api_host or "").strip()
        if host.startswith("http://") or host.startswith("https://"):
            return host.rstrip("/") + path
        return "https://" + host.rstrip("/") + path

    def _qweather_headers(self) -> dict[str, str]:
        return {"X-QW-Api-Key": self.qweather_api_key or ""}

    def _geocode_with_fallback(self, location: str) -> dict[str, Any]:
        resolved = resolve_location(location)
        if resolved:
            logger.info("Using known weather location coordinates for %r", location)
            return _geocode_from_resolved_location(resolved)
        try:
            return self._geocode(location)
        except Exception:
            raise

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
        geocode: dict[str, Any] | ResolvedLocation,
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
            status="success",
            metadata={
                "provider": "open_meteo",
                "provider_used": "open_meteo",
                "provider_attempts": "open_meteo_forecast",
                "location": location_name,
                "normalized_location": location_name,
                "latitude": _float_or_none(geocode.get("latitude")),
                "longitude": _float_or_none(geocode.get("longitude")),
                "used_coordinate_resolver": bool(resolve_location(location_query)),
                "fallback_used": False,
            },
        )

    def _build_qweather_result(
        self,
        query: str,
        location_query: str,
        geocode: dict[str, Any],
        forecast: dict[str, Any],
        target_date: date,
    ) -> AgentResult:
        location_name = _format_qweather_location(geocode, location_query)
        daily = forecast.get("daily") or []
        day = _qweather_day_for_date(daily, target_date) or (daily[0] if daily else {})
        snippet = _qweather_daily_weather_snippet(location_name, day, target_date)
        return AgentResult(
            agent_name="weather",
            title=f"Weather for {location_name}",
            snippet=snippet,
            url=self._qweather_url(QWEATHER_FORECAST_PATH),
            content=snippet,
            sources=[self._qweather_url(QWEATHER_FORECAST_PATH)],
            confidence=0.85,
            source_type="weather",
            status="success",
            metadata={
                "provider": "qweather",
                "provider_used": "qweather",
                "provider_attempts": "qweather_forecast" if isinstance(geocode, ResolvedLocation) else "qweather_geocoding,qweather_forecast",
                "location_id": None if isinstance(geocode, ResolvedLocation) else geocode.get("id"),
                "location": location_name,
                "normalized_location": location_name,
                "latitude": geocode.latitude if isinstance(geocode, ResolvedLocation) else _float_or_none(geocode.get("lat")),
                "longitude": geocode.longitude if isinstance(geocode, ResolvedLocation) else _float_or_none(geocode.get("lon")),
                "used_coordinate_resolver": isinstance(geocode, ResolvedLocation),
                "fallback_used": False,
                "target_date": target_date.isoformat(),
            },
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


def _error_result(
    error: str,
    message: str | None = None,
    location: str | None = None,
    stage: str | None = None,
    provider: str = "open_meteo",
    provider_attempts: str | None = None,
    normalized_location: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    used_coordinate_resolver: bool = False,
    fallback_used: bool = False,
) -> AgentResult:
    content = message or "Weather lookup failed."
    metadata: dict[str, str | int | float | bool | None] = {
        "provider": provider,
        "provider_used": provider,
        "provider_attempts": provider_attempts or provider,
        "stage": stage,
        "location": location,
        "normalized_location": normalized_location or location,
        "latitude": latitude,
        "longitude": longitude,
        "used_coordinate_resolver": used_coordinate_resolver,
        "fallback_used": fallback_used,
        "failure_reason": error,
    }
    return AgentResult(
        agent_name="weather",
        content=content,
        sources=[],
        confidence=0.0,
        title="Weather unavailable",
        snippet=content,
        source_type="weather",
        status="unavailable",
        error=error,
        metadata=metadata,
    )


def _format_location(geocode: dict[str, Any], fallback: str) -> str:
    name = geocode.get("name") or fallback
    admin = geocode.get("admin1")
    country = geocode.get("country_code") or geocode.get("country")
    parts = [part for part in (name, admin, country) if part]
    return ", ".join(parts)


def _format_qweather_location(geocode: dict[str, Any] | ResolvedLocation, fallback: str) -> str:
    if isinstance(geocode, ResolvedLocation):
        return geocode.canonical_name
    name = geocode.get("name") or fallback
    admin = geocode.get("adm1") or geocode.get("admin1")
    country = geocode.get("country")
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


def _qweather_daily_weather_snippet(location_name: str, day: dict[str, Any], target_date: date) -> str:
    forecast_date = day.get("fxDate") or target_date.isoformat()
    condition = day.get("textDay") or day.get("textNight") or "unknown conditions"
    high = day.get("tempMax", "unknown")
    low = day.get("tempMin", "unknown")
    precipitation = day.get("precip", "unknown")
    humidity = day.get("humidity", "unknown")
    wind = day.get("windSpeedDay") or day.get("windSpeedNight") or "unknown"
    return (
        f"Forecast for {location_name} on {forecast_date}: {condition}, "
        f"high {high}C, low {low}C, precipitation {precipitation} mm, "
        f"humidity {humidity}%, wind {wind} km/h."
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


def _qweather_day_for_date(daily: list[dict[str, Any]], target_date: date) -> dict[str, Any] | None:
    target = target_date.isoformat()
    for day in daily:
        if day.get("fxDate") == target:
            return day
    return None


def _raise_for_qweather_code(data: dict[str, Any]) -> None:
    code = str(data.get("code", ""))
    if code and code != "200":
        raise RuntimeError(f"QWeather API returned code {code}.")


def _validate_open_meteo_forecast(data: dict[str, Any]) -> None:
    if not data.get("daily") and not data.get("current"):
        raise RuntimeError("Open-Meteo did not return daily or current weather data.")


def _qweather_coordinate_location(resolved: ResolvedLocation) -> str:
    return f"{resolved.longitude},{resolved.latitude}"


def _geocode_from_resolved_location(resolved: ResolvedLocation) -> dict[str, Any]:
    name = resolved.canonical_name.split(",")[0]
    return {
        "name": name,
        "admin1": resolved.region,
        "country_code": resolved.country,
        "latitude": resolved.latitude,
        "longitude": resolved.longitude,
    }


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _provider_failure_message(provider: str, location: str, exc: Exception, resolved: ResolvedLocation | None = None) -> str:
    target = resolved.canonical_name if resolved else location
    return f"{provider} did not return usable weather data for {target}: {_safe_error_message(exc, provider='qweather' if provider == 'QWeather' else 'open_meteo')}"


def _safe_error_message(exc: Exception, provider: str = "open_meteo") -> str:
    provider_name = "QWeather" if provider == "qweather" else "Open-Meteo"
    if isinstance(exc, requests.exceptions.SSLError):
        return f"SSL connection failed while calling {provider_name}."
    if isinstance(exc, requests.exceptions.Timeout):
        return f"{provider_name} request timed out."
    if isinstance(exc, requests.exceptions.ConnectionError):
        return f"Network connection failed while calling {provider_name}."
    message = str(exc) or exc.__class__.__name__
    if "SSLEOFError" in message or "SSL:" in message:
        return f"SSL connection failed while calling {provider_name}."
    message = re.sub(r"([?&]key=)[^&\s]+", r"\1***", message)
    message = re.sub(r"(X-QW-Api-Key['\"]?:\s*)[^,\s}]+", r"\1***", message)
    if len(message) > 240:
        return message[:237] + "..."
    return message
