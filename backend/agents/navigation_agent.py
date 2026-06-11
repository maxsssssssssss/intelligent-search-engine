import logging
import os
import re
from collections.abc import Callable
from typing import Any

import requests

from backend.schemas import AgentResult


logger = logging.getLogger(__name__)

HttpGet = Callable[..., Any]
HttpPost = Callable[..., Any]
GEOAPIFY_GEOCODE_URL = "https://api.geoapify.com/v1/geocode/search"
GEOAPIFY_ROUTING_URL = "https://api.geoapify.com/v1/routing"
GEOAPIFY_ROUTING_SOURCE_URL = "https://www.geoapify.com/routing-api/"
ORS_GEOCODE_URL = "https://api.openrouteservice.org/geocode/search"
ORS_DIRECTIONS_URL = "https://api.openrouteservice.org/v2/directions/driving-car"
OPENROUTESERVICE_URL = "https://openrouteservice.org/"


class NavigationAgent:
    def __init__(
        self,
        http_get: HttpGet | None = None,
        http_post: HttpPost | None = None,
        api_key: str | None = None,
        legacy_api_key: str | None = None,
        timeout: int = 20,
    ) -> None:
        self.http_get = http_get or requests.get
        self.http_post = http_post or requests.post
        self.api_key = api_key if api_key is not None else os.getenv("GEOAPIFY_API_KEY")
        self.legacy_api_key = (
            legacy_api_key
            if legacy_api_key is not None
            else os.getenv("OPENROUTESERVICE_API_KEY")
        )
        self.timeout = timeout

    def search(self, query: str) -> list[AgentResult]:
        origin, destination = extract_route(query)
        if not origin or not destination:
            return [_error_result("Could not determine route origin and destination from the query.")]

        try:
            if self.api_key:
                origin_coords = self._geoapify_geocode(origin)
                destination_coords = self._geoapify_geocode(destination)
                route = self._geoapify_directions(origin_coords, destination_coords)
                return [self._normalize_geoapify_route(origin, destination, route)]
            if self.legacy_api_key:
                origin_coords = self._ors_geocode(origin)
                destination_coords = self._ors_geocode(destination)
                route = self._ors_directions(origin_coords, destination_coords)
                return [self._normalize_ors_route(origin, destination, route)]
            return [_error_result("Geoapify API key is not configured. Set GEOAPIFY_API_KEY to enable navigation lookups.")]
        except Exception as exc:
            logger.warning("Navigation lookup failed for query=%r: %s", query, exc)
            return [_error_result(str(exc))]

    def _geoapify_geocode(self, place: str) -> tuple[float, float]:
        response = self.http_get(
            GEOAPIFY_GEOCODE_URL,
            params={"text": place, "limit": 1, "apiKey": self.api_key},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        features = data.get("features") or []
        if not features:
            raise RuntimeError(f"No geocoding result found for '{place}'.")
        properties = features[0].get("properties", {})
        latitude = properties.get("lat")
        longitude = properties.get("lon")
        if latitude is None or longitude is None:
            geometry = features[0].get("geometry", {})
            coordinates = geometry.get("coordinates") or []
            if len(coordinates) >= 2:
                longitude, latitude = coordinates[0], coordinates[1]
        if latitude is None or longitude is None:
            raise RuntimeError(f"Geoapify did not return coordinates for '{place}'.")
        return float(latitude), float(longitude)

    def _geoapify_directions(
        self,
        origin: tuple[float, float],
        destination: tuple[float, float],
    ) -> dict[str, Any]:
        response = self.http_get(
            GEOAPIFY_ROUTING_URL,
            params={
                "waypoints": f"{origin[0]},{origin[1]}|{destination[0]},{destination[1]}",
                "mode": "drive",
                "apiKey": self.api_key,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def _ors_geocode(self, place: str) -> list[float]:
        response = self.http_get(
            ORS_GEOCODE_URL,
            params={"text": place, "size": 1},
            headers={"Authorization": self.legacy_api_key},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        features = data.get("features") or []
        if not features:
            raise RuntimeError(f"No geocoding result found for '{place}'.")
        return features[0]["geometry"]["coordinates"]

    def _ors_directions(self, origin: list[float], destination: list[float]) -> dict[str, Any]:
        response = self.http_post(
            ORS_DIRECTIONS_URL,
            json={"coordinates": [origin, destination]},
            headers={"Authorization": self.legacy_api_key, "Content-Type": "application/json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def _normalize_geoapify_route(self, origin: str, destination: str, route: dict[str, Any]) -> AgentResult:
        summary = _geoapify_route_summary(route)
        distance_miles = round(summary.get("distance", 0) / 1609.344, 1)
        duration_minutes = round(summary.get("duration", 0) / 60)
        snippet = f"Driving route from {origin} to {destination}: about {distance_miles} miles and {duration_minutes} minutes."
        return AgentResult(
            agent_name="navigation",
            title=f"Route from {origin} to {destination}",
            snippet=snippet,
            url=GEOAPIFY_ROUTING_SOURCE_URL,
            content=snippet,
            sources=[GEOAPIFY_ROUTING_SOURCE_URL],
            confidence=0.75,
            source_type="navigation",
        )

    def _normalize_ors_route(self, origin: str, destination: str, route: dict[str, Any]) -> AgentResult:
        summary = _ors_route_summary(route)
        distance_miles = round(summary.get("distance", 0) / 1609.344, 1)
        duration_minutes = round(summary.get("duration", 0) / 60)
        snippet = f"Driving route from {origin} to {destination}: about {distance_miles} miles and {duration_minutes} minutes."
        return AgentResult(
            agent_name="navigation",
            title=f"Route from {origin} to {destination}",
            snippet=snippet,
            url=OPENROUTESERVICE_URL,
            content=snippet,
            sources=[OPENROUTESERVICE_URL],
            confidence=0.75,
            source_type="navigation",
        )


def extract_route(query: str) -> tuple[str | None, str | None]:
    cleaned = query.strip().rstrip("?.!")
    patterns = [
        r"\bfrom\s+(.+?)\s+to\s+(.+)$",
        r"\bdistance\s+from\s+(.+?)\s+to\s+(.+)$",
        r"\bdirections\s+from\s+(.+?)\s+to\s+(.+)$",
        r"\bdrive\s+from\s+(.+?)\s+to\s+(.+)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" ,"), match.group(2).strip(" ,")
    return None, None


def _geoapify_route_summary(route: dict[str, Any]) -> dict[str, float]:
    features = route.get("features") or []
    if features:
        properties = features[0].get("properties", {})
        if properties.get("distance") is not None and properties.get("time") is not None:
            return {"distance": properties["distance"], "duration": properties["time"]}
        legs = properties.get("legs") or []
        if legs:
            distance = sum(leg.get("distance", 0) for leg in legs)
            duration = sum(leg.get("time", 0) for leg in legs)
            if distance or duration:
                return {"distance": distance, "duration": duration}

    raise RuntimeError("Geoapify did not return a usable route summary.")


def _ors_route_summary(route: dict[str, Any]) -> dict[str, float]:
    routes = route.get("routes") or []
    if routes and routes[0].get("summary"):
        return routes[0]["summary"]

    features = route.get("features") or []
    if features:
        properties = features[0].get("properties", {})
        summary = properties.get("summary")
        if summary:
            return summary

    raise RuntimeError("OpenRouteService did not return a usable route summary.")


def _error_result(error: str) -> AgentResult:
    return AgentResult(
        agent_name="navigation",
        content="Navigation lookup failed.",
        sources=[],
        confidence=0.0,
        source_type="navigation",
        error=error,
    )
