import logging
import os
import re
from collections.abc import Callable
from typing import Any

import requests

from backend.schemas import AgentResult
from backend.services.location_resolver import ResolvedLocation, normalize_location_name, resolve_location


logger = logging.getLogger(__name__)

HttpGet = Callable[..., Any]
HttpPost = Callable[..., Any]
GEOAPIFY_GEOCODE_URL = "https://api.geoapify.com/v1/geocode/search"
GEOAPIFY_ROUTING_URL = "https://api.geoapify.com/v1/routing"
GEOAPIFY_ROUTING_SOURCE_URL = "https://www.geoapify.com/routing-api/"
ORS_GEOCODE_URL = "https://api.openrouteservice.org/geocode/search"
ORS_DIRECTIONS_URL = "https://api.openrouteservice.org/v2/directions/driving-car"
OPENROUTESERVICE_URL = "https://openrouteservice.org/"
KNOWN_ROUTE_LOCATIONS = {
    "princeton": "Princeton, NJ, USA",
    "new york": "New York City, NY, USA",
    "nyc": "New York City, NY, USA",
    "new york city": "New York City, NY, USA",
    "manhattan": "Manhattan, New York, NY, USA",
    "jersey city": "Jersey City, NJ, USA",
    "edison": "Edison, NJ, USA",
    "edison nj": "Edison, NJ, USA",
    "newark airport": "Newark Liberty International Airport, NJ, USA",
}
KNOWN_LOCAL_ROUTE_MAX_MILES = {
    frozenset({"Princeton, NJ, USA", "New York City, NY, USA"}): 90,
    frozenset({"Edison, NJ, USA", "Princeton, NJ, USA"}): 60,
    frozenset({"Jersey City, NJ, USA", "Manhattan, New York, NY, USA"}): 30,
    frozenset({"Edison, NJ, USA", "Newark Liberty International Airport, NJ, USA"}): 45,
}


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
        normalized_origin = normalize_route_location(origin)
        normalized_destination = normalize_route_location(destination)
        resolved_origin = resolve_location(normalized_origin)
        resolved_destination = resolve_location(normalized_destination)
        used_resolver = bool(resolved_origin and resolved_destination)

        try:
            if self.api_key:
                origin_coords = _lat_lon_from_resolved(resolved_origin) if resolved_origin else self._geoapify_geocode(normalized_origin)
                destination_coords = _lat_lon_from_resolved(resolved_destination) if resolved_destination else self._geoapify_geocode(normalized_destination)
                route = self._geoapify_directions(origin_coords, destination_coords)
                return [
                    self._normalize_geoapify_route(
                        normalized_origin,
                        normalized_destination,
                        route,
                        resolved_origin=resolved_origin,
                        resolved_destination=resolved_destination,
                        used_coordinate_resolver=used_resolver,
                    )
                ]
            if self.legacy_api_key:
                origin_coords = _lon_lat_from_resolved(resolved_origin) if resolved_origin else self._ors_geocode(normalized_origin)
                destination_coords = _lon_lat_from_resolved(resolved_destination) if resolved_destination else self._ors_geocode(normalized_destination)
                route = self._ors_directions(origin_coords, destination_coords)
                return [
                    self._normalize_ors_route(
                        normalized_origin,
                        normalized_destination,
                        route,
                        resolved_origin=resolved_origin,
                        resolved_destination=resolved_destination,
                        used_coordinate_resolver=used_resolver,
                    )
                ]
            return [_error_result("Geoapify API key is not configured. Set GEOAPIFY_API_KEY to enable navigation lookups.", origin=normalized_origin, destination=normalized_destination, used_coordinate_resolver=used_resolver)]
        except Exception as exc:
            logger.warning("Navigation lookup failed for query=%r: %s", query, exc)
            if self.legacy_api_key and self.api_key:
                try:
                    origin_coords = _lon_lat_from_resolved(resolved_origin) if resolved_origin else self._ors_geocode(normalized_origin)
                    destination_coords = _lon_lat_from_resolved(resolved_destination) if resolved_destination else self._ors_geocode(normalized_destination)
                    route = self._ors_directions(origin_coords, destination_coords)
                    result = self._normalize_ors_route(
                        normalized_origin,
                        normalized_destination,
                        route,
                        resolved_origin=resolved_origin,
                        resolved_destination=resolved_destination,
                        used_coordinate_resolver=used_resolver,
                    )
                    result.metadata["failure_reason"] = str(exc)
                    result.metadata["provider_attempts"] = "geoapify_routing,openrouteservice_routing"
                    return [result]
                except Exception as fallback_exc:
                    logger.warning("Navigation fallback failed for query=%r: %s", query, fallback_exc)
            return [_error_result(str(exc), origin=normalized_origin, destination=normalized_destination, used_coordinate_resolver=used_resolver)]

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

    def _normalize_geoapify_route(
        self,
        origin: str,
        destination: str,
        route: dict[str, Any],
        resolved_origin: ResolvedLocation | None = None,
        resolved_destination: ResolvedLocation | None = None,
        used_coordinate_resolver: bool = False,
    ) -> AgentResult:
        summary = _geoapify_route_summary(route)
        distance_miles = round(summary.get("distance", 0) / 1609.344, 1)
        duration_minutes = round(summary.get("duration", 0) / 60)
        snippet = f"Driving route from {origin} to {destination}: about {distance_miles} miles and {duration_minutes} minutes."
        warning = _implausible_route_warning(origin, destination, distance_miles)
        if warning:
            snippet = f"{snippet} Warning: {warning}"
        return AgentResult(
            agent_name="navigation",
            title=f"Route from {origin} to {destination}",
            snippet=snippet,
            url=GEOAPIFY_ROUTING_SOURCE_URL,
            content=snippet,
            sources=[GEOAPIFY_ROUTING_SOURCE_URL],
            confidence=0.75,
            source_type="navigation",
            status="success",
            metadata={
                "provider_used": "geoapify",
                "provider_attempts": "geoapify_routing" if used_coordinate_resolver else "geoapify_geocoding,geoapify_routing",
                "origin": origin,
                "destination": destination,
                "normalized_origin": origin,
                "normalized_destination": destination,
                "origin_latitude": resolved_origin.latitude if resolved_origin else None,
                "origin_longitude": resolved_origin.longitude if resolved_origin else None,
                "destination_latitude": resolved_destination.latitude if resolved_destination else None,
                "destination_longitude": resolved_destination.longitude if resolved_destination else None,
                "used_coordinate_resolver": used_coordinate_resolver,
                "fallback_used": False,
                "warning": warning,
            } if warning else {
                "provider_used": "geoapify",
                "provider_attempts": "geoapify_routing" if used_coordinate_resolver else "geoapify_geocoding,geoapify_routing",
                "origin": origin,
                "destination": destination,
                "normalized_origin": origin,
                "normalized_destination": destination,
                "origin_latitude": resolved_origin.latitude if resolved_origin else None,
                "origin_longitude": resolved_origin.longitude if resolved_origin else None,
                "destination_latitude": resolved_destination.latitude if resolved_destination else None,
                "destination_longitude": resolved_destination.longitude if resolved_destination else None,
                "used_coordinate_resolver": used_coordinate_resolver,
                "fallback_used": False,
            },
        )

    def _normalize_ors_route(
        self,
        origin: str,
        destination: str,
        route: dict[str, Any],
        resolved_origin: ResolvedLocation | None = None,
        resolved_destination: ResolvedLocation | None = None,
        used_coordinate_resolver: bool = False,
    ) -> AgentResult:
        summary = _ors_route_summary(route)
        distance_miles = round(summary.get("distance", 0) / 1609.344, 1)
        duration_minutes = round(summary.get("duration", 0) / 60)
        snippet = f"Driving route from {origin} to {destination}: about {distance_miles} miles and {duration_minutes} minutes."
        warning = _implausible_route_warning(origin, destination, distance_miles)
        if warning:
            snippet = f"{snippet} Warning: {warning}"
        return AgentResult(
            agent_name="navigation",
            title=f"Route from {origin} to {destination}",
            snippet=snippet,
            url=OPENROUTESERVICE_URL,
            content=snippet,
            sources=[OPENROUTESERVICE_URL],
            confidence=0.75,
            source_type="navigation",
            status="success",
            metadata={
                "provider_used": "openrouteservice",
                "provider_attempts": "openrouteservice_routing" if used_coordinate_resolver else "openrouteservice_geocoding,openrouteservice_routing",
                "origin": origin,
                "destination": destination,
                "normalized_origin": origin,
                "normalized_destination": destination,
                "origin_latitude": resolved_origin.latitude if resolved_origin else None,
                "origin_longitude": resolved_origin.longitude if resolved_origin else None,
                "destination_latitude": resolved_destination.latitude if resolved_destination else None,
                "destination_longitude": resolved_destination.longitude if resolved_destination else None,
                "used_coordinate_resolver": used_coordinate_resolver,
                "fallback_used": True,
                "warning": warning,
            } if warning else {
                "provider_used": "openrouteservice",
                "provider_attempts": "openrouteservice_routing" if used_coordinate_resolver else "openrouteservice_geocoding,openrouteservice_routing",
                "origin": origin,
                "destination": destination,
                "normalized_origin": origin,
                "normalized_destination": destination,
                "origin_latitude": resolved_origin.latitude if resolved_origin else None,
                "origin_longitude": resolved_origin.longitude if resolved_origin else None,
                "destination_latitude": resolved_destination.latitude if resolved_destination else None,
                "destination_longitude": resolved_destination.longitude if resolved_destination else None,
                "used_coordinate_resolver": used_coordinate_resolver,
                "fallback_used": True,
            },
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


def normalize_route_location(location: str) -> str:
    return normalize_location_name(location) or location.strip()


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


def _implausible_route_warning(origin: str, destination: str, distance_miles: float) -> str | None:
    max_miles = KNOWN_LOCAL_ROUTE_MAX_MILES.get(frozenset({origin, destination}))
    if max_miles is not None and distance_miles > max_miles:
        return (
            f"route distance {distance_miles} miles is unusually high for this known local pair; "
            "provider geocoding/routing may be ambiguous"
        )
    return None


def _error_result(
    error: str,
    origin: str | None = None,
    destination: str | None = None,
    used_coordinate_resolver: bool = False,
) -> AgentResult:
    return AgentResult(
        agent_name="navigation",
        content="Navigation lookup failed.",
        sources=[],
        confidence=0.0,
        source_type="navigation",
        error=error,
        status="unavailable",
        metadata={
            "provider_used": "geoapify",
            "provider_attempts": "geoapify_routing" if used_coordinate_resolver else "geoapify_geocoding,geoapify_routing",
            "normalized_origin": origin,
            "normalized_destination": destination,
            "used_coordinate_resolver": used_coordinate_resolver,
            "fallback_used": False,
            "failure_reason": error,
        },
    )


def _lat_lon_from_resolved(resolved: ResolvedLocation | None) -> tuple[float, float]:
    if resolved is None:
        raise RuntimeError("Resolved location is required.")
    return resolved.latitude, resolved.longitude


def _lon_lat_from_resolved(resolved: ResolvedLocation | None) -> list[float]:
    if resolved is None:
        raise RuntimeError("Resolved location is required.")
    return [resolved.longitude, resolved.latitude]
