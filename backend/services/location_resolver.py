import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ResolvedLocation:
    canonical_name: str
    latitude: float
    longitude: float
    country: str
    region: str


KNOWN_LOCATIONS: dict[str, ResolvedLocation] = {
    "new york": ResolvedLocation("New York City, NY, USA", 40.7128, -74.0060, "USA", "NY"),
    "new york city": ResolvedLocation("New York City, NY, USA", 40.7128, -74.0060, "USA", "NY"),
    "new york city ny": ResolvedLocation("New York City, NY, USA", 40.7128, -74.0060, "USA", "NY"),
    "nyc": ResolvedLocation("New York City, NY, USA", 40.7128, -74.0060, "USA", "NY"),
    "manhattan": ResolvedLocation("Manhattan, New York, NY, USA", 40.7831, -73.9712, "USA", "NY"),
    "manhattan new york ny": ResolvedLocation("Manhattan, New York, NY, USA", 40.7831, -73.9712, "USA", "NY"),
    "princeton": ResolvedLocation("Princeton, NJ, USA", 40.3573, -74.6672, "USA", "NJ"),
    "princeton nj": ResolvedLocation("Princeton, NJ, USA", 40.3573, -74.6672, "USA", "NJ"),
    "jersey city": ResolvedLocation("Jersey City, NJ, USA", 40.7178, -74.0431, "USA", "NJ"),
    "jersey city nj": ResolvedLocation("Jersey City, NJ, USA", 40.7178, -74.0431, "USA", "NJ"),
    "edison": ResolvedLocation("Edison, NJ, USA", 40.5187, -74.4121, "USA", "NJ"),
    "edison nj": ResolvedLocation("Edison, NJ, USA", 40.5187, -74.4121, "USA", "NJ"),
    "east brunswick": ResolvedLocation("East Brunswick, NJ, USA", 40.4317, -74.4040, "USA", "NJ"),
    "east brunswick nj": ResolvedLocation("East Brunswick, NJ, USA", 40.4317, -74.4040, "USA", "NJ"),
    "newark airport": ResolvedLocation("Newark Liberty International Airport, NJ, USA", 40.6895, -74.1745, "USA", "NJ"),
    "newark liberty international airport nj": ResolvedLocation("Newark Liberty International Airport, NJ, USA", 40.6895, -74.1745, "USA", "NJ"),
}


def resolve_location(location: str | None) -> ResolvedLocation | None:
    if not location:
        return None
    return KNOWN_LOCATIONS.get(normalize_location_key(location))


def normalize_location_name(location: str | None) -> str | None:
    resolved = resolve_location(location)
    if resolved:
        return resolved.canonical_name
    return location.strip() if location else None


def normalize_location_key(location: str) -> str:
    cleaned = location.strip().lower().replace(",", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned.endswith(" usa"):
        cleaned = cleaned[:-4].strip()
    if cleaned.endswith(" united states"):
        cleaned = cleaned[: -len(" united states")].strip()
    return cleaned
