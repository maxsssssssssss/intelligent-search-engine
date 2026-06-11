from backend.services.location_resolver import normalize_location_name, resolve_location


def test_resolve_demo_locations_to_canonical_coordinates() -> None:
    resolved = resolve_location("NYC")

    assert resolved is not None
    assert resolved.canonical_name == "New York City, NY, USA"
    assert round(resolved.latitude, 4) == 40.7128
    assert round(resolved.longitude, 4) == -74.006


def test_resolve_canonical_location_names() -> None:
    resolved = resolve_location("Princeton, NJ, USA")

    assert resolved is not None
    assert resolved.canonical_name == "Princeton, NJ, USA"


def test_normalize_location_name_returns_input_for_unknown_location() -> None:
    assert normalize_location_name("Atlantis") == "Atlantis"
