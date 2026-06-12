from backend.rag.text_normalizer import normalize_document_text, split_text_sections


def test_normalize_separates_glued_heading_and_body() -> None:
    normalized = normalize_document_text("The Abyssal Station NereusConstructed below the shelf.")

    assert "The Abyssal Station Nereus\nConstructed" in normalized


def test_normalize_separates_major_expedition_glue() -> None:
    normalized = normalize_document_text("Major Expedition PhasesProject milestones followed.")

    assert "Major Expedition Phases\nProject" in normalized


def test_normalize_detects_phase_sections_and_labels() -> None:
    normalized = normalize_document_text(
        "Phase II: Dive operations began.Phase II marked expansion.Hull Composition:Titanium Dimensions:12m"
    )

    assert "Phase II: Dive operations began.\nPhase II marked expansion." in normalized
    assert "Hull Composition: Titanium" in normalized
    assert "\nDimensions: 12m" in normalized


def test_split_text_sections_detects_phase_ii() -> None:
    sections = split_text_sections("Overview and Inception\nStart.\nPhase II: Expansion\nPhase II marked progress.")

    titles = [title for title, _body, _index in sections]
    assert "Overview and Inception" in titles
    assert "Phase II" in titles


def test_normalize_fixes_manual_glued_heading_cases() -> None:
    normalized = normalize_document_text(
        "The Leviathan Class SubmersiblesThe primary vehicle was tested. "
        "The Abyssal Station Nereus The Abyssal Station NereusConstructed between 1995 and 2002. "
        "Major Expedition PhasesProject Daedalus unfolded. "
        "Phase I: The Continental Shelf (1990 - 1994)This phase tested prototypes. "
        "Phase II: The Abyssal Plains (1995 - 2004)Phase II marked deployment. "
        "Phase III: The Hadal Zone (2005 - 2012)The final phase reached Challenger Deep."
    )

    assert "The Leviathan Class Submersibles\nThe primary vehicle" in normalized
    assert normalized.count("The Abyssal Station Nereus") == 1
    assert "Nereus\nConstructed" in normalized
    assert "Major Expedition Phases\nProject Daedalus" in normalized
    assert "Phase I: The Continental Shelf (1990 - 1994)\nThis phase" in normalized
    assert "Phase II: The Abyssal Plains (1995 - 2004)\nPhase II marked" in normalized
    assert "Phase III: The Hadal Zone (2005 - 2012)\nThe final phase" in normalized


def test_aetherius_numbered_and_phase_sections_are_distinct() -> None:
    text = (
        "4. Chronology of Major Expedition Phases"
        "Phase I: Orbital Mapping and Probing (2065 - 2070) The first phase deployed satellites. "
        "Phase II: The Vanguard Habitats (2072 - 2080) The second phase inflated Aetherius Prime. "
        "Phase III: The Atmospheric Purge (2082 - 2095) The third phase used atmospheric scoops. "
        "6. Current Status and Scientific Legacy Current observations continue."
    )

    normalized = normalize_document_text(text)
    sections = split_text_sections(normalized)
    titles = [title for title, _body, _index in sections]

    assert "Phase III" in titles
    assert "Phase IIi" not in normalized
    assert "Current Status and Scientific Legacy" in titles
    current_body = next(body for title, body, _index in sections if title == "Current Status and Scientific Legacy")
    assert "Phase III" not in current_body
    assert "Current observations continue" in current_body


def test_aetherius_numbered_headings_are_preserved_without_numbers() -> None:
    sections = split_text_sections(
        "1. Executive Summary and Strategic Inception\nStart.\n"
        "2.1 Envelope Composition and Shielding\nEnvelope details.\n"
        "2.2 Habitat Specifications\nHabitat details."
    )

    titles = [title for title, _body, _index in sections]

    assert "Executive Summary and Strategic Inception" in titles
    assert "Envelope Composition and Shielding" in titles
    assert "Habitat Specifications" in titles
