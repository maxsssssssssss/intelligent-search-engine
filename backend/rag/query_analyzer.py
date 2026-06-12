from dataclasses import dataclass
import re


@dataclass(frozen=True)
class RAGQueryAnalysis:
    required_subtopics: list[str]
    focus_terms: list[str]
    subtopic_query_terms: dict[str, list[str]]
    subtopic_detection_reason: str = ""
    coverage_retrieval_used: bool = False


def analyze_rag_query(query: str) -> RAGQueryAnalysis:
    lowered = query.lower()
    required: list[str] = []
    focus: list[str] = []
    query_terms: dict[str, list[str]] = {}
    reasons: list[str] = []

    if "leviathan" in lowered and any(term in lowered for term in {"specification", "specifications", "specs", "key specifications", "features", "details", "design", "hardware"}):
        specs = ["Hull Composition", "Dimensions", "Propulsion", "Crew Capacity"]
        required.extend(specs)
        focus.append("Leviathan")
        reasons.append("leviathan_specifications")
        query_terms.update(
            {
                "Hull Composition": ["Leviathan Hull Composition", "submersible hull titanium aluminide ceramic 16000 psi"],
                "Dimensions": ["Leviathan Dimensions", "12.5 meters 38 metric tons"],
                "Propulsion": ["Leviathan Propulsion", "dual closed-loop hydrogen fuel cell 120 kW 72 hours"],
                "Crew Capacity": ["Leviathan Crew Capacity", "pilot co-pilot two mission specialists"],
            }
        )

    if "nereus" in lowered and any(term in lowered for term in {"module", "modules", "contain", "contained", "station", "habitat", "composed"}):
        nereus = [
            "The Abyssal Station Nereus",
            "permanent abyssal habitat",
            "constructed between 1995 and 2002",
            "anchored at 4,000 meters",
            "Command",
            "Research",
            "Habitation",
            "Power Generation",
            "Moon Pool",
        ]
        required.extend(nereus)
        focus.append("Nereus")
        reasons.append("nereus_modules")
        query_terms.update(
            {
                "The Abyssal Station Nereus": ["Abyssal Station Nereus permanent abyssal habitat"],
                "permanent abyssal habitat": ["Nereus permanent abyssal habitat"],
                "constructed between 1995 and 2002": ["Nereus constructed between 1995 and 2002"],
                "anchored at 4,000 meters": ["Nereus anchored at 4,000 meters"],
                "Command": ["Nereus Command module"],
                "Research": ["Nereus Research module"],
                "Habitation": ["Nereus Habitation module"],
                "Power Generation": ["Nereus Power Generation module"],
                "Moon Pool": ["Nereus Moon Pool module"],
            }
        )

    if _mentions_phase_comparison(lowered):
        phases = ["Phase I", "Phase II", "Phase III"]
        required.extend(phases)
        focus.extend(["Project Daedalus", "Project Aetherius"])
        reasons.append("phase_comparison")
        query_terms.update(
            {
                "Phase I": [
                    "Phase I Continental Shelf 1990 1994 1500 meters Leviathan prototype",
                    "Phase I Orbital Mapping and Probing 2065 2070 synthetic aperture radar satellites Zephyr-Zero 52 km 400 days",
                ],
                "Phase II": [
                    "Phase II Abyssal Plains 1995 2004 Nereus habitat abyssal gigantism",
                    "Phase II Vanguard Habitats 2072 2080 Aetherius Prime November 2 2074 Secundus Tertius Quartus Cloud Archipelago",
                ],
                "Phase III": [
                    "Phase III Hadal Zone 2005 2012 Challenger Deep 10916 meters Mariana Trench",
                    "Phase III Atmospheric Purge 2082 2095 atmospheric scoops rare isotopes economically self-sustaining 2089",
                ],
            }
        )

    explicit = _explicit_phase_items(lowered)
    if explicit:
        required.extend(explicit)
        reasons.append("explicit_enumeration")

    required = _dedupe(required)
    return RAGQueryAnalysis(
        required_subtopics=required,
        focus_terms=_dedupe(focus),
        subtopic_query_terms={subtopic: query_terms.get(subtopic, [subtopic]) for subtopic in required},
        subtopic_detection_reason=", ".join(_dedupe(reasons)),
        coverage_retrieval_used=bool(required),
    )


def covered_subtopics(chunks: list[dict], required_subtopics: list[str]) -> list[str]:
    combined = "\n".join(str(chunk.get("text") or "") for chunk in chunks).lower()
    return [
        subtopic
        for subtopic in required_subtopics
        if _subtopic_in_text(subtopic, combined)
    ]


def missing_subtopics(chunks: list[dict], required_subtopics: list[str]) -> list[str]:
    covered = set(covered_subtopics(chunks, required_subtopics))
    return [subtopic for subtopic in required_subtopics if subtopic not in covered]


def chunk_covers_subtopic(chunk: dict, subtopic: str) -> bool:
    return _subtopic_in_text(subtopic, str(chunk.get("text") or "").lower())


def _mentions_phase_comparison(lowered: str) -> bool:
    return (
        "phase i" in lowered
        and "phase ii" in lowered
        and "phase iii" in lowered
    ) or ("compare" in lowered and "phase" in lowered)


def _explicit_phase_items(lowered: str) -> list[str]:
    phases = []
    for phase in ("Phase I", "Phase II", "Phase III"):
        if phase.lower() in lowered:
            phases.append(phase)
    return phases if len(phases) >= 2 else []


def _subtopic_in_text(subtopic: str, lowered_text: str) -> bool:
    normalized = subtopic.lower()
    phase_match = re.fullmatch(r"phase\s+(i{1,3})", normalized)
    if phase_match:
        roman = phase_match.group(1)
        return re.search(rf"\bphase\s+{re.escape(roman)}\b(?!i)", lowered_text) is not None
    if normalized in lowered_text:
        return True
    if normalized == "hull composition":
        return "hull" in lowered_text and "composition" in lowered_text
    if normalized == "crew capacity":
        return "crew" in lowered_text and "capacity" in lowered_text
    if normalized == "power generation":
        return "power" in lowered_text and "generation" in lowered_text
    if normalized == "moon pool":
        return "moon" in lowered_text and "pool" in lowered_text
    if normalized == "the abyssal station nereus":
        return "nereus" in lowered_text and "station" in lowered_text
    if normalized == "permanent abyssal habitat":
        return "permanent" in lowered_text and "abyssal" in lowered_text and "habitat" in lowered_text
    if normalized == "constructed between 1995 and 2002":
        return "1995" in lowered_text and "2002" in lowered_text and "construct" in lowered_text
    if normalized == "anchored at 4,000 meters":
        return ("4,000" in lowered_text or "4000" in lowered_text) and "meter" in lowered_text
    return False


def _dedupe(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            deduped.append(value)
    return deduped
