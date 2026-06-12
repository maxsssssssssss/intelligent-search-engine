import re


KNOWN_SECTION_HEADINGS = [
    "Overview and Inception",
    "Key Hardware and Engineering",
    "The Leviathan Class Submersibles",
    "The Abyssal Station Nereus",
    "Major Expedition Phases",
    "Mission Roster and Outcomes",
    "Project Termination and Legacy",
    "Executive Summary and Strategic Inception",
    "Aerostat Architecture and Materials Engineering",
    "Envelope Composition and Shielding",
    "Habitat Specifications",
    "The Biological Terraforming Initiative",
    "Chronology of Major Expedition Phases",
    "The Icarus Anomaly of 2081",
    "Current Status and Scientific Legacy",
]

KNOWN_NUMBERED_SECTION_HEADINGS = {
    "1": "Executive Summary and Strategic Inception",
    "2": "Aerostat Architecture and Materials Engineering",
    "2.1": "Envelope Composition and Shielding",
    "2.2": "Habitat Specifications",
    "3": "The Biological Terraforming Initiative",
    "4": "Chronology of Major Expedition Phases",
    "5": "The Icarus Anomaly of 2081",
    "6": "Current Status and Scientific Legacy",
}

KNOWN_LABELS = [
    "Constructed",
    "Hull Composition",
    "Dimensions",
    "Propulsion",
    "Crew Capacity",
    "Mission Designation",
    "Date",
    "Depth Reached",
    "Primary Objective",
    "Outcome Status",
    "Command",
    "Research",
    "Habitation",
    "Power Generation",
    "Moon Pool",
    "Project",
]


def split_text_sections(text: str) -> list[tuple[str | None, str, int]]:
    normalized = normalize_document_text(text)
    heading_pattern = _section_heading_pattern()
    sections: list[tuple[str | None, list[str]]] = []
    current_title: str | None = None
    current_lines: list[str] = []

    for line in normalized.splitlines():
        stripped = line.strip()
        if not stripped:
            if current_lines:
                current_lines.append("")
            continue
        if heading_pattern.fullmatch(stripped):
            if current_lines or current_title:
                sections.append((current_title, current_lines))
            current_title = _canonical_heading(stripped)
            current_lines = [stripped]
        else:
            current_lines.append(stripped)

    if current_lines or current_title:
        sections.append((current_title, current_lines))

    result = []
    for index, (title, lines) in enumerate(sections):
        body = "\n".join(lines).strip()
        if body:
            result.append((title, body, index))
    return result or [(None, normalized, 0)]


def normalize_document_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = _normalize_phase_roman_numerals(normalized)
    normalized = _insert_newlines_before_numbered_headings(normalized)
    normalized = _insert_newlines_before_known_headings(normalized)
    normalized = _repair_split_numbered_headings(normalized)
    normalized = _fix_numbered_heading_body_glue(normalized)
    normalized = _insert_newlines_before_phase_headings(normalized)
    normalized = _insert_newlines_before_labels(normalized)
    normalized = _fix_known_heading_body_glue(normalized)
    normalized = _fix_glued_heading_label_boundaries(normalized)
    normalized = _fix_glued_sentence_phase_boundaries(normalized)
    normalized = _dedupe_repeated_headings(normalized)
    normalized = re.sub(r":(?=\S)", ": ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    normalized = "\n".join(line.strip() for line in normalized.splitlines())
    return normalized.strip()


def is_section_heading(line: str) -> bool:
    return bool(_section_heading_pattern().fullmatch(line.strip()))


def _insert_newlines_before_known_headings(text: str) -> str:
    for heading in sorted(KNOWN_SECTION_HEADINGS, key=len, reverse=True):
        text = re.sub(
            rf"(?<!^)(?<!\n)\s*({re.escape(heading)})",
            r"\n\1",
            text,
            flags=re.IGNORECASE,
        )
        compact = re.escape(heading.replace(" ", ""))
        text = re.sub(
            rf"(?<!^)(?<!\n)\s*({compact})",
            lambda match, heading=heading: f"\n{heading}",
            text,
            flags=re.IGNORECASE,
        )
    return text


def _insert_newlines_before_numbered_headings(text: str) -> str:
    for number, heading in KNOWN_NUMBERED_SECTION_HEADINGS.items():
        text = re.sub(
            rf"(?<!^)(?<!\n)\s*({re.escape(number)}\.\s+{re.escape(heading)})",
            r"\n\1",
            text,
            flags=re.IGNORECASE,
        )
    return text


def _repair_split_numbered_headings(text: str) -> str:
    for number, heading in KNOWN_NUMBERED_SECTION_HEADINGS.items():
        text = re.sub(
            rf"(?m)^({re.escape(number)}\.)\s*\n\s*({re.escape(heading)})",
            r"\1 \2",
            text,
            flags=re.IGNORECASE,
        )
    return text


def _fix_numbered_heading_body_glue(text: str) -> str:
    for number, heading in KNOWN_NUMBERED_SECTION_HEADINGS.items():
        text = re.sub(
            rf"({re.escape(number)}\.\s+{re.escape(heading)})(?=\s*(?:Phase\s+(?:I|II|III)|[A-Z]))",
            r"\1\n",
            text,
            flags=re.IGNORECASE,
        )
    return text


def _insert_newlines_before_phase_headings(text: str) -> str:
    return re.sub(r"(?<!^)(?<!\n)\s*(Phase\s+(?:I|II|III)\s*:)", r"\n\1", text, flags=re.IGNORECASE)


def _normalize_phase_roman_numerals(text: str) -> str:
    def replace(match: re.Match) -> str:
        roman = match.group(1).upper()
        return f"Phase {roman}"

    return re.sub(r"\bPhase\s+(I{1,3})\b", replace, text, flags=re.IGNORECASE)


def _insert_newlines_before_labels(text: str) -> str:
    for label in KNOWN_LABELS:
        text = re.sub(
            rf"(?<!^)(?<!\n)\s*({re.escape(label)}\s*:)",
            r"\n\1",
            text,
            flags=re.IGNORECASE,
        )
    return text


def _fix_glued_heading_label_boundaries(text: str) -> str:
    labels = "|".join(re.escape(label) for label in KNOWN_LABELS)
    phases = r"Phase\s+(?:I|II|III)\s*:"
    pattern = rf"([a-z0-9\)])((?:{labels})\s*:|{phases})"
    text = re.sub(pattern, r"\1\n\2", text)
    label_without_colon = rf"([a-z0-9\)])((?:{labels})(?=[A-Z]|\s|$))"
    return re.sub(label_without_colon, r"\1\n\2", text)


def _fix_glued_sentence_phase_boundaries(text: str) -> str:
    text = re.sub(r"([.!?])(?=(?:This phase|The final phase|Phase\s+(?:I|II|III)))", r"\1\n", text)
    text = re.sub(r"(Phase\s+II:[^\n.!?]*[.!?])(?=Phase\s+II\s+marked)", r"\1\n", text)
    text = re.sub(r"(Phase\s+III:[^\n.!?]*[.!?])(?=The final phase)", r"\1\n", text)
    text = re.sub(r"(Phase\s+I:[^\n.!?]*\))(?=This phase)", r"\1\n", text)
    text = re.sub(r"(Phase\s+II:[^\n.!?]*\))(?=Phase\s+II\s+marked)", r"\1\n", text)
    text = re.sub(r"(Phase\s+III:[^\n.!?]*\))(?=The final phase)", r"\1\n", text)
    return text


def _fix_known_heading_body_glue(text: str) -> str:
    starters = [
        "The primary",
        "Constructed",
        "Project",
        "This phase",
        "The final phase",
        "Phase II marked",
    ]
    for heading in KNOWN_SECTION_HEADINGS:
        for starter in starters:
            text = re.sub(
                rf"({re.escape(heading)})\s*({re.escape(starter)})",
                r"\1\n\2",
                text,
                flags=re.IGNORECASE,
            )
    return text


def _dedupe_repeated_headings(text: str) -> str:
    for heading in KNOWN_SECTION_HEADINGS:
        text = re.sub(
            rf"({re.escape(heading)})\s*\n?\s*\1",
            heading,
            text,
            flags=re.IGNORECASE,
        )
    return text


def _section_heading_pattern():
    headings = [re.escape(heading) for heading in sorted(KNOWN_SECTION_HEADINGS, key=len, reverse=True)]
    numbered_headings = [
        rf"{re.escape(number)}\.\s+{re.escape(heading)}"
        for number, heading in KNOWN_NUMBERED_SECTION_HEADINGS.items()
    ]
    phases = [r"Phase\s+III\s*:.*", r"Phase\s+II\s*:.*", r"Phase\s+I\s*:.*"]
    return re.compile(rf"(?:{'|'.join(numbered_headings + headings + phases)})", re.IGNORECASE)


def _canonical_heading(value: str) -> str:
    stripped = value.strip()
    numbered_match = re.match(r"(\d+(?:\.\d+)?)\.\s+(.+)", stripped)
    if numbered_match:
        number = numbered_match.group(1)
        known = KNOWN_NUMBERED_SECTION_HEADINGS.get(number)
        if known and numbered_match.group(2).lower() == known.lower():
            return known
        return numbered_match.group(2).strip()
    for heading in KNOWN_SECTION_HEADINGS:
        if stripped.lower() == heading.lower():
            return heading
    phase_match = re.match(r"(Phase\s+(?:III|II|I))\s*:?.*", stripped, flags=re.IGNORECASE)
    if phase_match:
        roman = phase_match.group(1).split()[-1].upper()
        return f"Phase {roman}"
    return stripped
