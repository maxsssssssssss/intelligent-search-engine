import os
import re

from backend.agents.finance_agent import TICKER_MAP, extract_ticker
from backend.agents.maps_agent import extract_place_query
from backend.agents.navigation_agent import extract_route, normalize_route_location
from backend.agents.weather_agent import extract_location
from backend.agents.web_search_agent import clean_search_query, simplify_search_query
from backend.schemas import AgentTask, QueryPlan, RoutingResult
from backend.services.location_resolver import normalize_location_name


CONCRETE_AGENT_ORDER = ["local_rag", "web_search", "weather", "finance", "maps", "navigation", "image_search"]


def create_query_plan(original_query: str, routing_result: RoutingResult) -> QueryPlan:
    deterministic_plan = create_deterministic_query_plan(original_query, routing_result)
    if _should_try_deepseek_fallback(deterministic_plan):
        try:
            from backend.services.llm_planner import DeepSeekPlanner

            fallback_plan = DeepSeekPlanner().plan(original_query, routing_result, deterministic_plan)
            if fallback_plan:
                return fallback_plan
        except Exception as exc:
            return deterministic_plan.model_copy(update={"planner_validation_error": _safe_validation_error(exc)})
    return deterministic_plan


def create_deterministic_query_plan(original_query: str, routing_result: RoutingResult) -> QueryPlan:
    warnings: list[str] = []
    tasks: list[AgentTask] = []
    missing_parameters: dict[str, list[str]] = {}
    sources = _ordered_sources(routing_result.selected_sources)

    for priority, source in enumerate(sources, start=1):
        task = _task_for_source(source, original_query, routing_result.routing_mode, priority)
        missing = missing_required_parameters(task)
        if missing:
            missing_parameters[source] = missing
            warnings.append(f"{source}: missing required parameter(s): {', '.join(missing)}.")
        tasks.append(task)

    confidence = planner_confidence(tasks, missing_parameters)
    return QueryPlan(
        original_query=original_query,
        routing_mode=routing_result.routing_mode,
        agent_tasks=tasks,
        warnings=warnings,
        missing_parameters=missing_parameters,
        planner_confidence=confidence,
        planner_provider="deterministic",
        planner_fallback_used=False,
    )


def is_deepseek_agent_parsing_enabled() -> bool:
    return os.getenv("DEEPSEEK_AGENT_PARSING_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}


def task_by_agent(query_plan: QueryPlan) -> dict[str, AgentTask]:
    return {task.agent_name: task for task in query_plan.agent_tasks}


def _task_for_source(source: str, query: str, routing_mode: str, priority: int) -> AgentTask:
    if source == "web_search":
        return _web_search_task(query, priority)
    if source == "finance":
        return _finance_task(query, priority)
    if source == "weather":
        return _weather_task(query, priority)
    if source == "maps":
        return _maps_task(query, priority)
    if source == "navigation":
        return _navigation_task(query, priority)
    if source == "local_rag":
        return _local_rag_task(query, routing_mode, priority)
    return AgentTask(
        agent_name=source,
        task_query=query,
        normalized_query=query,
        parameters={},
        priority=priority,
        required=False if source == "image_search" else True,
    )


def _web_search_task(query: str, priority: int) -> AgentTask:
    normalized = rewrite_web_query(query)
    parameters = {
        "topic": _web_topic(normalized),
        "freshness": _freshness(query),
    }
    return AgentTask(
        agent_name="web_search",
        task_query=normalized,
        normalized_query=normalized,
        parameters=parameters,
        priority=priority,
        required=True,
    )


def _finance_task(query: str, priority: int) -> AgentTask:
    ticker = extract_ticker(query)
    company = _company_for_ticker(ticker)
    normalized = f"{ticker} stock price" if ticker else "stock price"
    return AgentTask(
        agent_name="finance",
        task_query=normalized,
        normalized_query=normalized,
        parameters={"company": company, "ticker": ticker},
        priority=priority,
        required=True,
    )


def _weather_task(query: str, priority: int) -> AgentTask:
    location = extract_location(query)
    normalized_location = normalize_location(location) if location else None
    date_hint = extract_date_hint(query)
    if normalized_location:
        normalized = f"weather in {normalized_location} {date_hint}".strip()
    else:
        normalized = "weather"
    return AgentTask(
        agent_name="weather",
        task_query=normalized,
        normalized_query=normalized,
        parameters={"location": normalized_location, "date": date_hint},
        priority=priority,
        required=True,
    )


def _maps_task(query: str, priority: int) -> AgentTask:
    place_type, location = extract_place_query(query)
    location = _trim_after_live_instruction(location)
    normalized_location = normalize_location(location) if location else None
    normalized = f"Find {place_type} near {normalized_location}" if normalized_location else f"Find {place_type}"
    return AgentTask(
        agent_name="maps",
        task_query=normalized,
        normalized_query=normalized,
        parameters={"place_type": place_type, "location": normalized_location},
        priority=priority,
        required=True,
    )


def _trim_after_live_instruction(value: str | None) -> str | None:
    if not value:
        return value
    trimmed = re.split(
        r"(?i)\s+\band\b\s+(?:give|tell|get|show|what|how|directions|drive|route|distance|weather|stock|search)\b",
        value,
        maxsplit=1,
    )[0]
    return trimmed.strip(" ,") or value


def _navigation_task(query: str, priority: int) -> AgentTask:
    origin, destination = extract_route(query)
    normalized_origin = normalize_route_location(origin) if origin else None
    normalized_destination = normalize_route_location(destination) if destination else None
    if normalized_origin and normalized_destination:
        normalized = f"directions from {normalized_origin} to {normalized_destination}"
    else:
        normalized = "directions"
    return AgentTask(
        agent_name="navigation",
        task_query=normalized,
        normalized_query=normalized,
        parameters={"origin": normalized_origin, "destination": normalized_destination},
        priority=priority,
        required=True,
    )


def _local_rag_task(query: str, routing_mode: str, priority: int) -> AgentTask:
    normalized = rewrite_local_rag_query(query, routing_mode)
    return AgentTask(
        agent_name="local_rag",
        task_query=normalized,
        normalized_query=normalized,
        parameters={},
        priority=priority,
        required=True,
    )


def rewrite_web_query(query: str) -> str:
    extracted = _extract_web_search_clause(query)
    if extracted:
        return extracted

    cleaned = clean_search_query(query)
    cleaned = re.sub(r"(?i)\baccording to (?:the |my )?uploaded document\b[^,;.?!]*(?:,|\band\b)?", " ", cleaned)
    cleaned = re.sub(r"(?i)\b(?:tell|get|give|show)\s+me\b[^.?!,;]*\b(stock|share price|quote|earnings|weather|forecast|directions|route|restaurants?|places?)\b[^.?!,;]*", " ", cleaned)
    cleaned = re.sub(r"(?i)\band\b[^.?!,;]*\b(stock|share price|quote|earnings|weather|forecast|directions|route|restaurants?|places?)\b[^.?!,;]*", " ", cleaned)
    cleaned = re.sub(r"(?i)\b(weather|forecast)\s+in\s+[^.?!,;]+", " ", cleaned)
    cleaned = re.sub(r"(?i)\b(directions|route|drive)\s+from\s+.+?\s+to\s+[^.?!,;]+", " ", cleaned)
    cleaned = re.sub(r"(?i)\b(find|nearby)\s+[^.?!,;]*\b(restaurants?|coffee shops?|hospitals?|places?)\b[^.?!,;]*", " ", cleaned)
    cleaned = re.sub(r"(?i)\bwhat\s+are\s+future improvements\s+for\s+(.+)", r"latest \1 improvements", cleaned)
    cleaned = re.sub(r"(?i)\bfuture improvements\s+for\s+(.+)", r"latest \1 improvements", cleaned)
    cleaned = clean_search_query(cleaned)
    cleaned = simplify_search_query(cleaned) if len(cleaned.split()) > 6 else cleaned
    return cleaned or clean_search_query(query)


def _extract_web_search_clause(query: str) -> str | None:
    patterns = [
        r"(?i)\bsearch\s+(?:the\s+)?(?P<clause>(?:latest|recent|current)?\s*(?:news|updates?|articles?)\s+(?:about|on|for)\s+.+?)(?=,|\band\s+(?:check|tell|get|give|find|what|how|weather|stock|directions|route)\b|[.?!]|$)",
        r"(?i)\b(?:latest|recent|current)\s+news\s+(?:about|on|for)\s+(?P<topic>.+?)(?=,|\band\s+(?:check|tell|get|give|find|what|how|weather|stock|directions|route)\b|[.?!]|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, query)
        if not match:
            continue
        if "clause" in match.groupdict() and match.group("clause"):
            clause = match.group("clause")
        else:
            clause = f"latest news {match.group('topic')}"
        cleaned = clean_search_query(clause)
        cleaned = re.sub(r"(?i)\babout\b", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.")
        return cleaned or None
    return None


def rewrite_local_rag_query(query: str, routing_mode: str) -> str:
    if routing_mode != "hybrid":
        return query
    match = re.search(r"(?i)(according to (?:the |my )?uploaded document[^.?!]*[.?!]?)", query)
    if match:
        return match.group(1).strip(" ,")
    cleaned = re.split(r"(?i)\band\s+(?:latest|current|recent|weather|stock|finance|directions|find restaurants?)\b", query, maxsplit=1)[0]
    return cleaned.strip(" ,") or query


def normalize_location(location: str | None) -> str | None:
    return normalize_location_name(location)


def extract_date_hint(query: str) -> str | None:
    lowered = query.lower()
    if "tomorrow" in lowered:
        return "tomorrow"
    if "today" in lowered:
        return "today"
    return None


def _ordered_sources(sources: list[str]) -> list[str]:
    concrete = [source for source in sources if source != "hybrid"]
    seen = set()
    unique = [source for source in concrete if not (source in seen or seen.add(source))]
    return sorted(unique, key=lambda source: CONCRETE_AGENT_ORDER.index(source) if source in CONCRETE_AGENT_ORDER else 999)


def _company_for_ticker(ticker: str | None) -> str | None:
    if not ticker:
        return None
    for company, mapped_ticker in TICKER_MAP.items():
        if mapped_ticker == ticker:
            return company.title()
    return None


def _freshness(query: str) -> str | None:
    lowered = query.lower()
    if "latest" in lowered:
        return "latest"
    if "recent" in lowered:
        return "recent"
    if "current" in lowered:
        return "current"
    return None


def _web_topic(normalized_query: str) -> str | None:
    terms = [
        term
        for term in re.findall(r"[A-Za-z0-9]+", normalized_query)
        if term.lower() not in {"latest", "recent", "current", "news", "search", "web"}
    ]
    return " ".join(terms) if terms else None


def _task_has_missing_required_params(task: AgentTask) -> bool:
    return bool(missing_required_parameters(task))


def missing_required_parameters(task: AgentTask) -> list[str]:
    missing: list[str] = []
    if task.agent_name == "finance" and not task.parameters.get("ticker"):
        missing.append("ticker")
    if task.agent_name == "weather" and not task.parameters.get("location"):
        missing.append("location")
    if task.agent_name == "maps":
        if not task.parameters.get("place_type"):
            missing.append("place_type")
        if not task.parameters.get("location"):
            missing.append("location")
    if task.agent_name == "navigation":
        if not task.parameters.get("origin"):
            missing.append("origin")
        if not task.parameters.get("destination"):
            missing.append("destination")
    return missing


def planner_confidence(tasks: list[AgentTask], missing_parameters: dict[str, list[str]]) -> float:
    if not tasks:
        return 0.4
    missing_count = sum(len(values) for values in missing_parameters.values())
    confidence = 0.95 - (missing_count * 0.18)
    if len(tasks) >= 3 and missing_count:
        confidence -= 0.1
    if any(not task.normalized_query.strip() for task in tasks):
        confidence -= 0.15
    return round(max(0.1, min(0.95, confidence)), 2)


def _should_try_deepseek_fallback(plan: QueryPlan) -> bool:
    return (
        is_deepseek_agent_parsing_enabled()
        and bool(os.getenv("DEEPSEEK_API_KEY"))
        and (plan.planner_confidence < 0.75 or bool(plan.missing_parameters))
    )


def _safe_validation_error(exc: Exception) -> str:
    message = str(exc) or exc.__class__.__name__
    if len(message) > 240:
        return message[:237] + "..."
    return message
