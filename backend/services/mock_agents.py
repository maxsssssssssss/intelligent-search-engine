from backend.schemas import AgentResult


def run_mock_agents(query: str, agent_names: list[str]) -> list[AgentResult]:
    return [
        AgentResult(
            agent_name=agent_name,
            content=f"Mock result from {agent_name} for query: {query}",
            sources=[],
            confidence=0.75,
        )
        for agent_name in agent_names
    ]
