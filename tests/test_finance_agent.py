from backend.agents.finance_agent import FinanceAgent, extract_ticker


class FakeResponse:
    def __init__(self, data, status_code: int = 200) -> None:
        self.data = data
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.data


def test_finance_agent_extracts_common_tickers() -> None:
    assert extract_ticker("What is Apple's stock price?") == "AAPL"
    assert extract_ticker("What is Tesla's stock price?") == "TSLA"
    assert extract_ticker("What are Nvidia earnings?") == "NVDA"
    assert extract_ticker("Microsoft stock") == "MSFT"
    assert extract_ticker("Alphabet revenue") == "GOOGL"


def test_finance_agent_missing_api_key_returns_graceful_result() -> None:
    agent = FinanceAgent(api_key="")

    results = agent.search("What is Apple's stock price?")

    assert len(results) == 1
    assert results[0].agent_name == "finance"
    assert results[0].source_type == "finance"
    assert "ALPHA_VANTAGE_API_KEY" in results[0].error


def test_finance_agent_returns_quote_with_mocked_http() -> None:
    def fake_get(url, params=None, timeout=15):
        assert params["function"] == "GLOBAL_QUOTE"
        assert params["symbol"] == "AAPL"
        assert params["apikey"] == "test-key"
        return FakeResponse(
            {
                "Global Quote": {
                    "05. price": "195.1200",
                    "09. change": "1.2300",
                    "10. change percent": "0.634%",
                }
            }
        )

    agent = FinanceAgent(http_get=fake_get, api_key="test-key")

    results = agent.search("What is Apple's stock price?")

    assert len(results) == 1
    assert results[0].agent_name == "finance"
    assert results[0].source_type == "finance"
    assert "AAPL latest quote: $195.12" in results[0].snippet
    assert results[0].error is None


def test_finance_agent_reads_alpha_vantage_key_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "env-alpha-key")

    def fake_get(url, params=None, timeout=15):
        assert params["apikey"] == "env-alpha-key"
        return FakeResponse(
            {
                "Global Quote": {
                    "05. price": "195.1200",
                    "09. change": "1.2300",
                    "10. change percent": "0.634%",
                }
            }
        )

    agent = FinanceAgent(http_get=fake_get)

    results = agent.search("What is Apple's stock price?")

    assert results[0].error is None
