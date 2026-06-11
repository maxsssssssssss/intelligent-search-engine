# Evaluation

Phase 8 adds a lightweight local evaluation runner for the Intelligent Search Engine.

Start the backend first:

```bash
python -m uvicorn backend.main:app --reload
```

Run evaluation:

```bash
python eval/run_eval.py --repeat 2
```

Useful options:

- `--api-url http://127.0.0.1:8000`
- `--repeat 2`
- `--bypass-cache`
- `--output-dir eval/results`
- `--query-file eval/test_queries.json`
- `--timeout 60`
- `--upload-sample-doc`

Outputs are written to:

- `eval/results/latest_results.json`
- `eval/results/latest_summary.md`
- `eval/results/latest_results.csv`

Metrics include routing accuracy, partial routing score, agent status counts, cache hit rate, latency summaries, partial-result behavior, and synthesis metadata. Real API-backed metrics depend on local `.env` keys, network availability, and a running backend. Tests use mocked responses and do not require real API keys.
