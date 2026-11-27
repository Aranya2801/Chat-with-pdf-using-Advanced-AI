# Contributing

Issues and PRs are welcome.

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

Tests don't need an API key, a GPU or any model downloads; keep it that way (use the fake
embedder / scripted LLM in `tests/`). If a change affects retrieval or chunking, rerun
`scripts/run_benchmark.sh` (or `.ps1`) and include the before/after from `results/README.md` in the PR.
