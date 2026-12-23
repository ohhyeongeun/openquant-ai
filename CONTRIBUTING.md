# Contributing to OpenQuant AI

Thank you for your interest in contributing to **OpenQuant AI**!

## Development Setup

```bash
git clone https://github.com/ohhyeongeun/openquant-ai.git
cd openquant-ai
pip install -e ".[all]"
```

## Running Quality Checks

Before opening a pull request, please ensure all tests and lint checks pass:

```bash
pytest -v
ruff check src examples tests
```

## Contribution Guidelines

1. Keep the core package (`src/openquant/`) **pure-NumPy + Python stdlib** (no heavy mandatory dependencies).
2. Avoid lookahead bias in all features, cross-validation splits, and strategy implementations.
3. Add unit tests under `tests/` for any new quantitative method or bug fix.
4. Include clear docstrings explaining mathematical definitions and assumptions.
