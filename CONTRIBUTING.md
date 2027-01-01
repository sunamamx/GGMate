# Contributing to GGMate

Thank you for your interest in contributing to **GGMate**! We welcome bug reports, documentation improvements, new plugins, and platform adapters.

## License & Compliance (Apache-2.0)

GGMate is licensed under the **Apache License 2.0**.

- All contributions are submitted under the Apache-2.0 license.
- **Dependency license policy**: Do not introduce GPL/AGPL-licensed dependencies into the core package. Prefer permissive licenses (MIT, BSD, Apache-2.0).
- **Security & anti-abuse**:
  - Never bypass CAPTCHAs, Geetest challenges, or platform rate limits.
  - Never log plaintext user cookies, API keys, or secrets.
  - Any plugin tool accessing user bindings, cookies, or personal state **must** read caller identity strictly from the runtime-injected `ToolContext`, never from LLM-generated arguments.

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Coding Standards

- **Python version**: 3.12+ with full type annotations (`from __future__ import annotations`).
- **Async-first**: Use `async def`, `httpx.AsyncClient`, and SQLAlchemy 2.0 async sessions. Avoid blocking I/O on the event loop.
- **Linting & formatting**: We use `ruff` with `line-length = 100` and rules `E, F, I, UP, B, SIM`.

Run the linter before committing:

```bash
ruff check src tests
```

## Testing Standards

- All unit and integration tests **must run 100% offline** (no real network calls, no real LLM or HoYoverse API calls).
- Use `httpx.MockTransport` for HTTP mocks, `sqlite+aiosqlite:///:memory:` for database tests, and custom in-memory adapters for `EventBus` assertions.
- Run the full test suite:

```bash
pytest -v
```

## Pull Request Workflow

1. Fork the repository and create a feature branch (`git checkout -b feat/my-plugin`).
2. Keep changes focused and modular.
3. Add or update unit tests covering your changes.
4. Ensure both `ruff check src tests` and `pytest -v` pass with zero errors.
5. Open a Pull Request describing the motivation, behavior changes, and verification steps.
