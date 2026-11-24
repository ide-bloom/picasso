# Contributing

Thanks for helping. Bug reports, engine coverage on new hardware, and new task adapters are all welcome.

## Setup

```powershell
git clone https://github.com/ide-bloom/picasso
cd picasso
uv sync
uv run pytest
```

For the Windows ML worker, install the .NET 10 SDK, then:

```powershell
cd winml
dotnet test --solution Picasso.WinML.slnx
cd ..
uv run picasso engines --install winml   # lets tests/test_winml.py run
```

## Checks (CI runs all of them)

```powershell
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy
uv run pytest
uv run pip-audit --skip-editable
```

- Set `PICASSO_TEST_NETWORK=1` to also run the test that builds two isolated engine environments with `uv`.
- On Linux and macOS, the Windows ML worker still builds (`EnableWindowsTargeting=true`), but its tests only run on Windows.

## Guidelines

- Full type hints. `mypy --strict` must stay clean. Use pydantic models for every external format and for the worker protocol.
- No bare `except`. Catch the narrowest exception, and explain any broad catch in a comment.
- Seed every random choice from the run seed, and record it in the results.
- Document every new metric or threshold in `docs/metrics.md`, with its formula.
- Comments explain *why*, not *what*.
- Tests use the synthetic models in `tests/synthetic.py`. Do not commit downloaded models, engine environments or run data.
- Keep the README and `docs/` in step with real behavior.
- Add an entry under *Unreleased* in `CHANGELOG.md`.

## Releasing

1. Bump `__version__` in `src/picasso/__init__.py` and `<Version>` in `winml/src/Picasso.WinML/Picasso.WinML.csproj`.
2. Move the *Unreleased* changelog entries into a new version section.
3. Tag `vX.Y.Z` and push the tag. The release workflow does the rest.
