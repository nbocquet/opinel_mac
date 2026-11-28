# Repository Guidelines

## Project Structure & Module Organization

Python project with no package layout: the modules sit at the repository root.
`opinel` is the shell launcher (it picks `.venv` or `.venv-mlx` from `--backend`) and runs
`opinel_mac.py`, the CLI (`doctor`, `download`, `generate`, `chat`, `serve`, `convert-mlx`).
Other root modules: `opinel_mlx.py` (MLX backend and server engine), `opinel_server.py`
(OpenAI-compatible HTTP layer), `opinel_channels.py`, `opinel_telegraphe.py`,
`opinel_speculative.py`, `opinel_verify.py`, `opinel_conversion.py`, `opinel_n8_mlx.py`,
`instructions.py` and `reliability.py`. Other directories: `tests/` (unittest), `scripts/`
(benchmarks, evaluations, checks, conversion), `benchmarks/`, `evaluation/`, and `vendor/`
(OVH Olala module). `models/` and `.cache/` are generated and ignored by Git. Documentation:
`README.md` (French) with its English twin `README.en.md`, `SUIVI.md` (technical log, in
French) and `CONTRIBUTING.md`.

## Build, Test, and Development Commands

`./opinel setup` (`opinel_setup.py`, standard library only) installs everything: two virtual
environments, `.venv` and `.venv-mlx`, built from the `requirements*.lock.txt` files, the weights
and the MLX conversion; see `README.md`. Run the CLI with `./opinel <command>`, for example
`./opinel chat --backend mlx` or `./opinel serve --backend mlx`. Run the unit tests in each environment:

```sh
.venv/bin/python -m unittest discover -s tests
.venv-mlx/bin/python -m unittest discover -s tests
```

To run one file, add a pattern, for example `-p 'test_server.py'` (OpenAI server). Tests that need
PyTorch or MLX are skipped when the library is missing. Inference scripts, GSM8K and benchmarks are
long: do not run them without being asked.

Use RTK by default for supported commands, such as `rtk git status`, `rtk git diff`, and `rtk rg`. Use native commands when RTK is unavailable, unsupported, or hides details needed for verification.

## Coding Style & Naming Conventions

Python. No formatter or linter is configured: follow the surrounding style. Use descriptive names, consistent indentation, and small modules with clear responsibilities. Avoid introducing competing formatting tools.

## Testing Guidelines

Tests use `unittest`, in `tests/test_*.py`; no coverage threshold is configured. Add tests for meaningful behavior and bug fixes, with names that describe the behavior verified. Update `README.md` and `README.en.md` together when documented behavior changes.

## Commit & Pull Request Guidelines

Write concise commit subjects in French, in the imperative, such as `Prend en charge les appels d'outils dans ./opinel serve`. One commit per validated step. `main` is protected: work on a topic branch and open a pull request. Keep changes focused. Pull requests should explain the purpose, summarize validation performed, link related issues when applicable, and include screenshots for visible interface changes.

## Security & Configuration

Never commit credentials or local secrets. When configuration becomes necessary, provide example values and document required environment variables. Exclude generated files and local configuration through `.gitignore`.
