# equity-risk-model

Risk attribution and optimisation using a multi-factor equity risk model.

Includes functionality to:
* Calculate risk, risk contributions and risk concentration measures
* Optimise a portfolio to be factor *neutral* or *tolerant*

The directory `notebooks` contains some jupyter notebooks which provide a
starting point to exploring and developing equity risk models. It is by no
means comprehensive, so the usual caveats apply.

## Development

Dependencies and the virtual environment are managed with
[uv](https://docs.astral.sh/uv/):

```shell
uv sync              # install the package and dev dependencies
uv sync --group notebooks  # also install notebook dependencies
```

Common tasks are defined with [poethepoet](https://poethepoet.natn.io/) and
run via `uv run poe <task>`:

| Task | Description |
| --- | --- |
| `lint` | Run ruff lint checks |
| `lint-fix` | Run ruff lint checks, applying fixes |
| `format` | Format the codebase with ruff |
| `format-check` | Check formatting without modifying files |
| `typecheck` | Run ty over the codebase |
| `test` | Run the test suite with coverage |
| `check` | Run lint, format-check, typecheck and test, in that order |

[pre-commit](https://pre-commit.com/) hooks run the same lint, format and
type checks (plus standard hygiene checks) before each commit:

```shell
uv run pre-commit install
```
