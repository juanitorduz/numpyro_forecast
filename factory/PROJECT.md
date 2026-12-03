# Project notes for the factory

Every factory agent reads this file after `AGENTS.md` or `CLAUDE.md`. Keep it short: an agent reads all of it on every step.

## What this project is for

`numpyro_forecast` is a functional, JAX-native port of the ideas in Pyro's `pyro.contrib.forecast` (the `_future`-site trick, horizon bookkeeping, backtesting, `time_reparam`) for NumPyro users. It ships model building blocks (`innovations`, `markov_series`, `ssoe`, `predict`, `Horizon`), drivers (`draw_posterior`, `forecast`, `predict_in_sample`, `backtest`), metrics, the ArviZ export (`to_datatree`), VAR components and optional contrib modules (BlackJAX, dynestyx). A good change is small, typed, documented in NumPy style with great-docs markup, listed in `great-docs.yml` `reference:` when public, and follows every convention in `AGENTS.md`. Example notebooks under `docs/examples/` are in scope; inference engines and class hierarchies are not.

## Setting up a fresh worktree

```bash
uv sync --extra all
```

Commit with `uv run git commit -m "<message>"` so the prek git hook finds its tools in the project environment. The `no-commit-to-branch` hook refuses commits on `main`; work on a branch.

## Commands

- Lint the changed files: `uv run prek run --from-ref origin/main --to-ref HEAD` (ruff check and format, ty, file hygiene hooks). Type check the whole project: `uv run ty check`.
- Run one test file: `uv run pytest tests/test_models.py` (sequential; `make tests` runs the suite with `-n auto`). Select by marker with `-m "not slow"`.
- Docs: `make docs` (needs Quarto). A notebook is authored as a jupytext `py:percent` script and executed with `uv run jupytext --to notebook --execute docs/examples/<name>.py`; only the `.ipynb` is committed.

## Modeling hot spots

- Array layout: time at axis `-2`, observation dim at `-1`, batch to the left. A `(duration, 1)` predictor for `n` series is rejected by `forecast` and `to_datatree` (issue #259).
- Horizon sites: in-sample latents keep a fixed name, the forecast horizon uses a separate `_future` site (`names.future_site`). The drivers reject posterior keys that end in `_future`, contain `_future_` or are `forecast`; `predict_in_sample` and `to_datatree` drop `obs`. Library names come from `numpyro_forecast/names.py`, never literals (`tests/test_names.py`).
- Likelihood shift: `predict` (`shift_loc`) and `ssoe` add the noise location to the predictor, so the predictor is the mean only for mean-zero noise; it is the mode for `Gumbel` and `AsymmetricLaplace`, and `Cauchy` has no mean (`surgery.py`, the `shift_loc` docstring).
- Transforms: `time_reparam` (`reparam.py`) rotates the unconstrained value; for a constrained site the log density differs by the Jacobian of `biject_to(support)` and the `AutoDelta` MAP is the mode in the unconstrained space (issue #206). Haar/DCT names are literal and swapped relative to Pyro. Nesting raises; subsampled plates raise.
- Priors and recursions: `minnesota_prior` (`priors.py`) and `var_mean`/`var_step` (`var.py`) share only the `(lags, obs, obs)` coefficient layout and never import each other.
- Randomness and devices: `rng_key` is the first positional argument everywhere; the drivers jit per call; `device="host"` returns `Array | np.ndarray` (contract on `draw_posterior`, `offload.py`). Chunking changes the draws.
- Metrics (CRPS, MASE scaling) live in `metrics.py`, backtesting in `evaluate.py`, which passes every result through `scalar_metric_value` (`validation.py`); the dynestyx block (`contrib/dynestyx.py`) depends on private dynestyx state pinned by a canary test.
- Runtime type checks: the jaxtyping import hook with beartype checks every package function; nested functions need `@no_type_check` (issue #235). NumPy scalars convert with `operator.index`, never `int()`.
- Slow tests: tests marked `slow`; leave them out of a test scope (`-m "not slow"`) unless the change needs them.
