# Package Info

## Runtime Dependencies

| Package     | Version Constraint | Last Published | PyPI |
|-------------|--------------------|----------------|------|
| `arviz`     | `>=1.2.0`          | 2026-08-11     |      |
| `beartype`  | `>=0.22`           | 2026-10-11     |      |
| `equinox`   | `>=0.13`           | 2026-05-05     |      |
| `jaxtyping` | `>=0.3.11`         | 2026-06-13     |      |
| `numpyro`   | `>=0.22.0`         | 2026-09-18     |      |

## Optional Dependencies

### `all`

Includes the [`blackjax`](#blackjax), [`dataframes`](#dataframes), [`dev`](#dev), [`docs`](#docs), [`dynestyx`](#dynestyx) and [`optax`](#optax) groups.

### `all_cuda`

Includes the [`blackjax`](#blackjax), [`cuda`](#cuda), [`dataframes`](#dataframes), [`dev`](#dev), [`docs`](#docs), [`dynestyx`](#dynestyx) and [`optax`](#optax) groups.

### `blackjax`

| Package    | Version Constraint | Last Published | PyPI |
|------------|--------------------|----------------|------|
| `blackjax` | `<2,>=1.6`         | 2026-10-02     |      |

### `cuda`

| Package | Version Constraint | Environment Marker | Last Published | PyPI |
|----|----|----|----|----|
| `jax[cuda12]` | -- | `sys_platform == "linux"` | 2026-11-18 |  |

### `dataframes`

| Package  | Version Constraint | Last Published | PyPI |
|----------|--------------------|----------------|------|
| `pandas` | `>=2.2`            | 2026-11-30     |      |
| `polars` | `>=1.0`            | 2026-11-24     |      |

### `dev`

| Package           | Version Constraint | Last Published | PyPI |
|-------------------|--------------------|----------------|------|
| `graphviz`        | `>=0.20`           | 2025-06-15     |      |
| `matplotlib`      | `<3.11,>=3.8`      | 2026-09-11     |      |
| `ipykernel`       | `>=6.29`           | 2026-09-29     |      |
| `jupytext`        | `>=1.16`           | 2026-12-06     |      |
| `nbmake`          | `>=1.5`            | 2024-12-23     |      |
| `prek`            | `>=0.4.5`          | 2026-12-07     |      |
| `preliz`          | `>=0.16`           | 2026-09-07     |      |
| `pytest-cov`      | `>=5.0`            | 2026-03-21     |      |
| `pytest-split`    | `>=0.10`           | 2026-02-03     |      |
| `pytest-xdist`    | --                  | 2025-07-01     |      |
| `pytest`          | `>=8.0`            | 2026-10-27     |      |
| `ruff`            | `==0.17.6`         | 2026-12-10     |      |
| `ty`              | `==1.3.0`          | 2026-12-10     |      |
| `optax`           | `>=0.2`            | 2026-11-11     |      |
| `blackjax`        | `<2,>=1.6`         | 2026-10-02     |      |
| `huggingface-hub` | `>=1.22.0`         | 2026-12-10     |      |
| `scikit-learn`    | `>=1.6`            | 2026-12-09     |      |

### `docs`

Includes the [`dynestyx`](#dynestyx) group.

| Package      | Version Constraint | Last Published | PyPI |
|--------------|--------------------|----------------|------|
| `great-docs` | `==0.18.0`         | 2026-12-07     |      |

### `dynestyx`

| Package    | Version Constraint | Last Published | PyPI |
|------------|--------------------|----------------|------|
| `dynestyx` | `<0.10,>=0.9.0`    | 2026-12-08     |      |

### `optax`

| Package | Version Constraint | Last Published | PyPI |
|---------|--------------------|----------------|------|
| `optax` | `>=0.2`            | 2026-11-11     |      |

## Summary

- **Requires:** Python `>=3.12`
- **Runtime Dependencies:** 5
- **Optional Dependencies:** 9 groups (22 unique packages)
- **Total unique dependencies:** 27
