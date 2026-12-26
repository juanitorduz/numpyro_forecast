# datasets.load_us_inflation()

Load quarterly US inflation for CPI, core CPI, PCE and core PCE.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.6.0/numpyro_forecast/datasets.py#L251-L300)

``` python
datasets.load_us_inflation(cache_dir=None)
```

The CSV holds quarterly averages of the monthly, seasonally adjusted price indexes `CPIAUCSL` (CPI, all items), `CPILFESL` (CPI less food and energy), `PCEPI` (PCE price index) and `PCEPILFE` (PCE less food and energy) from FRED, downloaded on 2026-11-08 by `scripts/build_us_inflation_csv.py`. The levels run from 1959Q1 to 2026Q3, the last quarter with three published months for every series. They are revised data as published at that date, not real-time vintages. The BLS published no CPI for October 2025 (the federal government shutdown of 2025), so that month of the two CPI series is the geometric mean of September and November 2025 before the quarterly average, the approximation the BLS uses for that month in its seasonal adjustment. The BLS also carried the October 2025 rents forward, so the rent and owners' equivalent rent indexes count no rent change for that month until the April 2026 index catches up (questions 2, 8 and 12 of the [BLS shutdown FAQ](https://www.bls.gov/cpi/additional-resources/2025-federal-government-shutdown-impact-cpi-faq.htm)). The loader turns the levels into annualized quarterly log rates in percent, $`400 \, (\log P_t - \log P_{t-1})`$, so the rates start in 1959Q2. All four series are public domain (FRED tag *Public Domain: Citation Requested*; sources BLS and BEA).

The wheel does not contain the CSV: [load_victoria_electricity()](../reference/datasets.load_victoria_electricity.md#numpyro_forecast.datasets.load_victoria_electricity) describes where the file comes from and when it is downloaded.

## Parameters

`cache_dir: str | Path | None = None`  
Directory of the downloaded CSV (default `~/.cache/numpyro_forecast/data`); created if missing. A checkout does not use it.

## Returns

`USInflation`  
The rates `(quarters, measures)` as `float32`, the quarter dates and the measure names, core PCE last.

## Raises

`OSError`  
If the file cannot be downloaded (there is no network connection, or neither the release tag nor `main` has it) or the cache directory cannot be written.

`ValueError`  
If the file that was downloaded last does not match the pinned digest.
