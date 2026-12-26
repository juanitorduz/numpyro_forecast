# datasets.load_state_employment()

Load monthly employment growth for the 50 US states and the District of Columbia.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.6.0/numpyro_forecast/datasets.py#L325-L366)

``` python
datasets.load_state_employment(cache_dir=None)
```

The CSV holds the monthly, seasonally adjusted level of total nonfarm employment (thousands of persons) in each state from the BLS Current Employment Statistics, state and area, downloaded from FRED (series `<postal code>NA`, for example `CANA`) on 2026-11-09 by `scripts/build_state_employment_csv.py`. The levels run from 1990-01 to 2026-09, the last month published for every state, as revised data at that date, not real-time vintages. The loader turns the levels into annualized monthly log growth rates in percentage points, $`1200 \, (\log E_t - \log E_{t-1})`$, the transformation of Müller and Watson (2026), so the growth rates start in 1990-02. The series are public domain (FRED tag *Public Domain: Citation Requested*; source BLS).

The wheel does not contain the CSV: [load_victoria_electricity()](../reference/datasets.load_victoria_electricity.md#numpyro_forecast.datasets.load_victoria_electricity) describes where the file comes from and when it is downloaded.

## Parameters

`cache_dir: str | Path | None = None`  
Directory of the downloaded CSV (default `~/.cache/numpyro_forecast/data`); created if missing. A checkout does not use it.

## Returns

`StateEmployment`  
The growth rates `(months, states)` as `float32`, the month dates and the postal codes of the columns.

## Raises

`OSError`  
If the file cannot be downloaded (there is no network connection, or neither the release tag nor `main` has it) or the cache directory cannot be written.

`ValueError`  
If the file that was downloaded last does not match the pinned digest.
