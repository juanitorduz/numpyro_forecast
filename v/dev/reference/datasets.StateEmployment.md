# datasets.StateEmployment

Monthly employment growth for the 50 US states and the District of Columbia.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/datasets.py#L316-L335)

``` python
datasets.StateEmployment()
```

## Attributes

`growth: Float[Array, " months states"]`  
Annualized month-on-month log growth of total nonfarm employment in percentage points, $`1200 \, (\log E_t - \log E_{t-1})`$, shape `(months, states)` with time at axis `-2`.

`dates: np.ndarray`  
First day of the month of each growth rate as `datetime64[D]`, starting at 1990-02-01.

`states: tuple[str, …]`  
Two-letter postal codes of the columns of `growth`, in alphabetical order (`"AK"`, `"AL"`, …, `"WY"`), the District of Columbia as `"DC"`.
