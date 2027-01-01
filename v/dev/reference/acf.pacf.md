# acf.pacf()

Compute the empirical partial autocorrelation function up to `max_lag`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/acf.py#L170-L232)

``` python
acf.pacf(
    y,
    max_lag,
)
```

The lag-$`k`$ partial autocorrelation is the correlation between $`y_t`$ and $`y_{t-k}`$ after removing the linear effect of the intermediate observations $`y_{t-1}, \ldots, y_{t-k+1}`$; it equals the last coefficient $`\phi_{kk}`$ of the best linear predictor of order $`k`$. The coefficients are obtained from the empirical autocorrelations (see [acf()](../reference/acf.acf.md#numpyro_forecast.acf.acf)) with the Durbin-Levinson recursion

``` math
\phi_{kk} =
\frac{\hat{\rho}_k - \sum_{j=1}^{k-1} \phi_{k-1,j}\, \hat{\rho}_{k-j}}
     {1 - \sum_{j=1}^{k-1} \phi_{k-1,j}\, \hat{\rho}_j}.
```

The recursion runs along the last axis and broadcasts over any leading batch axes.

## Parameters

`y: Real[ArrayLike, " *batch time"]`  
Time series with time on the last axis, shape `(*batch, time)`. NumPy arrays are accepted directly; integer counts are cast to the default float dtype (`float_view_resident()`). A series in a float narrower than `float32` (`float16`, `bfloat16`) is computed in `float32` and the result is cast back to its dtype. A CPU-committed series (`device="host"` draws with the CPU backend initialized, see [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)) stays on the CPU; a pinned series, floating or integer, is copied back onto its own device first.

`max_lag: int`  
Largest lag to evaluate; must satisfy `1 <= max_lag < time`.

## Returns

`Float[Array, "*batch lags"]`  
Partial autocorrelations for lags `0, 1, ..., max_lag` (`max_lag + 1` values; lag `0` is identically `1.0`; all NaN for a constant series).

## Raises

`ValueError`  
If `max_lag` is not in `[1, time)`.

## Notes

A constant series gives NaN at every lag, as in [acf()](../reference/acf.acf.md#numpyro_forecast.acf.acf); a near-deterministic series can overflow the recursion (the denominator above approaches zero) and produce infinities or NaNs.

## References

James Durbin (1960). "The Fitting of Time-Series Models". *Revue de l'Institut International de Statistique*.
