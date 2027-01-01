# acf.acf()

Compute the empirical autocorrelation function up to `max_lag`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/acf.py#L103-L167)

``` python
acf.acf(
    y,
    max_lag,
)
```

The lag-$`k`$ autocorrelation of a series $`y_1, \ldots, y_T`$ with sample mean $`\bar{y}`$ is estimated with the biased normalization

``` math
\hat{\rho}_k =
\frac{\sum_{t=k+1}^{T} (y_t - \bar{y})(y_{t-k} - \bar{y})}
     {\sum_{t=1}^{T} (y_t - \bar{y})^2},
```

computed for all lags at once via the FFT of the centered series (the Wiener-Khinchin identity), so the cost is $`O(T \log T)`$ instead of $`O(T \, k_{\max})`$. The computation runs along the last axis and broadcasts over any leading batch axes.

## Parameters

`y: Real[ArrayLike, " *batch time"]`  
Time series with time on the last axis, shape `(*batch, time)`. NumPy arrays are accepted directly; integer counts are cast to the default float dtype (`float_view_resident()`). A series in a float narrower than `float32` (`float16`, `bfloat16`) is computed in `float32` and the result is cast back to its dtype. A CPU-committed series (`device="host"` draws with the CPU backend initialized, see [draw_posterior()](../reference/predictive.draw_posterior.md#numpyro_forecast.predictive.draw_posterior)) stays on the CPU; a pinned series, floating or integer, is copied back onto its own device first.

`max_lag: int`  
Largest lag to evaluate; must satisfy `1 <= max_lag < time`.

## Returns

`Float[Array, "*batch lags"]`  
Autocorrelations for lags `0, 1, ..., max_lag` (`max_lag + 1` values; lag `0` is identically `1.0`; all NaN for a constant series).

## Raises

`ValueError`  
If `max_lag` is not in `[1, time)`.

## Notes

A constant series has zero variance and no autocorrelation, so every lag, lag `0` included, is NaN (a `0 / 0`), with or without `jax.jit()`. The series is shifted by its first sample before centering, which makes a constant series exactly zero in floating point. NaN does not imply a constant series: a NaN or infinite sample also gives NaN at every lag, and in float32 a series whose deviations from the mean are near the underflow threshold (about `1e-19`) can give NaN or inaccurate values.

## References

Adapted from `numpyro.diagnostics.autocorrelation()`, itself adapted from the Stan implementation.
