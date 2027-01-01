# datasets.load_victoria_electricity()

Load hourly Victoria (Australia) electricity demand and temperature.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/datasets.py#L174-L222)

``` python
datasets.load_victoria_electricity(cache_dir=None)
```

The series covers the first eight weeks of 2014, sampled hourly, from the Victoria electricity demand dataset used in the TensorFlow Probability structural-time-series case study and in Hyndman and Athanasopoulos' *Forecasting: Principles and Practice*. The original half-hourly data is downsampled to hourly by taking every other step.

The values are a small CSV that the wheel does not contain. A checkout or an editable install reads its copy in `numpyro_forecast/data`. Any other install downloads the file once from the GitHub repository into `cache_dir`: from the release tag of the installed version, then from `main` (for an install of a commit that is not released). A download is kept only when it matches the SHA-256 digest that the package pins. A cached file is used only while it matches, so a file that a later release changed is downloaded again. To load the data without a network connection, copy the file into `cache_dir`.

## Parameters

`cache_dir: str | Path | None = None`  
Directory of the downloaded CSV (default `~/.cache/numpyro_forecast/data`); created if missing. A checkout does not use it.

## Returns

`demand: Float[Array, " time 1"]`  
Hourly electricity demand (GW) with time at axis `-2` and a single observation dimension.

`temperature: Float[Array, " time"]`  
Hourly temperature (degrees Celsius), aligned with `demand`.

## Raises

`OSError`  
If the file cannot be downloaded (there is no network connection, or neither the release tag nor `main` has it) or the cache directory cannot be written.

`ValueError`  
If the file that was downloaded last does not match the pinned digest.
