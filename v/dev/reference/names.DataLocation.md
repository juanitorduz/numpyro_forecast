# names.DataLocation

Where the dataset files of `numpyro_forecast.datasets` live in the repository.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.6.0/numpyro_forecast/names.py#L154-L181)

``` python
names.DataLocation()
```

The wheel does not contain the files, so [load_victoria_electricity()](../reference/datasets.load_victoria_electricity.md#numpyro_forecast.datasets.load_victoria_electricity), [load_us_inflation()](../reference/datasets.load_us_inflation.md#numpyro_forecast.datasets.load_us_inflation) and [load_state_employment()](../reference/datasets.load_state_employment.md#numpyro_forecast.datasets.load_state_employment) download them from the repository. A released wheel downloads by these values for as long as it is installed.

## Attributes

`REPOSITORY: Final`  
`"https://raw.githubusercontent.com/juanitorduz/numpyro_forecast/"`, the root of the raw file URLs of the repository; a git ref follows it.

`FOLDER: Final`  
`"numpyro_forecast/data/"`, the folder of the dataset files from the root of the repository. A checkout and the sdist have it; the wheel has no entry under it.

`URL: Final`  
`REPOSITORY`, `"{ref}/"`, `FOLDER` and `"{name}"` joined: the `str.format` template of the download URL of the file `name` at the git ref `ref`.
