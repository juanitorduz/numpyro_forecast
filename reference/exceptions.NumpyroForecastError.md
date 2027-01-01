# exceptions.NumpyroForecastError

Base class for all deliberate `numpyro_forecast` errors.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.7.0/numpyro_forecast/exceptions.py#L19-L35)

``` python
exceptions.NumpyroForecastError(message=None)
```

Subclasses may set `default_message`; instantiating without arguments then carries that message, and a positional message overrides it.

## Parameters

`message: str | None = None`  
Optional explicit message; defaults to the class `default_message`.
