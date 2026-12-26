# optional.require()

Import an optional dependency, or raise a targeted `ImportError`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.6.0/numpyro_forecast/optional.py#L14-L54)

``` python
optional.require(
    module,
    *,
    extra,
)
```

Optional features (data, dataframes, dynestyx, optax) live behind `pyproject` extras and are never imported at package import time. This helper imports the backing module lazily at first use and, when it is missing, raises an `ImportError` naming the exact `pip install` invocation that provides it.

## Parameters

`module: str`  
The importable module name (e.g. `"pandas"`).

`extra: str`  
The `numpyro_forecast` extra that installs it (e.g. `"dataframes"`).

## Returns

`ModuleType`  
The imported module.

## Raises

`ImportError`  
If `module` or one of its parent packages is not installed, with an actionable install hint. An import error raised inside an installed module, including a missing transitive dependency, is preserved.
