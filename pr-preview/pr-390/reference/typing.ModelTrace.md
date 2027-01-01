# typing.ModelTrace

A NumPyro model trace: site name to the message of the site.

`typing.ModelTrace=Mapping[str, Mapping[str, Any]]`

The return value of `numpyro.handlers.trace(model).get_trace(...)`. A message holds, among others, `"type"`, `"fn"`, `"value"` and `"is_observed"`.
