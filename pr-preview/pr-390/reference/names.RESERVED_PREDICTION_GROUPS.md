# names.RESERVED_PREDICTION_GROUPS

The groups [predictions_to_datatree()](../reference/convert.predictions_to_datatree.md#numpyro_forecast.convert.predictions_to_datatree) always writes, so its `group` cannot name them.

`names.RESERVED_PREDICTION_GROUPS: Final[frozenset[str]] = frozenset({Group.OBSERVED_DATA, Group.CONSTANT_DATA})`
