# surgery.slice_time()

Slice an elementwise distribution along the time axis `-2`.

Usage

[Source](https://github.com/juanitorduz/numpyro_forecast/blob/0.5.1/numpyro_forecast/surgery.py#L255-L296)

``` python
surgery.slice_time(
    noise_dist,
    index,
)
```

The default implementation handles registered elementwise families (empty `event_shape`, `batch_shape` ending in `(time, obs)`; e.g. `Normal`, `StudentT`, `Poisson`) by slicing each broadcast parameter. Truncated and masked wrappers slice their base and their broadcast bounds or mask. An `ExpandedDistribution` slices its base only when the base has a non-broadcast time axis, then rebuilds the requested sliced batch shape. Correlated families register a dedicated dispatch instead: a `MultivariateNormal` over time slices its time axis and keeps its layout, so the event `(time, 1)` returned by [shift_loc()](../reference/surgery.shift_loc.md#numpyro_forecast.surgery.shift_loc) stays `(steps, 1)` and a bare `(time,)` event stays `(steps,)`. Every `MultivariateNormal` event is read as time, so one across the series of a panel gets its series sliced (see [shift_loc()](../reference/surgery.shift_loc.md#numpyro_forecast.surgery.shift_loc)).

## Parameters

`noise_dist: dist.Distribution`  
The distribution to slice.

`index: slice`  
A `slice` applied to the time axis `-2` of the batch shape.

## Returns

`dist.Distribution`  
The same distribution family restricted to the selected time steps.

## Raises

`NotImplementedError`  
If `noise_dist` is not a registered elementwise family (and has no dedicated dispatch).
