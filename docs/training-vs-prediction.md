# Training vs Prediction

The pipeline behaves differently during `fit()` and `predict()`. This document summarizes the key differences.

## Overview

With the default settings, `fit()` and `predict()` prepare GPS in the same way: the same label-free cleaning, the same speed (computed from coordinates), and no filter that runs on only one side.

| Aspect | fit() | predict() |
|--------|-------|-----------|
| Labels required | Yes | No |
| Label-free cleaning (`clean_gps`, on by default) | Applied | Applied identically |
| Speed | Computed from coordinates | Computed from coordinates |
| Temporal gaps | Trip kept; handled within motion features | Same¹ |
| Speed outliers | Trips kept² | Points kept¹ |
| Stationary trips | Dropped by the cleaning (all modes)² | Dropped by the cleaning (all modes) |
| Multi-modal trips | Filtered out for training | Segmented via PELT |
| JS divergence | Computed (selects optimal percentiles) | Uses stored selection |
| Speed thresholds | Computed from data (99th pct per mode) | Used only with `predict_speed_ceiling=True` |
| Checkpointing | Supported | Not supported |

¹ With `predict_split_gaps=True` / `predict_speed_ceiling=True`, prediction splits trips at gaps / removes points above a global speed ceiling.
² With `fit_label_filters=True`, training removes trips with a point above their mode's speed threshold, and non-walking trips with range < 150 m.

These switches restore the behaviour before 0.2.0 (see [configuration.md](configuration.md#defaults-before-020)). Models saved before 0.2.0 load with it automatically. On NetMob25 (held-out people), the new defaults raised macro F1 from 0.67 to 0.79. Metro recall alone went from 0.27 to 0.71 once the prediction-only gap split and speed ceiling were turned off.

## Label-Free Cleaning

With `clean_gps=True` (the default), the same cleaning (spike fix, thinning, stationary and unreliable trip removal, and optionally the zigzag fix) is applied in `fit()` and `predict()`, before any other filtering. It uses no labels, so training data is cleaned exactly like the data the model is later applied to. With `fit_label_filters=False` (the default), it replaces the two label-based training filters, so that training and prediction trips are selected by the same rules. See [pipeline.md](pipeline.md#label-free-gps-cleaning) for the individual steps.

## Temporal Gap Handling

A temporal gap is a pause longer than `gap_threshold_s` (default: 300 seconds) between consecutive GPS points within a trip.

**Training (`fit()`):** the trip is kept. Gaps are handled inside the motion feature extraction, which splits each trip into internal segments at gaps and never computes speed, acceleration or bearing across a gap. The trip keeps its single label.

**Prediction (`predict()`):** the same; the trip is kept whole. With `predict_split_gaps=True`, the trip is instead split at each gap into sub-trips with new keys (`{original_key}__0`, `{original_key}__1`, ...), each classified independently. This cuts metro and rail trips at tunnel gaps, which the model never saw in training.

## Speed Outlier Filtering

GPS data sometimes contains erroneous speed readings (e.g., GPS jumps, tunnels, indoor reflections).

By default, no speed filter runs in either `fit()` or `predict()`. Trips with impossible speeds are removed by the label-free cleaning (`clean_max_speed_kmh`, 500 km/h), and isolated spikes are corrected by its spike fix.

**Training (`fit()`):** computes the 99th percentile speed for each mode (e.g., WALKING: 6.2 m/s, CAR: 38.5 m/s) and stores the thresholds in the model artifact. With `fit_label_filters=True`, it also removes entire trips where any GPS point exceeds the per-mode threshold.

**Prediction (`predict()`, only with `predict_speed_ceiling=True`):** uses the maximum threshold across all modes as a global speed ceiling. Iteratively removes individual GPS points exceeding this ceiling, recomputing speed from the new consecutive points after each pass (up to 10 iterations). This iterative approach is needed because removing a jump point makes its neighbours adjacent, and their implied speed may now also exceed the ceiling. If any points were removed, trips that became too short or too brief are dropped and all motion features (speed, acceleration, jerk, bearing) are recomputed from the remaining points, as in `fit()`.

## Stationary Trip Filter

**Training only, with `fit_label_filters=True`** (off by default). Non-walking trips whose GPS points never go further than `max_range_threshold_m` (default: 150m) from the trip centroid are dropped. These are typically parked cars with GPS drift — the GPS wanders but the vehicle never moved.

This filter is not applied during prediction because:
1. We don't know the mode yet (can't distinguish walking from stationary car).
2. Very short trips within a small area are still valid predictions.

By default, the label-free cleaning's own stationary filter (`clean_stationary_m`, 150 m) is used instead. It drops such trips for all modes, in both training and prediction.

## Multi-Modal Trip Handling

**Training:** auto-detects multi-modal label columns (`mode_1`, `mode_2`, ...). If found, filters multi-modal trips out of the training set. Only single-modal trips are used to train the classifier, because mixed GPS signals from multiple modes within one trip would confuse the per-trip feature statistics.

**Prediction:** when `segment=True`, PELT change-point detection segments each trip into contiguous segments, and each segment is classified independently. The segmentation signal uses speed, bearing rate, and binary route signals (from OSM) — no labels are needed.

## Percentile Selection

**Training:** Jensen-Shannon divergence is computed across all mode pairs for each percentile column. The single best percentile per motion feature is selected (e.g., `SPEED_P95` might be more discriminative than `SPEED_P50`). The same selection is applied to stop distance percentiles.

**Prediction:** the selection stored in the model artifact is used. Only the selected percentile columns are computed and merged into the feature matrix.

## Infrastructure Features

GTFS and OSM data must be available at prediction time to compute infrastructure features. If the model was trained with infrastructure features but they are not available during prediction, those features will be filled with zeros (via `reindex(fill_value=0)`). This may degrade accuracy for motorized modes that rely on stop proximity and route matching.

To re-configure paths after loading a model:

```python
model = ModeDetector.load("model.zip")
model.config.gtfs_dir = Path("local/gtfs/")
model.config.osm_routes_dir = Path("local/osm_routes/")
predictions = model.predict(gps_df, segment=True)
```

## Checkpointing

Checkpointing is only supported during `fit()`. When `checkpoint_dir` is set, expensive intermediate results (motion features, stop features, route features) are saved as parquet files. On re-runs, the pipeline loads checkpoints instead of recomputing.

Checkpoints are validated:
- Stop feature checkpoints are invalidated if they lack expected percentile columns.
- Per-point BallTree caches include a config hash (radii + stop count) to detect configuration changes.
- If the number of GPS points changes, caches are recomputed.

Prediction does not use checkpoints — features are computed fresh each time. For large-scale prediction, save intermediate results yourself (e.g. after GPS cleaning and after feature extraction) or predict in batches of trips.
