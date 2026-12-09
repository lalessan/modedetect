# Training vs Prediction

The pipeline behaves differently during `fit()` and `predict()`. This document summarizes the key differences.

## Overview

| Aspect | fit() | predict() |
|--------|-------|-----------|
| Labels required | Yes | No |
| Temporal gaps | Drop entire trip | Split into sub-trips |
| Speed outliers | Remove entire trip (per-mode threshold) | Remove individual points (global threshold) |
| Stationary trips | Dropped (non-walking, range < 150m) | Kept |
| Multi-modal trips | Filtered out for training | Segmented via PELT |
| JS divergence | Computed (selects optimal percentiles) | Uses stored selection |
| Speed thresholds | Computed from data (99th pct per mode) | Uses stored thresholds |
| Checkpointing | Supported | Not supported |

## Temporal Gap Handling

A temporal gap is a pause longer than `gap_threshold_s` (default: 300 seconds) between consecutive GPS points within a trip.

**Training (`fit()`):** the entire trip is dropped. The rationale is that gaps indicate missing data — the trip's motion profile is unreliable, and the label may not reflect the actual travel during the gap.

**Prediction (`predict()`):** the trip is split at each gap into sub-trips with new keys (`{original_key}__0`, `{original_key}__1`, ...). Each sub-trip is classified independently.

## Speed Outlier Filtering

GPS data sometimes contains erroneous speed readings (e.g., GPS jumps, tunnels, indoor reflections).

**Training (`fit()`):** computes the 99th percentile speed for each mode (e.g., WALKING: 6.2 m/s, CAR: 38.5 m/s). Removes entire trips where any GPS point exceeds the per-mode threshold. The thresholds are stored in the model artifact.

**Prediction (`predict()`):** uses the maximum threshold across all modes as a global speed ceiling. Iteratively removes individual GPS points exceeding this ceiling, recomputing speed from the new consecutive points after each pass (up to 10 iterations). This iterative approach is needed because removing a jump point makes its neighbours adjacent, and their implied speed may now also exceed the ceiling.

## Stationary Trip Filter

**Training only.** Non-walking trips whose GPS points never go further than `max_range_threshold_m` (default: 150m) from the trip centroid are dropped. These are typically parked cars with GPS drift — the GPS wanders but the vehicle never moved.

This filter is not applied during prediction because:
1. We don't know the mode yet (can't distinguish walking from stationary car).
2. Very short trips within a small area are still valid predictions.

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

Prediction does not use checkpoints — features are computed fresh each time. For large-scale prediction, the `examples/predict_copenhagen.py` script implements its own checkpointing at a higher level (after GPS cleaning, after feature extraction).
