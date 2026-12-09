# Configuration Reference

All parameters are set via `ModeDetectConfig`. Every parameter has a sensible default — only paths to external data need to be set explicitly.

```python
from modedetect import ModeDetectConfig
from pathlib import Path

config = ModeDetectConfig(
    gtfs_dir=Path("data/gtfs/"),
    osm_routes_dir=Path("data/osm_routes/"),
)
```

## Column Mapping

Adapt to your dataset's column names. Defaults match the NetMob25 format.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `col_latitude` | str | `"latitude"` | Latitude column |
| `col_longitude` | str | `"longitude"` | Longitude column |
| `col_timestamp` | str | `"timestamp"` | Timestamp column |
| `col_trip_key` | str | `"trip_key"` | Trip identifier column |
| `col_speed_kmh` | str \| None | `"speed_kmh"` | GPS-reported speed column. Set to `None` to compute speed from coordinates. |
| `col_main_mode` | str | `"main_mode"` | Transport mode label column (only needed for `fit()`) |

## Mode Consolidation

Controls how mode labels are remapped and filtered before training.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mode_remap` | dict | `{"PRIV_CAR_DRIVER": "CAR", "PRIV_CAR_PASSENGER": "CAR", "LIGHT_COMM_VEHICLE": "CAR", "TAXI": "CAR", "TRAIN_EXPRESS": "TRAIN"}` | Maps mode labels to consolidated labels |
| `modes_to_drop` | list | `["OTHER", "PLANE", "ON_DEMAND", "ELECT_BIKE", "ELECT_SCOOTER", "TWO_WHEELER"]` | Mode labels to remove from training data |

## GPS Quality

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `min_gps_points` | int | `10` | Trips with fewer points are dropped |
| `min_trip_duration_s` | int | `180` | Trips shorter than this (seconds) are dropped |
| `max_range_threshold_m` | float | `150.0` | Non-walking trips whose GPS points never go further than this from the centroid are dropped (training only) |
| `gap_threshold_s` | float | `300.0` | Temporal gaps larger than this trigger trip splitting (prediction) or trip dropping (training) |

## Speed Outlier Filtering

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_speed_ms` | float \| None | `None` | Hard speed ceiling in m/s. If `None`, uses the max 99th-percentile across all modes (learned during training). |

## Motion Features

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `gap_offset_s` | float | `13.0` | Added to per-trip median Δt to define the intra-trip gap threshold. Points with Δt > (median + offset) start a new internal segment. |

## Percentile Maps

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `percentile_levels` | tuple[int] | `(50, 55, 60, 65, 70, 75, 80, 85, 90, 95)` | Which percentiles to compute for each motion feature |

## GTFS Stop Proximity

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `gtfs_dir` | Path \| None | `None` | Directory containing GTFS `.zip` files. `None` skips stop features. |
| `stop_search_radius_m` | int | `250` | Default/fallback radius for overall stop count |
| `bus_stop_radius_m` | int | `250` | Search radius for bus stops (route type 3) |
| `metro_stop_radius_m` | int | `750` | Search radius for metro stops (route type 1) |
| `rail_stop_radius_m` | int | `50` | Search radius for rail stops (route type 2) |
| `tram_stop_radius_m` | int | `50` | Search radius for tram stops (route type 0) |
| `bus_seq_radius_m` | int | `30` | Tighter radius for bus route sequence feature |
| `stop_quantiles` | tuple[int] | `(5, 10, 15, ..., 95)` | Percentile levels for stop distance distributions |

The per-mode radii were empirically optimized. Metro uses a wider radius (750m) because metro stations have larger catchment areas and fewer stations. Rail and tram use tight radii (50m) because the DURATION feature (time spent near stops) dominates at close range.

## OSM Route Matching

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `osm_pbf_path` | Path \| None | `None` | Path to an OSM PBF file (used by `prepare_osm()` for extraction) |
| `osm_routes_dir` | Path \| None | `None` | Directory with pre-extracted route parquet files. `None` skips route features. |
| `route_search_radius_m` | int | `20` | Radius for matching GPS points to route geometries |
| `route_densify_spacing_m` | int | `10` | Interpolation spacing when densifying route geometries |

## Segmentation (PELT)

Controls the change-point detection algorithm used for multi-modal trip segmentation.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `pelt_model` | str | `"l2"` | Cost model for PELT (from `ruptures`) |
| `pelt_min_size` | int | `30` | Minimum segment size in GPS points |
| `pelt_jump` | int | `20` | Grid resolution for breakpoint candidates |
| `pelt_penalty` | int | `20` | Primary penalty for adding a breakpoint (higher = fewer segments) |
| `pelt_fallback_penalties` | list[int] | `[15, 10, 5]` | Fallback penalties tried if primary finds no breakpoints |
| `speed_only_segmentation` | bool | `False` | If True, segment using speed signal only (faster, no OSM needed) |

## XGBoost Classifier

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `xgb_params` | dict \| None | `None` | Extra kwargs passed to `XGBClassifier` (e.g., `{"n_estimators": 300, "max_depth": 6}`) |
| `feature_selection` | bool | `False` | Run greedy forward feature selection before training |
| `class_weight` | str \| None | `"balanced"` | `"balanced"` uses inverse-frequency sample weights. `None` for uniform weights. |
| `hyperparam_tuning` | bool | `False` | Run random search over XGBoost hyperparameters |
| `tuning_n_iter` | int | `30` | Number of random hyperparameter combinations to try |
| `test_size` | float | `0.2` | Held-out fraction for feature selection |
| `random_state` | int | `0` | Random seed for reproducibility |
| `n_folds` | int | `5` | Number of stratified cross-validation folds |

## Post-processing

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `postprocess_enabled` | bool | `False` | Apply heuristic post-processing rules after classification |

When enabled, applies: (1) endpoint constraints for SUBWAY/TRAIN/TRAM (must start and end within 300m of a station), (2) CAR → BUS reclassification based on bus route evidence, (3) BUS-CAR-BUS sandwich repair, (4) merging of adjacent same-mode segments.

## Model Architecture

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `hierarchical` | bool | `False` | Use 3-stage hierarchical model instead of flat 7-class |

The hierarchical model separates the classification into: Stage 1 (non-motorized vs motorized, movement features only), Stage 2a (walking vs bike), Stage 2b (5 motorized modes, all features).

## Parallelism

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_jobs` | int | `1` | Number of parallel workers. `1` = single-process. `-1` = all CPU cores. Affects BallTree queries, segmentation, and feature selection. |
