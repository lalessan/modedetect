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
| `col_speed_kmh` | str \| None | `None` | Speed is computed from consecutive coordinates. Set to a column name (e.g. `"speed_kmh"`) to use a GPS-reported speed instead. Not recommended: reported speed is often missing or defined differently across devices. |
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
| `max_range_threshold_m` | float | `150.0` | Non-walking trips whose GPS points never go further than this from the centroid are dropped (training only; used only when `fit_label_filters=True`) |
| `gap_threshold_s` | float | `300.0` | Temporal gaps larger than this are logged. Gaps are handled within the motion features. With `predict_split_gaps=True`, prediction also splits trips into sub-trips at such gaps. |
| `predict_split_gaps` | bool | `False` | In prediction, split trips at gaps larger than `gap_threshold_s`. The default keeps trips whole, as in fit(). Splitting cuts metro and rail trips at their tunnel gaps. |

## Speed Outlier Filtering

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_speed_ms` | float \| None | `None` | Speed ceiling in m/s used in prediction when `predict_speed_ceiling=True`. If `None`, uses the max 99th-percentile across all modes (learned during training). |
| `predict_speed_ceiling` | bool | `False` | In prediction, remove points faster than the speed ceiling. Off by default because fit() has no point-level speed filter. |
| `fit_label_filters` | bool | `False` | Apply the two label-based training filters (per-mode speed outliers, non-walking stationary trips). Off by default: the label-free cleaning selects training trips with the same rules as prediction trips. |

## Label-Free GPS Cleaning

On by default. Applied identically in `fit()` and `predict()`; uses no labels. See [pipeline.md](pipeline.md#label-free-gps-cleaning) for what each step does.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `clean_gps` | bool | `True` | Enable label-free cleaning. All parameters below have no effect when `False`. |
| `clean_zigzag_angle_deg` | float \| None | `None` | Remove a point when the path reverses by more than this angle. `None` skips the zigzag fix. Use e.g. `150` for data with interleaved location streams. |
| `clean_zigzag_min_dist_m` | float | `10.0` | Both legs of a zigzag must be longer than this |
| `clean_zigzag_max_passes` | int | `10` | Maximum number of zigzag passes |
| `clean_spike_detour_ratio` | float \| None | `2.5` | A point is a spike if the detour through it is more than this many times the direct distance between its neighbours. `None` skips the spike fix. |
| `clean_spike_min_detour_m` | float | `50.0` | Minimum detour (m) for a point to count as a spike |
| `clean_min_interval_s` | float | `5.0` | Thinning: keep one point every this many seconds. `0` disables thinning. |
| `clean_stationary_m` | float | `150.0` | Drop trips whose points all lie within this distance of the centroid (all modes). `0` keeps them. |
| `clean_max_jump_m` | float \| None | `None` | Drop trips with a single step longer than this. Off by default: metro and rail trips often have multi-km steps across signal gaps, and the check removed about half of them. Use e.g. `2000` for data with cell-tower jumps (such as Google Timeline). |
| `clean_max_speed_kmh` | float \| None | `500.0` | Drop trips with a point-to-point speed above this, checked on steps of at least 5 s. `None` disables the check. |
| `clean_max_median_interval_s` | float \| None | `120.0` | Drop trips whose median sampling interval exceeds this. `None` disables the check. |

Trips with fewer than `min_gps_points` points after cleaning are also dropped.

## Defaults before 0.2.0

Version 0.2.0 changed five defaults so that `fit()` and `predict()` prepare GPS the same way. To get the previous behaviour, set:

```python
config = ModeDetectConfig(
    col_speed_kmh="speed_kmh",     # reported speed
    clean_gps=False,               # no label-free cleaning
    fit_label_filters=True,        # label-based training filters
    predict_split_gaps=True,       # split prediction trips at gaps
    predict_speed_ceiling=True,    # point-level speed ceiling in prediction
)
```

Model bundles saved before 0.2.0 do not contain these fields. `ModeDetector.load()` fills them with the old values (`modedetect.config.LEGACY_DEFAULTS`), so an old model keeps predicting as it did when it was trained.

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
| `gtfs_dir` | Path \| None | `None` | Directory containing GTFS `.zip` files. `None` skips stop features. In prediction it can also be a folder of feeds by period with a `manifest.json` (the layout of `modedetect.data.download_gtfs`); each trip then uses the feed of its start month (see `modedetect.gtfs_periods`). |
| `stop_search_radius_m` | int | `250` | Default/fallback radius for overall stop count |
| `bus_stop_radius_m` | int | `250` | Search radius for bus stops (route type 3) |
| `metro_stop_radius_m` | int | `750` | Search radius for metro stops (route type 1) |
| `rail_stop_radius_m` | int | `50` | Search radius for rail stops (route type 2) |
| `tram_stop_radius_m` | int | `50` | Search radius for tram stops (route type 0) |
| `bus_seq_radius_m` | int | `30` | Tighter radius for bus route sequence feature |
| `exclude_features` | list[str] | `[]` | Feature columns left out of training (exact names), e.g. `["TRAM_DIST_START_M", "TRAM_DIST_END_M", "TRAM_DIST_EP_MAX_M"]`. |
| `endpoint_dist_cap_m` | float \| None | `2000.0` | Metro/train/tram endpoint distances are clipped here, and a rail type missing from the feed gets this value. `None` leaves them uncapped (before 0.3.0). |
| `dwell_features` | bool | `False` | Add the bus-stop dwell features (`DWELL_*`, see [features.md](features.md#bus-stop-dwell-features)) |
| `dwell_speed_ms` | float | `1.0` | Points slower than this count as stopped |
| `dwell_min_s` | float | `10.0` | A stop event must last at least this long (seconds) |
| `dwell_bus_radius_m` | float | `30.0` | A stop event counts as at a bus stop if a bus stop is within this distance |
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

When enabled, applies: (1) endpoint constraints for SUBWAY/TRAIN/TRAM (must start and end within 300m of a station), (2) BUS-CAR-BUS sandwich repair, (3) merging of adjacent same-mode segments. See [pipeline.md](pipeline.md#step-7-post-processing-multi-modal-prediction-only); on NetMob25 these rules lowered accuracy.

## Model Architecture

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `hierarchical` | bool | `False` | Use 3-stage hierarchical model instead of flat 7-class |

The hierarchical model separates the classification into: Stage 1 (non-motorized vs motorized, movement features only), Stage 2a (walking vs bike), Stage 2b (5 motorized modes, all features).

## Parallelism

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_jobs` | int | `1` | Number of parallel workers. `1` = single-process. `-1` = all CPU cores. Affects GTFS stop queries, bus route sequence, OSM route matching and route signals, trip statistics, percentile maps, segmentation, and feature selection. Output is identical to a single-process run. |
