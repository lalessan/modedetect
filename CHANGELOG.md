# Changelog

## 0.3.1

### Added

- `exclude_features`: feature columns to leave out of training. Used for a NetMob25 model without the tram endpoint distances: with or without the 2 km cap, these encode where in Paris a trip is, and in Copenhagen they push walks towards bike.

## 0.3.0

Models trained with 0.3.0 differ from earlier ones in the endpoint features, so retrain to use the cap. Bundles saved before 0.3.0 load with `endpoint_dist_cap_m=None` and predict as before.

### Changed

- The metro/train/tram endpoint distances (`{MODE}_DIST_START_M`, `_END_M`, `_EP_MAX_M`) are clipped at `endpoint_dist_cap_m` (default 2,000 m). A rail type the GTFS feed lacks now gets the cap rather than a missing column filled with 0 ("at a station"). Beyond a few km, these distances encode where in the training city a trip is, which does not transfer to other cities. On Google Timeline data from Copenhagen, the distance to the nearest tram stop moved from about 8 km to 131 km depending on whether the GTFS version had the Ring 3 light rail. That flipped about 70 walking trips to bike.

### Added

- GTFS feeds by period in prediction. When `gtfs_dir` holds a `manifest.json` (as written by `modedetect.data.download_gtfs`), `predict()` / `predict_proba()` compute each trip's stop features with the feed of its start month, or the nearest period. `fit()` still takes a single feed. See `modedetect.gtfs_periods`.

## 0.2.1

### Removed

- The CAR → BUS post-processing rule (`postprocess_enabled=True`). On NetMob25 it relabelled car segments as bus in about 7,000 car trips, for about 330 correct changes: cars drive along bus lines, so they pass enough consecutive stops of one line. Post-processing now has the endpoint constraint, the BUS-CAR-BUS sandwich repair and the merge of same-mode segments.

## 0.2.0

Training and prediction now prepare GPS data the same way. Before, the two differed in their speed source and in filters that ran on only one side. On NetMob25 (held-out people), this raised macro F1 from 0.67 to 0.79 and metro recall from 0.27 to 0.71.

### Changed defaults

| Parameter | Before | Now |
|-----------|--------|-----|
| `col_speed_kmh` | `"speed_kmh"` (reported speed) | `None` (computed from coordinates) |
| `clean_gps` | — | `True` |
| `fit_label_filters` | — (always on) | `False` |
| `predict_split_gaps` | — (always on) | `False` |
| `predict_speed_ceiling` | — (always on) | `False` |

Models saved with 0.1 load with the old values (`modedetect.config.LEGACY_DEFAULTS`), so their predictions do not change. To train with the old behaviour, see [Defaults before 0.2.0](docs/configuration.md#defaults-before-020).

### Added

- Label-free GPS cleaning (`modedetect.cleaning.clean_gps`), run in both `fit()` and `predict()`: spike fix, thinning to one point every 5 s, removal of stationary trips (all modes) and of unreliable trips (too few points, > 500 km/h, median interval > 120 s). An optional zigzag fix (`clean_zigzag_angle_deg`) and jump check (`clean_max_jump_m`) are off by default.
- Bus-stop dwell features (`DWELL_PER_KM`, `DWELL_BUS_PER_KM`, `DWELL_BUS_FRAC`), off by default (`dwell_features=True`).
- Process-based parallelism for stop and route BallTree queries, route signals, trip statistics and percentile maps (`n_jobs`). Results are identical to a single-process run. Set the environment variable `MODEDETECT_MP_START` to override the start method (default `fork` on Linux).

### Fixed

- The first point of each trip no longer gets a speed when speed is computed from coordinates.
- In prediction, trips that become too short after cleaning or the speed ceiling are dropped and their motion features recomputed.
- PELT segmentation no longer fails on trips with fewer than 4 points.
