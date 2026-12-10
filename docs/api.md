# API Reference

## ModeDetector

The main class. Follows the scikit-learn pattern: `fit()` → `predict()` / `predict_proba()`, with `save()` / `load()` for persistence.

```python
from modedetect import ModeDetector, ModeDetectConfig
```

### Constructor

```python
ModeDetector(config: ModeDetectConfig | None = None)
```

Creates a new detector. If `config` is `None`, uses default settings (no GTFS, no OSM — motion features only).

### fit()

```python
model.fit(
    gps_df: pd.DataFrame,
    trips_df: pd.DataFrame,
    checkpoint_dir: str | Path | None = None,
) -> ModeDetector
```

Train the model from labelled GPS data.

**Parameters:**
- `gps_df` — GPS points with columns matching `config.col_*` (latitude, longitude, timestamp, trip_key). Speed is computed from the coordinates unless `config.col_speed_kmh` names a reported-speed column.
- `trips_df` — Trip metadata with `trip_key` and `main_mode`. Optionally `mode_1`, `mode_2`, ... for multi-modal label detection.
- `checkpoint_dir` — If set, intermediate results are saved/loaded as parquet files to avoid recomputing expensive steps on reruns. Checkpoints are automatically invalidated when configuration changes.

**Returns:** `self` (for method chaining).

**What happens during fit:**
1. Validates input schemas and data quality.
2. Auto-detects multi-modal labels; if found, filters to single-modal trips for training.
3. Cleans GPS data: invalid coordinates, label-free cleaning (`clean_gps`, on by default; the same as in `predict()`), short and brief trips. With `fit_label_filters=True`, also per-mode speed outliers and non-walking stationary trips.
4. Extracts point-level motion features.
5. Computes trip statistics and percentile maps.
6. Selects optimal percentiles via JS divergence.
7. Computes GTFS stop proximity features (if configured).
8. Computes OSM route matching features (if configured).
9. Merges all features and trains XGBoost with K-fold CV.

### predict()

```python
model.predict(
    gps_df: pd.DataFrame,
    segment: bool = False,
) -> pd.DataFrame
```

Predict transport mode for unlabelled GPS data.

**Parameters:**
- `gps_df` — GPS points (same format as training, minus the mode label).
- `segment` — If `True`, runs PELT segmentation and returns per-segment predictions.

**Returns:** DataFrame with columns:
- `trip_key` — trip identifier
- `predicted_mode` — predicted transport mode
- `segment` — (only if `segment=True`) segment number within trip
- `confidence` — (only if `segment=True`) max class probability

### predict_proba()

```python
model.predict_proba(
    gps_df: pd.DataFrame,
    segment: bool = False,
) -> pd.DataFrame
```

Predict class probabilities.

**Returns:** DataFrame with `trip_key` (and `segment` if segmented) plus one column per class (e.g., `WALKING`, `BIKE`, `CAR`, `BUS`, `SUBWAY`, `TRAIN`, `TRAMWAY`).

### segmented_gps()

```python
model.segmented_gps() -> pd.DataFrame
```

Returns the GPS DataFrame with segment assignments from the last call to `predict(segment=True)` or `predict_proba(segment=True)`. Useful for downstream analysis (e.g., mapping segments, computing segment-level statistics).

**Raises:** `ModeDetectError` if no segmented prediction has been run.

### save()

```python
model.save(path: str | Path) -> Path
```

Save the trained model as a `.zip` artifact bundle. The bundle contains the XGBoost model, label encoder, feature list, configuration, learned percentiles, and speed thresholds. Local file paths (GTFS, OSM) are stripped for portability.

**Returns:** resolved path to the created zip file.

### load()

```python
ModeDetector.load(path: str | Path) -> ModeDetector
```

Class method. Load a trained model from a `.zip` artifact bundle.

```python
model = ModeDetector.load("model.zip")
```

The loaded model is immediately ready for `predict()` and `predict_proba()`. GTFS and OSM paths must be re-configured if infrastructure features are needed during prediction:

```python
model = ModeDetector.load("model.zip")
model.config.gtfs_dir = Path("data/gtfs/")
model.config.osm_routes_dir = Path("data/osm_routes/")
```

Bundles saved before version 0.2.0 do not store the GPS-preparation settings added in 0.2.0. They are loaded with the settings of their time (reported speed, no label-free cleaning, label-based training filters, gap split and speed ceiling in prediction; see `modedetect.config.LEGACY_DEFAULTS`), so their predictions do not change.

### prepare_osm()

```python
model.prepare_osm(
    gps_df: pd.DataFrame,
    output_dir: str | Path = "osm_routes",
    max_area_km2: float = 50_000,
) -> Path
```

Extract OSM route networks from a PBF file for the region covered by GPS data. Requires `config.osm_pbf_path` to be set and `pyrosm` to be installed (`pip install modedetect[osm]`).

Uses the 90th-percentile bounding box of GPS coordinates. Saves parquet files for each mode (bus, tram, train, subway, cycling, walking, driving).

### is_fitted

```python
model.is_fitted -> bool
```

Property. Returns `True` if the model has been trained (via `fit()`) or loaded (via `load()`).

## ModeDetectConfig

Dataclass holding all tuneable parameters. See [Configuration Reference](configuration.md) for the full list.

```python
from modedetect import ModeDetectConfig
```

## ModeDetectError

Exception raised when input data cannot be processed. All error messages are actionable — they tell you what is wrong and how to fix it.

```python
from modedetect import ModeDetectError
```

## clean_gps()

```python
from modedetect.cleaning import clean_gps

cleaned = clean_gps(gps_df, config, report=None) -> pd.DataFrame
```

The label-free cleaning that `fit()` and `predict()` run when `config.clean_gps=True`, available on its own. `gps_df` needs the columns named by `config.col_*`. Pass an empty dict as `report` to get, for each step, the number of points before and after and the trips it removed, and the reasons unreliable trips were dropped. See [pipeline.md](pipeline.md#label-free-gps-cleaning).

## Data Download

```python
from modedetect.data import download_gtfs
```

### download_gtfs()

```python
download_gtfs(
    output_dir,
    *,
    bbox=None,              # (lat_min, lat_max, lon_min, lon_max)
    city=None,              # "copenhagen", "paris", or "beijing"
    api_key=None,           # or set TRANSITLAND_API_KEY env var
    start="2023-01",        # YYYY-MM
    end="2025-12",          # YYYY-MM
    cadence="quarterly",    # "monthly", "quarterly", or "yearly"
    min_stops=10,
) -> dict
```

Downloads historical GTFS feeds from [Transitland](https://www.transit.land/) for a geographic area. Discovers transit feeds overlapping the bounding box, then downloads one GTFS snapshot per time period for each relevant feed. Returns a manifest dict (also saved as `manifest.json`).

Requires `pip install modedetect[gtfs]` and a free Transitland API key.

**Lower-level functions** are also available in `modedetect.data`:
- `discover_feeds(bbox, api_key)` — find feeds overlapping a bbox
- `find_feeds_with_stops_in_bbox(bbox, api_key)` — count stops per feed
- `fetch_feed_versions(feed_id, api_key)` — get available versions
- `generate_periods(start, end, cadence)` — create time periods
- `select_best_version(versions, period)` — pick the best version for a period
- `download_feed_version(version, out_path, api_key)` — download a single zip

## Checkpointing

When `checkpoint_dir` is passed to `fit()`, the following checkpoints are saved:

| File | Contents |
|------|----------|
| `01_gps_motion.parquet` | Cleaned GPS data with point-level motion features |
| `02_stats.parquet` | Trip-level statistics |
| `02_pct_map.parquet` | Percentile maps |
| `03_stop_features.parquet` | GTFS stop proximity features |
| `03_stop_point_cache.npz` | Per-point BallTree results (reusable for segment-level) |
| `03a_metro_ep_features.parquet` | Transit endpoint distance features |
| `03b_bus_seq_features.parquet` | Bus route sequence features |
| `04_route_features.parquet` | OSM route matching features |
| `04_route_signals.parquet` | Per-point binary route signals |
| `05_oof_predictions.parquet` | Out-of-fold predictions from K-fold CV |

Checkpoints are validated on load: stop feature checkpoints are invalidated if they lack expected columns, and the per-point BallTree cache includes a config hash to detect radius changes.
