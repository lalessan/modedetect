# modedetect

Transport mode detection from GPS traces. Classifies trips into walk, bike, car, bus, subway, train, and tram using XGBoost with motion, infrastructure, and spatial features.

## Installation

```bash
pip install -e .

# With GTFS download support
pip install -e ".[gtfs]"

# With OSM extraction support
pip install -e ".[osm]"

# Everything
pip install -e ".[all]"
```

**Requirements:** Python 3.11+

## Quick Start

### Train a model

```python
from modedetect import ModeDetector, ModeDetectConfig
from pathlib import Path

config = ModeDetectConfig(
    gtfs_dir=Path("data/gtfs/"),
    osm_routes_dir=Path("data/osm_routes/"),
)

model = ModeDetector(config)
model.fit(gps_df, trips_df)
model.save("model.zip")
```

### Predict

```python
model = ModeDetector.load("model.zip")

# Whole-trip prediction
predictions = model.predict(gps_df)

# Multi-modal (per-segment) prediction
predictions = model.predict(gps_df, segment=True)

# Class probabilities
probas = model.predict_proba(gps_df, segment=True)
```

## Input Data Format

### GPS DataFrame

| Column      | Type     | Description                       |
|-------------|----------|-----------------------------------|
| `trip_key`  | str      | Unique trip identifier            |
| `latitude`  | float    | WGS84 latitude                    |
| `longitude` | float    | WGS84 longitude                   |
| `timestamp` | datetime | Point timestamp                   |
| `speed_kmh` | float    | (Optional) GPS-reported speed     |

### Trips DataFrame (training only)

| Column      | Type | Description                                    |
|-------------|------|------------------------------------------------|
| `trip_key`  | str  | Matches GPS data                               |
| `main_mode` | str  | Transport mode label                           |
| `mode_1`    | str  | (Optional) First mode for multi-modal trips    |
| `mode_2`    | str  | (Optional) Second mode for multi-modal trips   |

Column names are configurable via `ModeDetectConfig.col_*`.

## External Data (Optional)

Both GTFS and OSM data are optional. Without them, the model uses only motion features.

- **GTFS**: Transit stop locations and routes. Download automatically from [Transitland](https://www.transit.land/):
  ```python
  from modedetect.data import download_gtfs
  download_gtfs("data/gtfs/", city="copenhagen", start="2024-01", end="2024-12")
  ```
  Or place `.zip` files manually in a directory and set `config.gtfs_dir`.
- **OSM**: Route network geometries. Pre-extract as parquet files with `ModeDetector.prepare_osm()` or provide pre-built files via `config.osm_routes_dir`.

## Features

The pipeline extracts four groups of features:

1. **Motion features** — speed, acceleration, jerk, bearing change, bearing rate (point-level, aggregated to trip/segment as mean, median, std, percentiles)
2. **Stop proximity** — distance and time near transit stops per mode (bus, metro, rail, tram), bus route sequence detection, endpoint distance to stations
3. **Route matching** — percentage of GPS points near OSM routes (bus, tram, train, subway, cycling, walking)
4. **Temporal** — time-of-day and day-of-week (cyclical encoding)

## Pipeline Overview

```
GPS points
  → clean coordinates, filter short trips, remove speed outliers
  → extract point-level motion features (speed, acc, jerk, bearing)
  → aggregate to trip/segment statistics (mean, median, std, percentiles)
  → JS divergence selects optimal percentile per feature (training only)
  → GTFS BallTree: stop proximity, endpoint distances, bus route sequences
  → OSM BallTree: route match percentages, binary route signals
  → PELT segmentation (for multi-modal trips)
  → XGBoost classification (flat 7-class or 3-stage hierarchical)
  → post-processing: endpoint constraints, BUS reclassification
```

## Configuration

All parameters are in `ModeDetectConfig`. Key options:

```python
ModeDetectConfig(
    # External data
    gtfs_dir=Path("gtfs/"),
    osm_routes_dir=Path("osm/"),

    # GPS quality
    min_gps_points=10,
    min_trip_duration_s=180,
    gap_threshold_s=300,

    # Classification
    class_weight="balanced",
    n_folds=5,
    postprocess_enabled=True,
    hierarchical=False,

    # Performance
    n_jobs=4,
)
```

See [docs/configuration.md](docs/configuration.md) for the full parameter reference.

## Examples

See [`examples/`](examples/) for runnable scripts:

- **[`geolife_quickstart.py`](examples/geolife_quickstart.py)** — Train and evaluate on the open [GeoLife](https://www.microsoft.com/en-us/research/project/geolife-exploring-gps-trajectories/) dataset (downloads automatically)
- **[`download_gtfs_data.py`](examples/download_gtfs_data.py)** — Download GTFS transit data from Transitland

## Documentation

- [Pipeline Overview](docs/pipeline.md) — the full processing pipeline from GPS to predictions
- [Feature Reference](docs/features.md) — every feature described with its discriminative purpose
- [Configuration Reference](docs/configuration.md) — all parameters with defaults and explanations
- [Data Requirements](docs/data-requirements.md) — GPS format, GTFS, OSM, and how to obtain them
- [Training vs Prediction](docs/training-vs-prediction.md) — how the pipeline differs between fit() and predict()
- [API Reference](docs/api.md) — ModeDetector, ModeDetectConfig, all public methods

## License

MIT
