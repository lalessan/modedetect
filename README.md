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
2. **Stop proximity** — distance and time near transit stops per mode (bus, metro, rail, tram), bus route sequence detection, endpoint distance to stations, optional bus-stop dwell (`dwell_features=True`)
3. **Route matching** — percentage of GPS points near OSM routes (bus, tram, train, subway, cycling, walking)
4. **Temporal** — time-of-day and day-of-week (cyclical encoding)

## Pipeline Overview

The pipeline has two modes: **single-modal** (one mode per trip) and **multi-modal** (mode changes within a trip). Both share the same preprocessing and feature extraction — the difference is the unit of analysis. By default, training and prediction prepare GPS identically: speed computed from coordinates, the same label-free cleaning, and no filter that uses labels or runs only in prediction.

**Training** uses single-modal trips (one known mode label per trip) to learn the classifier and feature selection:

```
GPS points + mode labels
  → preprocess (clean coords, label-free cleaning, drop short trips)
  → point-level motion features (speed, acc, jerk, bearing)
  → aggregate per trip: statistics, percentiles, stop proximity, route matching
  → JS divergence selects best percentile per feature
  → XGBoost classifier trained on trip-level features
```

**Prediction** applies the trained model. For multi-modal trips (`segment=True`), it segments first, then classifies each segment:

```
GPS points
  → preprocess (same as training)
  → point-level motion features
  → PELT segmentation: change-point detection on speed + route signals
  → aggregate per segment: statistics, percentiles, stop proximity, route matching
  → classify each segment with the trained XGBoost model
  → optional post-processing: endpoint constraints, sandwich repair, merge same-mode segments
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
    clean_gps=True,            # default: label-free cleaning, same in fit() and predict()

    # Classification
    class_weight="balanced",
    n_folds=5,
    postprocess_enabled=True,
    hierarchical=False,

    # Performance
    n_jobs=4,                  # -1 = all cores; output identical to n_jobs=1
)
```

See [docs/configuration.md](docs/configuration.md) for the full parameter reference.

**Upgrading from 0.1:** version 0.2.0 changed the GPS preparation defaults (see [CHANGELOG.md](CHANGELOG.md)). Saved models keep their old behaviour; to retrain with it, see [Defaults before 0.2.0](docs/configuration.md#defaults-before-020).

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

## Acknowledgments

This package builds on the master's thesis work by Mikolaj Jochim ([oida-code/Mode-Detection-from-GPS](https://github.com/oida-code/Mode-Detection-from-GPS)), which developed the original pipeline for multimodal transport mode detection from GPS traces.

The pipeline was developed and validated using data from the [NetMob 2025 Data Challenge](https://netmob2025challenge.networks.iit.cnr.it/), which provided large-scale GPS trajectory data with transport mode labels for the Paris region.

This work is part of the [COLINE](https://www.dut-coline.org/) project.

## License

MIT
