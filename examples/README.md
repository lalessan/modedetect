# Examples

## Quick Start: GeoLife Dataset

[`geolife_quickstart.py`](geolife_quickstart.py) — End-to-end example that downloads
the [GeoLife GPS Trajectories](https://www.microsoft.com/en-us/research/project/geolife-exploring-gps-trajectories/)
dataset (Microsoft Research, 182 users in Beijing), trains a transport mode
detector, and evaluates it on a held-out test set.

```bash
pip install modedetect requests
python geolife_quickstart.py
```

This uses motion features only (no external data). Expected results on GeoLife
with a person-level 80/20 train/test split:

| Mode | Precision | Recall | F1 | Support |
|---------|-----------|--------|----|---------|
| WALKING | 0.97 | 0.75 | 0.85 | 271 |
| BIKE | 0.92 | 0.55 | 0.69 | 88 |
| CAR | 0.66 | 0.62 | 0.64 | 168 |
| SUBWAY | 0.64 | 0.57 | 0.60 | 49 |
| BUS | 0.34 | 0.51 | 0.40 | 77 |
| TRAIN | 0.21 | 0.69 | 0.32 | 32 |
| **Overall** | | | **0.65 accuracy** | **685** |

**Note:** GeoLife is a historical dataset (2007–2012) from Beijing, so GTFS and
OSM data are not readily available for the covered area and time period. This
example uses motion features only and is meant to demonstrate how the package
works — not as a benchmark of classification performance. With infrastructure
features (GTFS stop proximity, OSM route matching), public transit modes like
BUS and TRAIN improve significantly.

## Downloading GTFS Data

[`download_gtfs_data.py`](download_gtfs_data.py) — Download historical GTFS
(public transit schedules) from the [Transitland](https://www.transit.land/) API.
Requires a free API key.

```bash
pip install modedetect[gtfs]
export TRANSITLAND_API_KEY=your_key_here
python download_gtfs_data.py
```

The downloaded GTFS feeds can then be passed to `ModeDetectConfig(gtfs_dir=...)`.

## Using Your Own Data

To use modedetect with your own GPS data, you need two DataFrames:

| Column | GPS DataFrame | Trips DataFrame |
|--------|--------------|-----------------|
| `person_id` | Person/device identifier | Person/device identifier |
| `trip_id` | Trip identifier | Trip identifier |
| `timestamp` | GPS timestamp | — |
| `latitude` | WGS84 latitude | — |
| `longitude` | WGS84 longitude | — |
| `mode` | — | Transport mode label |

```python
from pathlib import Path
from modedetect import ModeDetector, ModeDetectConfig

config = ModeDetectConfig(
    gtfs_dir=Path("data/gtfs/"),       # optional
    osm_routes_dir=Path("data/osm/"),  # optional
)

model = ModeDetector(config)
model.fit(gps_df, trips_df)
model.save("my_model.zip")

# Later: load and predict
model = ModeDetector.load("my_model.zip")
predictions = model.predict(new_gps_df)
```

See [docs/data-requirements.md](../docs/data-requirements.md) for full details
on input formats and external data setup.
