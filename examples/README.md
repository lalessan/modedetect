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

This uses motion features only (no external data). For the full feature set
including public transit stop proximity and route matching, see the GTFS and
OSM examples below.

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
