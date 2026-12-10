# Data Requirements

## GPS Data

The core input is a pandas DataFrame of GPS points. Each row is one GPS measurement.

### Required columns

| Column | Type | Description |
|--------|------|-------------|
| `trip_key` | str | Unique identifier linking GPS points to a trip |
| `latitude` | float | WGS84 latitude (-90 to 90) |
| `longitude` | float | WGS84 longitude (-180 to 180) |
| `timestamp` | datetime or str | Timestamp of the GPS point (parseable by `pd.to_datetime`) |

### Optional columns

| Column | Type | Description |
|--------|------|-------------|
| `speed_kmh` | float | GPS-reported speed in km/h. Ignored by default: speed is computed from consecutive coordinates. Used only if `config.col_speed_kmh` names it. |

### Column name customization

If your data uses different column names, configure them:

```python
config = ModeDetectConfig(
    col_latitude="lat",
    col_longitude="lon",
    col_timestamp="time",
    col_trip_key="id",
)
```

### Data quality guidelines

- **Sampling rate:** works best with 1-10 second intervals. Coarser data (30s+) will produce noisier features. With the default cleaning (`clean_gps=True`), traces are thinned to at most one point every `clean_min_interval_s` (default 5 s), and trips with a median interval above `clean_max_median_interval_s` (default 120 s) are dropped.
- **Minimum trip size:** trips with fewer than 10 points or shorter than 180 seconds are dropped by default.
- **Coordinate precision:** at least 5 decimal places (~1m resolution) recommended.
- **Sorting:** data does not need to be pre-sorted; the pipeline sorts by trip_key and timestamp internally.

## Trips Data (Training Only)

A pandas DataFrame with one row per trip, linking trip identifiers to mode labels.

### Required columns

| Column | Type | Description |
|--------|------|-------------|
| `trip_key` | str | Must match the GPS data |
| `main_mode` | str | Transport mode label |

### Supported mode labels

The following modes are classified (after consolidation):

| Label | Description |
|-------|-------------|
| `WALKING` | Walking |
| `BIKE` | Cycling |
| `CAR` | Car (driver, passenger, taxi, light commercial) |
| `BUS` | Bus |
| `SUBWAY` | Metro / subway |
| `TRAIN` | Train (including express) |
| `TRAMWAY` | Tram / light rail |

Mode consolidation (e.g., `PRIV_CAR_DRIVER` → `CAR`) and dropping (e.g., `PLANE`, `OTHER`) are configurable via `config.mode_remap` and `config.modes_to_drop`.

### Multi-modal trips

If your data has multi-modal trip labels, include them as:

```
trip_key | main_mode | mode_1  | mode_2 | mode_3
t001     | BUS       | WALKING | BUS    | WALKING
t002     | CAR       | CAR     |        |
```

The pipeline auto-detects multi-modal columns (`mode_1`, `mode_2`, ...) and filters them out for training (only single-modal trips are used to train the classifier). Multi-modal prediction is done via PELT segmentation at inference time.

## GTFS Data (Optional)

Transit stop locations from GTFS feeds. Enables stop proximity features, endpoint distance features, and bus route sequence features.

### Format

A directory containing one or more GTFS `.zip` files. Each zip should contain at minimum:

| File | Required | Used for |
|------|----------|----------|
| `stops.txt` | Yes | Stop locations (lat/lon) |
| `routes.txt` | Yes | Route type (bus/metro/rail/tram) |
| `trips.txt` | Yes | Links routes to stop_times |
| `stop_times.txt` | Yes | Links stops to trips |

### Extended route types

Both basic GTFS route types (0-3) and extended route types are supported. Extended types are automatically normalized:

| Extended range | Basic type | Mode |
|----------------|------------|------|
| 100-199 | 2 | Rail |
| 200-299 | 3 | Coach (treated as bus) |
| 400-499 | 1 | Metro / subway |
| 700-799 | 3 | Bus |
| 900-999 | 0 | Tram |

### Multiple GTFS feeds

Place multiple `.zip` files in the same directory to cover different transit agencies or time periods. Stops are deduplicated by `stop_id`, and route types are unioned across feeds.

### Where to get GTFS data

**Automatic download** — modedetect includes a built-in GTFS downloader using the [Transitland](https://www.transit.land/) API:

```python
from modedetect.data import download_gtfs

download_gtfs(
    "data/gtfs/",
    city="copenhagen",       # or bbox=(lat_min, lat_max, lon_min, lon_max)
    start="2024-01",
    end="2024-12",
    cadence="quarterly",     # one snapshot per quarter
)
```

Requires `pip install modedetect[gtfs]` and a free Transitland API key (set via `TRANSITLAND_API_KEY` env variable or `api_key=` argument). City presets: `copenhagen`, `paris`, `beijing`.

**Manual sources:**

- [Transitland](https://www.transit.land/) — aggregated feeds by region
- [OpenMobilityData](https://transitfeeds.com/) — historical GTFS archives
- Local transit agencies often publish GTFS feeds on their websites

## OSM Data (Optional)

OpenStreetMap route network geometries. Enables route matching features (match percentage per mode).

### Two options

**Option A: Pre-extracted parquet files** (recommended)

Set `config.osm_routes_dir` to a directory containing:

```
osm_routes/
├── bus.parquet
├── tram.parquet
├── train.parquet
├── subway.parquet
├── cycling.parquet
└── walking.parquet
```

Each file is a GeoDataFrame with route geometries as LineString/MultiLineString.

**Option B: Raw PBF file**

Set `config.osm_pbf_path` to an OSM PBF file and call:

```python
model.prepare_osm(gps_df, output_dir="osm_routes")
```

This extracts route networks and saves them as parquet files. Requires `pyrosm` (`pip install modedetect[osm]`).

### Where to get OSM data

- [Geofabrik](https://download.geofabrik.de/) — regional PBF extracts updated daily
- [BBBike](https://extract.bbbike.org/) — custom bounding box extracts

## Running Without External Data

Both GTFS and OSM are optional. Without them:

```python
config = ModeDetectConfig()  # no gtfs_dir, no osm_routes_dir
model = ModeDetector(config)
model.fit(gps_df, trips_df)
```

The model uses only motion features (speed, acceleration, jerk, bearing, temporal patterns). Classification accuracy will be lower, particularly for distinguishing between motorized modes (car vs bus vs train).
