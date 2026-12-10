# Feature Reference

This document describes every feature computed by the pipeline, organized by feature group.

## 1. Motion Statistics

Aggregated from point-level motion features (speed, acceleration, jerk, bearing) to trip or segment level.

### Speed

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `SPEED_AVG` | Mean speed (m/s) | Walking (~1.4) vs cycling (~4) vs car (~10) vs train (~20) |
| `SPEED_MED` | Median speed | More robust than mean to outliers |
| `SPEED_STD` | Speed standard deviation | Buses have high variability (stop-and-go); trains are smoother |
| `SPEED_MAX` | Maximum speed | Separates rail (high max) from road (lower max) |

### Acceleration

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `ACC_AVG` | Mean acceleration (m/s²) | Buses have frequent acceleration/deceleration |
| `ACC_MED` | Median acceleration | |
| `ACC_STD` | Acceleration standard deviation | High for stop-and-go modes (bus), low for smooth modes (train) |

### Jerk

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `JERK_AVG` | Mean jerk (m/s³) | Rate of change of acceleration |
| `JERK_MED` | Median jerk | |
| `JERK_STD` | Jerk standard deviation | Rougher rides (bus on roads) vs smoother (rail) |

### Bearing Change

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `BC_WGS84_AVG` | Mean absolute turn angle (degrees) | Walking has frequent direction changes; trains are straight |
| `BC_WGS84_MED` | Median turn angle | |
| `BC_WGS84_STD` | Turn angle standard deviation | |

### Bearing Rate

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `BR_WGS84_AVG` | Mean turn rate (degrees/second) | Walking turns slowly; cars turn quickly at intersections |
| `BR_WGS84_MED` | Median turn rate | |
| `BR_WGS84_STD` | Turn rate standard deviation | |

## 2. Trip-Level Descriptors

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `GPS_POINTS` | Number of GPS points | Trip length proxy |
| `TOTAL_TIME` | Duration in seconds | Longer trips more likely motorized |
| `DIST_TOTAL_WGS84` | Total path distance (m) | |
| `AVG_PT_DIST_WGS84` | Mean inter-point distance | Sampling rate indicator |
| `MED_PT_DIST_WGS84` | Median inter-point distance | |
| `STRAIGHTNESS` | Straight-line / total distance | Rail is straighter than road; walking is least straight |
| `GAP_MAX` | Largest time gap (s) | |
| `GAP_MEAN` | Mean time gap (s) | |
| `DT_STD` | Time gap standard deviation | Irregular sampling may indicate mode transitions |

## 3. Stop and Movement Pattern Features

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `STOP_FRACTION` | Fraction of points with speed < 1 m/s | Buses stop frequently; trains stop rarely |
| `BRIEF_STOP_RATE` | Fraction of stops lasting 30-120s | Characteristic of bus stops (dwell time) |
| `VELOCITY_ENTROPY` | Shannon entropy of speed histogram (10 bins) | Multimodal speed distributions (bus: stopped + moving) have high entropy |

## 4. Temporal Features

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `TOD_SIN` | sin(2π × hour/24) | Mode share varies by time of day |
| `TOD_COS` | cos(2π × hour/24) | Cyclical encoding preserves continuity (23:59 ≈ 00:01) |
| `DOW_SIN` | sin(2π × day_of_week/7) | Weekend vs weekday patterns |
| `DOW_COS` | cos(2π × day_of_week/7) | |

## 5. Percentile Features

For each motion feature (speed, acceleration, jerk, bearing change, bearing rate), the P50 through P95 percentiles are computed per trip/segment. During training, JS divergence selects the single most discriminative percentile per feature.

| Feature pattern | Example | Description |
|-----------------|---------|-------------|
| `SPEED_P{n}` | `SPEED_P95` | nth percentile of speed |
| `ACC_P{n}` | `ACC_P85` | nth percentile of acceleration |
| `JERK_P{n}` | `JERK_P90` | nth percentile of jerk |
| `BC_WGS84_P{n}` | `BC_WGS84_P50` | nth percentile of bearing change |
| `BR_WGS84_P{n}` | `BR_WGS84_P70` | nth percentile of bearing rate |

## 6. GTFS Stop Proximity Features

Computed from BallTree queries against GTFS transit stop locations.

### Overall stop features

| Feature | Description |
|---------|-------------|
| `STOPS_NUM_AVG` | Mean number of transit stops near GPS points |
| `STOPS_NUM_MAX` | Maximum stops near any single GPS point |
| `STOPS_NUM_MIN` | Minimum stops near any GPS point |
| `STOPS_MINDIST_AVG` | Mean distance to nearest stop (any mode) |

### Per-mode stop features

Computed separately for each transit mode (bus, metro, rail, tram) within mode-specific radii.

| Feature pattern | Example | Description |
|-----------------|---------|-------------|
| `MIN_DIST_{MODE}` | `MIN_DIST_BUS` | Minimum distance to nearest stop of this mode across all GPS points |
| `DURATION_{MODE}` | `DURATION_METRO` | Total seconds spent near stops of this mode |

### Stop distance percentiles

| Feature pattern | Example | Description |
|-----------------|---------|-------------|
| `STOPS_MINDIST_P{n}` | `STOPS_MINDIST_P50` | nth percentile of per-point nearest-stop distance |
| `STOPS_NUM_P{n}` | `STOPS_NUM_P75` | nth percentile of per-point stop count |
| `STOPS_CLOSEST_{MODE}_P{n}` | `STOPS_CLOSEST_METRO_P50` | nth percentile of closest-mode distance |

During training, JS divergence selects the best percentile per feature group, same as for motion percentiles.

### Bus route sequence features

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `BUS_SEQ_STOPS` | Max unique stops from a single bus route visited | Bus: 5-15 (sequential visits); car: 0-2 (random proximity) |
| `BUS_SEQ_ROUTES` | Number of bus routes with ≥2 stops visited | Bus: usually 1-2; car: 0 |

### Bus-stop dwell features

Only with `dwell_features=True` (off by default). A stop event is a run of consecutive points slower than `dwell_speed_ms` (default 1 m/s) lasting at least `dwell_min_s` (default 10 s, counted from the last moving point). It is at a bus stop if one of its points lies within `dwell_bus_radius_m` (default 30 m) of a bus stop. Trips or segments shorter than 100 m get NaN for the per-km features.

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `DWELL_PER_KM` | Stop events per km travelled | Stop-and-go traffic vs free flow |
| `DWELL_BUS_PER_KM` | Stop events at a bus stop per km | Bus: stops at bus stops; car: rarely |
| `DWELL_BUS_FRAC` | Share of stop events at a bus stop (NaN without stop events) | Bus vs car stopping at lights and junctions |

### Transit endpoint features

| Feature pattern | Example | Description |
|-----------------|---------|-------------|
| `{MODE}_DIST_START_M` | `METRO_DIST_START_M` | Distance from trip start to nearest metro station |
| `{MODE}_DIST_END_M` | `TRAIN_DIST_END_M` | Distance from trip end to nearest train station |
| `{MODE}_DIST_EP_MAX_M` | `TRAM_DIST_EP_MAX_M` | max(start, end) — used by endpoint constraints |

Computed for METRO, TRAIN, and TRAM. The distances are clipped at `endpoint_dist_cap_m` (default 2,000 m). A rail type the GTFS feed lacks gets the cap, meaning "no station near". Beyond a few km, the exact distance only says where in the training city a trip is. In Paris, for example, the distance to the nearest tram stop separates the inner ring from the outer suburbs, and that does not transfer to other cities. Models saved before 0.3.0 keep uncapped distances.

## 7. OSM Route Matching Features

Computed from BallTree queries against OpenStreetMap route geometries.

| Feature | Description | Discriminative for |
|---------|-------------|-------------------|
| `bus_match_pct` | % of GPS points near the best-matching bus route | High for bus trips |
| `tram_match_pct` | % near best tram route | High for tram trips |
| `train_match_pct` | % near best train route | High for train trips |
| `subway_match_pct` | % near best subway route | High for subway trips |
| `cycling_match_pct` | % near dedicated cycling infrastructure | High for bike trips |
| `walking_match_pct` | % near pedestrian paths | High for walking trips |

A value of `NaN` means no route of that mode was found near any GPS point (treated as missing by XGBoost, which handles it natively).

## Feature Count Summary

The total number of features depends on configuration:

| Feature group | Approximate count |
|---------------|-------------------|
| Motion statistics | 18 |
| Trip descriptors | 9 |
| Stop/movement patterns | 3 |
| Temporal | 4 |
| Motion percentiles | 5 (after JS selection) |
| GTFS stop proximity | ~30 (after JS selection) |
| Bus route sequence | 2 |
| Transit endpoints | 9 |
| OSM route matching | 6 |
| **Total** | **~86** |

Without GTFS: subtract ~41 features. Without OSM: subtract 6 features.
