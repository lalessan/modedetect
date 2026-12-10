# Pipeline Overview

This document describes the full processing pipeline from raw GPS traces to transport mode predictions.

The pipeline has two modes: **single-modal** (one mode per trip) and **multi-modal** (mode changes within a trip). Both share the same preprocessing and feature extraction — the difference is the unit of analysis: whole trips vs segments within trips.

## Architecture

### Training (fit)

Training uses **single-modal trips** — each trip has one known mode label. Features are aggregated per trip, and the classifier learns to map trip-level feature vectors to mode labels.

```
  GPS points + mode labels
         │
         ▼
  1. Preprocessing
     Clean coords, label-free cleaning, drop short trips
         │
         ▼
  2. Point-level motion features
     speed, acceleration, jerk, bearing, bearing change/rate
         │
         ▼
  3. Aggregate per trip ──────────────────────────────────────────────
     │                        │                        │
     ▼                        ▼                        ▼
  Statistics              Percentile maps         Infrastructure
  mean, med, std of       P50–P95 of each        GTFS stop proximity
  motion features +       motion feature          OSM route matching
  straightness, stops,                            bus route sequence
  entropy, time-of-day                            endpoint distances
     │                        │                        │
     └────────────────────────┼────────────────────────┘
                              ▼
  4. Feature selection
     JS divergence picks the best percentile per feature (e.g. P85
     for speed, P70 for acceleration) — reduces ~50 percentile
     columns to ~5. Stored in the model artifact for prediction.
                              │
                              ▼
  5. Classification
     XGBoost trained on trip-level features (flat 7-class or
     3-stage hierarchical). Best fold kept from K-fold CV.
```

### Prediction (single-modal)

For whole-trip prediction (`predict(gps_df)`), the same flow runs without labels: preprocess → point-level features → aggregate per trip → classify.

### Prediction (multi-modal)

For multi-modal prediction (`predict(gps_df, segment=True)`), segmentation happens **before** feature aggregation. Each segment is classified independently.

```
  GPS points
         │
         ▼
  1. Preprocessing
     Clean coords, label-free cleaning, drop short trips
     (same as training)
         │
         ▼
  2. Point-level motion features + route signals
     speed, acc, jerk, bearing + per-point binary OSM route signals
         │
         ▼
  3. PELT segmentation
     Change-point detection on speed, bearing rate, and route signals.
     Splits each trip into segments where the movement pattern changes.
         │
         ▼
  4. Aggregate per segment ───────────────────────────────────────────
     │                        │                        │
     ▼                        ▼                        ▼
  Statistics              Percentile maps         Infrastructure
  (same as training       (using optimal          (stop proximity,
   but per segment)        percentiles from        route matching,
                           training)               per segment)
     │                        │                        │
     └────────────────────────┼────────────────────────┘
                              ▼
  5. Classification
     XGBoost classifies each segment independently
                              │
                              ▼
  6. Post-processing
     (optional) Endpoint constraints, sandwich repair,
     merge adjacent same-mode segments
```

## Step-by-Step

### Step 1: Preprocessing

**Modules:** `modedetect.preprocessing`, `modedetect.cleaning`

Cleans raw GPS input to ensure data quality. With the default settings, `fit()` and `predict()` run the same steps, none of which uses mode labels. The steps run in this order:

1. **Remove invalid coordinates**: drops points with lat outside [-90, 90] or lon outside [-180, 180].
2. **Label-free GPS cleaning** (`clean_gps=True`, the default): applied identically in `fit()` and `predict()`, and never uses mode labels. See [Label-free GPS cleaning](#label-free-gps-cleaning) below.
3. **Handle temporal gaps**: gaps larger than `gap_threshold_s` (default: 300 seconds) are logged. Trips with gaps are kept: gaps are handled inside the motion feature extraction (Step 2), which never computes derivatives across a gap. With `predict_split_gaps=True` (off by default), prediction also splits trips at gaps into sub-trips.
4. **Drop short trips**: trips with fewer than `min_gps_points` (default: 10) GPS points.
5. **Drop brief trips**: trips shorter than `min_trip_duration_s` (default: 180 seconds).
6. **Speed thresholds** (training): computes the 99th-percentile speed per mode and stores the thresholds in the model artifact.

Speed is computed from consecutive coordinates (`col_speed_kmh=None`, the default); the first point of each trip has no speed.

**Optional steps, off by default** (the behaviour before 0.2.0, see [configuration.md](configuration.md#defaults-before-020)). They make training and prediction data differ, because the training-only ones use mode labels and the others run only in prediction:

- `fit_label_filters=True` (training only): removes trips where any point exceeds the speed threshold of its mode, and drops non-walking trips whose GPS points never go further than `max_range_threshold_m` (default: 150m) from the trip centroid.
- `predict_speed_ceiling=True` (prediction only): iteratively removes individual points exceeding the global speed ceiling (`max_speed_ms` if set, otherwise the maximum of the stored per-mode thresholds), recomputing speed after each pass.
- `predict_split_gaps=True` (prediction only): splits trips at gaps longer than `gap_threshold_s`.

In prediction, if cleaning or the speed ceiling removed any points, trips that became too short or too brief are dropped and all motion features (speed, acceleration, jerk, bearing) are recomputed from the remaining points.

#### Label-free GPS cleaning

**Module:** `modedetect.cleaning`

On by default (`clean_gps=True`). Each sub-step can be switched off through its configuration parameter (see [configuration.md](configuration.md#label-free-gps-cleaning)):

| Sub-step | What it does | Default |
|----------|--------------|---------|
| Zigzag fix | Removes the middle point B of A→B→C when the path reverses direction by more than `clean_zigzag_angle_deg`, with both legs longer than `clean_zigzag_min_dist_m`. Repeated up to `clean_zigzag_max_passes` times. Intended for data with interleaved location streams (as seen in the Copenhagen data). | Off |
| Spike fix | Moves isolated position spikes back onto the path: a spiked first/last point is snapped to its neighbour; an interior point whose detour exceeds `clean_spike_detour_ratio` × the direct distance (and `clean_spike_min_detour_m`) is moved onto the time-weighted line between its neighbours. | On |
| Thinning | Keeps each trip's first point, then each point at least `clean_min_interval_s` (default 5 s) after the last kept one, so traces with different sampling rates become comparable. | On |
| Stationary trips | Drops trips whose points all lie within `clean_stationary_m` (default 150 m) of the trip centroid, for all modes. | On |
| Unreliable trips | Drops trips with fewer than `min_gps_points` points, a single step longer than `clean_max_jump_m` (off by default; it removes metro and rail trips with gaps), a point-to-point speed above `clean_max_speed_kmh` (default 500 km/h, checked on steps of at least 5 s), or a median sampling interval above `clean_max_median_interval_s` (default 120 s). | On |

`clean_gps()` can also be called directly on a GPS DataFrame; passing a `report` dict returns, for every sub-step, the number of points before and after and the trips it removed.

### Step 2: Point-Level Motion Features

**Module:** `modedetect.features.motion`

Computes motion features for every GPS point within each trip. All computations are fully vectorized (no per-trip Python loops).

| Feature | Description |
|---------|-------------|
| `speed_ms` | Speed in m/s (from provided column, or computed from consecutive coordinates; the first point of each trip then has no speed) |
| `acc_ms2` | Acceleration: Δspeed / Δt |
| `jerk_ms3` | Jerk: Δacceleration / Δt |
| `bearing_deg` | Spherical bearing between consecutive points |
| `bearing_deg_wgs84` | WGS84 ellipsoidal bearing (via pyproj) |
| `bearing_change_deg_wgs84` | Absolute turn angle to next point |
| `bearing_rate_deg_wgs84` | Turn angle per second |
| `dist_bp`, `dist_bp_wgs84` | Inter-point distance (haversine and WGS84) |
| `dt` | Time delta in seconds |

**Gap handling within trips:** computes per-trip median Δt, adds `gap_offset_s` (default: 13s). Any gap larger than this threshold starts a new internal segment. Features are nulled at segment boundaries to avoid computing derivatives across gaps.

### Step 3: Segmentation (multi-modal prediction only)

**Module:** `modedetect.features.segmentation`

For multi-modal prediction (`segment=True`), trips are segmented **before** feature aggregation using PELT (Pruned Exact Linear Time) change-point detection from the `ruptures` library. During training, this step is skipped — the classifier is trained on whole single-modal trips.

The default segmentation signal includes:
- Standardized speed and bearing rate (continuous)
- Six binary route signals: bus, train, subway, tram, cycling, walking (from OSM matching)

All signals are equally weighted at 0.75 (no label leakage — no ground-truth modes used).

**Adaptive parameters:**
- `min_size` is capped at half the trip length for short trips
- `jump` is capped at 1/5 of the trip length
- Penalty fallback chain: tries penalty=20, then 15, 10, 5. If no breakpoints are found even at the lowest penalty, the entire trip becomes one segment.

**Parallelism:** when `n_jobs > 1`, trips are chunked and segmented in parallel via `ProcessPoolExecutor` (see [Parallelism](#parallelism)).

### Step 4: Feature Aggregation

The remaining feature extraction steps (4a–4d) operate on the same unit — a **trip** during training, or a **segment** during multi-modal prediction. The code is identical; only the grouping column differs.

#### 4a. Statistics

**Module:** `modedetect.features.statistics`

Aggregates point-level features into one row per trip or segment:

| Feature | Description |
|---------|-------------|
| `SPEED_AVG`, `SPEED_MED`, `SPEED_STD` | Mean, median, std of speed |
| `ACC_AVG`, `ACC_MED`, `ACC_STD` | Mean, median, std of acceleration |
| `JERK_AVG`, `JERK_MED`, `JERK_STD` | Mean, median, std of jerk |
| `BC_WGS84_AVG`, `BC_WGS84_MED`, `BC_WGS84_STD` | Bearing change statistics |
| `BR_WGS84_AVG`, `BR_WGS84_MED`, `BR_WGS84_STD` | Bearing rate statistics |
| `SPEED_MAX` | Maximum speed |
| `GPS_POINTS` | Number of GPS points |
| `TOTAL_TIME` | Trip duration in seconds |
| `DIST_TOTAL_WGS84` | Total path distance in metres |
| `STRAIGHTNESS` | Straight-line distance / total distance (1.0 = perfectly straight) |
| `STOP_FRACTION` | Fraction of points with speed < 1 m/s |
| `BRIEF_STOP_RATE` | Fraction of stopped episodes lasting 30-120 seconds |
| `VELOCITY_ENTROPY` | Shannon entropy of speed histogram (10 bins) |
| `TOD_SIN`, `TOD_COS` | Cyclical time-of-day encoding |
| `DOW_SIN`, `DOW_COS` | Cyclical day-of-week encoding |

#### 4b. Percentile Maps

**Module:** `modedetect.features.percentiles`

For each trip/segment, computes the 50th, 55th, 60th, ..., 95th percentiles of each motion feature. This yields columns like `SPEED_P50`, `SPEED_P55`, ..., `BR_WGS84_P95`.

**Optimal percentile selection (training only):** for each motion feature (speed, acceleration, jerk, bearing change, bearing rate), selects the single best percentile using Jensen-Shannon divergence. The algorithm:

1. For each percentile column, pool all trips into mode-specific histograms (50 bins, trimmed at 1st and 99th percentiles).
2. Compute JS divergence for every mode pair.
3. Average JS divergence across all mode pairs.
4. Select the percentile that maximizes mean JS divergence per feature.

This reduces the feature space from ~50 percentile columns to ~5 (one per motion feature), keeping only the most discriminative percentile for each.

#### 4c. Infrastructure Features

Three independent feature extractors, all optional (skipped if external data is not configured):

**GTFS Stop Proximity**

**Module:** `modedetect.features.stops`

Uses a BallTree (haversine metric) built from GTFS transit stop locations. For each GPS point, queries stops within mode-specific radii:

| Mode | Radius | Rationale |
|------|--------|-----------|
| Bus | 250m | Frequent stops, often walk-accessible |
| Metro | 750m | Fewer stations, larger catchment |
| Rail | 50m | DURATION feature dominates at close range |
| Tram | 50m | DURATION feature dominates at close range |

**Features produced:**

- `STOPS_NUM_AVG/MAX/MIN` — number of stops near GPS points
- `STOPS_MINDIST_AVG` — average distance to nearest stop
- `MIN_DIST_{MODE}` — minimum distance to nearest stop of each transit mode
- `DURATION_{MODE}` — total seconds spent near stops of each mode
- `STOPS_MINDIST_P5` through `P95` — percentiles of per-point stop distances
- `STOPS_CLOSEST_{MODE}_P5` through `P95` — percentiles of closest-mode distance

**Extended GTFS route types:** automatically normalizes extended types (e.g., 401 → metro, 700-799 → bus) to basic GTFS types (0-3).

**Parent station propagation:** child stops (platforms, entrances) inherit route types from their parent station.

**Bus Route Sequence**

**Module:** `modedetect.features.stops`

Discriminates bus from car by detecting sequential visits to stops on the same bus route. Uses a tighter radius (default: 30m).

- `BUS_SEQ_STOPS` — maximum number of unique stops from a single bus route visited during the trip/segment. A bus typically visits 5-15 stops of the same route; a car passes near random stops from many routes.
- `BUS_SEQ_ROUTES` — number of bus routes with ≥2 stops visited.

**Bus-Stop Dwell** (optional, `dwell_features=True`)

**Module:** `modedetect.features.stops`

Also separates bus from car, by where the vehicle stops. A stop event is a run of points slower than `dwell_speed_ms` (1 m/s) lasting at least `dwell_min_s` (10 s). It is at a bus stop if a bus stop lies within `dwell_bus_radius_m` (30 m) of one of its points. A bus stops mostly at bus stops; a car stops at traffic lights and junctions.

- `DWELL_PER_KM` — stop events per km
- `DWELL_BUS_PER_KM` — stop events at bus stops per km
- `DWELL_BUS_FRAC` — share of stop events at bus stops

**Transit Endpoint Distance**

**Module:** `modedetect.features.stops`

For each rail mode (metro, train, tram), computes the distance from the trip/segment start and end points to the nearest station:

- `{MODE}_DIST_START_M` — distance from first GPS point to nearest station
- `{MODE}_DIST_END_M` — distance from last GPS point to nearest station
- `{MODE}_DIST_EP_MAX_M` — max(start, end). Used by post-processing endpoint constraints.

**OSM Route Matching**

**Module:** `modedetect.features.routes`

Builds BallTrees from OSM route geometries for each mode (bus, tram, train, subway, cycling, walking). Cycling and walking networks are filtered to dedicated infrastructure only (cycleways, footways — not regular roads). Route geometries are densified (points interpolated every 10m) for uniform spatial coverage.

For each mode, finds the best-matching route per trip/segment (highest percentage of GPS points within 20m of that route):

- `bus_match_pct`, `tram_match_pct`, `train_match_pct`, `subway_match_pct`, `cycling_match_pct`, `walking_match_pct`

Also computes per-point binary route signals (`_rsig_{mode}`) used by the segmentation step.

### Step 5: Feature Merging

**Module:** `modedetect.detector` (internal)

Merges all feature DataFrames on `trip_key` (and `segment` if segmented). During training, only the optimal percentile columns (selected by JS divergence in step 4b) are kept — the rest are dropped to reduce feature dimensionality. The selected percentiles are stored in the model artifact so the same columns are used at prediction time.

### Step 6: Classification

**Module:** `modedetect.detector`

XGBoost (`multi:softprob`) trained with stratified K-fold cross-validation (default: 5 folds). The best fold model (by macro F1) is kept.

**Class balancing:** by default, uses inverse-frequency sample weights (`class_weight="balanced"`).

**Two model architectures:**

**Flat model** (default): a single 7-class XGBoost classifier over all features.

**Hierarchical model** (`config.hierarchical=True`): three stages:
1. **Stage 1:** NON_MOTORIZED vs MOTORIZED (movement features only — no infrastructure features)
2. **Stage 2a:** WALKING vs BIKE (movement features only)
3. **Stage 2b:** BUS / CAR / SUBWAY / TRAIN / TRAMWAY (all features including infrastructure)

Combined probability: `P(class) = P(group) × P(class | group)`.

**Optional feature selection** (`config.feature_selection=True`): greedy forward selection. Starts with no features, adds the one that most improves macro F1 on a held-out split, stops when no improvement. Parallelized with ThreadPoolExecutor.

**Optional hyperparameter tuning** (`config.hyperparam_tuning=True`): random search over XGBoost hyperparameters (n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight, gamma) with 3-fold CV.

### Step 7: Post-processing (multi-modal prediction only)

**Module:** `modedetect.postprocessing`

Applied after classification when `config.postprocess_enabled=True`.

**Rule 0 — Endpoint constraint:** SUBWAY, TRAIN, and TRAM segments whose start or end is more than 300m from the nearest station are reassigned to the next-best class (from the probability matrix). If no probability matrix is available, falls back to WALKING.

**Rule 1 — Sandwich repair:** BUS-CAR-BUS patterns where the middle CAR segment is short (<50 GPS points or <120 seconds) and has some bus signal (any OSM match or bus stop sequence) → middle segment becomes BUS.

**Rule 2 — Merge adjacent segments:** after reclassification, consecutive segments with the same predicted mode are merged and renumbered.

The rules are heuristics from the original pipeline and are off by default. On NetMob25 (held-out people), the endpoint rule lowered multi-modal exact match (ignoring walking) from 0.28 to 0.17: it moved many TRAIN segments to CAR or WALKING, probably because underground rail loses GPS near stations. A CAR → BUS rule (bus stop sequence or OSM bus route evidence) was removed in 0.2.1: it relabelled car segments as bus in about 7,000 car trips, for about 330 correct changes, because cars drive along bus lines.

## Parallelism

Set `n_jobs` (`-1` = all cores) to run the slow steps across processes:

- GTFS stop proximity and bus route sequence (BallTree queries over GPS points)
- OSM route matching and per-point route signals (BallTree queries over GPS points)
- Trip/segment statistics and percentile maps (chunks of whole trips)
- PELT segmentation (chunks of trips; trips with fewer than 4 points are never split)
- Greedy feature selection (threads)

Large inputs (the GPS frame, coordinate arrays, BallTrees) are shared with the workers once rather than copied per task, and results are returned in the original order, so the output is identical to a single-process run. Worker processes never start further workers.
