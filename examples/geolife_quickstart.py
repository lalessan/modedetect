"""Train and evaluate a transport mode detector on the GeoLife dataset.

GeoLife is a public GPS trajectory dataset from Microsoft Research, with
182 users in Beijing (2007–2012). A subset of users have transportation
mode labels (walk, bike, bus, car, subway, train, etc.).

This example:
  1. Downloads and extracts GeoLife (~300 MB)
  2. Parses GPS trajectories and mode labels into modedetect format
  3. Trains a ModeDetector using motion features only (no GTFS/OSM)
  4. Evaluates on a held-out test set

Requirements:
    pip install modedetect requests

Usage:
    python geolife_quickstart.py
    python geolife_quickstart.py --data-dir ./geolife --output-dir ./output
    python geolife_quickstart.py --skip-download  # if data already extracted
"""

import argparse
import io
import logging
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from modedetect import ModeDetectConfig, ModeDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

GEOLIFE_URL = (
    "https://download.microsoft.com/download/F/4/8/"
    "F4894AA5-FDBC-481E-9285-D5F8C4C4F039/"
    "Geolife%20Trajectories%201.3.zip"
)

# Map GeoLife mode names to modedetect mode names
MODE_MAP = {
    "walk": "WALKING",
    "bike": "BIKE",
    "bus": "BUS",
    "car": "CAR",
    "taxi": "CAR",
    "subway": "SUBWAY",
    "train": "TRAIN",
}
# Modes to drop (too rare or not supported)
DROP_MODES = {"airplane", "boat", "run", "motorcycle"}


# ── Data loading ────────────────────────────────────────────────────


def download_geolife(data_dir: Path) -> Path:
    """Download and extract GeoLife dataset."""
    extract_dir = data_dir / "Geolife Trajectories 1.3" / "Data"
    if extract_dir.exists():
        logger.info("GeoLife data already exists at %s", extract_dir)
        return extract_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading GeoLife dataset (~300 MB)...")
    r = requests.get(GEOLIFE_URL, stream=True, timeout=600)
    r.raise_for_status()

    total = 0
    buf = io.BytesIO()
    for chunk in r.iter_content(1 << 20):
        buf.write(chunk)
        total += len(chunk)
        print(f"\r  Downloaded {total / 1e6:.0f} MB", end="", flush=True)
    print()

    logger.info("Extracting...")
    with zipfile.ZipFile(buf) as zf:
        zf.extractall(data_dir)

    logger.info("Extracted to %s", extract_dir)
    return extract_dir


def parse_plt_file(path: Path) -> pd.DataFrame:
    """Parse a GeoLife .plt trajectory file."""
    rows = []
    with open(path) as f:
        for _ in range(6):
            next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue
            lat = float(parts[0])
            lon = float(parts[1])
            alt = float(parts[3])
            dt_str = f"{parts[5]} {parts[6]}"
            rows.append((lat, lon, alt, dt_str))

    if not rows:
        return pd.DataFrame(columns=["latitude", "longitude", "altitude", "timestamp"])

    df = pd.DataFrame(rows, columns=["latitude", "longitude", "altitude", "timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S")
    return df


def parse_labels(path: Path) -> pd.DataFrame:
    """Parse a GeoLife labels.txt file (labeled time intervals)."""
    rows = []
    with open(path) as f:
        header = next(f)  # skip header line
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            start_str = parts[0].replace("/", "-")
            end_str = parts[1].replace("/", "-")
            mode = parts[2].strip().lower()
            rows.append((start_str, end_str, mode))

    if not rows:
        return pd.DataFrame(columns=["start", "end", "mode"])

    df = pd.DataFrame(rows, columns=["start", "end", "mode"])
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    return df


def load_geolife(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load GeoLife data into modedetect input format.

    Returns (gps_df, trips_df) where each labeled time interval becomes
    a trip. Only users with labels.txt are included.

    gps_df columns: person_id, trip_id, timestamp, latitude, longitude
    trips_df columns: person_id, trip_id, mode
    """
    user_dirs = sorted(data_dir.iterdir())
    all_gps = []
    all_trips = []
    trip_counter = 0

    for user_dir in user_dirs:
        if not user_dir.is_dir():
            continue
        labels_path = user_dir / "labels.txt"
        if not labels_path.exists():
            continue

        person_id = user_dir.name
        labels = parse_labels(labels_path)
        if labels.empty:
            continue

        # Filter to supported modes
        labels = labels[labels["mode"].isin(MODE_MAP)]
        if labels.empty:
            continue

        # Load all trajectory files for this user
        traj_dir = user_dir / "Trajectory"
        if not traj_dir.exists():
            continue

        plt_files = sorted(traj_dir.glob("*.plt"))
        if not plt_files:
            continue

        user_gps = pd.concat(
            [parse_plt_file(p) for p in plt_files],
            ignore_index=True,
        )
        if user_gps.empty:
            continue
        user_gps = user_gps.sort_values("timestamp").reset_index(drop=True)

        # Match GPS points to labeled intervals
        for _, label in labels.iterrows():
            mask = (user_gps["timestamp"] >= label["start"]) & (
                user_gps["timestamp"] <= label["end"]
            )
            trip_gps = user_gps.loc[mask].copy()
            if len(trip_gps) < 10:
                continue

            trip_id = f"trip_{trip_counter:06d}"
            trip_counter += 1

            trip_gps["person_id"] = person_id
            trip_gps["trip_id"] = trip_id
            all_gps.append(trip_gps[["person_id", "trip_id", "timestamp",
                                     "latitude", "longitude"]])

            all_trips.append({
                "person_id": person_id,
                "trip_id": trip_id,
                "mode": MODE_MAP[label["mode"]],
            })

    gps_df = pd.concat(all_gps, ignore_index=True)
    trips_df = pd.DataFrame(all_trips)

    logger.info(
        "Loaded %d trips (%d GPS points) from %d users",
        len(trips_df), len(gps_df), trips_df["person_id"].nunique(),
    )
    logger.info("Mode distribution:\n%s", trips_df["mode"].value_counts().to_string())
    return gps_df, trips_df


# ── Main pipeline ───────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="./geolife",
                        help="Directory to download/find GeoLife data")
    parser.add_argument("--output-dir", default="./output",
                        help="Directory for model and results")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download (data must already be extracted)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--n-workers", type=int, default=4)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Get the data
    if args.skip_download:
        extract_dir = data_dir / "Geolife Trajectories 1.3" / "Data"
        if not extract_dir.exists():
            # Try directly
            extract_dir = data_dir
    else:
        extract_dir = download_geolife(data_dir)

    # Step 2: Parse into modedetect format
    logger.info("Parsing GeoLife data...")
    gps_df, trips_df = load_geolife(extract_dir)

    # Step 3: Train/test split (by person to avoid data leakage)
    persons = trips_df["person_id"].unique()
    train_persons, test_persons = train_test_split(
        persons, test_size=args.test_size, random_state=42,
    )
    train_trips = trips_df[trips_df["person_id"].isin(train_persons)]
    test_trips = trips_df[trips_df["person_id"].isin(test_persons)]
    train_gps = gps_df[gps_df["trip_id"].isin(train_trips["trip_id"])]
    test_gps = gps_df[gps_df["trip_id"].isin(test_trips["trip_id"])]

    logger.info(
        "Split: %d train trips (%d users), %d test trips (%d users)",
        len(train_trips), len(train_persons),
        len(test_trips), len(test_persons),
    )

    # Step 4: Configure and train
    # No GTFS or OSM — using motion features only for this quickstart
    config = ModeDetectConfig(
        col_trip_key="trip_id",
        col_main_mode="mode",
        n_jobs=args.n_workers,
        # GeoLife modes don't need remapping (we already mapped them)
        mode_remap={},
        modes_to_drop=[],
    )

    model = ModeDetector(config)
    logger.info("Training model...")
    model.fit(train_gps, train_trips)

    # Save model
    model_path = output_dir / "geolife_model.zip"
    model.save(model_path)
    logger.info("Model saved to %s", model_path)

    # Step 5: Predict and evaluate
    logger.info("Predicting on test set...")
    predictions = model.predict(test_gps)

    # predict() returns column "trip_key" which may contain sub-trip IDs
    # (e.g. "trip_000001_sub0") from gap splitting. Map back to original trip_id.
    predictions = predictions.rename(columns={"trip_key": "trip_id"})
    predictions["trip_id_orig"] = predictions["trip_id"].str.replace(r"_sub\d+$", "", regex=True)

    # For trips split into sub-trips, take the most common prediction
    trip_preds = (
        predictions.groupby("trip_id_orig")["predicted_mode"]
        .agg(lambda x: x.value_counts().index[0])
        .reset_index()
        .rename(columns={"trip_id_orig": "trip_id"})
    )

    # Merge with ground truth
    eval_df = test_trips.merge(trip_preds, on="trip_id")

    logger.info(
        "\n%s",
        classification_report(eval_df["mode"], eval_df["predicted_mode"]),
    )

    # Save results
    results_path = output_dir / "geolife_results.parquet"
    eval_df.to_parquet(results_path)
    logger.info("Results saved to %s", results_path)


if __name__ == "__main__":
    main()
