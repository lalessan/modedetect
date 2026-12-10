"""GTFS feeds by time period.

``modedetect.data.download_gtfs`` writes one folder per period (e.g. ``2023-Q1/``)
and a ``manifest.json``. When ``config.gtfs_dir`` points at such a folder,
``predict()`` / ``predict_proba()`` compute each trip's stop features with the
feed of the period that contains the trip's start month, or the nearest period
if none does. ``fit()`` needs a single feed.

The manifest lists, per feed, versions with ``period`` (the folder name),
``period_start`` and ``period_end`` (ISO dates). Any folder with a manifest in
that layout works, not only downloaded ones.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

MANIFEST = "manifest.json"


def is_period_dir(gtfs_dir: Path | None) -> bool:
    """True if gtfs_dir holds feeds by period (has a manifest.json)."""
    return gtfs_dir is not None and (Path(gtfs_dir) / MANIFEST).exists()


def load_periods(gtfs_dir: Path) -> list[tuple[date, date, Path]]:
    """(start, end, folder) for every period in the manifest whose folder exists."""
    gtfs_dir = Path(gtfs_dir)
    manifest = json.loads((gtfs_dir / MANIFEST).read_text())
    periods = []
    for feed in manifest.get("feeds", []):
        for v in feed.get("versions", []):
            try:
                start, end = date.fromisoformat(v["period_start"]), date.fromisoformat(v["period_end"])
            except (KeyError, ValueError):
                continue
            folder = gtfs_dir / str(v["period"]).split("/")[0]
            if folder.is_dir() and (start, end, folder) not in periods:
                periods.append((start, end, folder))
    if not periods:
        raise FileNotFoundError(f"No usable periods in {gtfs_dir / MANIFEST}")
    return periods


def select_period(periods: list[tuple[date, date, Path]], day: date) -> Path:
    """The period containing day; otherwise the one whose midpoint is nearest."""
    for start, end, folder in periods:
        if start <= day <= end:
            return folder
    return min(periods, key=lambda p: abs((day - (p[0] + (p[1] - p[0]) / 2)).days))[2]


def trip_periods(gps: pd.DataFrame, gtfs_dir: Path, key_col: str, ts_col: str) -> pd.Series:
    """Feed folder per trip (index: trip key), from the first day of its start month."""
    periods = load_periods(gtfs_dir)
    start = pd.to_datetime(gps.groupby(key_col, sort=False)[ts_col].min())
    months = start.dt.to_period("M")
    folder_of = {m: select_period(periods, date(m.year, m.month, 1)) for m in months.unique()}
    return months.map(folder_of)
