"""Download external data for transport mode detection.

Provides functions to download GTFS feeds from Transitland and prepare
OSM route data, so users can set up infrastructure features without
manual data wrangling.

Requires the ``requests`` library (install with ``pip install modedetect[gtfs]``).
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

TRANSITLAND_API = "https://transit.land/api/v2/rest"

CITY_PRESETS: dict[str, dict] = {
    "copenhagen": {"bbox": (55.55, 55.80, 12.30, 12.70)},
    "paris": {"bbox": (48.80, 48.92, 2.22, 2.47)},
    "beijing": {"bbox": (39.75, 40.10, 116.15, 116.60)},
}


def _require_requests():
    try:
        import requests  # noqa: F811
        return requests
    except ImportError:
        raise ImportError(
            "The 'requests' library is required for GTFS downloads. "
            "Install it with: pip install modedetect[gtfs]"
        )


# ── Feed discovery ──────────────────────────────────────────────────


def discover_feeds(
    bbox: tuple[float, float, float, float],
    api_key: str,
) -> list[dict]:
    """Find all GTFS feeds whose geographic extent overlaps a bounding box.

    Parameters
    ----------
    bbox : (lat_min, lat_max, lon_min, lon_max)
        Geographic bounding box.
    api_key : str
        Transitland API key (get one at https://www.transit.land/).

    Returns
    -------
    list[dict]
        Feed metadata dicts from the Transitland API.
    """
    requests = _require_requests()
    lat_min, lat_max, lon_min, lon_max = bbox
    bbox_str = f"{lon_min},{lat_min},{lon_max},{lat_max}"

    all_feeds: list[dict] = []
    params: dict = {"apikey": api_key, "limit": 100, "bbox": bbox_str}

    page = 0
    while True:
        page += 1
        logger.info("Discovering feeds (page %d)...", page)
        r = requests.get(f"{TRANSITLAND_API}/feeds", params=params, timeout=120)
        r.raise_for_status()
        data = r.json()
        batch = data.get("feeds", [])
        if not batch:
            break
        all_feeds.extend(batch)

        nxt = data.get("meta", {}).get("after")
        if not nxt:
            break
        params["after"] = nxt
        time.sleep(0.5)

    return all_feeds


def find_feeds_with_stops_in_bbox(
    bbox: tuple[float, float, float, float],
    api_key: str,
    max_pages: int = 5,
) -> dict[str, int]:
    """Count how many stops each feed has inside the bounding box.

    Useful for filtering discovered feeds to those that actually serve
    the area of interest.

    Parameters
    ----------
    bbox : (lat_min, lat_max, lon_min, lon_max)
    api_key : str
    max_pages : int
        Maximum API pages to fetch (100 stops each).

    Returns
    -------
    dict[str, int]
        ``{feed_onestop_id: stop_count}``
    """
    requests = _require_requests()
    lat_min, lat_max, lon_min, lon_max = bbox
    bbox_str = f"{lon_min},{lat_min},{lon_max},{lat_max}"

    feed_counts: Counter = Counter()
    params: dict = {"apikey": api_key, "limit": 100, "bbox": bbox_str}

    for _ in range(max_pages):
        r = requests.get(f"{TRANSITLAND_API}/stops", params=params, timeout=120)
        r.raise_for_status()
        data = r.json()
        stops = data.get("stops", [])
        if not stops:
            break
        for stop in stops:
            fid = stop.get("feed_version", {}).get("feed", {}).get("onestop_id")
            if fid:
                feed_counts[fid] += 1
        nxt = data.get("meta", {}).get("after")
        if not nxt:
            break
        params["after"] = nxt
        time.sleep(0.3)

    return dict(feed_counts)


# ── Feed versions ───────────────────────────────────────────────────


def fetch_feed_versions(
    feed_id: str,
    api_key: str,
    earliest: str = "2022-01",
    latest: str = "2026-12",
) -> list[dict]:
    """Fetch available versions for a feed, filtered to a date range.

    Skips versions whose service window doesn't overlap
    ``[earliest, latest]`` or spans more than 2 years.

    Parameters
    ----------
    feed_id : str
        Feed onestop_id.
    api_key : str
    earliest, latest : str
        ``"YYYY-MM"`` bounds.

    Returns
    -------
    list[dict]
        Feed version dicts.
    """
    requests = _require_requests()
    params: dict = {"apikey": api_key, "limit": 100}

    logger.info("Fetching versions for %s...", feed_id)
    r = requests.get(
        f"{TRANSITLAND_API}/feeds/{feed_id}/feed_versions",
        params=params, timeout=120,
    )
    r.raise_for_status()
    data = r.json()
    all_versions = data.get("feed_versions", [])
    logger.info("  %d versions on first page", len(all_versions))

    nxt = data.get("meta", {}).get("after")
    oldest_start = min(
        (v.get("earliest_calendar_date", "9999") for v in all_versions),
        default="9999",
    )
    for _ in range(4):
        if not nxt or oldest_start <= earliest:
            break
        params["after"] = nxt
        r = requests.get(
            f"{TRANSITLAND_API}/feeds/{feed_id}/feed_versions",
            params=params, timeout=120,
        )
        r.raise_for_status()
        data = r.json()
        batch = data.get("feed_versions", [])
        if not batch:
            break
        all_versions.extend(batch)
        oldest_start = min(
            oldest_start,
            min(v.get("earliest_calendar_date", "9999") for v in batch),
        )
        nxt = data.get("meta", {}).get("after")
        time.sleep(0.5)

    filtered = []
    for v in all_versions:
        v_start = v.get("earliest_calendar_date", "")
        v_end = v.get("latest_calendar_date", "")
        if v_end and v_end < earliest:
            continue
        if v_start and v_start > latest:
            continue
        try:
            span = (date.fromisoformat(v_end) - date.fromisoformat(v_start)).days
            if span > 2 * 365:
                continue
        except (ValueError, TypeError):
            pass
        filtered.append(v)

    logger.info("  Filtered %d → %d versions", len(all_versions), len(filtered))
    return filtered


# ── Period generation & version selection ───────────────────────────


def generate_periods(
    start_month: str,
    end_month: str,
    cadence: str = "quarterly",
) -> list[dict]:
    """Generate time periods between two months.

    Parameters
    ----------
    start_month, end_month : str
        ``"YYYY-MM"`` format.
    cadence : ``"monthly"`` | ``"quarterly"`` | ``"yearly"``

    Returns
    -------
    list[dict]
        Each dict has keys ``label``, ``start_date``, ``end_date`` (ISO strings).
    """
    start_year, start_m = int(start_month[:4]), int(start_month[5:7])
    end_year, end_m = int(end_month[:4]), int(end_month[5:7])

    periods: list[dict] = []
    y, m = start_year, start_m

    while (y, m) <= (end_year, end_m):
        if cadence == "quarterly":
            q = (m - 1) // 3 + 1
            q_start_m = (q - 1) * 3 + 1
            q_end_m = q * 3
            label = f"{y}-Q{q}"
            period_start = date(y, q_start_m, 1)
            if q_end_m == 12:
                period_end = date(y, 12, 31)
            else:
                period_end = date(y, q_end_m + 1, 1) - timedelta(days=1)
            if q_end_m >= 10:
                y, m = y + 1, 1
            else:
                m = q_end_m + 1
        elif cadence == "monthly":
            label = f"{y}-{m:02d}"
            period_start = date(y, m, 1)
            if m == 12:
                period_end = date(y, 12, 31)
                y, m = y + 1, 1
            else:
                period_end = date(y, m + 1, 1) - timedelta(days=1)
                m += 1
        elif cadence == "yearly":
            label = str(y)
            period_start = date(y, 1, 1)
            period_end = date(y, 12, 31)
            y += 1
            m = 1
        else:
            raise ValueError(f"Unknown cadence: {cadence!r}")

        if not periods or periods[-1]["label"] != label:
            periods.append({
                "label": label,
                "start_date": period_start.isoformat(),
                "end_date": period_end.isoformat(),
            })

        if (y, m) > (end_year, end_m + 1):
            break

    return periods


def select_best_version(
    versions: list[dict],
    period: dict,
) -> dict | None:
    """Pick the best feed version for a time period.

    Prefers the version with the longest calendar overlap with the period.
    Falls back to the version fetched closest to the period midpoint.

    Parameters
    ----------
    versions : list[dict]
        Feed version dicts (from :func:`fetch_feed_versions`).
    period : dict
        A period dict with ``start_date`` and ``end_date``.

    Returns
    -------
    dict or None
    """
    p_start = date.fromisoformat(period["start_date"])
    p_end = date.fromisoformat(period["end_date"])
    p_mid = p_start + (p_end - p_start) / 2

    def overlap(v):
        try:
            v_start = date.fromisoformat(v.get("earliest_calendar_date", ""))
            v_end = date.fromisoformat(v.get("latest_calendar_date", ""))
            return max(0, (min(v_end, p_end) - max(v_start, p_start)).days)
        except (ValueError, TypeError):
            return 0

    def fetched_distance(v):
        try:
            fetched = date.fromisoformat(v.get("fetched_at", "")[:10])
            return abs((fetched - p_mid).days)
        except (ValueError, TypeError):
            return 99999

    with_overlap = [(v, overlap(v)) for v in versions]
    with_overlap = [(v, o) for v, o in with_overlap if o > 0]
    if with_overlap:
        return max(with_overlap, key=lambda x: x[1])[0]
    if versions:
        return min(versions, key=fetched_distance)
    return None


# ── Download ────────────────────────────────────────────────────────


def download_feed_version(
    version: dict,
    out_path: Path,
    api_key: str,
) -> Path:
    """Download a single GTFS feed version zip.

    Parameters
    ----------
    version : dict
        A feed version dict (must have ``"sha1"`` key).
    out_path : Path
        Where to save the zip file.
    api_key : str

    Returns
    -------
    Path
        The output file path.
    """
    requests = _require_requests()
    out_path = Path(out_path)
    if out_path.exists():
        logger.info("Already exists: %s", out_path.name)
        return out_path

    sha = version["sha1"]
    logger.info("Downloading %s...", sha[:8])
    with requests.get(
        f"{TRANSITLAND_API}/feed_versions/{sha}/download",
        params={"apikey": api_key},
        stream=True,
        timeout=600,
    ) as r:
        r.raise_for_status()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)

    logger.info("Saved %s", out_path.name)
    return out_path


# ── High-level download function ───────────────────────────────────


def download_gtfs(
    output_dir: str | Path,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    city: str | None = None,
    api_key: str | None = None,
    start: str = "2023-01",
    end: str = "2025-12",
    cadence: str = "quarterly",
    min_stops: int = 10,
) -> dict:
    """Download historical GTFS feeds from Transitland for a geographic area.

    Discovers transit feeds overlapping the bounding box, then downloads
    one GTFS snapshot per time period for each relevant feed.

    Parameters
    ----------
    output_dir : path
        Directory to save GTFS zips into. Created if it doesn't exist.
        Feeds are organized into period subdirectories (e.g. ``2023-Q1/``).
    bbox : (lat_min, lat_max, lon_min, lon_max), optional
        Geographic bounding box. Required if ``city`` is not given.
    city : str, optional
        City preset name (e.g. ``"copenhagen"``, ``"paris"``, ``"beijing"``).
        Overridden by ``bbox`` if both are given.
    api_key : str, optional
        Transitland API key. If not given, reads ``TRANSITLAND_API_KEY``
        environment variable.
    start, end : str
        Date range as ``"YYYY-MM"``. Default ``"2023-01"`` to ``"2025-12"``.
    cadence : str
        ``"monthly"``, ``"quarterly"`` (default), or ``"yearly"``.
    min_stops : int
        Minimum stops a feed must have in the bbox to be downloaded.

    Returns
    -------
    dict
        Manifest with download details (also saved as ``manifest.json``).

    Raises
    ------
    ValueError
        If neither ``bbox`` nor ``city`` is provided.
    ImportError
        If ``requests`` is not installed.

    Examples
    --------
    >>> from modedetect.data import download_gtfs
    >>> manifest = download_gtfs(
    ...     "data/gtfs/",
    ...     city="copenhagen",
    ...     start="2024-01",
    ...     end="2024-12",
    ... )
    """
    import os

    if bbox is None:
        if city is None:
            raise ValueError(
                "Provide either bbox=(lat_min, lat_max, lon_min, lon_max) "
                f"or city (one of {list(CITY_PRESETS.keys())})"
            )
        if city not in CITY_PRESETS:
            raise ValueError(
                f"Unknown city preset {city!r}. "
                f"Available: {list(CITY_PRESETS.keys())}"
            )
        bbox = CITY_PRESETS[city]["bbox"]

    if api_key is None:
        api_key = os.environ.get("TRANSITLAND_API_KEY", "")
    if not api_key:
        raise ValueError(
            "No API key provided. Set TRANSITLAND_API_KEY environment "
            "variable or pass api_key= argument. "
            "Get a free key at https://www.transit.land/"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Discover feeds
    logger.info("Discovering feeds in bbox %s", bbox)
    feeds = discover_feeds(bbox, api_key)
    gtfs_feeds = [f for f in feeds if f.get("spec", "gtfs") in ("gtfs", "GTFS")]
    logger.info("Found %d GTFS feeds", len(gtfs_feeds))

    # Filter by stop count
    feed_stop_counts = find_feeds_with_stops_in_bbox(bbox, api_key)
    relevant = [
        f for f in gtfs_feeds
        if feed_stop_counts.get(f.get("onestop_id") or f.get("id"), 0) >= min_stops
    ]
    logger.info(
        "%d feeds with >= %d stops in area (of %d discovered)",
        len(relevant), min_stops, len(gtfs_feeds),
    )

    # Step 2: Generate time periods
    periods = generate_periods(start, end, cadence)
    logger.info("Time periods (%s): %s", cadence, [p["label"] for p in periods])

    # Step 3: Download
    manifest: dict = {
        "bbox": list(bbox),
        "cadence": cadence,
        "start": start,
        "end": end,
        "feeds": [],
    }

    for feed in relevant:
        feed_id = feed.get("onestop_id") or feed.get("id")
        feed_name = feed.get("name") or feed_id
        safe_name = "".join(
            c if c.isalnum() or c in "-_" else "_" for c in feed_name
        )[:40]

        logger.info("Processing feed: %s (%s)", feed_name, feed_id)
        versions = fetch_feed_versions(feed_id, api_key, earliest=start, latest=end)
        if not versions:
            logger.warning("No versions found for %s, skipping", feed_name)
            continue

        feed_manifest: dict = {
            "feed_id": feed_id,
            "feed_name": feed_name,
            "versions": [],
        }

        for period in periods:
            best = select_best_version(versions, period)
            if best is None:
                logger.warning("No version for %s period %s", feed_name, period["label"])
                continue

            sha = best["sha1"]
            period_dir = out_dir / period["label"]
            fname = f"{safe_name}_{period['label']}_{sha[:8]}.zip"
            out_path = period_dir / fname

            download_feed_version(best, out_path, api_key)
            time.sleep(1)

            feed_manifest["versions"].append({
                "period": period["label"],
                "period_start": period["start_date"],
                "period_end": period["end_date"],
                "file": f"{period['label']}/{fname}",
                "earliest_calendar_date": best.get("earliest_calendar_date", ""),
                "latest_calendar_date": best.get("latest_calendar_date", ""),
                "sha1": sha,
            })

        manifest["feeds"].append(feed_manifest)

    # Step 4: Write manifest
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    total = sum(len(fm["versions"]) for fm in manifest["feeds"])
    logger.info(
        "Downloaded %d GTFS archives across %d feeds to %s",
        total, len(manifest["feeds"]), out_dir,
    )
    return manifest
