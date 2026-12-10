"""Label-free GPS cleaning, applied identically in fit() and predict().

Collects the cleaning steps from the Copenhagen and Google Timeline
prediction scripts (Mode-Detection-from-GPS/predict_copenhagen.py and
predict_google_timeline.py) so that the training data is cleaned exactly like
the data the model is later applied to. Nothing here uses mode labels.

Steps, in order (each can be switched off through ModeDetectConfig):

1. ``fix_zigzag``        (off by default; for Copenhagen's interleaved streams) remove a point
                         when the path reverses direction (> clean_zigzag_angle_deg) with both
                         legs > clean_zigzag_min_dist_m
2. ``fix_spikes``        snap end-point spikes to their neighbour and move interior
                         spikes onto the time-weighted line between their neighbours
3. ``thin_points``       keep one point every clean_min_interval_s seconds
4. ``drop_stationary``   drop trips whose points all lie within clean_stationary_m of
                         the trip centroid (all modes)
5. ``drop_unreliable``   drop trips with a step > clean_max_jump_m, a point-to-point
                         speed > clean_max_speed_kmh over dt >= 5 s, or a median
                         sampling interval > clean_max_median_interval_s

Each function is vectorised over all trips and gives the same result as the
per-trip loops in the scripts, with one deliberate exception: thinning. The
scripts' ``thin_subsecond_points`` drops one point of *every* consecutive pair
closer than the interval, so a regular 2 s trace collapses to one point. Here
thinning keeps the first point and then every point at least
``clean_min_interval_s`` after the last kept one. The jump-back check of
``filter_unreliable_trips`` is not reproduced: it only fires on a step longer
than its 2 km threshold, which the max-jump check already removes.
"""

from __future__ import annotations

import heapq
import logging
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._geo import EARTH_RADIUS_M, haversine_m

if TYPE_CHECKING:
    from .config import ModeDetectConfig

logger = logging.getLogger(__name__)


def clean_gps(
    df: pd.DataFrame,
    config: ModeDetectConfig,
    report: dict | None = None,
) -> pd.DataFrame:
    """Run every enabled cleaning step. Returns a new frame sorted by trip and time.

    If *report* is a dict, it is filled with, per step, the number of points
    before/after and the set of trip keys the step removed.
    """
    cfg = config
    key, ts = cfg.col_trip_key, cfg.col_timestamp
    out = df.copy()
    out[ts] = pd.to_datetime(out[ts])
    out = out.sort_values([key, ts], kind="mergesort").reset_index(drop=True)

    steps = []
    if cfg.clean_zigzag_angle_deg is not None:
        steps.append(("zigzag", lambda d: fix_zigzag(
            d, cfg, cfg.clean_zigzag_angle_deg, cfg.clean_zigzag_min_dist_m,
            cfg.clean_zigzag_max_passes)))
    if cfg.clean_spike_detour_ratio is not None:
        steps.append(("spikes", lambda d: fix_spikes(
            d, cfg, cfg.clean_spike_detour_ratio, cfg.clean_spike_min_detour_m)))
    if cfg.clean_min_interval_s:
        steps.append(("thin", lambda d: thin_points(d, cfg, cfg.clean_min_interval_s)))
    if cfg.clean_stationary_m:
        steps.append(("stationary", lambda d: drop_stationary(d, cfg, cfg.clean_stationary_m)))
    reasons: dict = {}
    steps.append(("unreliable", lambda d: drop_unreliable(d, cfg, reasons)))

    for name, step in steps:
        keys_before = set(out[key].unique())
        n_before = len(out)
        out = step(out)
        dropped = keys_before - set(out[key].unique())
        logger.info("clean_gps %-10s %d → %d points, %d trips removed.",
                    name, n_before, len(out), len(dropped))
        if report is not None:
            report[name] = {"points_before": n_before, "points_after": len(out),
                            "trips_removed": dropped}
    if report is not None:
        report["unreliable_reasons"] = reasons
    return out


# ── helpers ───────────────────────────────────────────────────────────


def _arrays(df: pd.DataFrame, cfg: ModeDetectConfig):
    lat = df[cfg.col_latitude].to_numpy(dtype="float64").copy()
    lon = df[cfg.col_longitude].to_numpy(dtype="float64").copy()
    t = df[cfg.col_timestamp].to_numpy().astype("datetime64[ns]").astype("int64") / 1e9
    trip = pd.factorize(df[cfg.col_trip_key])[0]
    return lat, lon, t, trip


def _bearing_deg(lat1, lon1, lat2, lon2):
    """Same formula as fix_zigzag in predict_copenhagen.py."""
    dlon = np.radians(lon2 - lon1)
    lat1r, lat2r = np.radians(lat1), np.radians(lat2)
    x = np.sin(dlon) * np.cos(lat2r)
    y = np.cos(lat1r) * np.sin(lat2r) - np.sin(lat1r) * np.cos(lat2r) * np.cos(dlon)
    return np.degrees(np.arctan2(x, y)) % 360


def _hav1(lat1, lon1, lat2, lon2) -> float:
    """Scalar haversine, same formula as _geo.haversine_m."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return EARTH_RADIUS_M * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ── 1. zigzag ─────────────────────────────────────────────────────────


def fix_zigzag(df, cfg, angle_threshold=150.0, min_dist_m=10.0, max_passes=10):
    """Remove the middle point B of A→B→C when the bearing reverses.

    Matches predict_copenhagen.fix_zigzag: within a pass, of two consecutive
    flagged points only the first is removed.
    """
    keep_idx = np.arange(len(df))
    lat, lon, _, trip = _arrays(df, cfg)
    for _ in range(max_passes):
        if len(lat) < 3:
            break
        brg = _bearing_deg(lat[:-1], lon[:-1], lat[1:], lon[1:])
        delta = np.abs(brg[1:] - brg[:-1])
        delta = np.minimum(delta, 360 - delta)
        d_ab = haversine_m(lat[:-2], lon[:-2], lat[1:-1], lon[1:-1])
        d_bc = haversine_m(lat[1:-1], lon[1:-1], lat[2:], lon[2:])
        same_trip = (trip[:-2] == trip[1:-1]) & (trip[1:-1] == trip[2:])
        flag = same_trip & (delta > angle_threshold) & (d_ab > min_dist_m) & (d_bc > min_dist_m)
        if not flag.any():
            break
        # Runs of consecutive flags: take the 1st, 3rd, ... of each run
        run_start = np.r_[True, ~flag[:-1]] & flag
        run_id = np.cumsum(run_start)
        pos = np.arange(len(flag)) - np.flatnonzero(run_start)[np.maximum(run_id - 1, 0)]
        remove_mid = np.flatnonzero(flag & (pos % 2 == 0)) + 1
        keep = np.ones(len(lat), dtype=bool)
        keep[remove_mid] = False
        keep_idx, lat, lon, trip = keep_idx[keep], lat[keep], lon[keep], trip[keep]
    return df.iloc[keep_idx].reset_index(drop=True)


# ── 2. spikes ─────────────────────────────────────────────────────────


def fix_spikes(df, cfg, detour_ratio=2.5, min_detour_m=50.0, max_passes=3):
    """Same rule and order as fix_gps_spikes in both prediction scripts.

    The scripts scan points left to right and an interpolated point is used
    when checking the next one, so a pass is sequential. Only points flagged
    by a vectorised check, or right after a moved point, can change; those
    are visited in order, which gives the same result as the full scan.
    """
    lat, lon, t, trip = _arrays(df, cfg)
    n = len(lat)
    if n == 0:
        return df.copy()
    new_trip = np.r_[True, trip[1:] != trip[:-1]]
    starts = np.flatnonzero(new_trip)
    ends = np.r_[starts[1:], n] - 1
    sizes = ends - starts + 1
    big = sizes >= 4

    # End points: compare first/last step with max(ratio * median step, min_detour_m)
    step = np.r_[haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:]), np.nan]
    step[ends] = np.nan
    med = pd.Series(step).groupby(trip).median().to_numpy()
    thr = np.maximum(med * detour_ratio, min_detour_m)
    s, e, th = starts[big], ends[big], thr[trip[starts[big]]]
    last_spike = step[e - 1] > th
    first_spike = step[s] > th
    lat[e[last_spike]], lon[e[last_spike]] = lat[e[last_spike] - 1], lon[e[last_spike] - 1]
    lat[s[first_spike]], lon[s[first_spike]] = lat[s[first_spike] + 1], lon[s[first_spike] + 1]

    in_big = np.repeat(big, sizes)
    interior = in_big & ~new_trip & ~np.r_[new_trip[1:], True]

    def is_spike(i):
        d_ab = _hav1(lat[i - 1], lon[i - 1], lat[i], lon[i])
        d_bc = _hav1(lat[i], lon[i], lat[i + 1], lon[i + 1])
        d_ac = _hav1(lat[i - 1], lon[i - 1], lat[i + 1], lon[i + 1])
        return (d_ab + d_bc - d_ac > min_detour_m
                and (d_ac < 1.0 or (d_ab + d_bc) / d_ac > detour_ratio))

    for _ in range(max_passes):
        d_ab = haversine_m(lat[:-2], lon[:-2], lat[1:-1], lon[1:-1])
        d_bc = haversine_m(lat[1:-1], lon[1:-1], lat[2:], lon[2:])
        d_ac = haversine_m(lat[:-2], lon[:-2], lat[2:], lon[2:])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (d_ab + d_bc) / d_ac
        flag = (d_ab + d_bc - d_ac > min_detour_m) & ((d_ac < 1.0) | (ratio > detour_ratio))
        heap = [int(i) for i in np.flatnonzero(flag & interior[1:-1]) + 1]
        if not heap:
            break
        heapq.heapify(heap)
        last = -1
        while heap:
            i = heapq.heappop(heap)
            if i == last:
                continue
            last = i
            if is_spike(i):
                dt_b = max(t[i] - t[i - 1], 1e-3)
                dt_a = max(t[i + 1] - t[i], 1e-3)
                w = dt_b / (dt_b + dt_a)
                lat[i] = lat[i - 1] + w * (lat[i + 1] - lat[i - 1])
                lon[i] = lon[i - 1] + w * (lon[i + 1] - lon[i - 1])
                if interior[i + 1]:
                    heapq.heappush(heap, i + 1)

    out = df.copy()
    out[cfg.col_latitude] = lat
    out[cfg.col_longitude] = lon
    return out


# ── 3. thinning ───────────────────────────────────────────────────────


def thin_points(df, cfg, min_interval_s=5.0):
    """Keep each trip's first point, then each point >= min_interval_s after the last kept one."""
    _, _, t, trip = _arrays(df, cfg)
    keep = np.zeros(len(t), dtype=bool)
    last_t, last_trip = -np.inf, -1
    for i, (ti, tr) in enumerate(zip(t.tolist(), trip.tolist())):
        if tr != last_trip or ti - last_t >= min_interval_s:
            keep[i] = True
            last_t, last_trip = ti, tr
    return df.loc[keep].reset_index(drop=True)


# ── 4. stationary trips ───────────────────────────────────────────────


def drop_stationary(df, cfg, max_range_m=150.0):
    """Drop trips whose points are all within max_range_m of the trip centroid."""
    key, la, lo = cfg.col_trip_key, cfg.col_latitude, cfg.col_longitude
    c = df.groupby(key, sort=False)[[la, lo]].transform("mean")
    d = haversine_m(df[la].to_numpy(), df[lo].to_numpy(), c[la].to_numpy(), c[lo].to_numpy())
    max_d = pd.Series(d, index=df.index).groupby(df[key], sort=False).transform("max")
    return df.loc[max_d >= max_range_m].reset_index(drop=True)


# ── 5. unreliable trips ───────────────────────────────────────────────


def drop_unreliable(df, cfg, reasons: dict | None = None):
    """filter_unreliable_trips from predict_google_timeline.py (without jump-back).

    If *reasons* is a dict, it gets {check: trip keys failing it} (a trip can fail several).
    """
    lat, lon, t, trip = _arrays(df, cfg)
    if len(lat) == 0:
        return df.copy()
    same = trip[1:] == trip[:-1]
    dist = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])[same]
    dt = np.diff(t)[same]
    step_trip = trip[1:][same]
    n_trips = trip.max() + 1

    checks = {"min_points": np.bincount(trip, minlength=n_trips) < cfg.min_gps_points}
    if cfg.clean_max_jump_m:
        checks["max_jump"] = np.bincount(
            step_trip, weights=dist > cfg.clean_max_jump_m, minlength=n_trips) > 0
    if cfg.clean_max_speed_kmh:
        fast = (dt >= 5.0) & (dist / np.maximum(dt, 1.0) * 3.6 > cfg.clean_max_speed_kmh)
        checks["max_speed"] = np.bincount(step_trip, weights=fast, minlength=n_trips) > 0
    if cfg.clean_max_median_interval_s:
        med_dt = pd.Series(dt).groupby(step_trip).median().reindex(range(n_trips))
        checks["sparse"] = (med_dt > cfg.clean_max_median_interval_s).to_numpy()
    bad = np.logical_or.reduce(list(checks.values()))
    if reasons is not None:
        uniq = pd.factorize(df[cfg.col_trip_key])[1]
        for name, mask in checks.items():
            reasons[name] = set(uniq[mask])
    return df.loc[~bad[trip]].reset_index(drop=True)
