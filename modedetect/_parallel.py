"""Process-pool helpers for the slow point- and trip-level loops.

Large inputs (the GPS frame, coordinate arrays, BallTrees) are handed to the
workers once: on Linux the pool is forked after they are stored in ``_SHARED``,
so workers read them without copying; elsewhere they are pickled once per
worker through the pool initializer. Each task is then just an index range.
Results come back in task order, so outputs are identical to a serial run.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_SHARED: dict = {}


def effective_jobs(n_jobs: int) -> int:
    """Resolve n_jobs (-1 or 0 = all cores); 1 inside a worker process (no nesting)."""
    if mp.parent_process() is not None:
        return 1
    if n_jobs is None or n_jobs <= 0:
        return os.cpu_count() or 1
    return n_jobs


def _init_worker(shared: dict) -> None:
    _SHARED.clear()
    _SHARED.update(shared)


def run_tasks(worker: Callable, tasks: list, shared: dict, n_jobs: int,
              desc: str | None = None) -> list:
    """worker(task) for every task, with ``shared`` visible in ``_SHARED``."""
    from tqdm import tqdm

    jobs = min(effective_jobs(n_jobs), len(tasks))
    _SHARED.clear()
    _SHARED.update(shared)
    try:
        if jobs <= 1:
            return [worker(t) for t in tqdm(tasks, desc=desc, unit="chunk", disable=desc is None)]
        method = os.environ.get("MODEDETECT_MP_START") or ("fork" if sys.platform.startswith("linux") else None)
        if method == "fork":
            ctx, init, initargs = mp.get_context("fork"), None, ()
        else:
            ctx, init, initargs = mp.get_context(), _init_worker, (shared,)
        with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx,
                                 initializer=init, initargs=initargs) as pool:
            return list(tqdm(pool.map(worker, tasks), total=len(tasks), desc=desc,
                             unit="chunk", disable=desc is None))
    finally:
        _SHARED.clear()


def _ranges(n: int, chunk: int) -> list[tuple[int, int]]:
    return [(lo, min(lo + chunk, n)) for lo in range(0, n, chunk)]


# ── BallTree radius queries → flat (point, neighbour) pairs ───────────


def _query_chunk(task):
    lo, hi = task
    s = _SHARED
    ind = s["tree"].query_radius(s["points"][lo:hi], r=s["radius"])
    lens = np.fromiter((len(a) for a in ind), dtype=np.int64, count=len(ind))
    if lens.sum() == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    nb = np.concatenate(list(ind)).astype(np.int64)
    pts = np.repeat(np.arange(lo, hi, dtype=np.int64), lens)
    keep = s["keep_mask"]
    if keep is not None:
        m = keep[nb]
        nb, pts = nb[m], pts[m]
    vmap = s["value_map"]
    if vmap is None:
        return pts, nb
    # Unique mapped values per point, sorted by (point, value) like np.unique per point
    nv = s["n_values"]
    key = np.unique(pts * nv + vmap[nb])
    return key // nv, key % nv


def query_radius_pairs(tree, points_rad: np.ndarray, radius: float, n_jobs: int,
                       keep_mask: np.ndarray | None = None,
                       value_map: np.ndarray | None = None,
                       chunk_size: int = 100_000,
                       desc: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """All BallTree hits within ``radius`` as flat (point index, neighbour) arrays.

    keep_mask : keep only neighbours where keep_mask[neighbour] is True.
    value_map : return value_map[neighbour] instead, unique per point (e.g. route ids).
    Pairs are ordered by point index.
    """
    shared = {
        "tree": tree, "points": points_rad, "radius": radius, "keep_mask": keep_mask,
        "value_map": None if value_map is None else np.asarray(value_map, dtype=np.int64),
        "n_values": 1 if value_map is None or len(value_map) == 0 else int(np.max(value_map)) + 1,
    }
    parts = run_tasks(_query_chunk, _ranges(len(points_rad), chunk_size), shared, n_jobs, desc)
    if not parts:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


# ── Per-group functions over chunks of trips ─────────────────────────


def _group_chunk(task):
    lo, hi = task
    s = _SHARED
    gid = s["gid"]
    sub = s["df"].loc[(gid >= lo) & (gid < hi)]
    # The per-chunk call would repeat the function's own INFO lines once per chunk
    previous = logging.root.manager.disable
    logging.disable(logging.INFO)
    try:
        return s["func"](sub, *s["args"], **s["kwargs"])
    finally:
        logging.disable(previous)


def map_group_chunks(func: Callable, df: pd.DataFrame, group_cols: list[str], n_jobs: int,
                     *args, desc: str | None = None, **kwargs) -> list | None:
    """Run ``func(chunk_of_df, *args, **kwargs)`` on chunks of whole groups, in parallel.

    Groups are numbered in order of first appearance (as groupby(sort=False)),
    and chunks are contiguous ranges of those numbers, so concatenating the
    results keeps the serial output order. Returns None when it is not worth
    parallelising (one job, or few groups); the caller then runs serially.
    """
    jobs = effective_jobs(n_jobs)
    gid = df.groupby(group_cols, sort=False, observed=True).ngroup().to_numpy()
    n_groups = int(gid.max()) + 1 if len(gid) else 0
    if jobs <= 1 or n_groups < 200:
        return None
    n_chunks = min(n_groups, jobs * 4)
    edges = np.linspace(0, n_groups, n_chunks + 1).astype(int)
    tasks = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    shared = {"df": df, "gid": gid, "func": func, "args": args, "kwargs": kwargs}
    return run_tasks(_group_chunk, tasks, shared, jobs, desc)
