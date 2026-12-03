"""Helpers for the desk demonstration (no ROS needed). Pure functions so they can be unit-tested.

The desk setup has no LiDAR. ``pseudo_scan_from_depth`` turns one band of the stereo depth image into a
LaserScan-like list so that the same confirmation logic can be exercised on a desk. It is a stand-in for
demonstration only: it is derived from the same camera, so it is NOT an independent confirmation.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

from .core import Decision, request_text


def pseudo_scan_from_depth(depth_rows: Sequence[Sequence[float]], hfov_rad: float, n_beams: int = 91,
                           range_min_m: float = 0.2, range_max_m: float = 6.0):
    """Collapse a band of a depth image (millimetres, 0 = invalid) into a scan.

    Returns (ranges_m, angle_min, angle_increment) in the REP-103 convention (+ angle to the left).
    Each beam holds the smallest valid depth of the image columns that fall inside it.
    """
    if not depth_rows or not depth_rows[0]:
        return [], 0.0, 0.0
    width = len(depth_rows[0])
    ranges = [float("inf")] * n_beams
    inc = hfov_rad / (n_beams - 1) if n_beams > 1 else 0.0
    angle_min = -hfov_rad / 2.0
    fx = (width / 2.0) / math.tan(hfov_rad / 2.0)
    for u in range(width):
        col = [row[u] for row in depth_rows if row[u] and row[u] > 0]
        if not col:
            continue
        z = min(col) / 1000.0
        if z < range_min_m or z > range_max_m:
            continue
        x = (u - width / 2.0) / fx * z          # metres to the right of the optical axis
        bearing = -math.atan2(x, z)              # +left
        r = math.hypot(x, z)
        k = int(round((bearing - angle_min) / inc)) if inc else 0
        if 0 <= k < n_beams and r < ranges[k]:
            ranges[k] = r
    return ranges, angle_min, inc


def overlay_text(label: str, distance_m: float, d: Decision) -> str:
    """One-line caption drawn above a detection box."""
    tag = {"lidar": "CONFIRMED", "depth_only": "DEPTH-ONLY", "none": "UNCONFIRMED"}[d.source]
    return f"{label} {distance_m:.2f} m | {tag} | {d.action}"


def spoken_line(label: str, d: Decision, should_ask: bool) -> Optional[str]:
    """The sentence MESA would speak, or None when it stays silent."""
    if d.action == "ask_to_move" and should_ask:
        return request_text(label)
    return None
