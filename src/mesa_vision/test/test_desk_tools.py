"""Tests for the desk-demonstration helpers. Kept apart from the 17 core-logic tests (test_core.py)."""
import math

from mesa_vision.core import decide, lidar_range_at
from mesa_vision.desk_tools import overlay_text, pseudo_scan_from_depth, spoken_line


def _depth(width=64, rows=3, mm=2000):
    return [[mm] * width for _ in range(rows)]


def test_pseudo_scan_flat_wall_is_roughly_straight_ahead_range():
    hfov = math.radians(73)
    ranges, a0, inc = pseudo_scan_from_depth(_depth(), hfov)
    r = lidar_range_at(ranges, a0, inc, 0.0)
    assert r is not None and abs(r - 2.0) < 0.05


def test_pseudo_scan_invalid_pixels_are_skipped():
    ranges, a0, inc = pseudo_scan_from_depth(_depth(mm=0), math.radians(73))
    assert all(math.isinf(r) for r in ranges)


def test_pseudo_scan_object_on_the_left_is_found_on_the_left():
    d = _depth(width=64, mm=4000)
    for row in d:
        for u in range(0, 12):             # left edge of the image: a near object
            row[u] = 1000
    ranges, a0, inc = pseudo_scan_from_depth(d, math.radians(73))
    left = lidar_range_at(ranges, a0, inc, math.radians(25), half_window=math.radians(8))
    centre = lidar_range_at(ranges, a0, inc, 0.0)
    assert left is not None and left < 1.5 and centre > 3.0


def test_overlay_text_and_spoken_line():
    d = decide("chair", 1.0, 0.0, 1.1)
    assert "CONFIRMED" in overlay_text("chair", 1.0, d) and "ask_to_move" in overlay_text("chair", 1.0, d)
    assert "move the chair" in spoken_line("chair", d, True)
    assert spoken_line("chair", d, False) is None
    assert spoken_line("person", decide("person", 1.0, 0.0, 1.0), True) is None


def test_pseudo_scan_empty_input_and_out_of_range_depth():
    assert pseudo_scan_from_depth([], math.radians(73)) == ([], 0.0, 0.0)
    ranges, _, _ = pseudo_scan_from_depth(_depth(mm=100), math.radians(73))     # 0.1 m: closer than the minimum range
    assert all(math.isinf(r) for r in ranges)
    ranges, _, _ = pseudo_scan_from_depth(_depth(mm=9000), math.radians(73))    # 9 m: beyond the maximum range
    assert all(math.isinf(r) for r in ranges)
