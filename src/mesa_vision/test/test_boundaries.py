"""Boundary and regression tests added after mutation analysis (see docs/test_plan.md, section 'Mutation analysis').

The 17 tests in test_core.py are the baseline set of Deliverable II/III. They check each rule once; the tests below
pin the exact boundaries (tie cases, right-hand side, equality) that the mutation run showed to be unprotected.
"""
import math

from mesa_vision.core import AskManager, Tracker, decide, is_confirmed, lidar_range_at, request_text


def _scan(value=5.0, n=360):
    return [value] * n, -math.pi, 2 * math.pi / n


def test_lidar_ignores_returns_below_range_min():
    r, a0, inc = _scan()
    i = int((0.0 - a0) / inc)
    r[i] = 0.01                                   # inside the sensor's blind zone
    r[i + 1] = 2.0
    assert abs(lidar_range_at(r, a0, inc, 0.0, range_min=0.05) - 2.0) < 1e-9


def test_lidar_rejects_infinite_return_even_if_range_max_is_unbounded():
    r, a0, inc = _scan(value=float("inf"))
    assert lidar_range_at(r, a0, inc, 0.0, range_max=float("inf")) is None


def test_lidar_zero_increment_returns_none():
    assert lidar_range_at([1.0, 1.0, 1.0], 0.0, 0.0, 0.0) is None


def test_confirmation_tolerance_is_inclusive():
    assert is_confirmed(1.0, 1.5, tolerance_m=0.5)
    assert is_confirmed(1.5, 1.0, tolerance_m=0.5)


def test_corridor_covers_both_sides_and_boundary():
    edge = math.radians(20.0)
    assert decide("person", 1.0, -edge, 1.0).action == "yield"      # right-hand edge
    assert decide("person", 1.0, edge, 1.0).action == "yield"       # left-hand edge
    assert decide("person", 1.0, -math.radians(10), 1.0).action == "yield"
    assert decide("person", 1.0, -math.radians(25), 1.0).action == "monitor"


def test_blocking_distance_is_inclusive():
    assert decide("chair", 1.5, 0.0, 1.5).action == "ask_to_move"
    assert decide("chair", 1.6, 0.0, 1.6).action == "monitor"


def test_depth_only_mode_trusts_unconfirmed_detection():
    d = decide("chair", 1.0, 0.0, None, allow_depth_only=True)
    assert d.source == "depth_only" and d.action == "ask_to_move"


def test_request_text_uses_readable_names():
    t = request_text("pottedplant")
    assert "pottedplant" not in t and "the plant" in t
    assert "table" in request_text("diningtable") and "diningtable" not in request_text("diningtable")


def test_ask_manager_timeout_boundary_and_clock():
    m = AskManager(timeout_s=20.0, max_asks=3)
    assert m.should_ask("bottle", 0.0)
    assert not m.should_ask("bottle", 19.9)
    assert m.should_ask("bottle", 20.0)                              # exactly the timeout: allowed
    assert not m.should_ask("bottle", 39.0)                          # measured from the second ask, not the first
    assert m.should_ask("bottle", 40.0)
    assert not m.should_ask("bottle", 100.0)                         # third ask used the budget of three


def test_labels_are_asked_independently():
    m = AskManager()
    assert m.should_ask("chair", 0.0) and m.should_ask("bottle", 0.0)


def test_tracker_gate_is_inclusive():
    tk = Tracker(gate_m=0.5, min_hits=1)
    first = tk.update([(0.0, 0.0, 2.0)], 0.0)[0].id
    assert tk.update([(0.5, 0.0, 2.0)], 0.1)[0].id == first


def test_tracker_nearest_pair_wins():
    tk = Tracker(gate_m=0.8, min_hits=1)
    a, b = tk.update([(0.0, 0.0, 2.0), (0.5, 0.0, 2.0)], 0.0)
    r = tk.update([(0.4, 0.0, 2.0), (0.9, 0.0, 2.0)], 0.1)
    assert r[0].id == b.id                       # 0.4 is 0.1 m from track B and 0.4 m from track A
    assert r[1].id != a.id and r[1].id != b.id   # 0.9 m is out of A's gate and B is taken


def test_tracker_survives_max_misses_and_resets_counter_on_match():
    tk = Tracker(max_misses=2, min_hits=1)
    tid = tk.update([(0.0, 0.0, 2.0)], 0.0)[0].id
    tk.update([], 0.1); tk.update([], 0.2)                           # two misses: still alive
    assert tk.update([(0.0, 0.0, 2.0)], 0.3)[0].id == tid
    tk.update([], 0.4); tk.update([], 0.5)                           # counter restarted by the match
    assert tk.update([(0.0, 0.0, 2.0)], 0.6)[0].id == tid


def test_tracker_confirmation_needs_exactly_min_hits():
    tk = Tracker(min_hits=3)
    assert tk.update([(0.0, 0.0, 2.0)], 0.0) == [None]
    assert tk.update([(0.0, 0.0, 2.0)], 0.1) == [None]
    assert tk.update([(0.0, 0.0, 2.0)], 0.2)[0] is not None


def test_tracker_speed_is_smoothed():
    tk = Tracker(min_hits=1, smoothing=0.5)
    tk.update([(0.0, 0.0, 3.0)], 0.0)
    tr = tk.update([(0.1, 0.0, 3.0)], 0.1)[0]                        # instantaneous 1.0 m/s, filtered 0.5
    assert abs(tr.speed_mps - 0.5) < 1e-9
    tr = tk.update([(0.2, 0.0, 3.0)], 0.2)[0]                        # 0.5*1.0 + 0.5*0.5
    assert abs(tr.speed_mps - 0.75) < 1e-9


def test_tracker_same_timestamp_does_not_divide_by_zero():
    tk = Tracker(min_hits=1)
    tk.update([(0.0, 0.0, 2.0)], 1.0)
    tr = tk.update([(0.05, 0.0, 2.0)], 1.0)[0]
    assert tr.speed_mps == 0.0


def test_request_text_rejects_unsupported_language():
    import pytest
    with pytest.raises(ValueError):
        request_text("chair", language="xx")
