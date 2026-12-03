#!/usr/bin/env python3
"""Hand-rolled mutation analysis of mesa_vision/core.py (DeMillo et al., 1978; Jia & Harman, 2011).

Each mutant changes one operator or constant in a copy of core.py; the test files are then run against the copy.
A mutant is "killed" when at least one test fails. Usage:
    python3 scripts/mutation_check.py [--tests test_core.py] [--json evidence/mutation_core.json]
Established tools (mutmut, cosmic-ray) do the same job with automatic mutant generation; this script keeps the
mutant list explicit so that every surviving mutant can be discussed in the report.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "src", "mesa_vision")
MUTANTS = [
 ("M01", "bearing_from_xz", "return -math.atan2(x_m, z_m)", "return math.atan2(x_m, z_m)", "sign of bearing flipped"),
 ("M02", "distance_from_xyz", "x_m * x_m + y_m * y_m + z_m * z_m", "x_m * x_m + z_m * z_m", "height ignored in 3-D distance"),
 ("M03", "lidar_range_at", "if r < range_min or r > range_max:", "if r < range_min and r > range_max:", "range validity check disabled"),
 ("M04", "lidar_range_at", "if best is None or r < best:", "if best is None or r > best:", "largest range returned instead of smallest"),
 ("M05", "lidar_range_at", "if r is None or math.isnan(r) or math.isinf(r):", "if r is None or math.isnan(r):", "infinite ranges accepted"),
 ("M06", "lidar_range_at", "if angle_increment == 0 or not ranges:", "if not ranges:", "zero increment not guarded"),
 ("M07", "is_confirmed", "abs(camera_dist - lidar_dist) <= tolerance_m", "(camera_dist - lidar_dist) <= tolerance_m", "absolute value dropped"),
 ("M08", "is_confirmed", "abs(camera_dist - lidar_dist) <= tolerance_m", "abs(camera_dist - lidar_dist) < tolerance_m", "tolerance boundary exclusive"),
 ("M09", "decide", "trusted = confirmed or allow_depth_only", "trusted = confirmed and allow_depth_only", "or -> and in trust rule"),
 ("M10", "decide", "abs(bearing_rad) <= corridor_half_angle", "bearing_rad <= corridor_half_angle", "corridor ignores right-hand side"),
 ("M11", "decide", "abs(bearing_rad) <= corridor_half_angle", "abs(bearing_rad) < corridor_half_angle", "corridor boundary exclusive"),
 ("M12", "decide", "distance_m <= blocking_distance_m", "distance_m < blocking_distance_m", "blocking-distance boundary exclusive"),
 ("M13", "decide", "elif person:", "elif False:", "persons never yield"),
 ("M14", "decide", "elif movable:", "elif not movable:", "movable test inverted"),
 ("M15", "decide", "if not trusted or not blocking:", "if not trusted and not blocking:", "monitor rule weakened (or -> and)"),
 ("M16", "request_text", '.replace("pottedplant", "plant")', "", "plant name not made readable"),
 ("M17", "AskManager.should_ask", "if count >= self.max_asks:", "if count > self.max_asks:", "one extra request allowed"),
 ("M18", "AskManager.should_ask", "now - last < self.timeout_s", "now - last <= self.timeout_s", "timeout boundary inclusive"),
 ("M19", "AskManager.should_ask", "self._state[label] = (count + 1, now)", "self._state[label] = (count + 1, last)", "last-ask time not updated"),
 ("M20", "Tracker.update", "if d <= self.gate_m:", "if d < self.gate_m:", "gate boundary exclusive"),
 ("M21", "Tracker.update", "pairs.sort()", "pass", "association not nearest-first"),
 ("M22", "Tracker.update", "self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_misses]", "self.tracks = [tr for tr in self.tracks if tr.misses < self.max_misses]", "track dropped one frame early"),
 ("M23", "Tracker.update", "out.append(tr if tr.hits >= self.min_hits else None)", "out.append(tr if tr.hits > self.min_hits else None)", "confirmation needs one extra hit"),
 ("M24", "Tracker.update", "self.smoothing * inst + (1 - self.smoothing) * tr.speed_mps", "self.smoothing * inst + tr.speed_mps", "speed smoothing broken"),
 ("M25", "Tracker.update", "tr.misses = 0", "pass", "miss counter not reset on a match"),
 ("M26", "Tracker.update", "if dt > 0:", "if dt >= 0:", "zero time step allowed (division by zero)"),
]


def run_tests(workdir, tests):
    env = dict(os.environ, PYTHONPATH=workdir, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"] + [os.path.join(PKG, "test", t) for t in tests]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=workdir)
    return p.returncode, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="+", default=["test_core.py"])
    ap.add_argument("--json", default="evidence/mutation_core.json")
    a = ap.parse_args()
    src = open(os.path.join(PKG, "mesa_vision", "core.py")).read()
    out = []
    with tempfile.TemporaryDirectory() as td:
        pkgdir = os.path.join(td, "mesa_vision"); os.makedirs(pkgdir)
        shutil.copy(os.path.join(PKG, "mesa_vision", "__init__.py"), pkgdir)
        shutil.copy(os.path.join(PKG, "mesa_vision", "desk_tools.py"), pkgdir)
        open(os.path.join(pkgdir, "core.py"), "w").write(src)
        rc, line = run_tests(td, a.tests)
        assert rc == 0, "unmutated code must pass: " + line
        for mid, where, old, new, why in MUTANTS:
            assert src.count(old) == 1, f"{mid}: pattern must occur exactly once ({src.count(old)})"
            open(os.path.join(pkgdir, "core.py"), "w").write(src.replace(old, new))
            rc, line = run_tests(td, a.tests)
            out.append(dict(id=mid, where=where, change=why, killed=rc != 0))
            print(f"{mid} {'killed  ' if rc else 'SURVIVED'} {where}: {why}")
    k = sum(m["killed"] for m in out)
    print(f"mutation score ({'+'.join(a.tests)}): {k}/{len(out)} = {100 * k / len(out):.1f} %")
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(dict(tests=a.tests, killed=k, total=len(out), mutants=out), open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
