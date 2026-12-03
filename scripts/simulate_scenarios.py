#!/usr/bin/env python3
"""Scenario simulation of the decision chain (camera detection -> LiDAR confirmation -> action -> speech).

Runs scripted scenarios through mesa_vision.core exactly as obstacle_confirm_node does and writes
evidence/scenarios.json. Each scenario states the requirement it exercises and its expected outcome;
the script exits non-zero if any outcome differs. Also tabulates the stereo error model Z^2*dd/(f*B).
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "mesa_vision"))
from mesa_vision.core import AskManager, Tracker, bearing_from_xz, decide, distance_from_xyz, lidar_range_at, request_text

N, A0 = 360, -math.pi
INC = 2 * math.pi / N


def scan_with(objects, background=8.0, noise=0.0, dropout=0.0, rng=None):
    """objects: (bearing_rad, half_width_rad, range_m). Returns a 360-beam list."""
    rng = rng or random.Random(0)
    r = [background] * N
    for brg, hw, rg in objects:
        for i in range(N):
            if abs(A0 + i * INC - brg) <= hw:
                r[i] = min(r[i], rg)
    out = []
    for v in r:
        if rng.random() < dropout:
            out.append(float("inf"))
        else:
            out.append(max(0.06, v + rng.gauss(0, noise)))
    return out


def chain(label, x, y, z, scan, ask, t, **kw):
    dist, brg = distance_from_xyz(x, y, z), bearing_from_xz(x, z)
    lid = lidar_range_at(scan, A0, INC, brg)
    d = decide(label, dist, brg, lid, **kw)
    said = request_text(label) if d.action == "ask_to_move" and ask.should_ask(label, t) else None
    return d, lid, said


def main():
    res = []

    def rec(sid, req, desc, expected, got, ok, **extra):
        res.append(dict(id=sid, requirement=req, description=desc, expected=expected, got=got, passed=bool(ok), **extra))

    # S1 chair in the corridor, LiDAR agrees -> confirmed, one polite request, second after 20 s, then silence
    ask = AskManager(); sc = scan_with([(0.0, 0.12, 1.05)])
    seq = []
    for t in (0, 5, 21, 42, 63):
        d, lid, said = chain("chair", 0.0, 0.1, 1.0, sc, ask, t)
        seq.append((t, d.action, bool(said)))
    spoken_t = [t for t, _, s in seq if s]
    rec("S1", "R-OBS-02, R-SPK-01", "Chair 1.0 m ahead, LiDAR at 1.05 m; checked at t = 0, 5, 21, 42, 63 s",
        "requests at t=0 and t=21 only", f"requests at t={spoken_t}", spoken_t == [0, 21])

    # S2 poster/picture of a chair on a wall 3 m away: camera says 1.0 m object, LiDAR sees the wall at 3 m
    ask = AskManager(); sc = scan_with([(0.0, 0.5, 3.0)])
    d, lid, said = chain("chair", 0.0, 0.1, 1.0, sc, ask, 0)
    rec("S2", "R-OBS-03", "Camera sees a chair at 1.0 m but LiDAR only returns a wall at 3.0 m (false detection)",
        "unconfirmed, action monitor, silent", f"{d.source}/{d.action}/{bool(said)}", (not d.confirmed) and d.action == "monitor" and not said)

    # S3 person in the corridor -> yield, never asked to move
    ask = AskManager(); sc = scan_with([(0.0, 0.15, 1.2)])
    d, lid, said = chain("person", 0.0, 0.0, 1.2, sc, ask, 0)
    rec("S3", "R-PER-02", "Person 1.2 m ahead, LiDAR agrees", "yield, silent", f"{d.action}/{bool(said)}", d.action == "yield" and not said)

    # S4 chair off to the side (60 deg) -> not blocking
    ask = AskManager(); b = math.radians(60); sc = scan_with([(b, 0.1, 1.0)])
    x, z = -1.0 * math.sin(b), 1.0 * math.cos(b)
    d, lid, said = chain("chair", x, 0.1, z, sc, ask, 0)
    rec("S4", "R-OBS-04", "Chair 1.0 m away at 60 deg to the left", "monitor (outside corridor)", d.action, d.action == "monitor")

    # S5 fixed furniture blocking -> replan
    ask = AskManager(); sc = scan_with([(0.0, 0.3, 1.2)])
    d, lid, said = chain("diningtable", 0.0, 0.1, 1.2, sc, ask, 0)
    rec("S5", "R-OBS-05", "Dining table 1.2 m ahead", "replan, no spoken request", f"{d.action}/{bool(said)}", d.action == "replan" and not said)

    # S6 LiDAR dropout 30 % of beams with noise, chair still confirmed in >= 95 % of 200 trials
    rng = random.Random(7); ok = 0
    for k in range(200):
        sc = scan_with([(0.0, 0.12, 1.05)], noise=0.02, dropout=0.3, rng=rng)
        d, _, _ = chain("chair", 0.0, 0.1, 1.0, sc, AskManager(), 0)
        ok += d.confirmed
    rec("S6", "R-OBS-02", "Chair at 1.0 m; LiDAR noise 2 cm, 30 % beam dropout; 200 trials", ">= 95 % confirmed",
        f"{100 * ok / 200:.1f} % confirmed", ok >= 190, rate=ok / 200)

    # S7 stereo-depth error: depth jitter vs the 0.5 m tolerance at 1..4 m (error model Z^2*dd/(fB))
    fB, dd = 32.4, 0.25
    rows = [(z, z * z * dd / fB) for z in (1.0, 2.0, 3.0, 4.0)]
    worst = max(e for z, e in rows if z <= 3.0)
    rec("S7", "R-DEP-01", "Stereo depth error model at 1, 2, 3, 4 m (f*B = 32.4 px*m, dd = 0.25 px)",
        "error <= 0.5 m tolerance up to 3 m", "; ".join(f"{z:.0f} m: {e:.3f} m" for z, e in rows), worst <= 0.5,
        table=[dict(z_m=z, err_m=round(e, 4)) for z, e in rows])

    # S8 two people cross paths: IDs preserved
    tk = Tracker(); ida, idb = set(), set()
    for k in range(12):
        a = (-1.0 + 0.1 * k, 0.0, 2.5); b = (1.0 - 0.1 * k, 0.0, 2.5 + 0.02 * k)
        r = tk.update([a, b], 0.1 * k)
        if k >= 1:
            ida.add(r[0].id); idb.add(r[1].id)
    rec("S8", "R-TRK-01", "Two people walk towards and past each other (1 m/s closing speed) for 1.2 s at 10 Hz",
        "two tracks, each keeps its own ID through the crossing", f"{len(tk.tracks)} tracks; IDs {sorted(ida)} / {sorted(idb)}",
        len(tk.tracks) == 2 and len(ida) == 1 and len(idb) == 1 and ida != idb)

    # S9 person leaves view: track dropped after max_misses
    tk = Tracker(max_misses=10, min_hits=2)
    for k in range(3): tk.update([(0, 0, 2)], 0.1 * k)
    for k in range(12): tk.update([], 0.3 + 0.1 * k)
    rec("S9", "R-TRK-02", "Person leaves the view (12 empty frames, max_misses = 10)", "no tracks left", f"{len(tk.tracks)} tracks", len(tk.tracks) == 0)

    os.makedirs("evidence", exist_ok=True)
    json.dump(res, open("evidence/scenarios.json", "w"), indent=2)
    for r in res:
        print(f"{r['id']} {'PASS' if r['passed'] else 'FAIL'}  {r['description']}  ->  {r['got']}")
    sys.exit(0 if all(r["passed"] for r in res) else 1)


if __name__ == "__main__":
    main()
