#!/usr/bin/env python3
"""Line coverage of mesa_vision/core.py and desk_tools.py by the unit tests, using only the standard library
(sys.settrace + ast to find executable lines). coverage.py gives the same figure; this keeps CI dependency-free."""
import ast, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "src", "mesa_vision")
sys.path.insert(0, PKG)
TARGETS = [os.path.join(PKG, "mesa_vision", f) for f in ("core.py", "desk_tools.py")]


def executable(path):
    tree = ast.parse(open(path).read())
    lines = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.stmt) and not isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            if isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant) and isinstance(n.value.value, str):
                continue                                   # docstrings
            lines.add(n.lineno)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            lines.add(n.lineno)
    return lines


def main(tests):
    hit = {t: set() for t in TARGETS}

    def tracer(frame, event, arg):
        fn = frame.f_code.co_filename
        if fn in hit:
            if event == "line":
                hit[fn].add(frame.f_lineno)
            return tracer
        return tracer if event == "call" else None

    import pytest
    sys.settrace(tracer)
    rc = pytest.main(["-q", "-p", "no:cacheprovider"] + tests)
    sys.settrace(None)
    out, tot_e, tot_h = {}, 0, 0
    for t in TARGETS:
        ex = executable(t); h = hit[t] & ex
        out[os.path.basename(t)] = dict(executable=len(ex), covered=len(h), missed=sorted(ex - h))
        tot_e += len(ex); tot_h += len(h)
        print(f"{os.path.basename(t)}: {len(h)}/{len(ex)} lines = {100 * len(h) / len(ex):.1f} %  missed: {sorted(ex - h)}")
    print(f"TOTAL {tot_h}/{tot_e} = {100 * tot_h / tot_e:.1f} %")
    os.makedirs("evidence", exist_ok=True)
    json.dump(dict(tests=tests, total_pct=round(100 * tot_h / tot_e, 1), files=out), open(f"evidence/coverage_{'core' if len(tests)==1 else 'all'}.json", "w"), indent=2)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or [os.path.join(PKG, "test")]))
