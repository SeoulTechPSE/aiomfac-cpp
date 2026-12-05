"""Python side of the activity benchmark: times ActivityModel.evaluate on the reference points of the golden data
and writes those points to tests/golden/bench_points.txt for bench/bench_activity.cpp.

usage: python tools/bench_python.py <path to aiomfac-python repo> [--repeats 20]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--repeats", type=int, default=20)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.repo).resolve() / "src"))
    from aiomfac_py import ActivityModel, Component

    g = json.loads((ROOT / "tests" / "golden" / "activity.json").read_text())
    lines = []
    print(f"{'system':16s} {'points':>6s} {'us/evaluate':>14s}")
    for s in g["systems"]:
        if s["error"]:
            continue
        pts = [p for p in s["points"] if p["kind"] == "reference"]
        comps = [Component(c["number"], c["name"], tuple(tuple(x) for x in c["subgroups"])) for c in s["components"]]
        lines.append(f"SYSTEM {s['id']} {s['basis']} {len(comps)}")
        for c in comps:
            lines.append("COMP " + str(len(c.subgroups)) + " " + " ".join(f"{a} {b}" for a, b in c.subgroups))
        for p in pts:
            lines.append("POINT " + repr(p["T_K"]) + " " + " ".join(repr(v) for v in p["composition"]))
        model = ActivityModel(comps)
        for p in pts:
            model.evaluate(p["composition"], p["T_K"], s["basis"])
        t0 = time.perf_counter()
        for _ in range(a.repeats):
            for p in pts:
                model.evaluate(p["composition"], p["T_K"], s["basis"])
        us = (time.perf_counter() - t0) / (a.repeats * len(pts)) * 1e6
        print(f"{s['id']:16s} {len(pts):6d} {us:14.2f}")
    (ROOT / "tests" / "golden" / "bench_points.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
