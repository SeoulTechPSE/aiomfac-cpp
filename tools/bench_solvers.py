"""Phase-equilibrium solves of aiomfac-python's benchmarks/pe_bench.py with the Python core and with the C++ core.

usage: python tools/bench_solvers.py <path to aiomfac-python repo> [case ...]

Each (core, case) pair runs in a fresh interpreter, so caches do not carry over. Reported per case: the result
(status, number of liquids, solids, Gibbs energy), the number of activity evaluations and the wall time.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT = ["llps_as", "llps_an_solid", "carbonate_closed", "org_carbonate"]   # the DLT cases need epam.indigo

CHILD = r"""
import json, runpy, sys, time
if sys.argv[2] == "cpp":
    import aiomfac_cpp; aiomfac_cpp.install()
m = runpy.run_path(sys.argv[1])
cnt = m["COUNT"]; cnt["n"] = 0
t0 = time.perf_counter()
r = m["CASES"][sys.argv[3]]()
dt = time.perf_counter() - t0
print(json.dumps({"status": r.status, "liq": r.n_liquids, "solids": sorted(r.solids), "F": r.gibbs,
                  "evals": cnt["n"], "time": dt}))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("cases", nargs="*")
    a = ap.parse_args()
    bench = str(Path(a.repo).resolve() / "benchmarks" / "pe_bench.py")
    cases = a.cases or DEFAULT
    print(f"{'case':18s} {'core':4s} {'status':10s} {'liq':>3s} {'solids':28s} {'F':>20s} {'evals':>6s} {'time [s]':>9s}")
    for case in cases:
        res = {}
        for core in ("py", "cpp"):
            out = subprocess.run([sys.executable, "-W", "ignore", "-c", CHILD, bench, core, case],
                                 capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
            r = res[core] = json.loads(out)
            print(f"{case:18s} {core:4s} {r['status']:10s} {r['liq']:3d} {','.join(r['solids']):28s} {r['F']:20.12e} "
                  f"{r['evals']:6d} {r['time']:9.3f}")
        p, c = res["py"], res["cpp"]
        same = p["liq"] == c["liq"] and p["solids"] == c["solids"] and abs(p["F"] - c["F"]) <= 1e-8 * max(1, abs(p["F"]))
        print(f"{'':18s} speed-up {p['time'] / c['time']:6.1f}x, same state: {same}, |dF| = {abs(p['F'] - c['F']):.2e}")


if __name__ == "__main__":
    main()
