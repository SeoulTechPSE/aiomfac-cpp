"""Golden data for the C++ tests: Python-port results (and, where available, the instrumented-Fortran dumps) for
every reference input of aiomfac-python's test suite, plus randomly perturbed points of the same systems.

usage: python tools/make_golden.py <path to aiomfac-python repo> [-o tests/golden/activity.json] [--random 6]

The C++ tests then check (a) C++ against Python at round-off level, and (b) C++ against Fortran no worse than the
Python port itself is (see tests/test_main.cpp).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SOURCES = [   # (directory under tests/reference, inputs subdir, dump subdir, dump name pattern)
    ("", "inputs", "debug_terms", "debug_terms_{n}.txt"),
    ("cases", "inputs", "debug_terms", "debug_terms_{n}.txt.gz"),
    ("ext", "inputs", "dumps", "debug_terms_{n}.txt.gz"),
    ("completion", "inputs", "dumps", "debug_terms_{n}.txt.gz"),
    ("carbonate", "inputs", "dumps", "debug_terms_{n}.txt.gz"),
    ("carb_sulf", "inputs", "dumps", "debug_terms_{n}.txt.gz"),
]


def arr(a):
    return [float(v) for v in np.asarray(a, dtype=float).ravel()]


def py_result(model, comp, T, basis):
    r = model.evaluate(comp, T, basis)
    nc, na = model.mixture.n_cation, model.mixture.n_anion
    return {"wtf": arr(r.wtf), "x": arr(r.x), "xn": arr(r.xn), "smc": arr(r.smc[:nc]), "sma": arr(r.sma[:na]),
            "ln_gamma_lr": arr(r.ln_gamma_lr), "ln_gamma_mr": arr(r.ln_gamma_mr), "ln_gamma_sr": arr(r.ln_gamma_sr),
            "ln_gamma": arr(r.ln_gamma), "gamma_neutral": arr(r.gamma_neutral), "activity": arr(r.activity),
            "ionic_strength": float(r.ionic_strength)}


def fortran_result(p):
    out = {"x": arr(p["X"]), "smc": arr(p["SMC"]), "sma": arr(p["SMA"]),
           "ln_gamma": arr(np.concatenate([p["lnactcoeff_n"], p["lnactcoeff_c"], p["lnactcoeff_a"]])),
           "activity": arr(p["activity"])}
    if "wtf" in p:
        out["wtf"] = arr(p["wtf"])
    return out


def perturb(rng, comp, basis):
    c = np.array(comp, dtype=float)
    rest = c[1:] * rng.uniform(0.5, 1.5, size=c.size - 1)
    s = rest.sum()
    if s >= 0.98:
        rest *= 0.98 / s
    return [1.0 - float(rest.sum())] + [float(v) for v in rest]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("-o", "--out", default=str(Path(__file__).resolve().parents[1] / "tests" / "golden" / "activity.json"))
    ap.add_argument("--random", type=int, default=6, help="random perturbations per reference point")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo / "src"))
    sys.path.insert(0, str(repo / "tests"))
    from aiomfac_py import ActivityModel, read_input_file          # noqa: E402
    from reference_utils import REF, parse_dump                     # noqa: E402

    rng = np.random.default_rng(20261205)
    systems = []
    for sub, inp, dmp, pat in SOURCES:
        base = REF / sub if sub else REF
        for f in sorted((base / inp).glob("input_*.txt")):
            n = f.stem.split("_", 1)[1]
            case = read_input_file(f)
            sysd = {"id": f"{sub or 'root'}/{n}", "components": [
                {"number": c.number, "name": c.name, "subgroups": [list(s) for s in c.subgroups]}
                for c in case.components], "basis": case.basis, "points": [], "error": None}
            try:
                model = ActivityModel(case.components)
            except Exception as e:                      # e.g. missing MR parameters: C++ must refuse too
                sysd["error"] = f"{type(e).__name__}: {e}"
                systems.append(sysd)
                continue
            dump = base / dmp / pat.format(n=n)
            pts = parse_dump(dump) if dump.exists() else None
            if pts is not None and len(pts) != case.npoints:
                pts = None
            for k in range(case.npoints):
                comp, T = [float(v) for v in case.fractions[k]], float(case.T_K[k])
                pt = {"T_K": T, "composition": comp, "kind": "reference", "py": py_result(model, comp, T, case.basis)}
                if pts is not None:
                    pt["fortran"] = fortran_result(pts[k])
                sysd["points"].append(pt)
                for _ in range(a.random):
                    c2 = perturb(rng, comp, case.basis)
                    T2 = float(np.clip(T + rng.uniform(-15.0, 15.0), 275.0, 320.0))
                    try:
                        res = py_result(model, c2, T2, case.basis)
                    except Exception:
                        continue
                    sysd["points"].append({"T_K": T2, "composition": c2, "kind": "random", "py": res})
            systems.append(sysd)
    try:
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    Path(a.out).write_text(json.dumps({"aiomfac_python_commit": commit, "systems": systems}))
    npts = sum(len(s["points"]) for s in systems)
    print(f"wrote {a.out}: {len(systems)} systems, {npts} points")


if __name__ == "__main__":
    main()
