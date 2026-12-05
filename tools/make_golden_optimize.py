"""Golden data for the SciPy ports in src/optimize.cpp: tests/golden/optimize.json.

usage: python tools/make_golden_optimize.py   (SciPy 1.15)
The problems are analytic; tests/test_optimize.cpp defines the same functions.
"""
import json
import math
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq, least_squares

T = np.linspace(0.0, 2.0, 9)
Y = 2.5 * np.exp(-1.3 * T) + 0.05 * np.sin(7 * T)


def rosen(x):
    return np.array([10 * (x[1] - x[0] ** 2), 1 - x[0]])


def expfit(x):
    return x[0] * np.exp(x[1] * T) - Y


def powell3(x):
    return np.array([x[0] + 10 * x[1], math.sqrt(5) * (x[2] - 0.3), (x[1] - 2 * x[2]) ** 2, x[0] - x[2] ** 2])


def satur(x):   # one variable driven to its upper bound, one to its lower bound
    return np.array([x[0] - 2.0, 0.5 * (x[1] + 1.0), x[0] * x[1] - 0.3, math.log(1 + x[2]) - 0.2])


LSQ = [("rosen", rosen, [-1.2, 0.4], [-2, -2], [2, 0.5], 1e-8, 1e-8, 1e-8, None),
       ("rosen_tight", rosen, [0.5, 0.2], [0, 0], [0.9, 0.7], 1e-10, 1e-10, 1e-10, 200),
       ("expfit", expfit, [1.0, -0.2], [0, -5], [10, 0], 1e-8, 1e-8, 1e-8, None),
       ("powell3", powell3, [0.5, 0.5, 0.5], [0, 0, 0], [1, 1, 1], 1e-10, 1e-10, 1e-10, 300),
       ("satur", satur, [0.5, 0.5, 0.5], [0, 0, 0], [1, 1, 1], 1e-10, 1e-10, 1e-10, 20),
       ("expfit_budget", expfit, [5.0, -4.0], [0, -5], [10, 0], 1e-12, 1e-12, 1e-12, 7)]

BRENT = [("cubic", lambda x: x ** 3 - 2 * x - 5, 2.0, 3.0, 2e-12, 8.881784197001252e-16, 100),
         ("cosx", lambda x: math.cos(x) - x, 0.0, 1.0, 1e-9, 1e-7, 60),
         ("steep", lambda x: math.tanh(50 * (x - 0.3)), -1.0, 2.0, 2e-12, 8.881784197001252e-16, 100),
         ("maxiter", lambda x: x ** 3 - 2 * x - 5, 2.0, 3.0, 1e-15, 8.881784197001252e-16, 3)]


def main():
    out = {"scipy": scipy.__version__, "lsq": [], "brentq": []}
    for name, f, x0, lb, ub, ftol, xtol, gtol, mnf in LSQ:
        r = least_squares(f, np.array(x0, float), bounds=(np.array(lb, float), np.array(ub, float)), method="trf",
                          ftol=ftol, xtol=xtol, gtol=gtol, max_nfev=mnf)
        out["lsq"].append({"name": name, "x0": x0, "lb": lb, "ub": ub, "ftol": ftol, "xtol": xtol, "gtol": gtol,
                           "max_nfev": -1 if mnf is None else mnf, "x": r.x.tolist(), "fun": r.fun.tolist(),
                           "cost": r.cost, "nfev": int(r.nfev), "njev": int(r.njev), "status": int(r.status)})
    for name, f, a, b, xtol, rtol, mi in BRENT:
        x, rr = brentq(f, a, b, xtol=xtol, rtol=rtol, maxiter=mi, full_output=True, disp=False)
        out["brentq"].append({"name": name, "a": a, "b": b, "xtol": xtol, "rtol": rtol, "maxiter": mi, "root": x,
                              "iterations": rr.iterations, "function_calls": rr.function_calls,
                              "converged": bool(rr.converged)})
    p = Path(__file__).resolve().parents[1] / "tests" / "golden" / "optimize.json"
    p.write_text(json.dumps(out, indent=1))
    for e in out["lsq"]:
        print(e["name"], e["x"], e["nfev"], e["njev"], e["status"])
    for e in out["brentq"]:
        print(e["name"], e["root"], e["iterations"], e["converged"])


if __name__ == "__main__":
    main()
