"""Golden data for the SciPy ports in src/optimize.cpp: tests/golden/optimize.json.

usage: python tools/make_golden_optimize.py   (SciPy 1.15)
The problems are analytic; tests/test_optimize.cpp defines the same functions.
"""
import json
import math
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq, least_squares, linprog, minimize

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


def rosen_s(x):
    return float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2)


def softmax_quad(th):     # the shape of sle._tangent_plane's f_t: a function of softmax(theta)
    t = np.exp(th - np.max(th)); t /= t.sum()
    w = np.array([0.3, -0.2, 0.5, 0.1][:len(th)])
    return float(np.sum(t * np.log(t + 1e-3)) + w @ t + 2.0 * (t[0] - 0.25) ** 2)


def bowl(x):
    return float(np.sum((np.arange(1, len(x) + 1) * (x - 0.5)) ** 2) + 0.1 * np.sum(x ** 4))


BFGS = [("rosen", rosen_s, [-1.2, 1.0], 1e-8, 35), ("rosen_long", rosen_s, [-1.2, 1.0], 1e-6, -1),
        ("softmax3", softmax_quad, [0.0, -1.0, 0.5], 1e-8, 35), ("softmax4", softmax_quad, [0.2, 0.1, -2.0, 1.0], 1e-8, 35),
        ("bowl", bowl, [3.0, -2.0, 1.0, 0.0, 4.0], 1e-8, 35)]

# (c, A_ub, b_ub, A_eq, b_eq, bounds); bounds as (lo, hi) with None = infinite
LP = [("basic", [-1, 4], [[-3, 1], [1, 2]], [6, 4], None, None, [(None, None), (-3, None)]),
      ("sle_dry", [-3.2, -5.1, -4.0], None, None, [[1, 0, 1], [1, 2, 0], [0, 1, 1]], [1.0, 1.5, 0.8], [(0, None)] * 3),
      ("degenerate_dual", [-2.0, -3.0], None, None, [[1, 0], [0, 1], [1, 1]], [0.5, 0.5, 1.0], [(0, None)] * 2),
      ("l1_fit", [0, 0, 1, 1], [[1, 0, -1, 0], [0, 1, 0, -1], [-1, 0, -1, 0], [0, -1, 0, -1], [1, 1, 0, 0]],
       [0.3, -0.2, -0.3, 0.2, 0.05], [[0.5, 0.5, 0, 0]], [0.04], [(None, None)] * 2 + [(0, None)] * 2),
      ("infeasible", [1, 1], None, None, [[1, 1]], [-1.0], [(0, None)] * 2),
      ("unbounded", [-1, 0], [[0, 1]], [1.0], None, None, [(0, None), (None, None)]),
      ("free_cols", [1.0, -1.0, 0.5], [[1, 1, 0], [0, 1, 1]], [2.0, 3.0], [[1, -1, 1]], [0.5],
       [(0, None), (None, None), (None, 1e-3)])]


def main():
    out = {"scipy": scipy.__version__, "lsq": [], "brentq": [], "bfgs": [], "linprog": []}
    for name, f, x0, gtol, mi in BFGS:
        opts = {"gtol": gtol} if mi < 0 else {"gtol": gtol, "maxiter": mi}
        r = minimize(f, np.array(x0, float), method="BFGS", options=opts)
        out["bfgs"].append({"name": name, "x0": x0, "gtol": gtol, "maxiter": mi, "x": r.x.tolist(), "fun": float(r.fun),
                            "nit": int(r.nit), "nfev": int(r.nfev), "njev": int(r.njev), "status": int(r.status)})
    for name, c, Aub, bub, Aeq, beq, bnds in LP:
        r = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bnds, method="highs")
        e = {"name": name, "c": c, "A_ub": Aub, "b_ub": bub, "A_eq": Aeq, "b_eq": beq,
             "lb": [-1e308 * 10 if b[0] is None else b[0] for b in bnds],
             "ub": [1e308 * 10 if b[1] is None else b[1] for b in bnds], "status": int(r.status)}
        e["lb"] = [None if v == -math.inf else v for v in e["lb"]]
        e["ub"] = [None if v == math.inf else v for v in e["ub"]]
        if r.x is not None:
            e.update(x=r.x.tolist(), fun=float(r.fun), eqlin=r.eqlin.marginals.tolist(),
                     ineqlin=r.ineqlin.marginals.tolist())
        out["linprog"].append(e)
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
    for e in out["bfgs"]:
        print(e["name"], e["fun"], e["nit"], e["nfev"], e["status"])
    for e in out["linprog"]:
        print(e["name"], e["status"], e.get("x"), e.get("eqlin"), e.get("ineqlin"))


if __name__ == "__main__":
    main()
