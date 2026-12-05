"""Golden data for the C++ port of aiomfac_py.lle: tests/golden/lle.json.

usage: python tools/make_golden_lle.py   (with aiomfac_py v1.4.0 importable, pure Python: do not install aiomfac_cpp)

Records AiomfacGFE.g / grad / hess at a few compositions and the result of solve_pep (phase amounts, compositions,
convergence, number of outer iterations) for AIOMFAC systems and for the regular-solution toy of tests/test_lle.py.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from aiomfac_py import Component
from aiomfac_py.lle import AiomfacGFE, solve_pep, solve_pep_gfe
from aiomfac_py.spinodal import reduced_hessian, stability_determinant, stability_map

T_K = 298.15
WATER = Component(1, "Water", ((16, 1),))
BUTANOL = Component(2, "1-butanol", ((1, 1), (2, 3), (14, 1)))
GLYCEROL = Component(2, "glycerol", ((150, 2), (151, 1), (153, 3)))
NACL = Component(3, "NaCl", ((202, 1), (242, 1)))
H2SO4 = Component(4, "H2SO4", ((205, 2), (261, 1)))
PINIC = Component(2, "pinic_acid", ((1, 2), (2, 2), (3, 2), (4, 1), (137, 2)))
AS = Component(3, "(NH4)2SO4", ((204, 2), (261, 1)))


class RegularSolutionGFE:
    """tests/test_lle.py: g = x1 ln x1 + x2 ln x2 + Omega x1 x2 (degree-1 homogeneous extension)."""
    n_species = 2

    def __init__(self, omega):
        self.omega = float(omega)

    def g(self, x):
        x = np.asarray(x, dtype=float); xh = x / x.sum(); x1, x2 = xh
        return float(x.sum() * (x1 * math.log(x1) + x2 * math.log(x2) + self.omega * x1 * x2))

    def grad(self, x):
        x = np.asarray(x, dtype=float); xh = x / x.sum(); x1, x2 = xh
        return np.array([math.log(x1) + self.omega * x2 * x2, math.log(x2) + self.omega * x1 * x1])

    def hess(self, x):
        x = np.asarray(x, dtype=float); xh = x / x.sum(); x1, x2 = xh; tot = x.sum()
        H = np.zeros((2, 2))
        H[0, 0] = (1.0 / x1 - 2.0 * self.omega * x2) / tot
        H[1, 1] = (1.0 / x2 - 2.0 * self.omega * x1) / tot
        H[0, 1] = H[1, 0] = -x1 * H[0, 0] / x2
        return H


def comp_json(cs):
    return [[c.number, c.name, [list(s) for s in c.subgroups]] for c in cs]


def res_json(r, dt):
    return {"y": r.y.tolist(), "x": r.x.tolist(), "converged": bool(r.converged), "n_outer_iter": r.n_outer_iter,
            "nu_final": r.nu_final, "time_py": dt}


SYSTEMS = [
    ("water_butanol", [WATER, BUTANOL], [[0.5, 0.5], [0.9, 0.1], [0.97, 0.03]]),
    ("water_butanol_nacl", [WATER, BUTANOL, NACL], [[0.8, 0.15, 0.05], [0.6, 0.35, 0.05]]),
    ("water_pinic_as", [WATER, PINIC, AS], [[0.85, 0.1, 0.05]]),
    ("water_glycerol_nacl", [WATER, GLYCEROL, NACL], [[0.8, 0.1, 0.1]]),
    ("water_glycerol_nacl_h2so4", [WATER, GLYCEROL, NACL, H2SO4], [[0.85, 0.05, 0.05, 0.05]]),
]
POINTS = {"water_butanol": [[0.5, 0.5], [0.95, 0.05]],
          "water_butanol_nacl": [[0.8, 0.15, 0.05], [5.0, 1.0, 0.3]],
          "water_pinic_as": [[0.85, 0.1, 0.05]],
          "water_glycerol_nacl": [[0.8, 0.1, 0.1]],
          "water_glycerol_nacl_h2so4": [[5.0, 0.3, 0.2, 0.15], [0.85, 0.05, 0.05, 0.05]]}
TOY = [(1.0, [0.5, 0.5], 1e-11, 200), (1.5, [0.5, 0.5], 1e-11, 200), (3.0, [0.5, 0.5], 1e-11, 200),
       (4.0, [0.5, 0.5], 1e-11, 200), (6.0, [0.5, 0.5], 1e-12, 300), (3.5, [0.35, 0.65], 1e-12, 200),
       (4.0, [0.2, 0.8], 1e-12, 200)]


def main():
    out = {"T_K": T_K, "systems": [], "toy": []}
    for name, comps, feeds in SYSTEMS:
        gfe = AiomfacGFE(comps, T_K)
        pts = []
        for x in POINTS[name]:
            x = np.array(x)
            pts.append({"x": x.tolist(), "g": gfe.g(x), "grad": gfe.grad(x).tolist(), "hess": gfe.hess(x).tolist(),
                        "reduced_hessian": reduced_hessian(gfe, x).tolist(),
                        "reduced_hessian_dep0": reduced_hessian(gfe, x, dep_index=0).tolist(),
                        "stability_determinant": stability_determinant(gfe, x)})
        solves = []
        for b in feeds:
            t = time.perf_counter()
            r = solve_pep(comps, np.array(b), T_K)
            dt = time.perf_counter() - t
            solves.append({"b": b, **res_json(r, dt)})
            print(f"{name} b={b}: {len(r.y)} phases, conv={r.converged}, it={r.n_outer_iter}, {dt:.2f}s",
                  file=sys.stderr)
        out["systems"].append({"name": name, "components": comp_json(comps), "points": pts, "solves": solves})
    rng = np.random.default_rng(7)
    out["stability_maps"] = []
    for name, comps, _ in SYSTEMS[:3]:
        n = len(comps)
        X = rng.dirichlet(np.ones(n) * 0.7, size=40)
        X[0] = np.eye(n)[0] * 0.999 + 0.001 / n          # near-pure water
        X[1] = np.eye(n)[-1] * 0.999 + 0.001 / n         # near-pure last component (salt for ternaries)
        L = stability_map(comps, T_K, X)
        out["stability_maps"].append({"name": name, "components": comp_json(comps), "X": X.tolist(),
                                      "L": [None if not np.isfinite(v) else float(v) for v in L]})
    for omega, b, tol, mo in TOY:
        r = solve_pep_gfe(RegularSolutionGFE(omega), np.array(b), tol=tol, max_outer=mo)
        out["toy"].append({"omega": omega, "b": b, "tol": tol, "max_outer": mo, **res_json(r, 0.0)})
    path = Path(__file__).resolve().parents[1] / "tests" / "golden" / "lle.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path, file=sys.stderr)


if __name__ == "__main__":
    main()
