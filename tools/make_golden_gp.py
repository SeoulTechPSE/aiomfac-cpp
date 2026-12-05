"""Golden data for the C++ port of aiomfac_py.gp_partition: tests/golden/gp_partition.json.

usage: python tools/make_golden_gp.py   (aiomfac_py v1.4.0, pure Python: do not install aiomfac_cpp)
Cases follow tests/test_gp_partition.py.
"""
import json
import sys
import time
from pathlib import Path

from aiomfac_py import Component
from aiomfac_py.gp_partition import VolatileSpecies, gp_partition

GLY1 = Component(2, "glycerol", ((150, 2), (151, 1), (153, 3)))
AS1 = Component(3, "(NH4)2SO4", ((204, 2), (261, 1)))
ONE = [VolatileSpecies(GLY1, 92.094e-3, 2.284e-2, 3.0e-8)]
FOUR = [VolatileSpecies(Component(2, "1,6-hexanediol", ((142, 4), (150, 2), (153, 2))), 1.18172e-1, 5.695e-2, 3.0e-8),
        VolatileSpecies(Component(3, "glycerol", ((150, 2), (151, 1), (153, 3))), 9.20940e-2, 2.284e-2, 3.0e-8),
        VolatileSpecies(Component(4, "1,2,10-decanetriol", ((142, 7), (150, 2), (151, 1), (153, 3))), 1.90276e-1,
                        1.826e-4, 3.0e-8),
        VolatileSpecies(Component(5, "1,2,5,8-octanetetrol", ((142, 4), (150, 2), (151, 2), (153, 4))), 1.78224e-1,
                        6.725e-5, 3.0e-8)]
AS6 = Component(6, "(NH4)2SO4", ((204, 2), (261, 1)))

CASES = [("one", ONE, AS1, 0.3, dict()), ("one", ONE, AS1, 0.7, dict()), ("one", ONE, AS1, 0.95, dict()),
         ("one", ONE, AS1, 0.7, dict(method="successive_substitution")),
         ("one", ONE, AS1, 0.8, dict(method="pseudo_transient")),
         ("four", FOUR, AS6, 0.6, dict(check_lle=False)),
         ("four", FOUR, AS6, 0.99, dict(max_iter=50, tol=1e-4, check_lle=False)),
         ("four", FOUR, AS6, 0.6, dict(method="successive_substitution", check_lle=False)),
         ("four", FOUR, AS6, 0.85, dict(method="pseudo_transient", check_lle=False)),
         ("four", FOUR, AS6, 0.4, dict())]


def sp(s):
    c = s.component
    return {"component": [c.number, c.name, [list(x) for x in c.subgroups]], "M": s.M, "p0_Pa": s.p0_Pa,
            "n_total": s.n_total}


def main():
    out = []
    for name, orgs, salt, RH, kw in CASES:
        t = time.perf_counter()
        r = gp_partition(salt, orgs, n_salt=1.0e-8, T_K=298.15, RH=RH, V_gas_m3=1.0, **kw)
        dt = time.perf_counter() - t
        out.append({"name": name, "organics": [sp(s) for s in orgs],
                    "salt": [salt.number, salt.name, [list(x) for x in salt.subgroups]], "n_salt": 1.0e-8,
                    "T_K": 298.15, "RH": RH, "V_gas_m3": 1.0, "kw": kw, "time_py": dt,
                    "converged": bool(r.converged), "n_iter": int(r.n_iter), "n_water_PM": r.n_water_PM,
                    "n_org_PM": r.n_org_PM.tolist(), "n_org_gas": r.n_org_gas.tolist(),
                    "activities_org": [float(v) for v in r.activities_org], "aw": r.aw,
                    "phases_y": r.phases.y.tolist(), "phases_x": r.phases.x.tolist(),
                    "phases_converged": bool(r.phases.converged)})
        print(f"{name} RH={RH} {kw}: conv={r.converged} it={r.n_iter} aw={r.aw:.6f} phases={len(r.phases.y)} "
              f"{dt:.2f}s", file=sys.stderr)
    p = Path(__file__).resolve().parents[1] / "tests" / "golden" / "gp_partition.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
