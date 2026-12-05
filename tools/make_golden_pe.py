"""Golden data for the C++ port of aiomfac_py.phase_equilibrium (PhaseEquilibrium): tests/golden/pe.json.

usage: python tools/make_golden_pe.py [scenario ...]   (aiomfac_py v1.4.0, pure Python: do not install aiomfac_cpp)

Each scenario is one solver (organics, ions, T, constructor keywords, attribute settings) and a sequence of calls on
it, so that the warm starts kept between calls (speciation, child problems) are exercised as in aiomfac-python's tests.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from aiomfac_py import Component
from aiomfac_py.phase_equilibrium import PhaseEquilibrium
from aiomfac_py.sle import implied_ln_s_crit

PINIC = Component(2, "pinic_acid", ((1, 2), (2, 2), (3, 2), (4, 1), (137, 2)))
DLT = Component(2, "DLT", ((1, 2), (2, 2), (22, 2), (153, 2)))
PINONALD = Component(2, "pinonaldehyde", ((1, 2), (2, 1), (3, 2), (4, 1), (18, 1), (20, 1)))
ORGS = {"adipic": Component(2, "adipic acid", ((2, 4), (137, 2))),
        "glutaraldehyde": Component(3, "glutaraldehyde", ((2, 3), (20, 2))),
        "pinonic": Component(2, "pinonic acid", ((1, 2), (2, 2), (3, 2), (4, 1), (18, 1), (137, 1))),
        "nonacosane": Component(3, "nonacosane", ((1, 2), (2, 27)))}
GAS_IONS = ["Na+", "NH4+", "H+", "NO3-", "Cl-", "SO4--"]
DLT_IONS = ["Na+", "H+", "Cl-", "SO4--"]
CARB_IONS = ["Na+", "Cl-", "CO3--", "H+"]


def ansan(with_an):
    oir, f_an = 1.15, (0.222 if with_an else 0.0)
    m_org, m_as, m_an = oir / 184.19, (1 - f_an) / 132.14, f_an / 80.04
    feed = {"pinic_acid": m_org, "NH4+": 2 * m_as + m_an, "SO4--": m_as}
    if with_an:
        feed["NO3-"] = m_an
    return feed


def dlt_feed(r):
    m = 1 / 58.44
    return {"DLT": 3 / 206.19, "Na+": m, "Cl-": m, "H+": 2 * r * m, "SO4--": r * m}


def uhaero(pair, X):
    (o1, f1), (o2, f2) = pair
    feed = {"NH4+": X, "H+": 1.0 - X, "SO4--": 0.5}
    b = 0.25 * sum(feed.values())
    feed[ORGS[o1].name], feed[ORGS[o2].name] = f1 * b, f2 * b
    return [ORGS[o1], ORGS[o2]], feed


ORG_CARB = {"pinic_acid": 3 / 184.19, "Na+": 1 / 58.44 + 2e-3, "Cl-": 1 / 58.44, "H+": -2e-3}
F0 = ansan(False)
F1 = dict(F0, pinic_acid=1.04 * F0["pinic_acid"], **{"NH4+": 0.98 * F0["NH4+"], "SO4--": 0.98 * F0["SO4--"]})
LSC = {"ammonium_sulfate": implied_ln_s_crit("ammonium_sulfate", 300.0, 0.35), "ammonium_nitrate": 99.0,
       "AS_2AN": 99.0, "AS_3AN": 99.0}
FA_ORGS, FA_FEED = uhaero((("adipic", 0.15), ("glutaraldehyde", 0.85)), 0.7334)
PN_ORGS, PN_FEED = uhaero((("pinonic", 0.5), ("nonacosane", 0.5)), 0.992)

# (name, organics, ions, T, constructor kw, attribute settings, calls); a call is ("solve", feed, rh, kw) with
# kw["init"] = index of an earlier result of the scenario, ("set", attrs), ("rh_scan", feed, grid, kw) or
# ("drying_path", feed, grid, kw)
SCENARIOS = [
    ("pinic_as", [PINIC], ["NH4+", "SO4--"], 300.0, {}, {}, [
        ("solve", F0, 0.4169, dict(solids="none")),
        ("solve", F0, 0.30, dict(solids="none", max_liquids=1)),
        ("solve", F0, 0.30, dict(solids="none")),
        ("solve", F0, 0.30, dict(solids="all")),
        ("solve", {"pinic_acid": 0.01, "NH4+": 0.02, "SO4--": 0.01}, 0.4, dict(solids="none")),
        ("solve", F0, 0.30, dict(solids="none", init=4)),          # incompatible warm start
        ("solve", F1, 0.30, dict(solids="none", init=2)),          # projected warm start
        ("set", {"warm_project": 0.0}),
        ("solve", F1, 0.30, dict(solids="none", init=2))]),
    ("pinic_as_an", [PINIC], ["NH4+", "SO4--", "NO3-"], 300.0, {}, {}, [
        ("solve", ansan(True), 0.80, dict(solids="all")),
        ("solve", ansan(True), 0.60, dict(solids="all")),
        ("solve", ansan(True), 0.30, dict(solids="all")),
        ("solve", F0, 0.40, dict(solids="all")),                   # NO3- absent: child problem
        ("solve", F0, 0.40, dict(solids=["ammonium_sulfate", "ammonium_nitrate"])),
        ("drying_path", ansan(True), [0.60, 0.40, 0.30, 0.20], dict(ln_s_crit=LSC))]),
    ("pinic_as_barrier", [PINIC], ["NH4+", "SO4--", "NO3-"], 298.15, {}, {"inner_method": "barrier"}, [
        ("solve", ansan(True), 0.60, {})]),
    ("pinic_as_rand", [PINIC], ["NH4+", "SO4--"], 298.15, {}, {"inner_method": "rand"}, [
        ("solve", F0, 0.30, dict(solids="none"))]),
    ("pinic_as_schemes", [PINIC], ["NH4+", "SO4--"], 298.15, {}, {"hess_scheme": "central"}, [
        ("solve", F0, 0.30, dict(solids="none")),
        ("set", {"hess_scheme": "split", "tpd_method": "newton"}),
        ("solve", F0, 0.30, dict(solids="none")),
        ("set", {"tpd_method": "ss", "seed_method": "fixed"}),
        ("solve", F0, 0.30, dict(solids="none"))]),
    ("gas_open", [], GAS_IONS, 298.15, {}, {}, [
        ("solve", {"NH4+": 2.0, "SO4--": 1.0}, 0.8, dict(p_gas={"NH3": 1.0e-9, "HNO3": 1.0e-9}))]),
    ("gas_closed", [], GAS_IONS, 298.15, {}, {}, [
        ("solve", {"NH4+": 2e-6, "SO4--": 1e-6}, 0.8, dict(gas_total={"HNO3": 2e-6, "NH3": 3e-6}, n_air=41.0)),
        ("solve", {"Na+": 1e-5, "Cl-": 1e-5}, 0.8, dict(gas_total={"HNO3": 2e-5, "HCl": 0.0}, n_air=41.0))]),
    ("carbonate", [], CARB_IONS, 298.15, {}, {}, [
        ("solve", {"Na+": 1.1e-5, "Cl-": 1e-5, "H+": -1e-6}, 0.8, dict(p_gas={"CO2": 4.2e-4})),
        ("solve", {"Na+": 1.1e-5, "Cl-": 1e-5, "H+": -1e-6}, 0.8,
         dict(gas_total={"CO2": 4.2e-4 * 41.0 / (1 - 4.2e-4)}, n_air=41.0))]),
    ("org_hcl", [PINIC], DLT_IONS, 298.15, {}, {}, [
        ("solve", {"pinic_acid": 3.0 / 184.19, "Na+": 1 / 58.44, "Cl-": 1 / 58.44, "H+": 2 / 58.44,
                   "SO4--": 1 / 58.44}, 0.8, dict(solids="none", p_gas={"HCl": 1e-9}))]),
    ("org_carbonate", [PINIC], CARB_IONS, 298.15, {}, {}, [
        ("solve", ORG_CARB, 0.5, dict(solids="none", p_gas={"CO2": 4.2e-4}))]),
    ("org_carbonate_internal", [PINIC], CARB_IONS, 298.15, {"speciation": "internal"}, {}, [
        ("solve", ORG_CARB, 0.5, dict(solids="none", p_gas={"CO2": 4.2e-4}))]),
    ("dlt_traces", [DLT], DLT_IONS, 298.15, {}, {}, [
        ("solve", dlt_feed(1.5), 0.1, dict(solids="none", p_gas={"HCl": 1e-9})),
        ("solve", dlt_feed(0.75), 0.2, dict(solids="none", p_gas={"HCl": 1e-9}))]),
    ("dlt_internal", [DLT], DLT_IONS, 298.15, {"speciation": "internal"}, {}, [
        ("solve", dlt_feed(0.75), 0.2, dict(solids="none", p_gas={"HCl": 1e-9}))]),
    ("dlt_rand", [DLT], DLT_IONS, 298.15, {}, {"inner_method": "rand"}, [
        ("solve", dlt_feed(1.5), 0.5, dict(solids="none", p_gas={"HCl": 1e-9}))]),
    ("dlt_scan", [DLT], DLT_IONS, 298.15, {}, {}, [
        ("rh_scan", dlt_feed(3.0), [0.98, 0.95, 0.6, 0.3], dict(solids="none")),
        ("set", {"tpd_critical": 10.0, "tpd_critical_dist": 10.0}),
        ("solve", dlt_feed(3.0), 0.95, dict(solids="none"))]),
    ("pinonaldehyde", [PINONALD], [], 289.0, {}, {}, [
        ("solve", {"pinonaldehyde": 1.0}, 0.99825 - 0.0005, dict(solids="none"))]),
    ("dry", [], ["NH4+", "H+", "SO4--"], 298.15, {}, {}, [
        ("solve", {"NH4+": 0.95, "H+": 0.05, "SO4--": 0.5}, 0.0819, {}),
        ("solve", {"NH4+": 2.0, "SO4--": 1.0}, 0.3, {})]),
    ("uhaero_fallback", FA_ORGS, ["NH4+", "H+", "SO4--"], 298.15, {}, {}, [
        ("solve", FA_FEED, 0.3719, {})]),
    ("uhaero_3liq", PN_ORGS, ["NH4+", "H+", "SO4--"], 298.15, {}, {}, [
        ("solve", PN_FEED, 0.814, {})]),
]


def fl(v):
    v = float(v)
    return v if math.isfinite(v) else ("nan" if math.isnan(v) else ("inf" if v > 0 else "-inf"))


def arr(a):
    return None if a is None else [fl(v) for v in np.asarray(a, dtype=float)]


def result_json(r):
    return {
        "status": r.status, "T_K": r.T_K, "rh": r.rh, "names": list(r.names),
        "liquids": [{"amounts": arr(L.amounts), "ln_a": arr(L.ln_a), "names": list(L.names),
                     "species_names": None if L.species_names is None else list(L.species_names),
                     "species_amounts": arr(L.species_amounts), "species_ln_a": arr(L.species_ln_a)}
                    for L in r.liquids],
        "solids": [[k, fl(v)] for k, v in r.solids.items()], "si": [[k, fl(v)] for k, v in r.si.items()],
        "gibbs": fl(r.gibbs), "checks": [[k, fl(v)] for k, v in r.checks.items()], "tpd_min": fl(r.tpd_min),
        "n_outer": r.n_outer, "message": r.message, "gas": [[k, fl(v)] for k, v in r.gas.items()],
        "p_gas": [[k, fl(v)] for k, v in r.p_gas.items()], "tpd_nontrivial": fl(r.tpd_nontrivial),
        "near_critical": None if r.near_critical is None else [fl(v) for v in r.near_critical],
    }


def comp_json(c):
    return {"name": c.name, "subgroups": [list(s) for s in c.subgroups]}


def run(name, orgs, ions, T, ckw, attrs, calls):
    pe = PhaseEquilibrium(orgs, ions, T_K=T, **ckw)
    for k, v in attrs.items():
        setattr(pe, k, v)
    results, out_calls = [], []
    for c in calls:
        if c[0] == "set":
            for k, v in c[1].items():
                setattr(pe, k, v)
            out_calls.append({"op": "set", "attrs": c[1]})
            continue
        if c[0] == "solve":
            _, feed, rh, kw = c
            kw = dict(kw)
            init = kw.pop("init", None)
            r = [pe.solve(feed, rh, init=None if init is None else results[init], **kw)]
            out_calls.append({"op": "solve", "feed": [[k, v] for k, v in feed.items()], "rh": rh, "kw": kw,
                              "init": init, "result": len(results)})
        elif c[0] == "rh_scan":
            _, feed, grid, kw = c
            r = pe.rh_scan(feed, grid, **kw)
            out_calls.append({"op": "rh_scan", "feed": [[k, v] for k, v in feed.items()], "grid": grid, "kw": kw,
                              "result": len(results)})
        elif c[0] == "drying_path":
            _, feed, grid, kw = c
            r = pe.drying_path(feed, grid, **kw)
            out_calls.append({"op": "drying_path", "feed": [[k, v] for k, v in feed.items()], "grid": grid,
                              "kw": kw, "result": len(results)})
        results.extend(r)
    return {"name": name, "organics": [comp_json(o) for o in orgs], "ions": ions, "T_K": T, "ctor": ckw,
            "attrs": attrs, "calls": out_calls, "results": [result_json(r) for r in results]}


def main():
    only = set(sys.argv[1:])
    path = Path(__file__).resolve().parent.parent / "tests" / "golden" / "pe.json"
    data = json.loads(path.read_text()) if only and path.exists() else {"scenarios": []}
    done = {s["name"]: s for s in data["scenarios"]}
    for sc in SCENARIOS:
        if only and sc[0] not in only:
            continue
        t0 = time.time()
        done[sc[0]] = run(*sc)
        print(f"{sc[0]}: {len(done[sc[0]]['results'])} results, {time.time() - t0:.1f} s", flush=True)
    data["scenarios"] = [done[sc[0]] for sc in SCENARIOS if sc[0] in done]
    path.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
