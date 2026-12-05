"""Golden data for the C++ ports of aiomfac_py.solids / gases / sle: tests/golden/sle.json.

usage: python tools/make_golden_sle.py   (aiomfac_py v1.4.0, pure Python: do not install aiomfac_cpp)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from aiomfac_py.gases import GASES
from aiomfac_py.sle import AqueousIons, SLESolver, binary_saturation, feed_from_salts, implied_ln_s_crit
from aiomfac_py.solids import SOLIDS, solids_for_ions

T0 = 298.15
NAS = feed_from_salts({"NaCl": 1.0, "(NH4)2SO4": 1.0})
NAK = feed_from_salts({"NaCl": 1.0, "KCl": 1.0})
GAS_IONS = ["Na+", "NH4+", "H+", "NO3-", "Cl-", "SO4--"]
CO2_FEED = {"Na+": 1.1e-5, "Cl-": 1e-5, "H+": -1e-6}

# scenarios: one solver (ions, solids, mode) and a sequence of calls on it, in the order of aiomfac-python's tests
SCENARIOS = [
    ("nacl_kcl", ["Na+", "K+", "Cl-"], None, None, [
        ("solve", dict(feed=NAK, T=T0, rh=0.82)), ("solve", dict(feed=NAK, T=T0, rh=0.76)),
        ("solve", dict(feed=NAK, T=T0, rh=0.70)), ("deliquescence_rh", dict(feed=NAK, T=T0)),
        ("full_dissolution_rh", dict(feed=NAK, T=T0))]),
    ("nacl_as", ["Na+", "NH4+", "Cl-", "SO4--"], None, None,
     [("solve", dict(feed=NAS, T=T0, rh=rh)) for rh in (0.97, 0.80, 0.72, 0.66, 0.64, 0.55)]),
    ("nacl_as_scan", ["Na+", "NH4+", "Cl-", "SO4--"], None, None, [
        ("scan_rh", dict(feed=NAS, T=T0, grid=[0.55, 0.62, 0.65, 0.68, 0.72, 0.80, 0.9], descending=False)),
        ("scan_rh", dict(feed=NAS, T=T0, grid=[0.55, 0.65, 0.72, 0.9], descending=True)),
        ("aqueous_state", dict(feed=NAS, T=T0, rh=0.6))]),
    ("five_ions", ["Na+", "K+", "NH4+", "Cl-", "SO4--"], None, None, [
        ("solve", dict(feed=NAS, T=T0, rh=0.65)), ("solve", dict(feed=NAK, T=T0, rh=0.76)),
        ("solve", dict(feed=feed_from_salts({"KCl": 1.0, "NH4Cl": 0.5, "NaCl": 0.3}), T=T0, rh=0.78)),
        ("solve", dict(feed=feed_from_salts({"KCl": 1.0, "NH4Cl": 0.5, "NaCl": 0.3}), T=273.15 + 40, rh=0.70))]),
    ("nacl_effl", ["Na+", "Cl-"], None, None, [
        ("efflorescence_rh", dict(feed=feed_from_salts({"NaCl": 1.0}), T=T0, crit=implied_ln_s_crit("halite", T0, 0.45))),
        ("efflorescence_rh", dict(feed=feed_from_salts({"NaCl": 1.0}), T=T0, crit=0.0)),
        ("efflorescence_rh", dict(feed=feed_from_salts({"NaCl": 1.0}), T=T0, crit={"halite": 0.3}))]),
    ("acid_alias", ["NH4+", "HSO4-", "SO4--"], None, None, [
        ("solve", dict(feed={"NH4+": 1.0, "HSO4-": 1.0}, T=T0, rh=0.6)),
        ("solve", dict(feed=feed_from_salts({"NH4HSO4": 1.0}), T=T0, rh=0.6))]),
    ("acid", ["NH4+", "H+", "SO4--"], None, None,
     [("solve", dict(feed=feed_from_salts({"(NH4)2SO4": 1.0, "H2SO4": 0.5}), T=T0, rh=rh)) for rh in (0.45, 0.60, 0.75)]
     + [("solve", dict(feed=feed_from_salts({"NH4HSO4": 1.0}), T=T0, rh=rh)) for rh in (0.35, 0.43)]
     + [("solve", dict(feed=feed_from_salts({"(NH4)3H(SO4)2": 1.0}), T=T0, rh=rh)) for rh in (0.67, 0.73)]
     + [("solve", dict(feed={"SO4--": 1.0, "H+": f, "NH4+": 2.0 - f}, T=T0, rh=0.30)) for f in (0.2, 0.6, 1.0, 1.8)]
     + [("solve", dict(feed={"SO4--": 1.0, "H+": 2.0}, T=T0, rh=0.60))]),
    ("na_acid", ["Na+", "H+", "SO4--"], None, None, [
        ("solve", dict(feed={"Na+": 1.0, "H+": 1.0, "SO4--": 1.0}, T=T0, rh=0.30)),
        ("solve", dict(feed={"Na+": 1.0, "H+": 1.0, "SO4--": 1.0}, T=T0, rh=0.90))]),
    ("nac", ["Na+", "CO3--", "H+"], None, None,
     [("solve", dict(feed={"Na+": 2e-6, "CO3--": 1e-6}, T=T0, rh=rh)) for rh in (0.8, 0.5, 0.1, 0.95)]
     + [("solve", dict(feed={"Na+": 1e-6, "CO3--": 1e-6, "H+": 1e-6}, T=T0, rh=0.9))]),
    ("nacl_co2", ["Na+", "Cl-", "CO3--", "H+"], None, None,
     [("solve", dict(feed=CO2_FEED, T=T0, rh=0.8, p_gas=[["CO2", p]])) for p in (1e-4, 4.2e-4, 1e-3)]
     + [("solve_closed", dict(feed=CO2_FEED, gas_total=[["CO2", 4.2e-4 * 41.0 / (1 - 4.2e-4)]], T=T0, rh=0.8,
                              n_air=41.0)),
        ("solve", dict(feed=CO2_FEED, T=T0, rh=0.8, p_gas=[["CO2", 4.2e-4]]))]),
    ("gas", GAS_IONS, None, None, [
        ("solve", dict(feed={"NH4+": 2.0, "SO4--": 1.0}, T=T0, rh=0.8, p_gas=[["NH3", 1e-9], ["HNO3", 1e-9]])),
        ("solve", dict(feed={"Na+": 1.0, "Cl-": 1.0}, T=T0, rh=0.3, p_gas=[["NH3", 1e-8], ["HNO3", 1e-8]])),
        ("solve_closed", dict(feed={"NH4+": 1e-5, "NO3-": 1e-5}, gas_total=[["HNO3", 0.0], ["NH3", 0.0]], T=T0, rh=0.3,
                              n_air=1e-3)),
        ("solve_closed", dict(feed={"NH4+": 1e-8, "NO3-": 1e-8}, gas_total=[["HNO3", 0.0], ["NH3", 0.0]], T=T0, rh=0.3,
                              n_air=41.0)),
        ("solve_closed", dict(feed={"NH4+": 2e-6, "SO4--": 1e-6}, gas_total=[["HNO3", 2e-6], ["NH3", 3e-6]], T=T0,
                              rh=0.8, n_air=41.0)),
        ("solve_closed", dict(feed={"Na+": 1e-5, "Cl-": 1e-5}, gas_total=[["HNO3", 2e-5], ["HCl", 0.0]], T=T0, rh=0.8,
                              n_air=41.0))]),
    ("modes", ["Na+", "NH4+", "Cl-", "SO4--"], ["halite", "ammonium_sulfate", "sal_ammoniac", "thenardite"], "anchored",
     [("solve", dict(feed=NAS, T=T0, rh=0.7)), ("solve", dict(feed=NAS, T=283.15, rh=0.5))]),
]

BINARY = [(k, T0) for k in ("halite", "sylvite", "sal_ammoniac", "nitratine", "niter", "ammonium_nitrate",
                           "ammonium_sulfate", "arcanite", "Mg_nitrate_6H2O", "ammonium_bisulfate", "letovicite")] + \
         [("halite", 313.15), ("sylvite", 293.15), ("ammonium_sulfate", 313.15), ("arcanite", 333.15),
          ("mirabilite", 303.15), ("thenardite", 303.15), ("mirabilite", 307.15), ("thenardite", 307.15)]


def res_json(r, dt):
    return {"status": r.status, "T_K": r.T_K, "rh": r.rh, "ions": list(r.ions), "feed": dict(r.feed),
            "solids": dict(r.solids), "aq_ions": dict(r.aq_ions), "water_kg": r.water_kg,
            "molality": dict(r.molality), "ln_a": dict(r.ln_a), "si": dict(r.si), "active": list(r.active),
            "gibbs": r.gibbs, "n_newton": r.n_newton, "n_outer": r.n_outer, "message": r.message,
            "n_eval": r.n_eval, "gas": dict(r.gas), "p_gas": dict(r.p_gas), "time_py": dt}


def run_op(sol, op, a):
    if op == "solve":
        return [res_json(sol.solve(a["feed"], a["T"], a["rh"], p_gas=dict(a["p_gas"]) if "p_gas" in a else None), 0)]
    if op == "solve_closed":
        return [res_json(sol.solve_closed(a["feed"], dict(a["gas_total"]), a["T"], a["rh"], n_air=a["n_air"]), 0)]
    if op == "scan_rh":
        return [res_json(r, 0) for r in sol.scan_rh(a["feed"], a["T"], a["grid"], descending=a["descending"])]
    if op == "aqueous_state":
        return [res_json(sol.aqueous_state(a["feed"], a["T"], a["rh"]), 0)]
    if op in ("deliquescence_rh", "full_dissolution_rh"):
        return getattr(sol, op)(a["feed"], a["T"])
    if op == "efflorescence_rh":
        return sol.efflorescence_rh(a["feed"], a["T"], ln_s_crit=a["crit"])
    raise ValueError(op)

TS = [263.15, 273.15, 298.15, 313.15, 340.0]


def main():
    out = {"T": TS, "solids": {}, "gases": {}, "solids_for_ions": []}
    for k, s in SOLIDS.items():
        out["solids"][k] = {m: [s.ln_k(T, None if m == "default" else m) for T in TS]
                            for m in ("default", "fitted", "anchored", "thermo")}
        out["solids"][k]["ln_k_eff_rh05"] = [s.ln_k_eff(T, math.log(0.5)) for T in TS]
        out["solids"][k]["charge_balance"] = s.charge_balance
    for k, g in GASES.items():
        out["gases"][k] = [g.ln_k(T) for T in TS]
    for ions in (["Na+", "Cl-"], ["NH4+", "SO4--", "NO3-"], ["Na+", "H+", "Cl-", "SO4--"],
                 ["Na+", "Ca++", "CO3--", "H+", "SO4--"]):
        out["solids_for_ions"].append({"ions": ions, "solids": [s.key for s in solids_for_ions(ions)]})
    out["scenarios"] = []
    for name, ions, solids, mode, ops in SCENARIOS:
        sol = SLESolver(ions, solids, mode=mode)
        steps = []
        t_all = time.perf_counter()
        for op, a in ops:
            t = time.perf_counter()
            r = run_op(sol, op, a)
            dt = time.perf_counter() - t
            steps.append({"op": op, "args": a, "result": r, "time_py": dt})
        dt = time.perf_counter() - t_all
        out["scenarios"].append({"name": name, "ions": ions, "solids": solids, "mode": mode, "steps": steps,
                                 "time_py": dt})
        print(f"{name}: {dt:.2f}s", file=sys.stderr)
    out["binary_saturation"] = []
    for k, T in BINARY:
        r = binary_saturation(k, T)
        out["binary_saturation"].append({"solid": k, "T": T, "molality": r["molality"], "aw": r["aw"]})
    out["implied_ln_s_crit"] = [{"solid": k, "T": T, "rh": rh, "value": implied_ln_s_crit(k, T, rh)}
                                for k, T, rh in (("halite", T0, 0.45), ("ammonium_sulfate", T0, 0.35),
                                                 ("letovicite", T0, 0.5), ("sylvite", 313.15, 0.6))]
    # AqueousIons: speciation and water solves (warm-started sequence)
    out["aqueous"] = []
    for ions, ns in ((["NH4+", "H+", "SO4--"], [[1.0, 1.0, 1.0], [2.0, 0.1, 1.05], [3.0, 1.0, 2.0], [30.0, 10.0, 20.0],
                                                [0.01, 0.01, 0.01]]),
                     (["Na+", "Cl-", "CO3--", "H+"], [[1.1, 1.0, 0.2, 0.3], [2.0, 0.5, 1.0, 0.5], [1.0, 1.0, 0.1, 0.1]]),
                     (["Na+", "NH4+", "Cl-", "SO4--"], [[1.0, 2.0, 1.0, 1.0], [0.2, 1.0, 0.1, 0.55]])):
        aq = AqueousIons(ions)
        rec = []
        for n in ns:
            lg, lw = aq.ln_gamma_aw(np.array(n), T0)
            e = {"m": n, "ln_gamma": lg.tolist(), "ln_w": lw}
            for rh in (0.9, 0.6):
                r = aq.solve_water(np.array(n), T0, math.log(rh))
                e[f"water_{rh}"] = None if r is None else {"ln_a": r[0].tolist(), "w": r[1], "lnM": r[2]}
            rec.append(e)
        out["aqueous"].append({"ions": ions, "points": rec})
    p = Path(__file__).resolve().parents[1] / "tests" / "golden" / "sle.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
