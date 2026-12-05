"""Put the C++ core behind aiomfac_py.

``install()`` replaces methods of aiomfac_py's classes:

* ``ActivityModel``: ``__init__`` additionally builds a ``CoreModel`` from the same components (if the C++ side refuses
  a system that Python accepts, that model keeps using the Python code); ``evaluate``, ``lr_mr_sr`` and
  ``_x_from_molalities`` call the C++ core. The solvers (``PhaseEquilibrium``, ``SLESolver``, ``lle``,
  ``gp_partition``, ...) reach the activity model only through these three methods.
* ``phase_equilibrium.ExplicitLiquidModel`` (phase 3): ``ln_a`` and ``ln_a_batch`` are one C++ call
  (``SpeciesModel``), and ``hessian_ad`` is the exact Jacobian d ln a/dn from C++ forward-mode automatic
  differentiation, so ``PhaseEquilibrium(hess_scheme="ad")`` works without jax.
* ``phase_equilibrium.LiquidModel.ln_a``: one C++ call for systems without internal speciation (no bisulfate or
  carbonate); speciated systems keep the Python code.
* ``PhaseEquilibrium._use_ad``: true for ``hess_scheme="ad"`` with an explicit liquid model whose C++ species model
  could be built (jax not needed).
* ``lle`` (phase 4): ``AiomfacGFE`` builds a C++ twin, and its ``activities``, ``g``, ``grad`` and ``hess`` call it;
  ``solve_pep_gfe`` runs the whole interior-point solve in C++ for an ``AiomfacGFE`` (other Gibbs energy objects keep
  the Python solver). ``solve_pep`` and the names imported by ``gp_partition`` follow.
* ``gp_partition.gp_partition``: the whole solve (forced-single-phase partitioning with SciPy's trust-region
  reflective least squares, brentq or the RH continuation, then the diagnostic LLE solve) in C++.
* ``sle`` (phase 4): ``SLESolver`` builds a C++ twin in ``__init__``; ``solve``, ``solve_closed``, ``scan_rh``,
  ``aqueous_state``, ``deliquescence_rh``, ``full_dissolution_rh`` and ``efflorescence_rh`` run on it (the dry LP and
  the tangent-plane test with HiGHS 1.8 and a port of SciPy's BFGS, the active-set Newton iteration, the closed gas
  phase); ``binary_saturation`` and ``implied_ln_s_crit`` too. ``verbose=True`` solvers keep the Python code. The
  private helpers (``_vec``, ``_aq_for``, ...) stay Python and do not share the C++ twin's state.
* ``phase_equilibrium.PhaseEquilibrium`` (phase 4): a C++ twin built in ``__init__``; ``solve`` (and so
  ``rh_scan`` and ``drying_path``) runs the whole Gibbs-energy minimization in C++ (outer stability test, the
  newton / barrier / rand inner solvers, fallbacks, child problems, gases, dry LP with HiGHS), the solver attributes
  copied over at every call. Python solves for ``verbose=True``, a ``liquid_model``, a replaced ``lm``, subclasses,
  overridden methods and on any C++ error. The private helpers (``_trial_points``, ``_tpd_minimize``, ...) stay
  Python and do not share the twin's state.
* ``spinodal``: ``reduced_hessian``, ``stability_determinant`` (for an ``AiomfacGFE``) and ``stability_map`` in C++
  (also the names re-exported by the ``aiomfac_py`` package).

Everything else of the objects is the Python code as before. Subclasses that override these methods
(``gibbs_model.GibbsLiquidModel``) keep their own versions.

Not covered: code that edits a model's parameters in place after construction (for example ``mixture.sr.parA``)
and then calls the model -- the C++ core keeps the parameters it was built with. aiomfac_py itself does not do this
(only its tests call ``sr_terms`` directly on an edited system).
"""
from __future__ import annotations

import math

import numpy as np

from ._core import AiomfacGFE as _CppGFE
from ._core import CoreModel, SpeciesModel
from ._core import solve_pep_gfe as _cpp_solve_pep_gfe
from . import _core

_ORIG: list = []          # (owner class, attribute name, original)


def installed() -> bool:
    return bool(_ORIG)


def _core_of(self):
    return self.__dict__.get("_cpp")


def species_model(lm):
    """The C++ ``SpeciesModel`` of an aiomfac_py ``LiquidModel`` / ``ExplicitLiquidModel`` (cached on it), or None
    if it cannot be built (model created before ``install()``, or a system the C++ side refuses)."""
    d = lm.__dict__
    if "_cpp_sm" not in d:
        sm = None
        args = lm.model.__dict__.get("_cpp_args")
        if args is not None and lm.model.__dict__.get("_cpp") is not None:
            try:
                sm = SpeciesModel(args[0], args[1], [(bool(c), int(i)) for c, i in lm._pos],
                                  getattr(lm, "_kco2", None) is not None)
                if sm.n_species != lm.N:
                    sm = None
            except Exception:
                sm = None
        d["_cpp_sm"] = sm
    return d["_cpp_sm"]


def _set(owner, name, f):
    orig = owner.__dict__[name]
    _ORIG.append((owner, name, orig))
    f.__name__ = name
    f.__doc__ = (orig.__doc__ or "") + "\n\n(C++ core: aiomfac_cpp)"
    setattr(owner, name, f)
    return orig


def _set_module(mod, name, f):
    """replace a module-level function (kept on the module's __dict__, restored by uninstall)"""
    orig = mod.__dict__[name]
    _ORIG.append((mod, name, orig))
    f.__name__ = name
    f.__doc__ = (orig.__doc__ or "") + "\n\n(C++ core: aiomfac_cpp)"
    setattr(mod, name, f)


def _install_activity_model():
    from aiomfac_py import model as M

    AM = M.ActivityModel
    ActivityTerms = M.ActivityTerms
    orig_init, orig_eval = AM.__dict__["__init__"], AM.__dict__["evaluate"]
    orig_lms, orig_x = AM.__dict__["lr_mr_sr"], AM.__dict__["_x_from_molalities"]

    def __init__(self, components, *, assume_complete: bool = False):
        orig_init(self, components, assume_complete=assume_complete)
        self._cpp_args = ([(int(c.number), str(c.name), [(int(s), int(q)) for s, q in c.subgroups])
                           for c in components], bool(assume_complete))
        try:
            self._cpp = CoreModel(*self._cpp_args)
        except Exception:                       # unsupported by the C++ side: keep the Python implementation
            self._cpp = None

    def evaluate(self, composition, T_K: float, basis: str = "mass"):
        core = _core_of(self)
        if core is None:
            return orig_eval(self, composition, T_K, basis)
        return ActivityTerms(**core.evaluate(np.asarray(composition, dtype=float).ravel(), float(T_K), basis))

    def lr_mr_sr(self, T_K: float, smc, sma, xn, x):
        core = _core_of(self)
        if core is None:
            return orig_lms(self, T_K, smc, sma, xn, x)
        return core.lr_mr_sr(float(T_K), smc, sma, xn, x)

    def _x_from_molalities(self, xn, smc, sma):
        core = _core_of(self)
        if core is None:
            return orig_x(self, xn, smc, sma)
        return core.x_from_molalities(xn, smc, sma)

    for f in (__init__, evaluate, lr_mr_sr, _x_from_molalities):
        _set(AM, f.__name__, f)
    AM.aiomfac_cpp = True


def _absent(out, n, nn):
    """ln a = -inf of ions / CO2(aq) with zero or negative amount, as in aiomfac_py (lg_)."""
    bad = n[nn:] <= 0.0
    if bad.any():
        out[nn:][bad] = -math.inf
    return out


def _install_liquid_models():
    from aiomfac_py import phase_equilibrium as PE

    LM, ELM, PEq = PE.LiquidModel, PE.ExplicitLiquidModel, PE.PhaseEquilibrium
    orig_lm_ln_a = LM.__dict__["ln_a"]
    orig_ln_a, orig_batch, orig_hess = ELM.__dict__["ln_a"], ELM.__dict__["ln_a_batch"], ELM.__dict__["hessian_ad"]
    orig_use_ad = PEq.__dict__["_use_ad"]

    def lm_ln_a(self, n, T):
        sm = None if (self._acid or self._carb) else species_model(self)
        if sm is None:
            return orig_lm_ln_a(self, n, T)
        self.n_eval += 1
        n = np.asarray(n, dtype=float)
        nn = self.n_neutral
        solv = float(np.dot(n[:nn], self._mm))
        smc = np.zeros(self._ngi); sma = np.zeros(self._ngi)
        for (is_cat, idx), v in zip(self._pos, n[nn:]):
            (smc if is_cat else sma)[idx] = v / solv
        self._last_free = (smc, sma, 0.0, solv)
        return _absent(sm.ln_a(n, float(T)), n, nn)

    def ln_a(self, n, T):
        sm = species_model(self)
        if sm is None:
            return orig_ln_a(self, n, T)
        self.n_eval += 1
        if self._T != float(T):
            self.set_conditions(T, self._ln_rh)
        n = np.asarray(n, dtype=float)
        return _absent(sm.ln_a(n, float(T)), n, self.n_neutral) + self._c

    def ln_a_batch(self, n, T):
        sm = species_model(self)
        if sm is None:
            return orig_batch(self, n, T)
        if self._T != float(T):
            self.set_conditions(T, self._ln_rh)
        n = np.atleast_2d(np.asarray(n, dtype=float))
        self.n_eval += len(n)
        out = sm.ln_a_batch(n, float(T))
        bad = n[:, self.n_neutral:] <= 0.0
        if bad.any():
            out[:, self.n_neutral:][bad] = -math.inf
        return out + self._c

    def hessian_ad(self, n, T, active=None):
        sm = species_model(self)
        if sm is None:
            return orig_hess(self, n, T, active)
        self.n_jac += 1
        J = sm.jacobian(np.asarray(n, dtype=float), float(T))
        if active is not None and not np.all(active):
            off = ~np.asarray(active, dtype=bool)
            J[off, :] = 0.0
            J[:, off] = 0.0
        J += J.T
        J *= 0.5
        return J

    def _use_ad(self):
        if self.hess_scheme == "ad" and isinstance(self.lm, ELM) and species_model(self.lm) is not None:
            return True
        return orig_use_ad(self)

    _set(LM, "ln_a", lm_ln_a)
    for f in (ln_a, ln_a_batch, hessian_ad):
        _set(ELM, f.__name__, f)
    _set(PEq, "_use_ad", _use_ad)


def _install_lle():
    from aiomfac_py import lle as L

    G = L.AiomfacGFE
    orig_init = G.__dict__["__init__"]
    orig_act, orig_g, orig_grad, orig_hess = (G.__dict__[k] for k in ("activities", "g", "grad", "hess"))
    orig_solve = L.__dict__["solve_pep_gfe"]

    def __init__(self, components, T_K):
        orig_init(self, components, T_K)
        try:
            self._cpp_gfe = _CppGFE([(int(c.number), str(c.name), [(int(s), int(q)) for s, q in c.subgroups])
                                     for c in self.components], float(self.T_K))
            self._cpp_T = float(self.T_K)
        except Exception:
            self._cpp_gfe = None

    def _cg(self):
        c = self.__dict__.get("_cpp_gfe")
        # the C++ twin holds the components and temperature it was built with
        if c is not None and type(self) is G and float(self.T_K) == self.__dict__.get("_cpp_T"):
            return c
        return None

    def activities(self, x):
        c = _cg(self)
        return orig_act(self, x) if c is None else c.activities(np.asarray(x, dtype=float))

    def g(self, x):
        c = _cg(self)
        return orig_g(self, x) if c is None else c.g(np.asarray(x, dtype=float))

    def grad(self, x, h: float = 2.0e-5):
        c = _cg(self)
        return orig_grad(self, x, h) if c is None else c.grad(np.asarray(x, dtype=float))

    def hess(self, x, h: float = 2.0e-4):
        c = _cg(self)
        return orig_hess(self, x, h) if c is None else c.hess(np.asarray(x, dtype=float), float(h))

    def solve_pep_gfe(gfe, b, *, eps_init=0.03, max_outer=200, tol=1.0e-9, eps_y=L._EPS_Y_DEFAULT, merge_tol=1.0e-3,
                      verbose=False):
        c = _cg(gfe) if isinstance(gfe, G) else None
        if c is None:
            return orig_solve(gfe, b, eps_init=eps_init, max_outer=max_outer, tol=tol, eps_y=eps_y,
                              merge_tol=merge_tol, verbose=verbose)
        r = _cpp_solve_pep_gfe(c, [float(v) for v in np.asarray(b, dtype=float).ravel()], float(eps_init),
                               int(max_outer), float(tol), float(eps_y), float(merge_tol), bool(verbose))
        return L.PhaseSplitResult(**r)

    for f in (__init__, activities, g, grad, hess):
        _set(G, f.__name__, f)
    _set_module(L, "solve_pep_gfe", solve_pep_gfe)
    import importlib
    GP = importlib.import_module("aiomfac_py.gp_partition")
    if GP.__dict__.get("solve_pep_gfe") is orig_solve:
        _set_module(GP, "solve_pep_gfe", solve_pep_gfe)


def _comp_tuples(components):
    return [(int(c.number), str(c.name), [(int(s), int(q)) for s, q in c.subgroups]) for c in components]


def _install_spinodal():
    import aiomfac_py
    from aiomfac_py import lle as L
    from aiomfac_py import spinodal as S

    G = L.AiomfacGFE
    orig_rh, orig_det, orig_map = S.reduced_hessian, S.stability_determinant, S.stability_map

    def twin(gfe):
        c = gfe.__dict__.get("_cpp_gfe") if type(gfe) is G else None
        return c if c is not None and float(gfe.T_K) == gfe.__dict__.get("_cpp_T") else None

    def dep(n, dep_index):
        return -1 if dep_index is None else (int(dep_index) + n if int(dep_index) < 0 else int(dep_index))

    def reduced_hessian(gfe, x, dep_index=None, h=5.0e-4):
        c = twin(gfe)
        if c is None:
            return orig_rh(gfe, x, dep_index=dep_index, h=h)
        return _core.reduced_hessian(c, [float(v) for v in np.asarray(x, dtype=float).ravel()],
                                     dep(c.n_species, dep_index), float(h))

    def stability_determinant(gfe, x, dep_index=None):
        c = twin(gfe)
        if c is None:
            return orig_det(gfe, x, dep_index=dep_index)
        return _core.stability_determinant(c, [float(v) for v in np.asarray(x, dtype=float).ravel()],
                                           dep(c.n_species, dep_index))

    def stability_map(components, T_K, compositions, dep_index=None):
        try:
            comps = _comp_tuples(components)
            return _core.stability_map(comps, float(T_K), np.asarray(compositions, dtype=float),
                                       dep(len(comps), dep_index))
        except Exception:
            return orig_map(components, T_K, compositions, dep_index=dep_index)

    for f, orig in ((reduced_hessian, orig_rh), (stability_determinant, orig_det), (stability_map, orig_map)):
        _set_module(S, f.__name__, f)
        if aiomfac_py.__dict__.get(f.__name__) is orig:
            _set_module(aiomfac_py, f.__name__, f)


def _install_gp_partition():
    import importlib

    import aiomfac_py
    from aiomfac_py import lle as L

    GP = importlib.import_module("aiomfac_py.gp_partition")   # the package re-exports a function of this name
    orig = GP.__dict__["gp_partition"]

    def gp_partition(salt, organics, n_salt, T_K, RH, V_gas_m3, *, max_iter=60, relax=0.5, tol=1.0e-6,
                     n_water_bracket=None, check_lle=True, method="lm", n_stages=8):
        if method not in ("lm", "pseudo_transient", "successive_substitution"):
            return orig(salt, organics, n_salt, T_K, RH, V_gas_m3, max_iter=max_iter, relax=relax, tol=tol,
                        n_water_bracket=n_water_bracket, check_lle=check_lle, method=method, n_stages=n_stages)
        try:
            d = _core.gp_partition(
                _comp_tuples([salt])[0],
                [(_comp_tuples([o.component])[0], float(o.M), float(o.p0_Pa), float(o.n_total)) for o in organics],
                float(n_salt), float(T_K), float(RH), float(V_gas_m3), int(max_iter), float(relax), float(tol),
                None if n_water_bracket is None else (float(n_water_bracket[0]), float(n_water_bracket[1])),
                bool(check_lle), str(method), int(n_stages))
        except Exception:          # anything the C++ side refuses: the Python code (and its own errors)
            return orig(salt, organics, n_salt, T_K, RH, V_gas_m3, max_iter=max_iter, relax=relax, tol=tol,
                        n_water_bracket=n_water_bracket, check_lle=check_lle, method=method, n_stages=n_stages)
        d["phases"] = L.PhaseSplitResult(**d["phases"])
        d["RH"] = RH
        return GP.GPResult(**d)

    _set_module(GP, "gp_partition", gp_partition)
    if aiomfac_py.__dict__.get("gp_partition") is orig:
        _set_module(aiomfac_py, "gp_partition", gp_partition)


def _install_sle():
    """sle.SLESolver: a C++ twin built with the solver; every public solve runs on it (same warm starts and
    AqueousIons caches as the Python class keeps, held on the C++ side). Results come back as sle.SLEResult."""
    import aiomfac_py
    from aiomfac_py import sle as S

    Solver = S.SLESolver
    orig = {k: Solver.__dict__[k] for k in ("__init__", "solve", "solve_closed", "scan_rh", "aqueous_state",
                                            "deliquescence_rh", "full_dissolution_rh", "efflorescence_rh")}

    def twin(self):
        d = self.__dict__
        return None if d.get("verbose") else d.get("_cpp_sle")

    def __init__(self, ions, solids=None, *, mode=None, M_cap=400.0, verbose=False):
        orig["__init__"](self, ions, solids, mode=mode, M_cap=M_cap, verbose=verbose)
        try:
            self.__dict__["_cpp_sle"] = _core.SLESolver(list(self.ions), [s.key for s in self.solids], mode,
                                                        float(M_cap))
        except Exception:
            self.__dict__["_cpp_sle"] = None

    def _res(d):
        return S.SLEResult(**d)

    def solve(self, feed, T_K, rh, *, p_gas=None, warm=False, tol=1.0e-9, max_outer=80, max_newton=80):
        t = twin(self)
        if t is not None:
            try:
                return _res(t.solve(dict(feed), float(T_K), float(rh), list((p_gas or {}).items()), bool(warm),
                                    float(tol), int(max_outer), int(max_newton)))
            except Exception:
                pass
        return orig["solve"](self, feed, T_K, rh, p_gas=p_gas, warm=warm, tol=tol, max_outer=max_outer,
                             max_newton=max_newton)

    def solve_closed(self, feed, gas_total, T_K, rh, *, n_air, P_atm=1.0, tol=1.0e-9):
        t = twin(self)
        if t is not None:
            try:
                return _res(t.solve_closed(dict(feed), list(gas_total.items()), float(T_K), float(rh), float(n_air),
                                           float(P_atm), float(tol)))
            except Exception:
                pass
        return orig["solve_closed"](self, feed, gas_total, T_K, rh, n_air=n_air, P_atm=P_atm, tol=tol)

    def scan_rh(self, feed, T_K, rh_grid, *, descending=False):
        t = twin(self)
        if t is not None:
            try:
                return [_res(d) for d in t.scan_rh(dict(feed), float(T_K), [float(r) for r in rh_grid],
                                                     bool(descending))]
            except Exception:
                pass
        return orig["scan_rh"](self, feed, T_K, rh_grid, descending=descending)

    def aqueous_state(self, feed, T_K, rh):
        t = twin(self)
        if t is not None:
            try:
                d = t.aqueous_state(dict(feed), float(T_K), float(rh))
                d["feed"] = dict(feed)
                return _res(d)
            except Exception:
                pass
        return orig["aqueous_state"](self, feed, T_K, rh)

    def deliquescence_rh(self, feed, T_K, lo=0.05, hi=0.995, tol=2.0e-4):
        t = twin(self)
        if t is not None:
            try:
                return t.deliquescence_rh(dict(feed), float(T_K), float(lo), float(hi), float(tol))
            except Exception:
                pass
        return orig["deliquescence_rh"](self, feed, T_K, lo, hi, tol)

    def full_dissolution_rh(self, feed, T_K, lo=0.05, hi=0.995, tol=2.0e-4):
        t = twin(self)
        if t is not None:
            try:
                return t.full_dissolution_rh(dict(feed), float(T_K), float(lo), float(hi), float(tol))
            except Exception:
                pass
        return orig["full_dissolution_rh"](self, feed, T_K, lo, hi, tol)

    def efflorescence_rh(self, feed, T_K, ln_s_crit=0.5, lo=0.05, hi=0.995, tol=2.0e-4):
        t = twin(self)
        if t is not None:
            try:
                if isinstance(ln_s_crit, dict):
                    dflt, by = 0.5, {k: float(v) for k, v in ln_s_crit.items()}
                else:
                    dflt, by = float(ln_s_crit), {}
                return t.efflorescence_rh(dict(feed), float(T_K), dflt, by, float(lo), float(hi), float(tol))
            except Exception:
                pass
        return orig["efflorescence_rh"](self, feed, T_K, ln_s_crit, lo, hi, tol)

    for name, f in (("__init__", __init__), ("solve", solve), ("solve_closed", solve_closed), ("scan_rh", scan_rh),
                    ("aqueous_state", aqueous_state), ("deliquescence_rh", deliquescence_rh),
                    ("full_dissolution_rh", full_dissolution_rh), ("efflorescence_rh", efflorescence_rh)):
        _set(Solver, name, f)

    orig_bs, orig_lsc = S.__dict__["binary_saturation"], S.__dict__["implied_ln_s_crit"]

    def binary_saturation(solid, T_K, mode=None, M_cap=400.0):
        try:
            return _core.binary_saturation(solid, float(T_K), mode, float(M_cap))
        except Exception:
            return orig_bs(solid, T_K, mode, M_cap)

    def implied_ln_s_crit(solid, T_K, rh_eff, mode=None):
        try:
            return _core.implied_ln_s_crit(solid, float(T_K), float(rh_eff), mode)
        except Exception:
            return orig_lsc(solid, T_K, rh_eff, mode)

    for name, f, o in (("binary_saturation", binary_saturation, orig_bs),
                       ("implied_ln_s_crit", implied_ln_s_crit, orig_lsc)):
        _set_module(S, name, f)
        if aiomfac_py.__dict__.get(name) is o:
            _set_module(aiomfac_py, name, f)


_PE_OPTIONS = ("tol_tpd", "tpd_critical", "tpd_critical_dist", "seed_fractions", "seed_method", "hess_scheme",
               "hess_reuse_tol", "tpd_hess_reuse_tol", "tpd_method", "tpd_early_stop", "inner_method", "si_tol",
               "fallback_inner", "fallback_first", "rand_stall_iterations", "warm_project", "liquid_exchange",
               "tpd_min_water", "newton_mu0", "newton_mu_factor", "newton_mu_min", "trace_tol")


def _install_phase_equilibrium():
    """phase_equilibrium.PhaseEquilibrium: a C++ twin built with the solver; ``solve`` (and with it ``rh_scan`` and
    ``drying_path``, which call it) runs on the twin, with the solver attributes copied over at every call. The
    twin keeps its own warm-start state (speciation caches, child problems for feeds without some species), as the
    Python object does. Python solves instead: ``verbose=True``, a ``liquid_model`` (e.g. a GibbsLiquidModel) or a
    replaced ``lm``, a subclass, methods overridden on the instance or the class, a changed ``T`` / ``k_mode`` /
    ``all_solids``, and any error on the C++ side (the Python rerun then raises the Python error). A pending Python
    signal (Ctrl-C, the SIGALRM time limit of ``diagram``) stops the C++ solve and is raised as usual. The C++
    activity evaluations are added to ``pe.lm.n_eval`` / ``n_jac`` (child problems included)."""
    import types

    from aiomfac_py import phase_equilibrium as PE

    PEq = PE.PhaseEquilibrium
    orig_init, orig_solve = PEq.__dict__["__init__"], PEq.__dict__["solve"]
    kinds = (types.FunctionType, staticmethod, classmethod, property)

    def __init__(self, organics, ions, T_K, *, k_mode=None, solid_keys=None, speciation="explicit",
                 liquid_model=None):
        orig_init(self, organics, ions, T_K, k_mode=k_mode, solid_keys=solid_keys, speciation=speciation,
                  liquid_model=liquid_model)
        d = self.__dict__
        tw = None
        if liquid_model is None:
            try:
                tw = _core.PhaseEquilibrium(_comp_tuples(organics), [str(i) for i in ions], float(T_K), k_mode,
                                            None if solid_keys is None else [str(k) for k in solid_keys],
                                            speciation)
                if (tw.names != list(self.names) or tw.species_names != list(self.sp_names)
                        or tw.solid_keys != [s.key for s in self.all_solids]):
                    tw = None
            except Exception:
                tw = None
        d["_cpp_pe"] = tw
        d["_cpp_lm"] = self.lm
        d["_cpp_state"] = (self.T, k_mode, [s.key for s in self.all_solids])

    methods: dict = {}          # PhaseEquilibrium's methods as installed (filled at the end of install())

    def twin(self, verbose):
        d = self.__dict__
        tw = d.get("_cpp_pe")
        if tw is None or verbose or type(self) is not PEq or self.lm is not d.get("_cpp_lm"):
            return None
        if not d.keys().isdisjoint(methods):                              # instance-level overrides
            return None
        cd = PEq.__dict__
        if any(cd.get(k) is not v for k, v in methods.items()):         # class-level monkeypatching
            return None
        T0, km0, keys0 = d["_cpp_state"]
        if self.T != T0 or self.k_mode != km0 or len(self.all_solids) != len(keys0) \
                or any(s.key != k for s, k in zip(self.all_solids, keys0)):
            return None
        es = self.tpd_early_stop
        if es is not None and es < 0:                                     # C++: negative = None
            return None
        return tw

    def options(self):
        o = {k: getattr(self, k) for k in _PE_OPTIONS}
        o["seed_fractions"] = [float(v) for v in o["seed_fractions"]]
        o["fallback_inner"] = [str(v) for v in o["fallback_inner"]]
        for k in ("tpd_critical", "tpd_early_stop"):
            o[k] = None if o[k] is None else float(o[k])
        o["rand_stall_iterations"] = None if not o["rand_stall_iterations"] else int(o["rand_stall_iterations"])
        return o

    def init_dict(init):
        liqs = getattr(init, "liquids", None) or []
        out = {"names": [], "T_K": math.nan, "liquids": [], "solids": [], "gas": []}
        if liqs:
            out["names"] = [str(n) for n in init.names]
            out["T_K"] = float(init.T_K)
            out["liquids"] = [[float(v) for v in np.asarray(L.species_amounts if L.species_amounts is not None
                                                             else L.amounts, dtype=float).ravel()] for L in liqs]
            out["solids"] = [(str(k), float(v)) for k, v in init.solids.items()]
            out["gas"] = [(str(k), float(v)) for k, v in init.gas.items()]
        return out

    def result(d):
        d["liquids"] = [PE.LiquidPhase(**L) for L in d["liquids"]]
        return PE.PhaseEquilibriumResult(**d)

    def solve(self, feed, rh, *, solids="all", p_gas=None, gas_total=None, n_air=None, P_atm=1.0, max_liquids=4,
              max_outer=8, verbose=False, init=None):
        tw = twin(self, verbose)
        args = None
        if tw is not None:
            try:
                if isinstance(solids, str):
                    if solids not in ("all", "none"):
                        raise ValueError(solids)
                    sol = solids
                else:
                    sol = [str(k) for k in solids]
                args = ([(str(k), float(v)) for k, v in feed.items()], float(rh), sol,
                        [(str(k), float(v)) for k, v in (p_gas or {}).items()],
                        [(str(k), float(v)) for k, v in (gas_total or {}).items()],
                        math.nan if n_air is None else float(n_air), float(P_atm), int(max_liquids), int(max_outer),
                        None if init is None else init_dict(init))
                tw.set_options(options(self))
            except Exception:
                args = None
        if args is not None:
            e0, j0 = tw.n_eval, tw.n_jac
            try:
                d = tw.solve(*args)
            except _core.PESolveError:
                d = None
            finally:
                lm = self.lm                                    # LiquidModel has no n_jac
                for k, dv in (("n_eval", tw.n_eval - e0), ("n_jac", tw.n_jac - j0)):
                    if dv and hasattr(lm, k):
                        setattr(lm, k, getattr(lm, k) + dv)
            if d is not None:
                return result(d)
        return orig_solve(self, feed, rh, solids=solids, p_gas=p_gas, gas_total=gas_total, n_air=n_air, P_atm=P_atm,
                          max_liquids=max_liquids, max_outer=max_outer, verbose=verbose, init=init)

    _set(PEq, "__init__", __init__)
    _set(PEq, "solve", solve)

    def snapshot():
        methods.clear()
        methods.update({k: v for k, v in PEq.__dict__.items() if isinstance(v, kinds) and not k.startswith("__")})
    return snapshot


def install() -> None:
    """Route aiomfac_py through the C++ core (idempotent)."""
    if _ORIG:
        return
    _install_activity_model()
    _install_liquid_models()
    _install_lle()
    _install_spinodal()
    _install_gp_partition()
    _install_sle()
    snapshot = _install_phase_equilibrium()
    snapshot()                  # after every patch of PhaseEquilibrium's methods


def uninstall() -> None:
    """Restore the Python implementation (models created while installed fall back to it too)."""
    if not _ORIG:
        return
    from aiomfac_py import model as M

    for owner, name, f in reversed(_ORIG):
        setattr(owner, name, f)
    try:
        del M.ActivityModel.aiomfac_cpp
    except AttributeError:
        pass
    _ORIG.clear()
