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


def install() -> None:
    """Route aiomfac_py through the C++ core (idempotent)."""
    if _ORIG:
        return
    _install_activity_model()
    _install_liquid_models()
    _install_lle()
    _install_spinodal()
    _install_gp_partition()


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
