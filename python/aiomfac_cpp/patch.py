"""Put the C++ core behind aiomfac_py.ActivityModel.

``install()`` replaces four methods of ``aiomfac_py.model.ActivityModel``:

* ``__init__`` additionally builds a ``CoreModel`` from the same components (if the C++ side refuses a system that
  Python accepts, that model keeps using the Python code);
* ``evaluate``, ``lr_mr_sr`` and ``_x_from_molalities`` call the C++ core.

The solvers (``PhaseEquilibrium``, ``SLESolver``, ``lle``, ``gp_partition``, ...) reach the activity model only through
these three methods, so they all use the C++ core without any change to aiomfac_py. Everything else of the model
(``mixture``, ``cation_z``, ``_mr``, ...) is the Python object as before.

Not covered: code that edits a model's parameters in place after construction (for example ``mixture.sr.parA``)
and then calls the model -- the C++ core keeps the parameters it was built with. aiomfac_py itself does not do this
(only its tests call ``sr_terms`` directly on an edited system).
"""
from __future__ import annotations

import numpy as np

from ._core import CoreModel

_ORIG: dict = {}


def installed() -> bool:
    return bool(_ORIG)


def _core_of(self):
    return self.__dict__.get("_cpp")


def install() -> None:
    """Route aiomfac_py.ActivityModel through the C++ core (idempotent)."""
    if _ORIG:
        return
    from aiomfac_py import model as M

    AM = M.ActivityModel
    for name in ("__init__", "evaluate", "lr_mr_sr", "_x_from_molalities"):
        _ORIG[name] = AM.__dict__[name]
    orig_init, orig_eval = _ORIG["__init__"], _ORIG["evaluate"]
    orig_lms, orig_x = _ORIG["lr_mr_sr"], _ORIG["_x_from_molalities"]
    ActivityTerms = M.ActivityTerms

    def __init__(self, components, *, assume_complete: bool = False):
        orig_init(self, components, assume_complete=assume_complete)
        try:
            self._cpp = CoreModel([(int(c.number), str(c.name), [(int(s), int(q)) for s, q in c.subgroups])
                                   for c in components], bool(assume_complete))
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
        f.__doc__ = (_ORIG[f.__name__].__doc__ or "") + "\n\n(C++ core: aiomfac_cpp)"
        setattr(AM, f.__name__, f)
    AM.aiomfac_cpp = True


def uninstall() -> None:
    """Restore the Python implementation (models created while installed fall back to it too)."""
    if not _ORIG:
        return
    from aiomfac_py import model as M

    for name, f in _ORIG.items():
        setattr(M.ActivityModel, name, f)
    try:
        del M.ActivityModel.aiomfac_cpp
    except AttributeError:
        pass
    _ORIG.clear()
