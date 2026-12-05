# aiomfac-cpp

C++ port of [aiomfac_py](https://github.com/SeoulTechPSE/aiomfac-python), the Python port of the AIOMFAC activity-coefficient model.

**Status: phases 0–2 (the activity-coefficient core and its Python binding).** Done so far:

- LR, MR and SR terms
- composition conversions
- automatic completion of bisulfate/bicarbonate systems
- the bisulfate, bicarbonate and joint bisulfate + bicarbonate dissociation equilibria
- an AIOMFAC-web input-file reader
- a draft C API
- the Python module `aiomfac_cpp`, which puts the C++ core behind `aiomfac_py.ActivityModel` (phase 2, below)

The phase-equilibrium solvers (LLE, SLE, `PhaseEquilibrium`, gas–particle partitioning) are later phases.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
(cd build && ctest)
./build/aiomfac_bench 200
```

You need C++17 and CMake ≥ 3.16. nlohmann/json is used only by the tests; CMake fetches it if it is not installed. MINPACK `hybrd`/`lmdif` are vendored from cminpack v1.3.16 in `third_party/cminpack`. They are the same routines that `scipy.optimize.root` calls in the Python port.

## Python: aiomfac_cpp (phase 2)

```bash
pip install .                     # builds aiomfac_cpp._core with scikit-build-core + pybind11
```

```python
import aiomfac_cpp
aiomfac_cpp.install()             # every aiomfac_py.ActivityModel now uses the C++ core
from aiomfac_py.phase_equilibrium import PhaseEquilibrium   # ... unchanged aiomfac_py code
```

`install()` replaces four methods of `aiomfac_py.model.ActivityModel` at run time:

- `__init__` also builds a C++ `CoreModel`. If the C++ side refuses a system, that model keeps the Python code.
- `evaluate`, `lr_mr_sr` and `_x_from_molalities` call the C++ core.

All solvers reach the activity model through these methods, so aiomfac_py needs no change. Other ways to switch it on: `aiomfac_cpp.uninstall()` switches it off again, `import aiomfac_cpp.auto` installs it unless `AIOMFAC_CPP=0`, and `pytest -p aiomfac_cpp.pytest_plugin` runs a test suite with it.

The patch does not cover one case: code that edits a model's parameters in place after construction (e.g. `mixture.sr.parA`). aiomfac_py itself never does this.

### Verification against aiomfac-python (v1.4.0, `b0603fd`)

| check | result |
|---|---|
| the full aiomfac-python test suite, pure Python vs C++ core (`-p aiomfac_cpp.pytest_plugin`) | **identical outcome for all 428 tests**: 403 pass and 25 are skipped in both. The skips are missing jax/scikit-learn/rdkit or Python < 3.11 `tomllib`. The 17 tests that first failed only because epam.indigo/matplotlib were missing were rerun with them installed: all 17 pass in both. |
| `benchmarks/pe_bench.py`, all 6 cases (`tools/bench_solvers.py`) | same phase state in every case, \|ΔG\| ≤ 2e-16, and **the same number of activity evaluations** |

### Solver speed with the C++ core (phase 2)

| case | activity evals | Python [s] | C++ core [s] | speed-up |
|---|---|---|---|---|
| llps_as | 512 | 0.65 | 0.21 | 3.1× |
| llps_an_solid | 1030 | 2.12 | 1.12 | 1.9× |
| dlt_hcl | 1049 | 2.12 | 0.80 | 2.7× |
| dlt_3liq | 2051 | 2.97 | 0.88 | 3.4× |
| carbonate_closed | 548 | 0.81 | 0.57 | 1.4× |
| org_carbonate | 1795 | 2.19 | 0.75 | 2.9× |

These were measured one case at a time in fresh interpreters, with the machine at load average ~16. In the aiomfac-python test suite the 17 solver-heavy tests took 70 s with Python and 27 s with the C++ core.

As expected from the profile, the gain is 1.4–3.4×: the activity calculation is no longer the bottleneck. What remains is the Python solver logic, i.e. small NumPy operations, stability-test bookkeeping and finite-difference Hessians. That logic is phase 3 (derivatives) and phase 4 (solvers in C++).

## Layout

| path | content | Python counterpart |
|---|---|---|
| `include/aiomfac/system.hpp`, `src/system.cpp` | SR system, mixture bookkeeping | `system.py` |
| `include/aiomfac/terms.hpp`, `src/terms.cpp` | LR, MR, SR terms, `safe_exp` | `lr.py`, `mr.py`, `sr.py`, `numerics.py` |
| `src/composition.cpp` | composition conversions, completion | `composition.py`, `completion.py` |
| `src/dissociation.cpp` | HSO4⁻ / HCO3⁻ / joint equilibria | `dissociation.py`, `carbonate.py` |
| `include/aiomfac/activity_model.hpp`, `src/model.cpp` | `ActivityModel::evaluate` | `model.py` |
| `src/io.cpp` | AIOMFAC-web input files | `io.py` |
| `include/aiomfac/aiomfac_c.h`, `src/c_api.cpp` | C API (draft) | – |
| `src/params_data.cpp` | parameter tables, exact hex-float literals | `data/*.npz` |
| `tools/export_params.py` | regenerates `params_data.cpp` from an aiomfac-python checkout | |
| `tools/make_golden.py` | regenerates `tests/golden/activity.json` | |
| `tools/bench_python.py` | Python timing on the same points as `bench/` | |
| `python/src/bindings.cpp`, `python/aiomfac_cpp/` | pybind11 module, `install()` patch, pytest plugin | |
| `tools/bench_solvers.py` | `pe_bench` cases with the Python and the C++ core | |

```cpp
#include "aiomfac/activity_model.hpp"
using namespace aiomfac;
ActivityModel m({{1, "Water", {{16, 1}}}, {2, "NaCl", {{202, 1}, {242, 1}}}});
ActivityTerms r = m.evaluate({0.9, 0.1}, 298.15, Basis::Mass);   // r.activity[0] = a_w
```

## Validation

`tests/golden/activity.json` holds 26 systems and 2037 points. These are every reference input of the aiomfac-python test suite (plain organics, salts, Qcca/Rcc, PEG, bisulfate, carbonate, joint carbonate + sulfate) plus 6 random perturbations of each point (composition ×0.5–1.5, T ± 15 K). The data were generated from aiomfac-python commit `b0603fd`. For 290 of the points the instrumented-Fortran dumps are included too.

| check | criterion | result |
|---|---|---|
| C++ vs Python, all stages (w, x, molalities, LR/MR/SR, ln γ, activities, I) | scaled difference < 1e-12 (systems without carbonate) | max 9.3e-15 |
| same, carbonate systems (MINPACK solve, xtol 1e-13) | < 1e-7 | max 1.8e-8 (one random point), otherwise ≤ 8e-15 |
| C++ vs Fortran | no worse than 10× the Python port's own difference (floor 1e-12) | passes; same differences as Python. Carbonate systems differ from Fortran by up to 6e-4, as the Python port does (see aiomfac-python `tests/test_carbonate.py`). For `carb_sulf/c006` Fortran's own solve failed. |

26,174 checks, 0 failures. The C API test passes too.

## Speed (first measurement)

The benchmark measures time per `evaluate` on the reference points of each golden system, on one core of an Apple-silicon Mac. **The machine was heavily loaded during the run** (load average ~147 from other jobs), so the absolute times are inflated and noisy. Only the ratios, measured under the same conditions, mean anything. Repeat on an idle machine.

| system type | Python | C++ | ratio |
|---|---|---|---|
| organics / salts (`cases/*`, `ext/*`, `root/0001`) | 1.3–6.6 ms | 6–36 µs | ~75–1100× (mostly 200–400×) |
| bisulfate (`completion/c001`, `c003`) | 56–59 ms | 0.18–0.24 ms | ~230–330× |
| carbonate / joint (`carbonate/*`, `carb_sulf/*`, `root/0003`) | 0.25–1.1 s | 1.3–3.7 ms | ~190–390× |

The aiomfac-python CHANGELOG gives 0.1–0.3 ms per `ln_a` call for NumPy and 3–4 µs for Fortran. Next to those figures, the C++ core is already near Fortran speed. It still allocates result vectors on every call, so an allocation-free entry point is the next speed step.

## Not ported (same limits as the Python port)

- The `solvmixrefnd` reference state, which the Fortran web driver never enables.
- The 3-parameter SR temperature dependence (datasets 500–800 / 2000–2434), which the Fortran web driver also never uses.
- The very-low-concentration branches of the Fortran carbonate solver. The Python port omits them too.

## Thread safety

An `ActivityModel` caches temperature-dependent SR quantities and work buffers, so use one instance per thread. The same holds for `aiomfac_model` in the C API.

## License

GPL-3.0-or-later (a derivative of AIOMFAC and aiomfac_py). `third_party/cminpack` is under the MINPACK license (`CopyrightMINPACK.txt`).
