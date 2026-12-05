# aiomfac-cpp

C++ port of [aiomfac_py](https://github.com/SeoulTechPSE/aiomfac-python), the Python port of the AIOMFAC activity-coefficient model.

**Status: phases 0–4 done: the activity model, its exact derivatives and all solvers (LLE, spinodal, gas–particle partitioning, SLE, combined phase equilibrium) run in C++.** Done so far:

- LR, MR and SR terms
- composition conversions
- automatic completion of bisulfate/bicarbonate systems
- the bisulfate, bicarbonate and joint bisulfate + bicarbonate dissociation equilibria
- an AIOMFAC-web input-file reader
- a C API for the activity model and all solvers (below)
- the Python module `aiomfac_cpp`, which puts the C++ core behind `aiomfac_py.ActivityModel` (phase 2, below)
- `SpeciesModel`: ln a of a liquid as a function of species amounts with its exact Jacobian d ln a/dn by forward-mode automatic differentiation, used by `PhaseEquilibrium(hess_scheme="ad")` without jax (phase 3, below)

- the interior-point LLE solver, the spinodal stability test and gas–particle partitioning, with ports of SciPy's `brentq` and trust-region reflective `least_squares` (phase 4, track A, below)
- the solid–liquid equilibrium solver `SLESolver` (acid sulfates, carbonate systems, open and closed gas phases), with ports of SciPy's `linprog(method="highs")` and BFGS `minimize` (phase 4, track B, below)
- the combined liquid–liquid–solid solver `PhaseEquilibrium` (any number of liquids, all candidate solids, gases, explicit or internal speciation; phase 4, track B, below)

The plotting and diagram helpers (`diagram`, `pipeline`, `tool`) stay Python and reach the C++ solvers through `install()`.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
(cd build && ctest)
./build/aiomfac_bench 200
```

You need C++17 and CMake ≥ 3.16. CMake fetches Eigen 3.4 (header-only, MPL-2.0) if it is not installed, and always fetches HiGHS 1.8.0 (MIT; built static, pinned to the version SciPy 1.15 vendors). nlohmann/json is used only by the tests; CMake fetches it too if needed. MINPACK `hybrd`/`lmdif` are vendored from cminpack v1.3.16 in `third_party/cminpack`. They are the same routines that `scipy.optimize.root` calls in the Python port.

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

As expected from the profile, the gain is 1.4–3.4×: the activity calculation is no longer the bottleneck. What remains is the Python solver logic, i.e. small NumPy operations, stability-test bookkeeping and finite-difference Hessians. Phase 3 (below) removes the finite-difference Hessians; the rest is phase 4 (solvers in C++).

## Exact derivatives (phase 3)

`aiomfac::SpeciesModel` (`include/aiomfac/species_model.hpp`) is the C++ port of `aiomfac_py.ad_activity`, the JAX transcription of `ExplicitLiquidModel.ln_a`. The species are the neutrals (water first), the ions in a given order and optionally CO2(aq). It returns ln a of every species (without the reaction constants) and the exact Jacobian d ln a_i/d n_j. The Jacobian is computed with forward-mode dual numbers (`include/aiomfac/dual.hpp`, 8 directions per pass). A species with zero amount gives non-finite entries only in its own row, as in the JAX version. For systems without internal speciation the same function is `LiquidModel.ln_a`.

From Python it is `aiomfac_cpp.SpeciesModel(components, assume_complete, ions, co2)` with `ln_a`, `jacobian`, `ln_a_and_jacobian` and `ln_a_batch`; `aiomfac_cpp.species_model(lm)` builds it for an aiomfac_py liquid model. `install()` additionally replaces:

- `ExplicitLiquidModel.ln_a` and `ln_a_batch`: one C++ call;
- `ExplicitLiquidModel.hessian_ad`: the C++ Jacobian (symmetrized, inactive rows and columns zero, as before);
- `LiquidModel.ln_a`: one C++ call for systems without bisulfate or carbonate speciation;
- `PhaseEquilibrium._use_ad`: true for `hess_scheme="ad"` without jax.

`GibbsLiquidModel` keeps its own methods. The default Hessian scheme of `PhaseEquilibrium` is unchanged ("split"); pass `hess_scheme="ad"` (or set `PE_HESS=ad` for `pe_bench.py`) to use the exact Jacobian.

### Verification

| check | result |
|---|---|
| `SpeciesModel.ln_a` vs `ExplicitLiquidModel.ln_a − c` and `LiquidModel.ln_a`, 7 systems (no ions, NaCl, AS, AS+AN, NaCl+H2SO4, carbonate with and without organic) × 3 temperatures | ≤ 4e-15 relative |
| Jacobian vs `ad_activity.jacobian_for` (jax) | ≤ 1.5e-14 |
| Jacobian vs central differences (`ctest`, and the same 7 systems) | ≤ 5e-9 (difference-quotient error) |
| patched `ln_a` / `hessian_ad` / `ln_a_batch` vs the original methods, incl. absent species | 2.5e-13 / 1.8e-14 / 1.4e-14; −inf in the same places |
| full aiomfac-python test suite (jax installed), pure Python vs C++ core | **identical outcome for all 447 tests**: 430 pass, 17 skipped in both |
| `pe_bench.py`, 6 cases, `hess_scheme` "split" and "ad" | same phase state, \|ΔG\| ≤ 7e-16, same number of activity evaluations as Python |

### Solver speed (phase 3)

Wall time [s] of one solve in a fresh interpreter (load average ~10). Python "ad" uses jax and includes its compilation (about 2.8 s per run); the C++ "ad" Jacobian needs no compilation.

| case | Python, split | C++ core, split | Python (jax), ad | C++ core, ad | evals split / ad | C++ ad vs Python split |
|---|---|---|---|---|---|---|
| llps_as | 0.248 | 0.088 | 3.25 | 0.070 | 512 / 383 | 3.5× |
| llps_an_solid | 0.644 | 0.302 | 3.59 | 0.295 | 1030 / 942 | 2.2× |
| dlt_hcl | 0.697 | 0.205 | 3.01 | 0.172 | 1049 / 584 | 4.1× |
| dlt_3liq | 0.994 | 0.257 | 3.21 | 0.196 | 2051 / 893 | 5.1× |
| carbonate_closed | 0.309 | 0.109 | 2.84 | 0.103 | 548 / 252 | 3.0× |
| org_carbonate | 0.753 | 0.194 | 2.97 | 0.123 | 1795 / 557 | 6.1× |

One Jacobian costs about 1–3 `ln_a` evaluations in C++ (0.15–0.3 ms measured under heavy load, against 1.8–2.3 ms for the compiled jax Jacobian). With the exact Jacobian the solver needs 8–69 % fewer activity evaluations. The remaining time is again the Python solver logic (phase 4).

## Solvers, track A (phase 4)

| C++ | Python | content |
|---|---|---|
| `include/aiomfac/lle.hpp`, `src/lle.cpp` | `lle.py` | `AiomfacGFE` (g = Σ x ln a, its gradient and finite-difference Hessian) and the primal-dual interior-point / active-set LLE solver `solve_pep` (JOTA-2); generic `GibbsEnergyFunction` interface |
| `include/aiomfac/spinodal.hpp`, `src/spinodal.cpp` | `spinodal.py` | reduced (tangent-plane) Hessian, stability determinant, stability maps |
| `include/aiomfac/gp_partition.hpp`, `src/gp_partition.cpp` | `gp_partition.py` | RH-dependent gas/particle partitioning: methods "lm", "pseudo_transient", "successive_substitution" |
| `include/aiomfac/optimize.hpp`, `src/optimize.cpp` | SciPy 1.15 | `brentq` and `least_squares(method="trf")` with bounds (2-point Jacobian, exact trust-region solver) |

`install()` routes `lle.AiomfacGFE` (`activities`, `g`, `grad`, `hess`), `lle.solve_pep_gfe` / `solve_pep` (for an `AiomfacGFE`; other Gibbs energy objects keep the Python solver), `spinodal.reduced_hessian` / `stability_determinant` / `stability_map` and `gp_partition.gp_partition` through C++ (also the names that `aiomfac_py` and `gp_partition` re-export).

One deliberate numerical difference: the Newton systems of the LLE solver are solved with Eigen's complete orthogonal decomposition instead of an SVD. The KKT matrices reach condition numbers near 1e17 (rows scaled by θ/y with y ≈ 1e-6). On such a matrix numpy's `lstsq` (LAPACK `gelsd`) is off the exact minimum-norm solution (computed with 60 digits) by 3.7e-7, Eigen's SVDs by 1e-4, and the COD by round-off. With an SVD the C++ solver ended a borderline case (water + 1-butanol, x_w = 0.97) with one phase instead of Python's two; with the COD every case matches.

### Verification

| check | result |
|---|---|
| `AiomfacGFE` g / grad vs Python, 5 systems (water + 1-butanol, + NaCl, water + pinic acid + AS, water + glycerol + NaCl, + H2SO4) | ≤ 2e-15 relative; Hessian ≤ 1e-8 |
| `solve_pep`, 8 AIOMFAC feeds and 7 regular-solution cases (`tests/golden/lle.json`) | same number of phases and outer iterations, compositions and amounts ≤ 1.8e-8 |
| reduced Hessian, stability determinant, 3 stability maps of 40 points (incl. NaN points) | ≤ 2.6e-8 relative (second differences of g), same signs and NaN positions |
| `least_squares` trf, 6 bounded problems; `brentq`, 4 cases (`tests/golden/optimize.json`) | solutions ≤ 8e-11, **identical** nfev, njev and status; brentq roots bitwise identical |
| `gp_partition`, 10 cases, all 3 methods (`tests/golden/gp_partition.json`) | identical convergence flags and iteration counts; state ≤ 1.7e-11 (≤ 7e-13 for converged cases); diagnostic LLE phases ≤ 6e-8 (≤ 1.5e-4 for one solve that stops at its iteration limit in both) |
| aiomfac-python `test_lle`, `test_lle_aiomfac`, `test_spinodal`, `test_gp_partition` with the C++ core | 45 / 45 pass |

### Speed

| | Python | C++ | |
|---|---|---|---|
| `solve_pep`, the 8 AIOMFAC feeds | 3.68 s | 0.026 s | ~140× |
| `gp_partition`, the 10 cases | 5.03 s | 0.057 s | ~90× (72–121×) |
| the four aiomfac-python test files above | 10.6 s | 0.23 s | ~46× (incl. pytest overhead) |

## Solvers, track B: SLE (phase 4)

| C++ | Python | content |
|---|---|---|
| `include/aiomfac/sle.hpp`, `src/sle.cpp` | `sle.py` | `AqueousIons` (ion activities at fixed water activity, bisulfate and carbonate speciation), `SLESolver` (`solve`, `solve_closed`, `scan_rh`, `aqueous_state`, `deliquescence_rh`, `full_dissolution_rh`, `efflorescence_rh`), `binary_saturation`, `implied_ln_s_crit` |
| `include/aiomfac/linprog.hpp`, `src/linprog.cpp` | SciPy 1.15 | `linprog(method="highs")` on HiGHS 1.8.0 (the version SciPy 1.15 vendors, fetched by CMake): same LP layout, options, status mapping and post-check |
| `include/aiomfac/optimize.hpp`, `src/optimize.cpp` | SciPy 1.15 | `minimize(method="BFGS")` with the 2-point gradient and the MINPACK-2 / zoom Wolfe line searches |

The solver keeps state between calls as the Python class does (warm start of the active set, one `AqueousIons` per ion subset), so the same sequence of calls gives the same results. `install()` routes `sle.SLESolver` (all public methods; `verbose` solves stay in Python), `binary_saturation` and `implied_ln_s_crit` through C++.

BFGS reproduces numpy's BLAS: Accelerate's `dgemv` sums plainly while its `dgemm` accumulates with FMA, and the port does the same. Accelerate's length-4 `ddot` uses lane-wise partial sums, so 4-variable problems agree to round-off only (iteration counts may differ).

### Verification

| check | result |
|---|---|
| `linprog`, 7 LPs incl. degenerate, infeasible and unbounded (`tests/golden/optimize.json`) | **identical** status, x, objective and marginals |
| BFGS, 5 problems | identical nit / nfev / njev and x (softmax4: objective ≤ 1e-9, see above) |
| `SLESolver`, 12 call sequences (NaCl–KCl, NaCl–AS, 5 ions, acids, carbonate, CO2 and NH3/HNO3/HCl gases, closed systems, scans, DRH / ERH searches), 19 `binary_saturation` and 4 `implied_ln_s_crit` cases, `AqueousIons` points (`tests/golden/sle.json`) | 2129 checks: same status, active solids and Newton / outer iteration counts; states ≤ 7.1e-14, `AqueousIons` ≤ 5.5e-13 |
| aiomfac-python `test_sle`, `test_sle_acid`, `test_sle_carbonate`, `test_sle_gas` with the C++ core | 111 / 111 pass |
| full aiomfac-python suite with the C++ core (`-p aiomfac_cpp.pytest_plugin`) | 430 passed, 17 skipped: the same set as pure Python |

### Speed

| | Python | C++ | |
|---|---|---|---|
| the SLE golden sequences | 115 s | 0.65 s | ~176× |
| the four SLE test files above | 112 s | 0.99 s | ~110× |
| full aiomfac-python suite (sum of test times) | 4508 s | 113 s | ~40× (with `PhaseEquilibrium` still in Python; see the next section for the fully ported suite) |

## Solvers, track B: phase equilibrium (phase 4)

| C++ | Python | content |
|---|---|---|
| `include/aiomfac/phase_equilibrium.hpp`, `src/phase_equilibrium.cpp` | `phase_equilibrium.py` | `PhaseEquilibrium` (`solve`, `rh_scan`, `drying_path`): Gibbs-energy minimization over liquids, solids and gases with the outer tangent-plane stability test (successive substitution / Newton), the `newton` (active set), `barrier` and `rand` (logarithmic amounts) inner solvers, the fallbacks, liquid exchange, warm starts with projection, child problems for feeds without some species, dry assemblages by LP, near-critical handling |
| `src/pe_liquid.hpp`, `src/pe_liquid.cpp` | `phase_equilibrium.py` | `LiquidModel` (internal bisulfate / carbonate speciation in every evaluation) and `ExplicitLiquidModel` (HSO4⁻, HCO3⁻, OH⁻, CO2(aq) as species, ln a by `SpeciesModel`); the split, central and exact (`"ad"`) Hessians |
| `src/pyemu.hpp` | | Python / numpy evaluation order helpers shared by `sle.cpp` and the PE solver |

The class follows the Python one statement by statement, including the state it keeps between calls (speciation warm starts, child problems), and maps Python's exceptions to C++ ones (`std::invalid_argument` for `ValueError` / `LinAlgError`, `std::overflow_error`, ...) so that the fallbacks catch the same failures. The linear algebra (SVD null spaces, symmetric eigensolvers, least squares) is Eigen's rather than LAPACK's: the Newton directions do not depend on the null-space basis, so states agree to round-off, not bitwise. A `std::function<bool()> interrupt` is polled in the iterations; the Python binding uses it to honour Ctrl-C and the SIGALRM time limits of `diagram`.

```cpp
#include "aiomfac/phase_equilibrium.hpp"
using namespace aiomfac;
Component pinic{2, "pinic_acid", {{1, 2}, {2, 2}, {3, 2}, {4, 1}, {137, 2}}};
PhaseEquilibrium pe({pinic}, {"NH4+", "SO4--"}, 298.15);
PEResult r = pe.solve({{"pinic_acid", 0.006}, {"NH4+", 0.015}, {"SO4--", 0.0075}}, 0.30);   // all candidate solids
PEInit warm = PEInit::from(r);                                                              // warm start for a neighbour
PEResult r2 = pe.solve({{"pinic_acid", 0.006}, {"NH4+", 0.015}, {"SO4--", 0.0075}}, 0.32, {}, {}, {}, NAN, 1.0, 4, 8, &warm);
```

`install()` routes `PhaseEquilibrium.solve` (and so `rh_scan`, `drying_path` and everything in `diagram` / `pipeline` / `tool`) through a C++ twin built in `__init__`, copying the solver attributes at every call. Python solves instead for `verbose=True`, a `liquid_model` (e.g. `GibbsLiquidModel`) or a replaced `lm`, subclasses, methods overridden on the instance or the class, and after any C++ error (the Python rerun raises the Python error). The C++ activity evaluations are added to `pe.lm.n_eval` / `n_jac`.

### Verification

| check | result |
|---|---|
| `PhaseEquilibrium`, 19 call sequences (pinic acid + AS / AN with solids, child problems and a drying path; barrier, rand, central and split Hessians, Newton TPD, fixed seeds; open and closed gases; carbonate with explicit and internal speciation; DLT acid traces; an RH scan with near-critical settings; dry assemblages; UHAERO organic mixtures that need the fallback and three liquids) (`tests/golden/pe.json`) | 998 checks: same status, number of liquids, solids, messages and outer iterations for all 43 results; states ≤ 2.8e-9 (amounts relative to the feed, ln a / SI / TPD absolute; ln a of trace entries below 1e-12 of the feed, which is ln x of a round-off-sized amount, to 1e-3) |
| aiomfac-python `test_phase_equilibrium`, `test_diagram`, `test_pipeline`, `test_tool`, `test_gibbs_model` with the C++ core | all pass (`test_gibbs_model` runs its `GibbsLiquidModel` solves in Python, as intended) |
| full aiomfac-python suite with the C++ core (`-p aiomfac_cpp.pytest_plugin`) | 430 passed, 17 skipped: the same set as pure Python |

### Speed

| | Python | C++ | |
|---|---|---|---|
| the PE golden sequences | 21.4 s | 0.42 s | ~50× |
| `test_phase_equilibrium` | 693 s | 5.7 s | ~120× |
| `test_diagram` (phase diagrams, ZPF tracing, time-limited solves) | 3166 s | 6.7 s | ~470× (fewer solves hit the time limits) |
| `test_pipeline` | 163 s | 2.6 s | ~63× |
| full aiomfac-python suite (sum of test times) | 4508 s | 31 s | ~145× (wall time 34 s; the slowest file is now `test_s2as`, 13 s of SMILES decomposition, which is not part of the port) |

## C API

`include/aiomfac/aiomfac_c.h` is plain C for C, Fortran (`iso_c_binding`), ctypes / cffi or any other host that embeds the library. No exception crosses it: every call returns a status code (`AIOMFAC_OK`, `_ERR_INVALID`, `_ERR_NUMERIC`, `_ERR_INTERNAL`, `_ERR_INTERRUPTED`, `_ERR_RANGE`), with the message available from `aiomfac_*_last_error` or an `errbuf`.

| functions | content |
|---|---|
| `aiomfac_model_create`, `aiomfac_activity`, ... | activity coefficients and activities at one composition |
| `aiomfac_pe_create`, `aiomfac_pe_solve`, `aiomfac_pe_set_option(_str)`, `aiomfac_pe_set_interrupt` | `PhaseEquilibrium`: liquids, solids, open / closed gases, warm starts from an earlier result, the solver settings by name, an interrupt callback |
| `aiomfac_sle_create`, `aiomfac_sle_solve`, `aiomfac_sle_deliquescence_rh`, `_full_dissolution_rh`, `_efflorescence_rh` | `SLESolver` |
| `aiomfac_lle_solve` | liquid–liquid split of AIOMFAC components (`solve_pep`) |
| `aiomfac_gp_partition` | gas–particle partitioning of volatile organics with a salt |
| `aiomfac_result_*` | the result of a PE or SLE solve: `status`, `message`, scalars by name (`gibbs`, `n_liquids`, `water_kg`, ...), named lists (`solids`, `si`, `gas`, `p_gas`, `checks`, `aq_ions`, ...), name lists and the arrays of each liquid |

Names (feeds, gases, solids) are passed as parallel `keys[n]` / `values[n]` arrays, and results are handles that stay valid until `aiomfac_result_free`:

```c
const char* ions[] = {"NH4+", "SO4--"}, *keys[] = {"pinic_acid", "NH4+", "SO4--"};
const double feed[] = {0.006, 0.015, 0.0075};
aiomfac_pe* pe; aiomfac_result* r; double as, nliq;
aiomfac_pe_create(organics, 1, ions, 2, 298.15, NULL, NULL, NULL, -1, &pe, err, sizeof err);
aiomfac_pe_solve(pe, keys, feed, 3, 0.30, AIOMFAC_SOLIDS_ALL, NULL, 0, AIOMFAC_GAS_NONE, NULL, NULL, 0, 0.0, 1.0,
                 4, 8, NULL, &r);
aiomfac_result_scalar(r, "n_liquids", &nliq);
aiomfac_result_named_get(r, "solids", "ammonium_sulfate", &as);
aiomfac_result_free(r);
aiomfac_pe_free(pe);
```

`tests/test_c_api.c` runs every entry point from plain C against values of the golden data.

## Layout

| path | content | Python counterpart |
|---|---|---|
| `include/aiomfac/system.hpp`, `src/system.cpp` | SR system, mixture bookkeeping | `system.py` |
| `include/aiomfac/terms.hpp`, `src/terms.cpp` | LR, MR, SR terms, `safe_exp` | `lr.py`, `mr.py`, `sr.py`, `numerics.py` |
| `src/composition.cpp` | composition conversions, completion | `composition.py`, `completion.py` |
| `src/dissociation.cpp` | HSO4⁻ / HCO3⁻ / joint equilibria | `dissociation.py`, `carbonate.py` |
| `include/aiomfac/activity_model.hpp`, `src/model.cpp` | `ActivityModel::evaluate` | `model.py` |
| `src/io.cpp` | AIOMFAC-web input files | `io.py` |
| `include/aiomfac/aiomfac_c.h`, `src/c_api.cpp`, `src/c_api_solvers.cpp` | C API | – |
| `src/params_data.cpp` | parameter tables, exact hex-float literals | `data/*.npz` |
| `tools/export_params.py` | regenerates `params_data.cpp` from an aiomfac-python checkout | |
| `tools/make_golden.py` | regenerates `tests/golden/activity.json` | |
| `tools/bench_python.py` | Python timing on the same points as `bench/` | |
| `python/src/bindings.cpp`, `python/aiomfac_cpp/` | pybind11 module, `install()` patch, pytest plugin | |
| `tools/make_golden_lle.py`, `make_golden_optimize.py`, `make_golden_gp.py`, `make_golden_sle.py`, `make_golden_pe.py` | regenerate the phase-4 golden data | |
| `tools/bench_solvers.py` | `pe_bench` cases with the Python and the C++ core (`PE_HESS=ad` for the exact Jacobian) | |
| `include/aiomfac/dual.hpp`, `include/aiomfac/species_model.hpp`, `src/species_model.cpp` | dual numbers, ln a(n) and its exact Jacobian | `ad_activity.py` |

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

An `ActivityModel` caches temperature-dependent SR quantities and work buffers, so use one instance per thread. The same holds for `aiomfac_model` in the C API and for the solvers (`SLESolver`, `PhaseEquilibrium`), which keep warm-start state. The Python binding releases the GIL during solves, so separate instances can run in parallel threads.

## License

GPL-3.0-or-later (a derivative of AIOMFAC and aiomfac_py). `third_party/cminpack` is under the MINPACK license (`CopyrightMINPACK.txt`); HiGHS (linked statically) is MIT-licensed.
