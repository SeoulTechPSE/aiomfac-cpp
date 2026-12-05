/* C API of aiomfac-cpp: activity coefficients and the equilibrium solvers.
 *
 * Plain C so that C, C++, Fortran (iso_c_binding) and Python (ctypes/cffi) hosts can call the same library.
 * Rules: no exceptions cross this boundary (every call returns a status code); no global mutable state;
 * a handle (model, solver) must not be used from two threads at once (create one per thread); results are
 * separate handles that stay valid until freed, independent of the solver that made them.
 *
 * Named values (feeds, gases, solids, ...) are passed as parallel arrays keys[n] / values[n]. Strings returned by
 * the library are owned by the handle they come from.
 */
#ifndef AIOMFAC_C_H
#define AIOMFAC_C_H

#ifdef __cplusplus
extern "C" {
#endif

/* status codes */
#define AIOMFAC_OK 0
#define AIOMFAC_ERR_INVALID 1   /* invalid input (unknown subgroup, missing parameters, bad composition, ...) */
#define AIOMFAC_ERR_NUMERIC 2   /* non-finite result */
#define AIOMFAC_ERR_INTERNAL 3  /* unexpected internal error */
#define AIOMFAC_ERR_INTERRUPTED 4  /* the interrupt callback asked to stop */
#define AIOMFAC_ERR_RANGE 5     /* index out of range, unknown field name or output buffer too small */

#define AIOMFAC_BASIS_MASS 0
#define AIOMFAC_BASIS_MOLE 1

typedef struct aiomfac_model aiomfac_model;

/* One component: n_subgroups (subgroup number, quantity) pairs in subgroups[2*n_subgroups]. */
typedef struct {
    const char* name;          /* may be NULL */
    int n_subgroups;
    const int* subgroups;
} aiomfac_component;

/* Create a model. Neutral components first, then electrolytes. On failure *out is NULL and, if errbuf is not NULL,
 * a message is written to errbuf (at most errlen bytes including the terminating zero). */
int aiomfac_model_create(const aiomfac_component* components, int n_components, aiomfac_model** out, char* errbuf,
                         int errlen);
void aiomfac_model_free(aiomfac_model* model);

/* Sizes after automatic completion: n_input = number of components passed to create (length of composition);
 * species = n_neutral + n_cation + n_anion (length of ln_gamma); n_indcomp (length of activity). */
int aiomfac_model_dims(const aiomfac_model* model, int* n_input, int* n_neutral, int* n_cation, int* n_anion,
                       int* n_indcomp);

/* Activity coefficients at one point.
 * composition[n_input]: mass or mole fractions of the input components (the first is replaced by 1 - sum(others)).
 * ln_gamma[species]: neutrals on the mole-fraction basis, ions on the molality basis (-9999.9 if absent).
 * activity[n_indcomp]: neutral activities, then electrolyte molal ion-activity products. Either may be NULL. */
int aiomfac_activity(aiomfac_model* model, const double* composition, int n_input, double T_K, int basis,
                     double* ln_gamma, double* activity, double* ionic_strength);

/* Message of the last failed call on this model ("" if none). Valid until the next call on the model. */
const char* aiomfac_last_error(const aiomfac_model* model);

/* ===================================================================================================================
 * Equilibrium solvers
 * =================================================================================================================*/

/* ---- results (shared by the phase-equilibrium and SLE solvers) ---------------------------------------------------
 * Scalars by name:
 *   both:   "T_K", "rh", "gibbs", "n_outer"
 *   PE:     "n_liquids", "n_components", "n_species", "tpd_min", "tpd_nontrivial", "near_critical_tpd",
 *           "near_critical_dist" (NaN if no near-critical liquid)
 *   SLE:    "water_kg", "n_newton", "n_eval"
 * Named lists by name:
 *   both:   "solids", "si", "gas", "p_gas"
 *   PE:     "checks"
 *   SLE:    "feed", "aq_ions", "molality", "ln_a"
 * Name lists by name: PE "components", "species" (empty without explicit speciation); SLE "ions", "active".
 * Liquid arrays (PE) by name: "amounts", "ln_a" (n_components), "species_amounts", "species_ln_a" (n_species). */
typedef struct aiomfac_result aiomfac_result;

void aiomfac_result_free(aiomfac_result* res);
/* PE: "converged" | "not_converged" | "dry"; SLE: "dry" | "aqueous" | "solid+aqueous" | "failed" */
const char* aiomfac_result_status(const aiomfac_result* res);
const char* aiomfac_result_message(const aiomfac_result* res);
int aiomfac_result_scalar(const aiomfac_result* res, const char* name, double* value);
int aiomfac_result_named_count(const aiomfac_result* res, const char* list, int* count);
int aiomfac_result_named(const aiomfac_result* res, const char* list, int i, const char** key, double* value);
/* value of key in a named list; AIOMFAC_ERR_RANGE (and *value = 0) if the key is not listed */
int aiomfac_result_named_get(const aiomfac_result* res, const char* list, const char* key, double* value);
int aiomfac_result_names_count(const aiomfac_result* res, const char* list, int* count);
const char* aiomfac_result_name(const aiomfac_result* res, const char* list, int i);   /* NULL if out of range */
/* copies the array of liquid k (0-based, liquids sorted by decreasing organic mole fraction) into out[len] */
int aiomfac_result_liquid(const aiomfac_result* res, int k, const char* array, double* out, int len);

/* interrupt callback: polled during long solves; a nonzero return stops the solve (AIOMFAC_ERR_INTERRUPTED) */
typedef int (*aiomfac_interrupt_fn)(void* user);

#define AIOMFAC_SOLIDS_ALL 0    /* every candidate solid of the solver */
#define AIOMFAC_SOLIDS_NONE 1   /* metastable: no solids */
#define AIOMFAC_SOLIDS_LIST 2   /* the listed solid keys */

#define AIOMFAC_GAS_NONE 0
#define AIOMFAC_GAS_OPEN 1      /* gas values = partial pressures [atm] of an open reservoir */
#define AIOMFAC_GAS_CLOSED 2    /* gas values = total amounts [mol] in a closed system with n_air mol of air */

/* ---- combined liquid-liquid-solid phase equilibrium (aiomfac_py.phase_equilibrium.PhaseEquilibrium) ---------- */
typedef struct aiomfac_pe aiomfac_pe;

/* organics[n_organics] (water is added automatically), ions[n_ions] (e.g. "NH4+", "SO4--"); speciation "explicit"
 * (NULL) or "internal"; k_mode NULL = default solubility products ("fitted", "anchored", "thermo");
 * solid_keys[n_solid_keys] = candidate solids, n_solid_keys < 0 = every solid whose ions are present. */
int aiomfac_pe_create(const aiomfac_component* organics, int n_organics, const char* const* ions, int n_ions,
                      double T_K, const char* speciation, const char* k_mode, const char* const* solid_keys,
                      int n_solid_keys, aiomfac_pe** out, char* errbuf, int errlen);
void aiomfac_pe_free(aiomfac_pe* pe);
const char* aiomfac_pe_last_error(const aiomfac_pe* pe);
/* solver settings (the attributes of the Python class, same defaults). Numeric: tol_tpd, tpd_critical (0 = always
 * split), tpd_critical_dist, hess_reuse_tol, tpd_hess_reuse_tol, tpd_early_stop (< 0 = scan all starts), si_tol,
 * fallback_first, rand_stall_iterations (0 = off), warm_project, liquid_exchange, tpd_min_water, newton_mu0,
 * newton_mu_factor, newton_mu_min, trace_tol. Text: seed_method, hess_scheme, tpd_method, inner_method,
 * fallback_inner and seed_fractions (comma-separated lists, "" = empty). */
int aiomfac_pe_set_option(aiomfac_pe* pe, const char* name, double value);
int aiomfac_pe_set_option_str(aiomfac_pe* pe, const char* name, const char* value);
int aiomfac_pe_set_interrupt(aiomfac_pe* pe, aiomfac_interrupt_fn fn, void* user);
/* component names (water, organics, ions; the order of a liquid's "amounts") and species names */
int aiomfac_pe_names_count(const aiomfac_pe* pe, const char* list, int* count);   /* "components" | "species" | "solids" */
const char* aiomfac_pe_name(const aiomfac_pe* pe, const char* list, int i);
/* equilibrium of the non-water feed [mol] at relative humidity rh. solids_mode AIOMFAC_SOLIDS_*, with
 * solid_list[n_solid_list] for AIOMFAC_SOLIDS_LIST; gas_mode AIOMFAC_GAS_* with gas_keys / gas_values[n_gas]
 * (n_air and P_atm for a closed system); max_liquids 4 and max_outer 8 are the Python defaults; init = an earlier
 * result as warm start, or NULL. On success *out is a new result (free it with aiomfac_result_free). */
int aiomfac_pe_solve(aiomfac_pe* pe, const char* const* feed_keys, const double* feed, int n_feed, double rh,
                     int solids_mode, const char* const* solid_list, int n_solid_list, int gas_mode,
                     const char* const* gas_keys, const double* gas_values, int n_gas, double n_air, double P_atm,
                     int max_liquids, int max_outer, const aiomfac_result* init, aiomfac_result** out);

/* ---- solid-liquid equilibrium of an ion system (aiomfac_py.sle.SLESolver) ----------------------------------- */
typedef struct aiomfac_sle aiomfac_sle;

/* solids[n_solids] = candidate solid keys, n_solids < 0 = every solid of the ion set; mode NULL = default K;
 * M_cap = concentration cap [mol/kg] (400 in Python) */
int aiomfac_sle_create(const char* const* ions, int n_ions, const char* const* solids, int n_solids, const char* mode,
                       double M_cap, aiomfac_sle** out, char* errbuf, int errlen);
void aiomfac_sle_free(aiomfac_sle* sle);
const char* aiomfac_sle_last_error(const aiomfac_sle* sle);
/* equilibrium for the ion feed [mol] at (T_K, rh); gas_mode AIOMFAC_GAS_*; warm != 0 starts from the previous
 * solve's active set */
int aiomfac_sle_solve(aiomfac_sle* sle, const char* const* feed_keys, const double* feed, int n_feed, double T_K,
                      double rh, int gas_mode, const char* const* gas_keys, const double* gas_values, int n_gas,
                      double n_air, double P_atm, int warm, aiomfac_result** out);
/* deliquescence RH (first solid dissolving), full-dissolution RH and efflorescence RH (crystallization after a
 * critical supersaturation ln S = ln_s_crit) in [0.05, 0.995]; NaN if none. salt (may be NULL) receives the solid
 * that effloresces ("" if none). */
int aiomfac_sle_deliquescence_rh(aiomfac_sle* sle, const char* const* feed_keys, const double* feed, int n_feed,
                                 double T_K, double* rh);
int aiomfac_sle_full_dissolution_rh(aiomfac_sle* sle, const char* const* feed_keys, const double* feed, int n_feed,
                                    double T_K, double* rh);
int aiomfac_sle_efflorescence_rh(aiomfac_sle* sle, const char* const* feed_keys, const double* feed, int n_feed,
                                 double T_K, double ln_s_crit, double* rh, char* salt, int saltlen);

/* ---- liquid-liquid phase split of AIOMFAC components (aiomfac_py.lle.solve_pep) ---------------------------------
 * components as for aiomfac_model_create, b[n_components] = feed mole fractions. Up to max_phases phases:
 * y[max_phases] phase amounts (sum 1), x[max_phases * n_components] compositions (row-major). */
int aiomfac_lle_solve(const aiomfac_component* components, int n_components, const double* b, double T_K,
                      int max_phases, int* n_phases, double* y, double* x, int* converged, char* errbuf, int errlen);

/* ---- gas-particle partitioning of volatile organics with a salt (aiomfac_py.gp_partition) --------------------
 * organics[n_organics] with molar mass M [kg/mol], saturation vapour pressure p0_Pa and total amount n_total [mol];
 * outputs per organic n_org_pm, n_org_gas, activities (any may be NULL), particle water [mol] and water activity. */
int aiomfac_gp_partition(const aiomfac_component* salt, const aiomfac_component* organics, const double* M,
                         const double* p0_Pa, const double* n_total, int n_organics, double n_salt, double T_K,
                         double RH, double V_gas_m3, double* n_org_pm, double* n_org_gas, double* activities,
                         double* n_water_pm, double* aw, int* converged, char* errbuf, int errlen);

#ifdef __cplusplus
}
#endif

#endif /* AIOMFAC_C_H */
