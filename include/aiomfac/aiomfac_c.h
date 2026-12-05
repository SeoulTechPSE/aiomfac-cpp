/* C API of aiomfac-cpp (draft, phase 0/1: activity coefficients only).
 *
 * Plain C so that C, C++, Fortran (iso_c_binding) and Python (ctypes/cffi) hosts can call the same library.
 * Rules: no exceptions cross this boundary (every call returns a status code); no global mutable state;
 * one aiomfac_model must not be used from two threads at once (create one per thread).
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

#ifdef __cplusplus
}
#endif

#endif /* AIOMFAC_C_H */
