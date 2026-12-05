/* The C API from plain C: activity coefficients (water + NaCl) and the equilibrium solvers, against values of the
 * golden data (pe.json, sle.json, lle.json, gp_partition.json). */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "aiomfac/aiomfac_c.h"

static int g_fails = 0;
#define CHECK(cond, ...)                \
    do {                                \
        if (!(cond)) {                  \
            printf("FAIL: " __VA_ARGS__); \
            printf("\n");               \
            ++g_fails;                  \
        }                               \
    } while (0)

static int g_polls = 0;
static int stop_now(void* user) {
    ++*(int*)user;
    return 1;
}

static void test_pe(void) {
    const int pinic[] = {1, 2, 2, 2, 3, 2, 4, 1, 137, 2};
    aiomfac_component orgs[1] = {{"pinic_acid", 5, pinic}};
    const char* ions[] = {"NH4+", "SO4--"};
    const char* keys[] = {"pinic_acid", "NH4+", "SO4--"};
    const double feed[] = {0.006243552853032195, 0.015135462388375966, 0.007567731194187983};
    char err[256];
    aiomfac_pe* pe = NULL;
    int st = aiomfac_pe_create(orgs, 1, ions, 2, 300.0, NULL, NULL, NULL, -1, &pe, err, sizeof err);
    CHECK(st == AIOMFAC_OK, "pe_create: %s", err);
    if (st != AIOMFAC_OK) return;
    int nc = 0, ns = 0;
    aiomfac_pe_names_count(pe, "components", &nc);
    aiomfac_pe_names_count(pe, "solids", &ns);
    CHECK(nc == 4 && strcmp(aiomfac_pe_name(pe, "components", 0), "Water") == 0, "pe components %d", nc);
    CHECK(ns > 0, "no candidate solids");

    /* metastable: two liquids (pe.json pinic_as #2) */
    aiomfac_result* r2 = NULL;
    st = aiomfac_pe_solve(pe, keys, feed, 3, 0.30, AIOMFAC_SOLIDS_NONE, NULL, 0, AIOMFAC_GAS_NONE, NULL, NULL, 0, 0.0,
                          1.0, 4, 8, NULL, &r2);
    double nl = 0, g = 0;
    CHECK(st == AIOMFAC_OK, "pe_solve none: %s", aiomfac_pe_last_error(pe));
    aiomfac_result_scalar(r2, "n_liquids", &nl);
    aiomfac_result_scalar(r2, "gibbs", &g);
    CHECK(strcmp(aiomfac_result_status(r2), "converged") == 0 && nl == 2 && fabs(g - 0.0250048701171024) < 1e-9,
          "pe metastable: %s %g liquids, F %.12g", aiomfac_result_status(r2), nl, g);

    /* all solids: ammonium sulfate + one liquid (pe.json pinic_as #3) */
    aiomfac_result* r = NULL;
    st = aiomfac_pe_solve(pe, keys, feed, 3, 0.30, AIOMFAC_SOLIDS_ALL, NULL, 0, AIOMFAC_GAS_NONE, NULL, NULL, 0, 0.0,
                          1.0, 4, 8, NULL, &r);
    CHECK(st == AIOMFAC_OK, "pe_solve all: %s", aiomfac_pe_last_error(pe));
    double as = 0, amounts[4] = {0};
    aiomfac_result_scalar(r, "n_liquids", &nl);
    aiomfac_result_scalar(r, "gibbs", &g);
    aiomfac_result_named_get(r, "solids", "ammonium_sulfate", &as);
    aiomfac_result_liquid(r, 0, "amounts", amounts, 4);
    CHECK(nl == 1 && fabs(as - 0.007544403203350939) < 1e-9 && fabs(g + 0.0016677621355124918) < 1e-9 &&
              fabs(amounts[0] - 0.002421922334750075) < 1e-9,
          "pe with solids: %g liquids, AS %.12g, F %.12g, water %.12g", nl, as, g, amounts[0]);
    int nsp = 0;
    aiomfac_result_names_count(r, "species", &nsp);
    CHECK(nsp >= 4 && aiomfac_result_liquid(r, 0, "amounts", amounts, 2) == AIOMFAC_ERR_RANGE &&
              aiomfac_result_scalar(r, "no_such", &g) == AIOMFAC_ERR_RANGE,
          "pe result accessors");

    /* warm start from the previous result at a nearby RH, with an option set */
    CHECK(aiomfac_pe_set_option_str(pe, "tpd_method", "newton") == AIOMFAC_OK &&
              aiomfac_pe_set_option_str(pe, "inner_method", "nope") == AIOMFAC_ERR_INVALID &&
              aiomfac_pe_set_option(pe, "no_such", 1.0) == AIOMFAC_ERR_RANGE,
          "pe options");
    aiomfac_pe_set_option_str(pe, "tpd_method", "ss");
    aiomfac_result* rw = NULL;
    st = aiomfac_pe_solve(pe, keys, feed, 3, 0.32, AIOMFAC_SOLIDS_ALL, NULL, 0, AIOMFAC_GAS_NONE, NULL, NULL, 0, 0.0,
                          1.0, 4, 8, r, &rw);
    CHECK(st == AIOMFAC_OK && strcmp(aiomfac_result_status(rw), "converged") == 0, "pe warm start: %d %s", st,
          aiomfac_pe_last_error(pe));

    /* interrupt callback */
    aiomfac_pe_set_interrupt(pe, stop_now, &g_polls);
    aiomfac_result* ri = NULL;
    st = aiomfac_pe_solve(pe, keys, feed, 3, 0.25, AIOMFAC_SOLIDS_NONE, NULL, 0, AIOMFAC_GAS_NONE, NULL, NULL, 0, 0.0,
                          1.0, 4, 8, NULL, &ri);
    CHECK(st == AIOMFAC_ERR_INTERRUPTED && ri == NULL && g_polls > 0, "pe interrupt: status %d, %d polls", st, g_polls);
    aiomfac_pe_set_interrupt(pe, NULL, NULL);

    /* bad input */
    const char* bad_keys[] = {"glucose"};
    st = aiomfac_pe_solve(pe, bad_keys, feed, 1, 0.3, AIOMFAC_SOLIDS_ALL, NULL, 0, AIOMFAC_GAS_NONE, NULL, NULL, 0, 0.0,
                          1.0, 4, 8, NULL, &ri);
    CHECK(st == AIOMFAC_ERR_INVALID && ri == NULL, "pe unknown feed key: status %d", st);
    const char* bad_ions[] = {"Xx+"};
    aiomfac_pe* pe2 = NULL;
    st = aiomfac_pe_create(orgs, 1, bad_ions, 1, 300.0, NULL, NULL, NULL, -1, &pe2, err, sizeof err);
    CHECK(st == AIOMFAC_ERR_INVALID && pe2 == NULL, "pe unknown ion: status %d", st);

    aiomfac_result_free(r2);
    aiomfac_result_free(r);
    aiomfac_result_free(rw);
    aiomfac_pe_free(pe);
}

static void test_sle(void) {
    const char* ions[] = {"Na+", "K+", "Cl-"};
    const char* keys[] = {"Na+", "Cl-", "K+"};
    const double feed[] = {1.0, 2.0, 1.0};
    char err[256];
    aiomfac_sle* s = NULL;
    int st = aiomfac_sle_create(ions, 3, NULL, -1, NULL, 400.0, &s, err, sizeof err);
    CHECK(st == AIOMFAC_OK, "sle_create: %s", err);
    if (st != AIOMFAC_OK) return;
    aiomfac_result* r = NULL;
    st = aiomfac_sle_solve(s, keys, feed, 3, 298.15, 0.76, AIOMFAC_GAS_NONE, NULL, NULL, 0, 0.0, 1.0, 0, &r);
    double syl = 0, w = 0;
    aiomfac_result_named_get(r, "solids", "sylvite", &syl);
    aiomfac_result_scalar(r, "water_kg", &w);
    CHECK(st == AIOMFAC_OK && strcmp(aiomfac_result_status(r), "solid+aqueous") == 0 &&
              fabs(syl - 0.401954621242506) < 1e-12 && fabs(w - 0.24787201117542385) < 1e-12,
          "sle solve: %s sylvite %.15g water %.15g", aiomfac_result_status(r), syl, w);
    double drh = 0;
    st = aiomfac_sle_deliquescence_rh(s, keys, feed, 3, 298.15, &drh);
    CHECK(st == AIOMFAC_OK && drh == 0.7286996459960937, "deliquescence_rh %.16g", drh);
    aiomfac_result_free(r);
    aiomfac_sle_free(s);
}

static void test_lle_gp(void) {
    const int water[] = {16, 1}, butanol[] = {1, 1, 2, 3, 14, 1};
    aiomfac_component wb[2] = {{"Water", 1, water}, {"1-butanol", 3, butanol}};
    const double b[2] = {0.9, 0.1};
    double y[4], x[8];
    int np = 0, conv = 0;
    char err[256];
    int st = aiomfac_lle_solve(wb, 2, b, 298.15, 4, &np, y, x, &conv, err, sizeof err);
    CHECK(st == AIOMFAC_OK && np == 2 && conv && fabs(y[0] - 0.7620631357260701) < 1e-8 &&
              fabs(x[0] - 0.9711818319480193) < 1e-8,
          "lle: status %d, %d phases, y0 %.12g, x00 %.12g (%s)", st, np, y[0], x[0], err);
    st = aiomfac_lle_solve(wb, 2, b, 298.15, 1, &np, y, x, &conv, err, sizeof err);
    CHECK(st == AIOMFAC_ERR_RANGE, "lle max_phases: status %d", st);

    const int as[] = {204, 2, 261, 1}, glycerol[] = {150, 2, 151, 1, 153, 3};
    aiomfac_component salt = {"(NH4)2SO4", 2, as}, org = {"glycerol", 3, glycerol};
    const double M = 0.092094, p0 = 0.02284, ntot = 3e-08;
    double pm = 0, gas = 0, act = 0, nw = 0, aw = 0;
    st = aiomfac_gp_partition(&salt, &org, &M, &p0, &ntot, 1, 1e-08, 298.15, 0.3, 1.0, &pm, &gas, &act, &nw, &aw,
                              &conv, err, sizeof err);
    CHECK(st == AIOMFAC_OK && conv && fabs(nw - 1.3449654063384832e-08) < 1e-14 && fabs(aw - 0.3) < 1e-9,
          "gp_partition: status %d, water %.12g, aw %.12g (%s)", st, nw, aw, err);
}

int main(void) {
    const int water[] = {16, 1};
    const int nacl[] = {202, 1, 242, 1};   /* Na+ = 202, Cl- = 242 */
    const int bad[] = {999, 1};
    aiomfac_component comps[2] = {{"Water", 1, water}, {"NaCl", 2, nacl}};
    aiomfac_model* m = NULL;
    char err[256];
    int fails = 0;

    if (aiomfac_model_create(comps, 2, &m, err, sizeof err) != AIOMFAC_OK) {
        printf("FAIL: create: %s\n", err);
        return 1;
    }
    int n_input, nn, nc, na, nind;
    aiomfac_model_dims(m, &n_input, &nn, &nc, &na, &nind);
    if (n_input != 2 || nn != 1 || nc != 1 || na != 1 || nind != 2) {
        printf("FAIL: dims %d %d %d %d %d\n", n_input, nn, nc, na, nind);
        ++fails;
    }
    double comp[2] = {0.9, 0.1}, lng[3], act[2], ionic;
    int st = aiomfac_activity(m, comp, 2, 298.15, AIOMFAC_BASIS_MASS, lng, act, &ionic);
    if (st != AIOMFAC_OK || !(act[0] > 0.9 && act[0] < 1.0) || !(ionic > 1.0 && ionic < 2.5)) {
        printf("FAIL: activity status %d a_w %g I %g\n", st, act[0], ionic);
        ++fails;
    }
    double badcomp[2] = {0.5, 1.5};   /* water mass fraction would be negative */
    st = aiomfac_activity(m, badcomp, 2, 298.15, AIOMFAC_BASIS_MASS, lng, act, &ionic);
    if (st != AIOMFAC_ERR_INVALID) {
        printf("FAIL: negative mass fraction gave status %d\n", st);
        ++fails;
    }
    aiomfac_model_free(m);

    aiomfac_component badc[1] = {{"bad", 1, bad}};
    if (aiomfac_model_create(badc, 1, &m, err, sizeof err) != AIOMFAC_ERR_INVALID || m != NULL) {
        printf("FAIL: unknown subgroup accepted\n");
        ++fails;
    }
    test_pe();
    test_sle();
    test_lle_gp();
    fails += g_fails;
    printf("C API: a_w(10 wt%% NaCl) = %.6f, %d failures\n", act[0], fails);
    return fails ? 1 : 0;
}
