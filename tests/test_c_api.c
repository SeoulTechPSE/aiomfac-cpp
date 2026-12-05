/* The C API from plain C: water + NaCl. */
#include <math.h>
#include <stdio.h>

#include "aiomfac/aiomfac_c.h"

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
    printf("C API: a_w(10 wt%% NaCl) = %.6f, %d failures\n", act[0], fails);
    return fails ? 1 : 0;
}
