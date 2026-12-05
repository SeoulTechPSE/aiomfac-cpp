// The three AIOMFAC contributions: long range (aiomfac_py/lr.py), middle range (mr.py), short range (sr.py).
//
// Ion arrays (molalities, charges, LR/MR ion terms) are zero-padded to NGI = max(#cations, #anions) entries, as in
// the Fortran code and the Python port.
#pragma once

#include <vector>

#include "aiomfac/system.hpp"

namespace aiomfac {

// ---------------------------------------------------------------------------------------------------- numerics
double soft_bounds_external(double x, double l_lim, double u_lim);
double safe_exp(double x, double ln_limit);
extern const double LNTINY, LNHUGE, LOGVAL_THRESHOLD, DTINY;

// ---------------------------------------------------------------------------------------------------- LR
void debye_huckel_parameters(double T_K, double& A, double& b);

struct LRTerms {
    std::vector<double> ln_gamma_neutral;   // (n_neutral)
    std::vector<double> ln_gamma_cation;    // (NGI)
    std::vector<double> ln_gamma_anion;     // (NGI)
    double ionic_strength = 0.0;
};

void lr_terms(const double* mmass_neutral, int n_neutral, const double* cation_z, const double* anion_z,
              const double* smc, const double* sma, int ngi, double T_K, LRTerms& out);

// ---------------------------------------------------------------------------------------------------- SR
struct SRTerms {
    std::vector<double> ln_gamma_c, ln_gamma_r, ln_gamma_r_ref, ln_gamma_c_inf, ln_gamma_sr;   // (NK)
};

/// Temperature-dependent SR quantities (psi and the pure-component residual references) for one temperature.
struct SRTemperatureEntry {
    double T_K = -1.0;
    MatrixD psi, psiT;          // psi(k, i) = exp(-parA(k, i) / T) and its transpose
    std::vector<double> ref;
};

/// Cache of SRTemperatureEntry for up to MAX temperatures (as the Python port: 64), plus a work buffer.
struct SRTemperatureCache {
    static constexpr size_t MAX = 64;
    std::vector<SRTemperatureEntry> entries;
    size_t next = 0;            // slot replaced next once the cache is full (oldest first)
    std::vector<double> work;
    const SRTemperatureEntry& get(const SRSystem& sys, double T_K);
};

/// x: species mole fractions (NK).
void sr_terms(const SRSystem& sys, double T_K, const double* x, SRTemperatureCache& cache, SRTerms& out);

// ---------------------------------------------------------------------------------------------------- MR
struct MRState {
    MatrixD BAC, CAC, omega, omega2, Cnac1, Cnac2;   // (NGI, NGI) cation i <-> anion j
    MatrixD bnc, cnc, omegaNC;                       // (NGN, NGI) main group <-> cation
    MatrixD bna, cna, omegaNA;                       // (NGN, NGI) main group <-> anion
    std::vector<double> Qcca;                        // (NGI, NGI, NGI)
    MatrixD Rcc;                                     // (NGI, NGI)
    bool QccaInteract = false, RccInteract = false;
    // composition-independent maps
    MatrixD A;                                       // (n_neutral, NGN) subgroup counts of the neutrals
    std::vector<double> mw;                          // (NGN) subgroup molar masses [kg/mol]
    double qcca(int i, int j, int k) const { return Qcca[(static_cast<size_t>(i) * ngi + j) * ngi + k]; }
    int ngi = 0, ngn = 0;
};

MRState build_mr_state(const Mixture& mixture);

struct MRTerms {
    std::vector<double> ln_gamma_neutral;   // (n_neutral)
    std::vector<double> ln_gamma_cation;    // (NGI)
    std::vector<double> ln_gamma_anion;     // (NGI)
    double tmolal = 0.0;
};

/// Reusable temporaries of mr_terms (sized on first use, so repeated calls do not allocate).
struct MRWork {
    std::vector<double> sub_x, mg_x, mg_mk, mwx, Bca, Cnca, BSca, CSca, Bkc, Bka, BSkc, BSka, SumBm, SumBcx, SumBax,
        SumCBca, SumABca, gk;
};

void mr_terms(const Mixture& mixture, const MRState& st, const double* cation_z, const double* anion_z,
              const double* smc, const double* sma, const double* xn, double si, double sum_ion_molalities,
              double mean_solvent_mw, MRTerms& out, MRWork& work);

}  // namespace aiomfac
