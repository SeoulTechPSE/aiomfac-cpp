// Dissociation equilibria: bisulfate (aiomfac_py/dissociation.py), bicarbonate and joint bisulfate+bicarbonate
// (carbonate.py). The multivariate solves use MINPACK hybrd / lmdif (vendored cminpack), the routines behind
// scipy.optimize.root(method="hybr"/"lm") used by the Python port.
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

#include "aiomfac/activity_model.hpp"
#include "aiomfac/params.hpp"

extern "C" {
#include "cminpack.h"
}

namespace aiomfac {

namespace {
constexpr double DEPS = std::numeric_limits<double>::epsilon();
constexpr double T0 = 298.15;
constexpr double MOLAR_MASS_HSO4 = 0.097071;
constexpr double C1 = 2.63468e-01, C2 = 2.63204e-01, C3 = 1.72067, C4 = 7.30039e01, C5 = 7.45718e-01;
constexpr double DH0 = -1.8554748598e4, CP0 = -2.05594443486e2, DCPDT = -9.94992864240e-1;
constexpr double FE1 = 1.0 / 8.314472;
constexpr double FE2 = DH0 - CP0 * T0 + 0.5 * DCPDT * T0 * T0;
constexpr double FE3 = 1.0 / T0;
constexpr double FE4 = CP0 - DCPDT * T0;

/// Brent's method (aiomfac_py.numerics.brent_root, same iteration).
double brent_root(const std::function<double(double)>& f, double a, double b, double xtol = 1e-14,
                  double rtol = 4e-16, int maxiter = 200) {
    double fa = f(a), fb = f(b);
    if (fa == 0.0) return a;
    if (fb == 0.0) return b;
    if (fa * fb > 0.0) throw std::invalid_argument("brent_root: root is not bracketed by [a, b]");
    if (std::fabs(fa) < std::fabs(fb)) {
        std::swap(a, b);
        std::swap(fa, fb);
    }
    double c = a, fc = fa, d = 0.0;
    bool have_d = false, mflag = true;
    for (int it = 0; it < maxiter; ++it) {
        if (fb == 0.0 || std::fabs(b - a) < xtol + rtol * std::fabs(b)) return b;
        double s;
        if (fa != fc && fb != fc)
            s = a * fb * fc / ((fa - fb) * (fa - fc)) + b * fa * fc / ((fb - fa) * (fb - fc)) +
                c * fa * fb / ((fc - fa) * (fc - fb));
        else
            s = b - fb * (b - a) / (fb - fa);
        double lo = (3.0 * a + b) / 4.0, hi = b;
        if (lo > hi) std::swap(lo, hi);
        bool bad = !(lo <= s && s <= hi);
        if (mflag)
            bad = bad || std::fabs(s - b) >= std::fabs(b - c) / 2.0;
        else
            bad = bad || std::fabs(s - b) >= std::fabs(c - d) / 2.0;
        if (mflag && have_d && std::fabs(b - c) < xtol) bad = true;
        if (!mflag && have_d && std::fabs(c - d) < xtol) bad = true;
        if (bad) {
            s = (a + b) / 2.0;
            mflag = true;
        } else {
            mflag = false;
        }
        double fs = f(s);
        d = c;
        have_d = true;
        c = b;
        fc = fb;
        if (fa * fs < 0.0) {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }
        if (std::fabs(fa) < std::fabs(fb)) {
            std::swap(a, b);
            std::swap(fa, fb);
        }
    }
    return b;
}

/// total ln(gamma) of an ion on the molality basis from the three range terms
inline double ln_g_cation(const RangeTerms& t, int nn, int i) {
    return t.mr.ln_gamma_cation[i] + t.sr.ln_gamma_sr[nn + i] + t.lr.ln_gamma_cation[i] - t.mr.tmolal;
}
inline double ln_g_anion(const RangeTerms& t, int nn, int nc, int i) {
    return t.mr.ln_gamma_anion[i] + t.sr.ln_gamma_sr[nn + nc + i] + t.lr.ln_gamma_anion[i] - t.mr.tmolal;
}

// ---- MINPACK wrappers reproducing scipy.optimize.root(method="hybr"/"lm") calls -----------------------------
using Residual = std::function<void(const double*, double*)>;

int hybrd_cb(void* p, int, const double* x, double* fvec, int) {
    (*static_cast<const Residual*>(p))(x, fvec);
    return 0;
}
int lmdif_cb(void* p, int, int, const double* x, double* fvec, int) {
    (*static_cast<const Residual*>(p))(x, fvec);
    return 0;
}

/// scipy root(method="hybr", options={"xtol": xtol, "maxfev": maxfev}); x is overwritten with sol.x
void root_hybr(const Residual& f, int n, double* x, double xtol, int maxfev) {
    std::vector<double> fvec(n), diag(n), fjac(static_cast<size_t>(n) * n), r(n * (n + 1) / 2), qtf(n),
        wa1(n), wa2(n), wa3(n), wa4(n);
    int nfev = 0;
    hybrd(hybrd_cb, const_cast<Residual*>(&f), n, x, fvec.data(), xtol, maxfev, n - 1, n - 1, DEPS, diag.data(), 1,
          100.0, 0, &nfev, fjac.data(), n, r.data(), static_cast<int>(r.size()), qtf.data(), wa1.data(), wa2.data(),
          wa3.data(), wa4.data());
}

/// scipy root(method="lm", options={"xtol", "ftol", "maxiter"}) (leastsq with gtol = 0)
void root_lm(const Residual& f, int n, double* x, double xtol, double ftol, int maxfev) {
    std::vector<double> fvec(n), diag(n), fjac(static_cast<size_t>(n) * n), qtf(n), wa1(n), wa2(n), wa3(n), wa4(n);
    std::vector<int> ipvt(n);
    int nfev = 0;
    lmdif(lmdif_cb, const_cast<Residual*>(&f), n, n, x, fvec.data(), ftol, xtol, 0.0, maxfev, DEPS, diag.data(), 1,
          100.0, 0, &nfev, fjac.data(), n, ipvt.data(), qtf.data(), wa1.data(), wa2.data(), wa3.data(), wa4.data());
}

double abs_sum(const std::vector<double>& v) {
    double s = 0.0;
    for (double d : v) s += std::fabs(d);
    return s;
}

/// The multistart loop shared by both carbonate solvers: hybr from 7 scaled starts, then lm if all failed.
std::pair<std::vector<double>, double> multistart(const Residual& residual, const std::vector<double>& x0) {
    const int n = static_cast<int>(x0.size());
    std::vector<double> best_x, fv(n), x(n);
    double best_rn = 0.0;
    bool have = false;
    for (double scale : {1.0, 0.3, 3.0, 0.05, 20.0, 0.01, 100.0}) {
        for (int i = 0; i < n; ++i) x[i] = x0[i] + std::log(scale);
        root_hybr(residual, n, x.data(), 1e-13, 20000);
        residual(x.data(), fv.data());
        double rn = abs_sum(fv);
        if (!have || rn < best_rn) {
            best_x = x;
            best_rn = rn;
            have = true;
        }
        if (rn < 1e-6) break;
    }
    if (best_rn >= 1e-6) {
        for (double scale : {1.0, 0.3, 3.0, 0.05, 20.0}) {
            for (int i = 0; i < n; ++i) x[i] = x0[i] + std::log(scale);
            root_lm(residual, n, x.data(), 1e-14, 1e-14, 20000);
            residual(x.data(), fv.data());
            double rn = abs_sum(fv);
            if (rn < best_rn) {
                best_x = x;
                best_rn = rn;
            }
            if (rn < 1e-6) break;
        }
    }
    return {best_x, best_rn};
}

std::vector<double> ion_molar_masses(const Mixture& m, bool cations) {
    std::vector<double> v(m.ngi, 0.0);
    if (cations)
        for (int k = 0; k < m.sr.n_cation; ++k) v[k] = data::SMWC[m.sr.cations[k] - 201] * 1.0e-3;
    else
        for (int k = 0; k < m.sr.n_anion; ++k) v[k] = data::SMWA[m.sr.anions[k] - 241] * 1.0e-3;
    return v;
}

double poly_k(double T, const double (&f)[5]) {
    return f[0] + f[1] * T + f[2] / T + f[3] * std::log(T) + f[4] / (T * T);
}
const double FA[5] = {-8.204327e02, -1.4027266e-01, 5.027549e04, 1.268339e02, -3.879660e06};
const double FB[5] = {-2.484192e02, -7.489962e-02, 1.186243e04, 3.892561e01, -1.297999e06};
const double FD[4] = {-1.4816780e02, 8.933802e-01, -2.332199e-03, 2.146860e-06};

}  // namespace

// ============================================================================================================ bisulfate
double ln_k_hso4_at_t(double T_K) {
    const double T = std::min(std::max(T_K, 180.0), 473.0);
    return -4.54916799587 - FE1 * (FE2 * (1.0 / T - FE3) - FE4 * std::log(T / T0) - 0.5 * DCPDT * (T - T0));
}

BisulfateResult solve_bisulfate(ActivityModel& model, double T_K, const std::vector<double>& xn,
                                const std::vector<double>& smc, const std::vector<double>& sma, int idx_h,
                                int idx_hso4, int idx_so4) {
    const double m_h_max = smc[idx_h] + sma[idx_hso4];
    const double m_sulf_max = sma[idx_hso4] + sma[idx_so4];
    const double m_hso4_max = sma[idx_hso4] + std::min(smc[idx_h], sma[idx_so4]);
    const double m_hso4_min = 0.0;
    const double mscale0 = 1.0e-3 * DEPS;
    if (m_hso4_max <= mscale0) return {smc[idx_h], sma[idx_hso4], sma[idx_so4], -9.999999};
    const double ln_k = ln_k_hso4_at_t(T_K);
    const int nn = model.mixture().n_neutral, nc = model.mixture().sr.n_cation;

    std::vector<double> smc_t, sma_t, x;
    RangeTerms terms;
    double last_h = 0.0, last_hso4 = 0.0, last_sulf = 0.0;
    auto diff_k = [&](double m_hso4_trial) {
        const double mscale = 1.0e-3 * DEPS;
        double m_hso4 = std::min(std::max(m_hso4_trial, m_hso4_min), m_hso4_max);
        sma_t = sma;
        smc_t = smc;
        if (m_hso4 < mscale) m_hso4 += std::min(mscale - m_hso4, m_hso4_max - m_hso4);
        sma_t[idx_hso4] = m_hso4;
        double m_h = std::max(m_h_max - m_hso4, 0.0);
        if (m_h < mscale) {
            double madd = mscale - m_h;
            if (m_hso4 - madd > m_hso4_min) {
                m_hso4 -= madd;
                sma_t[idx_hso4] = m_hso4;
                m_h += madd;
            }
        }
        smc_t[idx_h] = m_h;
        double m_sulf = std::max(m_sulf_max - m_hso4, 0.0);
        if (m_sulf < mscale) {
            double madd = mscale - m_sulf;
            if (m_hso4 - madd > m_hso4_min) {
                m_hso4 -= madd;
                sma_t[idx_hso4] = m_hso4;
                m_sulf += madd;
            }
        }
        sma_t[idx_so4] = m_sulf;
        model.x_from_molalities(xn.data(), smc_t.data(), sma_t.data(), x);
        model.lr_mr_sr(T_K, smc_t.data(), sma_t.data(), xn.data(), x.data(), terms);
        const double ln_k_bisulf = ln_g_cation(terms, nn, idx_h) + ln_g_anion(terms, nn, nc, idx_so4) -
                                   ln_g_anion(terms, nn, nc, idx_hso4);
        double ratio = m_hso4 > 0.0 ? (m_h * m_sulf / m_hso4) : (DEPS / std::max(m_hso4, DEPS));
        ratio = std::max(ratio, DEPS);
        last_h = m_h;
        last_hso4 = m_hso4;
        last_sulf = m_sulf;
        return ln_k_bisulf + std::log(ratio) - ln_k;
    };

    double lo = std::max(m_hso4_min, mscale0), hi = m_hso4_max - mscale0;
    if (hi <= lo) {
        lo = m_hso4_min;
        hi = m_hso4_max;
    }
    const int n = 8;
    std::array<double, n> grid{}, vals{};
    if (lo <= 0.0) {   // np.geomspace
        const double g0 = std::log10(std::max(lo, m_hso4_max * 1e-8)), g1 = std::log10(hi);
        for (int i = 0; i < n; ++i) grid[i] = std::pow(10.0, g0 + (g1 - g0) * i / (n - 1));
        grid[0] = std::max(lo, m_hso4_max * 1e-8);
        grid[n - 1] = hi;
    } else {           // np.linspace
        const double step = (hi - lo) / (n - 1);
        for (int i = 0; i < n; ++i) grid[i] = lo + i * step;
        grid[n - 1] = hi;
    }
    for (int i = 0; i < n; ++i) vals[i] = diff_k(grid[i]);
    bool found = false;
    double root = 0.0;
    for (int i = 0; i < n - 1; ++i) {
        if (vals[i] == 0.0) {
            root = grid[i];
            found = true;
            break;
        }
        if (vals[i] * vals[i + 1] < 0.0) {
            root = brent_root(diff_k, grid[i], grid[i + 1]);
            found = true;
            break;
        }
    }
    if (!found) {
        int im = 0;
        for (int i = 1; i < n; ++i)
            if (std::fabs(vals[i]) < std::fabs(vals[im])) im = i;
        root = grid[im];
    }
    diff_k(root);
    return {last_h, last_hso4, last_sulf, 1.0 - last_hso4 / m_hso4_max};
}

// ============================================================================================================ carbonate
double ln_k1_hco3_at_t(double T_K) { return poly_k(T_K, FA); }
double ln_k2_hco3_at_t(double T_K) { return poly_k(T_K, FB); }
double ln_kw_at_t(double T_K) { return FD[0] + FD[1] * T_K + FD[2] * T_K * T_K + FD[3] * T_K * T_K * T_K; }

double gamma_co2_mr(const Mixture& m, const double* smc, const double* sma) {
    double sc = 0.0, sa = 0.0;
    for (int k = 0; k < m.sr.n_cation; ++k) sc += smc[k] * data::lambdaIN[m.sr.cations[k] - 201];
    for (int k = 0; k < m.sr.n_anion; ++k) sa += sma[k] * data::lambdaIN[m.sr.anions[k] - 201];
    return 2.0 * sc + 2.0 * sa;
}

namespace {

/// Common state evaluation of both carbonate residuals: ion molalities and ln(gamma) from molar amounts.
struct CarbEval {
    std::vector<double> mol_neutral, smc_t, sma_t, smc_m, sma_m, xn, x;
    RangeTerms terms;
    double solvmass = 0.0;
};

}  // namespace

CarbonateResult solve_carbonate(ActivityModel& model, double T_K, const std::vector<double>& wtf0,
                                const std::vector<double>& smc, const std::vector<double>& sma, int idx_h, int idx_oh,
                                int idx_hco3, int idx_carb, int idx_co2) {
    const Mixture& m = model.mixture();
    const int nn = m.n_neutral, nc = m.sr.n_cation, ngi = m.ngi;
    const double* Mmass = m.mmass.data();
    double swn = 0.0;
    for (int i = 0; i < nn; ++i) swn += wtf0[i];
    const double n_h2o_init = wtf0[0] / (swn * Mmass[0]);
    std::vector<double> mol_neutral_init(nn);
    for (int i = 0; i < nn; ++i) mol_neutral_init[i] = wtf0[i] / (swn * Mmass[i]);
    const double n_co2_init = mol_neutral_init[idx_co2];
    const double n_oh_init = sma[idx_oh];
    double sum_cat = 0.0;
    for (double v : smc) sum_cat += v;
    const double r = std::min(3.5 * sum_cat / n_h2o_init, 0.98);
    const double n_oh_max = r * n_h2o_init + n_oh_init;
    const double n_h_max = smc[idx_h] + sma[idx_hco3] + 2.0 * n_co2_init + (n_oh_max - n_oh_init);
    const double n_carb_max = sma[idx_carb] + sma[idx_hco3] + n_co2_init;
    if (n_carb_max <= DEPS)
        return {sma[idx_hco3], sma[idx_carb], n_co2_init, sma[idx_oh], smc[idx_h], mol_neutral_init, 0.0};

    const double ln_k1 = ln_k1_hco3_at_t(T_K), ln_k2 = ln_k2_hco3_at_t(T_K), ln_kw = ln_kw_at_t(T_K);
    const std::vector<double> smw_c = ion_molar_masses(m, true), smw_a = ion_molar_masses(m, false);
    CarbEval ev;
    Residual residual = [&](const double* lv, double* d) {
        double v[5];
        for (int i = 0; i < 5; ++i) v[i] = std::exp(std::min(std::max(lv[i], -700.0), 700.0));
        const double n_hco3 = v[0], n_carb = v[1], n_co2 = v[2], n_oh = v[3], n_h = v[4];
        ev.mol_neutral = mol_neutral_init;
        ev.mol_neutral[0] = std::max(n_h2o_init + (n_co2 - n_co2_init) - (n_oh - n_oh_init), DEPS);
        ev.mol_neutral[idx_co2] = n_co2;
        double solvmass = 0.0, nsum = 0.0;
        for (int i = 0; i < nn; ++i) {
            solvmass += ev.mol_neutral[i] * Mmass[i];
            nsum += ev.mol_neutral[i];
        }
        ev.smc_t = smc;
        ev.sma_t = sma;
        ev.smc_t[idx_h] = n_h;
        ev.sma_t[idx_hco3] = n_hco3;
        ev.sma_t[idx_carb] = n_carb;
        ev.sma_t[idx_oh] = n_oh;
        ev.xn.resize(nn);
        for (int i = 0; i < nn; ++i) ev.xn[i] = ev.mol_neutral[i] / nsum;
        ev.smc_m.resize(ngi);
        ev.sma_m.resize(ngi);
        for (int i = 0; i < ngi; ++i) {
            ev.smc_m[i] = ev.smc_t[i] / solvmass;
            ev.sma_m[i] = ev.sma_t[i] / solvmass;
        }
        model.x_from_molalities(ev.xn.data(), ev.smc_m.data(), ev.sma_m.data(), ev.x);
        model.lr_mr_sr(T_K, ev.smc_m.data(), ev.sma_m.data(), ev.xn.data(), ev.x.data(), ev.terms);
        const RangeTerms& t = ev.terms;
        const double ln_g_h = ln_g_cation(t, nn, idx_h);
        const double ln_g_hco3 = ln_g_anion(t, nn, nc, idx_hco3);
        const double ln_g_carb = ln_g_anion(t, nn, nc, idx_carb);
        const double ln_g_oh = ln_g_anion(t, nn, nc, idx_oh);
        const double ln_g_co2 = gamma_co2_mr(m, ev.smc_m.data(), ev.sma_m.data());
        const double ln_g_water = t.sr.ln_gamma_sr[0] + t.mr.ln_gamma_neutral[0] + t.lr.ln_gamma_neutral[0];
        const double x_water = ev.x[0];
        const double m_h = ev.smc_m[idx_h], m_hco3 = ev.sma_m[idx_hco3], m_carb = ev.sma_m[idx_carb],
                     m_oh = ev.sma_m[idx_oh];
        const double m_co2 = ev.mol_neutral[idx_co2] / solvmass;
        d[0] = (ln_g_h + ln_g_hco3 - ln_g_co2 - ln_g_water) + std::log(std::max(m_h * m_hco3 / (m_co2 * x_water), 1e-300)) - ln_k1;
        d[1] = (ln_g_h + ln_g_carb - ln_g_hco3) + std::log(std::max(m_h * m_carb / std::max(m_hco3, 1e-300), 1e-300)) - ln_k2;
        d[2] = (ln_g_h + ln_g_oh - ln_g_water) + std::log(std::max(m_h * m_oh / x_water, 1e-300)) - ln_kw;
        d[3] = 1.0e2 * (n_h_max - n_hco3 - n_h - 2.0 * n_co2 - n_oh_max + n_oh);
        d[4] = 1.0e2 * (n_carb_max - n_hco3 - n_carb - n_co2);
    };

    const double n_hco3_0 = 0.13 * std::min(n_h_max, n_carb_max);
    const double n_carb_0 = 0.6 * n_carb_max;
    const double n_co2_0 = std::max(1.0e-5 * n_carb_max, 1e-12);
    const double n_oh_0 = std::max(2.0e-5 * n_oh_max, 1e-12);
    const double n_h_0 = n_hco3_0 + 2.0 * n_carb_0 + n_oh_0;
    std::vector<double> x0 = {std::log(std::max(n_hco3_0, 1e-12)), std::log(std::max(n_carb_0, 1e-12)),
                              std::log(n_co2_0), std::log(n_oh_0), std::log(std::max(n_h_0, 1e-12))};
    auto best = multistart(residual, x0);
    double v[5];
    for (int i = 0; i < 5; ++i) v[i] = std::exp(best.first[i]);
    std::vector<double> mol_neutral = mol_neutral_init;
    mol_neutral[0] = std::max(n_h2o_init + (v[2] - n_co2_init) - (v[3] - n_oh_init), DEPS);
    mol_neutral[idx_co2] = v[2];
    return {v[0], v[1], v[2], v[3], v[4], mol_neutral, best.second};
}

CarbSulfResult solve_carb_sulf(ActivityModel& model, double T_K, const std::vector<double>& wtf0,
                               const std::vector<double>& smc_in, const std::vector<double>& sma_in, int idx_h,
                               int idx_oh, int idx_hco3, int idx_carb, int idx_hso4, int idx_so4, int idx_co2,
                               int idx_ca) {
    const Mixture& m = model.mixture();
    const int nn = m.n_neutral, nc = m.sr.n_cation, ngi = m.ngi;
    const double* Mmass = m.mmass.data();
    double swn = 0.0;
    for (int i = 0; i < nn; ++i) swn += wtf0[i];
    const double n_h2o_init = wtf0[0] / (swn * Mmass[0]);
    std::vector<double> mol_neutral_init(nn);
    for (int i = 0; i < nn; ++i) mol_neutral_init[i] = wtf0[i] / (swn * Mmass[i]);
    const double n_co2_init = mol_neutral_init[idx_co2];
    const double n_oh_init = sma_in[idx_oh], n_hco3_init = sma_in[idx_hco3], n_carb_init = sma_in[idx_carb];
    std::vector<double> smc = smc_in, sma = sma_in;
    double n_hso4_init = sma[idx_hso4], n_sulf_init = sma[idx_so4], n_h_init = smc[idx_h];

    bool ca_precipitated = false;
    const bool has_ca = idx_ca >= 0;
    double n_ca_result = 0.0;
    if (has_ca) {
        n_ca_result = smc[idx_ca];
        // _precipitate_ca_sulfate
        double n_ca_new = n_ca_result, n_hso4_new = n_hso4_init, n_sulf_new = n_sulf_init, n_h_delta = 0.0;
        const double n_sulf_max0 = n_hso4_init + n_sulf_init;
        if (n_sulf_max0 > 0.0) {
            if (n_ca_result < n_sulf_max0) {
                n_ca_new = 0.0;
                n_sulf_new = n_sulf_init + n_hso4_init - n_ca_result;
            } else {
                const double res = std::min(1.0e-5 * n_sulf_max0, 1.0e3 * DEPS);
                n_ca_new = n_ca_result - n_sulf_max0 + res;
                n_sulf_new = res;
            }
            n_hso4_new = 0.0;
            n_h_delta = n_hso4_init;
        }
        if (n_h_delta != 0.0 || n_hso4_new != n_hso4_init) ca_precipitated = true;
        smc[idx_ca] = n_ca_new;
        n_ca_result = n_ca_new;
        n_hso4_init = n_hso4_new;
        n_sulf_init = n_sulf_new;
        n_h_init = n_h_init + n_h_delta;
    }

    double sum_cat = 0.0;
    for (double v : smc) sum_cat += v;
    const double r = std::min(3.5 * sum_cat / n_h2o_init, 0.98);
    const double n_oh_max = r * n_h2o_init + n_oh_init;
    const double n_sulf_max = n_hso4_init + n_sulf_init;
    const double n_h_max = n_h_init + n_hco3_init + 2.0 * n_co2_init + (n_oh_max - n_oh_init) + n_hso4_init;
    const double n_carb_max = n_carb_init + n_hco3_init + n_co2_init;
    if (n_carb_max <= DEPS)
        return {n_hco3_init, n_carb_init, n_co2_init, n_oh_init, n_hso4_init, n_h_init, n_sulf_init,
                mol_neutral_init, has_ca, n_ca_result, ca_precipitated, 0.0};

    if (n_sulf_max <= 1e-8 * std::max({n_carb_max, n_h_max, 1e-30})) {
        std::vector<double> smc2 = smc, sma2 = sma;
        smc2[idx_h] = n_h_init + n_hso4_init;
        sma2[idx_hso4] = 0.0;
        sma2[idx_so4] = n_sulf_max;
        CarbonateResult cr = solve_carbonate(model, T_K, wtf0, smc2, sma2, idx_h, idx_oh, idx_hco3, idx_carb, idx_co2);
        return {cr.n_hco3, cr.n_carb, cr.n_co2, cr.n_oh, 0.0, cr.n_h, n_sulf_max, cr.mol_neutral,
                has_ca, n_ca_result, ca_precipitated, cr.residual_norm};
    }

    const double ln_k1 = ln_k1_hco3_at_t(T_K), ln_k2 = ln_k2_hco3_at_t(T_K), ln_kw = ln_kw_at_t(T_K);
    const double ln_k_hso4 = ln_k_hso4_at_t(T_K);
    const std::vector<double> smw_c = ion_molar_masses(m, true), smw_a = ion_molar_masses(m, false);
    const double bnd[6] = {n_carb_max, n_carb_max, n_carb_max, n_oh_max, n_sulf_max, n_h_max};
    double ln_hi[6];
    for (int i = 0; i < 6; ++i) ln_hi[i] = std::log(bnd[i] * 10.0 + 1e-300);
    const double ln_lo = std::log(DEPS);

    CarbEval ev;
    Residual residual = [&](const double* lv, double* d) {
        double v[6];
        for (int i = 0; i < 6; ++i) v[i] = std::exp(std::min(std::max(lv[i], ln_lo), ln_hi[i]));
        const double n_hco3 = v[0], n_carb = v[1], n_co2 = v[2], n_oh = v[3];
        const double n_hso4 = std::min(v[4], n_sulf_max), n_h = v[5];
        const double n_sulf = n_sulf_max - n_hso4;
        ev.mol_neutral = mol_neutral_init;
        ev.mol_neutral[0] = std::max(n_h2o_init + (n_co2 - n_co2_init) - (n_oh - n_oh_init), DEPS);
        ev.mol_neutral[idx_co2] = n_co2;
        double solvmass = 0.0, nsum = 0.0;
        for (int i = 0; i < nn; ++i) {
            solvmass += ev.mol_neutral[i] * Mmass[i];
            nsum += ev.mol_neutral[i];
        }
        ev.smc_t = smc;
        ev.sma_t = sma;
        ev.smc_t[idx_h] = n_h;
        ev.sma_t[idx_hco3] = n_hco3;
        ev.sma_t[idx_carb] = n_carb;
        ev.sma_t[idx_oh] = n_oh;
        ev.sma_t[idx_hso4] = n_hso4;
        ev.sma_t[idx_so4] = n_sulf;
        ev.xn.resize(nn);
        for (int i = 0; i < nn; ++i) ev.xn[i] = ev.mol_neutral[i] / nsum;
        ev.smc_m.resize(ngi);
        ev.sma_m.resize(ngi);
        for (int i = 0; i < ngi; ++i) {
            ev.smc_m[i] = ev.smc_t[i] / solvmass;
            ev.sma_m[i] = ev.sma_t[i] / solvmass;
        }
        model.x_from_molalities(ev.xn.data(), ev.smc_m.data(), ev.sma_m.data(), ev.x);
        model.lr_mr_sr(T_K, ev.smc_m.data(), ev.sma_m.data(), ev.xn.data(), ev.x.data(), ev.terms);
        const RangeTerms& t = ev.terms;
        const double ln_g_h = ln_g_cation(t, nn, idx_h);
        const double ln_g_hco3 = ln_g_anion(t, nn, nc, idx_hco3);
        const double ln_g_carb = ln_g_anion(t, nn, nc, idx_carb);
        const double ln_g_oh = ln_g_anion(t, nn, nc, idx_oh);
        const double ln_g_hso4 = ln_g_anion(t, nn, nc, idx_hso4);
        const double ln_g_so4 = ln_g_anion(t, nn, nc, idx_so4);
        const double ln_g_co2 = gamma_co2_mr(m, ev.smc_m.data(), ev.sma_m.data());
        const double ln_g_water = t.sr.ln_gamma_sr[0] + t.mr.ln_gamma_neutral[0] + t.lr.ln_gamma_neutral[0];
        const double x_water = ev.x[0];
        const double m_h = ev.smc_m[idx_h], m_hco3 = ev.sma_m[idx_hco3], m_carb = ev.sma_m[idx_carb],
                     m_oh = ev.sma_m[idx_oh], m_hso4 = ev.sma_m[idx_hso4], m_sulf = ev.sma_m[idx_so4];
        const double m_co2 = ev.mol_neutral[idx_co2] / solvmass;
        d[0] = (ln_g_h + ln_g_hco3 - ln_g_co2 - ln_g_water) + std::log(std::max(m_h * m_hco3 / (m_co2 * x_water), 1e-300)) - ln_k1;
        d[1] = (ln_g_h + ln_g_carb - ln_g_hco3) + std::log(std::max(m_h * m_carb / std::max(m_hco3, 1e-300), 1e-300)) - ln_k2;
        d[2] = (ln_g_h + ln_g_oh - ln_g_water) + std::log(std::max(m_h * m_oh / x_water, 1e-300)) - ln_kw;
        d[3] = (ln_g_h + ln_g_so4 - ln_g_hso4) + std::log(std::max(m_h * m_sulf / std::max(m_hso4, 1e-300), 1e-300)) - ln_k_hso4;
        d[4] = 1.0e2 * (n_carb_max - n_hco3 - n_carb - n_co2);
        d[5] = 1.0e2 * (n_h_max - n_hco3 - n_h - 2.0 * n_co2 - n_hso4 - n_oh_max + n_oh);
    };

    const double n_hco3_max_var = std::min(n_h_max, n_carb_max);
    const double n_co2_max_var = std::min(0.5 * n_h_max, n_carb_max);
    double sum_ion_m = 0.0;
    for (double v : smc) sum_ion_m += v;
    for (double v : sma) sum_ion_m += v;
    double alpha_hso4_pred;
    if (sum_ion_m > 0.0 && n_sulf_max > 0.0) {
        const double mf = 2.0 * n_sulf_max / sum_ion_m;
        double wf = n_sulf_max * MOLAR_MASS_HSO4 / (n_sulf_max * MOLAR_MASS_HSO4 + mf * wtf0[0] / swn);
        wf = std::min(std::max(wf, DEPS), 1.0 - DEPS);
        alpha_hso4_pred = 1.0 - 1.0 / std::pow(1.0 + (std::pow(wf, -C1) - std::pow(wf, -C2)), C4) +
                          C3 * std::pow(wf, C5) * std::pow(1.0 - wf, 1.75);
        alpha_hso4_pred = std::min(std::max(alpha_hso4_pred, DEPS), 1.0 - DEPS);
    } else {
        alpha_hso4_pred = 1.0 - DEPS;
    }
    const double n_hco3_0 = std::max(1.60e-6 * n_hco3_max_var, 1e-12);
    const double n_carb_0 = std::max(3.0 * DEPS * n_carb_max, 1e-12);
    const double n_co2_0 = std::max(0.9999 * n_co2_max_var, 1e-12);
    const double n_oh_0 = std::max(30.0 * DEPS * n_oh_max, 1e-12);
    const double n_sulf_0 = alpha_hso4_pred * n_sulf_max;
    const double n_hso4_0 = std::max(n_sulf_max - n_sulf_0, 1e-12);
    const double n_h_0 = std::max(n_hco3_0 + 2.0 * n_carb_0 + n_oh_0 + n_hso4_0 + 2.0 * n_sulf_0, 1e-12);
    std::vector<double> x0 = {std::log(n_hco3_0), std::log(n_carb_0), std::log(n_co2_0),
                              std::log(n_oh_0),   std::log(n_hso4_0), std::log(n_h_0)};
    auto best = multistart(residual, x0);
    double v[6];
    for (int i = 0; i < 6; ++i) v[i] = std::exp(std::min(std::max(best.first[i], ln_lo), ln_hi[i]));
    const double n_hso4 = std::min(v[4], n_sulf_max);
    std::vector<double> mol_neutral = mol_neutral_init;
    mol_neutral[0] = std::max(n_h2o_init + (v[2] - n_co2_init) - (v[3] - n_oh_init), DEPS);
    mol_neutral[idx_co2] = v[2];
    return {v[0], v[1], v[2], v[3], n_hso4, v[5], n_sulf_max - n_hso4, mol_neutral,
            has_ca, n_ca_result, ca_precipitated, best.second};
}

}  // namespace aiomfac
