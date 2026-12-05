// Solid-liquid equilibrium solver: port of aiomfac_py/sle.py (see sle.hpp). The code follows the Python module
// statement by statement, including its warm starts, so that the same call sequence reproduces its iterates; the
// Python semantics that matter for that are emulated explicitly (builtin min/max with NaN, math.log / math.exp
// errors, numpy's pairwise sum, scipy.optimize.brentq raising on NaN and on non-convergence).
#include "aiomfac/sle.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

#include <Eigen/Dense>

#include "aiomfac/linprog.hpp"
#include "aiomfac/optimize.hpp"
#include "pyemu.hpp"

namespace aiomfac {

namespace {

using namespace pyemu;

/// numpy.geomspace(start, stop, num)
Vec geomspace(double start, double stop, int num) {
    const double ls = std::log10(start), le = std::log10(stop);
    Vec y(num);
    const double step = (le - ls) / (num - 1);
    for (int i = 0; i < num; ++i) y[i] = i * step + ls;
    y[num - 1] = le;
    for (int i = 0; i < num; ++i) y[i] = std::pow(10.0, y[i]);
    y[0] = start;
    y[num - 1] = stop;
    return y;
}

double lookup(const NamedValues& d, const std::string& k, double dflt) {
    for (const auto& kv : d)
        if (kv.first == k) return kv.second;
    return dflt;
}

bool contains(const IVec& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }
bool contains(const std::vector<std::string>& v, const std::string& x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

std::vector<Component> aq_components(const std::vector<std::string>& ions) {
    if (contains(ions, "HSO4-"))
        throw std::invalid_argument(
            "pass the stoichiometric ions H+ and SO4-- instead of HSO4- (bisulfate is speciated internally)");
    const bool carb = contains(ions, "CO3--");
    if (carb && !contains(ions, "H+"))
        throw std::invalid_argument("a carbonate system needs H+ as the (sign-free) proton-excess component");
    const bool acid = contains(ions, "H+") && contains(ions, "SO4--") && !carb;
    std::vector<std::string> model_ions = ions;
    if (acid) model_ions.push_back("HSO4-");
    if (carb) {
        model_ions.push_back("HCO3-");
        model_ions.push_back("OH-");
        if (contains(ions, "SO4--")) model_ions.push_back("HSO4-");
    }
    std::vector<std::string> cats, ans;
    for (const auto& i : model_ions) (ion_info(i).charge > 0 ? cats : ans).push_back(i);
    if (cats.empty() || ans.empty()) throw std::invalid_argument("need at least one cation and one anion");
    std::vector<std::pair<std::string, std::string>> pairs;
    for (const auto& c : cats) pairs.emplace_back(c, ans[0]);
    for (size_t a = 1; a < ans.size(); ++a) pairs.emplace_back(cats[0], ans[a]);
    std::vector<Component> comps{{1, "Water", {{16, 1}}}};
    int k = 2;
    for (const auto& p : pairs) {
        const IonInfo &ci = ion_info(p.first), &ai = ion_info(p.second);
        const int zc = ci.charge, za = -ai.charge, g = gcd(zc, za);
        comps.push_back({k++, p.first + p.second, {{ci.subgroup, za / g}, {ai.subgroup, zc / g}}});
    }
    return comps;
}

bool is_water_failure(const std::exception& e) {
    // the exceptions sle.AqueousIons.solve_water turns into "None": ValueError, OverflowError, ZeroDivisionError
    return dynamic_cast<const std::invalid_argument*>(&e) || dynamic_cast<const std::domain_error*>(&e) ||
           dynamic_cast<const std::overflow_error*>(&e);
}

}  // namespace

// =====================================================================================================================
// feeds, modes
// =====================================================================================================================
const std::map<std::string, std::vector<std::pair<std::string, int>>>& salt_ions() {
    static const std::map<std::string, std::vector<std::pair<std::string, int>>> m = {
        {"NaCl", {{"Na+", 1}, {"Cl-", 1}}},
        {"KCl", {{"K+", 1}, {"Cl-", 1}}},
        {"NH4Cl", {{"NH4+", 1}, {"Cl-", 1}}},
        {"NaNO3", {{"Na+", 1}, {"NO3-", 1}}},
        {"KNO3", {{"K+", 1}, {"NO3-", 1}}},
        {"NH4NO3", {{"NH4+", 1}, {"NO3-", 1}}},
        {"Na2SO4", {{"Na+", 2}, {"SO4--", 1}}},
        {"K2SO4", {{"K+", 2}, {"SO4--", 1}}},
        {"(NH4)2SO4", {{"NH4+", 2}, {"SO4--", 1}}},
        {"MgCl2", {{"Mg++", 1}, {"Cl-", 2}}},
        {"Mg(NO3)2", {{"Mg++", 1}, {"NO3-", 2}}},
        {"MgSO4", {{"Mg++", 1}, {"SO4--", 1}}},
        {"CaCl2", {{"Ca++", 1}, {"Cl-", 2}}},
        {"Ca(NO3)2", {{"Ca++", 1}, {"NO3-", 2}}},
        {"CaSO4", {{"Ca++", 1}, {"SO4--", 1}}},
        {"H2SO4", {{"H+", 2}, {"SO4--", 1}}},
        {"NH4HSO4", {{"NH4+", 1}, {"H+", 1}, {"SO4--", 1}}},
        {"(NH4)3H(SO4)2", {{"NH4+", 3}, {"H+", 1}, {"SO4--", 2}}},
        {"NaHSO4", {{"Na+", 1}, {"H+", 1}, {"SO4--", 1}}},
        {"KHSO4", {{"K+", 1}, {"H+", 1}, {"SO4--", 1}}},
    };
    return m;
}

std::map<std::string, double> feed_from_salts(const NamedValues& salts) {
    std::map<std::string, double> b;
    for (const auto& s : salts)
        for (const auto& in : salt_ions().at(s.first)) b[in.first] += in.second * s.second;
    return b;
}

KMode kmode_from_string(const std::string& mode) {
    if (mode.empty() || mode == "None") return KMode::Default;
    if (mode == "fitted") return KMode::Fitted;
    if (mode == "anchored") return KMode::Anchored;
    if (mode == "thermo") return KMode::Thermo;
    throw std::invalid_argument("unknown mode '" + mode + "'");
}

// =====================================================================================================================
// AqueousIons
// =====================================================================================================================
AqueousIons::AqueousIons(const std::vector<std::string>& ions_, double M_cap_)
    : N(static_cast<int>(ions_.size())), ions(ions_), M_cap(M_cap_),
      model_(aq_components(ions_), contains(ions_, "CO3--")) {
    carb_ = contains(ions, "CO3--");
    acid_ = contains(ions, "H+") && contains(ions, "SO4--") && !carb_;
    const Mixture& mx = model_.mixture();
    ngi_ = mx.ngi;
    nc_ = mx.n_cation();
    for (const auto& ion : ions) {
        const IonInfo& ii = ion_info(ion);
        pos_.emplace_back(ii.charge > 0, ii.charge > 0 ? mx.cat_index.at(ii.subgroup) : mx.an_index.at(ii.subgroup));
    }
    auto idx_of = [this](const std::string& s) {
        return static_cast<int>(std::find(ions.begin(), ions.end(), s) - ions.begin());
    };
    if (acid_) {
        ih_ = mx.cat_index.at(ion_info("H+").subgroup);
        iso_ = mx.an_index.at(ion_info("SO4--").subgroup);
        ihs_ = mx.an_index.at(ion_info("HSO4-").subgroup);
        kh_ = idx_of("H+");
        kso_ = idx_of("SO4--");
    }
    if (carb_) {
        ih_ = mx.cat_index.at(ion_info("H+").subgroup);
        kh_ = idx_of("H+");
        kc_ = idx_of("CO3--");
        ico3_ = mx.an_index.at(ion_info("CO3--").subgroup);
        ihco3_ = mx.an_index.at(ion_info("HCO3-").subgroup);
        ioh_ = mx.an_index.at(ion_info("OH-").subgroup);
        if (contains(ions, "SO4--")) {
            ks_ = idx_of("SO4--");
            iso_ = mx.an_index.at(ion_info("SO4--").subgroup);
            ihs_ = mx.an_index.at(ion_info("HSO4-").subgroup);
        }
    }
    free_h_row = carb_ ? kh_ : -1;
    for (const auto& i : ions) charge.push_back(ion_info(i).charge);
    smc_.assign(ngi_, 0.0);
    sma_.assign(ngi_, 0.0);
}

void AqueousIons::terms(double T) {
    model_.x_from_molalities(xn_.data(), smc_.data(), sma_.data(), x_);
    model_.lr_mr_sr(T, smc_.data(), sma_.data(), xn_.data(), x_.data(), rt_);
}

double AqueousIons::gam_prime(bool is_cat, int idx) const {
    const MRTerms& mr = rt_.mr;
    const SRTerms& sr = rt_.sr;
    const LRTerms& lr = rt_.lr;
    if (is_cat) return mr.ln_gamma_cation[idx] + sr.ln_gamma_sr[1 + idx] + lr.ln_gamma_cation[idx] - mr.tmolal;
    return mr.ln_gamma_anion[idx] + sr.ln_gamma_sr[1 + nc_ + idx] + lr.ln_gamma_anion[idx] - mr.tmolal;
}

void AqueousIons::speciate(double mh, double ms, double T, double& xh_out) {
    const double K = py_exp(ln_k_hso4_at_t(T));
    const double xmax = py_min(mh, ms);
    double xh = have_x_last_ ? py_min(py_max(x_last_ * xmax / py_max(xmax_last_, 1.0e-300), 0.0), xmax) : 0.5 * xmax;
    xh = py_min(py_max(xh, 1.0e-12 * xmax), xmax * (1.0 - 1.0e-12));
    const double lo_b = 1.0e-12 * xmax, hi_b = xmax * (1.0 - 1.0e-12);
    bool have_prev = false;
    double x_prev = 0.0, f_prev = 0.0;
    const MRTerms& mr = rt_.mr;
    const SRTerms& sr = rt_.sr;
    const LRTerms& lr = rt_.lr;
    for (int it = 0; it < 80; ++it) {
        smc_[ih_] = mh - xh;
        sma_[ihs_] = xh;
        sma_[iso_] = ms - xh;
        terms(T);
        const double lg_h = mr.ln_gamma_cation[ih_] + sr.ln_gamma_sr[1 + ih_] + lr.ln_gamma_cation[ih_];
        const double lg_hs = mr.ln_gamma_anion[ihs_] + sr.ln_gamma_sr[1 + nc_ + ihs_] + lr.ln_gamma_anion[ihs_];
        const double lg_so = mr.ln_gamma_anion[iso_] + sr.ln_gamma_sr[1 + nc_ + iso_] + lr.ln_gamma_anion[iso_];
        const double q = K / py_exp(py_max(py_min(lg_h + lg_so - lg_hs - mr.tmolal, 50.0), -50.0));
        const double s_ = mh + ms + q;
        double g = 0.5 * (s_ - std::sqrt(py_max(s_ * s_ - 4.0 * mh * ms, 0.0)));
        g = py_min(py_max(g, lo_b), hi_b);
        const double f = g - xh;
        if (std::fabs(f) <= 1.0e-10 * xmax) {
            xh = g;
            break;
        }
        double xn;
        if (have_prev && std::fabs(f - f_prev) > 1.0e-300 && it >= 2) {
            const double xs = xh - f * (xh - x_prev) / (f - f_prev);
            xn = (lo_b < xs && xs < hi_b) ? xs : g;
        } else {
            xn = g;
        }
        x_prev = xh;
        f_prev = f;
        have_prev = true;
        xh = xn;
    }
    x_last_ = xh;
    xmax_last_ = xmax;
    have_x_last_ = true;
    xh_out = xh;
}

void AqueousIons::speciate_carb(const double* m, double T, std::vector<double>& ln_a, double& ln_w) {
    const double CT = m[kc_], P = m[kh_];
    const double ST = ks_ >= 0 ? m[ks_] : 0.0;
    const double K1 = py_exp(ln_k1_hco3_at_t(T)), K2 = py_exp(ln_k2_hco3_at_t(T)), Kw = py_exp(ln_kw_at_t(T));
    const double K3 = ks_ >= 0 ? py_exp(ln_k_hso4_at_t(T)) : 0.0;
    double A1, A2, Aw, q;
    if (have_A_last_) {
        A1 = A_last_[0];
        A2 = A_last_[1];
        Aw = A_last_[2];
        q = A_last_[3];
    } else {
        A1 = K1;
        A2 = K2;
        Aw = Kw;
        q = K3;
    }
    bool have_lnh0 = have_lnh_last_;
    double lnh0 = lnh_last_;
    double lnh = 0, h = 0, co3 = 0, hso4 = 0, lgW = 0, xw = 0;
    const MRTerms& mr = rt_.mr;
    const SRTerms& sr = rt_.sr;
    const LRTerms& lr = rt_.lr;
    for (int it = 0; it < 60; ++it) {
        auto f = [&](double lnh_) {
            const double hh = py_exp(lnh_);
            const double den = 1.0 + A1 / hh + A1 * A2 / (hh * hh);
            double val = hh - Aw / hh + CT * (A1 / hh + 2.0) / den - P;
            if (ST > 0.0) val += ST * hh / (hh + q);
            return val;
        };
        double lo = std::log(1.0e-40), hi = std::log(1.0e4);
        if (have_lnh0) {
            const double a = lnh0 - 1.0, b = lnh0 + 1.0;
            if (f(a) < 0.0 && 0.0 < f(b)) {
                lo = a;
                hi = b;
            }
        }
        lnh = py_brentq(f, lo, hi, 1.0e-14, 1.0e-13);
        h = py_exp(lnh);
        const double den = 1.0 + A1 / h + A1 * A2 / (h * h);
        const double co2 = CT / den;
        const double hco3 = co2 * A1 / h;
        co3 = co2 * A1 * A2 / (h * h);
        const double oh = Aw / h;
        hso4 = ST > 0.0 ? ST * h / (h + q) : 0.0;
        smc_[ih_] = h;
        sma_[ico3_] = co3;
        sma_[ihco3_] = hco3;
        sma_[ioh_] = oh;
        if (ks_ >= 0) {
            sma_[iso_] = ST - hso4;
            sma_[ihs_] = hso4;
        }
        terms(T);
        const double lgH = gam_prime(true, ih_), lgHC = gam_prime(false, ihco3_), lgC = gam_prime(false, ico3_),
                     lgOH = gam_prime(false, ioh_);
        const double lgCO2 = gamma_co2_mr(model_.mixture(), smc_.data(), sma_.data());
        lgW = mr.ln_gamma_neutral[0] + sr.ln_gamma_sr[0] + lr.ln_gamma_neutral[0];
        xw = x_[0];
        const double nA1 = xw * py_exp(py_log(K1) - (lgH + lgHC - lgCO2 - lgW));
        const double nA2 = py_exp(py_log(K2) - (lgH + lgC - lgHC));
        const double nAw = xw * py_exp(py_log(Kw) - (lgH + lgOH - lgW));
        double nq = q;
        if (ks_ >= 0) {
            const double lg_h = mr.ln_gamma_cation[ih_] + sr.ln_gamma_sr[1 + ih_] + lr.ln_gamma_cation[ih_];
            const double lg_hs = mr.ln_gamma_anion[ihs_] + sr.ln_gamma_sr[1 + nc_ + ihs_] + lr.ln_gamma_anion[ihs_];
            const double lg_so = mr.ln_gamma_anion[iso_] + sr.ln_gamma_sr[1 + nc_ + iso_] + lr.ln_gamma_anion[iso_];
            nq = K3 / py_exp(py_max(py_min(lg_h + lg_so - lg_hs - mr.tmolal, 50.0), -50.0));
        }
        const double e1 = std::fabs(py_log(nA1 / A1)), e2 = std::fabs(py_log(nA2 / A2)),
                     e3 = std::fabs(py_log(nAw / Aw)), e4 = ks_ >= 0 ? std::fabs(py_log(nq / q)) : 0.0;
        const double err = py_max(py_max(py_max(e1, e2), e3), e4);
        A1 = nA1;
        A2 = nA2;
        Aw = nAw;
        q = nq;
        lnh0 = lnh;
        have_lnh0 = true;
        if (err < 1.0e-11) break;
    }
    A_last_[0] = A1;
    A_last_[1] = A2;
    A_last_[2] = Aw;
    A_last_[3] = q;
    have_A_last_ = true;
    lnh_last_ = lnh;
    have_lnh_last_ = true;
    ln_a.assign(N, 0.0);
    for (int k = 0; k < N; ++k) {
        double v;
        if (k == kh_)
            v = h;
        else if (k == kc_)
            v = co3;
        else if (ks_ >= 0 && k == ks_)
            v = ST - hso4;
        else
            v = m[k];
        ln_a[k] = gam_prime(pos_[k].first, pos_[k].second) + std::log(py_max(v, 1.0e-300));
    }
    ln_w = lgW + py_log(xw);
}

void AqueousIons::ln_a_aw(const double* m, double T, std::vector<double>& out, double& ln_w) {
    if (!carb_) {
        ln_gamma_aw(m, T, out, ln_w);
        for (int k = 0; k < N; ++k) out[k] += std::log(m[k]);
        return;
    }
    ++n_eval;
    std::fill(smc_.begin(), smc_.end(), 0.0);
    std::fill(sma_.begin(), sma_.end(), 0.0);
    for (int k = 0; k < N; ++k) (pos_[k].first ? smc_ : sma_)[pos_[k].second] = m[k];
    speciate_carb(m, T, out, ln_w);
}

void AqueousIons::ln_gamma_aw(const double* m, double T, std::vector<double>& out, double& ln_w) {
    if (carb_) {
        ln_a_aw(m, T, out, ln_w);
        for (int k = 0; k < N; ++k) out[k] -= std::log(py_max(std::fabs(m[k]), 1.0e-300));
        return;
    }
    ++n_eval;
    std::fill(smc_.begin(), smc_.end(), 0.0);
    std::fill(sma_.begin(), sma_.end(), 0.0);
    for (int k = 0; k < N; ++k) (pos_[k].first ? smc_ : sma_)[pos_[k].second] = m[k];
    double corr_h = 0.0, corr_so = 0.0;
    if (acid_ && m[kh_] > 0.0 && m[kso_] > 0.0) {
        const double mh_t = m[kh_], mso_t = m[kso_];
        double xh;
        speciate(mh_t, mso_t, T, xh);
        corr_h = py_log(py_max(mh_t - xh, 1.0e-300) / mh_t);
        corr_so = py_log(py_max(mso_t - xh, 1.0e-300) / mso_t);
    } else {
        terms(T);
    }
    const MRTerms& mr = rt_.mr;
    ln_w = mr.ln_gamma_neutral[0] + rt_.sr.ln_gamma_sr[0] + rt_.lr.ln_gamma_neutral[0] + py_log(x_[0]);
    out.assign(N, 0.0);
    for (int k = 0; k < N; ++k) out[k] = gam_prime(pos_[k].first, pos_[k].second);
    if (corr_h != 0.0 || corr_so != 0.0) {
        out[kh_] += corr_h;
        out[kso_] += corr_so;
    }
}

WaterState AqueousIons::solve_water(const std::vector<double>& n, double T, double ln_rh, const double* lnM_guess,
                                    bool clip) {
    Vec absn(n.size());
    for (size_t i = 0; i < n.size(); ++i) absn[i] = std::fabs(n[i]);
    const double S = np_sum(absn);
    Vec m(n.size()), tmp;
    auto g = [&](double lnM) {
        const double M = py_exp(lnM);
        if (S == 0.0) throw std::domain_error("float division by zero");
        const double f = M / S;
        for (size_t i = 0; i < n.size(); ++i) m[i] = n[i] * f;
        double lw;
        ln_gamma_aw(m.data(), T, tmp, lw);
        return lw - ln_rh;
    };
    WaterState ws;
    double lnM;
    try {
        double lo = std::log(1.0e-3), hi = std::log(M_cap);
        if (lnM_guess) {
            const double a = *lnM_guess - 0.25, b = *lnM_guess + 0.25;
            const double ga = g(a), gb = g(b);
            if (ga > 0 && 0 > gb) {
                lo = a;
                hi = b;
            } else if (ga <= 0) {
                const double glo = g(lo);
                if (glo < 0) return ws;
                hi = a;
            } else {
                const double ghi = g(hi);
                if (ghi > 0) return ws;
                lo = b;
            }
        } else {
            if (g(lo) < 0) return ws;
            if (g(hi) > 0) {
                if (!clip) return ws;
                const double M = M_cap;
                const double f = M / S;
                for (size_t i = 0; i < n.size(); ++i) m[i] = n[i] * f;
                double lw;
                ln_a_aw(m.data(), T, ws.ln_a, lw);
                ws.ok = true;
                ws.w = S / M;
                ws.lnM = hi;
                ws.clipped = true;
                ws.excess = lw - ln_rh;
                return ws;
            }
        }
        lnM = py_brentq(g, lo, hi, 1.0e-13, 1.0e-13);
    } catch (const std::exception& e) {
        if (is_water_failure(e)) return ws;
        throw;
    }
    const double M = py_exp(lnM);
    const double f = M / S;
    for (size_t i = 0; i < n.size(); ++i) m[i] = n[i] * f;
    double lw;
    ln_a_aw(m.data(), T, ws.ln_a, lw);
    ws.ok = true;
    ws.w = S / M;
    ws.lnM = lnM;
    return ws;
}

// =====================================================================================================================
// SLESolver
// =====================================================================================================================
SLESolver::SLESolver(const std::vector<std::string>& ions, const std::optional<std::vector<std::string>>& solids,
                     KMode mode, double M_cap)
    : M_cap_(M_cap), mode_(mode) {
    for (const auto& i : ions) {
        std::vector<std::string> parts;
        if (i == "HSO4-")
            parts = {"H+", "SO4--"};
        else if (i == "HCO3-")
            parts = {"H+", "CO3--"};
        else if (i == "OH-")
            parts = {"H+"};
        else
            parts = {i};
        for (const auto& j : parts)
            if (!contains(ions_, j)) ions_.push_back(j);
    }
    if (contains(ions_, "CO3--") && !contains(ions_, "H+")) ions_.push_back("H+");
    carb_ = contains(ions_, "CO3--");
    if (solids) {
        for (const auto& k : *solids) solids_.push_back(&solid(k));
    } else {
        for (const Solid& s : aiomfac::solids()) {
            bool sub = true;
            for (const auto& in : s.ions) sub = sub && contains(ions_, in.first);
            if (sub) solids_.push_back(&s);
        }
    }
    const int N = static_cast<int>(ions_.size()), J = static_cast<int>(solids_.size());
    for (const auto& i : ions_) ion_info(i);   // KeyError for an unknown ion
    V_.assign(N, Vec(J, 0.0));
    for (int j = 0; j < J; ++j)
        for (const auto& in : solids_[j]->ions) {
            const auto it = std::find(ions_.begin(), ions_.end(), in.first);
            if (it == ions_.end()) throw std::invalid_argument("solid " + solids_[j]->key + " needs ion " + in.first);
            V_[it - ions_.begin()][j] = in.second;
        }
    for (const Solid* s : solids_) hyd_.push_back(s->h_eff());
    for (const auto& i : ions_) z_.push_back(ion_info(i).charge);
}

std::vector<std::string> SLESolver::solid_keys() const {
    std::vector<std::string> k;
    for (const Solid* s : solids_) k.push_back(s->key);
    return k;
}

AqueousIons& SLESolver::aq_for(const IVec& ion_idx) {
    auto it = aq_.find(ion_idx);
    if (it == aq_.end()) {
        std::vector<std::string> names;
        for (int i : ion_idx) names.push_back(ions_[i]);
        it = aq_.emplace(ion_idx, std::make_unique<AqueousIons>(names, M_cap_)).first;
    }
    return *it->second;
}

Vec SLESolver::vec(const std::map<std::string, double>& feed_in) const {
    std::map<std::string, double> feed = feed_in;
    auto get = [&feed](const std::string& k) {
        const auto it = feed.find(k);
        return it == feed.end() ? 0.0 : it->second;
    };
    if (feed.count("HSO4-") || feed.count("HCO3-") || feed.count("OH-")) {
        if (feed.count("HSO4-")) {
            const double nb = feed["HSO4-"];
            feed.erase("HSO4-");
            feed["H+"] = get("H+") + nb;
            feed["SO4--"] = get("SO4--") + nb;
        }
        if (feed.count("HCO3-")) {
            const double nb = feed["HCO3-"];
            feed.erase("HCO3-");
            feed["H+"] = get("H+") + nb;
            feed["CO3--"] = get("CO3--") + nb;
        }
        if (feed.count("OH-")) {
            const double nb = feed["OH-"];
            feed.erase("OH-");
            feed["H+"] = get("H+") - nb;
        }
    }
    for (const auto& kv : feed)
        if (!contains(ions_, kv.first))
            throw std::out_of_range("feed contains ion '" + kv.first + "' that is not in the solver's ion set");
    Vec b;
    for (const auto& i : ions_) b.push_back(get(i));
    return b;
}

SLESolver::Mat SLESolver::gas_matrix(const std::vector<std::string>& gk) const {
    Mat G(ions_.size(), Vec(gk.size(), 0.0));
    for (size_t k = 0; k < gk.size(); ++k) {
        const Gas& g = gas(gk[k]);
        for (const auto& in : g.ions) {
            const auto it = std::find(ions_.begin(), ions_.end(), in.first);
            if (it == ions_.end())
                throw std::out_of_range("gas " + gk[k] + " needs ion '" + in.first +
                                        "', which is not in the solver's ion set");
            G[it - ions_.begin()][k] = in.second;
        }
    }
    return G;
}

SLEResult SLESolver::solve(const std::map<std::string, double>& feed, double T_K, double rh, const NamedValues& p_gas,
                           bool warm, double tol, int max_outer, int max_newton) {
    if (!(0.0 < rh && rh < 1.0)) throw std::invalid_argument("rh must be in (0, 1)");
    const Vec bfull = vec(feed);
    std::vector<bool> neg(bfull.size());
    bool anyneg = false;
    for (size_t i = 0; i < bfull.size(); ++i) neg[i] = bfull[i] < 0.0;
    if (carb_ && contains(ions_, "H+")) neg[std::find(ions_.begin(), ions_.end(), "H+") - ions_.begin()] = false;
    for (bool b : neg) anyneg = anyneg || b;
    if (anyneg) throw std::invalid_argument("feed amounts must be non-negative");
    std::vector<std::string> gk;
    Vec lnp;
    for (const auto& kv : p_gas) {
        gk.push_back(kv.first);
        lnp.push_back(py_log(kv.second));
    }
    SLEResult res = solve_vec(bfull, T_K, rh, gk, lnp, warm, tol, max_outer, max_newton);
    res.feed.clear();
    for (size_t i = 0; i < ions_.size(); ++i)
        if (bfull[i] > 0) res.feed.emplace_back(ions_[i], bfull[i]);
    return res;
}

std::optional<SLEResult> SLESolver::closed_dry(const Vec& bfull, const std::vector<std::string>& gk, const Mat& G,
                                               double T, double rh, double n_air, double P, const Vec& gt0) {
    const int K = static_cast<int>(gk.size()), Nall = static_cast<int>(ions_.size());
    std::vector<bool> present(Nall);
    for (int i = 0; i < Nall; ++i) {
        bool p = bfull[i] != 0.0;
        for (int k = 0; k < K; ++k) p = p || (G[i][k] != 0.0);
        present[i] = p;
    }
    IVec ion_idx, sol_idx;
    for (int i = 0; i < Nall; ++i)
        if (present[i]) ion_idx.push_back(i);
    for (int j = 0; j < static_cast<int>(solids_.size()); ++j) {
        bool ok = true;
        for (int i = 0; i < Nall; ++i)
            if (!present[i] && V_[i][j] != 0) ok = false;
        if (ok) sol_idx.push_back(j);
    }
    const double scale = abs_max(bfull);
    const int N = static_cast<int>(ion_idx.size()), J = static_cast<int>(sol_idx.size());
    Vec b(N);
    for (int i = 0; i < N; ++i) b[i] = bfull[ion_idx[i]] / scale;
    const double n_air_s = n_air / scale;
    Mat Vs(N, Vec(J)), Gr(N, Vec(K));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < J; ++j) Vs[i][j] = V_[ion_idx[i]][sol_idx[j]];
        for (int k = 0; k < K; ++k) Gr[i][k] = G[ion_idx[i]][k];
    }
    Vec lnk(J), lnKg(K), c(J);
    for (int j = 0; j < J; ++j) lnk[j] = solids_[sol_idx[j]]->ln_k(T, mode_);
    for (int k = 0; k < K; ++k) {
        const Gas& g = gas(gk[k]);
        lnKg[k] = g.ln_k(T) - g.h * py_log(rh);
    }
    for (int j = 0; j < J; ++j) c[j] = lnk[j] - hyd_[sol_idx[j]] * py_log(rh);
    if (J == 0) return std::nullopt;

    struct GasState {
        Vec q, g;
        double S;
    };
    auto gas_of = [&](const Vec& y) {
        GasState s;
        s.q.resize(K);
        for (int k = 0; k < K; ++k) {
            double v = 0.0;
            for (int i = 0; i < N; ++i) v += Gr[i][k] * y[i];
            s.q[k] = std::exp(v - lnKg[k]) / P;
        }
        s.S = np_sum(s.q);
        s.g.resize(K);
        for (int k = 0; k < K; ++k) s.g[k] = n_air_s * s.q[k] / (1.0 - s.S);
        return s;
    };

    // starting point: relaxed LP
    Vec g0(K), cost(J + K);
    for (int k = 0; k < K; ++k) g0[k] = std::max(gt0[k] / scale, 1.0e-6);
    const double g0sum = np_sum(g0);
    for (int j = 0; j < J; ++j) cost[j] = c[j];
    for (int k = 0; k < K; ++k) cost[J + k] = lnKg[k] + std::log(std::max(g0[k] / (n_air_s + g0sum), 1.0e-30) * P);
    DenseMatrix Aeq(N, J + K);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < J; ++j) Aeq(i, j) = Vs[i][j];
        for (int k = 0; k < K; ++k) Aeq(i, J + k) = Gr[i][k];
    }
    const LinprogResult lp = linprog(cost, DenseMatrix(0, J + K), {}, Aeq, b, Vec(J + K, 0.0), Vec(J + K, LP_INF));
    if (lp.status != 0) return std::nullopt;
    Vec y = lp.eqlin_marginals;
    IVec A;
    for (int j = 0; j < J; ++j)
        if (lp.x[j] > 1.0e-12) A.push_back(j);
    Vec u(J, 0.0);
    for (int j : A) u[j] = lp.x[j];

    auto resid = [&](const Vec& yy, const Vec& uu, const GasState& gs, const IVec& AA) {
        Vec F;
        for (int j : AA) {
            double v = 0.0;
            for (int i = 0; i < N; ++i) v += Vs[i][j] * yy[i];
            F.push_back(v - c[j]);
        }
        for (int i = 0; i < N; ++i) {
            double v = b[i];
            double s1 = 0.0;
            for (int j : AA) s1 += Vs[i][j] * uu[j];
            double s2 = 0.0;
            for (int k = 0; k < K; ++k) s2 += Gr[i][k] * gs.g[k];
            v = v - s1 - s2;
            F.push_back(v);
        }
        return F;
    };
    auto norm2 = [](const Vec& v) { return std::sqrt(dot(v, v)); };

    std::set<IVec> seen;
    bool finished = false;
    for (int outer = 0; outer < 60; ++outer) {
        IVec key = A;
        std::sort(key.begin(), key.end());
        if (seen.count(key) && outer > 5) return std::nullopt;
        seen.insert(key);
        const int nA = static_cast<int>(A.size());
        bool ok = false;
        for (int it = 0; it < 80; ++it) {
            const GasState gs = gas_of(y);
            const Vec F = resid(y, u, gs, A);
            if (abs_max(F) < 1.0e-11) {
                ok = true;
                break;
            }
            // dg = n_air (lam / (1 - S) + q lam.sum(0) / (1 - S)^2),  lam = q_k G_k
            std::vector<Vec> lam(K, Vec(N));
            for (int k = 0; k < K; ++k)
                for (int i = 0; i < N; ++i) lam[k][i] = gs.q[k] * Gr[i][k];
            Vec lsum(N, 0.0);
            for (int i = 0; i < N; ++i) {
                Vec col(K);
                for (int k = 0; k < K; ++k) col[k] = lam[k][i];
                lsum[i] = np_sum(col);
            }
            std::vector<Vec> dg(K, Vec(N));
            const double oms = 1.0 - gs.S;
            for (int k = 0; k < K; ++k)
                for (int i = 0; i < N; ++i)
                    dg[k][i] = n_air_s * (lam[k][i] / oms + gs.q[k] * lsum[i] / (oms * oms));
            std::vector<Vec> M(N, Vec(N, 0.0));
            for (int i = 0; i < N; ++i)
                for (int l = 0; l < N; ++l) {
                    double v = 0.0;
                    for (int k = 0; k < K; ++k) v += Gr[i][k] * dg[k][l];
                    M[i][l] = v;
                }
            std::vector<Vec> Jm(nA + N, Vec(N + nA, 0.0));
            for (int a = 0; a < nA; ++a)
                for (int i = 0; i < N; ++i) {
                    Jm[a][i] = Vs[i][A[a]];
                    Jm[nA + i][N + a] = -Vs[i][A[a]];
                }
            for (int i = 0; i < N; ++i)
                for (int l = 0; l < N; ++l) Jm[nA + i][l] = -M[i][l];
            Vec mF(F.size());
            for (size_t i = 0; i < F.size(); ++i) mF[i] = -F[i];
            Vec dz = lstsq(Jm, mF);
            const double mx = abs_max(Vec(dz.begin(), dz.begin() + N));
            if (mx > 5.0)
                for (double& v : dz) v = v * (5.0 / mx);
            double t = 1.0;
            const double nF = norm2(F);
            Vec yn, un;
            bool brk = false;
            while (t > 1.0e-4) {
                yn = y;
                for (int i = 0; i < N; ++i) yn[i] = y[i] + t * dz[i];
                const GasState gn = gas_of(yn);
                if (gn.S < 0.5) {
                    un = u;
                    for (int a = 0; a < nA; ++a) un[A[a]] = u[A[a]] + t * dz[N + a];
                    const Vec Fn = resid(yn, un, gn, A);
                    if (norm2(Fn) < nF * (1.0 - 1.0e-4 * t) || norm2(Fn) < 1.0e-13) {
                        brk = true;
                        break;
                    }
                }
                t *= 0.5;
            }
            if (!brk) return std::nullopt;
            y = yn;
            u = un;
        }
        if (!ok) return std::nullopt;
        IVec negs;
        for (int j : A)
            if (u[j] < -1.0e-14) negs.push_back(j);
        if (!negs.empty()) {
            int jn = negs[0];
            for (int j : negs)
                if (u[j] < u[jn]) jn = j;
            A.erase(std::find(A.begin(), A.end(), jn));
            u[jn] = 0.0;
            continue;
        }
        Vec viol(J);
        for (int j = 0; j < J; ++j) {
            double v = 0.0;
            for (int i = 0; i < N; ++i) v += Vs[i][j] * y[i];
            viol[j] = v - c[j];
        }
        IVec cand;
        for (int j = 0; j < J; ++j)
            if (!contains(A, j) && viol[j] > 1.0e-9) cand.push_back(j);
        if (!cand.empty()) {
            int jb = cand[0];
            for (int j : cand)
                if (viol[j] > viol[jb]) jb = j;
            A.push_back(jb);
            continue;
        }
        finished = true;
        break;
    }
    if (!finished) return std::nullopt;
    const GasState gs = gas_of(y);
    // stability of an aqueous phase against this dry state
    AqueousIons& aq = aq_for(ion_idx);
    Vec resid_ions(N);
    for (int i = 0; i < N; ++i) {
        double s2 = 0.0;
        for (int k = 0; k < K; ++k) s2 += Gr[i][k] * gs.g[k];
        resid_ions[i] = b[i] - s2;
    }
    const double rsum = np_sum(resid_ions);
    std::optional<Vec> q_feed;
    if (vmin(resid_ions) > 1.0e-12 && rsum > 0) {
        Vec qf(N);
        for (int i = 0; i < N; ++i) qf[i] = resid_ions[i] / rsum;
        q_feed = qf;
    }
    const double f_min = tangent_plane(aq, y, T, py_log(rh), q_feed ? &*q_feed : nullptr);
    if (f_min < -1.0e-9) return std::nullopt;
    SLEResult r;
    r.status = "dry";
    r.T_K = T;
    r.rh = rh;
    for (int i : ion_idx) r.ions.push_back(ions_[i]);
    for (int j = 0; j < J; ++j)
        if (u[j] > 1e-14) r.solids.emplace_back(solids_[sol_idx[j]]->key, u[j] * scale);
    for (int j = 0; j < J; ++j) {
        double v = 0.0;
        for (int i = 0; i < N; ++i) v += Vs[i][j] * y[i];
        r.si.emplace_back(solids_[sol_idx[j]]->key, v - c[j]);
    }
    for (int j : A) r.active.push_back(solids_[sol_idx[j]]->key);
    r.gibbs = dot(c, u) * scale;
    r.message = "closed dry state (solids + gas); no aqueous phase stable at this RH";
    for (int k = 0; k < K; ++k) {
        r.gas.emplace_back(gk[k], gs.g[k] * scale);
        r.p_gas.emplace_back(gk[k], P * gs.q[k]);
    }
    return r;
}

SLEResult SLESolver::solve_vec(const Vec& bfull, double T_K, double rh, const std::vector<std::string>& gk,
                               const Vec& lnp, bool warm, double tol, int max_outer, int max_newton,
                               const std::pair<double, double>* closed, const SLEResult* start) {
    Vec absb(bfull.size());
    for (size_t i = 0; i < bfull.size(); ++i) absb[i] = std::fabs(bfull[i]);
    if (std::fabs(dot(z_, bfull)) > 1.0e-8 * py_max(1.0, np_sum(absb)))
        throw std::invalid_argument("feed is not electroneutral");
    const Mat G = gas_matrix(gk);
    const int Nall = static_cast<int>(ions_.size()), K = static_cast<int>(gk.size());
    std::vector<bool> present(Nall);
    for (int i = 0; i < Nall; ++i) {
        bool p = bfull[i] != 0.0;
        for (int k = 0; k < K; ++k) p = p || (G[i][k] != 0.0);
        present[i] = p;
    }
    if (carb_) {
        const int ic = static_cast<int>(std::find(ions_.begin(), ions_.end(), "CO3--") - ions_.begin());
        if (present[ic]) present[std::find(ions_.begin(), ions_.end(), "H+") - ions_.begin()] = true;
    }
    IVec ion_idx, sol_idx;
    for (int i = 0; i < Nall; ++i)
        if (present[i]) ion_idx.push_back(i);
    if (ion_idx.empty()) throw std::invalid_argument("empty feed");
    for (int j = 0; j < static_cast<int>(solids_.size()); ++j) {
        bool ok = true;
        for (int i = 0; i < Nall; ++i)
            if (!present[i] && V_[i][j] != 0) ok = false;
        if (ok) sol_idx.push_back(j);
    }
    const double scale = abs_max(bfull);
    const int N = static_cast<int>(ion_idx.size()), Js = static_cast<int>(sol_idx.size());
    Vec b(N);
    for (int i = 0; i < N; ++i) b[i] = bfull[ion_idx[i]] / scale;
    Mat V(N, Vec(Js + K));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < Js; ++j) V[i][j] = V_[ion_idx[i]][sol_idx[j]];
        for (int k = 0; k < K; ++k) V[i][Js + k] = G[ion_idx[i]][k];
    }
    Vec lnk, hyd;
    for (int j : sol_idx) lnk.push_back(solids_[j]->ln_k(T_K, mode_));
    for (int k = 0; k < K; ++k) lnk.push_back(gas(gk[k]).ln_k(T_K) + lnp[k]);
    for (int j : sol_idx) hyd.push_back(hyd_[j]);
    for (int k = 0; k < K; ++k) hyd.push_back(gas(gk[k]).h);
    if (closed)
        closed_ = std::make_pair(closed->first / scale, closed->second);
    else
        closed_.reset();
    gcols_.clear();
    for (int k = 0; k < K; ++k) gcols_.push_back(Js + k);
    gnames_ = gk;
    if (start) {
        WarmStart w{ion_idx, sol_idx, {}, {}};
        for (int j : sol_idx) w.u0.push_back(lookup(start->solids, solids_[j]->key, 0.0) / scale);
        for (const auto& g : gk) w.u0.push_back(lookup(start->gas, g, 0.0) / scale);
        for (int k = 0; k < Js; ++k)
            if (w.u0[k] > 1.0e-14) w.S0.push_back(k);
        for (int gcol : gcols_) w.S0.push_back(gcol);
        warm_ = w;
    }
    SLEResult res;
    try {
        res = solve_reduced(b, V, lnk, hyd, ion_idx, sol_idx, T_K, py_log(rh), warm, tol, max_outer, max_newton);
    } catch (...) {
        closed_.reset();
        throw;
    }
    closed_.reset();
    res.feed.clear();
    for (int i = 0; i < Nall; ++i)
        if (bfull[i] != 0) res.feed.emplace_back(ions_[i], bfull[i]);
    for (auto& kv : res.solids) kv.second *= scale;
    for (auto& kv : res.aq_ions) kv.second *= scale;
    for (auto& kv : res.gas) kv.second *= scale;
    res.p_gas.clear();
    if (!closed) {
        for (int k = 0; k < K; ++k) res.p_gas.emplace_back(gk[k], std::exp(lnp[k]));
    } else {
        double ng = 0.0;
        for (const auto& kv : res.gas) ng += kv.second;
        for (const auto& kv : res.gas) res.p_gas.emplace_back(kv.first, closed->second * kv.second / (closed->first + ng));
    }
    res.water_kg *= scale;
    res.gibbs *= scale;
    return res;
}

SLEResult SLESolver::solve_closed(const std::map<std::string, double>& feed, const NamedValues& gas_total, double T_K,
                                  double rh, double n_air, double P_atm, double tol) {
    std::vector<std::string> gk;
    Vec gt0;
    for (const auto& kv : gas_total) {
        gk.push_back(kv.first);
        gt0.push_back(kv.second);
    }
    const int K = static_cast<int>(gk.size());
    const Mat G = gas_matrix(gk);
    Vec bfull = vec(feed);
    for (size_t i = 0; i < bfull.size(); ++i) {
        double s = 0.0;
        for (int k = 0; k < K; ++k) s += G[i][k] * gt0[k];
        bfull[i] += s;
    }
    const double scale = abs_max(bfull);

    std::optional<SLEResult> dry = closed_dry(bfull, gk, G, T_K, rh, n_air, P_atm, gt0);
    if (dry) {
        dry->feed.clear();
        for (size_t i = 0; i < ions_.size(); ++i)
            if (bfull[i] != 0) dry->feed.emplace_back(ions_[i], bfull[i]);
        return *dry;
    }
    fast_ = true;
    SLEResult res;
    try {
        warm_.reset();
        const double gsum = np_sum(gt0);
        Vec y(K);
        for (int k = 0; k < K; ++k) y[k] = std::max(gt0[k], 1.0e-12 * scale) / (n_air + gsum);
        std::optional<SLEResult> r0;
        bool found = false;
        for (int rep = 0; rep < 12; ++rep) {
            Vec lp(K);
            for (int k = 0; k < K; ++k) lp[k] = std::log(P_atm * y[k]);
            SLEResult r = solve_vec(bfull, T_K, rh, gk, lp, false, 1.0e-10, 80, 80);
            bool allpos = r.status != "failed";
            for (const auto& g : gk) allpos = allpos && lookup(r.gas, g, 0.0) > 0.0;
            r0 = r;
            if (allpos) {
                found = true;
                break;
            }
            for (double& v : y) v = v * 0.1;
        }
        if (!found) r0.reset();
        const std::pair<double, double> cl(n_air, P_atm);
        res = solve_vec(bfull, T_K, rh, gk, Vec(K, 0.0), r0.has_value(), tol * 1.0e-2, 80, 80, &cl,
                        r0 ? &*r0 : nullptr);
        if (res.status == "failed") {
            std::optional<SLEResult> fp = closed_fixed_point(bfull, gk, gt0, T_K, rh, n_air, P_atm, tol);
            if (fp) res = *fp;
        }
    } catch (...) {
        fast_ = false;
        throw;
    }
    fast_ = false;
    res.message = (res.message.empty() ? std::string() : res.message + " ") + "closed gas phase (ideal gas + air)";
    return res;
}

std::optional<SLEResult> SLESolver::closed_fixed_point(const Vec& bfull, const std::vector<std::string>& gk,
                                                       const Vec& gt0, double T_K, double rh, double n_air,
                                                       double P_atm, double tol) {
    const int K = static_cast<int>(gk.size());
    Vec y(K);
    const double gsum = np_sum(gt0);
    for (int k = 0; k < K; ++k) y[k] = gt0[k] / (n_air + gsum);
    const Mat G = gas_matrix(gk);
    Vec bfeed = bfull;
    for (size_t i = 0; i < bfeed.size(); ++i) {
        double s = 0.0;
        for (int k = 0; k < K; ++k) s += G[i][k] * gt0[k];
        bfeed[i] = bfull[i] - s;
    }
    for (int rep = 0; rep < 200; ++rep) {
        warm_.reset();
        Vec lp(K);
        for (int k = 0; k < K; ++k) lp[k] = std::log(P_atm * py_max(y[k], 1e-300));
        SLEResult res = solve_vec(bfeed, T_K, rh, gk, lp, false, 1.0e-10, 80, 80);
        if (res.status == "failed") return std::nullopt;
        Vec g(K);
        for (int k = 0; k < K; ++k) g[k] = gt0[k] + lookup(res.gas, gk[k], 0.0);
        for (double v : g)
            if (v <= 0.0) return std::nullopt;
        const double s = np_sum(g);
        Vec ynew(K), d(K);
        for (int k = 0; k < K; ++k) {
            ynew[k] = g[k] / (n_air + s);
            d[k] = std::fabs(ynew[k] - y[k]) / y[k];
        }
        if (vmax(d) < py_max(tol, 1e-9)) {
            res.gas.clear();
            res.p_gas.clear();
            for (int k = 0; k < K; ++k) {
                res.gas.emplace_back(gk[k], g[k]);
                res.p_gas.emplace_back(gk[k], P_atm * ynew[k]);
            }
            res.message = (res.message.empty() ? std::string() : res.message + " ") +
                          "[closed: fixed-point on gas pressures]";
            return res;
        }
        y = ynew;
    }
    return std::nullopt;
}

SLEResult SLESolver::solve_reduced(const Vec& b, const Mat& V, const Vec& lnk, const Vec& hyd, const IVec& ion_idx,
                                   const IVec& sol_idx, double T, double ln_rh, bool warm, double tol, int max_outer,
                                   int max_newton) {
    AqueousIons& aq = aq_for(ion_idx);
    const int N = static_cast<int>(V.size()), J = N ? static_cast<int>(V[0].size()) : 0;
    const IVec gc = gcols_;
    const int Js = J - static_cast<int>(gc.size());
    std::vector<std::string> ions_r, keys_r;
    for (int i : ion_idx) ions_r.push_back(ions_[i]);
    for (int j : sol_idx) keys_r.push_back(solids_[j]->key);
    Vec c(J);
    for (int j = 0; j < J; ++j) c[j] = lnk[j] - hyd[j] * ln_rh;
    const long ev0 = aq.n_eval;
    const double rh = std::exp(ln_rh);

    auto make = [&](const std::string& status, const Vec& u, const WaterState* st, const IVec& S, int nn, int no,
                    const std::string& msg) {
        SLEResult r;
        r.status = status;
        r.T_K = T;
        r.rh = rh;
        r.ions = ions_r;
        for (int j = 0; j < Js && j < static_cast<int>(u.size()); ++j)
            if (u[j] > 1e-14) r.solids.emplace_back(keys_r[j], u[j]);
        for (int j : S)
            if (j < Js) r.active.push_back(keys_r[j]);
        for (size_t k = 0; k < gc.size(); ++k) r.gas.emplace_back(gnames_[k], u[Js + k]);
        r.n_newton = nn;
        r.n_outer = no;
        r.message = msg;
        r.n_eval = aq.n_eval - ev0;
        if (!st) {
            r.gibbs = dot(c, u);
            return r;
        }
        Vec n_aq(N), si(J);
        for (int i = 0; i < N; ++i) {
            double v = 0.0;
            for (int j = 0; j < J; ++j) v += V[i][j] * u[j];
            n_aq[i] = b[i] - v;
        }
        for (int j = 0; j < J; ++j) {
            double v = 0.0;
            for (int i = 0; i < N; ++i) v += V[i][j] * st->ln_a[i];
            si[j] = v - c[j];
        }
        for (int i = 0; i < N; ++i) {
            r.aq_ions.emplace_back(ions_r[i], n_aq[i]);
            r.molality.emplace_back(ions_r[i], n_aq[i] / st->w);
            r.ln_a.emplace_back(ions_r[i], st->ln_a[i]);
        }
        r.water_kg = st->w;
        for (int j = 0; j < Js; ++j) r.si.emplace_back(keys_r[j], si[j]);
        Vec prod(N);
        for (int i = 0; i < N; ++i) prod[i] = n_aq[i] * st->ln_a[i];
        r.gibbs = np_sum(prod) + dot(c, u);
        return r;
    };
    auto status_of = [&](const Vec& u) {
        for (int j = 0; j < Js; ++j)
            if (u[j] > 1e-14) return std::string("solid+aqueous");
        return std::string("aqueous");
    };

    // ---- 0. no candidate solid: single aqueous phase
    if (J == 0) {
        const WaterState st = aq.solve_water(b, T, ln_rh);
        if (!st.ok) return make("failed", Vec(), nullptr, {}, 0, 0, "RH not reachable for the solid-free solution");
        return make("aqueous", Vec(), &st, {}, 0, 0, "");
    }
    // ---- 1. dry assemblage (LP) and stability of the aqueous phase
    std::optional<Vec> u_dry;
    if (fast_) {
        std::optional<WetOut> out = wet(aq, b, V, c, T, ln_rh, tol, max_outer, max_newton);
        if (!out) out = homotopy(aq, b, V, lnk, hyd, T, ln_rh, tol, max_outer, max_newton);
        if (!out) return make("failed", Vec(J, 0.0), nullptr, {}, 0, 0, "wet branch failed");
        return make(status_of(out->u), out->u, &out->st, out->S, out->n_newton, out->n_outer, "");
    }
    {
        DenseMatrix Aeq(N, J);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < J; ++j) Aeq(i, j) = V[i][j];
        Vec lb(J, 0.0), ub(J, LP_INF);
        for (int j = Js; j < J; ++j) lb[j] = -LP_INF;
        const LinprogResult lp = linprog(c, DenseMatrix(0, J), {}, Aeq, b, lb, ub);
        if (lp.status == 3 && !gc.empty())
            return make("failed", Vec(J, 0.0), nullptr, {}, 0, 0,
                        "no equilibrium: the gas reservoir is supersaturated (solid growth is unbounded)");
        if (lp.status == 0) {
            Vec ud(J);
            for (int j = 0; j < J; ++j) ud[j] = j < Js ? py_max(lp.x[j], 0.0) : lp.x[j];
            // np.maximum(x, 0): NaN propagates; py_max(x, 0) returns x for NaN as well
            u_dry = ud;
            const Vec y = refine_dual(aq, b, V, c, Js, lp.eqlin_marginals, lp.fun, T, ln_rh);
            std::optional<Vec> qf;
            Vec absb(N);
            for (int i = 0; i < N; ++i) absb[i] = std::fabs(b[i]);
            if (aq.free_h_row >= 0) {
                const double s = py_max(np_sum(absb), 1e-300);
                Vec q(N);
                for (int i = 0; i < N; ++i) q[i] = b[i] / s;
                qf = q;
            } else if (vmin(b) >= 0) {
                const double s = py_max(np_sum(b), 1e-300);
                Vec q(N);
                for (int i = 0; i < N; ++i) q[i] = std::max(b[i], 0.0) / s;
                qf = q;
            }
            const double f_min = tangent_plane(aq, y, T, ln_rh, qf ? &*qf : nullptr);
            IVec sup;
            for (int j = 0; j < Js; ++j)
                if (ud[j] > 1e-12) sup.push_back(j);
            if (f_min >= -1.0e-9)
                return make("dry", ud, nullptr, sup, 0, 0, "aqueous phase unstable at this RH (all salts crystalline)");
        }
    }
    // ---- 2. wet branch
    std::optional<WetOut> out;
    if (warm && warm_ && warm_->ion_idx == ion_idx && warm_->sol_idx == sol_idx) {
        const Vec u0 = warm_->u0;
        const IVec S0 = warm_->S0;
        out = wet(aq, b, V, c, T, ln_rh, tol, max_outer, max_newton, &u0, &S0);
    }
    if (!out) out = wet(aq, b, V, c, T, ln_rh, tol, max_outer, max_newton);
    if (!out) out = homotopy(aq, b, V, lnk, hyd, T, ln_rh, tol, max_outer, max_newton);
    if (!out) {
        if (u_dry) {
            IVec sup;
            for (int j = 0; j < Js; ++j)
                if ((*u_dry)[j] > 1e-12) sup.push_back(j);
            return make("dry", *u_dry, nullptr, sup, 0, 0, "wet branch failed; dry LP assemblage returned");
        }
        return make("failed", Vec(J, 0.0), nullptr, {}, 0, 0, "no equilibrium found");
    }
    warm_ = WarmStart{ion_idx, sol_idx, out->u, out->S};
    return make(status_of(out->u), out->u, &out->st, out->S, out->n_newton, out->n_outer, "");
}

Vec SLESolver::refine_dual(AqueousIons& aq, const Vec& b, const Mat& V, const Vec& c, int Js, const Vec& y0,
                           double obj, double T, double ln_rh) {
    const int N = static_cast<int>(V.size()), J = N ? static_cast<int>(V[0].size()) : 0;
    try {
        for (int i = 0; i < N; ++i)
            if (i != aq.free_h_row && b[i] <= 0.0) return y0;
        if (static_cast<int>(b.size()) != N) return y0;
        const WaterState r = aq.solve_water(b, T, ln_rh);
        if (!r.ok) return y0;
        const Vec& ya = r.ln_a;
        Vec cost(2 * N, 0.0);
        for (int i = N; i < 2 * N; ++i) cost[i] = 1.0;
        DenseMatrix Aub(Js + 2 * N, 2 * N);
        Vec bub;
        for (int j = 0; j < Js; ++j) {
            for (int i = 0; i < N; ++i) Aub(j, i) = V[i][j];
            bub.push_back(c[j]);
        }
        for (int i = 0; i < N; ++i) {
            Aub(Js + i, i) = 1.0;
            Aub(Js + i, N + i) = -1.0;
            bub.push_back(ya[i]);
        }
        for (int i = 0; i < N; ++i) {
            Aub(Js + N + i, i) = -1.0;
            Aub(Js + N + i, N + i) = -1.0;
            bub.push_back(-ya[i]);
        }
        const int ng = J - Js;
        DenseMatrix Aeq(1 + ng, 2 * N);
        Vec beq{obj};
        for (int i = 0; i < N; ++i) Aeq(0, i) = b[i];
        for (int k = 0; k < ng; ++k) {
            for (int i = 0; i < N; ++i) Aeq(1 + k, i) = V[i][Js + k];
            beq.push_back(c[Js + k]);
        }
        Vec lb(2 * N, 0.0), ub(2 * N, LP_INF);
        for (int i = 0; i < N; ++i) lb[i] = -LP_INF;
        const LinprogResult out = linprog(cost, Aub, bub, Aeq, beq, lb, ub);
        if (out.status == 0) return Vec(out.x.begin(), out.x.begin() + N);
    } catch (const std::exception&) {
    }
    return y0;
}

std::optional<Vec> SLESolver::interior(Vec b, const Mat& G, bool positive, const std::vector<bool>* okrow) {
    const int N = static_cast<int>(G.size()), K = N ? static_cast<int>(G[0].size()) : 0;
    Vec cost(K + 1, 0.0);
    cost[K] = -1.0;
    std::vector<Vec> A;
    Vec bb;
    for (int i = 0; i < N; ++i) {
        if (okrow && !(*okrow)[i]) continue;
        Vec row(G[i]);
        row.push_back(1.0);
        A.push_back(row);
        bb.push_back(b[i]);
    }
    b = bb;
    const double bm = abs_max(b);
    const double bound = 20.0 * py_max(bm, 1e-300);
    const double lo = positive ? 1.0e-4 * bm : -bound;
    DenseMatrix Aub(static_cast<int>(A.size()), K + 1);
    for (int i = 0; i < Aub.rows; ++i)
        for (int j = 0; j <= K; ++j) Aub(i, j) = A[i][j];
    Vec lb(K + 1, lo), ub(K + 1, bound);
    lb[K] = -LP_INF;
    ub[K] = 1.0e-3 * bm;
    const LinprogResult out = linprog(cost, Aub, b, DenseMatrix(0, K + 1), {}, lb, ub);
    if (out.status != 0 || out.x[K] <= 1.0e-12 * bm) return std::nullopt;
    return Vec(out.x.begin(), out.x.begin() + K);
}

double SLESolver::tangent_plane(AqueousIons& aq, const Vec& y, double T, double ln_rh, const Vec* q_feed,
                                bool early_negative) {
    const Vec& z = aq.charge;
    const int N = aq.N;
    IVec cats, ans;
    for (int k = 0; k < N; ++k) {
        if (z[k] > 0) cats.push_back(k);
        if (z[k] < 0) ans.push_back(k);
    }
    std::vector<Vec> cols;
    for (int cc : cats)
        for (int a : ans) {
            const int zc = static_cast<int>(z[cc]), za = static_cast<int>(-z[a]), g = gcd(zc, za);
            Vec v(N, 0.0);
            v[cc] = za / g;
            v[a] = zc / g;
            const double s = np_sum(v);
            for (double& e : v) e /= s;
            cols.push_back(v);
        }
    const int fr = aq.free_h_row;
    if (fr >= 0)
        for (int cc : cats)
            if (cc != fr) {
                Vec v(N, 0.0);
                v[cc] = 1.0;
                v[fr] = -z[cc];
                Vec av(N);
                for (int i = 0; i < N; ++i) av[i] = std::fabs(v[i]);
                const double s = np_sum(av);
                for (double& e : v) e /= s;
                cols.push_back(v);
            }
    const int npair = static_cast<int>(cols.size());
    auto Pt = [&](const Vec& t) {   // P @ t, P = array(cols).T
        Vec n(N, 0.0);
        for (int i = 0; i < N; ++i) {
            double v = 0.0;
            for (int k = 0; k < npair; ++k) v += cols[k][i] * t[k];
            n[i] = v;
        }
        return n;
    };
    bool have_guess = false;
    double guess = 0.0;
    std::vector<bool> floor_(N, true);
    if (fr >= 0) floor_[fr] = false;

    auto f_n = [&](Vec n) {
        Vec an(N);
        for (int i = 0; i < N; ++i) an[i] = std::fabs(n[i]);
        const double s = np_sum(an);
        for (double& e : n) e = e / s;
        for (int i = 0; i < N; ++i)
            if (floor_[i]) n[i] = std::isnan(n[i]) ? n[i] : std::max(n[i], 1.0e-9);
        const WaterState r = aq.solve_water(n, T, ln_rh, have_guess ? &guess : nullptr, true);
        if (!r.ok) return 1.0e3;
        guess = r.lnM;
        have_guess = true;
        Vec prod(N);
        for (int i = 0; i < N; ++i) prod[i] = n[i] * (r.ln_a[i] - y[i]);
        double val = np_sum(prod);
        if (r.clipped) val += 5.0 * py_max(r.excess, 0.0) + 1.0e-3;
        return val;
    };
    auto f_t = [&](const Vec& theta) {
        const double mx = vmax(theta);
        Vec t(theta.size());
        for (size_t k = 0; k < t.size(); ++k) t[k] = std::exp(theta[k] - mx);
        const double s = np_sum(t);
        for (double& e : t) e /= s;
        return f_n(Pt(t));
    };

    double best = INF;
    std::vector<std::pair<double, Vec>> scored;
    if (q_feed) {
        have_guess = false;
        const double fv = f_n(*q_feed);
        if (fv < -1.0e-9 && early_negative) return fv;
        best = fv;
        Vec aq_(N);
        for (int i = 0; i < N; ++i) aq_[i] = std::fabs((*q_feed)[i]);
        const double s = np_sum(aq_);
        Vec qn(N);
        for (int i = 0; i < N; ++i) qn[i] = (*q_feed)[i] / s;
        scored.emplace_back(fv, qn);
    }
    std::vector<Vec> cand;
    for (int k = 0; k < npair; ++k) {
        Vec t(npair, 0.0);
        t[k] = 1.0;
        cand.push_back(t);
    }
    for (int i = 0; i < npair; ++i)
        for (int j = i + 1; j < npair; ++j) {
            Vec t(npair, 0.0);
            t[i] = t[j] = 0.5;
            cand.push_back(t);
        }
    cand.push_back(Vec(npair, 1.0 / npair));
    for (const Vec& t : cand) {
        have_guess = false;
        const Vec n = Pt(t);
        const double fv = f_n(n);
        scored.emplace_back(fv, n);
        best = py_min(best, fv);
    }
    if (npair > 1) {
        std::stable_sort(scored.begin(), scored.end(),
                         [](const std::pair<double, Vec>& a, const std::pair<double, Vec>& b) { return a.first < b.first; });
        std::vector<Vec> P(N, Vec(npair));
        for (int i = 0; i < N; ++i)
            for (int k = 0; k < npair; ++k) P[i][k] = cols[k][i];
        for (size_t s = 0; s < 2 && s < scored.size(); ++s) {
            const Vec t0 = lstsq(P, scored[s].second);
            Vec th0(npair);
            for (int k = 0; k < npair; ++k) th0[k] = std::log(std::isnan(t0[k]) ? t0[k] : std::max(t0[k], 1.0e-4));
            have_guess = false;
            try {
                const MinimizeResult r = minimize_bfgs(f_t, th0, 1e-8, 35);
                best = py_min(best, r.fun);
                if (r.fun < -1.0e-9 && early_negative) return r.fun;
            } catch (const std::exception&) {
            }
        }
    }
    return best;
}

std::optional<SLESolver::WetOut> SLESolver::wet(AqueousIons& aq, const Vec& b, const Mat& V, const Vec& c, double T,
                                                double ln_rh, double tol, int max_outer, int max_newton, const Vec* u0,
                                                const IVec* S0) {
    const int N = static_cast<int>(V.size()), J = N ? static_cast<int>(V[0].size()) : 0;
    const IVec gc = gcols_;
    std::vector<bool> isgas(J, false);
    for (int j : gc) isgas[j] = true;
    std::vector<bool> okrow(N, true);
    if (aq.free_h_row >= 0) okrow[aq.free_h_row] = false;
    Vec u;
    if (!u0) {
        u.assign(J, 0.0);
        if (!gc.empty()) {
            Mat Gc(N, Vec(gc.size()));
            for (int i = 0; i < N; ++i)
                for (size_t k = 0; k < gc.size(); ++k) Gc[i][k] = V[i][gc[k]];
            const std::optional<Vec> ug = interior(b, Gc, closed_.has_value(), &okrow);
            if (!ug) return std::nullopt;
            for (size_t k = 0; k < gc.size(); ++k) u[gc[k]] = (*ug)[k];
        }
    } else {
        u = *u0;
    }
    IVec S;
    if (!S0) {
        S = gc;
    } else {
        for (int j : *S0)
            if (!contains(S, j)) S.push_back(j);
        for (int j : gc)
            if (!contains(S, j)) S.push_back(j);
    }
    bool have_lnM = false;
    double lnM = 0.0;
    const std::optional<std::pair<double, double>> closed = closed_;

    auto Vu = [&](const Vec& uu) {
        Vec n(N);
        for (int i = 0; i < N; ++i) {
            double v = 0.0;
            for (int j = 0; j < J; ++j) v += V[i][j] * uu[j];
            n[i] = b[i] - v;
        }
        return n;
    };
    auto lnp_gas = [&](const Vec& uu) {
        Vec g;
        for (int j : gc) g.push_back(uu[j]);
        const double gs = np_sum(g);
        Vec out(g.size());
        for (size_t k = 0; k < g.size(); ++k) out[k] = std::log(closed->second * g[k] / (closed->first + gs));
        return out;
    };
    auto si_of = [&](const Vec& uu, const WaterState& st_) {
        Vec si(J);
        for (int j = 0; j < J; ++j) {
            double v = 0.0;
            for (int i = 0; i < N; ++i) v += V[i][j] * st_.ln_a[i];
            si[j] = v - c[j];
        }
        if (closed && !gc.empty()) {
            const Vec lp = lnp_gas(uu);
            for (size_t k = 0; k < gc.size(); ++k) si[gc[k]] -= lp[k];
        }
        return si;
    };
    auto st_at = [&](const Vec& uu) {
        const Vec n = Vu(uu);
        for (int i = 0; i < N; ++i)
            if (okrow[i] && n[i] <= 0.0) return WaterState{};
        WaterState r = aq.solve_water(n, T, ln_rh, have_lnM ? &lnM : nullptr);
        if (r.ok) {
            lnM = r.lnM;
            have_lnM = true;
        }
        return r;
    };
    auto phi_of = [&](const Vec& uu, const WaterState& st) {
        const Vec n = Vu(uu);
        Vec prod(N);
        for (int i = 0; i < N; ++i) prod[i] = n[i] * st.ln_a[i];
        double val = np_sum(prod) + dot(c, uu);
        if (closed && !gc.empty()) {
            Vec g;
            for (int j : gc) g.push_back(uu[j]);
            const double Ng = closed->first + np_sum(g);
            Vec t(g.size());
            for (size_t k = 0; k < g.size(); ++k) t[k] = g[k] * std::log(closed->second * g[k] / Ng);
            val += np_sum(t) - closed->first * py_log(Ng);
        }
        return val;
    };
    auto sub = [](const Vec& v, const IVec& idx) {
        Vec r;
        for (int j : idx) r.push_back(v[j]);
        return r;
    };

    WaterState st = st_at(u);
    if (!st.ok) return std::nullopt;
    int n_newton = 0;
    std::set<std::pair<IVec, Vec>> seen;
    const double bmax = vmax(b);
    for (int outer = 0; outer < max_outer; ++outer) {
        IVec skey = S;
        std::sort(skey.begin(), skey.end());
        Vec ukey(J);
        for (int j = 0; j < J; ++j) ukey[j] = std::nearbyint(u[j] * 1e9) / 1e9;   // np.round(u, 9)
        const auto key = std::make_pair(skey, ukey);
        if (seen.count(key)) return std::nullopt;   // cycling
        seen.insert(key);
        bool converged = false;
        for (int it = 0; it < max_newton; ++it) {
            st = st_at(u);
            if (!st.ok) return std::nullopt;
            if (S.empty()) {
                converged = true;
                break;
            }
            const Vec si = si_of(u, st);
            const Vec F = sub(si, S);
            if (abs_max(F) < tol) {
                converged = true;
                break;
            }
            ++n_newton;
            const int s = static_cast<int>(S.size());
            const Vec n_now = Vu(u);
            std::vector<Vec> H(s, Vec(s, 0.0));
            for (int kk = 0; kk < s; ++kk) {
                const int jk = S[kk];
                double eps = 1.0e-4 * bmax;
                double mpos = INF, mneg = INF;
                bool anypos = false, anyneg = false;
                for (int i = 0; i < N; ++i) {
                    const double vk = V[i][jk];
                    if (vk > 0 && okrow[i]) {
                        anypos = true;
                        mpos = py_min(mpos, n_now[i] / vk);
                    }
                    if (vk < 0 && okrow[i]) {
                        anyneg = true;
                        mneg = py_min(mneg, n_now[i] / -vk);
                    }
                }
                if (anypos) eps = py_min(eps, 0.1 * mpos);
                if (anyneg) eps = py_min(eps, 0.1 * mneg);
                if (closed && isgas[jk]) eps = py_min(eps, 0.1 * u[jk]);
                const int fh = aq.free_h_row;
                if (fh >= 0 && V[fh][jk] != 0)
                    eps = py_min(eps, 0.1 * py_max(std::fabs(n_now[fh]), 1.0e-6 * bmax) / std::fabs(V[fh][jk]));
                Vec up = u, um = u;
                up[jk] += eps;
                um[jk] -= eps;
                const WaterState sp = st_at(up);
                const WaterState sm = st_at(um);
                if (!sp.ok || !sm.ok) return std::nullopt;
                const Vec a1 = sub(si_of(up, sp), S), a2 = sub(si_of(um, sm), S);
                for (int r = 0; r < s; ++r) H[r][kk] = -(a1[r] - a2[r]) / (2.0 * eps);
            }
            std::vector<Vec> Hs(s, Vec(s));
            for (int r = 0; r < s; ++r)
                for (int q = 0; q < s; ++q) Hs[r][q] = 0.5 * (H[r][q] + H[q][r]);
            double tr = 0.0;
            for (int r = 0; r < s; ++r) tr += std::fabs(Hs[r][r]);
            const double reg = 1.0e-12 * py_max(1.0, tr);
            std::vector<Vec> Hr = Hs;
            for (int r = 0; r < s; ++r) Hr[r][r] += reg;
            Vec delta;
            if (!lu_solve(Hr, F, delta)) delta = lstsq(Hs, F);
            // step length: aqueous ions stay positive; solid amounts stay non-negative
            Vec Vd(N, 0.0);
            for (int i = 0; i < N; ++i) {
                double v = 0.0;
                for (int k = 0; k < s; ++k) v += V[i][S[k]] * delta[k];
                Vd[i] = v;
            }
            double alpha = 1.0;
            {
                bool any = false;
                double mn = INF;
                for (int i = 0; i < N; ++i)
                    if (Vd[i] > 0 && okrow[i]) {
                        any = true;
                        mn = py_min(mn, n_now[i] / Vd[i]);
                    }
                if (any) alpha = py_min(alpha, 0.9 * mn);
            }
            if (closed && !gc.empty())
                for (int k2 = 0; k2 < s; ++k2)
                    if (isgas[S[k2]] && delta[k2] < 0) alpha = py_min(alpha, 0.9 * (u[S[k2]] / -delta[k2]));
            int block = -1;
            {
                IVec negk;
                for (int k = 0; k < s; ++k)
                    if (delta[k] < 0) negk.push_back(k);
                if (!negk.empty()) {
                    Vec ratios;
                    for (int k : negk) ratios.push_back(isgas[S[k]] ? INF : -u[S[k]] / delta[k]);
                    int kmin = 0;   // np.argmin: first minimum (first NaN wins)
                    for (size_t q = 0; q < ratios.size(); ++q) {
                        if (std::isnan(ratios[q])) {
                            kmin = static_cast<int>(q);
                            break;
                        }
                        if (ratios[q] < ratios[kmin]) kmin = static_cast<int>(q);
                    }
                    if (ratios[kmin] <= alpha) {
                        alpha = py_max(ratios[kmin], 0.0);
                        block = negk[kmin];
                    }
                }
            }
            const double phi0 = phi_of(u, st);
            const double slope = -dot(F, delta);
            double a = alpha;
            bool ok = false;
            Vec un;
            for (int ls = 0; ls < 40; ++ls) {
                un = u;
                for (int k = 0; k < s; ++k) un[S[k]] += a * delta[k];
                if (block >= 0 && a == alpha) un[S[block]] = 0.0;
                const WaterState sn = st_at(un);
                if (sn.ok && phi_of(un, sn) <= phi0 + 1.0e-4 * a * slope + 1.0e-13 * (1.0 + std::fabs(phi0))) {
                    ok = true;
                    break;
                }
                if (sn.ok && aq.free_h_row >= 0) {
                    const Vec Fn = sub(si_of(un, sn), S);
                    if (abs_max(Fn) < (1.0 - 1.0e-4 * a) * abs_max(F)) {
                        ok = true;
                        break;
                    }
                }
                a *= 0.5;
            }
            if (!ok) return std::nullopt;
            u = un;
            if (block >= 0 && a == alpha) {
                const int jb = S[block];
                S.erase(std::remove(S.begin(), S.end(), jb), S.end());
                u[jb] = 0.0;
            }
        }
        if (!converged) return std::nullopt;
        st = st_at(u);
        if (!st.ok) return std::nullopt;
        // Table 1 step 4: constraint test
        IVec zero;
        for (int j : S)
            if (u[j] <= 1.0e-14 && !isgas[j]) zero.push_back(j);
        if (!zero.empty()) {
            IVec S2;
            for (int j : S)
                if (!contains(zero, j)) S2.push_back(j);
            S = S2;
            continue;
        }
        const Vec si = si_of(u, st);
        IVec inactive;
        for (int j = 0; j < J; ++j)
            if (!contains(S, j) && !isgas[j]) inactive.push_back(j);
        if (!inactive.empty()) {
            int jmax = inactive[0];
            for (int j : inactive)
                if (si[j] > si[jmax]) jmax = j;
            if (si[jmax] > 1.0e-8) {
                S.push_back(jmax);
                continue;
            }
        }
        return WetOut{u, S, st, n_newton, outer + 1};
    }
    return std::nullopt;
}

std::optional<SLESolver::WetOut> SLESolver::homotopy(AqueousIons& aq, const Vec& b, const Mat& V, const Vec& lnk,
                                                     const Vec& hyd, double T, double ln_rh, double tol, int max_outer,
                                                     int max_newton) {
    const double rh_t = std::exp(ln_rh);
    double rh_c = 0.999;
    const int J = static_cast<int>(lnk.size());
    Vec c(J);
    for (int j = 0; j < J; ++j) c[j] = lnk[j] - hyd[j] * std::log(rh_c);
    std::optional<WetOut> out = wet(aq, b, V, c, T, std::log(rh_c), tol, max_outer, max_newton);
    if (!out) return std::nullopt;
    Vec u = out->u;
    IVec S = out->S;
    double step = 0.02;
    WetOut total = *out;
    while (rh_c > rh_t + 1e-12) {
        const double rh_n = py_max(rh_t, rh_c - step * rh_c);
        Vec ck(J);
        for (int j = 0; j < J; ++j) ck[j] = lnk[j] - hyd[j] * std::log(rh_n);
        std::optional<WetOut> o = wet(aq, b, V, ck, T, std::log(rh_n), tol, max_outer, max_newton, &u, &S);
        if (!o) {
            step *= 0.5;
            if (step < 1e-5) return std::nullopt;
            continue;
        }
        u = o->u;
        S = o->S;
        total = *o;
        rh_c = rh_n;
        step = py_min(step * 1.5, 0.1);
    }
    return total;
}

// ---- RH scans, deliquescence / efflorescence ------------------------------------------------------------------------
std::vector<SLEResult> SLESolver::scan_rh(const std::map<std::string, double>& feed, double T_K, Vec rh_grid,
                                          bool descending) {
    std::stable_sort(rh_grid.begin(), rh_grid.end());
    if (descending) std::stable_sort(rh_grid.begin(), rh_grid.end(), [](double a, double b) { return a > b; });
    warm_.reset();
    std::vector<SLEResult> out;
    for (double rh : rh_grid) out.push_back(solve(feed, T_K, rh, {}, true));
    return out;
}

SLEResult SLESolver::aqueous_state(const std::map<std::string, double>& feed, double T_K, double rh) {
    const Vec bfull = vec(feed);
    const int Nall = static_cast<int>(ions_.size());
    IVec ion_idx, sol_idx;
    for (int i = 0; i < Nall; ++i)
        if (bfull[i] > 0) ion_idx.push_back(i);
    for (int j = 0; j < static_cast<int>(solids_.size()); ++j) {
        bool ok = true;
        for (int i = 0; i < Nall; ++i)
            if (!contains(ion_idx, i) && V_[i][j] != 0) ok = false;
        if (ok) sol_idx.push_back(j);
    }
    AqueousIons& aq = aq_for(ion_idx);
    const double ln_rh = py_log(rh);
    Vec bn;
    for (int i : ion_idx) bn.push_back(bfull[i]);
    const WaterState r = aq.solve_water(bn, T_K, ln_rh);
    SLEResult res;
    res.T_K = T_K;
    res.rh = rh;
    for (int i : ion_idx) res.ions.push_back(ions_[i]);
    for (const auto& kv : feed) res.feed.emplace_back(kv.first, kv.second);
    if (!r.ok) {
        res.status = "failed";
        res.message = "RH not reachable within the concentration cap";
        return res;
    }
    res.status = "aqueous";
    for (size_t k = 0; k < ion_idx.size(); ++k) {
        res.aq_ions.emplace_back(res.ions[k], bn[k]);
        res.molality.emplace_back(res.ions[k], bn[k] / r.w);
        res.ln_a.emplace_back(res.ions[k], r.ln_a[k]);
    }
    res.water_kg = r.w;
    for (int j : sol_idx) {
        double v = 0.0;
        for (size_t k = 0; k < ion_idx.size(); ++k) v += V_[ion_idx[k]][j] * r.ln_a[k];
        const double c = solids_[j]->ln_k(T_K, mode_) - solids_[j]->h_eff() * ln_rh;
        res.si.emplace_back(solids_[j]->key, v - c);
    }
    return res;
}

double SLESolver::deliquescence_rh(const std::map<std::string, double>& feed, double T_K, double lo, double hi,
                                   double tol) {
    if (solve(feed, T_K, hi).status == "dry") return NaN;
    if (solve(feed, T_K, lo).status != "dry") return lo;
    double a = lo, b = hi;
    while (b - a > tol) {
        const double mid = 0.5 * (a + b);
        if (solve(feed, T_K, mid).status == "dry")
            a = mid;
        else
            b = mid;
    }
    return 0.5 * (a + b);
}

double SLESolver::full_dissolution_rh(const std::map<std::string, double>& feed, double T_K, double lo, double hi,
                                      double tol) {
    auto clear = [&](double rh) { return solve(feed, T_K, rh).status == "aqueous"; };
    if (!clear(hi)) return NaN;
    if (clear(lo)) return lo;
    double a = lo, b = hi;
    while (b - a > tol) {
        const double mid = 0.5 * (a + b);
        if (clear(mid))
            b = mid;
        else
            a = mid;
    }
    return 0.5 * (a + b);
}

EfflorescenceResult SLESolver::efflorescence_rh(const std::map<std::string, double>& feed, double T_K,
                                                double default_ln_s_crit, const std::map<std::string, double>& by_solid,
                                                double lo, double hi, double tol) {
    auto crit = [&](const std::string& k) {
        const auto it = by_solid.find(k);
        return it == by_solid.end() ? default_ln_s_crit : it->second;
    };
    auto excess = [&](double rh) -> std::pair<double, std::optional<std::string>> {
        const SLEResult r = aqueous_state(feed, T_K, rh);
        if (r.status == "failed") return {1.0e3, std::nullopt};
        if (r.si.empty()) throw std::invalid_argument("max() arg is an empty sequence");
        size_t kmax = 0;
        double vmx = r.si[0].second - crit(r.si[0].first);
        for (size_t k = 1; k < r.si.size(); ++k) {
            const double v = r.si[k].second - crit(r.si[k].first);
            if (v > vmx) {
                vmx = v;
                kmax = k;
            }
        }
        return {vmx, r.si[kmax].first};
    };
    if (excess(hi).first > 0) return {NaN, std::nullopt};
    double a = lo, b = hi;
    if (excess(lo).first <= 0) return {NaN, std::nullopt};
    while (b - a > tol) {
        const double mid = 0.5 * (a + b);
        if (excess(mid).first > 0)
            a = mid;
        else
            b = mid;
    }
    const double rh = 0.5 * (a + b);
    return {rh, excess(a).second};
}

// ---- module functions -----------------------------------------------------------------------------------------------
double implied_ln_s_crit(const std::string& solid_key, double T_K, double rh_eff, KMode mode) {
    const Solid& s = solid(solid_key);
    std::vector<std::string> ions;
    Vec nu;
    for (const auto& in : s.ions) {
        ions.push_back(in.first);
        nu.push_back(in.second);
    }
    AqueousIons aq(ions);
    const WaterState r = aq.solve_water(nu, T_K, py_log(rh_eff));
    if (!r.ok) return NaN;
    Vec prod(nu.size());
    for (size_t i = 0; i < nu.size(); ++i) prod[i] = nu[i] * r.ln_a[i];
    return np_sum(prod) + s.h_eff() * py_log(rh_eff) - s.ln_k(T_K, mode);
}

BinarySaturation binary_saturation(const std::string& solid_key, double T_K, KMode mode, double M_cap) {
    const Solid& s = solid(solid_key);
    std::vector<std::string> ions;
    Vec nu;
    for (const auto& in : s.ions) {
        ions.push_back(in.first);
        nu.push_back(in.second);
    }
    AqueousIons aq(ions, M_cap);
    const double ln_k = s.ln_k(T_K, mode);
    Vec lna;
    auto f = [&](double m_salt, double& ln_w) {
        Vec m(nu.size());
        for (size_t i = 0; i < nu.size(); ++i) m[i] = nu[i] * m_salt;
        aq.ln_a_aw(m.data(), T_K, lna, ln_w);
        Vec prod(nu.size());
        for (size_t i = 0; i < nu.size(); ++i) prod[i] = nu[i] * lna[i];
        return np_sum(prod) + s.h_eff() * ln_w - ln_k;
    };
    const Vec ms = geomspace(1.0e-3, M_cap / np_sum(nu), 120);
    bool have_prev = false;
    double prev_m = 0.0, prev_f = 0.0;
    for (double m : ms) {
        double fv, lw;
        try {
            fv = f(m, lw);
        } catch (const std::exception&) {
            continue;
        }
        if (have_prev && fv * prev_f < 0) {
            const double m_sat = py_brentq(
                [&](double x) {
                    double lw2;
                    return f(x, lw2);
                },
                prev_m, m, 1e-12, 1e-12);
            double lw3;
            f(m_sat, lw3);
            return {m_sat, std::exp(lw3), T_K};
        }
        prev_m = m;
        prev_f = fv;
        have_prev = true;
    }
    return {NaN, NaN, T_K};
}

}  // namespace aiomfac
