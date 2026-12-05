// Liquid-phase models of the phase-equilibrium solver: port of phase_equilibrium.LiquidModel and
// ExplicitLiquidModel (see pe_liquid.hpp).
#include "pe_liquid.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "aiomfac/solids.hpp"
#include "pyemu.hpp"

namespace aiomfac {
namespace pe_detail {

using namespace pyemu;

namespace {

const char* const UNSUPPORTED[] = {"HSO4-", "HCO3-", "OH-"};

bool has(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}
int index_of(const std::vector<std::string>& v, const std::string& s) {
    return static_cast<int>(std::find(v.begin(), v.end(), s) - v.begin());
}

void check_ions(const std::vector<std::string>& ions) {
    if (has(ions, "HSO4-"))
        throw std::invalid_argument(
            "pass the stoichiometric ions H+ and SO4-- instead of HSO4- (bisulfate is speciated internally)");
    for (const char* u : UNSUPPORTED)
        if (has(ions, u))
            throw std::invalid_argument("pass the stoichiometric ions H+ and CO3-- (total carbonate) instead of "
                                        "HCO3- / OH-; the carbonate species are speciated internally");
    if (has(ions, "CO3--") && !has(ions, "H+"))
        throw std::invalid_argument("a carbonate system needs H+ as the (sign-free) proton-excess component");
    for (const auto& i : ions) ion_info(i);   // std::out_of_range for an unknown ion (KeyError)
}

/// gather v[i] for mask[i] and sum them as numpy does (np.sum(v[mask]))
double masked_sum(const double* v, const Mask& mask, bool absval) {
    Vec t;
    t.reserve(mask.size());
    for (size_t i = 0; i < mask.size(); ++i)
        if (mask[i]) t.push_back(absval ? std::fabs(v[i]) : v[i]);
    return np_sum(t);
}

double dot_n(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

}  // namespace

std::vector<Component> liquid_components(const std::vector<Component>& organics,
                                         const std::vector<std::string>& model_ions) {
    std::vector<Component> comps{{1, "Water", {{16, 1}}}};
    for (size_t k = 0; k < organics.size(); ++k)
        comps.push_back({static_cast<int>(k) + 2, organics[k].name, organics[k].subgroups});
    std::vector<std::string> cats, ans;
    for (const auto& i : model_ions) (ion_info(i).charge > 0 ? cats : ans).push_back(i);
    if (cats.empty() != ans.empty())
        throw std::invalid_argument("ions must include at least one cation and one anion (or none at all)");
    if (!cats.empty()) {
        std::vector<std::pair<std::string, std::string>> pairs;
        for (const auto& c : cats) pairs.emplace_back(c, ans[0]);
        for (size_t a = 1; a < ans.size(); ++a) pairs.emplace_back(cats[0], ans[a]);
        for (const auto& p : pairs) {
            const IonInfo &ci = ion_info(p.first), &ai = ion_info(p.second);
            const int zc = ci.charge, za = -ai.charge, g = gcd(zc, za);
            comps.push_back({static_cast<int>(comps.size()) + 1, p.first + p.second,
                             {{ci.subgroup, za / g}, {ai.subgroup, zc / g}}});
        }
    }
    return comps;
}

// =====================================================================================================================
// ideal part and Hessians (shared)
// =====================================================================================================================

Vec LiquidBase::ln_ideal(const Vec& n, const Mask* act) const {
    const int nn = n_neutral;
    Mask bnd(N);
    for (int i = 0; i < N; ++i) bnd[i] = (act ? (*act)[i] : 1) && !free[i];
    const double tot = masked_sum(n.data(), bnd, false);
    const double solv = dot_n(n.data(), mm.data(), nn);
    Vec out(N, 0.0);
    for (int i = 0; i < N; ++i)
        if (bnd[i]) out[i] = std::log(n[i]);
    const double lt = py_log(tot), ls = py_log(solv);
    for (int i = 0; i < N; ++i)
        if (bnd[i]) out[i] -= (i < nn ? lt : ls);
    return out;
}

MatX LiquidBase::ideal_jacobian(const Vec& n, const Mask* act) const {
    const int nn = n_neutral;
    Mask a(N), bnd(N);
    for (int i = 0; i < N; ++i) {
        a[i] = act ? (*act)[i] : 1;
        bnd[i] = a[i] && !free[i];
    }
    const double tot = masked_sum(n.data(), bnd, false);
    const double solv = dot_n(n.data(), mm.data(), nn);
    MatX J = MatX::Zero(N, N);
    for (int i = 0; i < N; ++i)
        if (bnd[i]) J(i, i) = 1.0 / n[i];
    if (tot == 0.0) throw ZeroDivision();
    const double rt = 1.0 / tot;
    for (int r = 0; r < nn; ++r) {
        if (!bnd[r]) continue;
        for (int c = 0; c < N; ++c)
            if (bnd[c]) J(r, c) -= rt;
    }
    for (int r = nn; r < N; ++r) {
        if (!bnd[r]) continue;
        for (int c = 0; c < nn; ++c)
            if (a[c]) J(r, c) -= mm[c] / solv;
    }
    return J;
}

MatX LiquidBase::hessian_excess(const Vec& n, double T, const Mask* active, const Vec* la0_in, double rel) {
    Mask act(N, 1);
    if (active) act = *active;
    const double S = masked_sum(n.data(), act, true);
    const Vec la0 = la0_in ? *la0_in : ln_a(n, T);
    const Vec li0 = ln_ideal(n, &act);
    Vec r0(N);
    for (int i = 0; i < N; ++i) r0[i] = la0[i] - li0[i];
    MatX R = MatX::Zero(N, N);
    for (int j = 0; j < N; ++j) {
        if (!act[j]) continue;
        Vec col(N);
        if (free[j]) {
            const double h = 1.0e-5 * py_max(std::fabs(n[j]), 1.0e-10 * S);
            Vec p = n, m = n;
            p[j] += h;
            m[j] -= h;
            const Vec lp = ln_a(p, T), ip = ln_ideal(p, &act);
            const Vec lm = ln_a(m, T), im = ln_ideal(m, &act);
            for (int i = 0; i < N; ++i) col[i] = ((lp[i] - ip[i]) - (lm[i] - im[i])) / (2 * h);
        } else {
            const double h = rel * (speciated[j] ? std::fabs(n[j]) : S);
            Vec p = n;
            p[j] += h;
            const Vec lp = ln_a(p, T), ip = ln_ideal(p, &act);
            for (int i = 0; i < N; ++i) col[i] = ((lp[i] - ip[i]) - r0[i]) / h;
        }
        for (int i = 0; i < N; ++i)
            if (act[i]) R(i, j) = col[i];
    }
    return R;
}

MatX LiquidBase::hessian_split(const Vec& n, double T, const Mask* active, const MatX& R) const {
    (void)T;
    const MatX H = ideal_jacobian(n, active) + R;
    return 0.5 * (H + H.transpose());
}

MatX LiquidBase::hessian(const Vec& n, double T, const Mask* active, double rel) {
    Mask act(N, 1);
    if (active) act = *active;
    MatX H = MatX::Zero(N, N);
    Mask all(N, 1);
    const double floor = 1.0e-10 * masked_sum(n.data(), all, true);
    for (int j = 0; j < N; ++j) {
        if (!act[j]) continue;
        const double h = free[j] ? rel * py_max(std::fabs(n[j]), floor) : rel * std::fabs(n[j]);
        Vec p = n, m = n;
        p[j] += h;
        m[j] -= h;
        const Vec lp = ln_a(p, T), lm = ln_a(m, T);
        for (int i = 0; i < N; ++i)
            if (act[i]) H(i, j) = (lp[i] - lm[i]) / (2.0 * h);
    }
    return 0.5 * (H + H.transpose());
}

// =====================================================================================================================
// LiquidModel (internal speciation)
// =====================================================================================================================

namespace {
std::vector<std::string> internal_model_ions(const std::vector<std::string>& ions) {
    const bool carb = has(ions, "CO3--");
    const bool acid = has(ions, "H+") && has(ions, "SO4--") && !carb;
    std::vector<std::string> mi = ions;
    if (acid) mi.push_back("HSO4-");
    if (carb) {
        mi.push_back("HCO3-");
        mi.push_back("OH-");
        if (has(ions, "SO4--")) mi.push_back("HSO4-");
    }
    return mi;
}
std::vector<Component> internal_components(const std::vector<Component>& organics,
                                           const std::vector<std::string>& ions) {
    check_ions(ions);
    return liquid_components(organics, internal_model_ions(ions));
}
}  // namespace

InternalLiquid::InternalLiquid(const std::vector<Component>& organics, const std::vector<std::string>& ions_)
    : ions(ions_), model(internal_components(organics, ions_), true) {
    names.push_back("Water");
    for (const auto& c : organics) names.push_back(c.name);
    for (const auto& i : ions) names.push_back(i);
    for (size_t a = 0; a < names.size(); ++a)
        for (size_t b = a + 1; b < names.size(); ++b)
            if (names[a] == names[b]) throw std::invalid_argument("species names must be unique");
    n_neutral = 1 + static_cast<int>(organics.size());
    N = static_cast<int>(names.size());
    z.assign(n_neutral, 0.0);
    for (const auto& i : ions) z.push_back(static_cast<double>(ion_info(i).charge));
    carb = has(ions, "CO3--");
    acid = has(ions, "H+") && has(ions, "SO4--") && !carb;
    const Mixture& mx = model.mixture();
    nc = mx.sr.n_cation;
    ngi = std::max(mx.ngi, 1);
    mm.assign(mx.mmass.begin(), mx.mmass.begin() + n_neutral);
    for (const auto& ion : ions) {
        const IonInfo& ii = ion_info(ion);
        pos.emplace_back(ii.charge > 0, ii.charge > 0 ? mx.cat_index.at(ii.subgroup) : mx.an_index.at(ii.subgroup));
    }
    if (acid) {
        ih_ = mx.cat_index.at(ion_info("H+").subgroup);
        iso_ = mx.an_index.at(ion_info("SO4--").subgroup);
        ihs_ = mx.an_index.at(ion_info("HSO4-").subgroup);
    }
    speciated.assign(N, 0);
    std::vector<std::string> sp;
    if (acid) sp = {"H+", "SO4--"};
    if (carb) sp = {"CO3--", "SO4--"};
    for (const auto& ion : sp)
        if (has(ions, ion)) speciated[n_neutral + index_of(ions, ion)] = 1;
    free.assign(N, 0);
    if (carb) {
        ih_ = mx.cat_index.at(ion_info("H+").subgroup);
        ico3_ = mx.an_index.at(ion_info("CO3--").subgroup);
        ihco3_ = mx.an_index.at(ion_info("HCO3-").subgroup);
        ioh_ = mx.an_index.at(ion_info("OH-").subgroup);
        has_so4_ = has(ions, "SO4--");
        if (has_so4_) {
            iso_ = mx.an_index.at(ion_info("SO4--").subgroup);
            ihs_ = mx.an_index.at(ion_info("HSO4-").subgroup);
        }
        kh = n_neutral + index_of(ions, "H+");
        kc = n_neutral + index_of(ions, "CO3--");
        ks_ = has_so4_ ? n_neutral + index_of(ions, "SO4--") : -1;
        free[kh] = 1;
    }
}

double InternalLiquid::gp(bool is_cat, int idx) const {
    const int nn = n_neutral;
    const MRTerms& mr = rt_.mr;
    const SRTerms& sr = rt_.sr;
    const LRTerms& lr = rt_.lr;
    if (is_cat) return mr.ln_gamma_cation[idx] + sr.ln_gamma_sr[nn + idx] + lr.ln_gamma_cation[idx] - mr.tmolal;
    return mr.ln_gamma_anion[idx] + sr.ln_gamma_sr[nn + nc + idx] + lr.ln_gamma_anion[idx] - mr.tmolal;
}

void InternalLiquid::ln_a(const double* n, double T, double* out) {
    ++n_eval;
    const int nn = n_neutral;
    const double solv = dot_n(n, mm.data(), nn);
    const double sw = pairwise_sum(n, nn);
    Vec xn(nn);
    for (int i = 0; i < nn; ++i) xn[i] = n[i] / sw;
    Vec smc(ngi, 0.0), sma(ngi, 0.0);
    for (size_t k = 0; k < pos.size(); ++k) (pos[k].first ? smc : sma)[pos[k].second] = n[nn + k] / solv;
    if (carb) {
        ln_a_carb(n, T, xn, smc, sma, solv, out);
        return;
    }
    bool have_terms = false;
    if (acid && smc[ih_] > 0.0 && sma[iso_] > 0.0) {
        have_terms = speciate_hso4(xn, smc, sma, T);
        if (!have_terms) {
            const BisulfateResult r = solve_bisulfate(model, T, xn, smc, sma, ih_, ihs_, iso_);
            smc[ih_] = r.m_h;
            sma[ihs_] = r.m_hso4;
            sma[iso_] = r.m_so4;
        }
    }
    if (!have_terms) {
        model.x_from_molalities(xn.data(), smc.data(), sma.data(), x_);
        model.lr_mr_sr(T, smc.data(), sma.data(), xn.data(), x_.data(), rt_);
    }
    last_smc = smc;
    last_sma = sma;
    last_co2 = 0.0;
    last_solv = solv;
    const MRTerms& mr = rt_.mr;
    const SRTerms& sr = rt_.sr;
    const LRTerms& lr = rt_.lr;
    for (int i = 0; i < nn; ++i)
        out[i] = lr.ln_gamma_neutral[i] + mr.ln_gamma_neutral[i] + sr.ln_gamma_sr[i] + std::log(x_[i]);
    for (size_t k = 0; k < pos.size(); ++k) {
        const bool is_cat = pos[k].first;
        const int idx = pos[k].second;
        const double m = (is_cat ? smc : sma)[idx];
        out[nn + k] = gp(is_cat, idx) + (m > 0.0 ? std::log(m) : -INF);
    }
}

bool InternalLiquid::speciate_hso4(const Vec& xn, Vec& smc, Vec& sma, double T) {
    const int nn = n_neutral;
    const int ih = ih_, ihs = ihs_, iso = iso_;
    const double mh = smc[ih], ms = sma[iso];
    const double K = py_exp(ln_k_hso4_at_t(T));
    const double xmax = py_min(mh, ms);
    const double lo_b = 1.0e-14 * xmax, hi_b = xmax * (1.0 - 1.0e-14);
    const double frac = hso4_frac_ ? *hso4_frac_ : 0.5;
    double xh = py_min(py_max(frac * xmax, lo_b), hi_b);
    bool have_prev = false;
    double x_prev = 0.0, f_prev = 0.0;
    const MRTerms& mr = rt_.mr;
    const SRTerms& sr = rt_.sr;
    const LRTerms& lr = rt_.lr;
    for (int it = 0; it < 60; ++it) {
        smc[ih] = mh - xh;
        sma[ihs] = xh;
        sma[iso] = ms - xh;
        model.x_from_molalities(xn.data(), smc.data(), sma.data(), x_);
        model.lr_mr_sr(T, smc.data(), sma.data(), xn.data(), x_.data(), rt_);
        const double lg_h = mr.ln_gamma_cation[ih] + sr.ln_gamma_sr[nn + ih] + lr.ln_gamma_cation[ih];
        const double lg_hs = mr.ln_gamma_anion[ihs] + sr.ln_gamma_sr[nn + nc + ihs] + lr.ln_gamma_anion[ihs];
        const double lg_so = mr.ln_gamma_anion[iso] + sr.ln_gamma_sr[nn + nc + iso] + lr.ln_gamma_anion[iso];
        const double e = lg_h + lg_so - lg_hs - mr.tmolal;
        if (!std::isfinite(e)) break;
        const double q = K / py_exp(py_max(py_min(e, 50.0), -50.0));
        const double s_ = mh + ms + q;
        double g = 2.0 * mh * ms / (s_ + std::sqrt(py_max(s_ * s_ - 4.0 * mh * ms, 0.0)));
        g = py_min(py_max(g, lo_b), hi_b);
        const double f = g - xh;
        if (std::fabs(f) <= 1.0e-13 * xmax) {
            hso4_frac_ = xh / xmax;
            return true;
        }
        double xnew;
        if (have_prev && it >= 2 && std::fabs(f - f_prev) > 0.0) {
            const double xs = xh - f * (xh - x_prev) / (f - f_prev);
            xnew = (lo_b < xs && xs < hi_b) ? xs : g;
        } else {
            xnew = g;
        }
        x_prev = xh;
        f_prev = f;
        have_prev = true;
        xh = xnew;
    }
    hso4_frac_.reset();
    smc[ih] = mh;
    sma[ihs] = 0.0;
    sma[iso] = ms;
    return false;
}

void InternalLiquid::ln_a_carb(const double* n, double T, const Vec& xn, Vec& smc, Vec& sma, double solv,
                               double* out) {
    const int nn = n_neutral;
    const double P = n[kh] / solv, CT = n[kc] / solv;
    const double ST = ks_ >= 0 ? n[ks_] / solv : 0.0;
    const double K1 = py_exp(ln_k1_hco3_at_t(T)), K2 = py_exp(ln_k2_hco3_at_t(T)), Kw = py_exp(ln_kw_at_t(T));
    const double K3 = ST > 0.0 ? py_exp(ln_k_hso4_at_t(T)) : 0.0;
    bool use_cache = have_carb_cache_;
    if (use_cache)
        for (int i = 0; i < 3; ++i)
            if (!(std::isfinite(cache_A_[i]) && cache_A_[i] > 0)) use_cache = false;
    double A1, A2, Aw, q;
    if (use_cache) {
        A1 = cache_A_[0];
        A2 = cache_A_[1];
        Aw = cache_A_[2];
        q = cache_A_[3];
    } else {
        A1 = K1;
        A2 = K2;
        Aw = Kw;
        q = K3;
    }
    if (ST > 0.0 && !(std::isfinite(q) && q > 0)) q = K3;
    bool have_lnh0 = use_cache;
    double lnh0 = cache_lnh_;
    auto fractions = [&](double lnh, double& a0, double& a1, double& a2) {
        const double l1 = py_log(A1) - lnh;
        const double l2 = l1 + py_log(A2) - lnh;
        const double m_ = py_max(py_max(0.0, l1), l2);
        const double lse = m_ + py_log(py_exp(-m_) + py_exp(l1 - m_) + py_exp(l2 - m_));
        a0 = py_exp(-lse);
        a1 = py_exp(l1 - lse);
        a2 = py_exp(l2 - lse);
    };
    double lnh = NaN, h = 0, co2 = 0, co3 = 0, hso4 = 0;
    const MRTerms& mr = rt_.mr;
    const SRTerms& sr = rt_.sr;
    const LRTerms& lr = rt_.lr;
    for (int it = 0; it < 60; ++it) {
        auto f = [&](double lnh_) {
            const double hh = py_exp(lnh_);
            double a0, a1, a2;
            fractions(lnh_, a0, a1, a2);
            double val = hh - py_exp(py_min(py_log(Aw) - lnh_, 700.0)) + CT * (a1 + 2.0 * a0) - P;
            if (ST > 0.0) val += ST * hh / (hh + q);
            return val;
        };
        double lo = std::log(1.0e-40), hi = std::log(1.0e4);
        if (have_lnh0 && f(lnh0 - 1.0) < 0.0 && 0.0 < f(lnh0 + 1.0)) {
            lo = lnh0 - 1.0;
            hi = lnh0 + 1.0;
        } else {
            while (f(hi) <= 0.0 && hi < std::log(1.0e30)) hi += std::log(100.0);
            while (f(lo) >= 0.0 && lo > std::log(1.0e-290)) lo = py_max(lo - std::log(1.0e10), std::log(1.0e-300));
        }
        lnh = py_brentq(f, lo, hi, 1.0e-14, 1.0e-13);
        h = py_exp(lnh);
        double a0, a1, a2;
        fractions(lnh, a0, a1, a2);
        co2 = CT * a0;
        const double hco3 = CT * a1;
        co3 = CT * a2;
        const double oh = py_exp(py_min(py_log(Aw) - lnh, 700.0));
        hso4 = ST > 0.0 ? ST * h / (h + q) : 0.0;
        smc[ih_] = h;
        sma[ico3_] = co3;
        sma[ihco3_] = hco3;
        sma[ioh_] = oh;
        if (ks_ >= 0) {
            sma[iso_] = ST - hso4;
            sma[ihs_] = hso4;
        }
        model.x_from_molalities(xn.data(), smc.data(), sma.data(), x_);
        model.lr_mr_sr(T, smc.data(), sma.data(), xn.data(), x_.data(), rt_);
        const double lgH = gp(true, ih_), lgHC = gp(false, ihco3_);
        const double lgC = gp(false, ico3_), lgOH = gp(false, ioh_);
        const double lgCO2 = gamma_co2_mr(model.mixture(), smc.data(), sma.data());
        const double lgW = mr.ln_gamma_neutral[0] + sr.ln_gamma_sr[0] + lr.ln_gamma_neutral[0];
        const double xw = x_[0];
        auto clip = [](double v) { return py_min(py_max(v, -700.0), 700.0); };
        const double nA1 = py_exp(clip(py_log(xw) + py_log(K1) - (lgH + lgHC - lgCO2 - lgW)));
        const double nA2 = py_exp(clip(py_log(K2) - (lgH + lgC - lgHC)));
        const double nAw = py_exp(clip(py_log(xw) + py_log(Kw) - (lgH + lgOH - lgW)));
        double nq = q;
        if (ST > 0.0) {
            const double lg_h = mr.ln_gamma_cation[ih_] + sr.ln_gamma_sr[nn + ih_] + lr.ln_gamma_cation[ih_];
            const double lg_hs = mr.ln_gamma_anion[ihs_] + sr.ln_gamma_sr[nn + nc + ihs_] + lr.ln_gamma_anion[ihs_];
            const double lg_so = mr.ln_gamma_anion[iso_] + sr.ln_gamma_sr[nn + nc + iso_] + lr.ln_gamma_anion[iso_];
            nq = K3 / py_exp(py_max(py_min(lg_h + lg_so - lg_hs - mr.tmolal, 50.0), -50.0));
        }
        const double e1 = std::fabs(py_log(nA1 / A1)), e2 = std::fabs(py_log(nA2 / A2));
        const double e3 = std::fabs(py_log(nAw / Aw)), e4 = ST > 0.0 ? std::fabs(py_log(nq / q)) : 0.0;
        const double err = py_max(py_max(py_max(e1, e2), e3), e4);
        A1 = nA1;
        A2 = nA2;
        Aw = nAw;
        q = nq;
        lnh0 = lnh;
        have_lnh0 = true;
        if (err < 1.0e-11) break;
    }
    if (std::isfinite(A1) && A1 > 0 && std::isfinite(A2) && A2 > 0 && std::isfinite(Aw) && Aw > 0 &&
        std::isfinite(lnh)) {
        cache_A_[0] = A1;
        cache_A_[1] = A2;
        cache_A_[2] = Aw;
        cache_A_[3] = q;
        cache_lnh_ = lnh;
        have_carb_cache_ = true;
    }
    last_smc = smc;
    last_sma = sma;
    last_co2 = co2;
    last_solv = solv;
    for (int i = 0; i < nn; ++i)
        out[i] = lr.ln_gamma_neutral[i] + mr.ln_gamma_neutral[i] + sr.ln_gamma_sr[i] + std::log(x_[i]);
    for (size_t k = 0; k < pos.size(); ++k) {
        const int i = nn + static_cast<int>(k);
        const bool is_cat = pos[k].first;
        const int idx = pos[k].second;
        double m;
        if (i == kh)
            m = h;
        else if (i == kc)
            m = co3;
        else if (ks_ >= 0 && i == ks_)
            m = ST - hso4;
        else
            m = (is_cat ? smc : sma)[idx];
        out[i] = gp(is_cat, idx) + py_log(py_max(m, 1.0e-300));
    }
}

// =====================================================================================================================
// ExplicitLiquidModel
// =====================================================================================================================

namespace {
std::vector<std::string> explicit_sp_ions(const std::vector<std::string>& ions) {
    const bool carbonate = has(ions, "CO3--");
    const bool acid = has(ions, "H+") && has(ions, "SO4--");
    std::vector<std::string> sp = ions;
    if (acid) sp.push_back("HSO4-");
    if (carbonate) {
        sp.push_back("HCO3-");
        sp.push_back("OH-");
    }
    return sp;
}
}  // namespace

ExplicitLiquid::ExplicitLiquid(const std::vector<Component>& organics, const std::vector<std::string>& ions_)
    : ions(ions_) {
    check_ions(ions);
    internal = std::make_unique<InternalLiquid>(organics, ions);
    comp_names.push_back("Water");
    for (const auto& c : organics) comp_names.push_back(c.name);
    for (const auto& i : ions) comp_names.push_back(i);
    carbonate = has(ions, "CO3--");
    acid = has(ions, "H+") && has(ions, "SO4--");
    sp_ions = explicit_sp_ions(ions);
    std::vector<std::string> extras(sp_ions.begin() + ions.size(), sp_ions.end());
    names = comp_names;
    for (const auto& e : extras) names.push_back(e);
    if (carbonate) names.push_back("CO2(aq)");
    n_neutral = 1 + static_cast<int>(organics.size());
    N = static_cast<int>(names.size());
    z.assign(n_neutral, 0.0);
    for (const auto& i : sp_ions) z.push_back(static_cast<double>(ion_info(i).charge));
    if (carbonate) z.push_back(0.0);
    const int Nc = static_cast<int>(comp_names.size());
    E.assign(Nc, Vec(N, 0.0));
    for (int i = 0; i < Nc; ++i) E[i][i] = 1.0;
    auto col = [this](const std::string& s) { return index_of(names, s); };
    auto comp = [this](const std::string& s) { return index_of(comp_names, s); };
    if (acid) {
        E[comp("H+")][col("HSO4-")] = 1.0;
        E[comp("SO4--")][col("HSO4-")] = 1.0;
    }
    if (carbonate) {
        E[comp("H+")][col("HCO3-")] = 1.0;
        E[comp("CO3--")][col("HCO3-")] = 1.0;
        E[comp("H+")][col("OH-")] = -1.0;
        E[comp("H+")][col("CO2(aq)")] = 2.0;
        E[comp("CO3--")][col("CO2(aq)")] = 1.0;
    }
    const std::vector<Component> comps = liquid_components(organics, sp_ions);
    std::vector<std::pair<bool, int>> pos;
    {
        ActivityModel tmp(comps, true);
        const Mixture& mx = tmp.mixture();
        mm.assign(mx.mmass.begin(), mx.mmass.begin() + n_neutral);
        for (const auto& ion : sp_ions) {
            const IonInfo& ii = ion_info(ion);
            pos.emplace_back(ii.charge > 0,
                             ii.charge > 0 ? mx.cat_index.at(ii.subgroup) : mx.an_index.at(ii.subgroup));
        }
    }
    sm_ = std::make_unique<SpeciesModel>(comps, true, pos, carbonate);
    if (sm_->n_species() != N) throw std::logic_error("species model size mismatch");
    kco2 = carbonate ? N - 1 : -1;
    carb = false;
    speciated.assign(N, 0);
    free.assign(N, 0);
    set_conditions(298.15, 0.0);
}

void ExplicitLiquid::set_conditions(double T, double ln_rh) {
    Vec c(N, 0.0);
    if (acid) c[index_of(names, "HSO4-")] = ln_k_hso4_at_t(T);
    if (carbonate) {
        const double k1 = ln_k1_hco3_at_t(T), k2 = ln_k2_hco3_at_t(T), kw = ln_kw_at_t(T);
        c[index_of(names, "HCO3-")] = k2;
        c[index_of(names, "OH-")] = -(kw + ln_rh);
        c[kco2] = k1 + k2 + ln_rh;
    }
    T_ = T;
    have_T_ = true;
    ln_rh_ = ln_rh;
    c_ = c;
}

void ExplicitLiquid::ln_a(const double* n, double T, double* out) {
    ++n_eval;
    if (!have_T_ || T_ != T) set_conditions(T, ln_rh_);
    sm_->ln_a(n, T, out);
    for (int i = n_neutral; i < N; ++i)
        if (n[i] <= 0.0) out[i] = -INF;
    for (int i = 0; i < N; ++i) out[i] += c_[i];
}

MatX ExplicitLiquid::hessian_ad(const Vec& n, double T, const Mask* active) {
    ++n_jac;
    Vec J(static_cast<size_t>(N) * N);
    sm_->jacobian(n.data(), T, J.data());
    MatX M(N, N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) M(i, j) = J[static_cast<size_t>(i) * N + j];
    if (active) {
        for (int i = 0; i < N; ++i)
            if (!(*active)[i]) {
                M.row(i).setZero();
                M.col(i).setZero();
            }
    }
    return 0.5 * (M + M.transpose());
}

Vec ExplicitLiquid::initial_species(const Vec& nc, double T, double floor) {
    InternalLiquid& lm = *internal;
    lm.ln_a(nc, T);
    const Vec& smc = lm.last_smc;
    const Vec& sma = lm.last_sma;
    const double m_co2 = lm.last_co2, solv = lm.last_solv;
    const Mixture& mx = lm.model.mixture();
    Vec out(N, 0.0);
    const int nn = n_neutral;
    for (int i = 0; i < nn; ++i) out[i] = nc[i];
    for (size_t k = 0; k < sp_ions.size(); ++k) {
        const IonInfo& ii = ion_info(sp_ions[k]);
        const double m = ii.charge > 0 ? smc[mx.cat_index.at(ii.subgroup)] : sma[mx.an_index.at(ii.subgroup)];
        out[nn + k] = m * solv;
    }
    if (carbonate) out[kco2] = m_co2 * solv;
    const double size = np_sum([&] {
        Vec a(nc.size());
        for (size_t i = 0; i < nc.size(); ++i) a[i] = std::fabs(nc[i]);
        return a;
    }());
    for (int i = 0; i < N; ++i) out[i] = py_max(out[i], floor * size);
    return out;
}

}  // namespace pe_detail
}  // namespace aiomfac
