// Port of aiomfac_py.gp_partition; the order of operations follows the Python code.
#include "aiomfac/gp_partition.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

#include "aiomfac/activity_model.hpp"
#include "aiomfac/optimize.hpp"

namespace aiomfac {

namespace {

using Vec = std::vector<double>;
/// aw_func(n_water, n_org_PM, activities_out) -> a_w
using AwFunc = std::function<double(double, const Vec&, Vec*)>;

double sum(const Vec& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s;
}

Vec raoult_gas_moles(const Vec& a_full, int n_org, const std::vector<VolatileSpecies>& orgs, double T_K, double V) {
    Vec g(n_org);
    for (int j = 0; j < n_org; ++j) g[j] = (a_full[1 + j] * orgs[j].p0_Pa) * V / (R_GAS * T_K);
    return g;
}

struct SolveOut {
    double n_water;
    Vec n_org_PM;
    bool converged;
    int it;
};

SolveOut successive_substitution(const AwFunc& aw_func, const std::vector<VolatileSpecies>& orgs, double T_K,
                                 double RH, double V, const Vec& n_org_PM0, double n_water0, double total_scale,
                                 double lo, double hi, int max_iter, double relax, double tol) {
    const int n_org = static_cast<int>(orgs.size());
    Vec n_total(n_org);
    for (int j = 0; j < n_org; ++j) n_total[j] = orgs[j].n_total;
    Vec n_org_PM = n_org_PM0, prev2;
    double n_water = n_water0, n_water_prev2 = 0.0;
    bool have_prev2 = false, converged = false;
    int it = 0;
    const double negligible_frac = 1.0e-4;
    Vec act;
    for (it = 1; it <= max_iter; ++it) {
        auto f_aw = [&](double nw) { return aw_func(nw, n_org_PM, nullptr) - RH; };
        const double flo = f_aw(lo), fhi = f_aw(hi);
        double n_water_new;
        if (flo > 0)
            n_water_new = lo;
        else if (fhi < 0)
            n_water_new = hi;
        else
            n_water_new = brentq(f_aw, lo, hi, 1.0e-9 * total_scale, 1.0e-7, 60).root;
        aw_func(n_water_new, n_org_PM, &act);
        const Vec gas = raoult_gas_moles(act, n_org, orgs, T_K, V);
        Vec n_new(n_org);
        for (int j = 0; j < n_org; ++j) n_new[j] = std::max(n_total[j] - gas[j], 1.0e-16 * total_scale);
        double m1 = 0.0, m2 = 0.0;
        bool any_material = false;
        for (int j = 0; j < n_org; ++j) {
            if (!(n_new[j] / n_total[j] >= negligible_frac)) continue;
            any_material = true;
            m1 = std::max(m1, std::fabs(n_new[j] - n_org_PM[j]));
            if (have_prev2) m2 = std::max(m2, std::fabs(n_new[j] - prev2[j]));
        }
        const double step = (any_material ? m1 : 0.0) + std::fabs(n_water_new - n_water);
        const double step2 = have_prev2 ? (any_material ? m2 : 0.0) + std::fabs(n_water_new - n_water_prev2)
                                        : std::numeric_limits<double>::infinity();
        prev2 = n_org_PM;
        n_water_prev2 = n_water;
        have_prev2 = true;
        for (int j = 0; j < n_org; ++j) n_org_PM[j] = n_org_PM[j] + relax * (n_new[j] - n_org_PM[j]);
        n_water = n_water_new;
        if (step / total_scale < tol || step2 / total_scale < tol) {
            converged = true;
            break;
        }
    }
    if (it > max_iter) it = max_iter;
    return {n_water, n_org_PM, converged, it};
}

SolveOut joint_lm(const AwFunc& aw_func, const std::vector<VolatileSpecies>& orgs, double T_K, double RH, double V,
                  const Vec& n_org_PM0, double n_water0, double total_scale, double lo_w, double hi_w, int max_iter,
                  double tol) {
    const int n_org = static_cast<int>(orgs.size());
    Vec n_total(n_org);
    for (int j = 0; j < n_org; ++j) n_total[j] = orgs[j].n_total;
    const double log_lo = std::log(lo_w), log_hi = std::log(hi_w);
    Vec act;
    auto residuals = [&](const Vec& u) {
        const double n_water = std::exp(u[0]);
        Vec n_org_PM(n_org);
        for (int j = 0; j < n_org; ++j) n_org_PM[j] = u[1 + j] * n_total[j];
        const double aw = aw_func(n_water, n_org_PM, &act);
        const Vec gas = raoult_gas_moles(act, n_org, orgs, T_K, V);
        Vec r(n_org + 1);
        for (int j = 0; j < n_org; ++j) r[j] = (n_total[j] - n_org_PM[j] - gas[j]) / total_scale;
        r[n_org] = aw - RH;
        return r;
    };
    Vec u0(n_org + 1), lb(n_org + 1), ub(n_org + 1);
    u0[0] = std::log(std::min(std::max(n_water0, lo_w), hi_w));
    lb[0] = log_lo;
    ub[0] = log_hi;
    for (int j = 0; j < n_org; ++j) {
        u0[1 + j] = std::min(std::max(n_org_PM0[j] / n_total[j], 0.0), 1.0);
        lb[1 + j] = 0.0;
        ub[1 + j] = 1.0;
    }
    const double itol = std::min(tol, 1.0e-10);
    const LeastSquaresResult r = least_squares_trf(residuals, u0, lb, ub, itol, itol, itol, max_iter * (n_org + 2));
    SolveOut o;
    o.n_water = std::exp(r.x[0]);
    o.n_org_PM.resize(n_org);
    for (int j = 0; j < n_org; ++j) o.n_org_PM[j] = std::min(std::max(r.x[1 + j], 0.0), 1.0) * n_total[j];
    double mx = 0.0;
    for (double v : r.fun) mx = std::max(mx, std::fabs(v));
    o.converged = mx < tol;
    o.it = r.nfev;
    return o;
}

/// numpy.geomspace(start, stop, num) (endpoint=True)
Vec geomspace(double start, double stop, int num) {
    const double ls = std::log10(start), le = std::log10(stop);
    Vec y(num);
    const int div = num - 1;
    const double step = (le - ls) / div;
    for (int i = 0; i < num; ++i) y[i] = i * step + ls;
    y[num - 1] = le;
    for (int i = 0; i < num; ++i) y[i] = std::pow(10.0, y[i]);
    y[0] = start;
    y[num - 1] = stop;
    return y;
}

SolveOut pseudo_transient(const AwFunc& aw_func, const std::vector<VolatileSpecies>& orgs, double T_K, double RH,
                          double V, const Vec& n_org_PM0, double n_water0, double total_scale, double lo, double hi,
                          int max_iter, double tol, int n_stages) {
    const double aw0 = aw_func(n_water0, n_org_PM0, nullptr);
    const double RH0 = std::min(std::max(aw0, 1.0e-6), 1.0 - 1.0e-9);
    const double RH_target = std::min(std::max(RH, 1.0e-6), 1.0 - 1.0e-9);
    Vec stages;
    if (n_stages < 2 || std::fabs(RH0 - RH_target) <= 1e-8 + 1e-5 * std::fabs(RH_target)) {
        stages = {RH_target};
    } else {
        const double om0 = std::max(1.0 - RH0, 1.0e-6), omt = std::max(1.0 - RH_target, 1.0e-9);
        stages = geomspace(om0, omt, n_stages);
        for (double& s : stages) s = 1.0 - s;
        stages.back() = RH_target;
    }
    double n_water = n_water0;
    Vec n_org_PM = n_org_PM0;
    int total_nfev = 0;
    bool converged = false;
    for (double RH_stage : stages) {
        SolveOut o = joint_lm(aw_func, orgs, T_K, RH_stage, V, n_org_PM, n_water, total_scale, lo, hi, max_iter, tol);
        n_water = o.n_water;
        n_org_PM = o.n_org_PM;
        converged = o.converged;
        total_nfev += o.it;
        if (!converged) break;
    }
    return {n_water, n_org_PM, converged, total_nfev};
}

}  // namespace

GPResult gp_partition(const Component& salt, const std::vector<VolatileSpecies>& organics, double n_salt, double T_K,
                      double RH, double V_gas_m3, const GPOptions& opt) {
    std::vector<Component> components{{1, "water", {{16, 1}}}};
    for (const auto& o : organics) components.push_back(o.component);
    components.push_back(salt);
    ActivityModel model(components);
    const int n_org = static_cast<int>(organics.size());

    Vec n_org_PM0(n_org);
    for (int j = 0; j < n_org; ++j) n_org_PM0[j] = organics[j].n_total;
    const double s0 = sum(n_org_PM0);
    const double total_scale = std::max(n_salt + s0, 1.0e-300);
    const double n_water0 = s0 > 0 ? s0 : 1.0e-6 * total_scale;
    double lo = 1.0e-6 * total_scale, hi = 1.0e6 * total_scale;
    if (opt.has_bracket) {
        lo = opt.bracket_lo;
        hi = opt.bracket_hi;
    }
    Vec xbuf;
    AwFunc aw_fast = [&](double nw, const Vec& n_org_PM, Vec* act) {
        Vec n(n_org + 2);
        n[0] = nw;
        for (int j = 0; j < n_org; ++j) n[1 + j] = n_org_PM[j];
        n[n_org + 1] = n_salt;
        const double s = sum(n);
        for (double& v : n) v /= s;
        ActivityTerms r = model.evaluate(n, T_K, Basis::Mole);
        if (act) *act = r.activity;
        return r.activity[0];
    };
    SolveOut so;
    switch (opt.method) {
        case GPMethod::LM:
            so = joint_lm(aw_fast, organics, T_K, RH, V_gas_m3, n_org_PM0, n_water0, total_scale, lo, hi, opt.max_iter,
                          opt.tol);
            break;
        case GPMethod::PseudoTransient:
            so = pseudo_transient(aw_fast, organics, T_K, RH, V_gas_m3, n_org_PM0, n_water0, total_scale, lo, hi,
                                  opt.max_iter, opt.tol, opt.n_stages);
            break;
        case GPMethod::SuccessiveSubstitution:
            so = successive_substitution(aw_fast, organics, T_K, RH, V_gas_m3, n_org_PM0, n_water0, total_scale, lo, hi,
                                         opt.max_iter, opt.relax, opt.tol);
            break;
    }
    Vec b_final(n_org + 2);
    b_final[0] = so.n_water;
    for (int j = 0; j < n_org; ++j) b_final[1 + j] = so.n_org_PM[j];
    b_final[n_org + 1] = n_salt;
    const double bs = sum(b_final);
    for (double& v : b_final) v /= bs;
    const ActivityTerms fin = model.evaluate(b_final, T_K, Basis::Mole);

    GPResult res;
    res.RH = RH;
    res.converged = so.converged;
    res.n_iter = so.it;
    res.n_water_PM = so.n_water;
    res.n_org_PM = so.n_org_PM;
    res.activities_org.assign(fin.activity.begin() + 1, fin.activity.begin() + 1 + n_org);
    res.aw = fin.activity[0];
    if (opt.check_lle) {
        AiomfacGFE gfe(components, T_K);
        PepOptions po;
        po.tol = 1.0e-5;
        po.max_outer = 60;
        res.phases = solve_pep_gfe(gfe, b_final, po);
    } else {
        res.phases.n_phases = 1;
        res.phases.n_species = n_org + 2;
        res.phases.y = {1.0};
        res.phases.x = b_final;
        res.phases.converged = true;
    }
    res.n_org_gas.resize(n_org);
    for (int j = 0; j < n_org; ++j) res.n_org_gas[j] = std::max(organics[j].n_total - so.n_org_PM[j], 0.0);
    return res;
}

std::vector<int> distinct_phases(const PhaseSplitResult& ph, double y_min, double dx_min) {
    std::vector<int> keep;
    for (int i = 0; i < ph.n_phases; ++i)
        if (ph.y[i] > y_min) keep.push_back(i);
    if (keep.size() <= 1) {
        if (!keep.empty()) return keep;
        return {static_cast<int>(std::max_element(ph.y.begin(), ph.y.end()) - ph.y.begin())};
    }
    std::vector<int> out;
    const int n = ph.n_species;
    for (int i : keep) {
        bool dup = false;
        for (int j : out) {
            double m = 0.0;
            for (int k = 0; k < n; ++k) m = std::max(m, std::fabs(ph.x[i * n + k] - ph.x[j * n + k]));
            if (m < dx_min) {
                dup = true;
                break;
            }
        }
        if (!dup) out.push_back(i);
    }
    return out;
}

double c_star_OA(const VolatileSpecies& s, double gamma_OA, double T_K) {
    return gamma_OA * s.p0_Pa * s.M / (R_GAS * T_K);
}

double c_star_PM(const VolatileSpecies& s, double gamma_PM, double /*x_org_in_PM_basis*/, double M_PM_mean,
                 double T_K) {
    return gamma_PM * s.p0_Pa * M_PM_mean / (R_GAS * T_K);
}

}  // namespace aiomfac
