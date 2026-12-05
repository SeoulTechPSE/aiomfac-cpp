// gp_partition against aiomfac_py.gp_partition: tests/golden/gp_partition.json (tools/make_golden_gp.py).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "aiomfac/gp_partition.hpp"

using json = nlohmann::json;
using namespace aiomfac;

namespace {
int g_failures = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what.c_str());
    }
}
Component comp(const json& c) {
    Component cc{c[0].get<int>(), c[1].get<std::string>(), {}};
    for (const auto& sg : c[2]) cc.subgroups.push_back({sg[0].get<int>(), sg[1].get<int>()});
    return cc;
}
std::vector<double> flat(const json& a) {
    std::vector<double> v;
    for (const auto& e : a) {
        if (e.is_array())
            for (const auto& x : e) v.push_back(x.get<double>());
        else
            v.push_back(e.get<double>());
    }
    return v;
}
}  // namespace

int main() {
    std::ifstream f(std::string(AIOMFAC_GOLDEN_DIR) + "/gp_partition.json");
    if (!f) {
        std::printf("missing gp_partition.json\n");
        return 1;
    }
    const json gd = json::parse(f);
    double worst = 0.0;
    for (const auto& c : gd) {
        std::vector<VolatileSpecies> orgs;
        for (const auto& o : c["organics"])
            orgs.push_back({comp(o["component"]), o["M"].get<double>(), o["p0_Pa"].get<double>(),
                            o["n_total"].get<double>()});
        GPOptions opt;
        const json& kw = c["kw"];
        if (kw.contains("method")) {
            const std::string m = kw["method"].get<std::string>();
            opt.method = m == "successive_substitution" ? GPMethod::SuccessiveSubstitution : GPMethod::PseudoTransient;
        }
        if (kw.contains("max_iter")) opt.max_iter = kw["max_iter"].get<int>();
        if (kw.contains("tol")) opt.tol = kw["tol"].get<double>();
        if (kw.contains("check_lle")) opt.check_lle = kw["check_lle"].get<bool>();
        const std::string id = c["name"].get<std::string>() + " RH=" + c["RH"].dump() + " " + kw.dump();
        const GPResult r = gp_partition(comp(c["salt"]), orgs, c["n_salt"].get<double>(), c["T_K"].get<double>(),
                                        c["RH"].get<double>(), c["V_gas_m3"].get<double>(), opt);
        // the state, relative to the total organic amount / to n_water
        const std::vector<double> pm = flat(c["n_org_PM"]);
        double d = std::fabs(r.n_water_PM - c["n_water_PM"].get<double>()) / c["n_water_PM"].get<double>();
        for (size_t j = 0; j < pm.size(); ++j) d = std::max(d, std::fabs(r.n_org_PM[j] - pm[j]) / orgs[j].n_total);
        d = std::max(d, std::fabs(r.aw - c["aw"].get<double>()));
        const bool chaotic = !c["converged"].get<bool>();   // a non-converged fixed point: compare loosely
        if (!chaotic) worst = std::max(worst, d);
        std::printf("%-58s conv %d/%d  n_iter %4d/%4d  state diff %.2e  phases %d/%zu\n", id.c_str(), r.converged,
                    c["converged"].get<bool>(), r.n_iter, c["n_iter"].get<int>(), d, r.phases.n_phases,
                    c["phases_y"].size());
        check(r.converged == c["converged"].get<bool>(), id + ": converged flag");
        check(d < (chaotic ? 1e-2 : 1e-6), id + ": state");
        check(r.phases.n_phases == static_cast<int>(c["phases_y"].size()), id + ": number of LLE phases");
        if (r.phases.n_phases == static_cast<int>(c["phases_y"].size()) && !chaotic) {
            // phase amounts all; compositions only of phases that carry material (y > 1e-3): the composition of a
            // vanishing phase (y ~ 1e-6) in a solve that stops at max_outer is not determined to round-off
            double dp = 0.0;
            const std::vector<double> y = flat(c["phases_y"]), x = flat(c["phases_x"]);
            const size_t ns = x.size() / y.size();
            for (size_t i = 0; i < y.size(); ++i) {
                dp = std::max(dp, std::fabs(r.phases.y[i] - y[i]));
                if (y[i] > 1e-3)
                    for (size_t k = 0; k < ns; ++k) dp = std::max(dp, std::fabs(r.phases.x[i * ns + k] - x[i * ns + k]));
            }
            std::printf("    LLE phases: max difference %.2e\n", dp);
            // a diagnostic LLE solve that stops at max_outer (not converged) is compared loosely
            const bool lle_conv = c["phases_converged"].get<bool>();
            check(r.phases.converged == lle_conv, id + ": LLE converged flag");
            check(dp < (lle_conv ? 1e-5 : 1e-3), id + ": LLE phases differ by " + std::to_string(dp));
        }
    }
    std::printf("worst state difference (converged cases) %.2e\n%d checks, %d failures\n", worst, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
