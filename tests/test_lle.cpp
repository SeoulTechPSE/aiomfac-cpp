// LLE (interior-point solver) against aiomfac_py.lle: tests/golden/lle.json (tools/make_golden_lle.py).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "aiomfac/lle.hpp"
#include "aiomfac/spinodal.hpp"

using json = nlohmann::json;
using namespace aiomfac;

namespace {

int g_failures = 0, g_checks = 0;
double g_worst_state = 0.0, g_worst_fn = 0.0, g_worst_spin = 0.0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 40) std::printf("FAIL: %s\n", what.c_str());
    }
}

std::vector<double> flat(const json& a) {
    std::vector<double> v;
    if (a.is_array() && !a.empty() && a[0].is_array())
        for (const auto& r : a)
            for (const auto& e : r) v.push_back(e.get<double>());
    else
        for (const auto& e : a) v.push_back(e.get<double>());
    return v;
}

double maxdiff(const std::vector<double>& a, const std::vector<double>& b, bool relative = false) {
    if (a.size() != b.size()) return 1e300;
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = std::fabs(a[i] - b[i]);
        if (relative) d /= 1.0 + std::fabs(b[i]);
        m = std::max(m, d);
    }
    return m;
}

/// tests/test_lle.py's regular-solution toy
class RegularSolution : public GibbsEnergyFunction {
public:
    explicit RegularSolution(double omega) : om_(omega) {}
    int n_species() const override { return 2; }
    double g(const double* x) override {
        const double s = x[0] + x[1], x1 = x[0] / s, x2 = x[1] / s;
        return s * (x1 * std::log(x1) + x2 * std::log(x2) + om_ * x1 * x2);
    }
    void grad(const double* x, double* o) override {
        const double s = x[0] + x[1], x1 = x[0] / s, x2 = x[1] / s;
        o[0] = std::log(x1) + om_ * x2 * x2;
        o[1] = std::log(x2) + om_ * x1 * x1;
    }
    void hess(const double* x, double* H) override {
        const double s = x[0] + x[1], x1 = x[0] / s, x2 = x[1] / s;
        H[0] = (1.0 / x1 - 2.0 * om_ * x2) / s;
        H[3] = (1.0 / x2 - 2.0 * om_ * x1) / s;
        H[1] = H[2] = -x1 * H[0] / x2;
    }

private:
    double om_;
};

void compare_result(const PhaseSplitResult& r, const json& e, const std::string& id, double tol) {
    const std::vector<double> y = flat(e["y"]), x = flat(e["x"]);
    check(r.n_phases == static_cast<int>(y.size()), id + ": number of phases " + std::to_string(r.n_phases) +
                                                       " vs " + std::to_string(y.size()));
    check(r.converged == e["converged"].get<bool>(), id + ": converged flag");
    if (r.n_outer_iter != e["n_outer_iter"].get<int>())
        std::printf("note: %s: %d outer iterations (Python %d)\n", id.c_str(), r.n_outer_iter,
                    e["n_outer_iter"].get<int>());
    if (r.n_phases != static_cast<int>(y.size())) return;
    const double d = std::max(maxdiff(r.y, y), maxdiff(r.x, x));
    g_worst_state = std::max(g_worst_state, d);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2e", d);
    check(d < tol, id + ": phase amounts/compositions differ by " + buf);
}

void test_golden() {
    const std::string path = std::string(AIOMFAC_GOLDEN_DIR) + "/lle.json";
    std::ifstream f(path);
    if (!f) {
        std::printf("missing %s\n", path.c_str());
        ++g_failures;
        return;
    }
    json gd = json::parse(f);
    const double T = gd["T_K"].get<double>();
    for (const auto& s : gd["systems"]) {
        const std::string name = s["name"].get<std::string>();
        std::vector<Component> comps;
        for (const auto& c : s["components"]) {
            Component cc{c[0].get<int>(), c[1].get<std::string>(), {}};
            for (const auto& sg : c[2]) cc.subgroups.push_back({sg[0].get<int>(), sg[1].get<int>()});
            comps.push_back(cc);
        }
        AiomfacGFE gfe(comps, T);
        const int n = gfe.n_species();
        for (const auto& p : s["points"]) {
            const std::vector<double> x = flat(p["x"]);
            std::vector<double> gr(n), H(n * n);
            const double gv = gfe.g(x.data());
            gfe.grad(x.data(), gr.data());
            gfe.hess(x.data(), H.data());
            const double dg = std::fabs(gv - p["g"].get<double>()) / (1 + std::fabs(gv));
            const double dgr = maxdiff(gr, flat(p["grad"]), true);
            const double dh = maxdiff(H, flat(p["hess"]), true);
            g_worst_fn = std::max({g_worst_fn, dg, dgr, dh * 1e-4});
            check(dg < 1e-12 && dgr < 1e-12, name + ": g / grad");
            check(dh < 1e-8, name + ": hess (central differences) differs by " + std::to_string(dh));
            // spinodal: second differences of g amplify round-off by 1/h^2 ~ 4e6
            for (const char* key : {"reduced_hessian", "reduced_hessian_dep0"}) {
                const std::vector<double> Re = flat(p[key]);
                const std::vector<double> R = reduced_hessian(gfe, x, std::string(key) == "reduced_hessian" ? -1 : 0);
                double sc = 1.0;
                for (double v : Re) sc = std::max(sc, std::fabs(v));
                const double d = maxdiff(R, Re) / sc;
                g_worst_spin = std::max(g_worst_spin, d);
                check(d < 1e-6, name + ": " + key + " differs by " + std::to_string(d));
            }
            const double L = stability_determinant(gfe, x), Le = p["stability_determinant"].get<double>();
            check(std::fabs(L - Le) <= 1e-5 * (1e-3 + std::fabs(Le)), name + ": stability determinant");
        }
        for (const auto& sv : s["solves"]) {
            const PhaseSplitResult r = solve_pep(comps, flat(sv["b"]), T);
            compare_result(r, sv, name + " b=" + sv["b"].dump(), 1e-7);
        }
    }
    for (const auto& sm : gd["stability_maps"]) {
        std::vector<Component> comps;
        for (const auto& c : sm["components"]) {
            Component cc{c[0].get<int>(), c[1].get<std::string>(), {}};
            for (const auto& sg : c[2]) cc.subgroups.push_back({sg[0].get<int>(), sg[1].get<int>()});
            comps.push_back(cc);
        }
        const std::vector<double> L = stability_map(comps, T, flat(sm["X"]));
        const auto& Le = sm["L"];
        check(L.size() == Le.size(), "stability map size");
        for (size_t i = 0; i < L.size() && i < Le.size(); ++i) {
            const std::string id = sm["name"].get<std::string>() + " map point " + std::to_string(i);
            if (Le[i].is_null()) {
                check(std::isnan(L[i]), id + ": expected NaN");
                continue;
            }
            const double le = Le[i].get<double>();
            const double d = std::fabs(L[i] - le) / (1e-3 + std::fabs(le));
            g_worst_spin = std::max(g_worst_spin, d);
            check(d < 1e-5 && (L[i] < 0) == (le < 0), id + ": L differs");
        }
    }
    for (const auto& t : gd["toy"]) {
        RegularSolution gfe(t["omega"].get<double>());
        PepOptions opt;
        opt.tol = t["tol"].get<double>();
        opt.max_outer = t["max_outer"].get<int>();
        const PhaseSplitResult r = solve_pep_gfe(gfe, flat(t["b"]), opt);
        compare_result(r, t, "toy omega=" + t["omega"].dump() + " b=" + t["b"].dump(), 1e-7);
    }
}

}  // namespace

int main() {
    try {
        test_golden();
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 2;
    }
    std::printf("worst |state difference| vs Python %.2e, worst g/grad relative difference %.2e\n", g_worst_state,
                g_worst_fn);
    std::printf("worst spinodal (reduced Hessian / L) relative difference %.2e\n", g_worst_spin);
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
