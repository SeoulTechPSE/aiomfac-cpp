// Golden tests: C++ against the Python port (round-off level) and against the instrumented Fortran (no worse than
// the Python port). Data: tests/golden/activity.json (tools/make_golden.py).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "aiomfac/activity_model.hpp"
#include "aiomfac/species_model.hpp"

using json = nlohmann::json;
using namespace aiomfac;

namespace {

int g_failures = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 40) std::printf("FAIL: %s\n", what.c_str());
    }
}

/// max |a - b| / max(1, |b|); -1 if the shapes differ
double scaled(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return 1e300;
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]) / std::max(1.0, std::fabs(b[i])));
    return m;
}

std::vector<double> head(const std::vector<double>& v, int n) { return std::vector<double>(v.begin(), v.begin() + n); }

std::vector<Component> components_of(const json& s) {
    std::vector<Component> cs;
    for (const auto& c : s["components"]) {
        Component k;
        k.number = c["number"];
        k.name = c["name"];
        for (const auto& sq : c["subgroups"]) k.subgroups.emplace_back(sq[0].get<int>(), sq[1].get<int>());
        cs.push_back(k);
    }
    return cs;
}

std::map<std::string, std::vector<double>> stages(const ActivityTerms& r, int nc, int na) {
    return {{"wtf", r.wtf},
            {"x", r.x},
            {"xn", r.xn},
            {"smc", head(r.smc, nc)},
            {"sma", head(r.sma, na)},
            {"ln_gamma_lr", r.ln_gamma_lr},
            {"ln_gamma_mr", r.ln_gamma_mr},
            {"ln_gamma_sr", r.ln_gamma_sr},
            {"ln_gamma", r.ln_gamma},
            {"gamma_neutral", r.gamma_neutral},
            {"activity", r.activity},
            {"ionic_strength", {r.ionic_strength}}};
}

void test_golden() {
    const std::string path = std::string(AIOMFAC_GOLDEN_DIR) + "/activity.json";
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    json g = json::parse(f);
    std::printf("golden data from aiomfac-python %s\n", g["aiomfac_python_commit"].get<std::string>().c_str());
    std::printf("%-16s %6s %12s %12s %12s %12s\n", "system", "points", "max d(py)", "tol(py)", "max d(F)",
                "d(py,F)");
    for (const auto& s : g["systems"]) {
        const std::string id = s["id"];
        std::vector<Component> comps = components_of(s);
        if (!s["error"].is_null()) {
            bool threw = false;
            try {
                ActivityModel m(comps);
            } catch (const std::exception&) {
                threw = true;
            }
            check(threw, id + ": expected the model setup to fail (" + s["error"].get<std::string>() + ")");
            continue;
        }
        ActivityModel model(comps);
        const int nc = model.mixture().n_cation(), na = model.mixture().n_anion();
        const Basis basis = s["basis"] == "mole" ? Basis::Mole : Basis::Mass;
        // carbonate systems go through a MINPACK solve with xtol 1e-13: iterates can differ from scipy's in the
        // last digits, so agreement is at the solver tolerance rather than round-off
        bool carbonate = false;
        for (const auto& c : model.mixture().components)
            for (const auto& sq : c.subgroups)
                if (sq.first == 250 || sq.first == 262) carbonate = true;
        const double tol_py = carbonate ? 1e-7 : 1e-12;
        double max_py = 0.0, max_f = 0.0, max_pyf = 0.0;
        for (const auto& p : s["points"]) {
            const std::vector<double> comp = p["composition"].get<std::vector<double>>();
            ActivityTerms r = model.evaluate(comp, p["T_K"].get<double>(), basis);
            auto st = stages(r, nc, na);
            for (const auto& kv : st) {
                const auto ref = p["py"][kv.first];
                std::vector<double> b = ref.is_array() ? ref.get<std::vector<double>>()
                                                       : std::vector<double>{ref.get<double>()};
                double d = scaled(kv.second, b);
                max_py = std::max(max_py, d);
                check(d < tol_py, id + " " + p["kind"].get<std::string>() + " T=" + std::to_string(p["T_K"].get<double>()) +
                                      ": " + kv.first + " differs from Python by " + std::to_string(d));
            }
            if (p.contains("fortran")) {
                for (const auto& kv : p["fortran"].items()) {
                    const std::vector<double> fv = kv.value().get<std::vector<double>>();
                    const std::vector<double> pv = p["py"][kv.key()].get<std::vector<double>>();
                    const double d_cpp = scaled(st[kv.key()], fv);
                    const double d_py = scaled(pv, fv);
                    max_f = std::max(max_f, d_cpp);
                    max_pyf = std::max(max_pyf, d_py);
                    check(d_cpp <= std::max(1e-12, 10.0 * d_py),
                          id + ": " + kv.key() + " vs Fortran " + std::to_string(d_cpp) + " (Python: " +
                              std::to_string(d_py) + ")");
                }
            }
        }
        std::printf("%-16s %6zu %12.2e %12.0e %12.2e %12.2e\n", id.c_str(), s["points"].size(), max_py, tol_py, max_f,
                    max_pyf);
    }
}

void test_rejects_missing_parameters() {
    // toluene + NaCl: the aromatic main groups have no MR parameters with Na+/Cl- (as in the Python port)
    std::vector<Component> c = {{1, "Water", {{16, 1}}}, {2, "Toluene", {{9, 5}, {11, 1}}}, {3, "NaCl", {{201, 1}, {242, 1}}}};
    bool threw = false;
    try {
        ActivityModel m(c);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "toluene + NaCl must be rejected (no MR parameters)");
}

void test_input_file_reader() {
    // round trip through the AIOMFAC-web input format
    const std::string path = std::string(AIOMFAC_GOLDEN_DIR) + "/input_0001.txt";
    std::ifstream f(path);
    if (!f) {
        std::printf("(skipping input-file test: %s not found)\n", path.c_str());
        return;
    }
    InputCase ic = read_input_file(path);
    check(ic.components.size() == 6 && ic.T_K.size() == 12, "input_0001.txt: 6 components, 12 points");
}

void test_species_jacobian() {
    // exact Jacobian (dual numbers) against central differences of ln_a; also with a CO2(aq) species
    const std::vector<Component> comps = {{1, "Water", {{16, 1}}},
                                          {2, "pinic_acid", {{1, 2}, {2, 2}, {3, 2}, {4, 1}, {137, 2}}},
                                          {3, "NaCl", {{202, 1}, {242, 1}}}};
    for (bool co2 : {false, true}) {
        SpeciesModel sm(comps, true, {{true, 0}, {false, 0}}, co2);
        const int N = sm.n_species();
        check(N == (co2 ? 5 : 4), "species count");
        const std::vector<std::vector<double>> pts = {{1.0, 0.05, 0.2, 0.2, 1e-4}, {0.3, 0.6, 1e-3, 1e-3, 1e-6},
                                                      {2.0, 1e-4, 0.8, 0.8, 1e-3}};
        for (double T : {270.0, 298.15, 313.0}) {
            for (const auto& p : pts) {
                std::vector<double> n(p.begin(), p.begin() + N), J(N * N), J2(N * N), la(N), la2(N), up(N), dn(N);
                sm.jacobian(n.data(), T, J.data());
                sm.ln_a_and_jacobian(n.data(), T, la2.data(), J2.data());
                sm.ln_a(n.data(), T, la.data());
                check(la == la2 && J == J2, "ln_a_and_jacobian equals ln_a + jacobian");
                double err = 0.0, scale = 1.0;
                for (int j = 0; j < N; ++j) {
                    const double h = 1e-6 * n[j];
                    std::vector<double> np_ = n, nm = n;
                    np_[j] += h;
                    nm[j] -= h;
                    sm.ln_a(np_.data(), T, up.data());
                    sm.ln_a(nm.data(), T, dn.data());
                    for (int i = 0; i < N; ++i) {
                        const double fd = (up[i] - dn[i]) / (2 * h);
                        err = std::max(err, std::fabs(fd - J[i * N + j]) * n[j]);
                        scale = std::max(scale, std::fabs(J[i * N + j]) * n[j]);
                    }
                }
                check(err / scale < 1e-7, "species Jacobian vs central differences (co2=" + std::to_string(co2) +
                                              ", T=" + std::to_string(T) + "): " + std::to_string(err / scale));
            }
        }
    }
}

}  // namespace

int main() {
    try {
        test_golden();
        test_rejects_missing_parameters();
        test_input_file_reader();
        test_species_jacobian();
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 2;
    }
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
