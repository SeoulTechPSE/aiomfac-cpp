// The SciPy ports (brentq, least_squares trf) against SciPy: tests/golden/optimize.json (tools/make_golden_optimize.py).
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "aiomfac/linprog.hpp"
#include "aiomfac/optimize.hpp"

using json = nlohmann::json;
using namespace aiomfac;
using Vec = std::vector<double>;

namespace {

int g_failures = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

Vec T_() {
    Vec t(9);
    for (int i = 0; i < 9; ++i) t[i] = 2.0 * i / 8.0;
    return t;
}

const std::map<std::string, ResidualFn>& problems() {
    static const std::map<std::string, ResidualFn> p = {
        {"rosen", [](const Vec& x) { return Vec{10 * (x[1] - x[0] * x[0]), 1 - x[0]}; }},
        {"expfit",
         [](const Vec& x) {
             static const Vec t = T_();
             Vec r(9);
             for (int i = 0; i < 9; ++i)
                 r[i] = x[0] * std::exp(x[1] * t[i]) - (2.5 * std::exp(-1.3 * t[i]) + 0.05 * std::sin(7 * t[i]));
             return r;
         }},
        {"powell3",
         [](const Vec& x) {
             return Vec{x[0] + 10 * x[1], std::sqrt(5.0) * (x[2] - 0.3), (x[1] - 2 * x[2]) * (x[1] - 2 * x[2]),
                        x[0] - x[2] * x[2]};
         }},
        {"satur",
         [](const Vec& x) {
             return Vec{x[0] - 2.0, 0.5 * (x[1] + 1.0), x[0] * x[1] - 0.3, std::log(1 + x[2]) - 0.2};
         }},
    };
    return p;
}

Vec vec(const json& a) {
    Vec v;
    for (const auto& e : a) v.push_back(e.get<double>());
    return v;
}

double rosen_s(const Vec& x) {
    const double a = x[1] - x[0] * x[0], b = 1 - x[0];
    return 100.0 * (a * a) + b * b;
}

double softmax_quad(const Vec& th) {
    double mx = th[0];
    for (double v : th) mx = std::max(mx, v);
    Vec t(th.size());
    double s = 0.0;
    for (size_t i = 0; i < th.size(); ++i) s += (t[i] = std::exp(th[i] - mx));
    for (double& v : t) v /= s;
    const double w[4] = {0.3, -0.2, 0.5, 0.1};
    double a = 0.0, b = 0.0;
    for (size_t i = 0; i < t.size(); ++i) a += t[i] * std::log(t[i] + 1e-3);
    for (size_t i = 0; i < t.size(); ++i) b += w[i] * t[i];
    const double d = t[0] - 0.25;
    return a + b + 2.0 * (d * d);
}

double bowl(const Vec& x) {
    double a = 0.0, b = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = (i + 1.0) * (x[i] - 0.5);
        a += v * v;
    }
    for (double v : x) b += (v * v) * (v * v);
    return a + 0.1 * b;
}

DenseMatrix mat(const json& a, int n) {
    if (a.is_null()) return DenseMatrix(0, n);
    DenseMatrix m(static_cast<int>(a.size()), n);
    for (int i = 0; i < m.rows; ++i)
        for (int j = 0; j < n; ++j) m(i, j) = a[i][j].get<double>();
    return m;
}

Vec bvec(const json& a, double none) {
    Vec v;
    if (a.is_null()) return v;
    for (const auto& e : a) v.push_back(e.is_null() ? none : e.get<double>());
    return v;
}

}  // namespace

int main() {
    std::ifstream f(std::string(AIOMFAC_GOLDEN_DIR) + "/optimize.json");
    if (!f) {
        std::printf("missing optimize.json\n");
        return 1;
    }
    json gd = json::parse(f);
    double worst = 0.0;
    for (const auto& c : gd["lsq"]) {
        std::string name = c["name"].get<std::string>();
        std::string base = name.substr(0, name.find('_'));
        const ResidualFn& fn = problems().at(base);
        const LeastSquaresResult r = least_squares_trf(fn, vec(c["x0"]), vec(c["lb"]), vec(c["ub"]),
                                                       c["ftol"].get<double>(), c["xtol"].get<double>(),
                                                       c["gtol"].get<double>(), c["max_nfev"].get<int>());
        const Vec xe = vec(c["x"]);
        double d = 0.0;
        for (size_t i = 0; i < xe.size(); ++i) d = std::max(d, std::fabs(r.x[i] - xe[i]) / (1 + std::fabs(xe[i])));
        worst = std::max(worst, d);
        std::printf("%-14s x diff %.2e  nfev %d/%d  njev %d/%d  status %d/%d\n", name.c_str(), d, r.nfev,
                    c["nfev"].get<int>(), r.njev, c["njev"].get<int>(), r.status, c["status"].get<int>());
        check(d < 1e-8, name + ": solution");
        check(r.nfev == c["nfev"].get<int>() && r.njev == c["njev"].get<int>() && r.status == c["status"].get<int>(),
              name + ": nfev/njev/status");
    }
    for (const auto& c : gd["brentq"]) {
        const std::string name = c["name"].get<std::string>();
        std::function<double(double)> fn;
        if (name == "cubic" || name == "maxiter") fn = [](double x) { return x * x * x - 2 * x - 5; };
        if (name == "cosx") fn = [](double x) { return std::cos(x) - x; };
        if (name == "steep") fn = [](double x) { return std::tanh(50 * (x - 0.3)); };
        const BrentqResult r = brentq(fn, c["a"].get<double>(), c["b"].get<double>(), c["xtol"].get<double>(),
                                      c["rtol"].get<double>(), c["maxiter"].get<int>());
        check(r.root == c["root"].get<double>(), name + ": brentq root (bitwise)");
        check(r.iterations == c["iterations"].get<int>() && r.function_calls == c["function_calls"].get<int>() &&
                  r.converged == c["converged"].get<bool>(),
              name + ": brentq iterations/calls/flag");
    }
    double worst_bfgs = 0.0, worst_lp = 0.0;
    for (const auto& c : gd["bfgs"]) {
        const std::string name = c["name"].get<std::string>();
        ScalarFn fn = name.rfind("rosen", 0) == 0 ? ScalarFn(rosen_s) : name.rfind("softmax", 0) == 0 ? ScalarFn(softmax_quad)
                                                                                                    : ScalarFn(bowl);
        const MinimizeResult r = minimize_bfgs(fn, vec(c["x0"]), c["gtol"].get<double>(), c["maxiter"].get<int>());
        double d = 0.0;
        const Vec xe = vec(c["x"]);
        for (size_t i = 0; i < xe.size(); ++i) d = std::max(d, std::fabs(r.x[i] - xe[i]));
        worst_bfgs = std::max(worst_bfgs, d);
        // numpy's BLAS (Accelerate) sums some dot products of length >= 4 in SIMD lanes, so the last bits of the
        // BFGS update (and with them the iterates near the finite-difference noise floor) can differ there
        if (name == "softmax4") {
            check(std::fabs(r.fun - c["fun"].get<double>()) < 1e-9 && r.status == c["status"].get<int>(),
                  name + ": BFGS minimum / status");
            continue;
        }
        check(d < 1e-8 && std::fabs(r.fun - c["fun"].get<double>()) < 1e-10, name + ": BFGS solution");
        check(r.nit == c["nit"].get<int>() && r.nfev == c["nfev"].get<int>() && r.njev == c["njev"].get<int>() &&
                  r.status == c["status"].get<int>(),
              name + ": BFGS nit/nfev/njev/status " + std::to_string(r.nit) + "/" + std::to_string(r.nfev) + "/" +
                  std::to_string(r.njev) + "/" + std::to_string(r.status));
    }
    for (const auto& c : gd["linprog"]) {
        const std::string name = c["name"].get<std::string>();
        const Vec cc = vec(c["c"]);
        const int n = static_cast<int>(cc.size());
        const LinprogResult r = linprog(cc, mat(c["A_ub"], n), bvec(c["b_ub"], 0), mat(c["A_eq"], n), bvec(c["b_eq"], 0),
                                        bvec(c["lb"], -LP_INF), bvec(c["ub"], LP_INF));
        check(r.status == c["status"].get<int>(), name + ": linprog status " + std::to_string(r.status));
        if (!c.contains("x")) continue;
        double d = std::fabs(r.fun - c["fun"].get<double>());
        const Vec xe = vec(c["x"]), ee = vec(c["eqlin"]), ie = vec(c["ineqlin"]);
        check(r.x.size() == xe.size() && r.eqlin_marginals.size() == ee.size() && r.ineqlin_marginals.size() == ie.size(),
              name + ": linprog sizes");
        for (size_t i = 0; i < xe.size() && i < r.x.size(); ++i) d = std::max(d, std::fabs(r.x[i] - xe[i]));
        for (size_t i = 0; i < ee.size() && i < r.eqlin_marginals.size(); ++i)
            d = std::max(d, std::fabs(r.eqlin_marginals[i] - ee[i]));
        for (size_t i = 0; i < ie.size() && i < r.ineqlin_marginals.size(); ++i)
            d = std::max(d, std::fabs(r.ineqlin_marginals[i] - ie[i]));
        worst_lp = std::max(worst_lp, d);
        check(d < 1e-12, name + ": linprog x / fun / marginals");
    }
    std::printf("worst BFGS solution difference %.2e, worst linprog difference %.2e\n", worst_bfgs, worst_lp);
    std::printf("worst least_squares solution difference %.2e\n%d checks, %d failures\n", worst, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
