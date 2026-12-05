// The SciPy ports (brentq, least_squares trf) against SciPy: tests/golden/optimize.json (tools/make_golden_optimize.py).
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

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
    std::printf("worst least_squares solution difference %.2e\n%d checks, %d failures\n", worst, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
