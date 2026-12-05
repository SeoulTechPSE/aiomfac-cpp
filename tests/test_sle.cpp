// Solids / gases data and the SLE solver against aiomfac_py: tests/golden/sle.json (tools/make_golden_sle.py).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "aiomfac/sle.hpp"
#include "aiomfac/solids.hpp"

using json = nlohmann::json;
using namespace aiomfac;

namespace {
int g_failures = 0, g_checks = 0;
double g_worst_k = 0.0, g_worst_state = 0.0, g_worst_aq = 0.0;
int g_iter_notes = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 40) std::printf("FAIL: %s\n", what.c_str());
    }
}

void test_solids(const json& gd) {
    std::vector<double> Ts;
    for (const auto& t : gd["T"]) Ts.push_back(t.get<double>());
    check(solids().size() == gd["solids"].size(), "number of solids");
    for (const auto& [key, e] : gd["solids"].items()) {
        const Solid& s = solid(key);
        const std::pair<const char*, KMode> modes[] = {{"default", KMode::Default}, {"fitted", KMode::Fitted},
                                                       {"anchored", KMode::Anchored}, {"thermo", KMode::Thermo}};
        for (const auto& m : modes)
            for (size_t i = 0; i < Ts.size(); ++i) {
                const double v = s.ln_k(Ts[i], m.second), ve = e[m.first][i].get<double>();
                const double d = std::fabs(v - ve) / (1 + std::fabs(ve));
                g_worst_k = std::max(g_worst_k, d);
                check(d < 1e-14, key + " ln K (" + m.first + ") at T=" + std::to_string(Ts[i]));
            }
        for (size_t i = 0; i < Ts.size(); ++i)
            check(std::fabs(s.ln_k_eff(Ts[i], std::log(0.5)) - e["ln_k_eff_rh05"][i].get<double>()) < 1e-13,
                  key + " ln K_eff");
        check(s.charge_balance() == e["charge_balance"].get<int>(), key + " charge balance");
    }
    for (const auto& [key, e] : gd["gases"].items())
        for (size_t i = 0; i < Ts.size(); ++i) {
            const double v = gas(key).ln_k(Ts[i]), ve = e[i].get<double>();
            g_worst_k = std::max(g_worst_k, std::fabs(v - ve) / (1 + std::fabs(ve)));
            check(std::fabs(v - ve) / (1 + std::fabs(ve)) < 1e-14, key + " gas ln K");
        }
    for (const auto& c : gd["solids_for_ions"]) {
        std::vector<std::string> ions;
        for (const auto& i : c["ions"]) ions.push_back(i.get<std::string>());
        std::vector<std::string> got;
        for (const Solid* s : solids_for_ions(ions)) got.push_back(s->key);
        std::vector<std::string> exp;
        for (const auto& k : c["solids"]) exp.push_back(k.get<std::string>());
        check(got == exp, "solids_for_ions " + c["ions"].dump());
    }
}
std::map<std::string, double> feed_of(const json& o) {
    std::map<std::string, double> f;
    for (const auto& [k, v] : o.items()) f[k] = v.get<double>();
    return f;
}

NamedValues pairs_of(const json& a) {
    NamedValues r;
    for (const auto& kv : a) r.emplace_back(kv[0].get<std::string>(), kv[1].get<double>());
    return r;
}

/// |a - b| scaled by `scale`; keys (and their order) must agree
double cmp_named(const NamedValues& got, const json& exp, double scale, const std::string& id, const char* what) {
    std::vector<std::string> kg, ke;
    for (const auto& kv : got) kg.push_back(kv.first);
    for (const auto& [k, v] : exp.items()) ke.push_back(k);
    // nlohmann::json objects are sorted by key; compare as sets, values by key
    std::vector<std::string> sg = kg, se = ke;
    std::sort(sg.begin(), sg.end());
    std::sort(se.begin(), se.end());
    check(sg == se, id + ": keys of " + what);
    if (sg != se) return 0.0;
    double d = 0.0;
    for (const auto& kv : got) d = std::max(d, std::fabs(kv.second - exp[kv.first].get<double>()) / scale);
    return d;
}

void compare_result(const SLEResult& r, const json& e, const std::string& id) {
    check(r.status == e["status"].get<std::string>(),
          id + ": status " + r.status + " vs " + e["status"].get<std::string>());
    if (r.status != e["status"].get<std::string>()) return;
    check(r.message == e["message"].get<std::string>(), id + ": message '" + r.message + "'");
    double scale = 1e-300;
    for (const auto& [k, v] : e["feed"].items()) scale = std::max(scale, std::fabs(v.get<double>()));
    std::vector<std::string> act;
    for (const auto& a : e["active"]) act.push_back(a.get<std::string>());
    std::vector<std::string> ions;
    for (const auto& a : e["ions"]) ions.push_back(a.get<std::string>());
    check(r.ions == ions, id + ": ions");
    // amounts relative to the feed scale, activities / saturation indices absolute, water relative
    double d = 0.0;
    d = std::max(d, cmp_named(r.feed, e["feed"], scale, id, "feed"));
    d = std::max(d, cmp_named(r.solids, e["solids"], scale, id, "solids"));
    d = std::max(d, cmp_named(r.aq_ions, e["aq_ions"], scale, id, "aq_ions"));
    d = std::max(d, cmp_named(r.gas, e["gas"], scale, id, "gas"));
    double pmax = 1e-300;
    for (const auto& [k, v] : e["p_gas"].items()) pmax = std::max(pmax, std::fabs(v.get<double>()));
    d = std::max(d, cmp_named(r.p_gas, e["p_gas"], pmax, id, "p_gas"));
    d = std::max(d, cmp_named(r.ln_a, e["ln_a"], 1.0, id, "ln_a"));
    d = std::max(d, cmp_named(r.si, e["si"], 1.0, id, "si"));
    double mmax = 1e-300;
    for (const auto& [k, v] : e["molality"].items()) mmax = std::max(mmax, std::fabs(v.get<double>()));
    d = std::max(d, cmp_named(r.molality, e["molality"], mmax, id, "molality"));
    const double we = e["water_kg"].get<double>();
    d = std::max(d, std::fabs(r.water_kg - we) / std::max(std::fabs(we), 1e-300 + (we == 0 ? 1.0 : 0.0)));
    d = std::max(d, std::fabs(r.gibbs - e["gibbs"].get<double>()) / (scale * (1.0 + std::fabs(e["gibbs"].get<double>() / scale))));
    d = std::max(d, std::fabs(r.rh - e["rh"].get<double>()));
    g_worst_state = std::max(g_worst_state, d);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2e", d);
    check(d < 1e-6, id + ": state differs by " + buf);
    std::vector<std::string> as = act, ag = r.active;
    std::sort(as.begin(), as.end());
    std::sort(ag.begin(), ag.end());
    check(ag == as, id + ": active set");
    if (r.n_newton != e["n_newton"].get<int>() || r.n_outer != e["n_outer"].get<int>()) {
        ++g_iter_notes;
        std::printf("note: %s: Newton/outer iterations %d/%d (Python %d/%d)\n", id.c_str(), r.n_newton, r.n_outer,
                    e["n_newton"].get<int>(), e["n_outer"].get<int>());
    }
}

void test_scenarios(const json& gd) {
    double t_cpp = 0.0, t_py = 0.0;
    for (const auto& sc : gd["scenarios"]) {
        const std::string name = sc["name"].get<std::string>();
        std::vector<std::string> ions;
        for (const auto& i : sc["ions"]) ions.push_back(i.get<std::string>());
        std::optional<std::vector<std::string>> sols;
        if (!sc["solids"].is_null()) {
            sols = std::vector<std::string>();
            for (const auto& k : sc["solids"]) sols->push_back(k.get<std::string>());
        }
        const KMode mode = sc["mode"].is_null() ? KMode::Default : kmode_from_string(sc["mode"].get<std::string>());
        const auto t0 = std::chrono::steady_clock::now();
        SLESolver sol(ions, sols, mode);
        int step = 0;
        for (const auto& st : sc["steps"]) {
            const std::string op = st["op"].get<std::string>();
            const json& a = st["args"];
            const json& res = st["result"];
            const std::string id = name + " #" + std::to_string(step++) + " " + op;
            try {
                if (op == "solve") {
                    const NamedValues pg = a.contains("p_gas") ? pairs_of(a["p_gas"]) : NamedValues{};
                    compare_result(sol.solve(feed_of(a["feed"]), a["T"].get<double>(), a["rh"].get<double>(), pg),
                                   res[0], id);
                } else if (op == "solve_closed") {
                    compare_result(sol.solve_closed(feed_of(a["feed"]), pairs_of(a["gas_total"]), a["T"].get<double>(),
                                                    a["rh"].get<double>(), a["n_air"].get<double>()),
                                   res[0], id);
                } else if (op == "scan_rh") {
                    std::vector<double> grid;
                    for (const auto& g : a["grid"]) grid.push_back(g.get<double>());
                    const auto rs = sol.scan_rh(feed_of(a["feed"]), a["T"].get<double>(), grid, a["descending"].get<bool>());
                    check(rs.size() == res.size(), id + ": scan length");
                    for (size_t k = 0; k < rs.size() && k < res.size(); ++k)
                        compare_result(rs[k], res[k], id + "[" + std::to_string(k) + "]");
                } else if (op == "aqueous_state") {
                    SLEResult r = sol.aqueous_state(feed_of(a["feed"]), a["T"].get<double>(), a["rh"].get<double>());
                    compare_result(r, res[0], id);
                } else if (op == "deliquescence_rh" || op == "full_dissolution_rh") {
                    const double v = op == "deliquescence_rh"
                                         ? sol.deliquescence_rh(feed_of(a["feed"]), a["T"].get<double>())
                                         : sol.full_dissolution_rh(feed_of(a["feed"]), a["T"].get<double>());
                    const double ve = res.is_null() ? NAN : res.get<double>();
                    check((std::isnan(v) && std::isnan(ve)) || v == ve, id + ": " + std::to_string(v) + " vs " + res.dump());
                } else if (op == "efflorescence_rh") {
                    double dflt = 0.5;
                    std::map<std::string, double> by;
                    if (a["crit"].is_object())
                        by = feed_of(a["crit"]);
                    else
                        dflt = a["crit"].get<double>();
                    const EfflorescenceResult r = sol.efflorescence_rh(feed_of(a["feed"]), a["T"].get<double>(), dflt, by);
                    const double ve = res["rh"].is_null() ? NAN : res["rh"].get<double>();
                    check((std::isnan(r.rh) && std::isnan(ve)) || r.rh == ve, id + ": rh " + std::to_string(r.rh));
                    check(res["salt"].is_null() ? !r.salt : (r.salt && *r.salt == res["salt"].get<std::string>()),
                          id + ": salt");
                }
            } catch (const std::exception& ex) {
                check(false, id + ": exception " + ex.what());
            }
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t_cpp += dt;
        t_py += sc["time_py"].get<double>();
        std::printf("%-14s C++ %7.3f s   Python %7.2f s\n", name.c_str(), dt, sc["time_py"].get<double>());
    }
    std::printf("all scenarios: C++ %.3f s, Python %.2f s (x%.0f)\n", t_cpp, t_py, t_py / t_cpp);
}

void test_module_functions(const json& gd) {
    for (const auto& e : gd["binary_saturation"]) {
        const std::string k = e["solid"].get<std::string>();
        const BinarySaturation r = binary_saturation(k, e["T"].get<double>());
        const double me = e["molality"].is_null() ? NAN : e["molality"].get<double>();
        const double ae = e["aw"].is_null() ? NAN : e["aw"].get<double>();
        const double d = std::max(std::fabs(r.molality - me) / std::fabs(me), std::fabs(r.aw - ae));
        g_worst_aq = std::max(g_worst_aq, d);
        check((std::isnan(me) && std::isnan(r.molality)) || d < 1e-9, "binary_saturation " + k);
    }
    for (const auto& e : gd["implied_ln_s_crit"]) {
        const double v = implied_ln_s_crit(e["solid"].get<std::string>(), e["T"].get<double>(), e["rh"].get<double>());
        const double d = std::fabs(v - e["value"].get<double>());
        g_worst_aq = std::max(g_worst_aq, d);
        check(d < 1e-9, "implied_ln_s_crit " + e["solid"].get<std::string>());
    }
    for (const auto& c : gd["aqueous"]) {
        std::vector<std::string> ions;
        for (const auto& i : c["ions"]) ions.push_back(i.get<std::string>());
        AqueousIons aq(ions);
        for (const auto& p : c["points"]) {
            std::vector<double> m, out;
            for (const auto& v : p["m"]) m.push_back(v.get<double>());
            double lw;
            aq.ln_gamma_aw(m.data(), 298.15, out, lw);
            double d = std::fabs(lw - p["ln_w"].get<double>());
            for (size_t i = 0; i < out.size(); ++i) d = std::max(d, std::fabs(out[i] - p["ln_gamma"][i].get<double>()));
            for (const char* key : {"water_0.9", "water_0.6"}) {
                const double rh = std::string(key) == "water_0.9" ? 0.9 : 0.6;
                const WaterState w = aq.solve_water(m, 298.15, std::log(rh));
                check(w.ok == !p[key].is_null(), "solve_water ok flag " + c["ions"].dump());
                if (!w.ok || p[key].is_null()) continue;
                d = std::max(d, std::fabs(w.w - p[key]["w"].get<double>()) / p[key]["w"].get<double>());
                d = std::max(d, std::fabs(w.lnM - p[key]["lnM"].get<double>()));
                for (size_t i = 0; i < w.ln_a.size(); ++i)
                    d = std::max(d, std::fabs(w.ln_a[i] - p[key]["ln_a"][i].get<double>()));
            }
            g_worst_aq = std::max(g_worst_aq, d);
            check(d < 1e-10, "AqueousIons " + c["ions"].dump() + " m=" + p["m"].dump());
        }
    }
}

}  // namespace

int main() {
    std::ifstream f(std::string(AIOMFAC_GOLDEN_DIR) + "/sle.json");
    if (!f) {
        std::printf("missing sle.json\n");
        return 1;
    }
    const json gd = json::parse(f);
    try {
        test_solids(gd);
        test_module_functions(gd);
        test_scenarios(gd);
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 2;
    }
    std::printf("worst AqueousIons / binary saturation difference %.2e\n", g_worst_aq);
    std::printf("worst solver state difference %.2e (%d results with other iteration counts)\n", g_worst_state,
                g_iter_notes);
    std::printf("worst ln K relative difference %.2e\n%d checks, %d failures\n", g_worst_k, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
