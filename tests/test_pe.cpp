// PhaseEquilibrium against aiomfac_py: tests/golden/pe.json (tools/make_golden_pe.py).
//
// The solver's linear algebra is Eigen's rather than LAPACK's, so states agree to round-off amplified by the
// iterations, not bitwise: amounts are compared relative to the feed scale, ln a / SI / TPD absolutely, Gibbs energies
// relative to their magnitude, all to 1e-6 (ln a of trace entries to 1e-3; the worst deviation is printed).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "aiomfac/phase_equilibrium.hpp"

using json = nlohmann::ordered_json;
using namespace aiomfac;

namespace {
int g_failures = 0, g_checks = 0, g_notes = 0;
double g_worst = 0.0;
std::string g_worst_id;
constexpr double TOL = 1.0e-6;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 60) std::printf("FAIL: %s\n", what.c_str());
    }
}

double num(const json& v) {
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s == "nan") return NAN;
        if (s == "inf") return INFINITY;
        if (s == "-inf") return -INFINITY;
    }
    return v.get<double>();
}

/// deviation of two numbers: 0 when both are the same non-finite value, inf when only one is finite
double dev(double a, double b, double scale) {
    if (std::isnan(a) || std::isnan(b)) return (std::isnan(a) && std::isnan(b)) ? 0.0 : INFINITY;
    if (std::isinf(a) || std::isinf(b)) return a == b ? 0.0 : INFINITY;
    return std::fabs(a - b) / scale;
}

NamedValues pairs_of(const json& a) {
    NamedValues r;
    for (const auto& kv : a) r.emplace_back(kv[0].get<std::string>(), num(kv[1]));
    return r;
}

std::vector<std::string> strs(const json& a) {
    std::vector<std::string> r;
    if (!a.is_null())
        for (const auto& s : a) r.push_back(s.get<std::string>());
    return r;
}

std::vector<double> nums(const json& a) {
    std::vector<double> r;
    if (!a.is_null())
        for (const auto& s : a) r.push_back(num(s));
    return r;
}

/// keys (in order) must agree; returns the worst value deviation, scale = abs_scale + rel * |expected|
double cmp_named(const NamedValues& got, const json& exp, double abs_scale, double rel, const std::string& id,
                 const char* what) {
    std::vector<std::string> kg, ke;
    for (const auto& kv : got) kg.push_back(kv.first);
    for (const auto& kv : exp) ke.push_back(kv[0].get<std::string>());
    check(kg == ke, id + ": keys of " + what);
    if (kg != ke) return 0.0;
    double d = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = num(exp[i][1]);
        d = std::max(d, dev(got[i].second, e, abs_scale + rel * (std::isfinite(e) ? std::fabs(e) : 0.0)));
    }
    return d;
}

double cmp_vec(const std::vector<double>& got, const json& exp, double scale, const std::string& id,
               const char* what) {
    const std::vector<double> e = nums(exp);
    check(got.size() == e.size(), id + ": length of " + what);
    if (got.size() != e.size()) return 0.0;
    double d = 0.0;
    for (size_t i = 0; i < e.size(); ++i) d = std::max(d, dev(got[i], e[i], scale));
    return d;
}

/// ln a of a liquid's entries; ln a of a trace (amount < 1e-12 of the feed scale) is ln x + const, so round-off in
/// x is relative there: such entries are compared to 1e-3 instead of 1e-6
double cmp_ln_a(const std::vector<double>& got, const json& exp, const json& amounts, double scale,
                const std::string& id, const char* what) {
    const std::vector<double> e = nums(exp), n = nums(amounts);
    check(got.size() == e.size() && n.size() == e.size(), id + ": length of " + what);
    if (got.size() != e.size() || n.size() != e.size()) return 0.0;
    double d = 0.0;
    for (size_t i = 0; i < e.size(); ++i) d = std::max(d, dev(got[i], e[i], std::fabs(n[i]) < 1e-12 * scale ? 1e3 : 1.0));
    return d;
}

/// "... (TPD=-7.23e-01 ...)" style messages carry rounded numbers: compare with digits masked if not equal
std::string mask_digits(const std::string& s) {
    std::string r = s;
    for (char& c : r)
        if (c >= '0' && c <= '9') c = '#';
    return r;
}

void compare_result(const PEResult& r, const json& e, double scale, const std::string& id) {
    const std::string st = e["status"].get<std::string>();
    check(r.status == st, id + ": status " + r.status + " vs " + st);
    if (r.status != st) return;
    const std::string msg = e["message"].get<std::string>();
    if (r.message != msg) {
        check(mask_digits(r.message) == mask_digits(msg), id + ": message '" + r.message + "' vs '" + msg + "'");
        if (mask_digits(r.message) == mask_digits(msg)) {
            ++g_notes;
            std::printf("note: %s: message '%s' (Python '%s')\n", id.c_str(), r.message.c_str(), msg.c_str());
        }
    }
    check(r.names == strs(e["names"]), id + ": names");
    check(std::fabs(r.rh - e["rh"].get<double>()) < 1e-15 && r.T_K == e["T_K"].get<double>(), id + ": T / rh");
    const json& el = e["liquids"];
    check(r.liquids.size() == el.size(),
          id + ": " + std::to_string(r.liquids.size()) + " liquids vs " + std::to_string(el.size()));
    double d = 0.0;
    std::vector<std::pair<std::string, double>> parts;
    auto part = [&](const std::string& w, double v) {
        parts.emplace_back(w, v);
        d = std::max(d, v);
    };
    if (r.liquids.size() == el.size())
        for (size_t k = 0; k < el.size(); ++k) {
            const PELiquid& L = r.liquids[k];
            const json& eL = el[k];
            const std::string lid = id + " liquid " + std::to_string(k);
            check(L.names == strs(eL["names"]), lid + ": names");
            check(L.species_names == strs(eL["species_names"]), lid + ": species names");
            part(lid + " amounts", cmp_vec(L.amounts, eL["amounts"], scale, lid, "amounts"));
            part(lid + " ln_a", cmp_ln_a(L.ln_a, eL["ln_a"], eL["amounts"], scale, lid, "ln_a"));
            part(lid + " species_amounts", cmp_vec(L.species_amounts, eL["species_amounts"], scale, lid, "species amounts"));
            part(lid + " species_ln_a", cmp_ln_a(L.species_ln_a, eL["species_ln_a"], eL["species_amounts"], scale, lid, "species ln_a"));
        }
    part("solids", cmp_named(r.solids, e["solids"], scale, 0.0, id, "solids"));
    part("si", cmp_named(r.si, e["si"], 1.0, 0.0, id, "si"));
    part("gas", cmp_named(r.gas, e["gas"], scale, 0.0, id, "gas"));
    part("p_gas", cmp_named(r.p_gas, e["p_gas"], 1e-30, 1.0, id, "p_gas"));
    part("checks", cmp_named(r.checks, e["checks"], 1.0, 1.0, id, "checks"));
    const double ge = num(e["gibbs"]);
    part("gibbs", dev(r.gibbs, ge, scale * (1.0 + std::fabs(ge / scale))));
    part("tpd_min", dev(r.tpd_min, num(e["tpd_min"]), 1.0));
    part("tpd_nontrivial", dev(r.tpd_nontrivial, num(e["tpd_nontrivial"]), 1.0));
    const json& nc = e["near_critical"];
    check(r.has_near_critical == !nc.is_null(), id + ": near_critical presence");
    if (r.has_near_critical && !nc.is_null()) {
        part("near_critical", dev(r.near_critical_tpd, num(nc[0]), 1.0));
        part("near_critical", dev(r.near_critical_dist, num(nc[1]), 1.0));
    }
    if (d > g_worst) {
        g_worst = d;
        g_worst_id = id;
    }
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.2e", d);
    check(d < TOL, id + ": state differs by " + buf);
    if (!(d < TOL))
        for (const auto& [w, v] : parts)
            if (!(v < TOL)) std::printf("      %s: %.2e\n", w.c_str(), v);
    if (r.n_outer != e["n_outer"].get<int>()) {
        ++g_notes;
        std::printf("note: %s: n_outer %d (Python %d)\n", id.c_str(), r.n_outer, e["n_outer"].get<int>());
    }
}

void set_attr(PEOptions& o, const std::string& k, const json& v) {
    if (k == "inner_method") o.inner_method = v.get<std::string>();
    else if (k == "hess_scheme") o.hess_scheme = v.get<std::string>();
    else if (k == "tpd_method") o.tpd_method = v.get<std::string>();
    else if (k == "seed_method") o.seed_method = v.get<std::string>();
    else if (k == "warm_project") o.warm_project = v.get<double>();
    else if (k == "tpd_critical") o.tpd_critical = v.is_null() ? 0.0 : v.get<double>();
    else if (k == "tpd_critical_dist") o.tpd_critical_dist = v.get<double>();
    else if (k == "tpd_early_stop") o.tpd_early_stop = v.is_null() ? -1.0 : v.get<double>();
    else if (k == "liquid_exchange") o.liquid_exchange = v.get<bool>();
    else if (k == "fallback_first") o.fallback_first = v.get<bool>();
    else if (k == "rand_stall_iterations") o.rand_stall_iterations = v.is_null() ? 0 : v.get<int>();
    else check(false, "unknown attribute " + k);
}

struct SolveKw {
    PESolids solids;
    NamedValues p_gas, gas_total;
    double n_air = NAN;
    int max_liquids = 4;
};

SolveKw solve_kw(const json& kw) {
    SolveKw s;
    if (kw.contains("solids")) {
        const json& v = kw["solids"];
        if (v.is_string())
            s.solids.kind = v.get<std::string>() == "none" ? PESolids::Kind::None : PESolids::Kind::All;
        else {
            s.solids.kind = PESolids::Kind::List;
            s.solids.keys = strs(v);
        }
    }
    auto named = [](const json& o) {
        NamedValues r;
        for (const auto& [k, v] : o.items()) r.emplace_back(k, v.get<double>());
        return r;
    };
    if (kw.contains("p_gas")) s.p_gas = named(kw["p_gas"]);
    if (kw.contains("gas_total")) s.gas_total = named(kw["gas_total"]);
    if (kw.contains("n_air")) s.n_air = kw["n_air"].get<double>();
    if (kw.contains("max_liquids")) s.max_liquids = kw["max_liquids"].get<int>();
    for (const auto& [k, v] : kw.items())
        check(k == "solids" || k == "p_gas" || k == "gas_total" || k == "n_air" || k == "max_liquids" ||
                  k == "ln_s_crit",
              "unknown solve keyword " + k);
    return s;
}

}  // namespace

int main() {
    std::ifstream f(std::string(AIOMFAC_GOLDEN_DIR) + "/pe.json");
    if (!f) {
        std::printf("cannot open pe.json\n");
        return 1;
    }
    const json gd = json::parse(f);
    double t_total = 0.0;
    for (const auto& sc : gd["scenarios"]) {
        const std::string name = sc["name"].get<std::string>();
        std::vector<Component> orgs;
        int k = 2;
        for (const auto& o : sc["organics"]) {
            Component c;
            c.number = k++;
            c.name = o["name"].get<std::string>();
            for (const auto& s : o["subgroups"]) c.subgroups.emplace_back(s[0].get<int>(), s[1].get<int>());
            orgs.push_back(c);
        }
        const json& ck = sc["ctor"];
        const std::string speciation = ck.contains("speciation") ? ck["speciation"].get<std::string>() : "explicit";
        const std::string k_mode = ck.contains("k_mode") ? ck["k_mode"].get<std::string>() : "";
        std::optional<std::vector<std::string>> keys;
        if (ck.contains("solid_keys")) keys = strs(ck["solid_keys"]);
        const json& results = sc["results"];
        const auto t0 = std::chrono::steady_clock::now();
        try {
            PhaseEquilibrium pe(orgs, strs(sc["ions"]), sc["T_K"].get<double>(), k_mode, keys, speciation);
            for (const auto& [ak, av] : sc["attrs"].items()) set_attr(pe.options, ak, av);
            std::vector<PEResult> got;
            int step = 0;
            for (const auto& c : sc["calls"]) {
                const std::string op = c["op"].get<std::string>();
                const std::string id = name + " #" + std::to_string(step++) + " " + op;
                if (op == "set") {
                    for (const auto& [ak, av] : c["attrs"].items()) set_attr(pe.options, ak, av);
                    continue;
                }
                const NamedValues feed = pairs_of(c["feed"]);
                double scale = 1e-300;
                for (const auto& kv : feed) scale = std::max(scale, std::fabs(kv.second));
                const SolveKw kw = solve_kw(c["kw"]);
                const size_t first = c["result"].get<size_t>();
                std::vector<PEResult> rs;
                try {
                    if (op == "solve") {
                        PEInit in;
                        const bool has_init = !c["init"].is_null();
                        if (has_init) in = PEInit::from(got.at(c["init"].get<size_t>()));
                        rs.push_back(pe.solve(feed, c["rh"].get<double>(), kw.solids, kw.p_gas, kw.gas_total,
                                              kw.n_air, 1.0, kw.max_liquids, 8, has_init ? &in : nullptr));
                    } else if (op == "rh_scan") {
                        rs = pe.rh_scan(feed, nums(c["grid"]), true, kw.solids, kw.p_gas, kw.gas_total, kw.n_air,
                                        1.0, kw.max_liquids);
                    } else if (op == "drying_path") {
                        std::map<std::string, double> lsc;
                        double dflt = 0.0;
                        if (c["kw"].contains("ln_s_crit")) {
                            const json& v = c["kw"]["ln_s_crit"];
                            if (v.is_object())
                                for (const auto& [sk, sv] : v.items()) lsc[sk] = sv.get<double>();
                            else
                                dflt = v.get<double>();
                        }
                        rs = pe.drying_path(feed, nums(c["grid"]), dflt, lsc, true, kw.p_gas, kw.gas_total, kw.n_air,
                                            1.0, kw.max_liquids);
                    }
                } catch (const std::exception& ex) {
                    check(false, id + ": exception " + ex.what());
                }
                // keep result indices aligned with Python's even after a failure
                const size_t n_exp = (op == "solve") ? 1 : c["grid"].size();
                check(rs.size() == n_exp, id + ": number of results");
                rs.resize(n_exp);
                for (size_t j = 0; j < n_exp; ++j) {
                    if (!rs[j].status.empty())
                        compare_result(rs[j], results[first + j], scale,
                                       n_exp == 1 ? id : id + "[" + std::to_string(j) + "]");
                    got.push_back(rs[j]);
                }
            }
        } catch (const std::exception& ex) {
            check(false, name + ": exception " + ex.what());
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t_total += dt;
        std::printf("%-24s %3zu results  %.3f s\n", name.c_str(), results.size(), dt);
    }
    std::printf("worst state deviation %.2e (%s), %d notes, total %.2f s\n", g_worst, g_worst_id.c_str(), g_notes,
                t_total);
    std::printf("%d / %d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures ? 1 : 0;
}
