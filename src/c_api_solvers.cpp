// C API of the equilibrium solvers (PhaseEquilibrium, SLESolver, solve_pep, gp_partition): see aiomfac_c.h.
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "aiomfac/aiomfac_c.h"
#include "aiomfac/gp_partition.hpp"
#include "aiomfac/lle.hpp"
#include "aiomfac/phase_equilibrium.hpp"
#include "aiomfac/sle.hpp"
#include "pe_liquid.hpp"

using namespace aiomfac;

struct aiomfac_result {
    bool is_pe = true;
    PEResult pe;
    SLEResult sle;
    std::vector<std::string> species;          // PE: species names (empty without explicit speciation)
};

struct aiomfac_pe {
    std::unique_ptr<PhaseEquilibrium> solver;
    bool explicit_speciation = true;
    std::vector<std::string> solid_keys;       // the candidate solids (fixed at creation)
    std::string last_error;
};

struct aiomfac_sle {
    std::unique_ptr<SLESolver> solver;
    std::string last_error;
};

namespace {

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

void copy_msg(const std::string& msg, char* buf, int len) {
    if (!buf || len <= 0) return;
    std::strncpy(buf, msg.c_str(), static_cast<size_t>(len) - 1);
    buf[len - 1] = '\0';
}

/// runs f, maps exceptions to status codes and stores the message
template <class F>
int guarded(std::string& err, F&& f) {
    err.clear();
    try {
        f();
        return AIOMFAC_OK;
    } catch (const PEInterrupted& e) {
        err = e.what();
        return AIOMFAC_ERR_INTERRUPTED;
    } catch (const pe_detail::ZeroDivision& e) {
        err = e.what();
        return AIOMFAC_ERR_NUMERIC;
    } catch (const std::overflow_error& e) {
        err = e.what();
        return AIOMFAC_ERR_NUMERIC;
    } catch (const std::range_error& e) {
        err = e.what();
        return AIOMFAC_ERR_NUMERIC;
    } catch (const std::logic_error& e) {          // invalid_argument, domain_error, out_of_range (unknown keys)
        err = e.what();
        return AIOMFAC_ERR_INVALID;
    } catch (const std::exception& e) {
        err = e.what();
        return AIOMFAC_ERR_INTERNAL;
    } catch (...) {
        err = "unknown error";
        return AIOMFAC_ERR_INTERNAL;
    }
}

std::vector<std::string> strings(const char* const* s, int n, const char* what) {
    std::vector<std::string> out;
    if (n > 0 && !s) throw std::invalid_argument(std::string(what) + ": NULL array");
    for (int i = 0; i < n; ++i) {
        if (!s[i]) throw std::invalid_argument(std::string(what) + ": NULL string");
        out.emplace_back(s[i]);
    }
    return out;
}

NamedValues named(const char* const* keys, const double* values, int n, const char* what) {
    NamedValues out;
    if (n > 0 && (!keys || !values)) throw std::invalid_argument(std::string(what) + ": NULL array");
    for (int i = 0; i < n; ++i) {
        if (!keys[i]) throw std::invalid_argument(std::string(what) + ": NULL key");
        out.emplace_back(keys[i], values[i]);
    }
    return out;
}

std::map<std::string, double> feed_map(const char* const* keys, const double* values, int n) {
    std::map<std::string, double> m;
    for (const auto& kv : named(keys, values, n, "feed")) m[kv.first] = kv.second;
    return m;
}

Component component(const aiomfac_component& c, int number) {
    Component out;
    out.number = number;
    out.name = c.name ? c.name : "";
    if (c.n_subgroups > 0 && !c.subgroups) throw std::invalid_argument("component without subgroup array");
    for (int k = 0; k < c.n_subgroups; ++k) out.subgroups.emplace_back(c.subgroups[2 * k], c.subgroups[2 * k + 1]);
    return out;
}

std::vector<std::string> split_list(const char* s) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&] {
        const size_t a = cur.find_first_not_of(" \t"), b = cur.find_last_not_of(" \t");
        if (a != std::string::npos) out.push_back(cur.substr(a, b - a + 1));
        cur.clear();
    };
    for (const char* p = s; *p; ++p) {
        if (*p == ',')
            flush();
        else
            cur += *p;
    }
    flush();
    return out;
}

bool eq(const char* a, const char* b) { return a && std::strcmp(a, b) == 0; }

const NamedValues* named_list(const aiomfac_result* r, const char* list) {
    if (!r || !list) return nullptr;
    if (r->is_pe) {
        const PEResult& p = r->pe;
        if (eq(list, "solids")) return &p.solids;
        if (eq(list, "si")) return &p.si;
        if (eq(list, "gas")) return &p.gas;
        if (eq(list, "p_gas")) return &p.p_gas;
        if (eq(list, "checks")) return &p.checks;
        return nullptr;
    }
    const SLEResult& s = r->sle;
    if (eq(list, "solids")) return &s.solids;
    if (eq(list, "si")) return &s.si;
    if (eq(list, "gas")) return &s.gas;
    if (eq(list, "p_gas")) return &s.p_gas;
    if (eq(list, "feed")) return &s.feed;
    if (eq(list, "aq_ions")) return &s.aq_ions;
    if (eq(list, "molality")) return &s.molality;
    if (eq(list, "ln_a")) return &s.ln_a;
    return nullptr;
}

const std::vector<std::string>* name_list(const aiomfac_result* r, const char* list) {
    if (!r || !list) return nullptr;
    if (r->is_pe) {
        if (eq(list, "components")) return &r->pe.names;
        if (eq(list, "species")) return &r->species;
        return nullptr;
    }
    if (eq(list, "ions")) return &r->sle.ions;
    if (eq(list, "active")) return &r->sle.active;
    return nullptr;
}

}  // namespace

extern "C" {

// ---- results ----------------------------------------------------------------------------------------------------

void aiomfac_result_free(aiomfac_result* res) { delete res; }

const char* aiomfac_result_status(const aiomfac_result* res) {
    return !res ? "" : (res->is_pe ? res->pe.status.c_str() : res->sle.status.c_str());
}

const char* aiomfac_result_message(const aiomfac_result* res) {
    return !res ? "" : (res->is_pe ? res->pe.message.c_str() : res->sle.message.c_str());
}

int aiomfac_result_scalar(const aiomfac_result* res, const char* name, double* value) {
    if (!res || !name || !value) return AIOMFAC_ERR_INVALID;
    if (res->is_pe) {
        const PEResult& p = res->pe;
        if (eq(name, "T_K")) *value = p.T_K;
        else if (eq(name, "rh")) *value = p.rh;
        else if (eq(name, "gibbs")) *value = p.gibbs;
        else if (eq(name, "n_outer")) *value = p.n_outer;
        else if (eq(name, "n_liquids")) *value = static_cast<double>(p.liquids.size());
        else if (eq(name, "n_components")) *value = static_cast<double>(p.names.size());
        else if (eq(name, "n_species")) *value = static_cast<double>(res->species.size());
        else if (eq(name, "tpd_min")) *value = p.tpd_min;
        else if (eq(name, "tpd_nontrivial")) *value = p.tpd_nontrivial;
        else if (eq(name, "near_critical_tpd")) *value = p.has_near_critical ? p.near_critical_tpd : NaN;
        else if (eq(name, "near_critical_dist")) *value = p.has_near_critical ? p.near_critical_dist : NaN;
        else return AIOMFAC_ERR_RANGE;
        return AIOMFAC_OK;
    }
    const SLEResult& s = res->sle;
    if (eq(name, "T_K")) *value = s.T_K;
    else if (eq(name, "rh")) *value = s.rh;
    else if (eq(name, "gibbs")) *value = s.gibbs;
    else if (eq(name, "n_outer")) *value = s.n_outer;
    else if (eq(name, "water_kg")) *value = s.water_kg;
    else if (eq(name, "n_newton")) *value = s.n_newton;
    else if (eq(name, "n_eval")) *value = static_cast<double>(s.n_eval);
    else return AIOMFAC_ERR_RANGE;
    return AIOMFAC_OK;
}

int aiomfac_result_named_count(const aiomfac_result* res, const char* list, int* count) {
    if (!count) return AIOMFAC_ERR_INVALID;
    const NamedValues* v = named_list(res, list);
    if (!v) return AIOMFAC_ERR_RANGE;
    *count = static_cast<int>(v->size());
    return AIOMFAC_OK;
}

int aiomfac_result_named(const aiomfac_result* res, const char* list, int i, const char** key, double* value) {
    const NamedValues* v = named_list(res, list);
    if (!v || i < 0 || i >= static_cast<int>(v->size())) return AIOMFAC_ERR_RANGE;
    if (key) *key = (*v)[i].first.c_str();
    if (value) *value = (*v)[i].second;
    return AIOMFAC_OK;
}

int aiomfac_result_named_get(const aiomfac_result* res, const char* list, const char* key, double* value) {
    if (!key || !value) return AIOMFAC_ERR_INVALID;
    *value = 0.0;
    const NamedValues* v = named_list(res, list);
    if (!v) return AIOMFAC_ERR_RANGE;
    for (const auto& kv : *v)
        if (kv.first == key) {
            *value = kv.second;
            return AIOMFAC_OK;
        }
    return AIOMFAC_ERR_RANGE;
}

int aiomfac_result_names_count(const aiomfac_result* res, const char* list, int* count) {
    if (!count) return AIOMFAC_ERR_INVALID;
    const std::vector<std::string>* v = name_list(res, list);
    if (!v) return AIOMFAC_ERR_RANGE;
    *count = static_cast<int>(v->size());
    return AIOMFAC_OK;
}

const char* aiomfac_result_name(const aiomfac_result* res, const char* list, int i) {
    const std::vector<std::string>* v = name_list(res, list);
    if (!v || i < 0 || i >= static_cast<int>(v->size())) return nullptr;
    return (*v)[i].c_str();
}

int aiomfac_result_liquid(const aiomfac_result* res, int k, const char* array, double* out, int len) {
    if (!res || !array || !out) return AIOMFAC_ERR_INVALID;
    if (!res->is_pe || k < 0 || k >= static_cast<int>(res->pe.liquids.size())) return AIOMFAC_ERR_RANGE;
    const PELiquid& L = res->pe.liquids[k];
    const std::vector<double>* v = nullptr;
    if (eq(array, "amounts")) v = &L.amounts;
    else if (eq(array, "ln_a")) v = &L.ln_a;
    else if (eq(array, "species_amounts")) v = &L.species_amounts;
    else if (eq(array, "species_ln_a")) v = &L.species_ln_a;
    if (!v || len < static_cast<int>(v->size())) return AIOMFAC_ERR_RANGE;
    std::copy(v->begin(), v->end(), out);
    return AIOMFAC_OK;
}

// ---- phase equilibrium --------------------------------------------------------------------------------------------

int aiomfac_pe_create(const aiomfac_component* organics, int n_organics, const char* const* ions, int n_ions,
                      double T_K, const char* speciation, const char* k_mode, const char* const* solid_keys,
                      int n_solid_keys, aiomfac_pe** out, char* errbuf, int errlen) {
    if (!out) return AIOMFAC_ERR_INVALID;
    *out = nullptr;
    std::string err;
    const int st = guarded(err, [&] {
        if (n_organics < 0 || n_ions < 0) throw std::invalid_argument("negative count");
        if (n_organics > 0 && !organics) throw std::invalid_argument("organics: NULL array");
        if (!(T_K > 0.0)) throw std::invalid_argument("temperature must be positive");
        std::vector<Component> orgs;
        for (int i = 0; i < n_organics; ++i) orgs.push_back(component(organics[i], i + 2));
        std::optional<std::vector<std::string>> keys;
        if (n_solid_keys >= 0) keys = strings(solid_keys, n_solid_keys, "solid_keys");
        const std::string spec = speciation ? speciation : "explicit";
        auto h = std::make_unique<aiomfac_pe>();
        h->solver = std::make_unique<PhaseEquilibrium>(orgs, strings(ions, n_ions, "ions"), T_K,
                                                       k_mode ? k_mode : "", keys, spec);
        h->explicit_speciation = spec == "explicit";
        h->solid_keys = h->solver->solid_keys();
        *out = h.release();
    });
    copy_msg(err, errbuf, errlen);
    return st;
}

void aiomfac_pe_free(aiomfac_pe* pe) { delete pe; }

const char* aiomfac_pe_last_error(const aiomfac_pe* pe) { return pe ? pe->last_error.c_str() : ""; }

int aiomfac_pe_set_option(aiomfac_pe* pe, const char* name, double v) {
    if (!pe || !name) return AIOMFAC_ERR_INVALID;
    PEOptions& o = pe->solver->options;
    if (eq(name, "tol_tpd")) o.tol_tpd = v;
    else if (eq(name, "tpd_critical")) o.tpd_critical = v;
    else if (eq(name, "tpd_critical_dist")) o.tpd_critical_dist = v;
    else if (eq(name, "hess_reuse_tol")) o.hess_reuse_tol = v;
    else if (eq(name, "tpd_hess_reuse_tol")) o.tpd_hess_reuse_tol = v;
    else if (eq(name, "tpd_early_stop")) o.tpd_early_stop = v;
    else if (eq(name, "si_tol")) o.si_tol = v;
    else if (eq(name, "fallback_first")) o.fallback_first = v != 0.0;
    else if (eq(name, "rand_stall_iterations")) o.rand_stall_iterations = static_cast<int>(v);
    else if (eq(name, "warm_project")) o.warm_project = v;
    else if (eq(name, "liquid_exchange")) o.liquid_exchange = v != 0.0;
    else if (eq(name, "tpd_min_water")) o.tpd_min_water = v;
    else if (eq(name, "newton_mu0")) o.newton_mu0 = v;
    else if (eq(name, "newton_mu_factor")) o.newton_mu_factor = v;
    else if (eq(name, "newton_mu_min")) o.newton_mu_min = v;
    else if (eq(name, "trace_tol")) o.trace_tol = v;
    else {
        pe->last_error = std::string("unknown numeric option ") + name;
        return AIOMFAC_ERR_RANGE;
    }
    return AIOMFAC_OK;
}

int aiomfac_pe_set_option_str(aiomfac_pe* pe, const char* name, const char* value) {
    if (!pe || !name || !value) return AIOMFAC_ERR_INVALID;
    PEOptions& o = pe->solver->options;
    auto one_of = [&](std::initializer_list<const char*> ok) {
        for (const char* k : ok)
            if (eq(value, k)) return true;
        pe->last_error = std::string("invalid value '") + value + "' of option " + name;
        return false;
    };
    if (eq(name, "seed_method")) {
        if (!one_of({"linesearch", "fixed"})) return AIOMFAC_ERR_INVALID;
        o.seed_method = value;
    } else if (eq(name, "hess_scheme")) {
        if (!one_of({"split", "central", "ad"})) return AIOMFAC_ERR_INVALID;
        o.hess_scheme = value;
    } else if (eq(name, "tpd_method")) {
        if (!one_of({"ss", "newton"})) return AIOMFAC_ERR_INVALID;
        o.tpd_method = value;
    } else if (eq(name, "inner_method")) {
        if (!one_of({"newton", "barrier", "rand"})) return AIOMFAC_ERR_INVALID;
        o.inner_method = value;
    } else if (eq(name, "fallback_inner")) {
        std::vector<std::string> l = split_list(value);
        for (const auto& m : l)
            if (m != "newton" && m != "barrier" && m != "rand") {
                pe->last_error = "invalid inner method " + m;
                return AIOMFAC_ERR_INVALID;
            }
        o.fallback_inner = l;
    } else if (eq(name, "seed_fractions")) {
        std::vector<double> f;
        for (const auto& t : split_list(value)) {
            char* end = nullptr;
            const double v = std::strtod(t.c_str(), &end);
            if (end == t.c_str() || *end != '\0' || !(v > 0.0)) {
                pe->last_error = "invalid seed fraction " + t;
                return AIOMFAC_ERR_INVALID;
            }
            f.push_back(v);
        }
        o.seed_fractions = f;
    } else {
        pe->last_error = std::string("unknown text option ") + name;
        return AIOMFAC_ERR_RANGE;
    }
    return AIOMFAC_OK;
}

int aiomfac_pe_set_interrupt(aiomfac_pe* pe, aiomfac_interrupt_fn fn, void* user) {
    if (!pe) return AIOMFAC_ERR_INVALID;
    if (fn)
        pe->solver->interrupt = [fn, user]() { return fn(user) != 0; };
    else
        pe->solver->interrupt = nullptr;
    return AIOMFAC_OK;
}

int aiomfac_pe_names_count(const aiomfac_pe* pe, const char* list, int* count) {
    if (!pe || !list || !count) return AIOMFAC_ERR_INVALID;
    if (eq(list, "components")) *count = static_cast<int>(pe->solver->names().size());
    else if (eq(list, "species")) *count = pe->explicit_speciation ? static_cast<int>(pe->solver->species_names().size()) : 0;
    else if (eq(list, "solids")) *count = static_cast<int>(pe->solid_keys.size());
    else return AIOMFAC_ERR_RANGE;
    return AIOMFAC_OK;
}

const char* aiomfac_pe_name(const aiomfac_pe* pe, const char* list, int i) {
    if (!pe || !list || i < 0) return nullptr;
    const std::vector<std::string>* v = nullptr;
    if (eq(list, "components")) v = &pe->solver->names();
    else if (eq(list, "species") && pe->explicit_speciation) v = &pe->solver->species_names();
    else if (eq(list, "solids")) v = &pe->solid_keys;
    if (!v || i >= static_cast<int>(v->size())) return nullptr;
    return (*v)[i].c_str();
}

int aiomfac_pe_solve(aiomfac_pe* pe, const char* const* feed_keys, const double* feed, int n_feed, double rh,
                     int solids_mode, const char* const* solid_list, int n_solid_list, int gas_mode,
                     const char* const* gas_keys, const double* gas_values, int n_gas, double n_air, double P_atm,
                     int max_liquids, int max_outer, const aiomfac_result* init, aiomfac_result** out) {
    if (!pe || !out) return AIOMFAC_ERR_INVALID;
    *out = nullptr;
    return guarded(pe->last_error, [&] {
        PESolids sol;
        if (solids_mode == AIOMFAC_SOLIDS_ALL) sol.kind = PESolids::Kind::All;
        else if (solids_mode == AIOMFAC_SOLIDS_NONE) sol.kind = PESolids::Kind::None;
        else if (solids_mode == AIOMFAC_SOLIDS_LIST) {
            sol.kind = PESolids::Kind::List;
            sol.keys = strings(solid_list, n_solid_list, "solid_list");
        } else
            throw std::invalid_argument("unknown solids mode");
        NamedValues p_gas, gas_total;
        if (gas_mode == AIOMFAC_GAS_OPEN) p_gas = named(gas_keys, gas_values, n_gas, "gas");
        else if (gas_mode == AIOMFAC_GAS_CLOSED) gas_total = named(gas_keys, gas_values, n_gas, "gas");
        else if (gas_mode != AIOMFAC_GAS_NONE) throw std::invalid_argument("unknown gas mode");
        if (init && !init->is_pe) throw std::invalid_argument("init is not a phase-equilibrium result");
        PEInit in;
        if (init) in = PEInit::from(init->pe);
        auto r = std::make_unique<aiomfac_result>();
        r->is_pe = true;
        r->pe = pe->solver->solve(named(feed_keys, feed, n_feed, "feed"), rh, sol, p_gas, gas_total,
                                  gas_mode == AIOMFAC_GAS_CLOSED ? n_air : NaN, P_atm, max_liquids, max_outer,
                                  init ? &in : nullptr);
        if (pe->explicit_speciation) r->species = pe->solver->species_names();
        *out = r.release();
    });
}

// ---- SLE ------------------------------------------------------------------------------------------------------------

int aiomfac_sle_create(const char* const* ions, int n_ions, const char* const* solids, int n_solids, const char* mode,
                       double M_cap, aiomfac_sle** out, char* errbuf, int errlen) {
    if (!out) return AIOMFAC_ERR_INVALID;
    *out = nullptr;
    std::string err;
    const int st = guarded(err, [&] {
        std::optional<std::vector<std::string>> keys;
        if (n_solids >= 0) keys = strings(solids, n_solids, "solids");
        auto h = std::make_unique<aiomfac_sle>();
        h->solver = std::make_unique<SLESolver>(strings(ions, n_ions, "ions"), keys,
                                                mode ? kmode_from_string(mode) : KMode::Default, M_cap);
        *out = h.release();
    });
    copy_msg(err, errbuf, errlen);
    return st;
}

void aiomfac_sle_free(aiomfac_sle* sle) { delete sle; }

const char* aiomfac_sle_last_error(const aiomfac_sle* sle) { return sle ? sle->last_error.c_str() : ""; }

int aiomfac_sle_solve(aiomfac_sle* sle, const char* const* feed_keys, const double* feed, int n_feed, double T_K,
                      double rh, int gas_mode, const char* const* gas_keys, const double* gas_values, int n_gas,
                      double n_air, double P_atm, int warm, aiomfac_result** out) {
    if (!sle || !out) return AIOMFAC_ERR_INVALID;
    *out = nullptr;
    return guarded(sle->last_error, [&] {
        const auto f = feed_map(feed_keys, feed, n_feed);
        auto r = std::make_unique<aiomfac_result>();
        r->is_pe = false;
        if (gas_mode == AIOMFAC_GAS_CLOSED)
            r->sle = sle->solver->solve_closed(f, named(gas_keys, gas_values, n_gas, "gas"), T_K, rh, n_air, P_atm);
        else if (gas_mode == AIOMFAC_GAS_OPEN || gas_mode == AIOMFAC_GAS_NONE)
            r->sle = sle->solver->solve(f, T_K, rh,
                                        gas_mode == AIOMFAC_GAS_OPEN ? named(gas_keys, gas_values, n_gas, "gas")
                                                                     : NamedValues{},
                                        warm != 0);
        else
            throw std::invalid_argument("unknown gas mode");
        *out = r.release();
    });
}

int aiomfac_sle_deliquescence_rh(aiomfac_sle* sle, const char* const* feed_keys, const double* feed, int n_feed,
                                 double T_K, double* rh) {
    if (!sle || !rh) return AIOMFAC_ERR_INVALID;
    return guarded(sle->last_error,
                   [&] { *rh = sle->solver->deliquescence_rh(feed_map(feed_keys, feed, n_feed), T_K); });
}

int aiomfac_sle_full_dissolution_rh(aiomfac_sle* sle, const char* const* feed_keys, const double* feed, int n_feed,
                                    double T_K, double* rh) {
    if (!sle || !rh) return AIOMFAC_ERR_INVALID;
    return guarded(sle->last_error,
                   [&] { *rh = sle->solver->full_dissolution_rh(feed_map(feed_keys, feed, n_feed), T_K); });
}

int aiomfac_sle_efflorescence_rh(aiomfac_sle* sle, const char* const* feed_keys, const double* feed, int n_feed,
                                 double T_K, double ln_s_crit, double* rh, char* salt, int saltlen) {
    if (!sle || !rh) return AIOMFAC_ERR_INVALID;
    return guarded(sle->last_error, [&] {
        const EfflorescenceResult r = sle->solver->efflorescence_rh(feed_map(feed_keys, feed, n_feed), T_K, ln_s_crit);
        *rh = r.rh;
        copy_msg(r.salt ? *r.salt : std::string(), salt, saltlen);
    });
}

// ---- LLE and gas-particle partitioning ------------------------------------------------------------------------------

int aiomfac_lle_solve(const aiomfac_component* components, int n_components, const double* b, double T_K,
                      int max_phases, int* n_phases, double* y, double* x, int* converged, char* errbuf, int errlen) {
    std::string err;
    int st = guarded(err, [&] {
        if (!components || n_components <= 0 || !b || !n_phases || !y || !x)
            throw std::invalid_argument("missing argument");
        std::vector<Component> comps;
        for (int i = 0; i < n_components; ++i) comps.push_back(component(components[i], i + 1));
        const PhaseSplitResult r = solve_pep(comps, std::vector<double>(b, b + n_components), T_K);
        if (r.n_phases > max_phases)
            throw std::out_of_range(std::to_string(r.n_phases) + " phases, more than max_phases");
        *n_phases = r.n_phases;
        std::copy(r.y.begin(), r.y.end(), y);
        std::copy(r.x.begin(), r.x.end(), x);
        if (converged) *converged = r.converged ? 1 : 0;
    });
    if (st == AIOMFAC_ERR_INVALID && err.find("max_phases") != std::string::npos) st = AIOMFAC_ERR_RANGE;
    copy_msg(err, errbuf, errlen);
    return st;
}

int aiomfac_gp_partition(const aiomfac_component* salt, const aiomfac_component* organics, const double* M,
                         const double* p0_Pa, const double* n_total, int n_organics, double n_salt, double T_K,
                         double RH, double V_gas_m3, double* n_org_pm, double* n_org_gas, double* activities,
                         double* n_water_pm, double* aw, int* converged, char* errbuf, int errlen) {
    std::string err;
    const int st = guarded(err, [&] {
        if (!salt || n_organics < 0 || (n_organics > 0 && (!organics || !M || !p0_Pa || !n_total)))
            throw std::invalid_argument("missing argument");
        std::vector<VolatileSpecies> orgs;
        for (int i = 0; i < n_organics; ++i)
            orgs.push_back(VolatileSpecies{component(organics[i], i + 3), M[i], p0_Pa[i], n_total[i]});
        const GPResult r = gp_partition(component(*salt, 2), orgs, n_salt, T_K, RH, V_gas_m3);
        if (n_org_pm) std::copy(r.n_org_PM.begin(), r.n_org_PM.end(), n_org_pm);
        if (n_org_gas) std::copy(r.n_org_gas.begin(), r.n_org_gas.end(), n_org_gas);
        if (activities) std::copy(r.activities_org.begin(), r.activities_org.end(), activities);
        if (n_water_pm) *n_water_pm = r.n_water_PM;
        if (aw) *aw = r.aw;
        if (converged) *converged = r.converged ? 1 : 0;
    });
    copy_msg(err, errbuf, errlen);
    return st;
}

}  // extern "C"
