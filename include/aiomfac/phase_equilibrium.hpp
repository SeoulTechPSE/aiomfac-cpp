// Combined liquid-liquid-solid phase equilibrium of water + organics + ions at fixed T and RH (port of
// aiomfac_py/phase_equilibrium.py): one Gibbs-energy minimization over any number of liquid phases and all candidate
// solids (inner problem: Newton with an active set for the solids, log-barrier, or logarithmic amounts), with an outer
// tangent-plane stability test that adds liquids; optional gases (open reservoir or closed gas phase), acid sulfates
// and carbonate systems with explicit or internal speciation.
//
// The solver follows the Python class statement by statement, including its warm starts (bisulfate / carbonate
// speciation, child problems for feeds without some species), so a sequence of calls gives the same results up to
// round-off: the linear algebra (SVD null spaces, symmetric eigensolvers, least squares) is Eigen's, not LAPACK's,
// and the Newton directions are basis-independent, so the iterates agree to round-off but not bitwise.
// Not thread-safe: use one PhaseEquilibrium per thread.
#pragma once

#include <functional>
#include <limits>
#include <stdexcept>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "aiomfac/component.hpp"
#include "aiomfac/sle.hpp"
#include "aiomfac/solids.hpp"

namespace aiomfac {

namespace pe_detail {
class LiquidBase;
}

struct PELiquid {
    std::vector<double> amounts;            // mol of each component (water, organics, ions as totals)
    std::vector<double> ln_a;               // ln a of each component
    std::vector<std::string> names;
    // explicit speciation: the free species (HSO4-, HCO3-, OH-, CO2(aq), ...), else empty
    std::vector<std::string> species_names;
    std::vector<double> species_amounts, species_ln_a;
};

struct PEResult {
    std::string status;                     // "converged" | "not_converged" | "dry"
    double T_K = 0.0, rh = 0.0;
    std::vector<PELiquid> liquids;          // sorted by decreasing organic mole fraction
    NamedValues solids, si;
    double gibbs = 0.0;
    NamedValues checks;
    double tpd_min = 0.0;
    int n_outer = 0;
    std::string message;
    std::vector<std::string> names;
    NamedValues gas, p_gas;
    double tpd_nontrivial = std::numeric_limits<double>::quiet_NaN();
    bool has_near_critical = false;
    double near_critical_tpd = 0.0, near_critical_dist = 0.0;
};

/// solver settings (the public attributes of the Python class, same defaults)
struct PEOptions {
    double tol_tpd = 1.0e-7;
    double tpd_critical = 1.0e-5;           // 0: always split (Python None)
    double tpd_critical_dist = 0.1;
    std::vector<double> seed_fractions{0.5, 0.2, 0.05};
    std::string seed_method = "linesearch";
    std::string hess_scheme = "split";      // "split" | "central" | "ad"
    double hess_reuse_tol = 0.02;
    double tpd_hess_reuse_tol = 0.02;
    std::string tpd_method = "ss";
    double tpd_early_stop = 1.0e-3;         // < 0: scan all starts (Python None)
    std::string inner_method = "newton";    // "newton" | "barrier" | "rand"
    double si_tol = 1.0e-9;
    std::vector<std::string> fallback_inner{"rand", "barrier"};
    bool fallback_first = true;
    int rand_stall_iterations = 0;          // 0: disabled (Python None)
    double warm_project = 0.2;
    bool liquid_exchange = true;
    double tpd_min_water = 1.0e-6;
    double newton_mu0 = 1.0e-4, newton_mu_factor = 0.01, newton_mu_min = 1.0e-14;
    double trace_tol = 1.0e-9;
};

/// solid selection of a solve: "all", "none" or an explicit list of keys
struct PESolids {
    enum class Kind { All, None, List } kind = Kind::All;
    std::vector<std::string> keys;
};

/// a previous result used as the warm start (only the fields the solver reads)
struct PEInit {
    std::vector<std::string> names;
    double T_K = 0.0;
    std::vector<std::vector<double>> liquids;   // species amounts if known, else component amounts
    NamedValues solids, gas;
    /// the warm start a previous result gives (what Python reads from ``init``)
    static PEInit from(const PEResult& r);
};

/// thrown when the interrupt callback asks to stop (e.g. a pending Python signal)
struct PEInterrupted : std::runtime_error {
    PEInterrupted() : std::runtime_error("phase equilibrium solve interrupted") {}
};

class PhaseEquilibrium {
public:
    /// speciation: "explicit" (default) or "internal"; solid_keys: candidate solids (nullopt = every solid whose
    /// ions are present); k_mode: solubility-product mode string (as in Python; "" = default)
    PhaseEquilibrium(const std::vector<Component>& organics, const std::vector<std::string>& ions, double T_K,
                     const std::string& k_mode = "",
                     const std::optional<std::vector<std::string>>& solid_keys = std::nullopt,
                     const std::string& speciation = "explicit");
    ~PhaseEquilibrium();
    PhaseEquilibrium(const PhaseEquilibrium&) = delete;
    PhaseEquilibrium& operator=(const PhaseEquilibrium&) = delete;

    /// equilibrium for the non-water feed [mol]; p_gas: open reservoir {gas: atm}; gas_total + n_air (+ P_atm):
    /// closed gas phase (n_air NaN = not given)
    PEResult solve(const NamedValues& feed, double rh, const PESolids& solids = {}, const NamedValues& p_gas = {},
                   const NamedValues& gas_total = {}, double n_air = std::numeric_limits<double>::quiet_NaN(),
                   double P_atm = 1.0, int max_liquids = 4, int max_outer = 8, const PEInit* init = nullptr);

    /// results along rh_grid (in the given order), each warm-started from the previous result with liquids
    std::vector<PEResult> rh_scan(const NamedValues& feed, const std::vector<double>& rh_grid, bool warm = true,
                                  const PESolids& solids = {}, const NamedValues& p_gas = {},
                                  const NamedValues& gas_total = {},
                                  double n_air = std::numeric_limits<double>::quiet_NaN(), double P_atm = 1.0,
                                  int max_liquids = 4, int max_outer = 8);

    /// decreasing-RH path with crystallization after a critical supersaturation (ln_s_crit by solid, else default)
    std::vector<PEResult> drying_path(const NamedValues& feed, std::vector<double> rh_grid, double default_ln_s_crit,
                                      const std::map<std::string, double>& ln_s_crit, bool warm,
                                      const NamedValues& p_gas = {}, const NamedValues& gas_total = {},
                                      double n_air = std::numeric_limits<double>::quiet_NaN(), double P_atm = 1.0,
                                      int max_liquids = 4, int max_outer = 8);

    PEOptions options;
    /// called often during a solve; returning true aborts it with PEInterrupted
    std::function<bool()> interrupt;

    const std::vector<std::string>& names() const { return names_; }
    const std::vector<std::string>& species_names() const { return sp_names_; }
    std::vector<std::string> solid_keys() const;
    double T() const { return T_; }
    /// activity evaluations / exact Jacobians of the liquid model (this solver and its child problems)
    long n_eval() const;
    long n_jac() const;

private:
    friend struct PESolveImpl;
    void set_inner(const std::string& method);
    PEResult solve_once(const NamedValues& feed, double rh, const PESolids& solids, const NamedValues& p_gas,
                        const NamedValues& gas_total, double n_air, double P_atm, int max_liquids, int max_outer,
                        const PEInit* init);

    std::string speciation_;
    std::unique_ptr<pe_detail::LiquidBase> lm_;
    std::vector<Component> organics_;
    std::vector<std::string> ions_;
    std::optional<std::vector<std::string>> solid_keys_;
    std::string k_mode_;
    std::map<std::pair<std::vector<std::string>, std::vector<std::string>>, std::unique_ptr<PhaseEquilibrium>>
        children_;
    double T_;
    std::vector<std::string> names_, sp_names_;
    int Nc_ = 0, N_ = 0;
    std::vector<double> z_;
    std::vector<std::vector<double>> E_;            // (Nc, N)
    std::vector<char> reactive_, comp_free_;
    bool carbonate_ = false;
    std::vector<const Solid*> all_solids_;
    std::map<std::string, double> lnk_;
};

}  // namespace aiomfac
