// Solid-liquid equilibrium at fixed temperature and relative humidity (port of aiomfac_py/sle.py): the primal-dual
// active-set / Newton method of Amundson et al. (2006, J. Optim. Theory Appl. 128, 469-498) on top of the AIOMFAC
// activity model, with optional volatile gases (open reservoir or closed gas phase), acid sulfates (bisulfate
// speciation) and carbonate systems.
//
// The solver keeps state between calls exactly as the Python class does (the warm start of the active-set iteration,
// one AqueousIons per ion subset with its speciation warm starts), so the same sequence of calls gives the same
// results. Not thread-safe: use one SLESolver per thread.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "aiomfac/activity_model.hpp"
#include "aiomfac/solids.hpp"

namespace aiomfac {

using NamedValues = std::vector<std::pair<std::string, double>>;   // an ordered {key: value} dict

/// formula unit -> ions (sle.SALT_IONS) and the ion amounts of a feed given as formula units (feed_from_salts)
const std::map<std::string, std::vector<std::pair<std::string, int>>>& salt_ions();
std::map<std::string, double> feed_from_salts(const NamedValues& salts);

/// KMode from the Python mode string (None / "" -> Default, "fitted", "anchored", "thermo")
KMode kmode_from_string(const std::string& mode);

/// Result of AqueousIons::solve_water: ok = false means "None" (RH out of reach)
struct WaterState {
    bool ok = false;
    std::vector<double> ln_a;       // ln a of the free species behind every stoichiometric ion
    double w = 0.0;                 // water mass [kg]
    double lnM = 0.0;               // ln of the total ion molality
    bool clipped = false;           // clip=True and RH not reachable: state at the concentration cap
    double excess = 0.0;            // ln a_w - ln RH (> 0) of the clipped state
};

/// Aqueous electrolyte solution of a fixed ion set (sle.AqueousIons): ion activities at fixed water activity.
class AqueousIons {
public:
    explicit AqueousIons(const std::vector<std::string>& ions, double M_cap = 400.0);

    int N = 0;
    std::vector<std::string> ions;
    std::vector<double> charge;
    int free_h_row = -1;            // carbonate systems: H+ is a sign-free proton excess (row index), else -1
    double M_cap;
    long n_eval = 0;

    /// effective ln gamma of the stoichiometric ions (ln gamma_i + ln m_i = ln a_i of the free species), ln a_w
    void ln_gamma_aw(const double* m, double T, std::vector<double>& out, double& ln_w);
    /// ln a_i of the free species behind every stoichiometric ion, ln a_w
    void ln_a_aw(const double* m, double T, std::vector<double>& out, double& ln_w);
    /// water mass such that a_w(n / w) = RH; lnM_guess may be null
    WaterState solve_water(const std::vector<double>& n, double T, double ln_rh, const double* lnM_guess = nullptr,
                           bool clip = false);

    /// read-only access for tests (bisulfate speciation state)
    double last_hso4() const { return x_last_; }

private:
    void terms(double T);
    void speciate(double mh, double ms, double T, double& xh);
    void speciate_carb(const double* m, double T, std::vector<double>& ln_a, double& ln_w);
    double gam_prime(bool is_cat, int idx) const;

    ActivityModel model_;
    int ngi_ = 0, nc_ = 0;
    bool carb_ = false, acid_ = false;
    std::vector<std::pair<bool, int>> pos_;
    int ih_ = -1, iso_ = -1, ihs_ = -1, kh_ = -1, kso_ = -1, kc_ = -1, ico3_ = -1, ihco3_ = -1, ioh_ = -1, ks_ = -1;
    bool have_x_last_ = false;
    double x_last_ = 0.0, xmax_last_ = 1.0;
    bool have_A_last_ = false;
    double A_last_[4] = {0, 0, 0, 0};
    bool have_lnh_last_ = false;
    double lnh_last_ = 0.0;
    std::vector<double> xn_{1.0}, smc_, sma_, x_;
    RangeTerms rt_;
};

struct SLEResult {
    std::string status;             // "dry" | "aqueous" | "solid+aqueous" | "failed"
    double T_K = 0.0, rh = 0.0;
    std::vector<std::string> ions;
    NamedValues feed, solids, aq_ions;
    double water_kg = 0.0;
    NamedValues molality, ln_a, si;
    std::vector<std::string> active;
    double gibbs = 0.0;
    int n_newton = 0, n_outer = 0;
    std::string message;
    long n_eval = 0;
    NamedValues gas, p_gas;
};

struct EfflorescenceResult {
    double rh;                      // NaN if none in [lo, hi]
    std::optional<std::string> salt;
};

/// Fixed-(T, RH) solid-liquid equilibrium solver for an ion set and candidate solids (sle.SLESolver).
class SLESolver {
public:
    /// solids: candidate solid keys (empty optional = every solid whose ions are in the ion set)
    SLESolver(const std::vector<std::string>& ions, const std::optional<std::vector<std::string>>& solids = std::nullopt,
              KMode mode = KMode::Default, double M_cap = 400.0);

    /// equilibrium for the ion feed [mol]; p_gas: ordered {gas: partial pressure [atm]} of an open reservoir
    SLEResult solve(const std::map<std::string, double>& feed, double T_K, double rh, const NamedValues& p_gas = {},
                    bool warm = false, double tol = 1.0e-9, int max_outer = 80, int max_newton = 80);
    /// closed system with n_air mol of air at P_atm; gas_total: ordered {gas: total amount [mol]}
    SLEResult solve_closed(const std::map<std::string, double>& feed, const NamedValues& gas_total, double T_K,
                           double rh, double n_air, double P_atm = 1.0, double tol = 1.0e-9);
    std::vector<SLEResult> scan_rh(const std::map<std::string, double>& feed, double T_K, std::vector<double> rh_grid,
                                   bool descending = false);
    SLEResult aqueous_state(const std::map<std::string, double>& feed, double T_K, double rh);
    double deliquescence_rh(const std::map<std::string, double>& feed, double T_K, double lo = 0.05, double hi = 0.995,
                            double tol = 2.0e-4);
    double full_dissolution_rh(const std::map<std::string, double>& feed, double T_K, double lo = 0.05,
                               double hi = 0.995, double tol = 2.0e-4);
    /// critical ln S: by_solid[key] if present, else default_ln_s_crit (Python: a float, or a dict with default 0.5)
    EfflorescenceResult efflorescence_rh(const std::map<std::string, double>& feed, double T_K,
                                         double default_ln_s_crit = 0.5,
                                         const std::map<std::string, double>& by_solid = {}, double lo = 0.05,
                                         double hi = 0.995, double tol = 2.0e-4);

    const std::vector<std::string>& ions() const { return ions_; }
    std::vector<std::string> solid_keys() const;

private:
    struct WarmStart {
        std::vector<int> ion_idx, sol_idx;
        std::vector<double> u0;
        std::vector<int> S0;
    };
    struct WetOut {
        std::vector<double> u;
        std::vector<int> S;
        WaterState st;
        int n_newton = 0, n_outer = 0;
    };
    using Mat = std::vector<std::vector<double>>;   // row-major, Mat[i][j]

    AqueousIons& aq_for(const std::vector<int>& ion_idx);
    std::vector<double> vec(const std::map<std::string, double>& feed) const;
    Mat gas_matrix(const std::vector<std::string>& gk) const;
    SLEResult solve_vec(const std::vector<double>& bfull, double T_K, double rh, const std::vector<std::string>& gk,
                        const std::vector<double>& lnp, bool warm, double tol, int max_outer, int max_newton,
                        const std::pair<double, double>* closed = nullptr, const SLEResult* start = nullptr);
    std::optional<SLEResult> closed_dry(const std::vector<double>& bfull, const std::vector<std::string>& gk,
                                        const Mat& G, double T, double rh, double n_air, double P,
                                        const std::vector<double>& gt0);
    std::optional<SLEResult> closed_fixed_point(const std::vector<double>& bfull, const std::vector<std::string>& gk,
                                                const std::vector<double>& gt0, double T_K, double rh, double n_air,
                                                double P_atm, double tol);
    SLEResult solve_reduced(const std::vector<double>& b, const Mat& V, const std::vector<double>& lnk,
                            const std::vector<double>& hyd, const std::vector<int>& ion_idx,
                            const std::vector<int>& sol_idx, double T, double ln_rh, bool warm, double tol,
                            int max_outer, int max_newton);
    std::vector<double> refine_dual(AqueousIons& aq, const std::vector<double>& b, const Mat& V,
                                    const std::vector<double>& c, int Js, const std::vector<double>& y0, double obj,
                                    double T, double ln_rh);
    std::optional<std::vector<double>> interior(std::vector<double> b, const Mat& G, bool positive,
                                                const std::vector<bool>* okrow);
    double tangent_plane(AqueousIons& aq, const std::vector<double>& y, double T, double ln_rh,
                         const std::vector<double>* q_feed, bool early_negative = true);
    std::optional<WetOut> wet(AqueousIons& aq, const std::vector<double>& b, const Mat& V, const std::vector<double>& c,
                              double T, double ln_rh, double tol, int max_outer, int max_newton,
                              const std::vector<double>* u0 = nullptr, const std::vector<int>* S0 = nullptr);
    std::optional<WetOut> homotopy(AqueousIons& aq, const std::vector<double>& b, const Mat& V,
                                   const std::vector<double>& lnk, const std::vector<double>& hyd, double T,
                                   double ln_rh, double tol, int max_outer, int max_newton);

    std::vector<std::string> ions_;
    bool carb_ = false;
    double M_cap_;
    std::vector<const Solid*> solids_;
    KMode mode_;
    Mat V_;                          // (N, J)
    std::vector<double> hyd_, z_;
    std::map<std::vector<int>, std::unique_ptr<AqueousIons>> aq_;
    std::optional<WarmStart> warm_;
    std::vector<int> gcols_;
    std::vector<std::string> gnames_;
    std::optional<std::pair<double, double>> closed_;   // (n_air, P) in solver units during a closed wet solve
    bool fast_ = false;
};

/// ln S of the binary solution of `solid` at the water activity rh_eff (sle.implied_ln_s_crit)
double implied_ln_s_crit(const std::string& solid, double T_K, double rh_eff, KMode mode = KMode::Default);

struct BinarySaturation {
    double molality, aw, T_K;       // NaN if no saturation point below the concentration cap
};
/// saturated binary solution of `solid`: molality of the formula unit and water activity (sle.binary_saturation)
BinarySaturation binary_saturation(const std::string& solid, double T_K, KMode mode = KMode::Default,
                                   double M_cap = 400.0);

}  // namespace aiomfac
