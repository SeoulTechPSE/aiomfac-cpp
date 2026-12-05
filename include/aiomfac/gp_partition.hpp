// RH-dependent gas/particle partitioning of semivolatile organics over a non-volatile salt (port of
// aiomfac_py.gp_partition; Zuend et al. 2010, Sect. 3). Water is a reservoir at the target RH; the particle is
// treated as a single (forced) phase while solving, then one LLE solve on the result reports any phase split.
#pragma once

#include <vector>

#include "aiomfac/component.hpp"
#include "aiomfac/lle.hpp"

namespace aiomfac {

constexpr double R_GAS = 8.314462618;   // J / (mol K)

struct VolatileSpecies {
    Component component;
    double M = 0.0;        // molar mass, kg/mol
    double p0_Pa = 0.0;    // pure-compound saturation vapour pressure, Pa
    double n_total = 0.0;  // total (gas + particle) moles
};

enum class GPMethod { LM, PseudoTransient, SuccessiveSubstitution };

struct GPOptions {
    int max_iter = 60;
    double relax = 0.5;            // successive substitution only
    double tol = 1.0e-6;
    bool has_bracket = false;      // default bracket of particle water: (1e-6, 1e6) x total_scale
    double bracket_lo = 0.0, bracket_hi = 0.0;
    bool check_lle = true;
    GPMethod method = GPMethod::LM;
    int n_stages = 8;              // pseudo-transient only
};

struct GPResult {
    double RH = 0.0;
    bool converged = false;
    int n_iter = 0;
    double n_water_PM = 0.0;
    std::vector<double> n_org_PM, n_org_gas, activities_org;
    double aw = 0.0;
    PhaseSplitResult phases;
};

GPResult gp_partition(const Component& salt, const std::vector<VolatileSpecies>& organics, double n_salt, double T_K,
                      double RH, double V_gas_m3, const GPOptions& opt = {});

/// indices of the real, non-negligible, mutually distinct phases of an LLE result
std::vector<int> distinct_phases(const PhaseSplitResult& phases, double y_min = 1.0e-3, double dx_min = 1.0e-3);

/// effective saturation mass concentrations (kg/m^3), Z2010 / Donahue et al. 2006
double c_star_OA(const VolatileSpecies& s, double gamma_OA, double T_K);
double c_star_PM(const VolatileSpecies& s, double gamma_PM, double x_org_in_PM_basis, double M_PM_mean, double T_K);

}  // namespace aiomfac
