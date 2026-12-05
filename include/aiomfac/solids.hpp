// Solid (salt / hydrate) and gas data for the SLE and phase-equilibrium solvers (port of aiomfac_py.solids and
// aiomfac_py.gases). Each solid dissolves as  solid <=> sum_i nu_i ion_i + h H2O  with the molal solubility product
// ln K(T) (incl. a_w^h); each gas forms aqueous ions with ln K(T). The solid table is generated from the Python
// database (tools/export_solids.py).
#pragma once

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace aiomfac {

struct IonInfo {
    std::string key;   // e.g. "Na+", "SO4--"
    int subgroup;      // AIOMFAC subgroup number
    int charge;
};
const std::vector<IonInfo>& ion_registry();
/// the registry entry of an ion key (std::out_of_range if unknown)
const IonInfo& ion_info(const std::string& key);

struct KSpec {
    enum class Kind { Phreeqc, VantHoff, Composite };
    Kind kind;
    std::array<double, 6> coeffs;   // phreeqc: A1..A6 (padded with 0)
    double ln_k0, dH, dCp, T_min, T_max;
    std::vector<std::pair<std::string, int>> parts;   // composite: (solid key, count)
    double ln_k(double T) const;
};

struct KFit {
    bool present = false;
    double ln_k0 = 0, dH = 0, dCp = 0, T_lo = 0, T_hi = 0;
    double ln_k(double T) const;
};

enum class KMode { Default, Fitted, Anchored, Thermo };

struct Solid {
    std::string key, formula;
    std::vector<std::pair<std::string, int>> ions;   // ion key -> nu, in the database order
    int h;                                           // hydrate water number
    KSpec kspec;
    double anchor_m;                                 // NaN if none
    double offset;
    char quality;
    KFit kfit;
    int n_oh;                                        // hydroxides: OH- carried as -H+

    int h_eff() const { return h + n_oh; }
    double ln_k_ref(double T) const { return kspec.ln_k(T); }
    double ln_k(double T, KMode mode = KMode::Default) const;
    double ln_k_eff(double T, double ln_rh, KMode mode = KMode::Default) const { return ln_k(T, mode) - h_eff() * ln_rh; }
    int charge_balance() const;
    bool in_range(double T) const { return kspec.T_min <= T && T <= kspec.T_max; }
};

/// the database, in aiomfac_py's order
const std::vector<Solid>& solids();
const Solid& solid(const std::string& key);
/// all solids whose ions are a subset of the given ion keys (database order)
std::vector<const Solid*> solids_for_ions(const std::vector<std::string>& ions);

struct Gas {
    std::string key, formula;
    std::vector<std::pair<std::string, int>> ions;
    char quality;
    int h;            // water consumed on formation of the aqueous ions (CO2: -1)
    double ln_k(double T) const;
};
const std::vector<Gas>& gases();
const Gas& gas(const std::string& key);

}  // namespace aiomfac
