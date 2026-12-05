// Activity-coefficient entry point (port of aiomfac_py/model.py, composition.py, completion.py, dissociation.py,
// carbonate.py).
//
// Thread safety: an ActivityModel caches temperature-dependent SR quantities, so one instance must not be used
// from several threads at once. Construct one model per thread (construction is cheap).
#pragma once

#include <string>
#include <vector>

#include "aiomfac/component.hpp"
#include "aiomfac/system.hpp"
#include "aiomfac/terms.hpp"

namespace aiomfac {

enum class Basis { Mass, Mole };

// ---------------------------------------------------------------------------------------------------- completion
struct CompletionResult {
    std::vector<Component> components;   // completed components, neutrals first, renumbered 1..N
    int n_neutral = 0;
    bool bisulfsyst = false, bicarbsyst = false;
    int id_co2 = 0;                      // 1-based component number of CO2(aq), 0 if none
    bool triggered = false;
    std::vector<int> orig_index;         // orig_index[j] = index in the original list of completed comp. j, or -1
};

CompletionResult complete_components(const std::vector<Component>& components);

// ---------------------------------------------------------------------------------------------------- composition
std::vector<double> mole_frac_to_mass_frac(const std::vector<double>& x, const std::vector<double>& mmass);
std::vector<double> input_to_mass_frac(const std::vector<double>& inputconc, const std::vector<double>& mmass,
                                       int n_neutral, bool mole_basis);
void mass_frac_to_ion_molalities(const std::vector<double>& wtf, const Mixture& mixture, std::vector<double>& smc,
                                 std::vector<double>& sma);

// ---------------------------------------------------------------------------------------------------- results
struct ActivityTerms {
    double T_K = 0.0;
    std::vector<double> wtf;            // mass fractions of the independent components (neutrals, electrolytes)
    std::vector<double> x;              // species mole fractions (neutrals, cations, anions)
    std::vector<double> xn;             // electrolyte-free mole fractions of the neutrals
    std::vector<double> smc, sma;       // ion molalities, zero-padded to NGI
    std::vector<double> ln_gamma_lr, ln_gamma_mr, ln_gamma_sr;   // per species
    double tmolal = 0.0;
    std::vector<double> ln_gamma;       // neutrals mole-fraction basis, ions molality basis (-9999.9 if absent)
    std::vector<double> gamma_neutral;  // 0 where the component is absent
    std::vector<double> activity;       // (n_indcomp) neutral activities, then electrolyte ion-activity products
    double ionic_strength = 0.0;
};

/// The three contributions at given molalities/mole fractions (ActivityModel.lr_mr_sr).
struct RangeTerms {
    LRTerms lr;
    MRTerms mr;
    SRTerms sr;
};

class ActivityModel {
public:
    explicit ActivityModel(const std::vector<Component>& components, bool assume_complete = false);

    /// ln(activity coefficients) at one composition point. composition: fractions of the original input
    /// components in input order (the first one is replaced by 1 - sum(others)).
    ActivityTerms evaluate(const std::vector<double>& composition, double T_K, Basis basis = Basis::Mass);

    void lr_mr_sr(double T_K, const double* smc, const double* sma, const double* xn, const double* x,
                  RangeTerms& out);
    /// species mole fractions X from neutral mole fractions and ion molalities (Gammas())
    void x_from_molalities(const double* xn, const double* smc, const double* sma, std::vector<double>& x) const;

    const Mixture& mixture() const { return mixture_; }
    const std::vector<double>& cation_z() const { return cation_z_; }
    const std::vector<double>& anion_z() const { return anion_z_; }
    /// maps evaluate()'s composition entries to positions in mixture().components (-1 = removed)
    const std::vector<int>& orig_index() const { return orig_index_; }

private:
    Mixture mixture_;
    MRState mr_;
    std::vector<double> cation_z_, anion_z_;
    std::vector<int> orig_index_;
    SRTemperatureCache sr_cache_;
    MRWork mr_work_;
    // dissociation-equilibrium species indices (-1 = not used)
    bool bisulfate_ = false, carbonate_ = false, carb_sulf_ = false;
    int idx_h_ = -1, idx_oh_ = -1, idx_hco3_ = -1, idx_carb_ = -1, idx_hso4_ = -1, idx_so4_ = -1;
    int idx_co2_ = -1, idx_ca_ = -1;
};

// ---------------------------------------------------------------------------------------------------- dissociation
double ln_k_hso4_at_t(double T_K);

struct BisulfateResult {
    double m_h, m_hso4, m_so4, alpha_hso4;
};
BisulfateResult solve_bisulfate(ActivityModel& model, double T_K, const std::vector<double>& xn,
                                const std::vector<double>& smc, const std::vector<double>& sma, int idx_h,
                                int idx_hso4, int idx_so4);

double ln_k1_hco3_at_t(double T_K);
double ln_k2_hco3_at_t(double T_K);
double ln_kw_at_t(double T_K);
double gamma_co2_mr(const Mixture& mixture, const double* smc, const double* sma);

struct CarbonateResult {
    double n_hco3, n_carb, n_co2, n_oh, n_h;
    std::vector<double> mol_neutral;
    double residual_norm;
};
CarbonateResult solve_carbonate(ActivityModel& model, double T_K, const std::vector<double>& wtf0,
                                const std::vector<double>& smc, const std::vector<double>& sma, int idx_h, int idx_oh,
                                int idx_hco3, int idx_carb, int idx_co2_neutral);

struct CarbSulfResult {
    double n_hco3, n_carb, n_co2, n_oh, n_hso4, n_h, n_sulf;
    std::vector<double> mol_neutral;
    bool has_ca;
    double n_ca;
    bool ca_precipitated;
    double residual_norm;
};
CarbSulfResult solve_carb_sulf(ActivityModel& model, double T_K, const std::vector<double>& wtf0,
                               const std::vector<double>& smc, const std::vector<double>& sma, int idx_h, int idx_oh,
                               int idx_hco3, int idx_carb, int idx_hso4, int idx_so4, int idx_co2_neutral,
                               int idx_ca);

// ---------------------------------------------------------------------------------------------------- input files
struct InputCase {
    std::string title;
    std::vector<Component> components;
    Basis basis = Basis::Mass;
    std::vector<double> T_K;                       // (npoints)
    std::vector<std::vector<double>> fractions;    // (npoints, ncomp); component 1 by difference
};

/// Reader for AIOMFAC-web input files (aiomfac_py.io.read_input_file).
InputCase read_input_file(const std::string& path);

}  // namespace aiomfac
