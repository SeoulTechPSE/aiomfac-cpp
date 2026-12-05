// Liquid-phase models of the phase-equilibrium solver (internal header): ports of
// phase_equilibrium.LiquidModel (stoichiometric components, bisulfate / carbonate speciation inside every activity
// evaluation) and phase_equilibrium.ExplicitLiquidModel (HSO4-, HCO3-, OH-, CO2(aq) as species; ln a by SpeciesModel).
#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "aiomfac/activity_model.hpp"
#include "aiomfac/species_model.hpp"

namespace aiomfac {
namespace pe_detail {

using Vec = std::vector<double>;
using Mask = std::vector<char>;
using MatX = Eigen::MatrixXd;

/// Python ZeroDivisionError (float division by zero)
struct ZeroDivision : std::runtime_error {
    ZeroDivision() : std::runtime_error("float division by zero") {}
};
/// numpy.linalg.LinAlgError
struct LinAlgError : std::invalid_argument {
    explicit LinAlgError(const char* m) : std::invalid_argument(m) {}
};

class LiquidBase {
public:
    virtual ~LiquidBase() = default;

    std::vector<std::string> names;          // species (the variables of a liquid)
    int N = 0, n_neutral = 0;
    Vec z;
    Mask free, speciated;
    Vec mm;                                  // molar masses of the neutrals [kg/mol]
    bool carb = false;                       // internal carbonate speciation (_carb)
    int kc = -1, kh = -1;                    // _kc, _kh (internal carbonate model)
    long n_eval = 0, n_jac = 0;

    virtual void ln_a(const double* n, double T, double* out) = 0;
    Vec ln_a(const Vec& n, double T) {
        Vec o(N);
        ln_a(n.data(), T, o.data());
        return o;
    }
    virtual bool has_ad() const { return false; }
    virtual MatX hessian_ad(const Vec& n, double T, const Mask* active) {
        (void)n; (void)T; (void)active;
        throw std::logic_error("no exact Jacobian");
    }

    Vec ln_ideal(const Vec& n, const Mask* act = nullptr) const;
    MatX ideal_jacobian(const Vec& n, const Mask* act = nullptr) const;
    MatX hessian_excess(const Vec& n, double T, const Mask* active, const Vec* la0, double rel = 1.0e-6);
    MatX hessian_split(const Vec& n, double T, const Mask* active, const MatX& R) const;
    MatX hessian(const Vec& n, double T, const Mask* active, double rel = 1.0e-5);
};

/// phase_equilibrium.LiquidModel
class InternalLiquid : public LiquidBase {
public:
    InternalLiquid(const std::vector<Component>& organics, const std::vector<std::string>& ions);
    void ln_a(const double* n, double T, double* out) override;
    using LiquidBase::ln_a;

    std::vector<std::string> ions;
    bool acid = false;
    ActivityModel model;
    int nc = 0, ngi = 1;
    std::vector<std::pair<bool, int>> pos;
    // _last_free: free-species molalities of the last evaluation, m(CO2), solvent mass
    Vec last_smc, last_sma;
    double last_co2 = 0.0, last_solv = 0.0;

private:
    bool speciate_hso4(const Vec& xn, Vec& smc, Vec& sma, double T);
    void ln_a_carb(const double* n, double T, const Vec& xn, Vec& smc, Vec& sma, double solv, double* out);
    double gp(bool is_cat, int idx) const;

    int ih_ = -1, iso_ = -1, ihs_ = -1, ico3_ = -1, ihco3_ = -1, ioh_ = -1, ks_ = -1;
    bool has_so4_ = false;
    std::optional<double> hso4_frac_;
    bool have_carb_cache_ = false;
    double cache_A_[4] = {0, 0, 0, 0};
    double cache_lnh_ = 0.0;
    std::vector<double> x_;
    RangeTerms rt_;
};

/// phase_equilibrium.ExplicitLiquidModel
class ExplicitLiquid : public LiquidBase {
public:
    ExplicitLiquid(const std::vector<Component>& organics, const std::vector<std::string>& ions);
    void ln_a(const double* n, double T, double* out) override;
    using LiquidBase::ln_a;
    bool has_ad() const override { return true; }
    MatX hessian_ad(const Vec& n, double T, const Mask* active) override;
    void set_conditions(double T, double ln_rh);
    Vec initial_species(const Vec& nc, double T, double floor = 1.0e-20);

    std::unique_ptr<InternalLiquid> internal;    // _int
    std::vector<std::string> ions, comp_names, sp_ions;
    bool carbonate = false, acid = false;
    std::vector<std::vector<double>> E;          // (Nc, N)
    int kco2 = -1;

private:
    std::unique_ptr<SpeciesModel> sm_;
    double T_ = -1.0, ln_rh_ = 0.0;
    bool have_T_ = false;
    Vec c_;
};

/// organic components renumbered after water (Component(k + 2, name, subgroups)) and the electrolyte pairs
std::vector<Component> liquid_components(const std::vector<Component>& organics,
                                         const std::vector<std::string>& model_ions);

}  // namespace pe_detail
}  // namespace aiomfac
