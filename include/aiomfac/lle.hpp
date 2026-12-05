// Liquid-liquid phase equilibrium by primal-dual interior-point Gibbs-energy minimization (port of aiomfac_py.lle).
//
// Amundson, Caboussat, He, Seinfeld (2006), J. Optim. Theory Appl. 130, 375-407 ("JOTA-2"): minimize
// G = sum_a y_a g(x_a) over phase amounts y_a >= 0 and compositions x_a with sum_a y_a x_a = b. A log-barrier KKT
// system is solved by one Newton step per outer iteration (dense minimum-norm least-squares solve), the barrier
// parameter is reduced after each step, a phase whose amount collapses is removed for good, and the start is an
// n_s-phase simplex of near-pure compositions. See the Python module for the details and the departures from JOTA-2;
// this port follows the Python code operation by operation.
#pragma once

#include <memory>
#include <vector>

#include "aiomfac/component.hpp"

namespace aiomfac {

class ActivityModel;

/// A molar Gibbs energy g(x) that is degree-1 homogeneous in x (only ratios matter), with its gradient and Hessian.
class GibbsEnergyFunction {
public:
    virtual ~GibbsEnergyFunction() = default;
    virtual int n_species() const = 0;
    virtual double g(const double* x) = 0;
    virtual void grad(const double* x, double* out) = 0;              // n_species entries
    virtual void hess(const double* x, double* H) = 0;                // n_species^2, row-major
    /// components whose near-pure vertex the phase-simplex start caps (electrolyte formula units)
    virtual std::vector<bool> is_electrolyte() const { return std::vector<bool>(n_species(), false); }
};

/// g(x) = sum_i x_i ln a_i(x) from AIOMFAC (aiomfac_py.lle.AiomfacGFE): x are mole fractions of the input components
/// (neutrals, then electrolyte formula units); grad g = ln a exactly; the Hessian is the central difference of grad.
class AiomfacGFE : public GibbsEnergyFunction {
public:
    AiomfacGFE(const std::vector<Component>& components, double T_K);
    ~AiomfacGFE() override;
    int n_species() const override { return n_; }
    double T_K() const { return T_; }
    /// activities of the input components at composition x (normalized internally)
    void activities(const double* x, double* a);
    double g(const double* x) override;
    void grad(const double* x, double* out) override;
    void hess(const double* x, double* H) override { hess(x, H, 2.0e-4); }
    void hess(const double* x, double* H, double h);
    std::vector<bool> is_electrolyte() const override { return electrolyte_; }
    ActivityModel& model() { return *model_; }

private:
    int n_;
    double T_;
    std::unique_ptr<ActivityModel> model_;
    std::vector<bool> electrolyte_;
    std::vector<double> xhat_, gp_, gm_, xp_;
};

struct PhaseSplitResult {
    int n_phases = 0, n_species = 0;
    std::vector<double> y;     // (n_phases) phase amounts, sum 1
    std::vector<double> x;     // (n_phases * n_species) phase compositions, row-major
    bool converged = false;
    int n_outer_iter = 0;
    double nu_final = 0.0;
};

struct PepOptions {
    double eps_init = 0.03;
    int max_outer = 200;
    double tol = 1.0e-9;
    double eps_y = 1.0e-8;
    double merge_tol = 1.0e-3;
    bool verbose = false;   // print one line per outer iteration (as aiomfac_py's verbose=True)
};

/// the interior-point / active-set solver for any Gibbs energy function; b = feed mole fractions (normalized)
PhaseSplitResult solve_pep_gfe(GibbsEnergyFunction& gfe, const std::vector<double>& b, const PepOptions& opt = {});
/// the same with AiomfacGFE(components, T_K)
PhaseSplitResult solve_pep(const std::vector<Component>& components, const std::vector<double>& b, double T_K,
                           const PepOptions& opt = {});

}  // namespace aiomfac
