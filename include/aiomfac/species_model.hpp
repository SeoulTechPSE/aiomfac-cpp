// ln a of a liquid phase as a function of species amounts, with its exact Jacobian (phase 3).
//
// Port of aiomfac_py.ad_activity (the JAX transcription of ExplicitLiquidModel.ln_a): species are the neutral
// components (water first), then the ions in a given order, then optionally CO2(aq) (molal, salting-out activity
// coefficient). Output, per species: neutrals ln(gamma x), ions ln(gamma m), CO2(aq) ln(gamma m); reaction constants
// are not included. The same function is LiquidModel.ln_a for systems without internal speciation.
//
// The Jacobian d ln a_i / d n_j is computed by forward-mode automatic differentiation (dual numbers, 8 directions
// per pass). A species with zero amount gives non-finite entries only in its own row, as in the JAX version.
#pragma once

#include <utility>
#include <vector>

#include "aiomfac/activity_model.hpp"

namespace aiomfac {

class SpeciesModel {
public:
    /// components: completed components (neutrals first), as for ActivityModel(..., assume_complete).
    /// ions: for each ion species in species order, (is_cation, index among the model's cations/anions).
    /// co2: append a CO2(aq) species after the ions.
    SpeciesModel(const std::vector<Component>& components, bool assume_complete,
                 const std::vector<std::pair<bool, int>>& ions, bool co2);

    int n_species() const { return N_; }
    int n_neutral() const { return nn_; }

    void ln_a(const double* n, double T_K, double* out);
    /// J[i * N + j] = d ln a_i / d n_j (row-major), not symmetrized
    void jacobian(const double* n, double T_K, double* J);
    /// both at once
    void ln_a_and_jacobian(const double* n, double T_K, double* out, double* J);

    const ActivityModel& model() const { return model_; }

    template <class S>
    void eval(const S* n, S* out);   // at the temperature of the last prepare()

private:
    void prepare(double T_K);

    ActivityModel model_;
    MRState mr_;
    int nn_ = 0, N_ = 0, nc_ = 0, na_ = 0, ngi_ = 0, ngn_ = 0, n_mg_ = 0, ng_ = 0, nk_ = 0;
    int kco2_ = -1;
    std::vector<int> cat_sp_, cat_ix_, an_sp_, an_ix_;   // species index -> padded ion index
    std::vector<double> cz_, az_, mm_, lam_c_, lam_a_;
    // T-dependent constants
    double T_ = -1.0, A_dh_ = 0.0, b_dh_ = 0.0;
    MatrixD psi_, psiT_;
    std::vector<double> ref_plus_cinf_;
};

}  // namespace aiomfac
