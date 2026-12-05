// Tangent-plane stability of a single liquid phase (port of aiomfac_py.spinodal; Zuend et al. 2010, Eq. 18-20).
#pragma once

#include <vector>

#include "aiomfac/lle.hpp"

namespace aiomfac {

/// Hessian of g restricted to the composition simplex by eliminating x[dep_index] (default -1: the last species);
/// (n-1) x (n-1), row-major, symmetrized; central differences of g with step h (NaN outside the simplex)
std::vector<double> reduced_hessian(GibbsEnergyFunction& gfe, const std::vector<double>& x, int dep_index = -1,
                                    double h = 5.0e-4);
/// determinant of the reduced Hessian (Z2010 Eq. 20): > 0 stable or metastable, < 0 inside the spinodal
double stability_determinant(GibbsEnergyFunction& gfe, const std::vector<double>& x, int dep_index = -1);
/// stability_determinant at each row of compositions (n_points x n_species, row-major); NaN where AIOMFAC fails
std::vector<double> stability_map(const std::vector<Component>& components, double T_K,
                                  const std::vector<double>& compositions, int dep_index = -1);

}  // namespace aiomfac
