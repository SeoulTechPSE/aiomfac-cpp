// Port of aiomfac_py.spinodal; the order of operations follows the Python code.
#include "aiomfac/spinodal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Dense>

namespace aiomfac {

std::vector<double> reduced_hessian(GibbsEnergyFunction& gfe, const std::vector<double>& x_in, int dep_index,
                                    double h) {
    const int n = gfe.n_species();
    if (static_cast<int>(x_in.size()) != n) throw std::invalid_argument("reduced_hessian: x must have n_species entries");
    double xs = 0.0;
    for (double v : x_in) xs += v;
    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) x[i] = x_in[i] / xs;
    if (dep_index < 0) dep_index = n - 1;
    std::vector<int> free;
    for (int i = 0; i < n; ++i)
        if (i != dep_index) free.push_back(i);
    const int m = static_cast<int>(free.size());
    const double nan = std::numeric_limits<double>::quiet_NaN();

    std::vector<double> xx(n);
    auto gt = [&](const std::vector<double>& u) {
        double su = 0.0;
        for (int k = 0; k < m; ++k) {
            xx[free[k]] = u[k];
            su += u[k];
        }
        xx[dep_index] = 1.0 - su;
        for (double v : xx)
            if (v <= 0.0) return nan;
        return gfe.g(xx.data());
    };

    std::vector<double> u0(m), steps(m);
    for (int k = 0; k < m; ++k) {
        u0[k] = x[free[k]];
        steps[k] = std::max(h * std::max(std::fabs(u0[k]), 1.0), 1.0e-6);
        steps[k] = std::min(steps[k], 0.3 * std::max(u0[k], 1.0e-8));
    }
    const double g0 = gt(u0);
    std::vector<double> gp(m), gm(m);
    for (int i = 0; i < m; ++i) {
        std::vector<double> up = u0, um = u0;
        up[i] += steps[i];
        um[i] -= steps[i];
        gp[i] = gt(up);
        gm[i] = gt(um);
    }
    std::vector<double> H(m * m, 0.0);
    for (int i = 0; i < m; ++i) H[i * m + i] = (gp[i] - 2.0 * g0 + gm[i]) / (steps[i] * steps[i]);
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            std::vector<double> upp = u0, umm = u0, upm = u0, ump = u0;
            upp[i] += steps[i]; upp[j] += steps[j];
            umm[i] -= steps[i]; umm[j] -= steps[j];
            upm[i] += steps[i]; upm[j] -= steps[j];
            ump[i] -= steps[i]; ump[j] += steps[j];
            const double gpp = gt(upp), gpm = gt(upm), gmp = gt(ump), gmm = gt(umm);
            H[i * m + j] = H[j * m + i] = (gpp - gpm - gmp + gmm) / (4.0 * steps[i] * steps[j]);
        }
    }
    std::vector<double> S(m * m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) S[i * m + j] = 0.5 * (H[i * m + j] + H[j * m + i]);
    return S;
}

double stability_determinant(GibbsEnergyFunction& gfe, const std::vector<double>& x, int dep_index) {
    const std::vector<double> H = reduced_hessian(gfe, x, dep_index);
    const int m = gfe.n_species() - 1;
    if (m == 0) return 1.0;   // numpy: det of a 0 x 0 matrix
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> M(H.data(), m, m);
    return Eigen::PartialPivLU<Eigen::MatrixXd>(Eigen::MatrixXd(M)).determinant();
}

std::vector<double> stability_map(const std::vector<Component>& components, double T_K,
                                  const std::vector<double>& compositions, int dep_index) {
    AiomfacGFE gfe(components, T_K);
    const int n = gfe.n_species();
    const size_t np_ = compositions.size() / n;
    std::vector<double> out(np_, std::numeric_limits<double>::quiet_NaN());
    for (size_t p = 0; p < np_; ++p) {
        try {
            out[p] = stability_determinant(gfe, std::vector<double>(compositions.begin() + p * n,
                                                                    compositions.begin() + (p + 1) * n),
                                           dep_index);
        } catch (const std::exception&) {
        }
    }
    return out;
}

}  // namespace aiomfac
