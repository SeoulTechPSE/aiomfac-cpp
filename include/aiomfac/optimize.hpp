// Ports of the SciPy optimizers the aiomfac_py solvers call, following SciPy 1.15 operation by operation.
//
// * brentq: scipy.optimize.brentq (scipy/optimize/Zeros/brentq.c)
// * least_squares_trf: scipy.optimize.least_squares(method="trf", jac="2-point", x_scale=1.0, loss="linear",
//   tr_solver="exact") with bounds (scipy/optimize/_lsq/trf.py, common.py; _numdiff.approx_derivative)
// * minimize_bfgs: scipy.optimize.minimize(method="BFGS") without a gradient (2-point differences with the absolute
//   step sqrt(eps)), line search wolfe1 (MINPACK dcsrch, _dcsrch.py) with the wolfe2 fallback (_linesearch.py)
#pragma once

#include <functional>
#include <vector>

namespace aiomfac {

struct BrentqResult {
    double root = 0.0;
    int iterations = 0, function_calls = 0;
    bool converged = false;
};

/// root of f in [a, b] (f(a), f(b) of opposite sign, else std::invalid_argument); as SciPy with disp=False, a run
/// that hits maxiter returns its last iterate with converged = false
BrentqResult brentq(const std::function<double(double)>& f, double a, double b, double xtol = 2.0e-12,
                    double rtol = 8.881784197001252e-16, int maxiter = 100);

using ResidualFn = std::function<std::vector<double>(const std::vector<double>&)>;

struct LeastSquaresResult {
    std::vector<double> x, fun;   // solution and residuals at it
    double cost = 0.0;
    int nfev = 0, njev = 0;
    int status = 0;               // SciPy's: 0 max_nfev, 1 gtol, 2 ftol, 3 xtol, 4 ftol and xtol
};

/// scipy.optimize.least_squares(fun, x0, bounds=(lb, ub), method="trf", ftol, xtol, gtol, max_nfev);
/// throws std::invalid_argument if x0 is outside the bounds or the residuals at the start are not finite
LeastSquaresResult least_squares_trf(const ResidualFn& fun, std::vector<double> x0, const std::vector<double>& lb,
                                     const std::vector<double>& ub, double ftol = 1e-8, double xtol = 1e-8,
                                     double gtol = 1e-8, int max_nfev = -1);

using ScalarFn = std::function<double(const std::vector<double>&)>;

struct MinimizeResult {
    std::vector<double> x, jac;
    double fun = 0.0;
    int nit = 0, nfev = 0, njev = 0;
    int status = 0;               // SciPy's: 0 success, 1 maxiter, 2 precision loss (line search failed), 3 nan
};

/// scipy.optimize.minimize(fun, x0, method="BFGS", options={"gtol": gtol, "maxiter": maxiter}) (norm = inf,
/// xrtol = 0, c1 = 1e-4, c2 = 0.9); maxiter < 0 means 200 * len(x0). Exceptions thrown by fun propagate.
MinimizeResult minimize_bfgs(const ScalarFn& fun, std::vector<double> x0, double gtol = 1e-5, int maxiter = -1);

}  // namespace aiomfac
