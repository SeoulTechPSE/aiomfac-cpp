// scipy.optimize.linprog(method="highs") on top of HiGHS 1.8.0 (the version SciPy 1.15 vendors): the same LP
// layout (rows = A_ub then A_eq, columns in CSC order without explicit zeros), the same HiGHS options and the same
// status mapping and post-check (scipy.optimize._linprog_highs, _linprog_util._check_result).
#pragma once

#include <limits>
#include <vector>

namespace aiomfac {

/// dense row-major matrix for linprog's constraint blocks
struct DenseMatrix {
    int rows = 0, cols = 0;
    std::vector<double> a;
    DenseMatrix() = default;
    DenseMatrix(int r, int c) : rows(r), cols(c), a(static_cast<size_t>(r) * c, 0.0) {}
    double& operator()(int i, int j) { return a[static_cast<size_t>(i) * cols + j]; }
    double operator()(int i, int j) const { return a[static_cast<size_t>(i) * cols + j]; }
};

struct LinprogResult {
    int status = 4;                       // SciPy's: 0 optimal, 1 limit, 2 infeasible, 3 unbounded, 4 numerical
    bool has_solution = false;            // x, fun and the marginals are set only for an optimal HiGHS status
    std::vector<double> x;
    double fun = 0.0;
    std::vector<double> ineqlin_marginals, eqlin_marginals;
    std::vector<double> slack, con;       // b_ub - A_ub x,  b_eq - A_eq x
};

constexpr double LP_INF = std::numeric_limits<double>::infinity();

/// min c^T x  s.t.  A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub  (empty blocks: rows = 0, cols = n)
LinprogResult linprog(const std::vector<double>& c, const DenseMatrix& A_ub, const std::vector<double>& b_ub,
                      const DenseMatrix& A_eq, const std::vector<double>& b_eq, const std::vector<double>& lb,
                      const std::vector<double>& ub);

}  // namespace aiomfac
