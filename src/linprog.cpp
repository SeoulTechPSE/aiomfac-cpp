// scipy.optimize.linprog(method="highs") port; see linprog.hpp.
#include "aiomfac/linprog.hpp"

#include <cmath>
#include <stdexcept>

#include "Highs.h"

namespace aiomfac {

namespace {

int scipy_status(HighsModelStatus s) {
    switch (s) {
        case HighsModelStatus::kModelError: return 2;
        case HighsModelStatus::kOptimal: return 0;
        case HighsModelStatus::kTimeLimit:
        case HighsModelStatus::kIterationLimit: return 1;
        case HighsModelStatus::kInfeasible: return 2;
        case HighsModelStatus::kUnbounded: return 3;
        default: return 4;
    }
}

}  // namespace

LinprogResult linprog(const std::vector<double>& c, const DenseMatrix& A_ub, const std::vector<double>& b_ub,
                      const DenseMatrix& A_eq, const std::vector<double>& b_eq, const std::vector<double>& lb,
                      const std::vector<double>& ub) {
    const int n = static_cast<int>(c.size());
    const int m_ub = A_ub.rows, m_eq = A_eq.rows, m = m_ub + m_eq;
    if ((m_ub && A_ub.cols != n) || (m_eq && A_eq.cols != n) || static_cast<int>(b_ub.size()) != m_ub ||
        static_cast<int>(b_eq.size()) != m_eq || static_cast<int>(lb.size()) != n || static_cast<int>(ub.size()) != n)
        throw std::invalid_argument("linprog: inconsistent dimensions");

    HighsLp lp;
    lp.num_col_ = n;
    lp.num_row_ = m;
    lp.col_cost_ = c;
    lp.col_lower_ = lb;
    lp.col_upper_ = ub;
    lp.row_lower_.assign(m, -kHighsInf);
    lp.row_upper_.assign(m, 0.0);
    for (int i = 0; i < m_ub; ++i) lp.row_upper_[i] = b_ub[i];
    for (int i = 0; i < m_eq; ++i) lp.row_lower_[m_ub + i] = lp.row_upper_[m_ub + i] = b_eq[i];
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = n;
    lp.a_matrix_.num_row_ = m;
    lp.a_matrix_.start_.assign(1, 0);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            const double v = i < m_ub ? A_ub(i, j) : A_eq(i - m_ub, j);
            if (v != 0.0) {                      // scipy.sparse.csc_matrix(dense) keeps the non-zeros only
                lp.a_matrix_.index_.push_back(i);
                lp.a_matrix_.value_.push_back(v);
            }
        }
        lp.a_matrix_.start_.push_back(static_cast<int>(lp.a_matrix_.index_.size()));
    }

    LinprogResult res;
    Highs highs;
    // the options scipy._linprog_highs passes (None-valued ones are skipped there and left at the default)
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("log_to_console", false);
    highs.setOptionValue("presolve", "on");
    highs.setOptionValue("highs_debug_level", 0);
    highs.setOptionValue("simplex_strategy", 1);    // kSimplexStrategyDual
    if (highs.passModel(lp) == HighsStatus::kError) {
        res.status = 2;                              // kModelError
        return res;
    }
    if (highs.run() == HighsStatus::kError) {
        res.status = scipy_status(highs.getModelStatus());
        if (res.status == 0) res.status = 4;
        return res;
    }
    const HighsModelStatus ms = highs.getModelStatus();
    res.status = scipy_status(ms);
    if (ms != HighsModelStatus::kOptimal) return res;      // no solution read (x is None in scipy)

    const HighsSolution& sol = highs.getSolution();
    const HighsInfo& info = highs.getInfo();
    res.has_solution = true;
    res.x = sol.col_value;
    res.fun = info.objective_function_value;
    res.ineqlin_marginals.assign(sol.row_dual.begin(), sol.row_dual.begin() + m_ub);
    res.eqlin_marginals.assign(sol.row_dual.begin() + m_ub, sol.row_dual.end());
    res.slack.resize(m_ub);
    res.con.resize(m_eq);
    for (int i = 0; i < m_ub; ++i) res.slack[i] = lp.row_upper_[i] - sol.row_value[i];
    for (int i = 0; i < m_eq; ++i) res.con[i] = lp.row_upper_[m_ub + i] - sol.row_value[m_ub + i];

    // _check_result (tol = sqrt(1e-9) * 10)
    const double tol = std::sqrt(1e-9) * 10.0;
    bool nans = std::isnan(res.fun);
    for (double v : res.x) nans = nans || std::isnan(v);
    for (double v : res.slack) nans = nans || std::isnan(v);
    for (double v : res.con) nans = nans || std::isnan(v);
    bool feasible = !nans;
    if (feasible) {
        for (int j = 0; j < n; ++j)
            if (!(res.x[j] >= lb[j] - tol && res.x[j] <= ub[j] + tol)) feasible = false;
        for (double v : res.slack)
            if (v < -tol) feasible = false;
        for (double v : res.con)
            if (std::fabs(v) > tol) feasible = false;
    }
    if (res.status == 0 && !feasible) res.status = 4;
    return res;
}

}  // namespace aiomfac
