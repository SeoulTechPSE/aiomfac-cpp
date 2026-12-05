// Python / numpy / SciPy semantics shared by the solver ports (internal header, not installed): builtin min/max with
// NaN, math.log / math.exp errors, numpy's pairwise sum, scipy.optimize.brentq raising on NaN and non-convergence,
// np.linalg.lstsq / solve.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "aiomfac/optimize.hpp"

namespace aiomfac {
namespace pyemu {

using Vec = std::vector<double>;
using IVec = std::vector<int>;
inline const double NaN = std::numeric_limits<double>::quiet_NaN();
inline const double INF = std::numeric_limits<double>::infinity();

inline double py_min(double a, double b) { return (b < a) ? b : a; }   // builtin min(a, b)
inline double py_max(double a, double b) { return (b > a) ? b : a; }   // builtin max(a, b)

/// math.log: ValueError (domain_error) for x <= 0
inline double py_log(double x) {
    if (x > 0 || std::isnan(x)) return std::log(x);
    throw std::domain_error("math domain error");
}

/// math.exp: OverflowError for a finite argument whose result overflows
inline double py_exp(double x) {
    const double r = std::exp(x);
    if (std::isinf(r) && std::isfinite(x)) throw std::overflow_error("math range error");
    return r;
}

/// numpy's pairwise summation (np.sum / ndarray.sum of a contiguous float64 array)
inline double pairwise_sum(const double* a, size_t n) {
    if (n < 8) {
        double res = 0.;
        for (size_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}
inline double np_sum(const Vec& v) { return pairwise_sum(v.data(), v.size()); }

inline double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

inline double abs_max(const Vec& v) {   // float(np.abs(v).max())
    double m = -INF;
    for (double e : v) {
        const double a = std::fabs(e);
        if (std::isnan(a)) return a;
        if (a > m) m = a;
    }
    return m;
}

inline double vmin(const Vec& v) {      // v.min() (NaN propagates)
    double m = INF;
    for (double e : v) {
        if (std::isnan(e)) return e;
        if (e < m) m = e;
    }
    return m;
}

inline double vmax(const Vec& v) {
    double m = -INF;
    for (double e : v) {
        if (std::isnan(e)) return e;
        if (e > m) m = e;
    }
    return m;
}

/// scipy.optimize.brentq with disp=True: ValueError (invalid_argument) for NaN values or no sign change,
/// RuntimeError when it does not converge in 100 iterations
inline double py_brentq(const std::function<double(double)>& f, double a, double b, double xtol, double rtol) {
    auto fw = [&f](double x) {
        const double v = f(x);
        if (std::isnan(v)) throw std::invalid_argument("brentq: the function value is NaN");
        return v;
    };
    const BrentqResult r = brentq(fw, a, b, xtol, rtol, 100);
    if (!r.converged) throw std::runtime_error("brentq: failed to converge");
    return r.root;
}

/// np.linalg.lstsq(A, b, rcond=None)[0]: minimum-norm least-squares solution (complete orthogonal decomposition;
/// rank threshold eps * max(m, n) relative to the largest pivot, as gelsd's singular-value cut-off)
inline Vec lstsq(const std::vector<Vec>& A, const Vec& b) {
    const int m = static_cast<int>(A.size()), n = m ? static_cast<int>(A[0].size()) : 0;
    Eigen::MatrixXd M(m, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) M(i, j) = A[i][j];
    Eigen::VectorXd rhs = Eigen::Map<const Eigen::VectorXd>(b.data(), m);
    Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> cod;
    cod.setThreshold(std::numeric_limits<double>::epsilon() * std::max(m, n));
    cod.compute(M);
    const Eigen::VectorXd x = cod.solve(rhs);
    return Vec(x.data(), x.data() + x.size());
}

/// np.linalg.solve (LAPACK gesv: LU with partial pivoting); false if a pivot is exactly zero (LinAlgError)
inline bool lu_solve(std::vector<Vec> A, Vec b, Vec& x) {
    const int n = static_cast<int>(A.size());
    IVec piv(n);
    for (int k = 0; k < n; ++k) {
        int p = k;
        double best = std::fabs(A[k][k]);
        for (int i = k + 1; i < n; ++i)
            if (std::fabs(A[i][k]) > best) {
                best = std::fabs(A[i][k]);
                p = i;
            }
        piv[k] = p;
        if (A[p][k] == 0.0) return false;
        if (p != k) std::swap(A[p], A[k]);
        const double r = 1.0 / A[k][k];
        for (int i = k + 1; i < n; ++i) A[i][k] *= r;
        for (int i = k + 1; i < n; ++i)
            for (int j = k + 1; j < n; ++j) A[i][j] -= A[i][k] * A[k][j];
    }
    for (int k = 0; k < n; ++k)
        if (piv[k] != k) std::swap(b[k], b[piv[k]]);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j) b[i] -= A[i][j] * b[j];
    for (int i = n - 1; i >= 0; --i) {
        for (int j = i + 1; j < n; ++j) b[i] -= A[i][j] * b[j];
        b[i] /= A[i][i];
    }
    x = b;
    return true;
}

inline int gcd(int a, int b) { return b == 0 ? std::abs(a) : gcd(b, a % b); }

}  // namespace pyemu
}  // namespace aiomfac
