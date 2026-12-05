// Liquid-liquid-solid phase equilibrium: port of aiomfac_py/phase_equilibrium.py (PhaseEquilibrium; see
// phase_equilibrium.hpp). The methods follow the Python ones statement by statement (names in comments); numpy and
// Python semantics that decide control flow are emulated (NaN comparisons, builtin min/max, math.log / math.exp
// errors, the exceptions each Python try-block catches). Python exception classes map to C++ ones as:
//   ValueError -> std::invalid_argument / std::domain_error (LinAlgError derives from invalid_argument, as numpy's
//   LinAlgError from ValueError), OverflowError -> std::overflow_error, ZeroDivisionError -> ZeroDivision,
//   KeyError -> std::out_of_range, RuntimeError -> std::runtime_error.
#include "aiomfac/phase_equilibrium.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

#include <Eigen/Dense>

#include "aiomfac/linprog.hpp"
#include "aiomfac/optimize.hpp"
#include "pe_liquid.hpp"
#include "pyemu.hpp"

namespace aiomfac {

using namespace pe_detail;
using namespace pyemu;

namespace {

using EV = Eigen::VectorXd;
using StrVec = std::vector<std::string>;

// first 512 values of numpy.random.default_rng(12345).standard_normal(): the stream of _trial_points (a new generator
// per call, standard_normal(N) for each liquid in turn)
const double RNG12345[] = {
#include "pe_rng12345.inc"
};
constexpr int RNG_LEN = sizeof(RNG12345) / sizeof(double);

// ---- exception classes of the Python try-blocks ---------------------------------------------------------------------
bool is_value_error(const std::exception& e) {
    return dynamic_cast<const std::invalid_argument*>(&e) || dynamic_cast<const std::domain_error*>(&e);
}
/// (ValueError, OverflowError, FloatingPointError, ZeroDivisionError)
bool is_numeric(const std::exception& e) {
    return is_value_error(e) || dynamic_cast<const std::overflow_error*>(&e) || dynamic_cast<const ZeroDivision*>(&e);
}

// ---- numpy helpers -------------------------------------------------------------------------------------------------
double nsum(const EV& v) { return pairwise_sum(v.data(), static_cast<size_t>(v.size())); }
double nsum_mask(const double* v, const Mask& m, bool absval = false) {
    Vec t;
    for (size_t i = 0; i < m.size(); ++i)
        if (m[i]) t.push_back(absval ? std::fabs(v[i]) : v[i]);
    return np_sum(t);
}
/// np.max (NaN propagates); -inf for an empty input is never used
double np_max(const double* v, size_t n) {
    double m = -INF;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(v[i])) return v[i];
        if (v[i] > m) m = v[i];
    }
    return m;
}
double np_min(const double* v, size_t n) {
    double m = INF;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(v[i])) return v[i];
        if (v[i] < m) m = v[i];
    }
    return m;
}
double np_max(const Vec& v) { return np_max(v.data(), v.size()); }
double np_min(const Vec& v) { return np_min(v.data(), v.size()); }
double np_max(const EV& v) { return np_max(v.data(), static_cast<size_t>(v.size())); }
/// float(np.max(np.abs(a - b)))
double max_abs_diff(const double* a, const double* b, size_t n) {
    double m = -INF;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(a[i] - b[i]);
        if (std::isnan(d)) return d;
        if (d > m) m = d;
    }
    return m;
}
double max_abs_diff(const Vec& a, const Vec& b) { return max_abs_diff(a.data(), b.data(), a.size()); }
/// np.argmax / np.argmin (first extreme; a NaN wins)
int np_argmax(const Vec& v) {
    int k = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (std::isnan(v[i])) return static_cast<int>(i);
        if (v[i] > v[k]) k = static_cast<int>(i);
    }
    return k;
}
int np_argmin(const Vec& v) {
    int k = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (std::isnan(v[i])) return static_cast<int>(i);
        if (v[i] < v[k]) k = static_cast<int>(i);
    }
    return k;
}
/// builtin max(items, key=...): the first item with the largest key (later items replace it only if strictly larger)
template <class It, class Key>
int first_max(const std::vector<It>& items, Key key) {
    int best = 0;
    double bk = key(items[0]);
    for (size_t i = 1; i < items.size(); ++i) {
        const double k = key(items[i]);
        if (k > bk) {
            bk = k;
            best = static_cast<int>(i);
        }
    }
    return best;
}
template <class It, class Key>
int first_min(const std::vector<It>& items, Key key) {
    int best = 0;
    double bk = key(items[0]);
    for (size_t i = 1; i < items.size(); ++i) {
        const double k = key(items[i]);
        if (k < bk) {
            bk = k;
            best = static_cast<int>(i);
        }
    }
    return best;
}
bool all_finite(const EV& v) { return v.allFinite(); }
/// np.minimum / np.maximum of two scalars (NaN propagates)
double py_min_np(double a, double b) { return std::isnan(a) || std::isnan(b) ? NaN : (b < a ? b : a); }
bool all_finite(const Vec& v) {
    for (double e : v)
        if (!std::isfinite(e)) return false;
    return true;
}
EV to_ev(const Vec& v) { return Eigen::Map<const EV>(v.data(), static_cast<Eigen::Index>(v.size())); }
Vec to_vec(const EV& v) { return Vec(v.data(), v.data() + v.size()); }
Vec seg(const EV& x, int a, int N) { return Vec(x.data() + static_cast<size_t>(a) * N, x.data() + static_cast<size_t>(a + 1) * N); }
EV concat(const std::vector<Vec>& parts) {
    size_t n = 0;
    for (const auto& p : parts) n += p.size();
    EV x(static_cast<Eigen::Index>(n));
    size_t o = 0;
    for (const auto& p : parts) {
        for (size_t i = 0; i < p.size(); ++i) x[static_cast<Eigen::Index>(o + i)] = p[i];
        o += p.size();
    }
    return x;
}
Mask concat_mask(const std::vector<Mask>& parts) {
    Mask m;
    for (const auto& p : parts) m.insert(m.end(), p.begin(), p.end());
    return m;
}
bool any(const Mask& m) {
    for (char c : m)
        if (c) return true;
    return false;
}
bool all(const Mask& m) {
    for (char c : m)
        if (!c) return false;
    return true;
}

/// scipy.linalg.null_space(A): right singular vectors of the singular values <= max(s) * eps * max(M, N)
MatX null_space(const MatX& A) {
    if (!A.allFinite()) throw std::invalid_argument("array must not contain infs or NaNs");
    const Eigen::Index M = A.rows(), Nn = A.cols();
    Eigen::JacobiSVD<MatX> svd(A, Eigen::ComputeFullV);
    const EV s = svd.singularValues();
    const double smax = s.size() ? s.maxCoeff() : 0.0;
    const double tol = smax * std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(M, Nn));
    Eigen::Index num = 0;
    for (Eigen::Index i = 0; i < s.size(); ++i)
        if (s[i] > tol) ++num;
    return svd.matrixV().rightCols(Nn - num);
}

/// np.linalg.eigh (ascending); a non-finite input gives NaN results, as LAPACK does through numpy
void eigh(const MatX& M, EV& w, MatX& Q) {
    if (!M.allFinite()) {
        w = EV::Constant(M.rows(), NaN);
        Q = MatX::Constant(M.rows(), M.cols(), NaN);
        return;
    }
    Eigen::SelfAdjointEigenSolver<MatX> es(M);
    w = es.eigenvalues();
    Q = es.eigenvectors();
}

/// np.linalg.lstsq(A, b, rcond=None)[0] (LinAlgError for non-finite input: the SVD does not converge)
EV lstsq(const MatX& A, const EV& b) {
    if (!A.allFinite() || !b.allFinite()) throw LinAlgError("SVD did not converge in Linear Least Squares");
    Eigen::CompleteOrthogonalDecomposition<MatX> cod;
    cod.setThreshold(std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(A.rows(), A.cols())));
    cod.compute(A);
    return cod.solve(b);
}

/// np.linalg.solve (LU with partial pivoting; LinAlgError only for an exactly zero pivot, NaN passes through)
EV lu_solve_ev(MatX A, EV b) {
    const Eigen::Index n = A.rows();
    std::vector<Eigen::Index> piv(n);
    for (Eigen::Index k = 0; k < n; ++k) {
        Eigen::Index p = k;
        double best = std::fabs(A(k, k));
        for (Eigen::Index i = k + 1; i < n; ++i)
            if (std::fabs(A(i, k)) > best) {
                best = std::fabs(A(i, k));
                p = i;
            }
        piv[k] = p;
        if (A(p, k) == 0.0) throw LinAlgError("Singular matrix");
        if (p != k) A.row(p).swap(A.row(k));
        const double r = 1.0 / A(k, k);
        for (Eigen::Index i = k + 1; i < n; ++i) A(i, k) *= r;
        for (Eigen::Index i = k + 1; i < n; ++i)
            for (Eigen::Index j = k + 1; j < n; ++j) A(i, j) -= A(i, k) * A(k, j);
    }
    for (Eigen::Index k = 0; k < n; ++k)
        if (piv[k] != k) std::swap(b[k], b[piv[k]]);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < i; ++j) b[i] -= A(i, j) * b[j];
    for (Eigen::Index i = n - 1; i >= 0; --i) {
        for (Eigen::Index j = i + 1; j < n; ++j) b[i] -= A(i, j) * b[j];
        b[i] /= A(i, i);
    }
    return b;
}

/// columns of the active entries of A (A[:, act])
MatX cols_of(const MatX& A, const Mask& act) {
    int k = 0;
    for (char c : act) k += c ? 1 : 0;
    MatX R(A.rows(), k);
    int j = 0;
    for (size_t i = 0; i < act.size(); ++i)
        if (act[i]) R.col(j++) = A.col(static_cast<Eigen::Index>(i));
    return R;
}
/// Z (len(x), ncols) with Z[act] = Za
MatX scatter_rows(const MatX& Za, const Mask& act) {
    MatX Z = MatX::Zero(static_cast<Eigen::Index>(act.size()), Za.cols());
    int r = 0;
    for (size_t i = 0; i < act.size(); ++i)
        if (act[i]) Z.row(static_cast<Eigen::Index>(i)) = Za.row(r++);
    return Z;
}

// ---- Python formatting -------------------------------------------------------------------------------------------
std::string fmt(const char* f, double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, f, v);
    return buf;
}
std::string py_repr_str(const std::string& s) {
    const bool sq = s.find('\'') != std::string::npos, dq = s.find('"') != std::string::npos;
    if (sq && !dq) return "\"" + s + "\"";
    std::string o = "'";
    for (char c : s) {
        if (c == '\'' || c == '\\') o += '\\';
        o += c;
    }
    return o + "'";
}
std::string py_list_repr(const StrVec& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) o += (i ? ", " : "") + py_repr_str(v[i]);
    return o + "]";
}
/// round(x, 9) (exact decimal rounding of the binary value)
double py_round9(double x) {
    if (!std::isfinite(x)) return x;
    char buf[512];
    std::snprintf(buf, sizeof buf, "%.9f", x);
    return std::strtod(buf, nullptr);
}

double lookup_nv(const NamedValues& d, const std::string& k, double dflt) {
    for (const auto& kv : d)
        if (kv.first == k) return kv.second;
    return dflt;
}
bool has_key(const NamedValues& d, const std::string& k) {
    for (const auto& kv : d)
        if (kv.first == k) return true;
    return false;
}
void set_nv(NamedValues& d, const std::string& k, double v) {
    for (auto& kv : d)
        if (kv.first == k) {
            kv.second = v;
            return;
        }
    d.emplace_back(k, v);
}
bool contains(const StrVec& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }
int index_of(const StrVec& v, const std::string& s) {
    const auto it = std::find(v.begin(), v.end(), s);
    if (it == v.end()) throw std::invalid_argument("'" + s + "' is not in list");   // list.index: ValueError
    return static_cast<int>(it - v.begin());
}

/// scipy.optimize.minimize_scalar(method="bounded") (_minimize_scalar_bounded): returns (x, fun)
std::pair<double, double> minimize_scalar_bounded(const std::function<double(double)>& func, double x1, double x2,
                                                  double xatol, int maxiter = 500) {
    const int maxfun = maxiter;
    const double sqrt_eps = std::sqrt(2.2e-16);
    const double golden_mean = 0.5 * (3.0 - std::sqrt(5.0));
    double a = x1, b = x2;
    double fulc = a + golden_mean * (b - a);
    double nfc = fulc, xf = fulc;
    double rat = 0.0, e = 0.0;
    double x = xf;
    double fx = func(x);
    int num = 1;
    double fu = INF;
    double ffulc = fx, fnfc = fx;
    double xm = 0.5 * (a + b);
    double tol1 = sqrt_eps * std::fabs(xf) + xatol / 3.0;
    double tol2 = 2.0 * tol1;
    while (std::fabs(xf - xm) > (tol2 - 0.5 * (b - a))) {
        bool golden = true;
        if (std::fabs(e) > tol1) {
            golden = false;
            double r = (xf - nfc) * (fx - ffulc);
            double q = (xf - fulc) * (fx - fnfc);
            double p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if (q > 0.0) p = -p;
            q = std::fabs(q);
            r = e;
            e = rat;
            if ((std::fabs(p) < std::fabs(0.5 * q * r)) && (p > q * (a - xf)) && (p < q * (b - xf))) {
                rat = (p + 0.0) / q;
                x = xf + rat;
                if (((x - a) < tol2) || ((b - x) < tol2)) {
                    const double d = xm - xf;
                    const double si = (d > 0) - (d < 0) + (d == 0 ? 1.0 : 0.0);
                    rat = tol1 * si;
                }
            } else {
                golden = true;
            }
        }
        if (golden) {
            e = (xf >= xm) ? a - xf : b - xf;
            rat = golden_mean * e;
        }
        const double si = (rat > 0) - (rat < 0) + (rat == 0 ? 1.0 : 0.0);
        x = xf + si * std::max(std::fabs(rat), tol1);
        fu = func(x);
        num += 1;
        if (fu <= fx) {
            if (x >= xf)
                a = xf;
            else
                b = xf;
            fulc = nfc;
            ffulc = fnfc;
            nfc = xf;
            fnfc = fx;
            xf = x;
            fx = fu;
        } else {
            if (x < xf)
                a = x;
            else
                b = x;
            if ((fu <= fnfc) || (nfc == xf)) {
                fulc = nfc;
                ffulc = fnfc;
                nfc = x;
                fnfc = fu;
            } else if ((fu <= ffulc) || (fulc == xf) || (fulc == nfc)) {
                fulc = x;
                ffulc = fu;
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * std::fabs(xf) + xatol / 3.0;
        tol2 = 2.0 * tol1;
        if (num >= maxfun) break;
    }
    return {xf, fx};
}

/// liquid in the species basis (LiquidPhase before _to_components)
struct Liq {
    Vec amounts, ln_a;
    double total() const { return np_sum(amounts); }
    Vec mole_fractions() const {
        const double t = total();
        Vec m(amounts.size());
        for (size_t i = 0; i < m.size(); ++i) m[i] = amounts[i] / t;
        return m;
    }
};

}  // namespace

// =====================================================================================================================
// per-solve state and the solver methods (PhaseEquilibrium attributes set in _solve, and the methods using them)
// =====================================================================================================================

struct PESolveImpl {
    PhaseEquilibrium& pe;
    LiquidBase& lm;
    const PEOptions& opt;
    const int N, Nc, nn;
    std::vector<const Solid*> solids_now;
    std::vector<const Gas*> gases_now;
    int gas_mode = 0;                  // 0 none, 1 open, 2 closed
    MatX W;                            // solid + gas columns
    EV solid_cost_now, gas_cost;
    double n_air = 0.0;
    double trunc_max = 0.0;
    long ls_failures = 0;
    std::set<std::string> enabled_keys;

    explicit PESolveImpl(PhaseEquilibrium& p)
        : pe(p), lm(*p.lm_), opt(p.options), N(p.N_), Nc(p.Nc_), nn(p.lm_->n_neutral) {}

    void check_interrupt() const {
        if (pe.interrupt && pe.interrupt()) throw PEInterrupted();
    }
    bool use_ad() const { return opt.hess_scheme == "ad" && lm.has_ad(); }
    int S() const { return static_cast<int>(solids_now.size()); }
    int K() const { return static_cast<int>(gases_now.size()); }

    // ------------------------------------------------------------------------------------------------- columns
    MatX columns_solids(const std::vector<const Solid*>& items) const {
        MatX V = MatX::Zero(Nc, static_cast<Eigen::Index>(items.size()));
        for (size_t j = 0; j < items.size(); ++j)
            for (const auto& in : items[j]->ions) V(index_of(pe.names_, in.first), j) = in.second;
        return V;
    }
    MatX columns_gases(const std::vector<const Gas*>& items) const {
        MatX V = MatX::Zero(Nc, static_cast<Eigen::Index>(items.size()));
        for (size_t j = 0; j < items.size(); ++j)
            for (const auto& in : items[j]->ions) V(index_of(pe.names_, in.first), j) = in.second;
        return V;
    }

    MatX build_A(int n_liq) const {
        const int nx = n_liq * N + static_cast<int>(W.cols());
        std::vector<EV> rows;
        for (int i = 1; i < Nc; ++i) {
            EV r = EV::Zero(nx);
            for (int a = 0; a < n_liq; ++a)
                for (int j = 0; j < N; ++j) r[a * N + j] = pe.E_[i][j];
            for (Eigen::Index j = 0; j < W.cols(); ++j) r[n_liq * N + j] = W(i, j);
            rows.push_back(r);
        }
        bool anyz = false;
        for (double v : pe.z_) anyz = anyz || v != 0.0;
        if (anyz)
            for (int a = 0; a < n_liq; ++a) {
                EV r = EV::Zero(nx);
                for (int j = 0; j < N; ++j) r[a * N + j] = pe.z_[j];
                rows.push_back(r);
            }
        MatX A(static_cast<Eigen::Index>(rows.size()), nx);
        for (size_t i = 0; i < rows.size(); ++i) A.row(static_cast<Eigen::Index>(i)) = rows[i].transpose();
        return A;
    }

    Mask free_mask(int n_liq) const {
        Mask m;
        for (int a = 0; a < n_liq; ++a) m.insert(m.end(), lm.free.begin(), lm.free.end());
        m.insert(m.end(), S(), 0);
        m.insert(m.end(), K(), gas_mode == 1 ? 1 : 0);
        return m;
    }

    // ------------------------------------------------------------------------------------------------- objective
    struct Raw {
        double F = 0.0;
        std::vector<Vec> lna;
        EV gg;
        MatX Hg;
    };

    void gas_terms(const EV& g, double& F, EV& grad, MatX& H) const {
        const EV& cg = gas_cost;
        const Eigen::Index k = g.size();
        if (gas_mode != 2 || k == 0) {
            F = g.dot(cg);
            grad = cg;
            H = MatX::Zero(k, k);
            return;
        }
        const double ntot = n_air + nsum(g);
        EV ln_y(k);
        for (Eigen::Index i = 0; i < k; ++i) ln_y[i] = std::log(g[i] / ntot);
        F = g.dot(cg + ln_y) + n_air * py_log(n_air / ntot);
        if (ntot == 0.0) throw ZeroDivision();
        H = MatX::Zero(k, k);
        for (Eigen::Index i = 0; i < k; ++i) H(i, i) = 1.0 / g[i];
        H.array() -= 1.0 / ntot;
        grad = cg + ln_y;
    }

    Raw objective(const EV& x, int n_liq, double ln_rh, const Mask* act) const {
        Raw rv;
        double F = 0.0;
        for (int a = 0; a < n_liq; ++a) {
            const double* n = x.data() + static_cast<size_t>(a) * N;
            Vec la(N);
            lm.ln_a(n, pe.T_, la.data());
            double d = 0.0;
            for (int i = 0; i < N; ++i)
                if (!act || (*act)[a * N + i]) d += n[i] * la[i];
            F += d - n[0] * ln_rh;
            rv.lna.push_back(std::move(la));
        }
        const int S_ = S();
        const EV u = x.segment(n_liq * N, S_);
        const EV g = x.segment(n_liq * N + S_, x.size() - n_liq * N - S_);
        F += u.dot(solid_cost_now);
        double Fg;
        gas_terms(g, Fg, rv.gg, rv.Hg);
        rv.F = F + Fg;
        return rv;
    }

    std::optional<Raw> raw(const EV& x, int n_liq, double ln_rh, const Mask& act) const {
        try {
            return objective(x, n_liq, ln_rh, &act);
        } catch (const std::exception& e) {
            if (!is_numeric(e)) throw;
            return std::nullopt;
        }
    }

    EV grad(const std::vector<Vec>& lna, double ln_rh, const EV& gg) const {
        const int n_liq = static_cast<int>(lna.size());
        EV g(n_liq * N + S() + gg.size());
        for (int a = 0; a < n_liq; ++a) {
            for (int i = 0; i < N; ++i) g[a * N + i] = lna[a][i];
            g[a * N] -= ln_rh;
        }
        g.segment(n_liq * N, S()) = solid_cost_now;
        g.segment(n_liq * N + S(), gg.size()) = gg;
        return g;
    }

    // ------------------------------------------------------------------------------------------------- SI
    NamedValues si_of(const Vec& ln_a, double ln_rh, const std::vector<const Solid*>* solids = nullptr) const {
        const auto& sl = solids ? *solids : pe.all_solids_;
        NamedValues out;
        for (const Solid* s : sl) {
            double v = 0.0;
            for (const auto& in : s->ions) v += in.second * ln_a[index_of(pe.names_, in.first)];
            v = v + s->h_eff() * ln_rh - pe.lnk_.at(s->key);
            out.emplace_back(s->key, v);
        }
        return out;
    }
    double si_one(const Vec& ln_a, double ln_rh, const Solid* s) const {
        std::vector<const Solid*> one{s};
        return si_of(ln_a, ln_rh, &one)[0].second;
    }
    NamedValues si_liquids(const std::vector<Liq>& liquids, double ln_rh) const {
        NamedValues out;
        for (const auto& L : liquids)
            for (const auto& kv : si_of(L.ln_a, ln_rh))
                if (!std::isnan(kv.second)) set_nv(out, kv.first, py_max(lookup_nv(out, kv.first, -INF), kv.second));
        return out;
    }
    EV solid_cost(const std::vector<const Solid*>& solids, double ln_rh) const {
        EV c(static_cast<Eigen::Index>(solids.size()));
        for (size_t j = 0; j < solids.size(); ++j) c[j] = pe.lnk_.at(solids[j]->key) - solids[j]->h_eff() * ln_rh;
        return c;
    }

    // ------------------------------------------------------------------------------------------------- traces
    void restore_constraints(EV& x, Mask& act, const MatX& A, const EV& target, int n_liq) const {
        const int nl = n_liq * N;
        Mask bounded_liq(x.size(), 0);
        for (int i = 0; i < nl; ++i) bounded_liq[i] = !lm.free[i % N];
        for (int it = 0; it < 5; ++it) {
            const EV r = A * x - target;
            bool nz = false;
            for (Eigen::Index i = 0; i < r.size(); ++i) nz = nz || std::fabs(r[i]) > 0.0;
            if (!nz) return;
            const MatX Aa = cols_of(A, act);
            EV w(Aa.cols());
            int k = 0;
            for (size_t i = 0; i < act.size(); ++i)
                if (act[i]) w[k++] = std::fabs(x[static_cast<Eigen::Index>(i)]) + 1e-300;
            const MatX M = (Aa * w.asDiagonal()) * Aa.transpose();
            const EV y = lstsq(M, r);
            const EV corr = w.cwiseProduct(Aa.transpose() * y);
            k = 0;
            for (size_t i = 0; i < act.size(); ++i)
                if (act[i]) x[static_cast<Eigen::Index>(i)] -= corr[k++];
            bool bad_any = false;
            for (size_t i = 0; i < act.size(); ++i)
                if (act[i] && bounded_liq[i] && x[static_cast<Eigen::Index>(i)] <= 0.0) {
                    bad_any = true;
                }
            if (!bad_any) return;
            for (size_t i = 0; i < act.size(); ++i)
                if (act[i] && bounded_liq[i] && x[static_cast<Eigen::Index>(i)] <= 0.0) {
                    x[static_cast<Eigen::Index>(i)] = 0.0;
                    act[i] = 0;
                }
        }
    }

    bool skip_trace_species(int i) const { return lm.free[i] || (lm.carb && i == lm.kc) || pe.reactive_[i]; }

    bool truncate(EV& x, int n_liq, Mask& act, const MatX& A) {
        const double tol = opt.trace_tol;
        const EV target = A * x;
        bool changed = false;
        for (int i = 1; i < N; ++i) {
            if (skip_trace_species(i)) continue;
            std::vector<int> idx;
            for (int a = 0; a < n_liq; ++a)
                if (act[a * N + i]) idx.push_back(a * N + i);
            if (idx.size() < 2) continue;
            const int keep = idx[first_max(idx, [&](int k) { return x[k]; })];
            for (int k : idx)
                if (k != keep && x[k] < tol && x[keep] >= 10.0 * x[k]) {
                    x[keep] += x[k];
                    trunc_max = py_max(trunc_max, x[k]);
                    x[k] = 0.0;
                    act[k] = 0;
                    changed = true;
                }
        }
        if (changed) restore_constraints(x, act, A, target, n_liq);
        return changed;
    }

    bool vanish(EV& x, int n_liq, Mask& act, const MatX& A, double tiny = 1.0e-20) {
        bool changed = false;
        const EV target = A * x;
        std::vector<int> tail;
        for (Eigen::Index k = n_liq * N; k < x.size(); ++k)
            if (act[k]) tail.push_back(static_cast<int>(k));
        for (int i = 1; i < N; ++i) {
            if (skip_trace_species(i)) continue;
            std::vector<int> idx;
            for (int a = 0; a < n_liq; ++a)
                if (act[a * N + i]) idx.push_back(a * N + i);
            if (idx.empty()) continue;
            double mx = x[idx[0]];
            for (size_t j = 1; j < idx.size(); ++j)
                if (x[idx[j]] > mx) mx = x[idx[j]];
            if (mx >= tiny) continue;
            if (i < Nc) {
                const int row = i - 1;
                bool any_nz = false;
                for (int t : tail) any_nz = any_nz || A(row, t) != 0.0;
                if (!any_nz) continue;
            }
            for (int k : idx) {
                trunc_max = py_max(trunc_max, x[k]);
                x[k] = 0.0;
                act[k] = 0;
            }
            changed = true;
        }
        if (changed) restore_constraints(x, act, A, target, n_liq);
        return changed;
    }

    bool reenter(EV& x, int n_liq, Mask& act, const MatX& A) {
        std::vector<int> absent;
        for (int k = 0; k < n_liq * N; ++k)
            if (!act[k] && !lm.free[k % N] && k % N != 0) absent.push_back(k);
        if (absent.empty()) return false;
        std::vector<Vec> lnas;
        std::vector<Liq> liqs;
        for (int a = 0; a < n_liq; ++a) {
            const Vec p = seg(x, a, N);
            lnas.push_back(lm.ln_a(p, pe.T_));
            liqs.push_back({p, lnas.back()});
        }
        Vec lam, psi;
        if (N > nn) ion_gauge_fit(liqs, lam, psi);
        const EV target = A * x;
        bool changed = false;
        for (int k : absent) {
            const int a = k / N, i = k % N;
            double mu_i;
            if (i < nn) {
                Vec vals;
                for (int b = 0; b < n_liq; ++b)
                    if (act[b * N + i] && std::isfinite(lnas[b][i])) vals.push_back(lnas[b][i]);
                if (vals.empty()) continue;
                mu_i = vals[0];
                for (double v : vals) mu_i = py_max(mu_i, v);
            } else {
                mu_i = lam[i - nn] + pe.z_[i] * psi[a];
            }
            Vec n = seg(x, a, N);
            Mask ma(act.begin() + a * N, act.begin() + (a + 1) * N);
            ma[i] = 1;
            Mask mb(N);
            for (int j = 0; j < N; ++j) mb[j] = ma[j] && !lm.free[j];
            const double tot = nsum_mask(n.data(), mb);
            const double delta = 1.0e-12 * tot;
            n[i] = delta;
            double r_i;
            try {
                r_i = lm.ln_a(n, pe.T_)[i] - lm.ln_ideal(n, &ma)[i];
            } catch (const std::exception& e) {
                if (!is_numeric(e)) throw;
                continue;
            }
            if (!std::isfinite(r_i)) continue;
            double n_eq;
            if (i < nn) {
                n_eq = py_exp(py_min(mu_i - r_i, 0.0)) * tot;
            } else {
                double solv = 0.0;
                for (int j = 0; j < nn; ++j) solv += x[a * N + j] * lm.mm[j];
                n_eq = py_exp(py_min(mu_i - r_i, 50.0)) * solv;
            }
            if (n_eq <= 10.0 * opt.trace_tol) continue;
            std::vector<int> holders;
            for (int b = 0; b < n_liq; ++b)
                if (act[b * N + i]) holders.push_back(b * N + i);
            if (holders.empty()) continue;
            const int h = holders[first_max(holders, [&](int kk) { return x[kk]; })];
            const double d = py_min(n_eq, 0.5 * x[h]);
            x[h] -= d;
            x[k] = d;
            act[k] = 1;
            changed = true;
        }
        if (changed) restore_constraints(x, act, A, target, n_liq);
        return changed;
    }

    void reactivate(EV& x, int n_liq, Mask& act, const MatX& A) {
        const double tol = opt.trace_tol;
        const EV target = A * x;
        bool changed = false;
        std::vector<int> ks;
        for (int k = 0; k < n_liq * N; ++k)
            if (!act[k]) ks.push_back(k);
        for (int k : ks) {
            const int i = k % N;
            std::vector<int> holders;
            for (int a = 0; a < n_liq; ++a)
                if (act[a * N + i]) holders.push_back(a * N + i);
            if (holders.empty()) continue;
            const int h = holders[first_max(holders, [&](int kk) { return x[kk]; })];
            const double d = py_min(tol, 0.01 * x[h]);
            if (d <= 0.0) continue;
            x[h] -= d;
            x[k] = d;
            act[k] = 1;
            changed = true;
        }
        if (changed) restore_constraints(x, act, A, target, n_liq);
    }

    // ------------------------------------------------------------------------------------------------- Newton step
    /// d = -Q ((Q^T gr) / (w + shift)) for the symmetrized reduced Hessian; shift as in the Python solvers
    struct Step {
        EV w;
        MatX Q;
        double shift = 0.0;
    };
    static Step eig_step(const MatX& Hr) {
        Step s;
        eigh(0.5 * (Hr + Hr.transpose()), s.w, s.Q);
        if (s.w.size() == 0) throw std::out_of_range("index -1 is out of bounds for axis 0 with size 0");
        const double big = py_max(1.0, std::fabs(s.w[s.w.size() - 1]));
        if (s.w[0] <= 1.0e-12 * big) s.shift = -s.w[0] + 1.0e-8 * big;
        return s;
    }
    static EV eig_dir(const Step& s, const EV& gr, double shift) {
        const EV qg = s.Q.transpose() * gr;
        EV t(qg.size());
        for (Eigen::Index i = 0; i < qg.size(); ++i) t[i] = qg[i] / (s.w[i] + shift);
        return -(s.Q * t);
    }

    MatX liquid_hessian_cached(int a, const EV& x, const Mask& act, const Raw* rv, std::vector<std::optional<std::tuple<Vec, Mask, MatX>>>& hcache, double reuse_tol) {
        const Vec n = seg(x, a, N);
        const Mask ma(act.begin() + a * N, act.begin() + (a + 1) * N);
        if (opt.hess_scheme == "central") return lm.hessian(n, pe.T_, &ma);
        if (use_ad()) return lm.hessian_ad(n, pe.T_, &ma);
        auto& c = hcache[a];
        const double Ssz = nsum_mask(n.data(), ma, true);
        const bool stale = !c || std::get<1>(*c) != ma || max_abs_diff(n, std::get<0>(*c)) > reuse_tol * Ssz;
        if (stale) {
            const MatX R = lm.hessian_excess(n, pe.T_, &ma, rv ? &rv->lna[a] : nullptr);
            c = std::make_tuple(n, ma, R);
        }
        return lm.hessian_split(n, pe.T_, &ma, std::get<2>(*c));
    }

    // ------------------------------------------------------------------------------------------------- barrier
    std::pair<EV, bool> barrier_solve(EV x, int n_liq, double ln_rh, Mask& act, double mu0 = 1.0e-3,
                                      double mu_min = 1.0e-14, int max_newton = 60) {
        const int S_ = S();
        const Eigen::Index nx = x.size();
        const MatX A = build_A(n_liq);
        const Mask fr = free_mask(n_liq);
        MatX Z;
        Mask bnd(nx);
        auto setup = [&]() {
            if (A.size()) {
                const MatX Za = null_space(cols_of(A, act));
                Z = scatter_rows(Za, act);
            } else {
                Z = cols_of(MatX::Identity(nx, nx), act);
            }
            for (Eigen::Index i = 0; i < nx; ++i) bnd[i] = !fr[i] && act[i];
        };
        setup();
        double mu = mu0;
        bool converged = true;
        auto barrier = [&](const EV& xx, const std::optional<Raw>& rv, double mu_, double& phi, EV& g) {
            if (!rv) {
                phi = INF;
                g = EV::Constant(xx.size(), NaN);
                return;
            }
            g = grad(rv->lna, ln_rh, rv->gg);
            Vec lg;
            for (Eigen::Index i = 0; i < xx.size(); ++i) {
                if (!act[i]) g[i] = 0.0;
                if (bnd[i]) {
                    g[i] -= mu_ / xx[i];
                    lg.push_back(std::log(xx[i]));
                }
            }
            phi = rv->F - mu_ * np_sum(lg);
        };
        std::vector<std::optional<std::tuple<Vec, Mask, MatX>>> hcache(n_liq);
        const double reuse_tol = lm.carb ? 0.0 : opt.hess_reuse_tol;
        std::optional<Raw> rv = raw(x, n_liq, ln_rh, act);
        while (true) {
            bool broke = false;
            for (int it = 0; it < max_newton; ++it) {
                check_interrupt();
                double phi0;
                EV gvec;
                barrier(x, rv, mu, phi0, gvec);
                MatX H = MatX::Zero(nx, nx);
                for (int a = 0; a < n_liq; ++a)
                    H.block(a * N, a * N, N, N) = liquid_hessian_cached(a, x, act, rv ? &*rv : nullptr, hcache, reuse_tol);
                const int o = n_liq * N + S_;
                if (rv)
                    H.block(o, o, nx - o, nx - o) += rv->Hg;
                else if (nx - o > 0)
                    throw std::invalid_argument("operands could not be broadcast together");
                for (Eigen::Index i = 0; i < nx; ++i)
                    if (bnd[i]) H(i, i) += mu / (x[i] * x[i]);
                const MatX Hr = Z.transpose() * H * Z;
                const EV gr = Z.transpose() * gvec;
                const Step st = eig_step(Hr);
                const EV d = eig_dir(st, gr, st.shift);
                const EV dx = Z * d;
                const double dec = -gr.dot(d);
                const double r0 = gr.norm();
                double rel = 0.0;
                {
                    Vec rr;
                    for (Eigen::Index i = 0; i < nx; ++i)
                        if (bnd[i]) rr.push_back(std::fabs(dx[i]) / x[i]);
                    if (!rr.empty()) rel = np_max(rr);
                }
                if (dec < 1.0e-14 + 1.0e-10 * mu * static_cast<double>(nx) && rel < 1.0e-8) {
                    broke = true;
                    break;
                }
                double amax = 1.0;
                {
                    Vec rr;
                    for (Eigen::Index i = 0; i < nx; ++i)
                        if (dx[i] < 0 && bnd[i]) rr.push_back(-x[i] / dx[i]);
                    if (!rr.empty()) amax = py_min(1.0, 0.995 * np_min(rr));
                }
                double step = amax;
                bool ok = false;
                EV xt;
                std::optional<Raw> rvt;
                for (int ls = 0; ls < 40; ++ls) {
                    xt = x + step * dx;
                    bool pos_ok = true;
                    for (Eigen::Index i = 0; i < nx; ++i)
                        if (bnd[i] && !(xt[i] > 0)) pos_ok = false;
                    if (pos_ok) {
                        rvt = raw(xt, n_liq, ln_rh, act);
                        double phit;
                        EV gt;
                        barrier(xt, rvt, mu, phit, gt);
                        if (std::isfinite(phit) && all_finite(gt) &&
                            (phit <= phi0 - 1.0e-4 * step * dec ||
                             (Z.transpose() * gt).norm() <= (1.0 - 1.0e-4 * step) * r0)) {
                            ok = true;
                            break;
                        }
                    }
                    step *= 0.5;
                }
                if (!ok) {
                    if (dec < 1.0e-14) {
                        broke = true;
                        break;
                    }
                    converged = false;
                    ++ls_failures;
                    broke = true;
                    break;
                }
                x = xt;
                rv = rvt;
            }
            if (!broke) converged = false;
            if (n_liq > 1 && truncate(x, n_liq, act, A)) {
                setup();
                rv = raw(x, n_liq, ln_rh, act);
                converged = true;
                continue;
            }
            if (mu <= mu_min) break;
            mu = py_max(mu * 0.1, mu_min);
        }
        return {x, converged};
    }

    // ------------------------------------------------------------------------------------------------- Newton
    bool molten(const EV& x, int n_liq) const {
        for (int a = 0; a < n_liq; ++a) {
            Vec L(N);
            for (int i = 0; i < N; ++i) {
                const double v = x[a * N + i];
                L[i] = std::isnan(v) ? v : py_max(v, 0.0);
            }
            const double tot = np_sum(L);
            const double ions = pairwise_sum(L.data() + nn, N - nn);
            if (tot > 0 && L[0] < opt.tpd_min_water * tot && ions > 1e-3 * tot) return true;
        }
        return false;
    }

    std::pair<double, int> supersaturated(const std::optional<Raw>& rv, int o_s, const Mask& act,
                                          const std::set<int>& refused, double ln_rh) const {
        std::pair<double, int> best{-INF, -1};
        if (!rv) return best;
        for (int j = 0; j < S(); ++j) {
            const int k = o_s + j;
            if (act[k] || refused.count(k)) continue;
            double si = -INF;
            bool first = true;
            for (const auto& la : rv->lna) {
                const double v = si_one(la, ln_rh, solids_now[j]);
                if (std::isfinite(v)) {
                    si = first ? v : py_max(si, v);
                    first = false;
                }
            }
            if (si > best.first) best = {si, k};
        }
        return best;
    }

    std::pair<EV, bool> newton_solve(EV x, int n_liq, double ln_rh, Mask& act, int max_newton = 60) {
        const int S_ = S();
        const Eigen::Index nx = x.size();
        const MatX A = build_A(n_liq);
        const Mask fr = free_mask(n_liq);
        const int o_s = n_liq * N;
        Mask is_solid(nx, 0);
        for (int j = 0; j < S_; ++j) is_solid[o_s + j] = 1;
        bool converged = true;
        MatX Z;
        Mask pos(nx), sol(nx);
        auto setup = [&]() {
            if (A.size()) {
                const MatX Za = null_space(cols_of(A, act));
                Z = scatter_rows(Za, act);
            } else {
                Z = cols_of(MatX::Identity(nx, nx), act);
            }
            for (Eigen::Index i = 0; i < nx; ++i) {
                pos[i] = !fr[i] && act[i] && !is_solid[i];
                sol[i] = act[i] && is_solid[i];
            }
        };
        auto merit = [&](const EV& xx, const std::optional<Raw>& rv, double mu_, double& F, EV& g) {
            if (!rv) {
                F = INF;
                g = EV::Constant(xx.size(), NaN);
                return;
            }
            F = rv->F;
            g = grad(rv->lna, ln_rh, rv->gg);
            for (Eigen::Index i = 0; i < xx.size(); ++i)
                if (!act[i]) g[i] = 0.0;
            if (mu_ > 0) {
                Vec lg;
                for (Eigen::Index i = 0; i < xx.size(); ++i)
                    if (pos[i]) {
                        g[i] -= mu_ / xx[i];
                        lg.push_back(std::log(xx[i]));
                    }
                F = F - mu_ * np_sum(lg);
            }
        };
        std::vector<std::optional<std::tuple<Vec, Mask, MatX>>> hcache(n_liq);
        const double reuse_tol = lm.carb ? 0.0 : opt.hess_reuse_tol;
        std::set<int> refused;
        setup();
        std::optional<Raw> rv = raw(x, n_liq, ln_rh, act);
        double mu = opt.newton_mu0;
        int changes = 0, reentries = 0;
        double dec_prev = INF;
        while (true) {
            bool broke = false;
            for (int it = 0; it < max_newton; ++it) {
                check_interrupt();
                double F0;
                EV gvec;
                merit(x, rv, mu, F0, gvec);
                MatX H = MatX::Zero(nx, nx);
                for (int a = 0; a < n_liq; ++a)
                    H.block(a * N, a * N, N, N) = liquid_hessian_cached(a, x, act, rv ? &*rv : nullptr, hcache, reuse_tol);
                const int og = o_s + S_;
                if (rv)
                    H.block(og, og, nx - og, nx - og) += rv->Hg;
                else if (nx - og > 0)
                    throw std::invalid_argument("operands could not be broadcast together");
                if (mu > 0)
                    for (Eigen::Index i = 0; i < nx; ++i)
                        if (pos[i]) H(i, i) += mu / (x[i] * x[i]);
                const MatX Hr = Z.transpose() * H * Z;
                const EV gr = Z.transpose() * gvec;
                if (Hr.size() == 0 || !Hr.allFinite()) {
                    broke = true;
                    break;
                }
                const Step st = eig_step(Hr);
                const EV d = eig_dir(st, gr, st.shift);
                const EV dx = Z * d;
                const double dec = -gr.dot(d);
                const double r0 = gr.norm();
                double rel = 0.0;
                {
                    Vec rr;
                    for (Eigen::Index i = 0; i < nx; ++i)
                        if (pos[i]) rr.push_back(std::fabs(dx[i]) / x[i]);
                    if (!rr.empty()) rel = np_max(rr);
                }
                if (dec < 1.0e-14 + 1.0e-10 * mu * static_cast<double>(nx) && rel < 1.0e-8) {
                    broke = true;
                    break;
                }
                if (dec > 0.9 * dec_prev) std::fill(hcache.begin(), hcache.end(), std::nullopt);
                dec_prev = dec;
                double amax = 1.0;
                int hit = -1;
                {
                    Vec rr;
                    for (Eigen::Index i = 0; i < nx; ++i)
                        if (dx[i] < 0 && pos[i]) rr.push_back(-x[i] / dx[i]);
                    if (!rr.empty()) amax = py_min(amax, 0.995 * np_min(rr));
                    Vec ratios;
                    std::vector<int> idx;
                    for (Eigen::Index i = 0; i < nx; ++i)
                        if (dx[i] < 0 && sol[i]) {
                            ratios.push_back(-x[i] / dx[i]);
                            idx.push_back(static_cast<int>(i));
                        }
                    if (!ratios.empty()) {
                        const int j = np_argmin(ratios);
                        if (ratios[j] < amax) {
                            amax = ratios[j];
                            hit = idx[j];
                        }
                    }
                }
                if (hit >= 0 && amax <= 1.0e-14) {
                    if (x[hit] == 0.0) refused.insert(hit);
                    act[hit] = 0;
                    x[hit] = 0.0;
                    ++changes;
                    setup();
                    continue;
                }
                double step = amax;
                bool ok = false;
                EV xt;
                std::optional<Raw> rvt;
                for (int ls = 0; ls < 40; ++ls) {
                    xt = x + step * dx;
                    if (hit >= 0 && step == amax) xt[hit] = 0.0;
                    bool feas = true;
                    for (Eigen::Index i = 0; i < nx; ++i) {
                        if (pos[i] && !(xt[i] > 0)) feas = false;
                        if (sol[i] && !(xt[i] >= 0)) feas = false;
                    }
                    if (feas) {
                        rvt = raw(xt, n_liq, ln_rh, act);
                        double Ft;
                        EV gt;
                        merit(xt, rvt, mu, Ft, gt);
                        if (std::isfinite(Ft) && all_finite(gt) &&
                            (Ft <= F0 - 1.0e-4 * step * dec ||
                             (Z.transpose() * gt).norm() <= (1.0 - 1.0e-4 * step) * r0)) {
                            ok = true;
                            break;
                        }
                    }
                    step *= 0.5;
                }
                if (!ok) {
                    if (dec < 1.0e-14) {
                        broke = true;
                        break;
                    }
                    converged = false;
                    ++ls_failures;
                    broke = true;
                    break;
                }
                x = xt;
                rv = rvt;
                if (hit >= 0 && step == amax) {
                    act[hit] = 0;
                    x[hit] = 0.0;
                    ++changes;
                    setup();
                }
                for (int a = 0; a < n_liq; ++a) {
                    Vec t;
                    for (int i = 0; i < N; ++i)
                        if (pos[a * N + i]) t.push_back(x[a * N + i]);
                    if (np_sum(t) < 1.0e-10) return {x, converged};
                }
                const bool tr = n_liq > 1 && truncate(x, n_liq, act, A);
                const bool va = vanish(x, n_liq, act, A);
                if (tr | va) {
                    setup();
                    rv = raw(x, n_liq, ln_rh, act);
                }
            }
            if (!broke) converged = false;
            if (mu <= opt.newton_mu_min && n_liq > 1 && reentries < 3 && reenter(x, n_liq, act, A)) {
                ++reentries;
                setup();
                rv = raw(x, n_liq, ln_rh, act);
                converged = true;
                continue;
            }
            const auto [si, k] = supersaturated(rv, o_s, act, refused, ln_rh);
            if (k >= 0 && si > opt.si_tol && changes < 4 * S_ + 10) {
                act[k] = 1;
                x[k] = 0.0;
                ++changes;
                setup();
                converged = true;
                continue;
            }
            if (molten(x, n_liq)) return {x, false};
            double small = 1.0;
            {
                Vec t;
                for (Eigen::Index i = 0; i < nx; ++i)
                    if (pos[i]) t.push_back(x[i]);
                if (!t.empty()) small = np_min(t);
            }
            if (mu <= opt.newton_mu_min && mu <= 1.0e-10 * small) break;
            // max(mu * factor, min(newton_mu_min, 1e-10 * small), 1e-300)
            double m = mu * opt.newton_mu_factor;
            const double m2 = py_min(opt.newton_mu_min, 1.0e-10 * small);
            if (m2 > m) m = m2;
            if (1.0e-300 > m) m = 1.0e-300;
            mu = m;
        }
        return {x, converged};
    }

    // ------------------------------------------------------------------------------------------------- rand
    std::pair<EV, bool> rand_solve(EV x, int n_liq, double ln_rh, Mask& act, int max_newton = 100) {
        const int S_ = S();
        const Eigen::Index nx = x.size();
        const MatX A = build_A(n_liq);
        const int nl = n_liq * N;
        const int o_s = nl, og = nl + S_;
        const int K_ = static_cast<int>(nx) - og;
        {
            bool need = false;
            for (int i = 0; i < nl; ++i) need = need || !act[i] || x[i] <= 0.0;
            if (need) {
                for (int i = 0; i < nl; ++i) act[i] = act[i] && x[i] > 0.0;
                reactivate(x, n_liq, act, A);
                for (int i = 0; i < nl; ++i) {
                    act[i] = 1;
                    x[i] = std::isnan(x[i]) ? x[i] : py_max(x[i], 1.0e-300);
                }
            }
        }
        Mask is_log(nx, 0), is_solid(nx, 0);
        for (int i = 0; i < nl; ++i) is_log[i] = 1;
        if (gas_mode == 2)
            for (Eigen::Index i = og; i < nx; ++i) is_log[i] = 1;
        for (int i = o_s; i < og; ++i) is_solid[i] = 1;
        EV target = A * x;
        bool anyz = false;
        for (double v : pe.z_) anyz = anyz || v != 0.0;
        if (A.size() && anyz)
            for (Eigen::Index r = Nc - 1; r < target.size(); ++r) target[r] = 0.0;
        Mask corr(nx);
        for (Eigen::Index i = 0; i < nx; ++i) corr[i] = is_log[i] || (!is_solid[i] && !is_log[i] && i >= og);
        bool converged = true;

        auto restore = [&](EV xx) -> std::optional<EV> {
            if (!A.size()) return xx;
            const MatX Ac = cols_of(A, corr);
            const double tmx = np_max(EV(target.cwiseAbs()));
            for (int it = 0; it < 30; ++it) {
                const EV r = A * xx - target;
                if (np_max(r.cwiseAbs()) <= 1.0e-15 * py_max(1.0, tmx)) return xx;
                EV w(Ac.cols());
                std::vector<Eigen::Index> ci;
                for (Eigen::Index i = 0; i < nx; ++i)
                    if (corr[i]) ci.push_back(i);
                for (size_t j = 0; j < ci.size(); ++j) w[j] = is_log[ci[j]] ? xx[ci[j]] : 1.0;
                const MatX J = (Ac * w.asDiagonal()) * Ac.transpose();
                EV y;
                try {
                    y = lu_solve_ev(J, r);
                } catch (const LinAlgError&) {
                    y = lstsq(J, r);
                }
                const EV e = Ac.transpose() * y;
                for (size_t j = 0; j < ci.size(); ++j) {
                    const Eigen::Index i = ci[j];
                    if (is_log[i]) {
                        double ee = -e[j];
                        if (!std::isnan(ee)) ee = std::min(std::max(ee, -50.0), 50.0);
                        xx[i] = xx[i] * std::exp(ee);
                    } else {
                        xx[i] = xx[i] - e[j];
                    }
                }
            }
            return std::nullopt;
        };
        const Vec& mm = lm.mm;
        auto in_range = [&](const EV& xx) {
            for (int a = 0; a < n_liq; ++a) {
                const double ions = pairwise_sum(xx.data() + a * N + nn, N - nn);
                double solv = 0.0;
                for (int j = 0; j < nn; ++j) solv += xx[a * N + j] * mm[j];
                if (ions > 1.0e4 * solv) return false;
            }
            return true;
        };
        auto gradf = [&](const Raw& r) {
            EV g = grad(r.lna, ln_rh, r.gg);
            for (Eigen::Index i = 0; i < nx; ++i)
                if (!act[i]) g[i] = 0.0;
            return g;
        };
        std::vector<std::optional<std::pair<Vec, MatX>>> hcache(n_liq);
        auto liquid_hessian = [&](int a, const Raw& r) -> MatX {
            const Vec n = seg(x, a, N);
            if (opt.hess_scheme == "central") return lm.hessian(n, pe.T_, nullptr);
            if (use_ad()) return lm.hessian_ad(n, pe.T_, nullptr);
            auto& c = hcache[a];
            if (!c || max_abs_diff(n, c->first) > opt.hess_reuse_tol * np_sum(n))
                c = std::make_pair(n, lm.hessian_excess(n, pe.T_, nullptr, &r.lna[a]));
            return lm.ideal_jacobian(n, nullptr) + c->second;
        };
        std::set<int> refused;
        auto setup = [&]() {
            MatX As = cols_of(A, act);
            int j = 0;
            for (Eigen::Index i = 0; i < nx; ++i)
                if (act[i]) {
                    if (is_log[i]) As.col(j) *= std::sqrt(std::fabs(x[i]));
                    ++j;
                }
            MatX Za;
            if (As.size())
                Za = null_space(As);
            else
                Za = MatX::Identity(j, j);
            return scatter_rows(Za, act);
        };

        std::optional<Raw> rv = raw(x, n_liq, ln_rh, act);
        if (!rv) return {x, false};
        int changes = 0;
        double dec_prev = INF;
        int shrt = 0;
        const ExplicitLiquid* el = dynamic_cast<const ExplicitLiquid*>(&lm);
        const bool grad_ok = el && el->carbonate;
        while (true) {
            bool broke = false;
            for (int it = 0; it < max_newton; ++it) {
                check_interrupt();
                const double F0 = rv->F;
                const EV g = gradf(*rv);
                EV s(nx);
                for (Eigen::Index i = 0; i < nx; ++i) s[i] = is_log[i] ? std::sqrt(std::fabs(x[i])) : 1.0;
                MatX H = MatX::Zero(nx, nx);
                for (int a = 0; a < n_liq; ++a) H.block(a * N, a * N, N, N) = liquid_hessian(a, *rv);
                if (K_) H.block(og, og, K_, K_) += rv->Hg;
                const MatX Hs = s.asDiagonal() * H * s.asDiagonal();
                const EV gs = g.cwiseProduct(s);
                const MatX Z = setup();
                const MatX Hr = Z.transpose() * Hs * Z;
                const EV gr = Z.transpose() * gs;
                if (Hr.size() == 0 || !Hr.allFinite()) {
                    broke = true;
                    break;
                }
                const Step st = eig_step(Hr);
                EV d;
                if (st.shift == 0.0) {
                    try {
                        d = Z * lu_solve_ev(Hr, -gr);
                    } catch (const LinAlgError&) {
                        d = Z * eig_dir(st, gr, 0.0);
                    }
                } else {
                    d = Z * eig_dir(st, gr, st.shift);
                }
                const double dec = -gr.dot(Z.transpose() * d);
                const double r0 = gr.norm();
                d = s.cwiseProduct(d);
                double dmax = 0.0;
                {
                    Vec rr;
                    for (Eigen::Index i = 0; i < nx; ++i)
                        if (is_log[i] && act[i]) rr.push_back(std::fabs(d[i]) / x[i]);
                    if (!rr.empty()) dmax = np_max(rr);
                }
                if (dec < 1.0e-15 && (dmax < 1.0e-8 || dec < 1.0e-24)) {
                    broke = true;
                    break;
                }
                if (dec > 0.9 * dec_prev) std::fill(hcache.begin(), hcache.end(), std::nullopt);
                dec_prev = dec;
                double amax = 1.0;
                int hit = -1;
                Mask sol(nx);
                for (Eigen::Index i = 0; i < nx; ++i) sol[i] = act[i] && is_solid[i];
                {
                    Vec ratios;
                    std::vector<int> idx;
                    for (Eigen::Index i = 0; i < nx; ++i)
                        if (d[i] < 0 && sol[i]) {
                            ratios.push_back(-x[i] / d[i]);
                            idx.push_back(static_cast<int>(i));
                        }
                    if (!ratios.empty()) {
                        const int j = np_argmin(ratios);
                        if (ratios[j] < amax) {
                            amax = ratios[j];
                            hit = idx[j];
                        }
                    }
                }
                if (hit >= 0 && amax <= 1.0e-14) {
                    if (x[hit] == 0.0) refused.insert(hit);
                    act[hit] = 0;
                    x[hit] = 0.0;
                    ++changes;
                    continue;
                }
                double step = amax;
                bool ok = false;
                EV xt;
                std::optional<Raw> rvt;
                for (int ls = 0; ls < 40; ++ls) {
                    xt = x;
                    for (Eigen::Index i = 0; i < nx; ++i) {
                        if (is_log[i]) {
                            const double dl = step * d[i], xl = x[i];
                            if (dl >= 0.0) {
                                xt[i] = xl + dl;
                            } else {
                                const double r = dl / xl;
                                xt[i] = xl * std::exp(std::isnan(r) ? r : py_max(r, -7.0));
                            }
                        } else {
                            xt[i] = x[i] + step * d[i];
                        }
                    }
                    if (hit >= 0 && step == amax) xt[hit] = 0.0;
                    for (Eigen::Index i = 0; i < nx; ++i)
                        if (sol[i] && !std::isnan(xt[i])) xt[i] = py_max(xt[i], 0.0);
                    std::optional<EV> xr = restore(xt);
                    if (xr) {
                        xt = *xr;
                        bool posok = true;
                        for (Eigen::Index i = 0; i < nx; ++i)
                            if (is_log[i] && !(xt[i] > 0.0)) posok = false;
                        if (posok && in_range(xt)) {
                            rvt = raw(xt, n_liq, ln_rh, act);
                            if (rvt && std::isfinite(rvt->F)) {
                                const EV gt = gradf(*rvt);
                                if (all_finite(gt)) {
                                    EV stt(nx);
                                    for (Eigen::Index i = 0; i < nx; ++i)
                                        stt[i] = is_log[i] ? std::sqrt(std::fabs(xt[i])) : 1.0;
                                    MatX At = cols_of(A, act);
                                    EV Pt(At.cols());
                                    int j = 0;
                                    for (Eigen::Index i = 0; i < nx; ++i)
                                        if (act[i]) {
                                            At.col(j) *= stt[i];
                                            Pt[j] = gt[i] * stt[i];
                                            ++j;
                                        }
                                    if (At.size()) Pt = Pt - At.transpose() * lstsq(At.transpose(), Pt);
                                    if (rvt->F <= F0 - 1.0e-4 * step * dec ||
                                        ((dec < 1.0e-10 || grad_ok) && Pt.norm() <= (1.0 - 1.0e-4 * step) * r0)) {
                                        ok = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    step *= 0.5;
                }
                if (!ok) {
                    if (dec < 1.0e-14) {
                        broke = true;
                        break;
                    }
                    converged = false;
                    ++ls_failures;
                    broke = true;
                    break;
                }
                x = xt;
                rv = rvt;
                if (hit >= 0 && step == amax) {
                    act[hit] = 0;
                    x[hit] = 0.0;
                    ++changes;
                }
                shrt = step < 1.0e-2 ? shrt + 1 : 0;
                if (shrt >= 3 && n_liq > 1) {
                    Vec sizes(n_liq);
                    for (int a = 0; a < n_liq; ++a) sizes[a] = pairwise_sum(x.data() + a * N, N);
                    const int a = np_argmin(sizes);
                    double ssum = 0.0;
                    for (double v : sizes) ssum += v;
                    if (sizes[a] < 1.0e-3 * ssum) {
                        Vec xa(N);
                        for (int i = 0; i < N; ++i) xa[i] = x[a * N + i] / sizes[a];
                        std::vector<int> others;
                        for (int k = 0; k < n_liq; ++k)
                            if (k != a) others.push_back(k);
                        const int b = others[first_min(others, [&](int k) {
                            Vec t(N);
                            for (int i = 0; i < N; ++i) t[i] = x[k * N + i] / sizes[k];
                            return max_abs_diff(t, xa);
                        })];
                        for (int i = 0; i < N; ++i) {
                            x[b * N + i] += x[a * N + i];
                            x[a * N + i] = 0.0;
                        }
                        return {x, converged};
                    }
                }
                for (int a = 0; a < n_liq; ++a)
                    if (pairwise_sum(x.data() + a * N, N) < 1.0e-10) return {x, converged};
                if (opt.rand_stall_iterations && shrt >= opt.rand_stall_iterations) return {x, false};
            }
            if (!broke) converged = false;
            const auto [si, k] = supersaturated(rv, o_s, act, refused, ln_rh);
            if (k >= 0 && si > opt.si_tol && changes < 4 * S_ + 10) {
                act[k] = 1;
                x[k] = 0.0;
                ++changes;
                converged = true;
                continue;
            }
            break;
        }
        return {x, converged};
    }

    std::pair<EV, bool> inner(int which, EV x, int n_liq, double ln_rh, Mask& act) {
        if (which == 0) return barrier_solve(std::move(x), n_liq, ln_rh, act);
        if (which == 1) return newton_solve(std::move(x), n_liq, ln_rh, act);
        return rand_solve(std::move(x), n_liq, ln_rh, act);
    }

    // ------------------------------------------------------------------------------------------------- water
    LiquidBase& component_model() const {
        if (pe.speciation_ == "explicit") return *static_cast<ExplicitLiquid&>(lm).internal;
        return lm;
    }

    double water_guess(const Vec& n, double rh) const {
        const double dry = pairwise_sum(n.data() + 1, n.size() - 1);
        double lo = py_log(1e-6 * dry), hi = py_log(1e4 * dry);
        LiquidBase& lmc = component_model();
        const double lrh = py_log(rh);
        auto f = [&](double lw) {
            Vec m = n;
            m[0] = py_exp(lw);
            return lmc.ln_a(m, pe.T_)[0] - lrh;
        };
        try {
            const double flo = f(lo), fhi = f(hi);
            if (flo > 0 || fhi < 0) return dry * rh / (1 - rh);
            for (int it = 0; it < 60; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (f(mid) > 0)
                    hi = mid;
                else
                    lo = mid;
            }
            return py_exp(0.5 * (lo + hi));
        } catch (const std::exception& e) {
            if (!is_numeric(e)) throw;
            return dry * rh / (1 - rh);
        }
    }

    double water_guess_species(const Vec& n, double rh) const {
        const double lw0 = py_log(py_max(n[0], 1e-300));
        auto f = [&](double lw) {
            Vec m = n;
            m[0] = py_exp(lw);
            return lm.ln_a(m, pe.T_)[0] - py_log(rh);
        };
        try {
            double lo = lw0 - 5.0, hi = lw0 + 5.0;
            const double flo = f(lo), fhi = f(hi);
            if (flo > 0 || fhi < 0) return n[0];
            for (int it = 0; it < 30; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (f(mid) > 0)
                    hi = mid;
                else
                    lo = mid;
            }
            return py_exp(0.5 * (lo + hi));
        } catch (const std::exception& e) {
            if (!is_numeric(e)) throw;
            return n[0];
        }
    }

    // ------------------------------------------------------------------------------------------------- TPD
    double tpd_of(const Vec& w, const Vec& la, const Vec& mu_eq) const {
        double s = 0.0;
        for (int i = 0; i < N; ++i) s += w[i] * (la[i] - mu_eq[i]);
        return s;
    }
    static double min_dist(const Vec& w, const std::vector<Vec>& refs) {
        double m = max_abs_diff(w, refs[0]);
        for (size_t r = 1; r < refs.size(); ++r) m = py_min(m, max_abs_diff(w, refs[r]));
        return m;
    }

    std::pair<Vec, double> tpd_minimize(const Vec& mu_eq, Vec w0, const std::vector<Vec>* refs,
                                        const std::vector<Vec>* known) {
        if (opt.tpd_method == "ss" && !lm.carb) {
            Vec w;
            double t;
            bool ok;
            tpd_ss(mu_eq, w0, refs, w, t, ok);
            if (ok) return {w, t};
            w0 = w;
        }
        return tpd_newton(mu_eq, w0, refs, known);
    }

    void tpd_ss(const Vec& mu_eq, const Vec& w0, const std::vector<Vec>* refs, Vec& w_out, double& t_out, bool& ok_out,
                int max_iter = 100, double tol = 1.0e-10) {
        const Vec& z = pe.z_;
        const Vec& mm = lm.mm;
        const int nions = N - nn;
        Vec w = w0;
        {
            const double s = np_sum(w);
            for (double& v : w) v /= s;
        }
        Vec la = lm.ln_a(w, pe.T_);
        double best_t = tpd_of(w, la, mu_eq);
        Vec best_w = w;
        bool have_lnW_old = false;
        Vec lnW_old;
        bool ok = false;
        bool have_r_used = false;
        Vec r_used;
        double beta = 1.0, step_old = INF;
        for (int it = 0; it < max_iter; ++it) {
            const Vec li = lm.ln_ideal(w);
            Vec r(N);
            for (int i = 0; i < N; ++i) {
                const double rn = la[i] - li[i];
                r[i] = have_r_used ? r_used[i] + beta * (rn - r_used[i]) : rn;
            }
            r_used = r;
            have_r_used = true;
            Vec W(N);
            for (int i = 0; i < nn; ++i) {
                double v = mu_eq[i] - r[i];
                if (!std::isnan(v)) v = std::min(std::max(v, -700.0), 700.0);
                W[i] = std::exp(v);
            }
            const double Tn = pairwise_sum(W.data(), nn);
            double T;
            if (nions) {
                double M = 0.0;
                for (int i = 0; i < nn; ++i) M += W[i] * mm[i];
                const double lM = py_log(M);
                Vec le(nions), zi(nions);
                for (int k = 0; k < nions; ++k) {
                    le[k] = lM + mu_eq[nn + k] - r[nn + k];
                    zi[k] = z[nn + k];
                }
                auto g = [&](double psi) {
                    Vec lc, la_;
                    for (int k = 0; k < nions; ++k) {
                        if (zi[k] > 0) lc.push_back(le[k] + zi[k] * psi + std::log(zi[k]));
                        if (zi[k] < 0) la_.push_back(le[k] + zi[k] * psi + std::log(-zi[k]));
                    }
                    if (lc.empty() || la_.empty())
                        throw std::invalid_argument("zero-size array to reduction operation maximum");
                    const double mc = np_max(lc), ma = np_max(la_);
                    Vec ec(lc.size()), ea(la_.size());
                    for (size_t k = 0; k < lc.size(); ++k) ec[k] = std::exp(lc[k] - mc);
                    for (size_t k = 0; k < la_.size(); ++k) ea[k] = std::exp(la_[k] - ma);
                    return (mc + py_log(np_sum(ec))) - (ma + py_log(np_sum(ea)));
                };
                double lo = -5.0, hi = 5.0;
                double g_lo = g(lo), g_hi = g(hi);
                for (int i = 0; i < 80; ++i) {
                    if (!(std::isfinite(g_lo) && g_lo > 0)) break;
                    lo -= 10.0;
                    g_lo = g(lo);
                }
                for (int i = 0; i < 80; ++i) {
                    if (!(std::isfinite(g_hi) && g_hi < 0)) break;
                    hi += 10.0;
                    g_hi = g(hi);
                }
                if (!(std::isfinite(g_lo) && std::isfinite(g_hi) && g_lo <= 0.0 && 0.0 <= g_hi)) {
                    w_out = best_w;
                    t_out = best_t;
                    ok_out = false;
                    return;
                }
                const double psi = py_brentq(g, lo, hi, 1e-14, 8.881784197001252e-16);
                for (int k = 0; k < nions; ++k) le[k] = le[k] + zi[k] * psi;
                const double cmax = np_max(le);
                if (cmax > 700.0) {
                    w_out = best_w;
                    t_out = best_t;
                    ok_out = false;
                    return;
                }
                Vec ex(nions);
                for (int k = 0; k < nions; ++k) ex[k] = std::exp(le[k] - cmax);
                const double E = py_exp(cmax) * np_sum(ex);
                T = 0.5 * (Tn + std::sqrt(Tn * Tn + 4.0 * E));
                for (int k = 0; k < nions; ++k) W[nn + k] = std::exp(le[k]) / T;
            } else {
                T = Tn;
            }
            (void)T;
            Vec lnW(N);
            for (int i = 0; i < N; ++i) lnW[i] = std::log(W[i]);
            const double Ws = np_sum(W);
            for (int i = 0; i < N; ++i) w[i] = W[i] / Ws;
            la = lm.ln_a(w, pe.T_);
            if (!all_finite(la)) {
                w_out = w;
                t_out = NaN;
                ok_out = false;
                return;
            }
            const double t_now = tpd_of(w, la, mu_eq);
            if (t_now > best_t + py_max(1.0e-8, 1.0e-3 * std::fabs(best_t))) {
                w_out = best_w;
                t_out = best_t;
                ok_out = false;
                return;
            }
            if (t_now < best_t) {
                best_t = t_now;
                best_w = w;
            }
            if (refs && t_now > -opt.tol_tpd && min_dist(w, *refs) < 1.0e-3) {
                w_out = w;
                t_out = t_now;
                ok_out = true;
                return;
            }
            if (have_lnW_old) {
                const double step = max_abs_diff(lnW, lnW_old);
                if (step >= step_old)
                    beta = py_max(0.5 * beta, 0.05);
                else if (step < 0.5 * step_old)
                    beta = py_min(1.0, 1.5 * beta);
                step_old = step;
                if (step < tol) {
                    ok = true;
                    break;
                }
                if (t_now < -1.0e-2 && (step < 1.0e-4 || it >= 60)) {
                    ok = true;
                    break;
                }
            }
            lnW_old = lnW;
            have_lnW_old = true;
        }
        w_out = w;
        t_out = tpd_of(w, la, mu_eq);
        ok_out = ok;
    }

    std::pair<Vec, double> tpd_newton(const Vec& mu_eq, const Vec& w0, const std::vector<Vec>* refs,
                                      const std::vector<Vec>* known) {
        Mask bnd(N);
        for (int i = 0; i < N; ++i) bnd[i] = !lm.free[i];
        bool anyz = false;
        for (double v : pe.z_) anyz = anyz || v != 0.0;
        MatX A(anyz ? 2 : 1, N);
        for (int i = 0; i < N; ++i) {
            A(0, i) = bnd[i] ? 1.0 : 0.0;
            if (anyz) A(1, i) = pe.z_[i];
        }
        const MatX Z = null_space(A);
        Vec w = w0;
        {
            const double s = nsum_mask(w0.data(), bnd);
            for (double& v : w) v /= s;
        }
        Vec la = lm.ln_a(w, pe.T_);
        std::optional<std::pair<Vec, MatX>> cache;
        double mu = 1.0e-4;
        for (int outer = 0; outer < 9; ++outer) {
            for (int it = 0; it < 40; ++it) {
                check_interrupt();
                const double f = tpd_of(w, la, mu_eq);
                EV g(N);
                for (int i = 0; i < N; ++i) {
                    g[i] = la[i] - mu_eq[i];
                    if (bnd[i]) g[i] -= mu / w[i];
                }
                MatX H;
                if (opt.hess_scheme == "central") {
                    H = lm.hessian(w, pe.T_, nullptr);
                } else if (use_ad()) {
                    Mask nz(N);
                    for (int i = 0; i < N; ++i) nz[i] = w[i] != 0.0;
                    H = lm.hessian_ad(w, pe.T_, &nz);
                } else {
                    const double tol_ = lm.carb ? 0.0 : opt.tpd_hess_reuse_tol;
                    Vec aw(N);
                    for (int i = 0; i < N; ++i) aw[i] = std::fabs(w[i]);
                    if (!cache || max_abs_diff(w, cache->first) > tol_ * np_sum(aw))
                        cache = std::make_pair(w, lm.hessian_excess(w, pe.T_, nullptr, &la));
                    H = lm.hessian_split(w, pe.T_, nullptr, cache->second);
                }
                for (int i = 0; i < N; ++i)
                    if (bnd[i]) H(i, i) += mu / (w[i] * w[i]);
                const MatX Hr = Z.transpose() * H * Z;
                const EV gr = Z.transpose() * g;
                Step st;
                eigh(0.5 * (Hr + Hr.transpose()), st.w, st.Q);
                if (st.w.size() == 0) throw std::out_of_range("index 0 is out of bounds for axis 0 with size 0");
                double big = 1.0;
                {
                    const double m = np_max(st.w.cwiseAbs());
                    big = py_max(1.0, m);
                }
                const double shift = st.w[0] <= 1e-12 * big ? -st.w[0] + 1e-8 * big : 0.0;
                const EV d = Z * eig_dir(st, gr, shift);
                const double dec = -gr.dot(Z.transpose() * d);
                if (dec < 1e-14) break;
                double amax = 1.0;
                {
                    Vec rr;
                    for (int i = 0; i < N; ++i)
                        if (d[i] < 0 && bnd[i]) rr.push_back(-w[i] / d[i]);
                    if (!rr.empty()) amax = py_min(1.0, 0.995 * np_min(rr));
                }
                Vec lw;
                for (int i = 0; i < N; ++i)
                    if (bnd[i]) lw.push_back(std::log(w[i]));
                const double phi0 = f - mu * np_sum(lw);
                double step = amax;
                bool ok = false;
                Vec wt(N), lat;
                for (int ls = 0; ls < 40; ++ls) {
                    for (int i = 0; i < N; ++i) wt[i] = w[i] + step * d[i];
                    bool posok = true;
                    for (int i = 0; i < N; ++i)
                        if (bnd[i] && !(wt[i] > 0)) posok = false;
                    if (posok) {
                        lat = lm.ln_a(wt, pe.T_);
                        Vec lwt;
                        for (int i = 0; i < N; ++i)
                            if (bnd[i]) lwt.push_back(std::log(wt[i]));
                        const double phit = tpd_of(wt, lat, mu_eq) - mu * np_sum(lwt);
                        if (std::isfinite(phit) && phit <= phi0 - 1e-4 * step * dec) {
                            ok = true;
                            break;
                        }
                    }
                    step *= 0.5;
                }
                if (!ok) break;
                w = wt;
                la = lat;
                const bool has_refs = refs && !refs->empty(), has_known = known && !known->empty();
                if (has_refs || has_known) {
                    const double t_now = tpd_of(w, la, mu_eq);
                    if (has_refs && t_now > -opt.tol_tpd && min_dist(w, *refs) < 1.0e-3) return {w, t_now};
                    if (has_known && min_dist(w, *known) < 1.0e-3) return {w, t_now};
                }
            }
            mu *= 0.1;
        }
        return {w, tpd_of(w, la, mu_eq)};
    }

    std::vector<Vec> trial_points(const Vec& b, const std::vector<Liq>& liquids) {
        const double eps = 1e-6;
        const Vec zc(pe.z_.begin(), pe.z_.begin() + Nc);
        Vec ion_fr(Nc, 0.0), org_fr(Nc, 0.0);
        {
            Vec t;
            for (int i = nn; i < Nc; ++i) t.push_back(std::fabs(b[i]));
            const double s = np_sum(t);
            if (s > 0)
                for (int i = nn; i < Nc; ++i) ion_fr[i] = std::fabs(b[i]) / s;
        }
        {
            const double s = pairwise_sum(b.data() + 1, nn - 1);
            if (s > 0)
                for (int i = 1; i < nn; ++i) org_fr[i] = b[i] / s;
        }
        std::vector<Vec> comp_trials;
        auto make = [&](double water, const Vec& org, const Vec& ions) {
            Vec w(Nc, eps);
            w[0] = water;
            for (int i = 1; i < nn; ++i) w[i] += org[i];
            for (int i = nn; i < Nc; ++i) w[i] = py_max_np(ions[i], eps * ion_fr[i] + 1e-12);
            return w;
        };
        auto scaled = [&](const Vec& v, double f) {
            Vec o(v.size());
            for (size_t i = 0; i < v.size(); ++i) o[i] = f * v[i];
            return o;
        };
        for (int k = 1; k < nn; ++k)
            for (double xo : {0.3, 0.7, 0.95}) {
                Vec o(Nc, 0.0);
                o[k] = xo;
                comp_trials.push_back(make(1.0 - xo, o, scaled(ion_fr, eps)));
            }
        if (nn > 2)
            for (double xo : {0.5, 0.9}) comp_trials.push_back(make(1.0 - xo, scaled(org_fr, xo), scaled(ion_fr, eps)));
        {
            const double s = pairwise_sum(ion_fr.data() + nn, Nc - nn);
            if (s > 0) {
                for (double water : {0.2, 2.0, 10.0}) comp_trials.push_back(make(water, scaled(org_fr, eps), ion_fr));
                std::vector<int> cats, ans;
                for (int i = nn; i < Nc; ++i) {
                    if (zc[i] > 0 && b[i] > 0) cats.push_back(i);
                    if (zc[i] < 0 && b[i] > 0) ans.push_back(i);
                }
                if (cats.size() * ans.size() > 1)
                    for (int ci : cats)
                        for (int ai : ans) {
                            Vec v(Nc, 0.0);
                            v[ci] = -zc[ai];
                            v[ai] = zc[ci];
                            const double vs = np_sum(v);
                            for (double& e : v) e /= vs;
                            for (double water : {2.0, 10.0})
                                comp_trials.push_back(make(water, scaled(org_fr, eps), v));
                        }
            }
        }
        comp_trials.push_back(make(1.0, scaled(org_fr, eps), scaled(ion_fr, eps)));
        bool anyzc = false;
        for (double v : zc) anyzc = anyzc || v != 0.0;
        std::vector<Vec> out;
        for (Vec w : comp_trials) {
            for (double& v : w) v = py_max_np(v, 1e-12);
            if (pe.carbonate_) {
                const int kh = index_of(pe.names_, "H+");
                w[kh] = 0.0;
                double q = 0.0;
                for (int i = 0; i < Nc; ++i) q += zc[i] * w[i];
                w[kh] = -q;
            } else if (anyzc) {
                Vec tp(Nc), tn(Nc);
                for (int i = 0; i < Nc; ++i) {
                    tp[i] = zc[i] > 0 ? zc[i] * w[i] : 0.0;
                    tn[i] = zc[i] < 0 ? zc[i] * w[i] : 0.0;
                }
                const double qp = np_sum(tp), qn = -np_sum(tn);
                if (qn > 0)
                    for (int i = 0; i < Nc; ++i)
                        if (zc[i] < 0) w[i] = w[i] * qp / qn;
            }
            if (pe.speciation_ == "explicit") {
                Vec ws;
                try {
                    ws = static_cast<ExplicitLiquid&>(lm).initial_species(w, pe.T_);
                } catch (const std::exception& e) {
                    if (!is_numeric(e)) throw;
                    continue;
                }
                const double s = np_sum(ws);
                for (double& v : ws) v /= s;
                out.push_back(ws);
            } else if (lm.carb) {
                const double s = nsum_mask(w.data(), not_free());
                for (double& v : w) v /= s;
                out.push_back(w);
            } else {
                const double s = np_sum(w);
                for (double& v : w) v /= s;
                out.push_back(w);
            }
        }
        int rng_pos = 0;
        bool anyz = false;
        for (double v : pe.z_) anyz = anyz || v != 0.0;
        for (const auto& L : liquids) {
            if (rng_pos + N > RNG_LEN) throw std::length_error("random-number table exhausted");
            const double tot = L.total();
            Vec w(N);
            for (int i = 0; i < N; ++i) {
                const double base = py_max_np(std::fabs(L.amounts[i]) / tot, 1e-9);
                const double r = 0.3 * RNG12345[rng_pos + i] * (pe.z_[i] == 0 ? 1.0 : 0.0);
                w[i] = base * std::exp(r);
            }
            rng_pos += N;
            for (double& v : w) v = py_max_np(v, 1e-12);
            if (lm.carb) {
                const int kh = lm.kh;
                w[kh] = 0.0;
                double q = 0.0;
                for (int i = 0; i < N; ++i) q += pe.z_[i] * w[i];
                w[kh] = -q;
                const double s = nsum_mask(w.data(), not_free());
                for (double& v : w) v /= s;
                out.push_back(w);
                continue;
            }
            if (anyz) {
                Vec tp(N), tn(N);
                for (int i = 0; i < N; ++i) {
                    tp[i] = pe.z_[i] > 0 ? pe.z_[i] * w[i] : 0.0;
                    tn[i] = pe.z_[i] < 0 ? pe.z_[i] * w[i] : 0.0;
                }
                const double qp = np_sum(tp), qn = -np_sum(tn);
                if (qn > 0)
                    for (int i = 0; i < N; ++i)
                        if (pe.z_[i] < 0) w[i] = w[i] * qp / qn;
            }
            const double s = np_sum(w);
            for (double& v : w) v /= s;
            out.push_back(w);
        }
        return out;
    }
    static double py_max_np(double a, double b) { return std::isnan(a) || std::isnan(b) ? NaN : (a > b ? a : b); }
    Mask not_free() const {
        Mask m(N);
        for (int i = 0; i < N; ++i) m[i] = !lm.free[i];
        return m;
    }

    // ------------------------------------------------------------------------------------------------- gauge, checks
    void ion_gauge_fit(const std::vector<Liq>& liquids, Vec& lam, Vec& psi) const {
        const int K_ = static_cast<int>(liquids.size()), ni = N - nn;
        std::vector<EV> rows;
        Vec rhs;
        for (int a = 0; a < K_; ++a)
            for (int j = 0; j < ni; ++j) {
                const double v = liquids[a].ln_a[nn + j];
                if (std::isfinite(v)) {
                    EV r = EV::Zero(ni + K_);
                    r[j] = 1.0;
                    r[ni + a] = pe.z_[nn + j];
                    rows.push_back(r);
                    rhs.push_back(v);
                }
            }
        EV r = EV::Zero(ni + K_);
        r[ni] = 1.0;
        rows.push_back(r);
        rhs.push_back(0.0);
        MatX M(static_cast<Eigen::Index>(rows.size()), ni + K_);
        for (size_t i = 0; i < rows.size(); ++i) M.row(static_cast<Eigen::Index>(i)) = rows[i].transpose();
        const EV sol = lstsq(M, to_ev(rhs));
        lam.assign(sol.data(), sol.data() + ni);
        psi.assign(sol.data() + ni, sol.data() + ni + K_);
    }

    Vec reference_potentials(const std::vector<Liq>& liquids, double ln_rh) const {
        Vec mu(N);
        mu[0] = ln_rh;
        for (int i = 1; i < nn; ++i)
            mu[i] = liquids[first_max(liquids, [&](const Liq& L) { return L.amounts[i]; })].ln_a[i];
        if (N > nn) {
            std::vector<int> ids(liquids.size());
            std::iota(ids.begin(), ids.end(), 0);
            const int ref = ids[first_max(ids, [&](int a) {
                Vec t;
                for (int i = nn; i < N; ++i) t.push_back(std::fabs(liquids[a].amounts[i]));
                return np_sum(t);
            })];
            for (int i = nn; i < N; ++i) mu[i] = liquids[ref].ln_a[i];
            std::vector<int> missing;
            for (int i = nn; i < N; ++i)
                if (!std::isfinite(mu[i])) missing.push_back(i);
            if (!missing.empty()) {
                Vec lam, psi;
                ion_gauge_fit(liquids, lam, psi);
                for (int i : missing) mu[i] = lam[i - nn] + pe.z_[i] * psi[ref];
            }
        }
        return mu;
    }

    NamedValues checks(const std::vector<Liq>& liquids, double ln_rh, const NamedValues& si,
                       const NamedValues& solid_amounts, const Vec& b, const EV& u, const EV& g,
                       const NamedValues& p_out) const {
        NamedValues c;
        {
            double m = std::fabs(liquids[0].ln_a[0] - ln_rh);
            for (size_t a = 1; a < liquids.size(); ++a) m = py_max(m, std::fabs(liquids[a].ln_a[0] - ln_rh));
            c.emplace_back("max_abs_ln_aw_minus_ln_rh", m);
        }
        double dn = 0.0;
        int n_trace = 0;
        std::vector<Vec> mf;
        for (const auto& L : liquids) mf.push_back(L.mole_fractions());
        for (int i = 1; i < nn; ++i) {
            Vec vals;
            for (size_t a = 0; a < liquids.size(); ++a) {
                if (mf[a][i] > 1e-8) vals.push_back(liquids[a].ln_a[i]);
                if (mf[a][i] <= 1e-8) ++n_trace;
            }
            if (vals.size() > 1) {
                double mx = vals[0], mn = vals[0];
                for (double v : vals) {
                    mx = py_max(mx, v);
                    mn = py_min(mn, v);
                }
                dn = py_max(dn, mx - mn);
            }
        }
        c.emplace_back("max_neutral_mu_spread", dn);
        c.emplace_back("n_trace_entries", static_cast<double>(n_trace));
        if (N > nn && liquids.size() > 1) {
            const int K_ = static_cast<int>(liquids.size()), ni = N - nn;
            std::vector<EV> rows;
            Vec rhs;
            for (int a = 0; a < K_; ++a)
                for (int j = 0; j < ni; ++j) {
                    const int i = nn + j;
                    if (!std::isfinite(liquids[a].ln_a[i])) continue;
                    EV r = EV::Zero(ni + K_);
                    r[j] = 1.0;
                    r[ni + a] = pe.z_[i];
                    rows.push_back(r);
                    rhs.push_back(liquids[a].ln_a[i]);
                }
            MatX M(static_cast<Eigen::Index>(rows.size()), ni + K_);
            for (size_t i = 0; i < rows.size(); ++i) M.row(static_cast<Eigen::Index>(i)) = rows[i].transpose();
            const EV y = to_ev(rhs);
            const EV sol = lstsq(M, y);
            c.emplace_back("max_ion_mu_residual", np_max((M * sol - y).cwiseAbs()));
        } else {
            c.emplace_back("max_ion_mu_residual", 0.0);
        }
        {
            bool first = true;
            double m = -INF;
            for (const auto& kv : si)
                if (enabled_keys.count(kv.first)) {
                    m = first ? kv.second : py_max(m, kv.second);
                    first = false;
                }
            c.emplace_back("max_si", m);
        }
        {
            double m = -INF;
            bool first = true;
            for (const auto& kv : si) {
                m = first ? kv.second : py_max(m, kv.second);
                first = false;
            }
            c.emplace_back("max_si_all_candidates", m);
        }
        {
            double m = 0.0;
            bool first = true;
            for (const auto& kv : solid_amounts) {
                if (!has_key(si, kv.first)) throw std::out_of_range(kv.first);
                const double v = std::fabs(lookup_nv(si, kv.first, 0.0));
                m = first ? v : py_max(m, v);
                first = false;
            }
            c.emplace_back("max_abs_si_present_solids", m);
        }
        {
            double m = 0.0;
            for (size_t a = 0; a < liquids.size(); ++a) {
                double q = 0.0;
                for (int i = 0; i < N; ++i) q += pe.z_[i] * liquids[a].amounts[i];
                m = a == 0 ? std::fabs(q) : py_max(m, std::fabs(q));
            }
            c.emplace_back("max_charge_residual", m);
        }
        Vec sumL(N, 0.0);
        for (const auto& L : liquids)
            for (int i = 0; i < N; ++i) sumL[i] = sumL[i] + L.amounts[i];
        EV tot(Nc);
        for (int i = 0; i < Nc; ++i) {
            double s = 0.0;
            for (int j = 0; j < N; ++j) s += pe.E_[i][j] * sumL[j];
            tot[i] = s;
        }
        const MatX V = columns_solids(solids_now);
        if (V.cols()) tot = tot + V * u;
        const MatX G = columns_gases(gases_now);
        if (G.cols() && gas_mode == 2) tot = tot + G * g;
        EV bref = to_ev(b);
        if (gas_mode == 1 && G.cols()) bref = to_ev(b) - G * g;
        {
            Vec t;
            for (int i = 1; i < Nc; ++i) t.push_back(std::fabs(b[i]));
            const double den = py_max(np_sum(t), 1e-300);
            Vec d;
            for (int i = 1; i < Nc; ++i) d.push_back(std::fabs(tot[i] - bref[i]));
            c.emplace_back("max_mass_balance_residual", np_max(d) / den);
        }
        double gr = 0.0;
        for (const Gas* gs : gases_now) {
            const double p = lookup_nv(p_out, gs->key, 0.0);
            if (p <= 0) continue;
            for (const auto& L : liquids) {
                double lhs = 0.0;
                for (const auto& in : gs->ions) lhs += in.second * L.ln_a[index_of(pe.names_, in.first)];
                lhs = lhs + gs->h * ln_rh;
                if (std::isfinite(lhs)) gr = py_max(gr, std::fabs(lhs - gs->ln_k(pe.T_) - py_log(p)));
            }
        }
        c.emplace_back("max_abs_gas_residual", gr);
        return c;
    }

    // ------------------------------------------------------------------------------------------------- LPs
    struct DryLP {
        Vec u;
        double F;
        Vec si;
    };
    std::optional<DryLP> dry_assemblage(const Vec& b) const {
        const MatX Vf = columns_solids(solids_now);
        const int S_ = S();
        DenseMatrix Aeq(Nc - 1, S_), Aub(0, S_);
        for (int i = 1; i < Nc; ++i)
            for (int j = 0; j < S_; ++j) Aeq(i - 1, j) = Vf(i, j);
        Vec beq(b.begin() + 1, b.begin() + Nc);
        const LinprogResult lp = linprog(to_vec(solid_cost_now), Aub, {}, Aeq, beq, Vec(S_, 0.0), Vec(S_, LP_INF));
        if (lp.status != 0) return std::nullopt;
        DryLP r;
        r.u = lp.x;
        r.F = lp.fun;
        r.si.resize(S_);
        for (int j = 0; j < S_; ++j) {
            double vm = 0.0;
            for (int i = 1; i < Nc; ++i) vm += Vf(i, j) * lp.eqlin_marginals[i - 1];
            const double si = -(solid_cost_now[j] - vm);
            r.si[j] = std::isnan(si) ? si : py_min(si, 0.0);
        }
        return r;
    }

    EV initial_gas(const Vec& b, const EV& vu, const MatX& G, const EV& gt) const {
        const int K_ = static_cast<int>(G.cols());
        std::vector<int> rows;
        for (int i = 1; i < Nc; ++i)
            if (!pe.comp_free_[i]) rows.push_back(i);
        double cap;
        {
            Vec t(b.size());
            for (size_t i = 0; i < b.size(); ++i) t[i] = std::fabs(b[i]);
            cap = np_sum(t);
            if (cap == 0.0) cap = 1.0;
        }
        const int R = static_cast<int>(rows.size());
        Vec rhs(R);
        for (int r = 0; r < R; ++r) rhs[r] = b[rows[r]] - vu[rows[r]];
        Vec lb_g(K_), ub_g(K_);
        EV g_ref(K_);
        if (gas_mode == 2) {
            for (int k = 0; k < K_; ++k) {
                lb_g[k] = 1e-9 * cap;
                ub_g[k] = cap;
                g_ref[k] = (std::isnan(gt[k]) ? gt[k] : py_max(gt[k], 1e-9 * cap)) * 0.999;
            }
        } else {
            for (int k = 0; k < K_; ++k) {
                lb_g[k] = -cap;
                ub_g[k] = cap;
                g_ref[k] = 0.0;
            }
        }
        try {
            Vec c(K_ + 1, 0.0);
            c[K_] = -1.0;
            DenseMatrix A1(R, K_ + 1), Aeq0(0, K_ + 1);
            for (int r = 0; r < R; ++r) {
                for (int k = 0; k < K_; ++k) A1(r, k) = G(rows[r], k);
                A1(r, K_) = 1.0;
            }
            Vec lb1 = lb_g, ub1 = ub_g;
            lb1.push_back(-LP_INF);
            ub1.push_back(1e-3 * cap);
            const LinprogResult r1 = linprog(c, A1, rhs, Aeq0, {}, lb1, ub1);
            if (r1.status != 0 || r1.x[K_] <= 0) throw std::invalid_argument("initial gas");
            const double t = py_min(r1.x[K_], 1e-6 * cap);
            DenseMatrix A2(R + 2 * K_, 2 * K_), Aeq2(0, 2 * K_);
            Vec b2;
            for (int r = 0; r < R; ++r) {
                for (int k = 0; k < K_; ++k) A2(r, k) = G(rows[r], k);
                b2.push_back(rhs[r] - t);
            }
            for (int k = 0; k < K_; ++k) {
                A2(R + k, k) = 1.0;
                A2(R + k, K_ + k) = -1.0;
            }
            for (int k = 0; k < K_; ++k) {
                A2(R + K_ + k, k) = -1.0;
                A2(R + K_ + k, K_ + k) = -1.0;
            }
            for (int k = 0; k < K_; ++k) b2.push_back(g_ref[k]);
            for (int k = 0; k < K_; ++k) b2.push_back(-g_ref[k]);
            Vec c2(2 * K_, 0.0);
            for (int k = 0; k < K_; ++k) c2[K_ + k] = 1.0;
            Vec lb2 = lb_g, ub2 = ub_g;
            for (int k = 0; k < K_; ++k) {
                lb2.push_back(0.0);
                ub2.push_back(LP_INF);
            }
            const LinprogResult r2 = linprog(c2, A2, b2, Aeq2, {}, lb2, ub2);
            EV out(K_);
            if (r2.status == 0) {
                for (int k = 0; k < K_; ++k) out[k] = r2.x[k];
                return out;
            }
            for (int k = 0; k < K_; ++k) out[k] = r1.x[k];
            return out;
        } catch (const std::exception& e) {
            if (!is_value_error(e)) throw;
            return g_ref;
        }
    }

    // ------------------------------------------------------------------------------------------------- warm start
    std::optional<std::vector<Vec>> project_start(const std::vector<Vec>& phases, const Vec& tot, const Vec& b) const {
        const double lim = opt.warm_project;
        const int n = static_cast<int>(b.size());
        Vec ref(n);
        for (int i = 0; i < n; ++i) ref[i] = py_max_np(std::fabs(b[i]), 1e-300);
        if (lim <= 0.0) return std::nullopt;
        for (int i = 1; i < n; ++i)
            if (std::fabs(tot[i] - b[i]) > lim * ref[i] + 1e-8) return std::nullopt;
        Vec L(N, 0.0);
        for (const auto& p : phases)
            for (int j = 0; j < N; ++j) L[j] = L[j] + p[j];
        auto EL = [&](const Vec& v, int i) {
            double s = 0.0;
            for (int j = 0; j < N; ++j) s += pe.E_[i][j] * v[j];
            return s;
        };
        const int m = n - 1;
        Vec target(m);
        for (int i = 1; i < n; ++i) target[i - 1] = b[i] - (tot[i] - EL(L, i));
        Vec lam(n, 0.0);
        double tmax = 0.0;
        {
            Vec t(m);
            for (int i = 0; i < m; ++i) t[i] = std::fabs(target[i]);
            tmax = np_max(t);
        }
        for (int it = 0; it < 30; ++it) {
            Vec w(N), Lw(N);
            for (int j = 0; j < N; ++j) {
                double s = 0.0;
                for (int i = 0; i < n; ++i) s += pe.E_[i][j] * lam[i];
                w[j] = std::exp(s);
                Lw[j] = L[j] * w[j];
            }
            EV r(m);
            for (int i = 1; i < n; ++i) r[i - 1] = EL(Lw, i) - target[i - 1];
            if (np_max(r.cwiseAbs()) <= 1e-13 * py_max(1.0, tmax)) {
                std::vector<Vec> out;
                for (const auto& p : phases) {
                    Vec q(N);
                    for (int j = 0; j < N; ++j) q[j] = p[j] * w[j];
                    if (!all_finite(q)) return std::nullopt;
                    out.push_back(q);
                }
                return out;
            }
            MatX J(m, m);
            for (int a = 1; a < n; ++a)
                for (int c = 1; c < n; ++c) {
                    double s = 0.0;
                    for (int j = 0; j < N; ++j) s += pe.E_[a][j] * Lw[j] * pe.E_[c][j];
                    J(a - 1, c - 1) = s;
                }
            EV d;
            try {
                d = lu_solve_ev(J, r);
            } catch (const LinAlgError&) {
                return std::nullopt;
            }
            if (!d.allFinite()) return std::nullopt;
            double lmax = 0.0;
            for (int i = 1; i < n; ++i) {
                lam[i] -= std::min(std::max(d[i - 1], -1.0), 1.0);
            }
            for (int i = 0; i < n; ++i) lmax = py_max(lmax, std::fabs(lam[i]));
            if (lmax > 5.0) return std::nullopt;
        }
        return std::nullopt;
    }

    struct Warm {
        std::vector<Vec> phases;
        EV u0, g0;
        Mask solid_act;
    };
    std::optional<Warm> warm_start(const PEInit* init, const Vec& b, double scale, double rh, const MatX& V,
                                   const MatX& G, int S_, int K_, bool use_barrier) const {
        if (use_barrier) return std::nullopt;
        if (!init || init->liquids.empty() || init->names != pe.names_) return std::nullopt;
        if (std::fabs(init->T_K - pe.T_) > 1e-9) return std::nullopt;
        std::vector<Vec> phases;
        for (const auto& L : init->liquids) {
            if (static_cast<int>(L.size()) != N) return std::nullopt;
            Vec p(N);
            for (int i = 0; i < N; ++i) p[i] = L[i] / scale;
            phases.push_back(p);
        }
        Warm w;
        w.u0 = EV::Zero(S_);
        w.solid_act.assign(S_, 0);
        for (int j = 0; j < S_; ++j) {
            const double v = lookup_nv(init->solids, solids_now[j]->key, 0.0) / scale;
            if (v > 0) {
                w.u0[j] = v;
                w.solid_act[j] = 1;
            }
        }
        w.g0 = EV::Zero(K_);
        for (int k = 0; k < K_; ++k) w.g0[k] = lookup_nv(init->gas, gases_now[k]->key, 0.0) / scale;
        if (gas_mode == 2 && K_)
            for (int k = 0; k < K_; ++k)
                if (w.g0[k] <= 0) return std::nullopt;
        Vec sumL(N, 0.0);
        for (const auto& p : phases)
            for (int j = 0; j < N; ++j) sumL[j] = sumL[j] + p[j];
        Vec tot(Nc);
        for (int i = 0; i < Nc; ++i) {
            double s = 0.0;
            for (int j = 0; j < N; ++j) s += pe.E_[i][j] * sumL[j];
            tot[i] = s;
        }
        if (S_) {
            const EV vu = V * w.u0;
            for (int i = 0; i < Nc; ++i) tot[i] = tot[i] + vu[i];
        }
        if (K_) {
            const EV gg = G * w.g0;
            for (int i = 0; i < Nc; ++i) tot[i] = tot[i] + gg[i];
        }
        {
            Vec d;
            for (int i = 1; i < Nc; ++i) d.push_back(std::fabs(tot[i] - b[i]));
            if (np_max(d) > 1e-8) {
                auto pr = pe_project_start(phases, tot, b);
                if (!pr) return std::nullopt;
                phases = *pr;
            }
        }
        Vec sizes;
        for (const auto& p : phases) sizes.push_back(nsum_mask(p.data(), not_free(), true));
        const int big = np_argmax(sizes);
        std::vector<Vec> merged{phases[big]};
        for (size_t k = 0; k < phases.size(); ++k) {
            if (static_cast<int>(k) == big) continue;
            if (sizes[k] < 0.01 * sizes[big]) {
                for (int j = 0; j < N; ++j) merged[0][j] = merged[0][j] + phases[k][j];
            } else {
                merged.push_back(phases[k]);
            }
        }
        for (auto n : merged) {
            const double size = nsum_mask(n.data(), not_free(), true);
            for (int j = 0; j < N; ++j)
                if (!lm.free[j]) n[j] = py_max_np(n[j], 1e-20 * size);
            n[0] = water_guess_species(n, rh);
            w.phases.push_back(n);
        }
        return w;
    }
    // hook so that tests can observe _project_start (the Python class allows monkeypatching it)
    std::optional<std::vector<Vec>> pe_project_start(const std::vector<Vec>& phases, const Vec& tot,
                                                     const Vec& b) const {
        return project_start(phases, tot, b);
    }

    PELiquid to_components(const Liq& L) const {
        PELiquid o;
        if (pe.speciation_ != "explicit") {
            o.amounts = L.amounts;
            o.ln_a = L.ln_a;
            o.names = pe.names_;
            return o;
        }
        o.amounts.resize(Nc);
        for (int i = 0; i < Nc; ++i) {
            double s = 0.0;
            for (int j = 0; j < N; ++j) s += pe.E_[i][j] * L.amounts[j];
            o.amounts[i] = s;
        }
        o.ln_a.assign(L.ln_a.begin(), L.ln_a.begin() + Nc);
        o.names = pe.names_;
        o.species_names = pe.sp_names_;
        o.species_amounts = L.amounts;
        o.species_ln_a = L.ln_a;
        return o;
    }

    // ------------------------------------------------------------------------------------------------- _solve
    PEResult run(const NamedValues& feed, double rh, const PESolids& solids, const NamedValues& p_gas,
                 const NamedValues& gas_total, double n_air_in, double P_atm, int max_liquids, int max_outer,
                 const PEInit* init);
    PEResult complete_evaporation(PEResult res, const NamedValues& feed, double rh, const PESolids& solids,
                                  const NamedValues& p_gas, int max_liquids, int max_outer);
};

// =====================================================================================================================
// PESolveImpl::run (_solve after the child-problem dispatch)
// =====================================================================================================================

PEResult PESolveImpl::run(const NamedValues& feed, double rh, const PESolids& solids, const NamedValues& p_gas,
                          const NamedValues& gas_total, double n_air_in, double P_atm, int max_liquids,
                          int max_outer, const PEInit* init) {
    if (!p_gas.empty() && !gas_total.empty())
        throw std::invalid_argument("give either p_gas (open system) or gas_total (closed system), not both");
    const double ln_rh = py_log(rh);
    if (pe.speciation_ == "explicit") static_cast<ExplicitLiquid&>(lm).set_conditions(pe.T_, ln_rh);
    Vec b(Nc, 0.0);
    for (const auto& kv : feed) {
        if (!contains(pe.names_, kv.first) || kv.first == "Water")
            throw std::out_of_range("feed species " + kv.first + " not in the system");
        b[index_of(pe.names_, kv.first)] = kv.second;
    }
    if (solids.kind == PESolids::Kind::All)
        solids_now = pe.all_solids_;
    else if (solids.kind == PESolids::Kind::None)
        solids_now.clear();
    else
        for (const auto& k : solids.keys) solids_now.push_back(&solid(k));
    const NamedValues& gas_spec = !p_gas.empty() ? p_gas : gas_total;
    const StrVec& lm_ions = pe.ions_;
    for (const auto& kv : gas_spec) {
        const Gas& g = gas(kv.first);   // out_of_range for an unknown gas
        for (const auto& in : g.ions)
            if (!contains(lm_ions, in.first))
                throw std::invalid_argument("gas " + kv.first + " needs its ions in the system");
        gases_now.push_back(&g);
    }
    gas_mode = !p_gas.empty() ? 1 : (!gas_total.empty() ? 2 : 0);
    if (gas_mode == 2 && !(n_air_in > 0))
        throw std::invalid_argument("a closed gas phase needs n_air > 0 (mol of inert air)");
    const MatX G = columns_gases(gases_now);
    const int K_ = K();
    EV gt = EV::Zero(K_);
    if (gas_mode == 2)
        for (int k = 0; k < K_; ++k) gt[k] = lookup_nv(gas_spec, gases_now[k]->key, 0.0);
    {
        const EV Gg = G * gt;
        for (int i = 0; i < Nc; ++i) b[i] = b[i] + Gg[i];
    }
    {
        double q = 0.0;
        Vec ab(Nc);
        for (int i = 0; i < Nc; ++i) {
            q += pe.z_[i] * b[i];
            ab[i] = std::fabs(b[i]);
        }
        if (std::fabs(q) > 1e-9 * py_max(1.0, np_sum(ab))) throw std::invalid_argument("feed is not electroneutral");
    }
    double scale;
    {
        Vec t;
        for (int i = 1; i < Nc; ++i) t.push_back(std::fabs(b[i]));
        scale = np_sum(t);
    }
    for (double& v : b) v = v / scale;
    const MatX V = columns_solids(solids_now);
    const int S_ = S();
    W.resize(Nc, S_ + K_);
    W << V, G;
    solid_cost_now = solid_cost(solids_now, ln_rh);
    gas_cost = EV(K_);
    if (gas_mode == 1) {
        for (int k = 0; k < K_; ++k)
            gas_cost[k] = gases_now[k]->ln_k(pe.T_) + py_log(lookup_nv(p_gas, gases_now[k]->key, 0.0)) -
                          gases_now[k]->h * ln_rh;
    } else if (gas_mode == 2) {
        for (int k = 0; k < K_; ++k)
            gas_cost[k] = gases_now[k]->ln_k(pe.T_) - gases_now[k]->h * ln_rh + py_log(P_atm);
        n_air = n_air_in / scale;
    }
    const Mask& fr = lm.free;
    const bool use_barrier = opt.inner_method == "barrier" || (lm.carb && lm.n_neutral > 1);
    EV u0 = use_barrier ? EV::Constant(S_, 1e-6) : EV::Zero(S_);
    EV g0 = K_ ? initial_gas(b, V * u0, G, gt / scale) : EV::Zero(0);
    Vec n0 = b;
    {
        const EV vu = V * u0, gg = G * g0;
        for (int i = 1; i < Nc; ++i) n0[i] = b[i] - vu[i] - gg[i];
    }
    const double floor = 1e-7;
    for (int i = 1; i < Nc; ++i)
        if (!pe.comp_free_[i]) n0[i] = py_max_np(n0[i], floor);
    const Vec zc(pe.z_.begin(), pe.z_.begin() + Nc);
    {
        bool anyzc = false, anyb = false;
        for (int i = 0; i < Nc; ++i) anyzc = anyzc || zc[i] != 0.0;
        for (int i = nn; i < Nc; ++i) anyb = anyb || b[i] != 0.0;
        if (anyzc && anyb) {
            if (pe.carbonate_) {
                const int kh = index_of(pe.names_, "H+");
                double q = 0.0;
                for (int i = 0; i < Nc; ++i) q += zc[i] * n0[i];
                n0[kh] -= q;
            } else {
                Vec tp(Nc), tn(Nc);
                for (int i = 0; i < Nc; ++i) {
                    tp[i] = zc[i] > 0 ? zc[i] * n0[i] : 0.0;
                    tn[i] = zc[i] < 0 ? zc[i] * n0[i] : 0.0;
                }
                const double qp = np_sum(tp), qn = -np_sum(tn);
                for (int i = 0; i < Nc; ++i)
                    if (zc[i] < 0) n0[i] = n0[i] * qp / qn;
            }
        }
    }
    n0[0] = water_guess(n0, rh);
    if (pe.speciation_ == "explicit") n0 = static_cast<ExplicitLiquid&>(lm).initial_species(n0, pe.T_);
    std::vector<Vec> phases{n0};
    Mask solid_act_w;
    const auto warm = warm_start(init, b, scale, rh, V, G, S_, K_, use_barrier);
    if (warm) {
        phases = warm->phases;
        u0 = warm->u0;
        g0 = warm->g0;
        solid_act_w = warm->solid_act;
    }
    EV x;
    {
        std::vector<Vec> parts = phases;
        parts.push_back(to_vec(u0));
        parts.push_back(to_vec(g0));
        x = concat(parts);
    }
    int n_outer = 0;
    double tpd_min = NaN, tpd_nontriv = NaN;
    bool have_nc = false;
    double nc_tpd = 0.0, nc_dist = 0.0;
    bool inner_ok = true;
    std::vector<std::pair<int, double>> history;
    Mask act(x.size(), 1);
    if (!use_barrier) {
        const int o = static_cast<int>(phases.size()) * N;
        for (int j = 0; j < S_; ++j) act[o + j] = warm ? solid_act_w[j] : 0;
    }
    int which = use_barrier ? 0 : 1;
    if (opt.inner_method == "rand" && !use_barrier && !any(fr)) which = 2;
    trunc_max = 0.0;
    ls_failures = 0;
    Mask nf = not_free();
    auto size = [&](const Vec& p) { return nsum_mask(p.data(), nf); };
    auto solute = [&](const Vec& p) {
        Vec t;
        for (size_t i = 1; i < p.size(); ++i) t.push_back(std::fabs(p[i]));
        return np_sum(t);
    };
    bool dry = false;
    std::vector<Liq> liquids;
    EV u;            // tail (solids + gases) of x after the last inner solve
    Mask tail_act;
    std::vector<Mask> masks;
    while (true) {
        check_interrupt();
        ++n_outer;
        int n_liq = static_cast<int>(phases.size());
        bool conv;
        std::tie(x, conv) = inner(which, x, n_liq, ln_rh, act);
        inner_ok = inner_ok && conv;
        phases.clear();
        masks.clear();
        for (int a = 0; a < n_liq; ++a) {
            phases.push_back(seg(x, a, N));
            masks.emplace_back(act.begin() + a * N, act.begin() + (a + 1) * N);
        }
        u = x.segment(n_liq * N, x.size() - n_liq * N);
        tail_act.assign(act.begin() + n_liq * N, act.end());
        std::vector<int> keep;
        for (int a = 0; a < n_liq; ++a)
            if (size(phases[a]) > 1e-8 && !(n_liq > 1 && solute(phases[a]) <= 1e-12 * size(phases[a])))
                keep.push_back(a);
        if (keep.empty()) {
            Vec sz;
            for (const auto& p : phases) sz.push_back(size(p));
            keep = {np_argmax(sz)};
        }
        std::vector<int> merged;
        for (int a : keep) {
            const double sa = size(phases[a]);
            Vec xa(N);
            for (int i = 0; i < N; ++i) xa[i] = phases[a][i] / sa;
            bool found = false;
            for (int m : merged) {
                const double sm = size(phases[m]);
                Vec xm(N);
                for (int i = 0; i < N; ++i) xm[i] = phases[m][i] / sm;
                if (max_abs_diff(xa, xm) < 1e-4) {
                    for (int i = 0; i < N; ++i) phases[m][i] = phases[m][i] + phases[a][i];
                    for (int i = 0; i < N; ++i) masks[m][i] = masks[m][i] || masks[a][i];
                    found = true;
                    break;
                }
            }
            if (!found) merged.push_back(a);
        }
        if (static_cast<int>(merged.size()) < n_liq) {
            std::vector<Vec> ph;
            std::vector<Mask> mk;
            for (int a : merged) {
                ph.push_back(phases[a]);
                mk.push_back(masks[a]);
            }
            phases = ph;
            std::vector<Vec> parts = phases;
            parts.push_back(to_vec(u));
            x = concat(parts);
            mk.push_back(tail_act);
            act = concat_mask(mk);
            std::tie(x, conv) = inner(which, x, static_cast<int>(phases.size()), ln_rh, act);
            n_liq = static_cast<int>(phases.size());
            phases.clear();
            masks.clear();
            for (int a = 0; a < n_liq; ++a) {
                phases.push_back(seg(x, a, N));
                masks.emplace_back(act.begin() + a * N, act.begin() + (a + 1) * N);
            }
            u = x.segment(n_liq * N, x.size() - n_liq * N);
        }
        liquids.clear();
        for (const auto& p : phases) liquids.push_back({p, lm.ln_a(p, pe.T_)});
        dry = phases.size() == 1 && size(phases[0]) < 1e-6;
        if (dry) {
            tpd_min = 0.0;
            break;
        }
        if (S_ && gas_mode == 0 && molten(x, n_liq)) {
            tpd_min = 0.0;
            break;
        }
        const Vec mu_eq = reference_potentials(liquids, ln_rh);
        double best_t = 0.0;
        std::optional<Vec> best_w;
        double nontriv = INF;
        std::vector<Vec> known;
        std::vector<Vec> refs;
        for (const auto& L : liquids) refs.push_back(L.mole_fractions());
        for (const Vec& w0 : trial_points(b, liquids)) {
            Vec w;
            double t;
            try {
                std::tie(w, t) = tpd_minimize(mu_eq, w0, &refs, &known);
            } catch (const std::exception& e) {
                if (!is_numeric(e)) throw;
                continue;
            }
            bool okw = all_finite(w) && std::isfinite(t);
            for (double v : w) okw = okw && v > 0;
            if (!okw) continue;
            const double sw = np_sum(w);
            if (w[0] < opt.tpd_min_water * sw && pairwise_sum(w.data() + nn, N - nn) > 1e-3 * sw) continue;
            const double dist = min_dist(w, refs);
            if (dist > 1e-3 && t < -opt.tol_tpd) known.push_back(w);
            if (t < best_t && dist > 1e-3) {
                best_t = t;
                best_w = w;
            }
            if (dist > 1e-3) nontriv = py_min(nontriv, t);
            if (opt.tpd_early_stop >= 0 && n_liq < max_liquids && best_t < -opt.tpd_early_stop) break;
        }
        tpd_min = best_t;
        tpd_nontriv = std::isfinite(nontriv) ? nontriv : NaN;
        if (!best_w || tpd_min > -opt.tol_tpd || n_liq >= max_liquids || n_outer >= max_outer) break;
        if (opt.tpd_critical != 0.0 && tpd_min > -opt.tpd_critical) {
            const double d_crit = min_dist(*best_w, refs);
            if (d_crit < opt.tpd_critical_dist) {
                have_nc = true;
                nc_tpd = tpd_min;
                nc_dist = d_crit;
                break;
            }
        }
        const std::pair<int, double> key{n_liq, py_round9(tpd_min)};
        const int tries = static_cast<int>(std::count(history.begin(), history.end(), key));
        if (tries >= static_cast<int>(opt.seed_fractions.size())) break;
        history.push_back(key);
        // all liquids contain all species again before the new one is seeded
        {
            std::vector<Vec> parts = phases;
            parts.push_back(to_vec(u));
            x = concat(parts);
            std::vector<Mask> mk = masks;
            mk.push_back(tail_act);
            act = concat_mask(mk);
            if (!all(act)) {
                reactivate(x, n_liq, act, build_A(n_liq));
                for (int a = 0; a < n_liq; ++a) phases[a] = seg(x, a, N);
            }
        }
        const Vec w = *best_w;
        Vec nonw = w;
        nonw[0] = 0.0;
        Mask major(N);
        {
            Vec t;
            for (int i = 0; i < N; ++i)
                if (!fr[i]) t.push_back(std::fabs(nonw[i]));
            if (t.empty()) throw std::invalid_argument("zero-size array to reduction operation maximum");
            const double mx = np_max(t);
            for (int i = 0; i < N; ++i) major[i] = (nonw[i] > 1e-4 * mx) && !fr[i];
            major[0] = 0;
        }
        Vec full;
        for (const auto& p : phases) {
            Vec r;
            for (int i = 0; i < N; ++i)
                if (major[i]) r.push_back(p[i] / nonw[i]);
            full.push_back(r.empty() ? 0.0 : np_min(r));
        }
        const int a = np_argmax(full);
        const Vec donor = phases[a];
        auto split = [&](double f) -> std::optional<std::pair<Vec, Vec>> {
            double theta = f * full[a];
            Vec tr(N);
            for (int i = 0; i < N; ++i) tr[i] = theta * nonw[i];
            for (int i = 1; i < N; ++i)
                if (!major[i] && !fr[i]) tr[i] = py_min_np(tr[i], 0.5 * donor[i]);
            double q = 0.0;
            for (int i = 0; i < N; ++i) q += pe.z_[i] * tr[i];
            if (std::fabs(q) > 0.0) {
                if (any(fr)) {
                    const int kf = static_cast<int>(std::find(fr.begin(), fr.end(), 1) - fr.begin());
                    tr[kf] -= q / pe.z_[kf];
                } else {
                    std::vector<int> opp;
                    for (int i = 0; i < N; ++i)
                        if (major[i] && pe.z_[i] * q < 0) opp.push_back(i);
                    if (!opp.empty()) {
                        const int k = opp[first_max(opp, [&](int i) { return donor[i]; })];
                        tr[k] -= q / pe.z_[k];
                    }
                }
            }
            Vec newp = tr;
            newp[0] = theta * w[0];
            bool ok1 = true;
            for (int i = 0; i < N; ++i)
                if (!fr[i] && !(donor[i] - tr[i] > 0 && newp[i] >= 0)) ok1 = false;
            if (ok1) {
                Vec dn(N);
                for (int i = 0; i < N; ++i) dn[i] = donor[i] - tr[i];
                return std::make_pair(dn, newp);
            }
            Vec r;
            for (int i = 0; i < N; ++i)
                if (!fr[i] && nonw[i] > 0) r.push_back(donor[i] / nonw[i]);
            if (r.empty()) throw std::invalid_argument("zero-size array to reduction operation minimum");
            theta = py_min(theta, f * np_min(r));
            if (theta <= 0) return std::nullopt;
            Vec dn(N), np_(N);
            for (int i = 0; i < N; ++i) {
                dn[i] = donor[i] - theta * nonw[i];
                np_[i] = theta * w[i];
            }
            return std::make_pair(dn, np_);
        };
        double f_seed = opt.seed_fractions[tries];
        if (tries == 0 && opt.seed_method == "linesearch") {
            auto F_liq = [&](const Vec& n) {
                const Vec la = lm.ln_a(n, pe.T_);
                double s = 0.0;
                for (int i = 0; i < N; ++i) s += n[i] * la[i];
                return s - n[0] * ln_rh;
            };
            try {
                const double F_d = F_liq(donor);
                auto dF = [&](double f) {
                    const auto sp_ = split(f);
                    if (!sp_) return INF;
                    double v;
                    try {
                        v = F_liq(sp_->first) + F_liq(sp_->second) - F_d;
                    } catch (const std::exception& e) {
                        if (!is_numeric(e)) throw;
                        return INF;
                    }
                    return std::isfinite(v) ? v : INF;
                };
                const auto opt_r = minimize_scalar_bounded([&](double lf) { return dF(py_exp(lf)); }, std::log(1e-4),
                                                           std::log(0.999), 1e-2);
                if (std::isfinite(opt_r.second) && opt_r.second < 0.0) f_seed = py_exp(opt_r.first);
            } catch (const std::exception& e) {
                if (!is_numeric(e)) throw;
            }
        }
        const auto sp = split(f_seed);
        if (!sp) break;
        Vec donor_new = sp->first, newp = sp->second;
        {
            Vec t;
            for (int i = 0; i < N; ++i)
                if (!fr[i]) t.push_back(std::fabs(newp[i]));
            const double fl = 1.0e-12 * np_sum(t);
            Vec add(N, 0.0);
            for (int i = 0; i < N; ++i)
                if (!fr[i] && newp[i] < fl && donor_new[i] > 10.0 * fl) add[i] = fl - newp[i];
            add[0] = 0.0;
            bool any_add = false;
            for (int i = 0; i < N; ++i) {
                newp[i] += add[i];
                donor_new[i] -= add[i];
                any_add = any_add || add[i] > 0;
            }
            phases[a] = donor_new;
            phases.push_back(newp);
            bool anyz = false;
            for (double v : pe.z_) anyz = anyz || v != 0.0;
            if (any_add && anyz) {
                std::vector<Vec> parts = phases;
                parts.push_back(to_vec(u));
                EV xs = concat(parts);
                const int n_new = static_cast<int>(phases.size());
                // A_new needs W, which is unchanged
                const MatX A_new = build_A(n_new);
                EV tgt = A_new * xs;
                for (Eigen::Index r = Nc - 1; r < tgt.size(); ++r) tgt[r] = 0.0;
                Mask act_new(n_new * N, 1);
                act_new.insert(act_new.end(), tail_act.begin(), tail_act.end());
                restore_constraints(xs, act_new, A_new, tgt, n_new);
                for (int k = 0; k < n_new; ++k) phases[k] = seg(xs, k, N);
            }
        }
        {
            std::vector<Vec> parts = phases;
            parts.push_back(to_vec(u));
            x = concat(parts);
            act.assign(phases.size() * N, 1);
            act.insert(act.end(), tail_act.begin(), tail_act.end());
        }
    }

    // ---- results
    const int n_liq = static_cast<int>(phases.size());
    std::vector<Liq> liqs;
    for (const auto& p : phases) {
        Vec am(N);
        for (int i = 0; i < N; ++i) am[i] = p[i] * scale;
        liqs.push_back({am, lm.ln_a(p, pe.T_)});
    }
    auto org_frac = [&](const Liq& L) {
        return pairwise_sum(L.amounts.data() + 1, nn - 1) / nsum_mask(L.amounts.data(), nf);
    };
    std::stable_sort(liqs.begin(), liqs.end(), [&](const Liq& p, const Liq& q) { return org_frac(p) > org_frac(q); });
    EV us = x.segment(n_liq * N, S_) * scale;
    EV g_end = x.segment(n_liq * N + S_, x.size() - n_liq * N - S_) * scale;
    NamedValues gas_out, p_out;
    for (int k = 0; k < K_; ++k) gas_out.emplace_back(gases_now[k]->key, g_end[k]);
    if (gas_mode == 1) {
        p_out = p_gas;
    } else if (gas_mode == 2) {
        const double ntot = n_air_in + nsum(g_end);
        for (int k = 0; k < K_; ++k) p_out.emplace_back(gases_now[k]->key, P_atm * g_end[k] / ntot);
    }
    NamedValues si = si_liquids(liqs, ln_rh);
    enabled_keys.clear();
    for (const Solid* s : solids_now) enabled_keys.insert(s->key);
    const double thresh = 1e-7 * scale;
    NamedValues solid_amounts;
    for (int j = 0; j < S_; ++j)
        if (us[j] > thresh) solid_amounts.emplace_back(solids_now[j]->key, us[j]);
    double F = objective(x, n_liq, ln_rh, &act).F;
    Vec bs(Nc);
    for (int i = 0; i < Nc; ++i) bs[i] = b[i] * scale;
    NamedValues ck = checks(liqs, ln_rh, si, solid_amounts, bs, us, g_end, p_out);
    {
        double na = 0.0;
        for (const auto& L : liqs)
            for (double v : L.ln_a)
                if (!std::isfinite(v)) na += 1.0;
        ck.emplace_back("n_absent_entries", na);
        ck.emplace_back("max_removed_trace", trunc_max);
        ck.emplace_back("n_line_search_failures", static_cast<double>(ls_failures));
    }
    std::vector<PELiquid> liquids_out;
    for (const auto& L : liqs) liquids_out.push_back(to_components(L));
    std::optional<NamedValues> dry_si;
    if (S_ && gas_mode == 0) {
        const auto dry_lp = dry_assemblage(b);
        if (dry_lp) {
            double F_now = F;
            if (dry) {
                F_now = 0.0;
                for (int j = 0; j < S_; ++j) F_now += x[n_liq * N + j] * solid_cost_now[j];
            }
            bool molten_ = false;
            if (!dry)
                for (const auto& L : liquids_out) {
                    const double tot = np_sum(L.amounts);
                    const double ions = pairwise_sum(L.amounts.data() + lm.n_neutral, L.amounts.size() - lm.n_neutral);
                    if (L.amounts[0] < opt.tpd_min_water * tot && ions > 1e-3 * tot) molten_ = true;
                }
            if (molten_ || dry_lp->F < F_now - 1e-9 * py_max(1.0, std::fabs(F_now))) {
                dry = true;
                F = dry_lp->F;
                solid_amounts.clear();
                for (int j = 0; j < S_; ++j)
                    if (dry_lp->u[j] * scale > thresh) solid_amounts.emplace_back(solids_now[j]->key, dry_lp->u[j] * scale);
            }
            if (dry) {
                NamedValues d;
                for (int j = 0; j < S_; ++j) d.emplace_back(solids_now[j]->key, dry_lp->si[j]);
                dry_si = d;
            }
        }
    }
    PEResult res;
    res.T_K = pe.T_;
    res.rh = rh;
    res.names = pe.names_;
    res.gas = gas_out;
    res.p_gas = p_out;
    res.n_outer = n_outer;
    if (dry) {
        res.status = "dry";
        res.solids = solid_amounts;
        res.si = dry_si ? *dry_si : si_liquids(liqs, ln_rh);
        res.gibbs = F * scale;
        res.checks = {{"max_mass_balance_residual", lookup_nv(ck, "max_mass_balance_residual", NaN)}};
        res.tpd_min = 0.0;
        res.message = "no liquid phase (all solutes crystalline)";
        return res;
    }
    std::string status = "converged", msg;
    {
        const std::pair<const char*, double> lims[] = {
            {"max_abs_ln_aw_minus_ln_rh", 1e-5}, {"max_neutral_mu_spread", 1e-4}, {"max_ion_mu_residual", 1e-4},
            {"max_si", 1e-4}, {"max_abs_si_present_solids", 1e-4}, {"max_abs_gas_residual", 1e-4}};
        StrVec bad;
        for (const auto& kv : lims)
            if (lookup_nv(ck, kv.first, NaN) > kv.second) bad.push_back(kv.first);
        if (!bad.empty()) {
            status = "not_converged";
            msg = "equilibrium conditions violated: ";
            for (size_t i = 0; i < bad.size(); ++i) msg += (i ? ", " : "") + bad[i];
        }
    }
    if (have_nc && tpd_min < -opt.tol_tpd) {
        msg += (msg.empty() ? "" : "; ") + std::string("near-critical: incipient liquid not split (TPD=") +
               fmt("%.2e", nc_tpd) + ", " + fmt("%.3f", nc_dist) + " from a liquid)";
    } else if (tpd_min < -opt.tol_tpd) {
        status = "not_converged";
        msg += (msg.empty() ? "" : "; ") + std::string("stability test still negative (TPD=") + fmt("%.2e", tpd_min) +
               ")";
    }
    if (!inner_ok) msg += (msg.empty() ? "" : "; ") + std::string("inner Newton iteration stopped early (line search)");
    res.status = status;
    res.liquids = liquids_out;
    res.solids = solid_amounts;
    res.si = si;
    res.gibbs = F * scale;
    res.checks = ck;
    res.tpd_min = tpd_min;
    res.message = msg;
    res.tpd_nontrivial = tpd_nontriv;
    if (have_nc && tpd_min < -opt.tol_tpd) {
        res.has_near_critical = true;
        res.near_critical_tpd = nc_tpd;
        res.near_critical_dist = nc_dist;
    }
    if (gas_mode == 1) res = complete_evaporation(res, feed, rh, solids, p_gas, max_liquids, max_outer);
    return res;
}

PEResult PESolveImpl::complete_evaporation(PEResult res, const NamedValues& feed, double rh, const PESolids& solids,
                                           const NamedValues& p_gas, int max_liquids, int max_outer) {
    if (res.liquids.empty() || res.gas.empty()) return res;
    const StrVec& names = res.names;
    const int Nr = static_cast<int>(names.size());
    Vec liq_tot(Nr, 0.0);
    for (const auto& L : res.liquids)
        for (int i = 0; i < Nr; ++i) liq_tot[i] = liq_tot[i] + L.amounts[i];
    int nnr = 1;
    for (int i = 1; i < Nr; ++i) {
        bool is_ion = false;
        for (const auto& ii : ion_registry()) is_ion = is_ion || ii.key == names[i];
        if (!is_ion) ++nnr;
    }
    double ion_scale;
    {
        Vec t;
        for (int i = nnr; i < Nr; ++i) t.push_back(std::fabs(liq_tot[i]));
        ion_scale = np_sum(t);
        double gs = 0.0;
        for (const auto& kv : res.gas) gs += std::fabs(kv.second);
        ion_scale = ion_scale + gs;
    }
    for (const auto& gkv : res.gas) {
        const std::string& gk = gkv.first;
        const double g = gkv.second;
        if (g <= 0.0) continue;
        const Gas& gasd = gas(gk);
        for (const auto& in : gasd.ions) {
            const std::string& ion = in.first;
            const int nu = in.second;
            if (nu <= 0 || !contains(names, ion)) continue;
            double left = liq_tot[index_of(names, ion)];
            double sl = 0.0;
            for (const auto& skv : res.solids) {
                int c = 0;
                for (const auto& si : solid(skv.first).ions)
                    if (si.first == ion) c = si.second;
                sl += c * skv.second;
            }
            left = left + sl;
            if (left > 1e-9 * ion_scale) continue;
            const double extra = left / nu;
            const double release = g + extra;
            NamedValues new_feed = feed;
            for (const auto& i2 : gasd.ions) set_nv(new_feed, i2.first, lookup_nv(new_feed, i2.first, 0.0) - i2.second * release);
            set_nv(new_feed, ion, 0.0);
            for (auto& kv : new_feed)
                if (std::fabs(kv.second) < 1e-14 * py_max(1.0, ion_scale)) kv.second = 0.0;
            NamedValues rest;
            for (const auto& kv : p_gas)
                if (kv.first != gk) rest.push_back(kv);
            PEResult sub = pe.solve(new_feed, rh, solids, rest, {}, NaN, 1.0, max_liquids, max_outer, nullptr);
            bool ok_ions = true;
            for (const auto& i2 : gasd.ions)
                if (i2.first != ion && !contains(sub.names, i2.first)) ok_ions = false;
            for (const auto& kv : res.gas)
                if (kv.first != gk && !has_key(sub.gas, kv.first)) sub.gas.emplace_back(kv.first, 0.0);
            set_nv(sub.gas, gk, release + lookup_nv(sub.gas, gk, 0.0));
            set_nv(sub.p_gas, gk, lookup_nv(p_gas, gk, 0.0));
            set_nv(sub.checks, gk + "_fully_released", ok_ions ? 1.0 : 0.0);
            sub.message = (sub.message.empty() ? "" : sub.message + "; ") + ion + " left the particle completely as " +
                          gk + " (" + fmt("%.4g", release) + " mol)";
            return sub;
        }
    }
    return res;
}

// =====================================================================================================================
// PhaseEquilibrium
// =====================================================================================================================

PhaseEquilibrium::PhaseEquilibrium(const std::vector<Component>& organics, const StrVec& ions, double T_K,
                                   const std::string& k_mode, const std::optional<StrVec>& solid_keys,
                                   const std::string& speciation)
    : speciation_(speciation), organics_(organics), ions_(ions), solid_keys_(solid_keys), k_mode_(k_mode), T_(T_K) {
    if (speciation != "explicit" && speciation != "internal")
        throw std::invalid_argument("speciation must be 'explicit' or 'internal'");
    if (speciation == "explicit") {
        auto el = std::make_unique<ExplicitLiquid>(organics, ions);
        names_ = el->comp_names;
        E_ = el->E;
        lm_ = std::move(el);
    } else {
        lm_ = std::make_unique<InternalLiquid>(organics, ions);
        names_ = lm_->names;
    }
    sp_names_ = lm_->names;
    Nc_ = static_cast<int>(names_.size());
    N_ = lm_->N;
    z_ = lm_->z;
    if (E_.empty()) {
        E_.assign(Nc_, Vec(N_, 0.0));
        for (int i = 0; i < Nc_; ++i) E_[i][i] = 1.0;
    }
    reactive_.assign(N_, 0);
    if (N_ > Nc_) {
        for (int i = Nc_; i < N_; ++i) reactive_[i] = 1;
        for (int i = 0; i < Nc_; ++i)
            for (int j = Nc_; j < N_; ++j)
                if (E_[i][j] != 0.0) reactive_[i] = 1;
    }
    carbonate_ = contains(ions_, "CO3--");
    comp_free_.assign(Nc_, 0);
    if (carbonate_) comp_free_[index_of(names_, "H+")] = 1;
    if (!solid_keys_) {
        for (const Solid* s : solids_for_ions(ions_)) {
            if (s->n_oh && !carbonate_) continue;
            bool bad = false;
            for (const auto& in : s->ions)
                if (in.first == "HSO4-" || in.first == "HCO3-" || in.first == "OH-") bad = true;
            if (!bad) all_solids_.push_back(s);
        }
    } else {
        for (const auto& k : *solid_keys_) all_solids_.push_back(&solid(k));
    }
    const KMode mode = kmode_from_string(k_mode_);
    for (const Solid* s : all_solids_) lnk_[s->key] = s->ln_k(T_, mode);
}

PhaseEquilibrium::~PhaseEquilibrium() = default;

std::vector<std::string> PhaseEquilibrium::solid_keys() const {
    StrVec k;
    for (const Solid* s : all_solids_) k.push_back(s->key);
    return k;
}

long PhaseEquilibrium::n_eval() const {
    long n = lm_->n_eval;
    for (const auto& c : children_) n += c.second->n_eval();
    return n;
}
long PhaseEquilibrium::n_jac() const {
    long n = lm_->n_jac;
    for (const auto& c : children_) n += c.second->n_jac();
    return n;
}

void PhaseEquilibrium::set_inner(const std::string& method) {
    options.inner_method = method;
    for (auto& c : children_) c.second->set_inner(method);
}

PEResult PhaseEquilibrium::solve(const NamedValues& feed, double rh, const PESolids& solids, const NamedValues& p_gas,
                                 const NamedValues& gas_total, double n_air, double P_atm, int max_liquids,
                                 int max_outer, const PEInit* init) {
    auto once = [&](const PEInit* in, int ml) {
        return solve_once(feed, rh, solids, p_gas, gas_total, n_air, P_atm, ml, max_outer, in);
    };
    auto fallback = [&](const PEResult& res) {
        const std::string own = options.inner_method;
        std::set<std::string> tried{own};
        bool anyfree = false;
        for (char c : lm_->free) anyfree = anyfree || c;
        struct Restore {
            PhaseEquilibrium* p;
            std::string m;
            ~Restore() { p->set_inner(m); }
        } restore{this, own};
        for (const auto& method : std::vector<std::string>(options.fallback_inner)) {
            if (tried.count(method) || (method == "rand" && anyfree)) continue;
            tried.insert(method);
            set_inner(method);
            PEResult alt;
            try {
                alt = once(nullptr, max_liquids);
            } catch (const std::exception& e) {
                if (!is_value_error(e)) throw;   // (LinAlgError, FloatingPointError, ValueError)
                continue;
            }
            if (alt.status == "converged" || alt.status == "dry") {
                alt.message = (alt.message.empty() ? "" : alt.message + "; ") + "inner method " + method + " (fallback)";
                return alt;
            }
        }
        return res;
    };
    PEResult res = once(init, max_liquids);
    bool fell_back = false;
    if (res.status == "not_converged" && !options.fallback_inner.empty() && options.fallback_first) {
        res = fallback(res);
        fell_back = true;
    }
    if (init && res.status == "not_converged") {
        PEResult cold = once(nullptr, max_liquids);
        if (cold.status == "converged") {
            cold.message = (cold.message.empty() ? "" : cold.message + "; ") + "warm start discarded (not converged)";
            return cold;
        }
    }
    if (res.status == "not_converged" && options.liquid_exchange && 2 <= max_liquids &&
        max_liquids <= static_cast<int>(res.liquids.size()) && res.tpd_min < -options.tol_tpd) {
        PEResult alt = once(nullptr, max_liquids + 1);
        if (alt.status == "converged" && static_cast<int>(alt.liquids.size()) <= max_liquids) {
            alt.message = (alt.message.empty() ? "" : alt.message + "; ") + "liquid exchange";
            res = alt;
        }
    }
    if (res.status == "not_converged" && !options.fallback_inner.empty() && !fell_back) res = fallback(res);
    return res;
}

PEResult PhaseEquilibrium::solve_once(const NamedValues& feed, double rh, const PESolids& solids_in,
                                      const NamedValues& p_gas, const NamedValues& gas_total, double n_air,
                                      double P_atm, int max_liquids, int max_outer, const PEInit* init) {
    if (!(0.0 < rh && rh < 1.0)) throw std::invalid_argument("rh must be in (0, 1)");
    const NamedValues& gk = !p_gas.empty() ? p_gas : gas_total;
    std::set<std::string> present;
    for (const auto& kv : feed)
        if (kv.second != 0.0) present.insert(kv.first);
    for (const auto& kv : gk) {
        bool known = false;
        for (const auto& g : gases()) known = known || g.key == kv.first;
        if (known)
            for (const auto& in : gas(kv.first).ions) present.insert(in.first);
    }
    if (!gas_total.empty())
        for (const auto& kv : gas_total)
            if (kv.second > 0)
                for (const auto& in : gas(kv.first).ions) present.insert(in.first);
    if (present.count("CO3--") && contains(ions_, "H+")) present.insert("H+");
    std::vector<Component> orgs;
    for (const auto& c : organics_)
        if (present.count(c.name)) orgs.push_back(c);
    StrVec ions_kept;
    for (const auto& i : ions_)
        if (present.count(i)) ions_kept.push_back(i);
    if (orgs.size() < organics_.size() || ions_kept.size() < ions_.size()) {
        if (ions_kept.empty() && orgs.empty()) throw std::invalid_argument("empty feed");
        StrVec onames;
        for (const auto& c : orgs) onames.push_back(c.name);
        const auto key = std::make_pair(onames, ions_kept);
        if (!children_.count(key)) {
            std::optional<StrVec> sk;
            if (solid_keys_) {
                StrVec v;
                for (const auto& k : *solid_keys_) {
                    bool sub = true;
                    for (const auto& in : solid(k).ions) sub = sub && contains(ions_kept, in.first);
                    if (sub) v.push_back(k);
                }
                sk = v;
            }
            auto child = std::make_unique<PhaseEquilibrium>(orgs, ions_kept, T_, k_mode_, sk, speciation_);
            PEOptions& co = child->options;
            const PEOptions& o = options;
            co.tol_tpd = o.tol_tpd;
            co.trace_tol = o.trace_tol;
            co.seed_fractions = o.seed_fractions;
            co.hess_scheme = o.hess_scheme;
            co.hess_reuse_tol = o.hess_reuse_tol;
            co.tpd_hess_reuse_tol = o.tpd_hess_reuse_tol;
            co.tpd_method = o.tpd_method;
            co.inner_method = o.inner_method;
            co.si_tol = o.si_tol;
            co.fallback_inner = o.fallback_inner;
            co.tpd_min_water = o.tpd_min_water;
            co.liquid_exchange = o.liquid_exchange;
            co.seed_method = o.seed_method;
            co.tpd_early_stop = o.tpd_early_stop;
            co.newton_mu0 = o.newton_mu0;
            co.newton_mu_factor = o.newton_mu_factor;
            co.newton_mu_min = o.newton_mu_min;
            PhaseEquilibrium* parent = this;
            child->interrupt = [parent]() { return parent->interrupt && parent->interrupt(); };
            children_[key] = std::move(child);
        }
        NamedValues sub_feed;
        for (const auto& kv : feed)
            if (present.count(kv.first)) sub_feed.push_back(kv);
        PESolids sol = solids_in;
        if (sol.kind == PESolids::Kind::List) {
            StrVec v;
            for (const auto& k : sol.keys) {
                bool sub = true;
                for (const auto& in : solid(k).ions) sub = sub && contains(ions_kept, in.first);
                if (sub) v.push_back(k);
            }
            if (v.empty())
                sol = PESolids{PESolids::Kind::None, {}};
            else
                sol.keys = v;
        }
        PEResult res = children_[key]->solve(sub_feed, rh, sol, p_gas, gas_total, n_air, P_atm, max_liquids, max_outer,
                                             init);
        StrVec dropped;
        for (size_t i = 1; i < names_.size(); ++i)
            if (!contains(res.names, names_[i])) dropped.push_back(names_[i]);
        res.message = (res.message.empty() ? "" : res.message + "; ") + "species absent from the problem: " +
                      py_list_repr(dropped);
        return res;
    }
    PESolveImpl impl(*this);
    return impl.run(feed, rh, solids_in, p_gas, gas_total, n_air, P_atm, max_liquids, max_outer, init);
}

PEInit PEInit::from(const PEResult& r) {
    PEInit in;
    in.names = r.names;
    in.T_K = r.T_K;
    for (const auto& L : r.liquids) in.liquids.push_back(L.species_amounts.empty() ? L.amounts : L.species_amounts);
    in.solids = r.solids;
    in.gas = r.gas;
    return in;
}

std::vector<PEResult> PhaseEquilibrium::rh_scan(const NamedValues& feed, const std::vector<double>& rh_grid, bool warm,
                                                const PESolids& solids, const NamedValues& p_gas,
                                                const NamedValues& gas_total, double n_air, double P_atm,
                                                int max_liquids, int max_outer) {
    std::vector<PEResult> out;
    std::optional<PEInit> prev;
    for (double rh : rh_grid) {
        PEResult res = solve(feed, rh, solids, p_gas, gas_total, n_air, P_atm, max_liquids, max_outer,
                             (warm && prev) ? &*prev : nullptr);
        if (!res.liquids.empty())
            prev = PEInit::from(res);
        else
            prev.reset();
        out.push_back(std::move(res));
    }
    return out;
}

std::vector<PEResult> PhaseEquilibrium::drying_path(const NamedValues& feed, std::vector<double> rh_grid,
                                                    double default_ln_s_crit,
                                                    const std::map<std::string, double>& ln_s_crit, bool warm,
                                                    const NamedValues& p_gas, const NamedValues& gas_total,
                                                    double n_air, double P_atm, int max_liquids, int max_outer) {
    auto crit = [&](const std::string& k) {
        const auto it = ln_s_crit.find(k);
        return it != ln_s_crit.end() ? it->second : default_ln_s_crit;
    };
    std::stable_sort(rh_grid.begin(), rh_grid.end(), [](double a, double b) { return a > b; });
    StrVec enabled;
    std::vector<PEResult> out;
    std::optional<PEResult> prev;
    const auto as_init = &PEInit::from;
    for (double rh : rh_grid) {
        PESolids s = enabled.empty() ? PESolids{PESolids::Kind::None, {}} : PESolids{PESolids::Kind::List, enabled};
        PEInit pin;
        if (warm && prev) pin = as_init(*prev);
        PEResult res = solve(feed, rh, s, p_gas, gas_total, n_air, P_atm, max_liquids, max_outer,
                             (warm && prev) ? &pin : nullptr);
        StrVec nw;
        for (const auto& kv : res.si)
            if (!contains(enabled, kv.first) && kv.second > crit(kv.first)) nw.push_back(kv.first);
        if (!nw.empty()) {
            enabled.insert(enabled.end(), nw.begin(), nw.end());
            PEInit rin = as_init(res);
            res = solve(feed, rh, PESolids{PESolids::Kind::List, enabled}, p_gas, gas_total, n_air, P_atm, max_liquids,
                        max_outer, warm ? &rin : nullptr);
        }
        res.message = "enabled solids: " + py_list_repr(enabled);
        out.push_back(res);
        if (res.status == "converged" || res.status == "not_converged")
            prev = res;
        else
            prev.reset();
    }
    return out;
}

}  // namespace aiomfac
