// Port of aiomfac_py.lle (interior-point LLE, JOTA-2). The order of operations follows the Python code.
#include "aiomfac/lle.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <Eigen/Dense>

#include "aiomfac/activity_model.hpp"

namespace aiomfac {

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;

constexpr double kDelta = 0.1;        // barrier-reduction factor (JOTA-2 Sec. 3.2)
constexpr double kTauSafety = 0.995;  // fraction-to-the-boundary safety factor

double sum_of(const double* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += v[i];
    return s;
}

/// minimum-norm least-squares solution of A x = b with numerical rank cutoff eps * max(m, n), as
/// numpy.linalg.lstsq(A, b, rcond=None). A complete orthogonal decomposition (column-pivoted QR) is used rather than
/// an SVD: the KKT matrices here have condition numbers up to ~1e17 (rows scaled by theta/y with y ~ 1e-6), and on
/// them Eigen's SVDs lose ~1e-4 absolute accuracy while the COD stays at round-off of the exact (60-digit) solution,
/// closer to it than LAPACK's gelsd that numpy calls.
VectorXd lstsq(const MatrixXd& A, const VectorXd& b) {
    Eigen::CompleteOrthogonalDecomposition<MatrixXd> cod(A);
    cod.setThreshold(std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(A.rows(), A.cols())));
    return cod.solve(b);
}

double fraction_to_boundary(const double* vals, const double* steps, int n, double safety = kTauSafety) {
    double tau = 1.0;
    for (int i = 0; i < n; ++i)
        if (steps[i] < 0.0) tau = std::min(tau, -safety * vals[i] / steps[i]);
    return std::max(tau, 0.0);
}

double norm2(const double* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += v[i] * v[i];
    return std::sqrt(s);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// AiomfacGFE
// ---------------------------------------------------------------------------------------------------------------

AiomfacGFE::AiomfacGFE(const std::vector<Component>& components, double T_K)
    : n_(static_cast<int>(components.size())), T_(T_K), model_(std::make_unique<ActivityModel>(components)) {
    for (const auto& c : components) {
        bool all_ions = true;
        for (const auto& sg : c.subgroups) all_ions = all_ions && sg.first > 200;
        electrolyte_.push_back(all_ions);
    }
    xhat_.resize(n_);
    gp_.resize(n_);
    gm_.resize(n_);
    xp_.resize(n_);
}

AiomfacGFE::~AiomfacGFE() = default;

void AiomfacGFE::activities(const double* x, double* a) {
    const double s = sum_of(x, n_);
    std::vector<double> xhat(n_);
    for (int i = 0; i < n_; ++i) xhat[i] = x[i] / s;
    ActivityTerms r = model_->evaluate(xhat, T_, Basis::Mole);
    const std::vector<int>& idx = model_->orig_index();
    const int na = static_cast<int>(r.activity.size());
    if (static_cast<int>(idx.size()) == n_) {
        for (int i = 0; i < n_; ++i) {
            int k = idx[i] < 0 ? idx[i] + na : idx[i];   // numpy indexing semantics
            a[i] = r.activity.at(k);
        }
    } else {
        if (na < n_) throw std::runtime_error("AiomfacGFE: fewer activities than components");
        for (int i = 0; i < n_; ++i) a[i] = r.activity[i];
    }
}

double AiomfacGFE::g(const double* x) {
    const double s = sum_of(x, n_);
    for (int i = 0; i < n_; ++i) xhat_[i] = x[i] / s;
    std::vector<double> a(n_);
    activities(xhat_.data(), a.data());
    double out = 0.0;
    for (int i = 0; i < n_; ++i) out += x[i] * std::log(std::max(a[i], 1.0e-300));
    return out;
}

void AiomfacGFE::grad(const double* x, double* out) {
    activities(x, out);
    for (int i = 0; i < n_; ++i) out[i] = std::log(std::max(out[i], 1.0e-300));
}

void AiomfacGFE::hess(const double* x, double* H, double h) {
    const int n = n_;
    std::vector<double> steps(n);
    for (int i = 0; i < n; ++i)
        steps[i] = std::min(h * std::max(std::fabs(x[i]), 1.0), 0.4 * std::max(x[i], 1.0e-12));
    std::vector<double> J(n * n);
    for (int j = 0; j < n; ++j) {
        std::copy(x, x + n, xp_.begin());
        xp_[j] += steps[j];
        grad(xp_.data(), gp_.data());
        std::copy(x, x + n, xp_.begin());
        xp_[j] -= steps[j];
        grad(xp_.data(), gm_.data());
        for (int i = 0; i < n; ++i) J[i * n + j] = (gp_[i] - gm_[i]) / (2.0 * steps[j]);
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) H[i * n + j] = 0.5 * (J[i * n + j] + J[j * n + i]);
}

// ---------------------------------------------------------------------------------------------------------------
// interior-point / active-set solver (JOTA-2 Table 1)
// ---------------------------------------------------------------------------------------------------------------

namespace {

struct Iterate {
    int pi = 0, ns = 0;
    std::vector<double> y, X, zeta, lam, theta;   // X row-major (pi x ns)
};

struct Step {
    std::vector<double> p_y, p_X, p_zeta, p_lam, p_theta;
};

/// one Newton step on the unreduced barrier KKT system, JOTA-2 eq. (22)-(25)
Step newton_step(GibbsEnergyFunction& gfe, const Iterate& it, double nu, const std::vector<double>& b) {
    const int pi = it.pi, ns = it.ns;
    std::vector<double> g_a(pi), grad_a(pi * ns), hess_a(pi * ns * ns);
    for (int a = 0; a < pi; ++a) {
        const double* xa = &it.X[a * ns];
        g_a[a] = gfe.g(xa);
        gfe.grad(xa, &grad_a[a * ns]);
        gfe.hess(xa, &hess_a[a * ns * ns]);
    }
    const int per = ns + 2;
    const int n_unk = pi * per + ns, n_eq = pi * per + ns;
    MatrixXd A = MatrixXd::Zero(n_eq, n_unk);
    VectorXd rhs = VectorXd::Zero(n_eq);
    auto col_x = [&](int a) { return a * per; };
    auto col_y = [&](int a) { return a * per + ns; };
    auto col_zeta = [&](int a) { return a * per + ns + 1; };
    const int col_lam = pi * per;
    int row = 0;
    for (int a = 0; a < pi; ++a) {
        const double ya = it.y[a];
        const double* ga = &grad_a[a * ns];
        const double* Ha = &hess_a[a * ns * ns];
        const double* xa = &it.X[a * ns];
        // eq (22): ns rows
        for (int i = 0; i < ns; ++i) {
            for (int j = 0; j < ns; ++j) A(row + i, col_x(a) + j) = ya * Ha[i * ns + j];
            A(row + i, col_y(a)) = ga[i] + it.lam[i];
            A(row + i, col_zeta(a)) = 1.0;
            A(row + i, col_lam + i) = ya;
            rhs(row + i) = -ya * ga[i] - ya * it.lam[i] - it.zeta[a] * 1.0;
        }
        row += ns;
        // eq (23): 1 row
        double xl = 0.0;
        for (int j = 0; j < ns; ++j) {
            A(row, col_x(a) + j) = ga[j] + it.lam[j];
            A(row, col_lam + j) = xa[j];
            xl += xa[j] * it.lam[j];
        }
        A(row, col_y(a)) = it.theta[a] / ya;
        rhs(row) = -g_a[a] - xl + nu / ya;
        ++row;
        // eq (24): 1 row
        for (int j = 0; j < ns; ++j) A(row, col_x(a) + j) = 1.0;
        rhs(row) = 1.0 - sum_of(xa, ns);
        ++row;
    }
    // eq (25): ns rows (mass balance)
    const int r0 = row;
    std::vector<double> yx(ns, 0.0);
    for (int a = 0; a < pi; ++a) {
        for (int i = 0; i < ns; ++i) {
            A(r0 + i, col_x(a) + i) = it.y[a];
            A(r0 + i, col_y(a)) = it.X[a * ns + i];
        }
    }
    for (int i = 0; i < ns; ++i) {
        double s = 0.0;
        for (int a = 0; a < pi; ++a) s += it.y[a] * it.X[a * ns + i];
        rhs(r0 + i) = b[i] - s;
    }
    const VectorXd sol = lstsq(A, rhs);
    Step st;
    st.p_y.resize(pi);
    st.p_X.resize(pi * ns);
    st.p_zeta.resize(pi);
    st.p_lam.resize(ns);
    st.p_theta.resize(pi);
    for (int a = 0; a < pi; ++a) {
        for (int j = 0; j < ns; ++j) st.p_X[a * ns + j] = sol(col_x(a) + j);
        st.p_y[a] = sol(col_y(a));
        st.p_zeta[a] = sol(col_zeta(a));
    }
    for (int j = 0; j < ns; ++j) st.p_lam[j] = sol(col_lam + j);
    for (int a = 0; a < pi; ++a)
        st.p_theta[a] = nu / it.y[a] - it.theta[a] - (it.theta[a] / it.y[a]) * st.p_y[a];
    return st;
}

/// JOTA-2 Sec. 3.3: n_s phases at perturbed pure-component vertices (electrolyte vertices capped)
Iterate init_phase_simplex(GibbsEnergyFunction& gfe, const std::vector<double>& b, double eps,
                           double electrolyte_cap = 0.25) {
    const int ns = gfe.n_species();
    Iterate it;
    it.pi = ns;
    it.ns = ns;
    it.X.assign(ns * ns, eps / (ns - 1));
    for (int a = 0; a < ns; ++a) it.X[a * ns + a] = 1.0 - eps;
    const std::vector<bool> electro = gfe.is_electrolyte();
    for (int a = 0; a < ns; ++a) {
        if (!electro[a]) continue;
        it.X[a * ns + a] = electrolyte_cap;
        const double other = 1.0 - electrolyte_cap;
        for (int j = 0; j < ns; ++j)
            if (j != a) it.X[a * ns + j] = other / (ns - 1);
    }
    // barycentric coordinates of b: least squares [X0^T; 1...1] y = [b; 1]
    MatrixXd M(ns + 1, ns);
    VectorXd rb(ns + 1);
    for (int i = 0; i < ns; ++i) {
        for (int a = 0; a < ns; ++a) M(i, a) = it.X[a * ns + i];
        rb(i) = b[i];
    }
    for (int a = 0; a < ns; ++a) M(ns, a) = 1.0;
    rb(ns) = 1.0;
    VectorXd y0 = lstsq(M, rb);
    it.y.resize(ns);
    for (int a = 0; a < ns; ++a) it.y[a] = std::max(y0(a), 1.0e-6);
    const double ys = sum_of(it.y.data(), ns);
    for (int a = 0; a < ns; ++a) it.y[a] /= ys;

    std::vector<double> grads(ns * ns);
    for (int a = 0; a < ns; ++a) gfe.grad(&it.X[a * ns], &grads[a * ns]);
    it.lam.assign(ns, 0.0);
    for (int j = 0; j < ns; ++j) {
        double s = 0.0;
        for (int a = 0; a < ns; ++a) s += grads[a * ns + j];
        it.lam[j] = -(s / ns);
    }
    it.zeta.resize(ns);
    for (int a = 0; a < ns; ++a) {
        double s = 0.0;
        for (int j = 0; j < ns; ++j) s += it.y[a] * (grads[a * ns + j] + it.lam[j]);
        it.zeta[a] = -(s / ns);
    }
    return it;
}

}  // namespace

PhaseSplitResult solve_pep_gfe(GibbsEnergyFunction& gfe, const std::vector<double>& b_in, const PepOptions& opt) {
    const int ns = gfe.n_species();
    if (static_cast<int>(b_in.size()) != ns) throw std::invalid_argument("solve_pep: b must have n_species entries");
    std::vector<double> b(b_in);
    const double bs = sum_of(b.data(), ns);
    for (double& v : b) v /= bs;

    Iterate it = init_phase_simplex(gfe, b, opt.eps_init);
    double nu = 1.0;
    it.theta.resize(it.pi);
    for (int a = 0; a < it.pi; ++a) it.theta[a] = nu / it.y[a];
    int n_active = it.pi;

    bool converged = false;
    int n_iter = 0;
    for (int k = 0; k < opt.max_outer; ++k) {
        n_iter = k + 1;
        if (n_active == 1) {
            converged = true;
            break;
        }
        const int pi = it.pi;
        Step st = newton_step(gfe, it, nu, b);
        double tau = fraction_to_boundary(it.y.data(), st.p_y.data(), pi);
        tau = std::min(tau, fraction_to_boundary(it.theta.data(), st.p_theta.data(), pi));
        tau = std::min(tau, fraction_to_boundary(it.X.data(), st.p_X.data(), pi * ns));
        tau = std::max(tau, 1.0e-4);

        for (int a = 0; a < pi; ++a) it.y[a] = it.y[a] + tau * st.p_y[a];
        for (int i = 0; i < pi * ns; ++i) it.X[i] = std::max(it.X[i] + tau * st.p_X[i], 1.0e-10);
        for (int a = 0; a < pi; ++a) {
            const double s = sum_of(&it.X[a * ns], ns);
            if (s > 0)
                for (int j = 0; j < ns; ++j) it.X[a * ns + j] /= s;
        }
        for (int a = 0; a < pi; ++a) it.zeta[a] = it.zeta[a] + tau * st.p_zeta[a];
        for (int j = 0; j < ns; ++j) it.lam[j] = it.lam[j] + tau * st.p_lam[j];
        for (int a = 0; a < pi; ++a) it.theta[a] = std::max(it.theta[a] + tau * st.p_theta[a], 1.0e-12);

        // active-set pruning: permanent deactivation of vanished phases
        bool all_keep = true;
        for (int a = 0; a < pi; ++a) all_keep = all_keep && it.y[a] >= opt.eps_y;
        if (!all_keep) {
            Iterate nx;
            nx.ns = ns;
            nx.lam = it.lam;
            for (int a = 0; a < pi; ++a) {
                if (!(it.y[a] >= opt.eps_y)) continue;
                nx.y.push_back(it.y[a]);
                nx.zeta.push_back(it.zeta[a]);
                nx.theta.push_back(it.theta[a]);
                nx.X.insert(nx.X.end(), it.X.begin() + a * ns, it.X.begin() + (a + 1) * ns);
            }
            nx.pi = static_cast<int>(nx.y.size());
            const double ys = sum_of(nx.y.data(), nx.pi);
            for (double& v : nx.y) v /= ys;
            it = std::move(nx);
            n_active = it.pi;
        }

        double m = 0.0;
        for (int a = 0; a < it.pi; ++a) {
            const double ty = it.theta[a] * it.y[a];
            m += ty * ty;
        }
        nu = kDelta * (m / it.pi);
        const double step_size = norm2(st.p_y.data(), pi) + norm2(st.p_X.data(), pi * ns);
        if (opt.verbose) {
            std::printf("iter %3d  phases=%d  nu=%.3e  step=%.3e  tau=%.6e  y=", n_iter, n_active, nu, step_size, tau);
            for (double v : it.y) std::printf(" %.6e", v);
            std::printf("\n");
        }
        if (nu < opt.tol && step_size < std::sqrt(opt.tol)) {
            converged = true;
            break;
        }
    }

    // merge near-duplicate phases
    std::vector<double> y = it.y, X = it.X;
    int np_ = it.pi;
    if (n_active > 1) {
        std::vector<int> keep;
        for (int a = 0; a < np_; ++a) {
            int dup = -1;
            for (int kk : keep) {
                double d = 0.0;
                for (int j = 0; j < ns; ++j) {
                    const double t = X[a * ns + j] - X[kk * ns + j];
                    d += t * t;
                }
                if (std::sqrt(d) < opt.merge_tol) {
                    dup = kk;
                    break;
                }
            }
            if (dup < 0)
                keep.push_back(a);
            else
                y[dup] += y[a];
        }
        std::vector<double> y2, X2;
        for (int kk : keep) {
            y2.push_back(y[kk]);
            X2.insert(X2.end(), X.begin() + kk * ns, X.begin() + (kk + 1) * ns);
        }
        const double ys = sum_of(y2.data(), static_cast<int>(y2.size()));
        for (double& v : y2) v /= ys;
        y = std::move(y2);
        X = std::move(X2);
        np_ = static_cast<int>(y.size());
    }
    PhaseSplitResult r;
    r.n_phases = np_;
    r.n_species = ns;
    r.y = std::move(y);
    r.x = std::move(X);
    r.converged = converged;
    r.n_outer_iter = n_iter;
    r.nu_final = nu;
    return r;
}

PhaseSplitResult solve_pep(const std::vector<Component>& components, const std::vector<double>& b, double T_K,
                           const PepOptions& opt) {
    AiomfacGFE gfe(components, T_K);
    return solve_pep_gfe(gfe, b, opt);
}

}  // namespace aiomfac
