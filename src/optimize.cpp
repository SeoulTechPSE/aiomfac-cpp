// Ports of scipy.optimize.brentq and least_squares(method="trf") with bounds (SciPy 1.15). Names and the order of
// operations follow the SciPy sources so that the two can be read side by side.
#include "aiomfac/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Dense>

namespace aiomfac {

// ---------------------------------------------------------------------------------------------------------------
// brentq (scipy/optimize/Zeros/brentq.c)
// ---------------------------------------------------------------------------------------------------------------

BrentqResult brentq(const std::function<double(double)>& f, double xa, double xb, double xtol, double rtol,
                    int iter) {
    BrentqResult r;
    double xpre = xa, xcur = xb;
    double xblk = 0., fblk = 0., spre = 0., scur = 0.;
    double fpre = f(xpre), fcur = f(xcur);
    r.function_calls = 2;
    if (fpre == 0) {
        r.root = xpre;
        r.converged = true;
        return r;
    }
    if (fcur == 0) {
        r.root = xcur;
        r.converged = true;
        return r;
    }
    if (std::signbit(fpre) == std::signbit(fcur)) throw std::invalid_argument("brentq: f(a) and f(b) must have different signs");
    for (int i = 0; i < iter; ++i) {
        r.iterations = i + 1;
        if (fpre != 0 && fcur != 0 && std::signbit(fpre) != std::signbit(fcur)) {
            xblk = xpre;
            fblk = fpre;
            spre = scur = xcur - xpre;
        }
        if (std::fabs(fblk) < std::fabs(fcur)) {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        const double delta = (xtol + rtol * std::fabs(xcur)) / 2;
        const double sbis = (xblk - xcur) / 2;
        if (fcur == 0 || std::fabs(sbis) < delta) {
            r.root = xcur;
            r.converged = true;
            return r;
        }
        if (std::fabs(spre) > delta && std::fabs(fcur) < std::fabs(fpre)) {
            double stry;
            if (xpre == xblk) {
                stry = -fcur * (xcur - xpre) / (fcur - fpre);   // interpolate
            } else {
                const double dpre = (fpre - fcur) / (xpre - xcur);   // extrapolate
                const double dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            }
            if (2 * std::fabs(stry) < std::min(std::fabs(spre), 3 * std::fabs(sbis) - delta)) {
                spre = scur;   // good short step
                scur = stry;
            } else {
                spre = sbis;   // bisect
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if (std::fabs(scur) > delta)
            xcur += scur;
        else
            xcur += (sbis > 0 ? delta : -delta);
        fcur = f(xcur);
        ++r.function_calls;
    }
    r.root = xcur;
    return r;
}

// ---------------------------------------------------------------------------------------------------------------
// least_squares(method="trf") with bounds
// ---------------------------------------------------------------------------------------------------------------

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using Vec = std::vector<double>;
constexpr double EPS = std::numeric_limits<double>::epsilon();
const double INF = std::numeric_limits<double>::infinity();

VectorXd ev(const Vec& v) { return Eigen::Map<const VectorXd>(v.data(), static_cast<Eigen::Index>(v.size())); }
Vec sv(const VectorXd& v) { return Vec(v.data(), v.data() + v.size()); }

double norm(const VectorXd& v) { return std::sqrt(v.dot(v)); }
double norm_inf(const VectorXd& v) { return v.size() ? v.cwiseAbs().maxCoeff() : 0.0; }

bool in_bounds(const VectorXd& x, const VectorXd& lb, const VectorXd& ub) {
    for (Eigen::Index i = 0; i < x.size(); ++i)
        if (!(x[i] >= lb[i] && x[i] <= ub[i])) return false;
    return true;
}

/// (min_step, hits): hits[i] = sign(s_i) where the step to the bound equals min_step, else 0
double step_size_to_bound(const VectorXd& x, const VectorXd& s, const VectorXd& lb, const VectorXd& ub,
                          std::vector<int>* hits) {
    const Eigen::Index n = x.size();
    std::vector<double> steps(n, INF);
    for (Eigen::Index i = 0; i < n; ++i)
        if (s[i] != 0) steps[i] = std::max((lb[i] - x[i]) / s[i], (ub[i] - x[i]) / s[i]);
    double min_step = INF;
    for (double v : steps) min_step = std::min(min_step, v);
    if (hits) {
        hits->assign(n, 0);
        for (Eigen::Index i = 0; i < n; ++i)
            if (steps[i] == min_step) (*hits)[i] = (s[i] > 0) - (s[i] < 0);
    }
    return min_step;
}

/// t1 <= t2 with ||x + t s|| = Delta
std::pair<double, double> intersect_trust_region(const VectorXd& x, const VectorXd& s, double Delta) {
    const double a = s.dot(s);
    if (a == 0) throw std::runtime_error("least_squares: `s` is zero.");
    const double b = x.dot(s);
    const double c = x.dot(x) - Delta * Delta;
    if (c > 0) throw std::runtime_error("least_squares: `x` is not within the trust region.");
    const double d = std::sqrt(b * b - a * c);
    const double q = -(b + std::copysign(d, b));
    const double t1 = q / a, t2 = c / q;
    return t1 < t2 ? std::make_pair(t1, t2) : std::make_pair(t2, t1);
}

/// a, b (and c if s0) of the 1-d quadratic f(t) = a t^2 + b t + c along s from s0
void build_quadratic_1d(const MatrixXd& J, const VectorXd& g, const VectorXd& s, const VectorXd& diag,
                        const VectorXd* s0, double& a, double& b, double& c) {
    const VectorXd v = J * s;
    a = v.dot(v);
    a += (s.array() * diag.array()).matrix().dot(s);
    a *= 0.5;
    b = g.dot(s);
    c = 0.0;
    if (s0) {
        const VectorXd u = J * (*s0);
        b += u.dot(v);
        c = 0.5 * u.dot(u) + g.dot(*s0);
        b += (s0->array() * diag.array()).matrix().dot(s);
        c += 0.5 * (s0->array() * diag.array()).matrix().dot(*s0);
    }
}

std::pair<double, double> minimize_quadratic_1d(double a, double b, double lb, double ub, double c = 0) {
    double t[3] = {lb, ub, 0.0};
    int nt = 2;
    if (a != 0) {
        const double extremum = -0.5 * b / a;
        if (lb < extremum && extremum < ub) t[nt++] = extremum;
    }
    double y[3];
    for (int k = 0; k < nt; ++k) y[k] = t[k] * (a * t[k] + b) + c;
    // numpy.argmin: the first NaN if there is one, else the first minimum
    int imin = 0;
    for (int k = 0; k < nt; ++k)
        if (std::isnan(y[k])) return {t[k], y[k]};
    for (int k = 1; k < nt; ++k)
        if (y[k] < y[imin]) imin = k;
    const double ymin = y[imin];
    return {t[imin], ymin};
}

double evaluate_quadratic(const MatrixXd& J, const VectorXd& g, const VectorXd& s, const VectorXd& diag) {
    const VectorXd Js = J * s;
    double q = Js.dot(Js);
    q += (s.array() * diag.array()).matrix().dot(s);
    const double l = s.dot(g);
    return 0.5 * q + l;
}

std::vector<int> find_active_constraints(const VectorXd& x, const VectorXd& lb, const VectorXd& ub, double rtol) {
    const Eigen::Index n = x.size();
    std::vector<int> active(n, 0);
    if (rtol == 0) {
        for (Eigen::Index i = 0; i < n; ++i) {
            if (x[i] <= lb[i]) active[i] = -1;
            if (x[i] >= ub[i]) active[i] = 1;
        }
        return active;
    }
    for (Eigen::Index i = 0; i < n; ++i) {
        const double lower_dist = x[i] - lb[i], upper_dist = ub[i] - x[i];
        const double lt = rtol * std::max(1.0, std::fabs(lb[i])), ut = rtol * std::max(1.0, std::fabs(ub[i]));
        if (std::isfinite(lb[i]) && lower_dist <= std::min(upper_dist, lt)) active[i] = -1;
        if (std::isfinite(ub[i]) && upper_dist <= std::min(lower_dist, ut)) active[i] = 1;
    }
    return active;
}

VectorXd make_strictly_feasible(const VectorXd& x, const VectorXd& lb, const VectorXd& ub, double rstep = 1e-10) {
    VectorXd x_new = x;
    const std::vector<int> active = find_active_constraints(x, lb, ub, rstep);
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        if (rstep == 0) {
            if (active[i] == -1) x_new[i] = std::nextafter(lb[i], ub[i]);
            if (active[i] == 1) x_new[i] = std::nextafter(ub[i], lb[i]);
        } else {
            if (active[i] == -1) x_new[i] = lb[i] + rstep * std::max(1.0, std::fabs(lb[i]));
            if (active[i] == 1) x_new[i] = ub[i] - rstep * std::max(1.0, std::fabs(ub[i]));
        }
    }
    for (Eigen::Index i = 0; i < x.size(); ++i)
        if (x_new[i] < lb[i] || x_new[i] > ub[i]) x_new[i] = 0.5 * (lb[i] + ub[i]);
    return x_new;
}

void CL_scaling_vector(const VectorXd& x, const VectorXd& g, const VectorXd& lb, const VectorXd& ub, VectorXd& v,
                       VectorXd& dv) {
    const Eigen::Index n = x.size();
    v = VectorXd::Ones(n);
    dv = VectorXd::Zero(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (g[i] < 0 && std::isfinite(ub[i])) {
            v[i] = ub[i] - x[i];
            dv[i] = -1;
        }
        if (g[i] > 0 && std::isfinite(lb[i])) {
            v[i] = x[i] - lb[i];
            dv[i] = 1;
        }
    }
}

int check_termination(double dF, double F, double dx_norm, double x_norm, double ratio, double ftol, double xtol) {
    const bool ftol_satisfied = dF < ftol * F && ratio > 0.25;
    const bool xtol_satisfied = dx_norm < xtol * (xtol + x_norm);
    if (ftol_satisfied && xtol_satisfied) return 4;
    if (ftol_satisfied) return 2;
    if (xtol_satisfied) return 3;
    return -1;
}

std::pair<double, double> update_tr_radius(double Delta, double actual_reduction, double predicted_reduction,
                                           double step_norm, bool bound_hit) {
    double ratio;
    if (predicted_reduction > 0)
        ratio = actual_reduction / predicted_reduction;
    else if (predicted_reduction == actual_reduction && actual_reduction == 0)
        ratio = 1;
    else
        ratio = 0;
    if (ratio < 0.25)
        Delta = 0.25 * step_norm;
    else if (ratio > 0.75 && bound_hit)
        Delta *= 2.0;
    return {Delta, ratio};
}

/// solve_lsq_trust_region: returns p, updates alpha
VectorXd solve_lsq_trust_region(Eigen::Index n, Eigen::Index m, const VectorXd& uf, const VectorXd& s,
                                const MatrixXd& V, double Delta, double& alpha_io, double rtol = 0.01,
                                int max_iter = 10) {
    const VectorXd suf = s.cwiseProduct(uf);
    auto phi_and_derivative = [&](double alpha, double& phi, double& phi_prime) {
        const VectorXd denom = s.array().square() + alpha;
        const double p_norm = norm((suf.array() / denom.array()).matrix());
        phi = p_norm - Delta;
        phi_prime = -(suf.array().square() / denom.array().cube()).sum() / p_norm;
    };
    bool full_rank;
    if (m >= n) {
        const double threshold = EPS * static_cast<double>(m) * s[0];
        full_rank = s[n - 1] > threshold;
    } else {
        full_rank = false;
    }
    if (full_rank) {
        const VectorXd p = -V * (uf.array() / s.array()).matrix();
        if (norm(p) <= Delta) {
            alpha_io = 0.0;
            return p;
        }
    }
    double alpha_upper = norm(suf) / Delta, alpha_lower;
    if (full_rank) {
        double phi, phi_prime;
        phi_and_derivative(0.0, phi, phi_prime);
        alpha_lower = -phi / phi_prime;
    } else {
        alpha_lower = 0.0;
    }
    const double initial_alpha = alpha_io;
    double alpha;
    if (!full_rank && initial_alpha == 0)
        alpha = std::max(0.001 * alpha_upper, std::sqrt(alpha_lower * alpha_upper));
    else
        alpha = initial_alpha;
    for (int it = 0; it < max_iter; ++it) {
        if (alpha < alpha_lower || alpha > alpha_upper)
            alpha = std::max(0.001 * alpha_upper, std::sqrt(alpha_lower * alpha_upper));
        double phi, phi_prime;
        phi_and_derivative(alpha, phi, phi_prime);
        if (phi < 0) alpha_upper = alpha;
        const double ratio = phi / phi_prime;
        alpha_lower = std::max(alpha_lower, alpha - ratio);
        alpha -= (phi + Delta) * ratio / Delta;
        if (std::fabs(phi) < rtol * Delta) break;
    }
    VectorXd p = -V * (suf.array() / (s.array().square() + alpha)).matrix();
    p *= Delta / norm(p);
    alpha_io = alpha;
    return p;
}

/// select_step of the trust-region reflective algorithm; returns the step (and its scaled version) and the
/// predicted reduction
void select_step(const VectorXd& x, const MatrixXd& J_h, const VectorXd& diag_h, const VectorXd& g_h, VectorXd p,
                 VectorXd p_h, const VectorXd& d, double Delta, const VectorXd& lb, const VectorXd& ub, double theta,
                 VectorXd& step, VectorXd& step_h, double& predicted) {
    if (in_bounds(x + p, lb, ub)) {
        const double p_value = evaluate_quadratic(J_h, g_h, p_h, diag_h);
        step = p;
        step_h = p_h;
        predicted = -p_value;
        return;
    }
    std::vector<int> hits;
    const double p_stride = step_size_to_bound(x, p, lb, ub, &hits);
    VectorXd r_h = p_h;
    for (Eigen::Index i = 0; i < r_h.size(); ++i)
        if (hits[i] != 0) r_h[i] *= -1;
    VectorXd r = d.cwiseProduct(r_h);
    p *= p_stride;
    p_h *= p_stride;
    const VectorXd x_on_bound = x + p;
    const double to_tr = intersect_trust_region(p_h, r_h, Delta).second;
    const double to_bound = step_size_to_bound(x_on_bound, r, lb, ub, nullptr);
    double r_stride = std::min(to_bound, to_tr), r_stride_l, r_stride_u;
    if (r_stride > 0) {
        r_stride_l = (1 - theta) * p_stride / r_stride;
        if (r_stride == to_bound)
            r_stride_u = theta * to_bound;
        else
            r_stride_u = to_tr;
    } else {
        r_stride_l = 0;
        r_stride_u = -1;
    }
    double r_value;
    if (r_stride_l <= r_stride_u) {
        double a, b, c;
        build_quadratic_1d(J_h, g_h, r_h, diag_h, &p_h, a, b, c);
        const auto mq = minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c);
        r_stride = mq.first;
        r_value = mq.second;
        r_h *= r_stride;
        r_h += p_h;
        r = r_h.cwiseProduct(d);
    } else {
        r_value = INF;
    }
    p *= theta;
    p_h *= theta;
    const double p_value = evaluate_quadratic(J_h, g_h, p_h, diag_h);
    VectorXd ag_h = -g_h;
    VectorXd ag = d.cwiseProduct(ag_h);
    const double to_tr2 = Delta / norm(ag_h);
    const double to_bound2 = step_size_to_bound(x, ag, lb, ub, nullptr);
    const double ag_stride0 = to_bound2 < to_tr2 ? theta * to_bound2 : to_tr2;
    double a, b, c_unused;
    build_quadratic_1d(J_h, g_h, ag_h, diag_h, nullptr, a, b, c_unused);
    const auto mq = minimize_quadratic_1d(a, b, 0, ag_stride0);
    const double ag_stride = mq.first, ag_value = mq.second;
    ag_h *= ag_stride;
    ag *= ag_stride;
    if (p_value < r_value && p_value < ag_value) {
        step = p;
        step_h = p_h;
        predicted = -p_value;
    } else if (r_value < p_value && r_value < ag_value) {
        step = r;
        step_h = r_h;
        predicted = -r_value;
    } else {
        step = ag;
        step_h = ag_h;
        predicted = -ag_value;
    }
}

/// approx_derivative(fun, x0, method="2-point", f0=f0, bounds=(lb, ub))
MatrixXd approx_jacobian(const ResidualFn& fun, const VectorXd& x0, const VectorXd& f0, const VectorXd& lb,
                         const VectorXd& ub) {
    const Eigen::Index n = x0.size(), m = f0.size();
    const double rstep = std::sqrt(EPS);
    VectorXd h(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double sign_x0 = x0[i] >= 0 ? 1.0 : -1.0;
        h[i] = rstep * sign_x0 * std::max(1.0, std::fabs(x0[i]));
    }
    // _adjust_scheme_to_bounds(x0, h, 1, "1-sided", lb, ub)
    bool unbounded = true;
    for (Eigen::Index i = 0; i < n; ++i) unbounded = unbounded && lb[i] == -INF && ub[i] == INF;
    if (!unbounded) {
        for (Eigen::Index i = 0; i < n; ++i) {
            const double h_total = h[i];
            const double lower_dist = x0[i] - lb[i], upper_dist = ub[i] - x0[i];
            const double x = x0[i] + h_total;
            const bool violated = x < lb[i] || x > ub[i];
            const bool fitting = std::fabs(h_total) <= std::max(lower_dist, upper_dist);
            double ha = h[i];
            if (violated && fitting) ha *= -1;
            if (upper_dist >= lower_dist && !fitting) ha = upper_dist / 1;
            if (upper_dist < lower_dist && !fitting) ha = -lower_dist / 1;
            h[i] = ha;
        }
    }
    MatrixXd J(m, n);
    Vec x1 = sv(x0);
    for (Eigen::Index i = 0; i < n; ++i) {
        x1[i] += h[i];
        const double dx = x1[i] - x0[i];
        const VectorXd df = ev(fun(x1)) - f0;
        J.col(i) = df / dx;
        x1[i] = x0[i];
    }
    return J;
}

}  // namespace

LeastSquaresResult least_squares_trf(const ResidualFn& fun_in, std::vector<double> x0_in, const std::vector<double>& lb_in,
                                     const std::vector<double>& ub_in, double ftol, double xtol, double gtol,
                                     int max_nfev) {
    const VectorXd lb = ev(lb_in), ub = ev(ub_in);
    VectorXd x0 = ev(x0_in);
    for (Eigen::Index i = 0; i < lb.size(); ++i)
        if (lb[i] >= ub[i]) throw std::invalid_argument("least_squares: each lower bound must be below its upper bound");
    if (!in_bounds(x0, lb, ub)) throw std::invalid_argument("least_squares: initial guess is outside of provided bounds");
    x0 = make_strictly_feasible(x0, lb, ub);
    auto fun = [&](const VectorXd& x) { return ev(fun_in(sv(x))); };
    VectorXd f0 = fun(x0);
    if (!f0.allFinite()) throw std::invalid_argument("least_squares: residuals are not finite in the initial point");
    const Eigen::Index n = x0.size(), m = f0.size();
    MatrixXd J0 = approx_jacobian(fun_in, x0, f0, lb, ub);

    // ---- trf_bounds (x_scale = 1, no loss function, tr_solver = "exact")
    VectorXd x = x0, f = f0, f_true = f;
    int nfev = 1, njev = 1;
    MatrixXd J = J0;
    double cost = 0.5 * f.dot(f);
    VectorXd g = J.transpose() * f;
    const VectorXd scale = VectorXd::Ones(n), scale_inv = VectorXd::Ones(n);
    VectorXd v, dv;
    CL_scaling_vector(x, g, lb, ub, v, dv);
    for (Eigen::Index i = 0; i < n; ++i)
        if (dv[i] != 0) v[i] *= scale_inv[i];
    double Delta = norm((x0.array() * scale_inv.array() / v.array().sqrt()).matrix());
    if (Delta == 0) Delta = 1.0;
    double g_norm = norm_inf(g.cwiseProduct(v));
    VectorXd f_augmented = VectorXd::Zero(m + n);
    MatrixXd J_augmented(m + n, n);
    if (max_nfev < 0) max_nfev = static_cast<int>(n) * 100;
    double alpha = 0.0;
    int termination_status = -1;
    double actual_reduction = 0.0, cost_new = cost;
    VectorXd x_new = x, f_new = f;

    while (true) {
        CL_scaling_vector(x, g, lb, ub, v, dv);
        g_norm = norm_inf(g.cwiseProduct(v));
        if (g_norm < gtol) termination_status = 1;
        if (termination_status != -1 || nfev == max_nfev) break;
        for (Eigen::Index i = 0; i < n; ++i)
            if (dv[i] != 0) v[i] *= scale_inv[i];
        const VectorXd d = v.array().sqrt().matrix().cwiseProduct(scale);
        const VectorXd diag_h = g.cwiseProduct(dv).cwiseProduct(scale);
        const VectorXd g_h = d.cwiseProduct(g);
        f_augmented.head(m) = f;
        J_augmented.topRows(m) = J * d.asDiagonal();
        const MatrixXd J_h = J_augmented.topRows(m);
        J_augmented.bottomRows(n) = diag_h.array().sqrt().matrix().asDiagonal();
        Eigen::JacobiSVD<MatrixXd> svd(J_augmented, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const VectorXd s = svd.singularValues();
        const MatrixXd& V = svd.matrixV();
        const VectorXd uf = svd.matrixU().transpose() * f_augmented;
        const double theta = std::max(0.995, 1 - g_norm);

        actual_reduction = -1;
        while (actual_reduction <= 0 && nfev < max_nfev) {
            const VectorXd p_h = solve_lsq_trust_region(n, m, uf, s, V, Delta, alpha);
            const VectorXd p = d.cwiseProduct(p_h);
            VectorXd step, step_h;
            double predicted_reduction;
            select_step(x, J_h, diag_h, g_h, p, p_h, d, Delta, lb, ub, theta, step, step_h, predicted_reduction);
            x_new = make_strictly_feasible(x + step, lb, ub, 0);
            f_new = fun(x_new);
            ++nfev;
            const double step_h_norm = norm(step_h);
            if (!f_new.allFinite()) {
                Delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = 0.5 * f_new.dot(f_new);
            actual_reduction = cost - cost_new;
            const auto tr = update_tr_radius(Delta, actual_reduction, predicted_reduction, step_h_norm,
                                             step_h_norm > 0.95 * Delta);
            const double step_norm = norm(step);
            termination_status = check_termination(actual_reduction, cost, step_norm, norm(x), tr.second, ftol, xtol);
            if (termination_status != -1) break;
            alpha *= Delta / tr.first;
            Delta = tr.first;
        }
        if (actual_reduction > 0) {
            x = x_new;
            f = f_new;
            f_true = f;
            cost = cost_new;
            J = approx_jacobian(fun_in, x, f, lb, ub);
            ++njev;
            g = J.transpose() * f;
        } else {
            actual_reduction = 0;
        }
    }
    if (termination_status == -1) termination_status = 0;
    LeastSquaresResult r;
    r.x = sv(x);
    r.fun = sv(f_true);
    r.cost = cost;
    r.nfev = nfev;
    r.njev = njev;
    r.status = termination_status;
    return r;
}

}  // namespace aiomfac

// =====================================================================================================================
// minimize(method="BFGS"): scipy/optimize/_optimize.py (_minimize_bfgs), _differentiable_functions.ScalarFunction,
// _numdiff.approx_derivative (2-point, absolute step), _linesearch.py (wolfe1 / wolfe2), _dcsrch.py
// =====================================================================================================================
#include <initializer_list>

namespace aiomfac {

namespace {

/// Python's builtin max(a, b, c): keeps the earlier argument unless a later one compares greater (NaN semantics)
double py_max3(double a, double b, double c) {
    double m = a;
    if (b > m) m = b;
    if (c > m) m = c;
    return m;
}

double np_sign(double v) { return std::isnan(v) ? v : (v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0)); }
double np_clip(double v, double lo, double hi) { return std::isnan(v) ? v : std::min(std::max(v, lo), hi); }

/// ScalarFunction with grad="2-point" and epsilon = sqrt(eps) (absolute step): caches f and g at the last x
class FDScalarFunction {
public:
    FDScalarFunction(const ScalarFn& fun, const Vec& x0) : fun_(fun), x_(x0) {
        update_fun();
        update_grad();
    }
    double f(const Vec& x) {
        if (x != x_) set_x(x);
        update_fun();
        return fval_;
    }
    const Vec& g(const Vec& x) {
        if (x != x_) set_x(x);
        update_grad();
        return gval_;
    }
    int nfev = 0, ngev = 0;

private:
    double call(const Vec& x) {
        ++nfev;
        return fun_(x);
    }
    void set_x(const Vec& x) {
        x_ = x;
        f_ok_ = g_ok_ = false;
    }
    void update_fun() {
        if (!f_ok_) {
            fval_ = call(x_);
            f_ok_ = true;
        }
    }
    void update_grad() {
        if (g_ok_) return;
        update_fun();
        ++ngev;
        const size_t n = x_.size();
        const double rstep = std::sqrt(EPS);
        gval_.assign(n, 0.0);
        Vec x1 = x_;
        for (size_t i = 0; i < n; ++i) {
            double h = rstep;                           // abs_step = epsilon
            const double sign = x_[i] >= 0 ? 1.0 : -1.0;
            if ((x_[i] + h) - x_[i] == 0.0) h = rstep * sign * std::max(1.0, std::fabs(x_[i]));
            x1[i] += h;
            const double dx = x1[i] - x_[i];
            const double df = call(x1) - fval_;
            gval_[i] = df / dx;
            x1[i] = x_[i];
        }
        g_ok_ = true;
    }
    const ScalarFn& fun_;
    Vec x_;
    double fval_ = 0.0;
    Vec gval_;
    bool f_ok_ = false, g_ok_ = false;
};

double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}
Vec axpy(const Vec& x, double a, const Vec& p) {
    Vec r(x.size());
    for (size_t i = 0; i < x.size(); ++i) r[i] = x[i] + a * p[i];
    return r;
}

// numpy errstate(divide/over/invalid="raise") around _cubicmin / _quadmin: with finite inputs, one of those flags is
// raised exactly when an intermediate result is not finite, so the interpolation is rejected in that case
bool fin(std::initializer_list<double> v) {
    for (double e : v)
        if (!std::isfinite(e)) return false;
    return true;
}

bool cubicmin(double a, double fa, double fpa, double b, double fb, double c, double fc, double& xmin) {
    const double C = fpa, db = b - a, dc = c - a;
    const double dbdc = db * dc, denom = dbdc * dbdc * (db - dc);
    const double d00 = dc * dc, d01 = -(db * db), d10 = -std::pow(dc, 3.0), d11 = std::pow(db, 3.0);   // x**3 is pow()
    const double v0 = fb - fa - C * db, v1 = fc - fa - C * dc;
    if (!fin({C, db, dc, dbdc, denom, d00, d01, d10, d11, v0, v1}) || denom == 0.0) return false;
    double A = d00 * v0 + d01 * v1, B = d10 * v0 + d11 * v1;
    A /= denom;
    B /= denom;
    const double radical = B * B - 3 * A * C;
    if (!fin({A, B, radical}) || radical < 0 || A == 0.0) return false;
    const double r = a + (-B + std::sqrt(radical)) / (3 * A);
    if (!std::isfinite(r)) return false;
    xmin = r;
    return true;
}

bool quadmin(double a, double fa, double fpa, double b, double fb, double& xmin) {
    const double D = fa, C = fpa, db = b - a * 1.0;
    const double dd = db * db;
    if (!fin({db, dd}) || dd == 0.0) return false;
    const double B = (fb - D - C * db) / dd;
    if (!std::isfinite(B) || B == 0.0) return false;
    const double r = a - C / (2.0 * B);
    if (!std::isfinite(r)) return false;
    xmin = r;
    return true;
}

struct LineSearchProblem {
    FDScalarFunction& sf;
    const Vec& xk;
    const Vec& pk;
    Vec gval;           // gradient at the last derphi point
    double gval_alpha = std::numeric_limits<double>::quiet_NaN();
    double phi(double s) { return sf.f(axpy(xk, s, pk)); }
    double derphi(double s) {
        gval = sf.g(axpy(xk, s, pk));
        gval_alpha = s;
        return dot(gval, pk);
    }
};

// ---- MINPACK-2 dcsrch / dcstep (scipy _dcsrch.py) --------------------------------------------------------------
void dcstep(double& stx, double& fx, double& dx, double& sty, double& fy, double& dy, double& stp, double fp, double dp,
            bool& brackt, double stpmin, double stpmax) {
    const double sgnd = np_sign(dp) * np_sign(dx);
    double stpf;
    if (fp > fx) {
        const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        const double s = py_max3(std::fabs(theta), std::fabs(dx), std::fabs(dp));
        double gamma = s * std::sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s));
        if (stp < stx) gamma *= -1;
        const double p = (gamma - dx) + theta, q = ((gamma - dx) + gamma) + dp, r = p / q;
        const double stpc = stx + r * (stp - stx);
        const double stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx);
        stpf = std::fabs(stpc - stx) <= std::fabs(stpq - stx) ? stpc : stpc + (stpq - stpc) / 2.0;
        brackt = true;
    } else if (sgnd < 0.0) {
        const double theta = 3 * (fx - fp) / (stp - stx) + dx + dp;
        const double s = py_max3(std::fabs(theta), std::fabs(dx), std::fabs(dp));
        double gamma = s * std::sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s));
        if (stp > stx) gamma *= -1;
        const double p = (gamma - dp) + theta, q = ((gamma - dp) + gamma) + dx, r = p / q;
        const double stpc = stp + r * (stx - stp);
        const double stpq = stp + (dp / (dp - dx)) * (stx - stp);
        stpf = std::fabs(stpc - stp) > std::fabs(stpq - stp) ? stpc : stpq;
        brackt = true;
    } else if (std::fabs(dp) < std::fabs(dx)) {
        const double theta = 3 * (fx - fp) / (stp - stx) + dx + dp;
        const double s = py_max3(std::fabs(theta), std::fabs(dx), std::fabs(dp));
        const double rad = (theta / s) * (theta / s) - (dx / s) * (dp / s);
        double gamma = s * std::sqrt(0 > rad ? 0.0 : rad);    // Python max(0, rad)
        if (stp > stx) gamma = -gamma;
        const double p = (gamma - dp) + theta, q = (gamma + (dx - dp)) + gamma, r = p / q;
        double stpc;
        if (r < 0 && gamma != 0)
            stpc = stp + r * (stx - stp);
        else if (stp > stx)
            stpc = stpmax;
        else
            stpc = stpmin;
        const double stpq = stp + (dp / (dp - dx)) * (stx - stp);
        if (brackt) {
            stpf = std::fabs(stpc - stp) < std::fabs(stpq - stp) ? stpc : stpq;
            const double lim = stp + 0.66 * (sty - stp);
            if (stp > stx)
                stpf = (stpf < lim) ? stpf : lim;              // Python min(lim, stpf)
            else
                stpf = (stpf > lim) ? stpf : lim;              // Python max(lim, stpf)
        } else {
            stpf = std::fabs(stpc - stp) > std::fabs(stpq - stp) ? stpc : stpq;
            stpf = np_clip(stpf, stpmin, stpmax);
        }
    } else {
        if (brackt) {
            const double theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp;
            const double s = py_max3(std::fabs(theta), std::fabs(dy), std::fabs(dp));
            double gamma = s * std::sqrt((theta / s) * (theta / s) - (dy / s) * (dp / s));
            if (stp > sty) gamma = -gamma;
            const double p = (gamma - dp) + theta, q = ((gamma - dp) + gamma) + dy, r = p / q;
            stpf = stp + r * (sty - stp);
        } else if (stp > stx) {
            stpf = stpmax;
        } else {
            stpf = stpmin;
        }
    }
    if (fp > fx) {
        sty = stp;
        fy = fp;
        dy = dp;
    } else {
        if (sgnd < 0) {
            sty = stx;
            fy = fx;
            dy = dx;
        }
        stx = stp;
        fx = fp;
        dx = dp;
    }
    stp = stpf;
}

enum class Task { Start, FG, Conv, Warn, Error };

struct DCSRCH {
    double ftol, gtol, xtol, stpmin, stpmax;
    bool brackt = false;
    int stage = 0;
    double ginit = 0, gtest = 0, gx = 0, gy = 0, finit = 0, fx = 0, fy = 0, stx = 0, sty = 0, stmin = 0, stmax = 0,
           width = 0, width1 = 0;

    Task iterate(double& stp, double f, double g, Task task) {
        const double p5 = 0.5, p66 = 0.66, xtrapl = 1.1, xtrapu = 4.0;
        if (task == Task::Start) {
            bool err = stp < stpmin || stp > stpmax || g >= 0 || ftol < 0 || gtol < 0 || xtol < 0 || stpmin < 0 ||
                       stpmax < stpmin;
            if (err) return Task::Error;
            brackt = false;
            stage = 1;
            finit = f;
            ginit = g;
            gtest = ftol * ginit;
            width = stpmax - stpmin;
            width1 = width / p5;
            stx = 0.0;
            fx = finit;
            gx = ginit;
            sty = 0.0;
            fy = finit;
            gy = ginit;
            stmin = 0;
            stmax = stp + xtrapu * stp;
            return Task::FG;
        }
        const double ftest = finit + stp * gtest;
        if (stage == 1 && f <= ftest && g >= 0) stage = 2;
        Task t = Task::FG;
        bool warn = false;
        if (brackt && (stp <= stmin || stp >= stmax)) warn = true;
        if (brackt && stmax - stmin <= xtol * stmax) warn = true;
        if (stp == stpmax && f <= ftest && g <= gtest) warn = true;
        if (stp == stpmin && (f > ftest || g >= gtest)) warn = true;
        if (warn) t = Task::Warn;
        if (f <= ftest && std::fabs(g) <= gtol * -ginit) t = Task::Conv;
        if (t == Task::Warn || t == Task::Conv) return t;
        if (stage == 1 && f <= fx && f > ftest) {
            const double fm = f - stp * gtest;
            double fxm = fx - stx * gtest, fym = fy - sty * gtest;
            const double gm = g - gtest;
            double gxm = gx - gtest, gym = gy - gtest;
            dcstep(stx, fxm, gxm, sty, fym, gym, stp, fm, gm, brackt, stmin, stmax);
            fx = fxm + stx * gtest;
            fy = fym + sty * gtest;
            gx = gxm + gtest;
            gy = gym + gtest;
        } else {
            dcstep(stx, fx, gx, sty, fy, gy, stp, f, g, brackt, stmin, stmax);
        }
        if (brackt) {
            if (std::fabs(sty - stx) >= p66 * width1) stp = stx + p5 * (sty - stx);
            width1 = width;
            width = std::fabs(sty - stx);
        }
        if (brackt) {
            // Python min/max on two floats: min(a, b) returns a unless b < a
            stmin = (sty < stx) ? sty : stx;
            stmax = (sty > stx) ? sty : stx;
        } else {
            stmin = stp + xtrapl * (stp - stx);
            stmax = stp + xtrapu * (stp - stx);
        }
        stp = np_clip(stp, stpmin, stpmax);
        if ((brackt && (stp <= stmin || stp >= stmax)) || (brackt && stmax - stmin <= xtol * stmax)) stp = stx;
        return Task::FG;
    }
};

/// line_search_wolfe1; returns false when the search failed (stp None)
bool line_search_wolfe1(LineSearchProblem& P, const Vec& gfk, double old_fval, double old_old_fval, double c1,
                        double c2, double amax, double amin, double xtol, double& stp_out, double& fval_out,
                        Vec& gnew_out) {
    P.gval = gfk;
    const double derphi0 = dot(gfk, P.pk);
    const double phi0 = old_fval;
    double alpha1;
    if (derphi0 != 0) {
        alpha1 = std::min(1.0, 1.01 * 2 * (phi0 - old_old_fval) / derphi0);
        if (std::isnan(1.01 * 2 * (phi0 - old_old_fval) / derphi0)) alpha1 = 1.0;  // Python min(1.0, nan) = 1.0
        if (alpha1 < 0) alpha1 = 1.0;
    } else {
        alpha1 = 1.0;
    }
    DCSRCH ds{c1, c2, xtol, amin, amax};
    double phi1 = phi0, derphi1 = derphi0;
    Task task = Task::Start;
    double stp = alpha1;
    bool ok = false;
    int i = 0;
    for (; i < 100; ++i) {
        task = ds.iterate(stp, phi1, derphi1, task);
        if (!std::isfinite(stp)) {
            task = Task::Warn;
            break;
        }
        if (task == Task::FG) {
            phi1 = P.phi(stp);
            derphi1 = P.derphi(stp);
        } else {
            break;
        }
    }
    if (i == 100) return false;
    ok = !(task == Task::Error || task == Task::Warn);
    if (!ok) return false;
    stp_out = stp;
    fval_out = phi1;
    gnew_out = P.gval;
    return true;
}

bool zoom(double a_lo, double a_hi, double phi_lo, double phi_hi, double derphi_lo, LineSearchProblem& P, double phi0,
          double derphi0, double c1, double c2, double& a_star, double& val_star, double& valprime_star) {
    const int maxiter = 10;
    int i = 0;
    const double delta1 = 0.2, delta2 = 0.1;
    double phi_rec = phi0, a_rec = 0;
    double a_j = 0, cchk = 0;
    while (true) {
        const double dalpha = a_hi - a_lo;
        double a, b;
        if (dalpha < 0) {
            a = a_hi;
            b = a_lo;
        } else {
            a = a_lo;
            b = a_hi;
        }
        bool have = false;
        if (i > 0) {
            cchk = delta1 * dalpha;
            have = cubicmin(a_lo, phi_lo, derphi_lo, a_hi, phi_hi, a_rec, phi_rec, a_j);
        }
        if (i == 0 || !have || a_j > b - cchk || a_j < a + cchk) {
            const double qchk = delta2 * dalpha;
            const bool hq = quadmin(a_lo, phi_lo, derphi_lo, a_hi, phi_hi, a_j);
            if (!hq || a_j > b - qchk || a_j < a + qchk) a_j = a_lo + 0.5 * dalpha;
        }
        const double phi_aj = P.phi(a_j);
        if (phi_aj > phi0 + c1 * a_j * derphi0 || phi_aj >= phi_lo) {
            phi_rec = phi_hi;
            a_rec = a_hi;
            a_hi = a_j;
            phi_hi = phi_aj;
        } else {
            const double derphi_aj = P.derphi(a_j);
            if (std::fabs(derphi_aj) <= -c2 * derphi0) {
                a_star = a_j;
                val_star = phi_aj;
                valprime_star = derphi_aj;
                return true;
            }
            if (derphi_aj * (a_hi - a_lo) >= 0) {
                phi_rec = phi_hi;
                a_rec = a_hi;
                a_hi = a_lo;
                phi_hi = phi_lo;
            } else {
                phi_rec = phi_lo;
                a_rec = a_lo;
            }
            a_lo = a_j;
            phi_lo = phi_aj;
            derphi_lo = derphi_aj;
        }
        ++i;
        if (i > maxiter) return false;
    }
}

/// line_search_wolfe2 (amax given, no extra condition, maxiter = 10); false when alpha_star is None
bool line_search_wolfe2(LineSearchProblem& P, const Vec& gfk, double old_fval, double old_old_fval, double c1,
                        double c2, double amax, double& alpha_out, double& phi_out, Vec& gnew_out, bool& have_gnew) {
    P.gval_alpha = std::numeric_limits<double>::quiet_NaN();
    const double derphi0 = dot(gfk, P.pk);
    const double phi0 = old_fval;
    double alpha0 = 0;
    double alpha1;
    if (derphi0 != 0) {
        const double t = 1.01 * 2 * (phi0 - old_old_fval) / derphi0;
        alpha1 = (t < 1.0) ? t : 1.0;      // Python min(1.0, t)
    } else {
        alpha1 = 1.0;
    }
    if (alpha1 < 0) alpha1 = 1.0;
    alpha1 = (amax < alpha1) ? amax : alpha1;
    double phi_a1 = P.phi(alpha1), phi_a0 = phi0, derphi_a0 = derphi0;
    double alpha_star = 0, phi_star = 0, derphi_star = 0;
    bool have_star = false, have_dstar = false;
    int i = 0;
    for (; i < 10; ++i) {
        if (alpha1 == 0 || alpha0 > amax) {
            have_star = false;
            have_dstar = false;
            break;
        }
        const bool not_first = i > 0;
        if (phi_a1 > phi0 + c1 * alpha1 * derphi0 || (phi_a1 >= phi_a0 && not_first)) {
            have_star = zoom(alpha0, alpha1, phi_a0, phi_a1, derphi_a0, P, phi0, derphi0, c1, c2, alpha_star, phi_star,
                             derphi_star);
            have_dstar = have_star;
            break;
        }
        const double derphi_a1 = P.derphi(alpha1);
        if (std::fabs(derphi_a1) <= -c2 * derphi0) {
            alpha_star = alpha1;
            phi_star = phi_a1;
            derphi_star = derphi_a1;
            have_star = have_dstar = true;
            break;
        }
        if (derphi_a1 >= 0) {
            have_star = zoom(alpha1, alpha0, phi_a1, phi_a0, derphi_a1, P, phi0, derphi0, c1, c2, alpha_star, phi_star,
                             derphi_star);
            have_dstar = have_star;
            break;
        }
        double alpha2 = 2 * alpha1;
        alpha2 = (amax < alpha2) ? amax : alpha2;
        alpha0 = alpha1;
        alpha1 = alpha2;
        phi_a0 = phi_a1;
        phi_a1 = P.phi(alpha1);
        derphi_a0 = derphi_a1;
    }
    if (i == 10) {             // loop exhausted: alpha_star = alpha1, derphi_star = None
        alpha_star = alpha1;
        phi_star = phi_a1;
        have_star = true;
        have_dstar = false;
    }
    if (!have_star) return false;
    alpha_out = alpha_star;
    phi_out = phi_star;
    have_gnew = have_dstar;
    if (have_dstar) gnew_out = P.gval;
    return true;
}

}  // namespace

MinimizeResult minimize_bfgs(const ScalarFn& fun, std::vector<double> x0, double gtol, int maxiter) {
    const size_t N = x0.size();
    if (maxiter < 0) maxiter = static_cast<int>(N) * 200;
    FDScalarFunction sf(fun, x0);
    double old_fval = sf.f(x0);
    Vec gfk = sf.g(x0);
    int k = 0;
    MatrixXd Hk = MatrixXd::Identity(static_cast<Eigen::Index>(N), static_cast<Eigen::Index>(N));
    double gn2 = 0.0;
    for (double v : gfk) gn2 += v * v;
    double old_old_fval = old_fval + std::sqrt(gn2) / 2;
    Vec xk = x0;
    int warnflag = 0;
    auto vnorm_inf = [](const Vec& v) {
        double m = 0.0;
        for (double e : v) {
            const double a = std::fabs(e);
            if (std::isnan(a)) return a;
            m = std::max(m, a);
        }
        return m;
    };
    double gnorm = vnorm_inf(gfk);
    while (gnorm > gtol && k < maxiter) {
        Vec pk(N);
        // -np.dot(Hk, gfk) and the update below follow numpy's BLAS: plain sums in dgemv, fused multiply-adds in dgemm
        for (size_t i = 0; i < N; ++i) {
            double acc = Hk(i, 0) * gfk[0];
            for (size_t j = 1; j < N; ++j) acc += Hk(i, j) * gfk[j];
            pk[i] = -acc;
        }
        LineSearchProblem P{sf, xk, pk, {}, std::numeric_limits<double>::quiet_NaN()};
        double alpha_k = 0, fnew = 0;
        Vec gfkp1;
        bool have_g = true;
        const double prev_fval = old_fval;
        bool ok = line_search_wolfe1(P, gfk, old_fval, old_old_fval, 1e-4, 0.9, 1e100, 1e-100, 1e-14, alpha_k, fnew,
                                     gfkp1);
        if (ok) {
            old_old_fval = prev_fval;
            old_fval = fnew;
        } else {
            LineSearchProblem P2{sf, xk, pk, {}, std::numeric_limits<double>::quiet_NaN()};
            ok = line_search_wolfe2(P2, gfk, old_fval, old_old_fval, 1e-4, 0.9, 1e100, alpha_k, fnew, gfkp1, have_g);
            if (!ok) {
                warnflag = 2;
                break;
            }
            old_old_fval = prev_fval;
            old_fval = fnew;
        }
        Vec sk(N), xkp1(N);
        for (size_t i = 0; i < N; ++i) {
            sk[i] = alpha_k * pk[i];
            xkp1[i] = xk[i] + sk[i];
        }
        xk = xkp1;
        if (!have_g) gfkp1 = sf.g(xkp1);
        Vec yk(N);
        for (size_t i = 0; i < N; ++i) yk[i] = gfkp1[i] - gfk[i];
        gfk = gfkp1;
        ++k;
        gnorm = vnorm_inf(gfk);
        if (gnorm <= gtol) break;
        double pn = 0.0;
        for (double v : pk) pn += v * v;
        double xn = 0.0;
        for (double v : xk) xn += v * v;
        if (alpha_k * std::sqrt(pn) <= 0.0 * (0.0 + std::sqrt(xn))) break;   // xrtol = 0
        if (!std::isfinite(old_fval)) {
            warnflag = 2;
            break;
        }
        const double rhok_inv = dot(yk, sk);
        const double rhok = rhok_inv == 0.0 ? 1000.0 : 1.0 / rhok_inv;
        const VectorXd s = ev(sk), y = ev(yk);
        const MatrixXd I = MatrixXd::Identity(static_cast<Eigen::Index>(N), static_cast<Eigen::Index>(N));
        const MatrixXd A1 = I - s * y.transpose() * rhok;
        const MatrixXd A2 = I - y * s.transpose() * rhok;
        auto gemm = [N](const MatrixXd& A, const MatrixXd& B) {
            MatrixXd C(A.rows(), B.cols());
            for (size_t i = 0; i < N; ++i)
                for (size_t j = 0; j < N; ++j) {
                    double acc = A(i, 0) * B(0, j);
                    for (size_t k = 1; k < N; ++k) acc = std::fma(A(i, k), B(k, j), acc);
                    C(i, j) = acc;
                }
            return C;
        };
        Hk = gemm(A1, gemm(Hk, A2)) + (rhok * s) * s.transpose();
    }
    MinimizeResult r;
    r.fun = old_fval;
    r.x = xk;
    r.jac = gfk;
    r.nit = k;
    r.nfev = sf.nfev;
    r.njev = sf.ngev;
    bool anynan = std::isnan(gnorm) || std::isnan(r.fun);
    for (double v : xk) anynan = anynan || std::isnan(v);
    if (warnflag == 2)
        r.status = 2;
    else if (k >= maxiter)
        r.status = 1;
    else if (anynan)
        r.status = 3;
    else
        r.status = 0;
    return r;
}

}  // namespace aiomfac
