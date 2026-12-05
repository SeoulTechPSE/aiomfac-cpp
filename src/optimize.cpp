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
