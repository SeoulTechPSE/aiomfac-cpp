// Forward-mode dual numbers with K derivative directions (used for exact Jacobians of ln a).
#pragma once

#include <cmath>

namespace aiomfac {

template <int K>
struct Dual {
    double v = 0.0;
    double d[K] = {};
    Dual() = default;
    Dual(double x) : v(x) {}   // NOLINT: implicit constant
};

template <int K> inline double value(const Dual<K>& a) { return a.v; }
inline double value(double a) { return a; }

template <int K> inline Dual<K> operator+(const Dual<K>& a, const Dual<K>& b) {
    Dual<K> r(a.v + b.v);
    for (int k = 0; k < K; ++k) r.d[k] = a.d[k] + b.d[k];
    return r;
}
template <int K> inline Dual<K> operator-(const Dual<K>& a, const Dual<K>& b) {
    Dual<K> r(a.v - b.v);
    for (int k = 0; k < K; ++k) r.d[k] = a.d[k] - b.d[k];
    return r;
}
template <int K> inline Dual<K> operator-(const Dual<K>& a) {
    Dual<K> r(-a.v);
    for (int k = 0; k < K; ++k) r.d[k] = -a.d[k];
    return r;
}
template <int K> inline Dual<K> operator*(const Dual<K>& a, const Dual<K>& b) {
    Dual<K> r(a.v * b.v);
    for (int k = 0; k < K; ++k) r.d[k] = a.d[k] * b.v + a.v * b.d[k];
    return r;
}
template <int K> inline Dual<K> operator/(const Dual<K>& a, const Dual<K>& b) {
    Dual<K> r(a.v / b.v);
    const double ib = 1.0 / b.v;
    for (int k = 0; k < K; ++k) r.d[k] = (a.d[k] - r.v * b.d[k]) * ib;
    return r;
}
template <int K> inline Dual<K> operator+(const Dual<K>& a, double b) { Dual<K> r = a; r.v += b; return r; }
template <int K> inline Dual<K> operator+(double a, const Dual<K>& b) { return b + a; }
template <int K> inline Dual<K> operator-(const Dual<K>& a, double b) { Dual<K> r = a; r.v -= b; return r; }
template <int K> inline Dual<K> operator-(double a, const Dual<K>& b) { return -b + a; }
template <int K> inline Dual<K> operator*(const Dual<K>& a, double b) {
    Dual<K> r(a.v * b);
    for (int k = 0; k < K; ++k) r.d[k] = a.d[k] * b;
    return r;
}
template <int K> inline Dual<K> operator*(double a, const Dual<K>& b) { return b * a; }
template <int K> inline Dual<K> operator/(const Dual<K>& a, double b) {
    Dual<K> r(a.v / b);
    for (int k = 0; k < K; ++k) r.d[k] = a.d[k] / b;
    return r;
}
template <int K> inline Dual<K> operator/(double a, const Dual<K>& b) { return Dual<K>(a) / b; }
template <int K> inline Dual<K>& operator+=(Dual<K>& a, const Dual<K>& b) { return a = a + b; }
template <int K> inline Dual<K>& operator-=(Dual<K>& a, const Dual<K>& b) { return a = a - b; }

template <int K> inline Dual<K> log(const Dual<K>& a) {
    Dual<K> r(std::log(a.v));
    for (int k = 0; k < K; ++k) r.d[k] = a.d[k] / a.v;
    return r;
}
template <int K> inline Dual<K> exp(const Dual<K>& a) {
    Dual<K> r(std::exp(a.v));
    for (int k = 0; k < K; ++k) r.d[k] = a.d[k] * r.v;
    return r;
}
template <int K> inline Dual<K> sqrt(const Dual<K>& a) {
    Dual<K> r(std::sqrt(a.v));
    const double h = 0.5 / r.v;
    for (int k = 0; k < K; ++k) r.d[k] = a.d[k] * h;
    return r;
}
template <int K> inline Dual<K> min(const Dual<K>& a, double b) { return a.v <= b ? a : Dual<K>(b); }
inline double min(double a, double b) { return a <= b ? a : b; }

}  // namespace aiomfac
