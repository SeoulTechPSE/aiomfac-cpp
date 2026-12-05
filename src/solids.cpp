// Port of aiomfac_py.solids (functions) and aiomfac_py.gases; the table itself is src/solids_data.cpp.
#include "aiomfac/solids.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "aiomfac/activity_model.hpp"

namespace aiomfac {

namespace {
constexpr double R = 8.314462618;
constexpr double T_REF = 298.15;
}  // namespace

const IonInfo& ion_info(const std::string& key) {
    for (const auto& i : ion_registry())
        if (i.key == key) return i;
    throw std::out_of_range("unknown ion " + key);
}

double KSpec::ln_k(double T) const {
    switch (kind) {
        case Kind::Phreeqc: {
            const auto& a = coeffs;
            return std::log(10.0) * (a[0] + a[1] * T + a[2] / T + a[3] * std::log10(T) + a[4] / (T * T) + a[5] * T * T);
        }
        case Kind::VantHoff:
            return (ln_k0 - dH / R * (1.0 / T - 1.0 / T_REF) + dCp / R * (T_REF / T - 1.0 + std::log(T / T_REF)));
        case Kind::Composite: {
            double s = 0.0;
            for (const auto& p : parts) s += p.second * solid(p.first).ln_k(T);
            return (s + ln_k0 - dH / R * (1.0 / T - 1.0 / T_REF));
        }
    }
    throw std::logic_error("KSpec");
}

double KFit::ln_k(double T) const {
    auto core = [&](double t) {
        return (ln_k0 - dH / R * (1.0 / t - 1.0 / T_REF) + dCp / R * (T_REF / t - 1.0 + std::log(t / T_REF)));
    };
    if (T_lo <= T && T <= T_hi) return core(T);
    const double Tb = T < T_lo ? T_lo : T_hi;
    const double dh_b = dH + dCp * (Tb - T_REF);
    return core(Tb) - dh_b / R * (1.0 / T - 1.0 / Tb);
}

double Solid::ln_k(double T, KMode mode) const {
    if (mode == KMode::Default) mode = kfit.present ? KMode::Fitted : KMode::Anchored;
    double val;
    if (mode == KMode::Fitted && kfit.present)
        val = kfit.ln_k(T);
    else if (mode == KMode::Thermo)
        val = kspec.ln_k(T);
    else
        val = kspec.ln_k(T) + offset;
    if (n_oh) val -= n_oh * ln_kw_at_t(T);
    return val;
}

int Solid::charge_balance() const {
    int s = 0;
    for (const auto& i : ions) s += i.second * ion_info(i.first).charge;
    return s;
}

const Solid& solid(const std::string& key) {
    for (const auto& s : solids())
        if (s.key == key) return s;
    throw std::out_of_range("unknown solid " + key);
}

std::vector<const Solid*> solids_for_ions(const std::vector<std::string>& ions) {
    std::vector<const Solid*> out;
    for (const auto& s : solids()) {
        bool ok = true;
        for (const auto& i : s.ions) ok = ok && std::find(ions.begin(), ions.end(), i.first) != ions.end();
        if (ok) out.push_back(&s);
    }
    return out;
}

// ---- gases ------------------------------------------------------------------------------------------------------

namespace {
const double L_W = std::log(1000.0 / 18.01528);

double ln_khp_nh3(double T) {
    return 25.393 + 10373.6 * (1.0 / T - 1.0 / T_REF) + 4.131 * (T_REF / T - (1.0 + std::log(T_REF / T)));
}
double ln_kh_hno3(double T) {
    const double lnx = (385.972199 - 3020.3522 / T - 71.001998 * std::log(T) + 0.131442311 * T - 0.420928363e-4 * T * T);
    return lnx + 2.0 * L_W;
}
double ln_kh_hcl(double T) {
    const double dH = -74.85e3, dCp = -165.5;
    return (std::log(662.1) + 2.0 * L_W - dH / R * (1.0 / T - 1.0 / T_REF) +
            dCp / R * (T_REF / T - 1.0 + std::log(T / T_REF)));
}
double ln_k_co2(double T) {
    const double log10_kh = (10.5624 - 2.3547e-2 * T - 3972.8 / T + 5.8746e5 / (T * T) + 1.9194e-5 * T * T);
    return log10_kh * std::log(10.0) + ln_k1_hco3_at_t(T) + ln_k2_hco3_at_t(T);
}
}  // namespace

double Gas::ln_k(double T) const {
    if (key == "NH3") return ln_khp_nh3(T);
    if (key == "HNO3") return ln_kh_hno3(T);
    if (key == "HCl") return ln_kh_hcl(T);
    if (key == "CO2") return ln_k_co2(T);
    throw std::out_of_range("unknown gas " + key);
}

const std::vector<Gas>& gases() {
    static const std::vector<Gas> g = {
        {"NH3", "NH3", {{"NH4+", 1}, {"H+", -1}}, 'A', 0},
        {"HNO3", "HNO3", {{"H+", 1}, {"NO3-", 1}}, 'A', 0},
        {"HCl", "HCl", {{"H+", 1}, {"Cl-", 1}}, 'B', 0},
        {"CO2", "CO2", {{"CO3--", 1}, {"H+", 2}}, 'A', -1},
    };
    return g;
}

const Gas& gas(const std::string& key) {
    for (const auto& g : gases())
        if (g.key == key) return g;
    throw std::out_of_range("unknown gas " + key);
}

}  // namespace aiomfac
