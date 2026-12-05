// Composition conversions (aiomfac_py/composition.py) and automatic completion (completion.py).
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

#include "aiomfac/activity_model.hpp"

namespace aiomfac {

namespace {
const double LOWVAL = 1.0e2 * std::numeric_limits<double>::epsilon();
}

std::vector<double> mole_frac_to_mass_frac(const std::vector<double>& x, const std::vector<double>& mmass) {
    const int nc = static_cast<int>(x.size());
    const int imax = static_cast<int>(std::max_element(x.begin(), x.end()) - x.begin());   // first maximum
    double totmass = 0.0;
    for (int i = 0; i < nc; ++i) totmass += x[i] * mmass[i];
    std::vector<double> w(nc, 0.0);
    double sum1 = 0.0, sum2 = 0.0;
    if (totmass > 0.0) {
        for (int i = 0; i < imax; ++i) {
            w[i] = x[i] * mmass[i] / totmass;
            sum1 += w[i];
        }
        for (int i = imax + 1; i < nc; ++i) {
            w[i] = x[i] * mmass[i] / totmass;
            sum2 += w[i];
        }
    } else {
        for (int i = 0; i < nc; ++i) w[i] = 1.0 / nc;
        for (int i = 0; i < nc - 1; ++i) sum1 += w[i];
    }
    w[imax] = std::max(1.0 - sum1 - sum2, 0.0);
    return w;
}

std::vector<double> input_to_mass_frac(const std::vector<double>& inputconc, const std::vector<double>& mmass,
                                       int n_neutral, bool mole_basis) {
    std::vector<double> wtf;
    auto rest_sum = [](const std::vector<double>& v) {
        double s = 0.0;
        for (size_t i = 1; i < v.size(); ++i) s += v[i];
        return s;
    };
    if (mole_basis) {
        std::vector<double> x = inputconc;
        x[0] = 1.0 - rest_sum(x);
        wtf = mole_frac_to_mass_frac(x, mmass);
    } else {
        wtf = inputconc;
        wtf[0] = 1.0 - rest_sum(wtf);
    }
    const auto mn = std::min_element(wtf.begin(), wtf.end());
    if (*mn < 0.0) {
        if (std::fabs(*mn) < 1.0e-8) {
            const int imin = static_cast<int>(mn - wtf.begin());
            const int imax = static_cast<int>(std::max_element(wtf.begin(), wtf.end()) - wtf.begin());
            wtf[imax] += wtf[imin];
            wtf[imin] = 0.0;
        } else {
            std::ostringstream os;
            os << "mass fraction of a component is negative (" << *mn << ")";
            throw std::invalid_argument(os.str());
        }
    }
    double sn = 0.0, se = 0.0;
    for (int i = 0; i < n_neutral; ++i) sn += wtf[i];
    for (size_t i = n_neutral; i < wtf.size(); ++i) se += wtf[i];
    if (sn < LOWVAL && se > LOWVAL) {
        for (size_t i = 1; i < wtf.size(); ++i) wtf[i] *= (1.0 - LOWVAL);
        wtf[0] = 1.0 - rest_sum(wtf);
    }
    return wtf;
}

void mass_frac_to_ion_molalities(const std::vector<double>& wtf, const Mixture& m, std::vector<double>& smc,
                                 std::vector<double>& sma) {
    const int nn = m.n_neutral;
    smc.assign(m.ngi, 0.0);
    sma.assign(m.ngi, 0.0);
    double sum_wn = 0.0;
    for (int i = 0; i < nn; ++i) sum_wn += wtf[i];
    for (int k = 0; k < m.n_electrol; ++k) {
        const int ii = nn + k;
        const double cn = m.elect_nues[k].first, an = m.elect_nues[k].second;
        smc[m.cat_index.at(m.elect_comps[k].first)] += (wtf[ii] / m.mmass[ii]) * (cn / sum_wn);
        sma[m.an_index.at(m.elect_comps[k].second)] += (wtf[ii] / m.mmass[ii]) * (an / sum_wn);
    }
}

// ============================================================================================================ completion
namespace {
using Row = std::map<int, int>;
bool has_any(const Row& r, int lo, int hi) {
    for (const auto& kv : r)
        if (kv.first >= lo && kv.first <= hi && kv.second > 0) return true;
    return false;
}
bool has(const Row& r, int s) {
    auto it = r.find(s);
    return it != r.end() && it->second > 0;
}
int get(const Row& r, int s) {
    auto it = r.find(s);
    return it == r.end() ? 0 : it->second;
}
}  // namespace

CompletionResult complete_components(const std::vector<Component>& components) {
    std::vector<Row> subs_of;
    std::vector<std::string> names;
    std::vector<int> orig_idx;
    for (size_t i = 0; i < components.size(); ++i) {
        Row r;
        for (const auto& sq : components[i].subgroups) r[sq.first] = sq.second;   // dict(): last one wins
        subs_of.push_back(r);
        names.push_back(components[i].name);
        orig_idx.push_back(static_cast<int>(i));
    }
    auto all_neutral = [](const Row& r) {
        for (const auto& kv : r)
            if (kv.first > 200) return false;
        return true;
    };
    size_t nn0 = 0;
    for (const auto& r : subs_of)
        if (all_neutral(r)) ++nn0;
    for (size_t i = nn0; i < subs_of.size(); ++i)
        if (all_neutral(subs_of[i])) throw std::invalid_argument("neutral components must precede electrolyte components");
    int n = static_cast<int>(subs_of.size());

    auto ensure = [&](int k) {
        while (static_cast<int>(subs_of.size()) < k) {
            subs_of.emplace_back();
            names.emplace_back();
            orig_idx.push_back(-1);
        }
    };
    auto cation_free = [&](int i) {
        return i <= static_cast<int>(subs_of.size()) ? !has_any(subs_of[i - 1], 201, 240) : true;
    };
    auto anion_free = [&](int i) {
        return i <= static_cast<int>(subs_of.size()) ? !has_any(subs_of[i - 1], 241, 265) : true;
    };
    auto first_electrolyte = [&]() {
        for (int i = 1; i <= n; ++i)
            if (has_any(subs_of[i - 1], 201, 240)) return i;
        throw std::invalid_argument("bisulfate/bicarbonate completion needs at least one electrolyte component");
    };
    auto exists = [&](int s) {
        for (const auto& r : subs_of)
            if (has(r, s)) return true;
        return false;
    };
    const bool Hexists = exists(205), HSO4exists = exists(248), SO4exists = exists(261), HCO3exists = exists(250),
               CO3exists = exists(262);
    CompletionResult res;
    bool bisulfsyst = HSO4exists, bicarbsyst = HCO3exists, triggered = false;

    // the same structural step for bisulfate (acid 248, base 261) and bicarbonate (acid 250, base 262)
    auto complete_pair = [&](bool acid_exists, bool base_exists, int acid, int base, int nnp1) {
        int cat_free = 0, an_free = 0;
        if (!Hexists && cation_free(n + 1)) {
            cat_free = n + 1;
            ensure(cat_free);
            subs_of[cat_free - 1][205] = 1;
            n += 1;
        }
        if (!base_exists)
            for (int i = nnp1; i < n + 2; ++i)
                if (anion_free(i)) {
                    an_free = i;
                    ensure(i);
                    subs_of[i - 1][base] = 1;
                    n = std::max(n, i);
                    break;
                }
        if (!acid_exists)
            for (int i = nnp1; i < n + 2; ++i)
                if (anion_free(i)) {
                    an_free = i;
                    ensure(i);
                    subs_of[i - 1][acid] = 1;
                    n = std::max(n, i);
                    break;
                }
        if (an_free == cat_free && cat_free) {
            if (get(subs_of[cat_free - 1], 205) == 1 && get(subs_of[cat_free - 1], base) > 0)
                subs_of[cat_free - 1][205] = 2;
        } else if (an_free > cat_free && an_free) {
            if (get(subs_of[an_free - 1], 205) == 0)
                subs_of[an_free - 1][205] = get(subs_of[an_free - 1], acid) > 0 ? 1 : 2;
        } else if (cat_free > an_free && cat_free) {
            subs_of[cat_free - 1][acid] = 1;
        }
    };

    const bool updbisulf = (HSO4exists && (!Hexists || !SO4exists)) ||
                           (!HSO4exists && ((Hexists && SO4exists) || (HCO3exists && SO4exists)));
    if (updbisulf) {
        triggered = true;
        bisulfsyst = true;
        complete_pair(HSO4exists, SO4exists, 248, 261, first_electrolyte());
    }
    const bool updbicarb = (HCO3exists && (!Hexists || !CO3exists)) ||
                           (!HCO3exists && ((Hexists && CO3exists) || (HSO4exists && CO3exists)));
    int nnp1 = (bicarbsyst || updbicarb) ? first_electrolyte() : 0;
    if (updbicarb) {
        triggered = true;
        bicarbsyst = true;
        complete_pair(HCO3exists, CO3exists, 250, 262, nnp1);
    }

    int id_co2 = 0;
    if (bicarbsyst) {
        if (!exists(247)) {
            n += 1;
            ensure(n);
            subs_of[n - 1][205] = 1;
            subs_of[n - 1][247] = 1;
            names[n - 1] = "OH- pairing (added by SetSystem)";
        }
        int found = -1;
        for (int i = 0; i < nnp1; ++i)
            if (get(subs_of[i], 173) > 0) { found = i; break; }
        if (found < 0) {
            subs_of.insert(subs_of.begin() + (nnp1 - 1), Row{{173, 1}});
            names.insert(names.begin() + (nnp1 - 1), "CO2(aq)");
            orig_idx.insert(orig_idx.begin() + (nnp1 - 1), -1);
            n += 1;
            id_co2 = nnp1;
        } else {
            id_co2 = 1 + found;
        }
    }
    for (size_t i = 0; i < subs_of.size(); ++i)
        if (names[i].empty()) {
            bool ion = false;
            for (const auto& kv : subs_of[i])
                if (kv.first > 200) ion = true;
            names[i] = ion ? "electrolyte (added by SetSystem)" : "added component";
        }
    for (size_t i = 0; i < subs_of.size(); ++i) {
        Component c;
        c.number = static_cast<int>(i) + 1;
        c.name = names[i];
        for (const auto& kv : subs_of[i]) c.subgroups.emplace_back(kv.first, kv.second);   // sorted by subgroup
        res.components.push_back(c);
        if (all_neutral(subs_of[i])) ++res.n_neutral;
    }
    res.bisulfsyst = bisulfsyst;
    res.bicarbsyst = bicarbsyst;
    res.id_co2 = id_co2;
    res.triggered = triggered;
    res.orig_index = orig_idx;
    return res;
}

}  // namespace aiomfac
