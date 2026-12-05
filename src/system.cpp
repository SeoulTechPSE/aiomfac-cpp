#include "aiomfac/system.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

#include "aiomfac/params.hpp"

namespace aiomfac {

namespace {
constexpr double EPS = std::numeric_limits<double>::epsilon();
constexpr double ARR_UNFITTED = -8.88888e5;
constexpr double PEG_R = 1.381433;
constexpr double PEG_Q = 3.0;
const int COMPLETION_TRIGGERS[] = {248, 250, 261, 262};

int find_index(const std::vector<int>& v, int x) {
    auto it = std::find(v.begin(), v.end(), x);
    return it == v.end() ? -1 : static_cast<int>(it - v.begin());
}
}  // namespace

int ion_charge(int subgroup) {
    if (subgroup < 201 || subgroup > N_SUBGROUPS)
        throw std::invalid_argument("subgroup " + std::to_string(subgroup) + " is not an ion");
    return data::Ioncharge[subgroup - 201];
}

SRSystem build_sr_system(const std::vector<Component>& components, bool assume_complete) {
    std::set<int> used;
    for (const auto& c : components)
        for (const auto& sq : c.subgroups) used.insert(sq.first);
    for (int s : used)
        if (s < 1 || s > N_SUBGROUPS) throw std::invalid_argument("unknown subgroup " + std::to_string(s));
    SRSystem sys;
    sys.is_peg_system = used.count(154) > 0;
    if (used.count(240))
        throw std::invalid_argument(
            "cation subgroup 240 is handled inconsistently in the Fortran source (ITABsr) - unsupported");
    if (!assume_complete)
        for (int t : COMPLETION_TRIGGERS)
            if (used.count(t))
                throw std::logic_error(
                    "systems containing H+, HSO4-, HCO3-, SO4-- or CO3-- must be completed first "
                    "(pass assume_complete=true with the completed list)");

    std::vector<const Component*> neutrals, electrolytes;
    for (const auto& c : components) {
        bool all_n = true, all_i = true;
        for (const auto& sq : c.subgroups) {
            if (sq.first <= 200) all_i = false; else all_n = false;
        }
        if (all_n) {
            if (!electrolytes.empty()) throw std::invalid_argument("neutral components must precede electrolyte components");
            neutrals.push_back(&c);
        } else if (all_i) {
            electrolytes.push_back(&c);
        } else {
            throw std::invalid_argument("component " + std::to_string(c.number) + " mixes neutral and ion subgroups");
        }
    }
    const int nn = static_cast<int>(neutrals.size());

    std::set<int> solv;
    for (auto* c : neutrals)
        for (const auto& sq : c->subgroups) solv.insert(sq.first);
    sys.solv_subs.assign(solv.begin(), solv.end());
    for (auto* c : electrolytes) {
        std::vector<int> subs;
        for (const auto& sq : c->subgroups) subs.push_back(sq.first);
        std::sort(subs.begin(), subs.end());
        for (int s : subs)
            if (find_index(sys.elect_subs, s) < 0) sys.elect_subs.push_back(s);
    }
    for (int s : sys.elect_subs) (s < 241 ? sys.cations : sys.anions).push_back(s);
    sys.n_neutral = nn;
    sys.n_cation = static_cast<int>(sys.cations.size());
    sys.n_anion = static_cast<int>(sys.anions.size());
    const int nk = sys.n_species();
    std::vector<int> all_subs = sys.solv_subs;
    all_subs.insert(all_subs.end(), sys.elect_subs.begin(), sys.elect_subs.end());
    const int ng = static_cast<int>(all_subs.size());
    auto col = [&](int s) { return find_index(all_subs, s); };

    sys.SRNY = MatrixD(nk, ng, 0.0);
    for (int i = 0; i < nn; ++i)
        for (const auto& sq : neutrals[i]->subgroups) sys.SRNY(i, col(sq.first)) += sq.second;
    for (int k = 0; k < sys.n_cation; ++k) sys.SRNY(nn + k, col(sys.cations[k])) = 1.0;
    for (int k = 0; k < sys.n_anion; ++k) sys.SRNY(nn + sys.n_cation + k, col(sys.anions[k])) = 1.0;

    sys.R.resize(ng);
    sys.Q.resize(ng);
    for (int j = 0; j < ng; ++j) {
        sys.R[j] = data::R[all_subs[j] - 1];
        sys.Q[j] = data::Q[all_subs[j] - 1];
    }
    if (sys.is_peg_system && col(154) >= 0) {
        sys.R[col(154)] = PEG_R;
        sys.Q[col(154)] = PEG_Q;
    }

    const int ngn = static_cast<int>(sys.solv_subs.size());
    sys.parA = MatrixD(ng, ng, 0.0);
    std::vector<int> mg(ngn);
    for (int j = 0; j < ngn; ++j) mg[j] = main_group(sys.solv_subs[j]);
    for (int j = 0; j < ngn; ++j)
        for (int l = 0; l < ngn; ++l) {
            double a = data::ARR[(mg[l] - 1) * N_MAIN_GROUPS + (mg[j] - 1)];
            if (a < ARR_UNFITTED)
                throw std::invalid_argument("interaction parameter between main groups " + std::to_string(mg[l]) +
                                            " and " + std::to_string(mg[j]) + " is not defined");
            if (mg[l] == mg[j] && std::fabs(a) > EPS)
                throw std::invalid_argument("self-interaction of main group " + std::to_string(mg[j]) + " is not zero");
            sys.parA(l, j) = a;
        }

    sys.RS.assign(nk, 0.0);
    sys.QS.assign(nk, 0.0);
    sys.XL.assign(nk, 0.0);
    for (int i = 0; i < nk; ++i) {
        double rs = 0.0, qs = 0.0;
        for (int j = 0; j < ng; ++j) {
            rs += sys.SRNY(i, j) * sys.R[j];
            qs += sys.SRNY(i, j) * sys.Q[j];
        }
        sys.RS[i] = rs;
        sys.QS[i] = qs;
        sys.XL[i] = 5.0 * (rs - qs) - rs + 1.0;
    }
    for (int s : sys.cations) sys.cation_z.push_back(ion_charge(s));
    for (int s : sys.anions) sys.anion_z.push_back(ion_charge(s));
    return sys;
}

Mixture build_mixture(const std::vector<Component>& components, bool assume_complete) {
    Mixture m;
    m.sr = build_sr_system(components, assume_complete);
    const SRSystem& sr = m.sr;
    const int nn = sr.n_neutral;
    m.components = components;
    m.n_neutral = nn;

    m.itab = Matrix<int>(nn, 200, 0);
    m.itabmg = Matrix<int>(nn, N_MAIN_GROUPS, 0);
    for (int i = 0; i < nn; ++i)
        for (const auto& sq : components[i].subgroups) {
            m.itab(i, sq.first - 1) += sq.second;
            m.itabmg(i, main_group(sq.first) - 1) += sq.second;
        }
    for (int sub : sr.solv_subs) {
        int g = main_group(sub);
        if (find_index(m.imaingroup, g) < 0) m.imaingroup.push_back(g);
    }
    for (int sub : sr.solv_subs) {
        m.maingroup_index.push_back(find_index(m.imaingroup, main_group(sub)));
        m.subgroup_mw.push_back(data::GroupMW[sub - 1] * 1.0e-3);
    }
    for (int k = 0; k < sr.n_cation; ++k) m.cat_index[sr.cations[k]] = k;
    for (int k = 0; k < sr.n_anion; ++k) m.an_index[sr.anions[k]] = k;

    auto nues = [](int kk, int jj) -> std::pair<int, int> {
        int zc = ion_charge(kk), za = std::abs(ion_charge(jj));
        if (zc == za) return {1, 1};
        return zc == 1 ? std::make_pair(2, 1) : std::make_pair(1, 2);
    };
    for (size_t e = nn; e < components.size(); ++e) {
        const Component& c = components[e];
        std::set<int> subs;
        for (const auto& sq : c.subgroups) subs.insert(sq.first);
        int kk = 0, jj = 0;
        for (int ion : sr.elect_subs)
            if (ion < 241 && subs.count(ion)) { kk = ion; break; }
        for (int ion : sr.elect_subs)
            if (ion > 240 && subs.count(ion)) { jj = ion; break; }
        if (kk == 0 || jj == 0)
            throw std::invalid_argument("electrolyte component " + std::to_string(c.number) + " (" + c.name +
                                        ") needs one cation and one anion subgroup");
        m.elect_comps.emplace_back(kk, jj);
    }
    for (int kk : sr.cations)
        for (int jj : sr.anions)
            if (std::find(m.elect_comps.begin(), m.elect_comps.end(), std::make_pair(kk, jj)) == m.elect_comps.end())
                m.elect_comps.emplace_back(kk, jj);
    m.n_electrol = static_cast<int>(m.elect_comps.size());
    for (const auto& kj : m.elect_comps) m.elect_nues.push_back(nues(kj.first, kj.second));

    m.n_indcomp = nn + m.n_electrol;
    m.mmass.assign(m.n_indcomp, 0.0);
    for (int i = 0; i < nn; ++i) {
        double mm = 0.0;
        for (int sub : sr.solv_subs) mm = mm + m.itab(i, sub - 1) * data::GroupMW[sub - 1] * 1.0e-3;
        m.mmass[i] = mm;
    }
    for (int k = 0; k < m.n_electrol; ++k) {
        int kk = m.elect_comps[k].first, jj = m.elect_comps[k].second;
        double mc = data::SMWC[kk - 201], ma = data::SMWA[jj - 241];
        if (mc < 0 || ma < 0)
            throw std::invalid_argument("molar mass of ion " + std::to_string(mc < 0 ? kk : jj) +
                                        " is not set in the parameter tables");
        m.mmass[nn + k] = (m.elect_nues[k].first * mc + m.elect_nues[k].second * ma) * 1.0e-3;
    }
    m.ngi = std::max(sr.n_cation, sr.n_anion);
    return m;
}

}  // namespace aiomfac
