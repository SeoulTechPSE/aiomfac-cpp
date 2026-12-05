// ActivityModel: port of aiomfac_py/model.py.
#include <cmath>
#include <stdexcept>
#include <string>

#include "aiomfac/activity_model.hpp"
#include "aiomfac/params.hpp"

namespace aiomfac {

namespace {
std::vector<int> invert_orig_index(const std::vector<int>& orig_index) {
    int n = 0;
    for (int v : orig_index)
        if (v >= 0) ++n;
    std::vector<int> inv(n, -1);
    for (size_t pos = 0; pos < orig_index.size(); ++pos)
        if (orig_index[pos] >= 0) inv[orig_index[pos]] = static_cast<int>(pos);
    return inv;
}
bool contains(const std::vector<int>& v, int x) {
    for (int a : v)
        if (a == x) return true;
    return false;
}
}  // namespace

ActivityModel::ActivityModel(const std::vector<Component>& components, bool assume_complete) {
    std::vector<Component> comps = components;
    for (size_t i = 0; i < comps.size(); ++i) orig_index_.push_back(static_cast<int>(i));
    bool auto_bisulfate = false, auto_carbonate = false, auto_carb_sulf = false;
    if (!assume_complete) {
        CompletionResult r = complete_components(comps);
        if (r.bicarbsyst || r.bisulfsyst) {
            comps = r.components;
            orig_index_ = invert_orig_index(r.orig_index);
            if (r.bicarbsyst && r.bisulfsyst) auto_carb_sulf = true;
            else if (r.bicarbsyst) auto_carbonate = true;
            else auto_bisulfate = true;
        }
        assume_complete = true;
    }
    mixture_ = build_mixture(comps, assume_complete);
    const SRSystem& sr = mixture_.sr;
    const int ngi = mixture_.ngi;
    cation_z_.assign(ngi, 0.0);
    anion_z_.assign(ngi, 0.0);
    for (int k = 0; k < sr.n_cation; ++k) cation_z_[k] = sr.cation_z[k];
    for (int k = 0; k < sr.n_anion; ++k) anion_z_[k] = sr.anion_z[k];
    mr_ = build_mr_state(mixture_);

    auto co2_index = [&]() {
        for (int i = 0; i < mixture_.n_neutral; ++i)
            if (mixture_.itab(i, 173 - 1) > 0) return i;
        return -1;
    };
    if (auto_bisulfate && contains(sr.cations, 205) && contains(sr.anions, 248) && contains(sr.anions, 261)) {
        bisulfate_ = true;
        idx_h_ = mixture_.cat_index.at(205);
        idx_hso4_ = mixture_.an_index.at(248);
        idx_so4_ = mixture_.an_index.at(261);
    }
    if (auto_carbonate) {
        int ic = co2_index();
        if (ic >= 0 && contains(sr.anions, 247) && contains(sr.anions, 250) && contains(sr.anions, 262)) {
            carbonate_ = true;
            idx_h_ = mixture_.cat_index.at(205);
            idx_oh_ = mixture_.an_index.at(247);
            idx_hco3_ = mixture_.an_index.at(250);
            idx_carb_ = mixture_.an_index.at(262);
            idx_co2_ = ic;
        }
    }
    if (auto_carb_sulf) {
        int ic = co2_index();
        if (ic >= 0 && contains(sr.anions, 247) && contains(sr.anions, 250) && contains(sr.anions, 262) &&
            contains(sr.anions, 248) && contains(sr.anions, 261)) {
            carb_sulf_ = true;
            idx_h_ = mixture_.cat_index.at(205);
            idx_oh_ = mixture_.an_index.at(247);
            idx_hco3_ = mixture_.an_index.at(250);
            idx_carb_ = mixture_.an_index.at(262);
            idx_hso4_ = mixture_.an_index.at(248);
            idx_so4_ = mixture_.an_index.at(261);
            idx_co2_ = ic;
            auto it = mixture_.cat_index.find(221);
            idx_ca_ = it == mixture_.cat_index.end() ? -1 : it->second;
        }
    }
}

void ActivityModel::x_from_molalities(const double* xn, const double* smc, const double* sma,
                                      std::vector<double>& x) const {
    const Mixture& m = mixture_;
    const int nn = m.n_neutral, nc = m.sr.n_cation, na = m.sr.n_anion;
    double mean_mw = 0.0;
    for (int i = 0; i < nn; ++i) mean_mw += m.mmass[i] * xn[i];
    x.resize(nn + nc + na);
    double sn = 0.0, sa = 0.0, sc = 0.0;
    for (int i = 0; i < nn; ++i) {
        x[i] = xn[i] / mean_mw;
        sn += x[i];
    }
    for (int i = 0; i < na; ++i) sa += sma[i];
    for (int i = 0; i < nc; ++i) sc += smc[i];
    const double sum_molal = sn + sa + sc;
    for (int i = 0; i < nn; ++i) x[i] /= sum_molal;
    for (int i = 0; i < nc; ++i) x[nn + i] = smc[i] / sum_molal;
    for (int i = 0; i < na; ++i) x[nn + nc + i] = sma[i] / sum_molal;
}

void ActivityModel::lr_mr_sr(double T_K, const double* smc, const double* sma, const double* xn, const double* x,
                             RangeTerms& out) {
    const Mixture& m = mixture_;
    const int nn = m.n_neutral, nc = m.sr.n_cation, na = m.sr.n_anion;
    double mean_mw = 0.0, sa = 0.0, sc = 0.0;
    for (int i = 0; i < nn; ++i) mean_mw += m.mmass[i] * xn[i];
    for (int i = 0; i < na; ++i) sa += sma[i];
    for (int i = 0; i < nc; ++i) sc += smc[i];
    const double sum_ion_m = sa + sc;
    lr_terms(m.mmass.data(), nn, cation_z_.data(), anion_z_.data(), smc, sma, m.ngi, T_K, out.lr);
    mr_terms(m, mr_, cation_z_.data(), anion_z_.data(), smc, sma, xn, out.lr.ionic_strength, sum_ion_m, mean_mw,
             out.mr, mr_work_);
    sr_terms(m.sr, T_K, x, sr_cache_, out.sr);
}

ActivityTerms ActivityModel::evaluate(const std::vector<double>& composition, double T_K, Basis basis) {
    const Mixture& m = mixture_;
    const SRSystem& sr = m.sr;
    const int nn = m.n_neutral, nc = sr.n_cation, na = sr.n_anion, ngi = m.ngi;
    if (composition.size() > orig_index_.size())
        throw std::invalid_argument("more composition entries than original input components");
    std::vector<double> inputconc(m.n_indcomp, 0.0);
    for (size_t i = 0; i < composition.size(); ++i) {
        const int pos = orig_index_[i];
        if (pos < 0)
            throw std::invalid_argument("input component " + std::to_string(i + 1) + " was removed/merged during completion");
        inputconc[pos] = composition[i];
    }
    std::vector<double> wtf = input_to_mass_frac(inputconc, m.mmass, nn, basis == Basis::Mole);
    std::vector<double> smc, sma;
    mass_frac_to_ion_molalities(wtf, m, smc, sma);

    std::vector<double> xn(nn);
    {
        double s = 0.0;
        for (int i = 0; i < nn; ++i) {
            xn[i] = wtf[i] / m.mmass[i];
            s += xn[i];
        }
        for (int i = 0; i < nn; ++i) xn[i] /= s;
    }

    if (bisulfate_) {
        BisulfateResult r = solve_bisulfate(*this, T_K, xn, smc, sma, idx_h_, idx_hso4_, idx_so4_);
        smc[idx_h_] = r.m_h;
        sma[idx_hso4_] = r.m_hso4;
        sma[idx_so4_] = r.m_so4;
    }

    // apply the molar amounts of a carbonate solve: wtf (neutrals), xn and the molalities change
    auto apply_molar = [&](const std::vector<double>& n_cat, const std::vector<double>& n_an,
                           const std::vector<double>& mol_neutral) {
        std::vector<double> smw_c(ngi, 0.0), smw_a(ngi, 0.0);
        for (int k = 0; k < nc; ++k) smw_c[k] = data::SMWC[sr.cations[k] - 201] * 1.0e-3;
        for (int k = 0; k < na; ++k) smw_a[k] = data::SMWA[sr.anions[k] - 241] * 1.0e-3;
        double solvmass = 0.0, msum = 0.0, cm = 0.0, am = 0.0;
        for (int i = 0; i < nn; ++i) {
            solvmass += mol_neutral[i] * m.mmass[i];
            msum += mol_neutral[i];
        }
        for (int k = 0; k < ngi; ++k) {
            cm += n_cat[k] * smw_c[k];
            am += n_an[k] * smw_a[k];
        }
        const double totmass = solvmass + cm + am;
        for (int i = 0; i < nn; ++i) {
            wtf[i] = mol_neutral[i] * m.mmass[i] / totmass;
            xn[i] = mol_neutral[i] / msum;
        }
        for (int k = 0; k < ngi; ++k) {
            smc[k] = n_cat[k] / solvmass;
            sma[k] = n_an[k] / solvmass;
        }
    };

    int co2_idx = -1;
    if (carb_sulf_) {
        co2_idx = idx_co2_;
        CarbSulfResult jr = solve_carb_sulf(*this, T_K, wtf, smc, sma, idx_h_, idx_oh_, idx_hco3_, idx_carb_,
                                            idx_hso4_, idx_so4_, idx_co2_, idx_ca_);
        std::vector<double> n_cat = smc, n_an = sma;
        n_cat[idx_h_] = jr.n_h;
        if (idx_ca_ >= 0 && jr.has_ca) n_cat[idx_ca_] = jr.n_ca;
        n_an[idx_hco3_] = jr.n_hco3;
        n_an[idx_carb_] = jr.n_carb;
        n_an[idx_oh_] = jr.n_oh;
        n_an[idx_hso4_] = jr.n_hso4;
        n_an[idx_so4_] = jr.n_sulf;
        apply_molar(n_cat, n_an, jr.mol_neutral);
    } else if (carbonate_) {
        co2_idx = idx_co2_;
        CarbonateResult cr = solve_carbonate(*this, T_K, wtf, smc, sma, idx_h_, idx_oh_, idx_hco3_, idx_carb_, idx_co2_);
        std::vector<double> n_cat = smc, n_an = sma;
        n_cat[idx_h_] = cr.n_h;
        n_an[idx_hco3_] = cr.n_hco3;
        n_an[idx_carb_] = cr.n_carb;
        n_an[idx_oh_] = cr.n_oh;
        apply_molar(n_cat, n_an, cr.mol_neutral);
    }

    ActivityTerms res;
    res.T_K = T_K;
    x_from_molalities(xn.data(), smc.data(), sma.data(), res.x);
    const std::vector<double>& x = res.x;
    RangeTerms t;
    lr_mr_sr(T_K, smc.data(), sma.data(), xn.data(), x.data(), t);
    const int nk = nn + nc + na;
    res.ln_gamma_lr.resize(nk);
    res.ln_gamma_mr.resize(nk);
    for (int i = 0; i < nn; ++i) {
        res.ln_gamma_lr[i] = t.lr.ln_gamma_neutral[i];
        res.ln_gamma_mr[i] = t.mr.ln_gamma_neutral[i];
    }
    for (int i = 0; i < nc; ++i) {
        res.ln_gamma_lr[nn + i] = t.lr.ln_gamma_cation[i];
        res.ln_gamma_mr[nn + i] = t.mr.ln_gamma_cation[i];
    }
    for (int i = 0; i < na; ++i) {
        res.ln_gamma_lr[nn + nc + i] = t.lr.ln_gamma_anion[i];
        res.ln_gamma_mr[nn + nc + i] = t.mr.ln_gamma_anion[i];
    }
    res.ln_gamma_sr = t.sr.ln_gamma_sr;
    std::vector<double>& lnlr = res.ln_gamma_lr;
    std::vector<double>& lnmr = res.ln_gamma_mr;
    std::vector<double>& lnsr = res.ln_gamma_sr;
    if (co2_idx >= 0) {   // GammaCO2(): overrides CO2(aq)'s own ln(gamma) terms
        lnmr[co2_idx] = gamma_co2_mr(m, smc.data(), sma.data());
        lnsr[co2_idx] = 0.0;
        lnlr[co2_idx] = 0.0;
    }
    const double tmolal = t.mr.tmolal;
    res.ln_gamma.assign(nk, -9999.9);
    res.gamma_neutral.assign(nn, 0.0);
    std::vector<double> gam_c(nc, 0.0), gam_a(na, 0.0);
    for (int i = 0; i < nn; ++i)
        if (wtf[i] > DTINY) {
            res.ln_gamma[i] = lnmr[i] + lnsr[i] + lnlr[i];
            res.gamma_neutral[i] = safe_exp(res.ln_gamma[i], LOGVAL_THRESHOLD);
        }
    for (int i = 0; i < nc; ++i)
        if (smc[i] > DTINY) {
            res.ln_gamma[nn + i] = lnmr[nn + i] + lnsr[nn + i] + lnlr[nn + i] - tmolal;
            gam_c[i] = safe_exp(res.ln_gamma[nn + i], LOGVAL_THRESHOLD);
        }
    for (int i = 0; i < na; ++i)
        if (sma[i] > DTINY) {
            const int s = nn + nc + i;
            res.ln_gamma[s] = lnmr[s] + lnsr[s] + lnlr[s] - tmolal;
            gam_a[i] = safe_exp(res.ln_gamma[s], LOGVAL_THRESHOLD);
        }
    res.activity.assign(m.n_indcomp, 0.0);
    for (int i = 0; i < nn; ++i) res.activity[i] = res.gamma_neutral[i] * x[i];
    for (int k = 0; k < m.n_electrol; ++k) {
        const int i = m.cat_index.at(m.elect_comps[k].first), j = m.an_index.at(m.elect_comps[k].second);
        if (smc[i] > 0.0 && sma[j] > 0.0 && gam_c[i] > 0.0 && gam_a[j] > 0.0) {
            const double nuc = m.elect_nues[k].first, nua = m.elect_nues[k].second;
            const double t1 = nuc * res.ln_gamma[nn + i] + nua * res.ln_gamma[nn + nc + j] + nuc * std::log(smc[i]) +
                              nua * std::log(sma[j]);
            res.activity[nn + k] = safe_exp(t1, LNHUGE);
        }
    }
    res.wtf = std::move(wtf);
    res.xn = std::move(xn);
    res.smc = std::move(smc);
    res.sma = std::move(sma);
    res.tmolal = tmolal;
    res.ionic_strength = t.lr.ionic_strength;
    return res;
}

}  // namespace aiomfac
