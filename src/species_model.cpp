// SpeciesModel: ln a(n) and its exact Jacobian (port of aiomfac_py/ad_activity.py).
#include "aiomfac/species_model.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "aiomfac/dual.hpp"
#include "aiomfac/params.hpp"

namespace aiomfac {

namespace {
constexpr double MWATER = 0.01801528;
constexpr double EPS = std::numeric_limits<double>::epsilon();
constexpr int CHUNK = 8;
}  // namespace

SpeciesModel::SpeciesModel(const std::vector<Component>& components, bool assume_complete,
                           const std::vector<std::pair<bool, int>>& ions, bool co2)
    : model_(components, assume_complete) {
    const Mixture& m = model_.mixture();
    nn_ = m.n_neutral;
    nc_ = m.sr.n_cation;
    na_ = m.sr.n_anion;
    ngi_ = std::max(m.ngi, 1);
    ngn_ = static_cast<int>(m.sr.solv_subs.size());
    n_mg_ = static_cast<int>(m.imaingroup.size());
    ng_ = m.sr.n_groups();
    nk_ = m.sr.n_species();
    N_ = nn_ + static_cast<int>(ions.size()) + (co2 ? 1 : 0);
    kco2_ = co2 ? N_ - 1 : -1;
    for (size_t k = 0; k < ions.size(); ++k) {
        const bool is_cat = ions[k].first;
        const int ix = ions[k].second;
        if (ix < 0 || ix >= (is_cat ? nc_ : na_)) throw std::invalid_argument("ion index out of range");
        (is_cat ? cat_sp_ : an_sp_).push_back(nn_ + static_cast<int>(k));
        (is_cat ? cat_ix_ : an_ix_).push_back(ix);
    }
    cz_.assign(ngi_, 0.0);
    az_.assign(ngi_, 0.0);
    for (int k = 0; k < static_cast<int>(model_.cation_z().size()); ++k) cz_[k] = model_.cation_z()[k];
    for (int k = 0; k < static_cast<int>(model_.anion_z().size()); ++k) az_[k] = model_.anion_z()[k];
    mm_.assign(m.mmass.begin(), m.mmass.begin() + nn_);
    for (int c : m.sr.cations) lam_c_.push_back(data::lambdaIN[c - 201]);
    for (int a : m.sr.anions) lam_a_.push_back(data::lambdaIN[a - 201]);
    mr_ = build_mr_state(m);
}

void SpeciesModel::prepare(double T_K) {
    if (T_K == T_) return;
    const SRSystem& sr = model_.mixture().sr;
    debye_huckel_parameters(T_K, A_dh_, b_dh_);
    SRTemperatureCache cache;
    const SRTemperatureEntry& t = cache.get(sr, T_K);
    psi_ = t.psi;
    psiT_ = t.psiT;
    ref_plus_cinf_ = t.ref;
    for (int i = nn_; i < nk_; ++i) {
        const double B = 5.0 * sr.QS[i] * std::log(sr.QS[i] / 1.40 * 0.92 / sr.RS[i]) + sr.XL[i] -
                         sr.RS[i] / 0.92 * (-2.32);
        ref_plus_cinf_[i] += std::log(sr.RS[i] / 0.92) + B;
    }
    T_ = T_K;
}

template <class S>
void SpeciesModel::eval(const S* n, S* out) {
    using std::exp;
    using std::log;
    using std::sqrt;
    const Mixture& m = model_.mixture();
    const SRSystem& sr = m.sr;
    const int nn = nn_, ngi = ngi_, nc = nc_, na = na_, ngn = ngn_;

    // composition
    S solv(0.0), sumnw(0.0);
    for (int i = 0; i < nn; ++i) {
        solv += n[i] * mm_[i];
        sumnw += n[i];
    }
    std::vector<S> xn(nn), smc(ngi, S(0.0)), sma(ngi, S(0.0));
    for (int i = 0; i < nn; ++i) xn[i] = n[i] / sumnw;
    for (size_t k = 0; k < cat_sp_.size(); ++k) smc[cat_ix_[k]] = n[cat_sp_[k]] / solv;
    for (size_t k = 0; k < an_sp_.size(); ++k) sma[an_ix_[k]] = n[an_sp_[k]] / solv;
    S mean_mw(0.0);
    for (int i = 0; i < nn; ++i) mean_mw += mm_[i] * xn[i];
    S sum_ion(0.0), sum_mn(0.0);
    for (int i = 0; i < na; ++i) sum_ion += sma[i];
    for (int i = 0; i < nc; ++i) sum_ion += smc[i];
    std::vector<S> x(nk_);
    for (int i = 0; i < nn; ++i) {
        x[i] = xn[i] / mean_mw;
        sum_mn += x[i];
    }
    const S sum_molal = sum_mn + sum_ion;
    for (int i = 0; i < nn; ++i) x[i] = x[i] / sum_molal;
    for (int i = 0; i < nc; ++i) x[nn + i] = smc[i] / sum_molal;
    for (int i = 0; i < na; ++i) x[nn + nc + i] = sma[i] / sum_molal;
    const S ln_tail = log(sumnw) + log(mean_mw) + log(sum_molal);
    const S ln_solv = log(solv);

    // LR
    S SI(0.0);
    for (int i = 0; i < ngi; ++i) SI += sma[i] * (az_[i] * az_[i]) + smc[i] * (cz_[i] * cz_[i]);
    SI = SI * 0.5;
    const S SI2 = value(SI) > 0.0 ? sqrt(SI) : S(0.0);
    const S bb = 1.0 + b_dh_ * SI2;
    const S lrw = 2.0 * A_dh_ / (b_dh_ * b_dh_ * b_dh_) * (bb - 1.0 / bb - 2.0 * log(bb));
    const S w_lr = A_dh_ * SI2 / bb;

    // MR
    std::vector<S> mr_n(nn, S(0.0)), mr_c(ngi, S(0.0)), mr_a(ngi, S(0.0));
    S tmolal(0.0);
    if (m.n_electrol > 0 && value(SI) > EPS) {
        const MRState& st = mr_;
        std::vector<S> sub_x(ngn, S(0.0)), mg_x(ngn, S(0.0)), mwx(ngn, S(0.0)), mg_mk(ngn, S(0.0));
        S tot(0.0);
        for (int j = 0; j < ngn; ++j) {
            for (int i = 0; i < nn; ++i) sub_x[j] += xn[i] * st.A(i, j);
            tot += sub_x[j];
        }
        if (value(tot) > 0.0)
            for (int j = 0; j < ngn; ++j) sub_x[j] = sub_x[j] / tot;
        for (int j = 0; j < ngn; ++j) {
            mg_x[m.maingroup_index[j]] += sub_x[j];
            mwx[m.maingroup_index[j]] += st.mw[j] * sub_x[j];
        }
        for (int g = 0; g < ngn; ++g) mg_mk[g] = value(mg_x[g]) > 0.0 ? mwx[g] / mg_x[g] : S(0.0);
        S Z(0.0);
        for (int i = 0; i < ngi; ++i) Z += sma[i] * std::fabs(az_[i]) + smc[i] * cz_[i];
        const S lrw1 = -0.5 / SI2;
        const int mgi = m.ngi;   // MR tables are sized with the true NGI (>= 1 here, since there are ions)
        std::vector<S> Bca(mgi * mgi), Cnca(mgi * mgi), BSca(mgi * mgi), CSca(mgi * mgi);
        for (int t = 0; t < mgi * mgi; ++t) {
            const S oexp1 = st.omega.a[t] * SI2;
            Bca[t] = value(oexp1) > 300.0 ? S(st.BAC.a[t]) : st.BAC.a[t] + st.CAC.a[t] * exp(-min(oexp1, 700.0));
            const S oexp2 = st.omega2.a[t] * SI2;
            Cnca[t] = value(oexp2) > 300.0 ? S(st.Cnac1.a[t]) : st.Cnac1.a[t] + st.Cnac2.a[t] * exp(-min(oexp2, 700.0));
            BSca[t] = lrw1 * st.omega.a[t] * (Bca[t] - st.BAC.a[t]);
            CSca[t] = lrw1 * st.omega2.a[t] * (Cnca[t] - st.Cnac1.a[t]);
        }
        std::vector<S> Bkc(ngn * mgi), Bka(ngn * mgi), BSkc(ngn * mgi), BSka(ngn * mgi);
        const bool big = value(SI2) > 250.0;
        for (int t = 0; t < ngn * mgi; ++t) {
            Bkc[t] = big ? S(st.bnc.a[t]) : st.bnc.a[t] + st.cnc.a[t] * exp(-st.omegaNC.a[t] * SI2);
            Bka[t] = big ? S(st.bna.a[t]) : st.bna.a[t] + st.cna.a[t] * exp(-st.omegaNA.a[t] * SI2);
            BSkc[t] = lrw1 * st.omegaNC.a[t] * (Bkc[t] - st.bnc.a[t]);
            BSka[t] = lrw1 * st.omegaNA.a[t] * (Bka[t] - st.bna.a[t]);
        }
        S avg_mw(0.0);
        for (int g = 0; g < ngn; ++g) avg_mw += mg_mk[g] * mg_x[g];
        std::vector<S> SumBm(ngn, S(0.0)), SumBcx(mgi, S(0.0)), SumBax(mgi, S(0.0));
        S Sumkion1(0.0), Sumkion2(0.0);
        for (int g = 0; g < ngn; ++g)
            for (int j = 0; j < mgi; ++j) {
                const int t = g * mgi + j;
                SumBm[g] += Bka[t] * sma[j] + Bkc[t] * smc[j];
                Sumkion1 += (Bka[t] + SI * BSka[t]) * mg_x[g] * sma[j] + (Bkc[t] + SI * BSkc[t]) * mg_x[g] * smc[j];
                Sumkion2 += BSka[t] * mg_x[g] * sma[j] + BSkc[t] * mg_x[g] * smc[j];
                SumBcx[j] += Bkc[t] * mg_x[g];
                SumBax[j] += Bka[t] * mg_x[g];
            }
        S SumCA1(0.0), SumBsCA(0.0), SumCn(0.0), SumCs(0.0);
        std::vector<S> SumCBca(mgi, S(0.0)), SumABca(mgi, S(0.0));
        for (int i = 0; i < mgi; ++i)
            for (int j = 0; j < mgi; ++j) {
                const int t = i * mgi + j;
                const S pair = smc[i] * sma[j];
                SumCA1 += (Bca[t] + SI * BSca[t] + 2.0 * Z * Cnca[t] + Z * SI * CSca[t]) * pair;
                SumBsCA += BSca[t] * pair;
                SumCn += Cnca[t] * pair;
                SumCs += CSca[t] * pair;
                SumCBca[i] += (Bca[t] + Z * Cnca[t]) * sma[j];
                SumABca[j] += (Bca[t] + Z * Cnca[t]) * smc[i];
            }
        S SumQ1(0.0), SumRc(0.0);
        if (st.QccaInteract) {
            for (int i = 0; i < mgi; ++i)
                for (int j = i; j < mgi; ++j)
                    for (int k = 0; k < mgi; ++k) SumQ1 += st.qcca(i, j, k) * smc[i] * smc[j] * sma[k];
            SumQ1 = 2.0 * SumQ1;
        }
        if (st.RccInteract)
            for (int i = 0; i < mgi; ++i)
                for (int j = i; j < mgi; ++j) SumRc += st.Rcc(i, j) * smc[i] * smc[j];
        std::vector<S> gk(n_mg_);
        for (int g = 0; g < n_mg_; ++g)
            gk[g] = SumBm[g] - mg_mk[g] / avg_mw * Sumkion1 - mg_mk[g] * SumCA1 - mg_mk[g] * SumQ1 - mg_mk[g] * SumRc;
        for (int i = 0; i < nn; ++i)
            for (int g = 0; g < n_mg_; ++g) mr_n[i] += static_cast<double>(m.itabmg(i, m.imaingroup[g] - 1)) * gk[g];
        for (int i = 0; i < mgi; ++i) {
            const double zc = cz_[i], zc2 = zc * zc, za = std::fabs(az_[i]), za2 = za * za;
            mr_c[i] = SumBcx[i] / avg_mw + zc2 / (2.0 * avg_mw) * Sumkion2 + SumCBca[i] + 0.5 * zc2 * SumBsCA +
                      zc * SumCn + 0.5 * zc2 * Z * SumCs;
            mr_a[i] = SumBax[i] / avg_mw + za2 / (2.0 * avg_mw) * Sumkion2 + SumABca[i] + 0.5 * za2 * SumBsCA +
                      za * SumCn + 0.5 * za2 * Z * SumCs;
        }
        if (st.QccaInteract) {
            for (int i = 0; i < mgi; ++i)
                for (int j = 0; j < mgi; ++j)
                    for (int k = 0; k < mgi; ++k) mr_c[i] += st.qcca(i, j, k) * smc[j] * sma[k];
            for (int i = 0; i < mgi; ++i)
                for (int j = 0; j < mgi; ++j)
                    for (int l = j; l < mgi; ++l) mr_a[i] += st.qcca(j, l, i) * smc[j] * smc[l];
        }
        if (st.RccInteract)
            for (int i = 0; i < mgi; ++i)
                for (int j = 0; j < mgi; ++j) mr_c[i] += st.Rcc(i, j) * smc[j];
        tmolal = log(MWATER / mean_mw + MWATER * sum_ion);
    }

    // SR
    const int ng = ng_, nk = nk_;
    std::vector<S> S1(ng, S(0.0)), TH(ng), S4(ng, S(0.0)), q(ng), gam(ng), srt(nk);
    S tot(0.0), qx(0.0);
    for (int i = 0; i < nk; ++i)
        for (int k = 0; k < ng; ++k)
            if (sr.SRNY(i, k) != 0.0) S1[k] += sr.SRNY(i, k) * x[i];
    for (int k = 0; k < ng; ++k) tot += S1[k];
    for (int k = 0; k < ng; ++k) {
        S1[k] = S1[k] / tot;
        qx += sr.Q[k] * S1[k];
    }
    for (int k = 0; k < ng; ++k) TH[k] = sr.Q[k] * S1[k] / qx;
    for (int i = 0; i < ng; ++i)
        for (int k = 0; k < ng; ++k) S4[i] += psiT_(i, k) * TH[k];
    for (int i = 0; i < ng; ++i) q[i] = TH[i] / S4[i];
    for (int k = 0; k < ng; ++k) {
        S s(0.0);
        for (int i = 0; i < ng; ++i) s += psi_(k, i) * q[i];
        gam[k] = sr.Q[k] * (1.0 - log(S4[k]) - s);
    }
    S QSS(0.0), RSS(0.0);
    for (int i = 0; i < nk; ++i) {
        QSS += sr.QS[i] * x[i];
        RSS += sr.RS[i] * x[i];
    }
    for (int i = 0; i < nk; ++i) {
        S lnR(0.0);
        for (int k = 0; k < ng; ++k)
            if (sr.SRNY(i, k) != 0.0) lnR += sr.SRNY(i, k) * gam[k];
        const S ViV = sr.RS[i] / RSS;
        const S VQR = ViV * QSS / sr.QS[i];
        const S lnC = log(ViV) + 1.0 - ViV - 5.0 * sr.QS[i] * (log(VQR) + 1.0 - VQR);
        srt[i] = lnC + lnR - ref_plus_cinf_[i];
    }

    // assemble
    for (int i = 0; i < nn; ++i) out[i] = mm_[i] * lrw + mr_n[i] + srt[i] + (log(n[i]) - ln_tail);
    for (size_t k = 0; k < cat_sp_.size(); ++k) {
        const int ix = cat_ix_[k], s = cat_sp_[k];
        out[s] = mr_c[ix] + srt[nn + ix] + (-(cz_[ix] * cz_[ix]) * w_lr) - tmolal + log(n[s]) - ln_solv;
    }
    for (size_t k = 0; k < an_sp_.size(); ++k) {
        const int ix = an_ix_[k], s = an_sp_[k];
        out[s] = mr_a[ix] + srt[nn + nc + ix] + (-(az_[ix] * az_[ix]) * w_lr) - tmolal + log(n[s]) - ln_solv;
    }
    if (kco2_ >= 0) {
        S lc(0.0), la(0.0);
        for (int i = 0; i < nc; ++i) lc += smc[i] * lam_c_[i];
        for (int i = 0; i < na; ++i) la += sma[i] * lam_a_[i];
        out[kco2_] = 2.0 * lc + 2.0 * la + log(n[kco2_]) - ln_solv;
    }
}

void SpeciesModel::ln_a(const double* n, double T_K, double* out) {
    prepare(T_K);
    eval<double>(n, out);
}

void SpeciesModel::jacobian(const double* n, double T_K, double* J) { ln_a_and_jacobian(n, T_K, nullptr, J); }

void SpeciesModel::ln_a_and_jacobian(const double* n, double T_K, double* out, double* J) {
    prepare(T_K);
    const int N = N_;
    std::vector<Dual<CHUNK>> nd(N), od(N);
    for (int c0 = 0; c0 < N; c0 += CHUNK) {
        for (int j = 0; j < N; ++j) {
            nd[j] = Dual<CHUNK>(n[j]);
            if (j >= c0 && j < c0 + CHUNK) nd[j].d[j - c0] = 1.0;
        }
        eval<Dual<CHUNK>>(nd.data(), od.data());
        for (int i = 0; i < N; ++i)
            for (int k = 0; k < CHUNK && c0 + k < N; ++k) J[static_cast<size_t>(i) * N + c0 + k] = od[i].d[k];
        if (out && c0 == 0)
            for (int i = 0; i < N; ++i) out[i] = od[i].v;
    }
}

template void SpeciesModel::eval<double>(const double*, double*);
template void SpeciesModel::eval<Dual<CHUNK>>(const Dual<CHUNK>*, Dual<CHUNK>*);

}  // namespace aiomfac
