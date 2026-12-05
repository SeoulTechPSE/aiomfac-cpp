// LR, MR and SR terms: port of aiomfac_py lr.py, mr.py, sr.py and numerics.py (safe_exp).
#include "aiomfac/terms.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "aiomfac/params.hpp"

namespace aiomfac {

namespace {
constexpr double EPS = std::numeric_limits<double>::epsilon();
}

// ============================================================================================================ numerics
const double LNTINY = 0.49 * std::log(std::numeric_limits<double>::min());
const double LNHUGE = 0.49 * std::log(std::numeric_limits<double>::max());
const double LOGVAL_THRESHOLD = 0.4 * LNHUGE;
const double DTINY = std::sqrt(std::numeric_limits<double>::min());

double soft_bounds_external(double x, double l_lim, double u_lim) {
    double margin = 2.0e-2 * std::fabs(u_lim - l_lim);
    double ext_low = l_lim - margin, ext_up = u_lim + margin;
    if (x > u_lim) return std::min(u_lim + 1.0e-2 * std::log(std::fabs(x - (u_lim - 1.0))), ext_up);
    if (x < l_lim) return std::max(l_lim - 1.0e-2 * std::log(std::fabs(x - (l_lim + 1.0))), ext_low);
    return x;
}

double safe_exp(double x, double ln_limit) { return std::exp(soft_bounds_external(x, -ln_limit, ln_limit)); }

// ============================================================================================================ LR
namespace {
constexpr double DENS_WATER = 997.0;
constexpr double DIEL_WATER = 78.54;
}  // namespace

void debye_huckel_parameters(double T_K, double& A, double& b) {
    double sq = std::sqrt(DENS_WATER);
    A = 1.327757e5 * sq / std::pow(DIEL_WATER * T_K, 1.5);
    b = 6.359696 * sq / std::pow(DIEL_WATER * T_K, 0.5);
}

void lr_terms(const double* mmass_neutral, int n_neutral, const double* cation_z, const double* anion_z,
              const double* smc, const double* sma, int ngi, double T_K, LRTerms& out) {
    double A, b;
    debye_huckel_parameters(T_K, A, b);
    double s = 0.0;
    for (int i = 0; i < ngi; ++i) {
        double za2 = std::fabs(anion_z[i]) * std::fabs(anion_z[i]);
        double zc2 = cation_z[i] * cation_z[i];
        s += sma[i] * za2 + smc[i] * zc2;
    }
    double SI = 0.5 * s;
    double SI2 = std::sqrt(SI);
    double bb = 1.0 + b * SI2;
    double term_i = bb - 1.0 / bb - 2.0 * std::log(bb);
    double lrw1 = 2.0 * A / (b * b * b) * term_i;
    out.ln_gamma_neutral.resize(n_neutral);
    for (int i = 0; i < n_neutral; ++i) out.ln_gamma_neutral[i] = mmass_neutral[i] * lrw1;
    lrw1 = A * SI2 / bb;
    out.ln_gamma_cation.resize(ngi);
    out.ln_gamma_anion.resize(ngi);
    for (int i = 0; i < ngi; ++i) {
        double za2 = std::fabs(anion_z[i]) * std::fabs(anion_z[i]);
        double zc2 = cation_z[i] * cation_z[i];
        out.ln_gamma_cation[i] = -zc2 * lrw1;
        out.ln_gamma_anion[i] = -za2 * lrw1;
    }
    out.ionic_strength = SI;
}

// ============================================================================================================ SR
namespace {

/// SRgres: residual ln(gamma) of all species (no reference part). out has NK entries.
void sr_residual(const SRSystem& sys, const SRTemperatureEntry& t, const double* x, double* out,
                 std::vector<double>& work) {
    const int nk = sys.n_species(), ng = sys.n_groups();
    if (work.size() < 4 * static_cast<size_t>(ng)) work.resize(4 * static_cast<size_t>(ng));
    double* S1 = work.data();
    double* TH = S1 + ng;
    double* S4 = TH + ng;
    double* q = S4 + ng;           // first TH / S4, then gam
    double tot = 0.0;
    for (int k = 0; k < ng; ++k) S1[k] = 0.0;
    for (int i = 0; i < nk; ++i) {   // same summation order over i as the column-wise loop
        const double* nr = sys.SRNY.row(i);
        for (int k = 0; k < ng; ++k) S1[k] += nr[k] * x[i];
    }
    for (int k = 0; k < ng; ++k) tot += S1[k];
    double qx = 0.0;
    for (int k = 0; k < ng; ++k) {
        S1[k] /= tot;                    // XG
        qx += sys.Q[k] * S1[k];
    }
    for (int k = 0; k < ng; ++k) TH[k] = sys.Q[k] * S1[k] / qx;
    for (int i = 0; i < ng; ++i) {
        double s = 0.0;
        const double* pc = t.psiT.row(i);
        for (int k = 0; k < ng; ++k) s += pc[k] * TH[k];
        S4[i] = s;
    }
    for (int i = 0; i < ng; ++i) q[i] = TH[i] / S4[i];
    for (int k = 0; k < ng; ++k) {
        double s = 0.0;
        const double* pr = t.psi.row(k);
        for (int i = 0; i < ng; ++i) s += pr[i] * q[i];
        TH[k] = sys.Q[k] * (1.0 - std::log(S4[k]) - s);   // gam (TH no longer needed)
    }
    for (int i = 0; i < nk; ++i) {
        double s = 0.0;
        const double* nr = sys.SRNY.row(i);
        for (int k = 0; k < ng; ++k) s += nr[k] * TH[k];
        out[i] = s;
    }
}

void sr_prepare(const SRSystem& sys, double T_K, SRTemperatureEntry& t, std::vector<double>& work) {
    const int nk = sys.n_species(), ng = sys.n_groups(), nn = sys.n_neutral;
    t.psi = MatrixD(ng, ng);
    t.psiT = MatrixD(ng, ng);
    for (int i = 0; i < ng; ++i)
        for (int j = 0; j < ng; ++j) t.psiT(j, i) = t.psi(i, j) = std::exp(-sys.parA(i, j) / T_K);
    t.ref.assign(nk, 0.0);
    std::vector<double> e(nk), r(nk);
    for (int i = 0; i < nn; ++i) {
        double nsub = 0.0;
        for (int k = 0; k < ng; ++k) nsub += sys.SRNY(i, k);
        if (nsub > 1) {
            std::fill(e.begin(), e.end(), 0.0);
            e[i] = 1.0;
            sr_residual(sys, t, e.data(), r.data(), work);
            t.ref[i] = r[i];
        }
    }
    t.T_K = T_K;
}

}  // namespace

const SRTemperatureEntry& SRTemperatureCache::get(const SRSystem& sys, double T_K) {
    for (const auto& e : entries)
        if (e.T_K == T_K && e.psi.rows == sys.n_groups()) return e;
    SRTemperatureEntry* slot;
    if (entries.size() < MAX) {
        entries.emplace_back();
        slot = &entries.back();
    } else {
        slot = &entries[next];
        next = (next + 1) % MAX;
    }
    sr_prepare(sys, T_K, *slot, work);
    return *slot;
}

void sr_terms(const SRSystem& sys, double T_K, const double* x, SRTemperatureCache& cache, SRTerms& out) {
    const SRTemperatureEntry& t = cache.get(sys, T_K);
    const int nk = sys.n_species(), nn = sys.n_neutral;
    out.ln_gamma_r.resize(nk);
    out.ln_gamma_c.resize(nk);
    out.ln_gamma_c_inf.assign(nk, 0.0);
    out.ln_gamma_sr.resize(nk);
    out.ln_gamma_r_ref = t.ref;
    sr_residual(sys, t, x, out.ln_gamma_r.data(), cache.work);

    // SRgcomb
    double QSS = 0.0, RSS = 0.0;
    for (int i = 0; i < nk; ++i) {
        QSS += sys.QS[i] * x[i];
        RSS += sys.RS[i] * x[i];
    }
    for (int i = 0; i < nk; ++i) {
        double ViV = sys.RS[i] / RSS;
        double VQR = ViV * QSS / sys.QS[i];
        out.ln_gamma_c[i] = std::log(ViV) + 1.0 - ViV - 5.0 * sys.QS[i] * (std::log(VQR) + 1.0 - VQR);
    }
    for (int i = nn; i < nk; ++i) {   // water as reference solvent: RS = 0.92, QS = 1.40, l = -2.32
        double B = 5.0 * sys.QS[i] * std::log(sys.QS[i] / 1.40 * 0.92 / sys.RS[i]) + sys.XL[i] -
                   sys.RS[i] / 0.92 * (-2.32);
        out.ln_gamma_c_inf[i] = std::log(sys.RS[i] / 0.92) + B;
    }
    for (int i = 0; i < nk; ++i)
        out.ln_gamma_sr[i] = out.ln_gamma_c[i] + out.ln_gamma_r[i] - out.ln_gamma_r_ref[i] - out.ln_gamma_c_inf[i];
}

// ============================================================================================================ MR
namespace {
constexpr double UNDEFINED = -1000.0;
}

MRState build_mr_state(const Mixture& mixture) {
    const SRSystem& sr = mixture.sr;
    const int ngi = mixture.ngi, ngn = static_cast<int>(sr.solv_subs.size()), nn = mixture.n_neutral;
    MRState st;
    st.ngi = ngi;
    st.ngn = ngn;
    st.bnc = MatrixD(ngn, ngi, 0.0);
    st.cnc = MatrixD(ngn, ngi, 0.0);
    st.bna = MatrixD(ngn, ngi, 0.0);
    st.cna = MatrixD(ngn, ngi, 0.0);
    st.omegaNC = MatrixD(ngn, ngi, 1.2);
    st.omegaNA = MatrixD(ngn, ngi, 1.2);
    for (size_t i = 0; i < mixture.imaingroup.size(); ++i) {
        const int mg = mixture.imaingroup[i];
        for (int j = 0; j < sr.n_cation; ++j) {
            const int ion = sr.cations[j], nc = ion - 200;
            if (nc > MR_NC_COLS) throw std::invalid_argument("no main group <-> cation MR parameters for ion " + std::to_string(ion));
            st.bnc(i, j) = data::bTABnc[(mg - 1) * MR_NC_COLS + nc - 1];
            st.cnc(i, j) = data::cTABnc[(mg - 1) * MR_NC_COLS + nc - 1];
            if (sr.is_peg_system && (mg == 52 || mg == 68) && nc == 4) {
                st.bnc(i, j) = 3.0576783e-01;
                st.cnc(i, j) = 4.0411133e-01;
            }
            if (st.bnc(i, j) < UNDEFINED || st.cnc(i, j) < UNDEFINED)
                throw std::invalid_argument("main group " + std::to_string(mg) + " <-> cation " + std::to_string(ion) +
                                            " interaction is not defined (Fortran errorflagmix 1)");
        }
        for (int j = 0; j < sr.n_anion; ++j) {
            const int ion = sr.anions[j], na = ion - 240;
            if (na > MR_NA_COLS) throw std::invalid_argument("no main group <-> anion MR parameters for ion " + std::to_string(ion));
            st.bna(i, j) = data::bTABna[(mg - 1) * MR_NA_COLS + na - 1];
            st.cna(i, j) = data::cTABna[(mg - 1) * MR_NA_COLS + na - 1];
            if (sr.is_peg_system && (mg == 52 || mg == 68) && na == 21) {
                st.bna(i, j) = -2.1822703e-01;
                st.cna(i, j) = -1.2595744e-01;
            }
            if (st.bna(i, j) < UNDEFINED || st.cna(i, j) < UNDEFINED)
                throw std::invalid_argument("main group " + std::to_string(mg) + " <-> anion " + std::to_string(ion) +
                                            " interaction is not defined (Fortran errorflagmix 2)");
        }
    }
    st.BAC = MatrixD(ngi, ngi, 0.0);
    st.CAC = MatrixD(ngi, ngi, 0.0);
    st.Cnac1 = MatrixD(ngi, ngi, 0.0);
    st.Cnac2 = MatrixD(ngi, ngi, 0.0);
    st.omega = MatrixD(ngi, ngi, 0.8);
    st.omega2 = MatrixD(ngi, ngi, 0.6);
    for (int i = 0; i < sr.n_cation; ++i)
        for (int j = 0; j < sr.n_anion; ++j) {
            const int nc = sr.cations[i] - 200, na = sr.anions[j] - 240;
            const int t = (nc - 1) * 40 + (na - 1);
            st.BAC(i, j) = data::bTABAC[t];
            st.CAC(i, j) = data::cTABAC[t];
            st.Cnac1(i, j) = data::Cn1TABAC[t];
            st.Cnac2(i, j) = data::Cn2TABAC[t];
            st.omega2(i, j) = data::omega2TAB[t];
            st.omega(i, j) = data::omegaTAB[t];
            if (std::fabs(data::bTABAC[t]) < 1.0e-10 && !(nc == 5 && na == 7))
                throw std::invalid_argument("cation " + std::to_string(sr.cations[i]) + " <-> anion " +
                                            std::to_string(sr.anions[j]) +
                                            " interaction parameters are not defined (errorflagmix 9)");
        }
    st.Qcca.assign(static_cast<size_t>(ngi) * ngi * ngi, 0.0);
    st.Rcc = MatrixD(ngi, ngi, 0.0);
    for (int i = 0; i < sr.n_cation; ++i)
        for (int j = 0; j < sr.n_cation; ++j) {
            const int nc = sr.cations[i] - 200, nc2 = sr.cations[j] - 200;
            if (nc <= MR_RCC_DIM && nc2 <= MR_RCC_DIM) {
                st.Rcc(i, j) = data::RccTAB[(nc - 1) * MR_RCC_DIM + nc2 - 1];
                for (int k = 0; k < sr.n_anion; ++k)
                    st.Qcca[(static_cast<size_t>(i) * ngi + j) * ngi + k] =
                        data::qcca1TAB[((nc - 1) * MR_RCC_DIM + (nc2 - 1)) * 40 + (sr.anions[k] - 241)];
            }
        }
    auto has = [](const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); };
    st.RccInteract = sr.n_cation > 1 && has(sr.cations, 204) && has(sr.cations, 205);
    st.QccaInteract = st.RccInteract && has(sr.anions, 248);

    st.A = MatrixD(nn, ngn, 0.0);
    for (int i = 0; i < nn; ++i)
        for (int j = 0; j < ngn; ++j) st.A(i, j) = mixture.itab(i, sr.solv_subs[j] - 1);
    st.mw = mixture.subgroup_mw;
    return st;
}

void mr_terms(const Mixture& mixture, const MRState& st, const double* cation_z, const double* anion_z,
              const double* smc, const double* sma, const double* xn, double si, double sum_ion_molalities,
              double mean_solvent_mw, MRTerms& out, MRWork& w) {
    const int nn = mixture.n_neutral, ngi = mixture.ngi, ngn = st.ngn;
    const double mwater = 0.01801528;
    out.ln_gamma_neutral.assign(nn, 0.0);
    out.ln_gamma_cation.assign(ngi, 0.0);
    out.ln_gamma_anion.assign(ngi, 0.0);
    out.tmolal = 0.0;
    if (!(mixture.n_electrol > 0 && si > EPS)) return;

    // salt-free subgroup / main-group mole fractions and main-group molar masses
    w.sub_x.assign(ngn, 0.0); w.mg_x.assign(ngn, 0.0); w.mg_mk.assign(ngn, 0.0); w.mwx.assign(ngn, 0.0);
    double* sub_x = w.sub_x.data(); double* mg_x = w.mg_x.data(); double* mg_mk = w.mg_mk.data(); double* mwx = w.mwx.data();
    double tot = 0.0;
    for (int j = 0; j < ngn; ++j) {
        double s = 0.0;
        for (int i = 0; i < nn; ++i) s += xn[i] * st.A(i, j);
        sub_x[j] = s;
        tot += s;
    }
    if (tot > 0.0)
        for (int j = 0; j < ngn; ++j) sub_x[j] /= tot;
    for (int j = 0; j < ngn; ++j) {
        mg_x[mixture.maingroup_index[j]] += sub_x[j];
        mwx[mixture.maingroup_index[j]] += st.mw[j] * sub_x[j];
    }
    for (int g = 0; g < ngn; ++g) mg_mk[g] = mg_x[g] > 0.0 ? mwx[g] / mg_x[g] : 0.0;

    const double SI = si, SI2 = std::sqrt(SI);
    double Z = 0.0;
    for (int i = 0; i < ngi; ++i) Z += sma[i] * std::fabs(anion_z[i]) + smc[i] * cation_z[i];
    const double lrw1 = -0.5 / SI2;

    // cation-anion terms (NGI x NGI)
    const size_t n2 = static_cast<size_t>(ngi) * ngi;
    w.Bca.resize(n2); w.Cnca.resize(n2); w.BSca.resize(n2); w.CSca.resize(n2);
    double* Bca = w.Bca.data(); double* Cnca = w.Cnca.data(); double* BSca = w.BSca.data(); double* CSca = w.CSca.data();
    for (size_t t = 0; t < n2; ++t) {
        double oexp1 = st.omega.a[t] * SI2;
        Bca[t] = oexp1 > 300.0 ? st.BAC.a[t] : st.BAC.a[t] + st.CAC.a[t] * std::exp(-std::min(oexp1, 700.0));
        double oexp2 = st.omega2.a[t] * SI2;
        Cnca[t] = oexp2 > 300.0 ? st.Cnac1.a[t] : st.Cnac1.a[t] + st.Cnac2.a[t] * std::exp(-std::min(oexp2, 700.0));
        BSca[t] = lrw1 * st.omega.a[t] * (Bca[t] - st.BAC.a[t]);
        CSca[t] = lrw1 * st.omega2.a[t] * (Cnca[t] - st.Cnac1.a[t]);
    }
    // main group - ion terms (NGN x NGI)
    const size_t nm = static_cast<size_t>(ngn) * ngi;
    w.Bkc.resize(nm); w.Bka.resize(nm); w.BSkc.resize(nm); w.BSka.resize(nm);
    double* Bkc = w.Bkc.data(); double* Bka = w.Bka.data(); double* BSkc = w.BSkc.data(); double* BSka = w.BSka.data();
    for (size_t t = 0; t < nm; ++t) {
        if (SI2 > 250.0) {
            Bkc[t] = st.bnc.a[t];
            Bka[t] = st.bna.a[t];
        } else {
            Bkc[t] = st.bnc.a[t] + st.cnc.a[t] * std::exp(-st.omegaNC.a[t] * SI2);
            Bka[t] = st.bna.a[t] + st.cna.a[t] * std::exp(-st.omegaNA.a[t] * SI2);
        }
        BSkc[t] = lrw1 * st.omegaNC.a[t] * (Bkc[t] - st.bnc.a[t]);
        BSka[t] = lrw1 * st.omegaNA.a[t] * (Bka[t] - st.bna.a[t]);
    }

    double avg_mw = 0.0;
    for (int g = 0; g < ngn; ++g) avg_mw += mg_mk[g] * mg_x[g];

    // neutral part
    w.SumBm.assign(ngn, 0.0);
    double* SumBm = w.SumBm.data();
    double Sumkion1 = 0.0, Sumkion2 = 0.0;
    w.SumBcx.assign(ngi, 0.0); w.SumBax.assign(ngi, 0.0);
    double* SumBcx = w.SumBcx.data(); double* SumBax = w.SumBax.data();
    for (int g = 0; g < ngn; ++g)
        for (int j = 0; j < ngi; ++j) {
            const size_t t = static_cast<size_t>(g) * ngi + j;
            SumBm[g] += Bka[t] * sma[j] + Bkc[t] * smc[j];
            Sumkion1 += (Bka[t] + SI * BSka[t]) * mg_x[g] * sma[j] + (Bkc[t] + SI * BSkc[t]) * mg_x[g] * smc[j];
            Sumkion2 += BSka[t] * mg_x[g] * sma[j] + BSkc[t] * mg_x[g] * smc[j];
            SumBcx[j] += Bkc[t] * mg_x[g];
            SumBax[j] += Bka[t] * mg_x[g];
        }
    double SumCA1 = 0.0, SumBsCA = 0.0, SumCnca = 0.0, SumCsca = 0.0;
    w.SumCBca.assign(ngi, 0.0); w.SumABca.assign(ngi, 0.0);
    double* SumCBca = w.SumCBca.data(); double* SumABca = w.SumABca.data();
    for (int i = 0; i < ngi; ++i)
        for (int j = 0; j < ngi; ++j) {
            const size_t t = static_cast<size_t>(i) * ngi + j;
            const double pair = smc[i] * sma[j];
            const double M = Bca[t] + SI * BSca[t] + 2.0 * Z * Cnca[t] + Z * SI * CSca[t];
            SumCA1 += M * pair;
            SumBsCA += BSca[t] * pair;
            SumCnca += Cnca[t] * pair;
            SumCsca += CSca[t] * pair;
            SumCBca[i] += (Bca[t] + Z * Cnca[t]) * sma[j];
            SumABca[j] += (Bca[t] + Z * Cnca[t]) * smc[i];
        }
    double SumQ1 = 0.0, SumRc = 0.0;
    if (st.QccaInteract) {
        double s = 0.0;
        for (int i = 0; i < ngi; ++i)
            for (int j = i; j < ngi; ++j)
                for (int k = 0; k < ngi; ++k) s += st.qcca(i, j, k) * smc[i] * smc[j] * sma[k];
        SumQ1 = 2.0 * s;
    }
    if (st.RccInteract)
        for (int i = 0; i < ngi; ++i)
            for (int j = i; j < ngi; ++j) SumRc += st.Rcc(i, j) * smc[i] * smc[j];

    const int n_mg = static_cast<int>(mixture.imaingroup.size());
    w.gk.resize(n_mg);
    double* gk = w.gk.data();
    for (int g = 0; g < n_mg; ++g)
        gk[g] = SumBm[g] - mg_mk[g] / avg_mw * Sumkion1 - mg_mk[g] * SumCA1 - mg_mk[g] * SumQ1 - mg_mk[g] * SumRc;
    for (int i = 0; i < nn; ++i) {
        double s = 0.0;
        for (int g = 0; g < n_mg; ++g) s += mixture.itabmg(i, mixture.imaingroup[g] - 1) * gk[g];
        out.ln_gamma_neutral[i] = s;
    }

    // ions
    for (int i = 0; i < ngi; ++i) {
        const double zc = cation_z[i], zc2 = zc * zc;
        const double za = std::fabs(anion_z[i]), za2 = za * za;
        out.ln_gamma_cation[i] = SumBcx[i] / avg_mw + zc2 / (2.0 * avg_mw) * Sumkion2 + SumCBca[i] +
                                 0.5 * zc2 * SumBsCA + zc * SumCnca + 0.5 * zc2 * Z * SumCsca;
        out.ln_gamma_anion[i] = SumBax[i] / avg_mw + za2 / (2.0 * avg_mw) * Sumkion2 + SumABca[i] +
                                0.5 * za2 * SumBsCA + za * SumCnca + 0.5 * za2 * Z * SumCsca;
    }
    if (st.QccaInteract) {
        for (int i = 0; i < ngi; ++i) {
            double s = 0.0;
            for (int j = 0; j < ngi; ++j)
                for (int k = 0; k < ngi; ++k) s += st.qcca(i, j, k) * smc[j] * sma[k];
            out.ln_gamma_cation[i] += s;
        }
        for (int i = 0; i < ngi; ++i) {
            double s = 0.0;
            for (int j = 0; j < ngi; ++j)
                for (int l = j; l < ngi; ++l) s += st.qcca(j, l, i) * smc[j] * smc[l];
            out.ln_gamma_anion[i] += s;
        }
    }
    if (st.RccInteract)
        for (int i = 0; i < ngi; ++i) {
            double s = 0.0;
            for (int j = 0; j < ngi; ++j) s += st.Rcc(i, j) * smc[j];
            out.ln_gamma_cation[i] += s;
        }

    out.tmolal = std::log(mwater / mean_solvent_mw + mwater * sum_ion_molalities);
}

}  // namespace aiomfac
