// Model parameter tables (generated into src/params_data.cpp by tools/export_params.py from aiomfac_py's
// data/*.npz). All arrays are row-major (C order) with the shapes of aiomfac_py.params; indices are 0-based.
#pragma once

namespace aiomfac {

constexpr int N_MAIN_GROUPS = 76;   // ModSystemProp: Nmaingroups
constexpr int N_SUBGROUPS = 265;    // ModSystemProp: topsubno

namespace data {
// sr_params
extern const double R[265];
extern const double Q[265];
extern const double ARR[76 * 76];
extern const double BRR[76 * 76];
extern const double CRR[76 * 76];
// subgroup_params
extern const int NKTAB[265];
extern const double GroupMW[200];
extern const int Ioncharge[65];
extern const double SMWC[40];
extern const double SMWA[40];
extern const double lambdaIN[65];
// mr_params
extern const double bTABnc[76 * 23];
extern const double cTABnc[76 * 23];
extern const double bTABna[76 * 25];
extern const double cTABna[76 * 25];
extern const double bTABAC[40 * 40];
extern const double cTABAC[40 * 40];
extern const double Cn1TABAC[40 * 40];
extern const double Cn2TABAC[40 * 40];
extern const double omega2TAB[40 * 40];
extern const double omegaTAB[40 * 40];
extern const double TABhighestWTF[40 * 40];
extern const double TABKsp[40 * 40];
extern const double RccTAB[23 * 23];
extern const double qcca1TAB[23 * 23 * 40];
}  // namespace data

constexpr int MR_NC_COLS = 23;   // bTABnc / cTABnc columns (cations 201..223)
constexpr int MR_NA_COLS = 25;   // bTABna / cTABna columns (anions 241..265)
constexpr int MR_RCC_DIM = 23;   // RccTAB / qcca1TAB cation dimension

/// static main-group number of a subgroup (both 1-based)
inline int main_group(int subgroup) { return data::NKTAB[subgroup - 1]; }

/// relative charge of an ion subgroup (201..265); throws std::invalid_argument otherwise
int ion_charge(int subgroup);

}  // namespace aiomfac
