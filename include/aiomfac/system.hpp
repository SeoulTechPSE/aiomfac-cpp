// Mixture/system definition (port of aiomfac_py/system.py: SRSystem, Mixture, build_sr_system, build_mixture).
//
// Species order: neutral components (input order), then cations, then anions.
// Group order: neutral subgroups ascending, then ion subgroups in order of first appearance in the electrolytes.
#pragma once

#include <map>
#include <vector>

#include "aiomfac/component.hpp"

namespace aiomfac {

/// Small dense row-major matrix.
template <class T>
struct Matrix {
    int rows = 0, cols = 0;
    std::vector<T> a;
    Matrix() = default;
    Matrix(int r, int c, T v = T()) : rows(r), cols(c), a(static_cast<size_t>(r) * c, v) {}
    T& operator()(int i, int j) { return a[static_cast<size_t>(i) * cols + j]; }
    const T& operator()(int i, int j) const { return a[static_cast<size_t>(i) * cols + j]; }
    T* row(int i) { return a.data() + static_cast<size_t>(i) * cols; }
    const T* row(int i) const { return a.data() + static_cast<size_t>(i) * cols; }
};
using MatrixD = Matrix<double>;

struct SRSystem {
    int n_neutral = 0, n_cation = 0, n_anion = 0;
    std::vector<int> solv_subs;      // neutral subgroups present (ascending)
    std::vector<int> elect_subs;     // ion subgroups present
    std::vector<int> cations;        // cation subgroup numbers in species order
    std::vector<int> anions;         // anion subgroup numbers in species order
    std::vector<double> cation_z, anion_z;
    MatrixD SRNY;                    // (NK, NG) number of group j in species i
    std::vector<double> R, Q;        // (NG)
    std::vector<double> RS, QS, XL;  // (NK)
    MatrixD parA;                    // (NG, NG); ion rows/columns are zero
    bool is_peg_system = false;

    int n_species() const { return n_neutral + n_cation + n_anion; }
    int n_groups() const { return static_cast<int>(solv_subs.size() + elect_subs.size()); }
};

/// Build the SR system for completed components (neutrals first). Throws std::invalid_argument for unsupported
/// or inconsistent input, and std::logic_error for an incomplete bisulfate/bicarbonate system when
/// assume_complete is false.
SRSystem build_sr_system(const std::vector<Component>& components, bool assume_complete = false);

struct Mixture {
    SRSystem sr;
    std::vector<Component> components;   // completed components (neutrals first, then electrolytes)
    int n_neutral = 0, n_electrol = 0, n_indcomp = 0;
    int ngi = 0;                         // max(#cations, #anions)
    Matrix<int> itab;                    // (n_neutral, 200) subgroup counts of the neutral components
    Matrix<int> itabmg;                  // (n_neutral, 76) main-group counts
    std::vector<int> imaingroup;         // distinct neutral main groups, order of first appearance
    std::vector<int> maingroup_index;    // (NGN) index into imaingroup for each neutral subgroup
    std::vector<double> subgroup_mw;     // (NGN) neutral subgroup molar masses [kg/mol]
    std::vector<std::pair<int, int>> elect_comps;   // (cation ID, anion ID) of each electrolyte component
    std::vector<std::pair<int, int>> elect_nues;    // stoichiometric numbers (cation, anion)
    std::vector<double> mmass;           // (n_indcomp) molar masses [kg/mol]
    std::map<int, int> cat_index;        // cation ID -> position among the cations
    std::map<int, int> an_index;         // anion ID -> position among the anions

    int n_cation() const { return sr.n_cation; }
    int n_anion() const { return sr.n_anion; }
};

Mixture build_mixture(const std::vector<Component>& components, bool assume_complete = false);

}  // namespace aiomfac
