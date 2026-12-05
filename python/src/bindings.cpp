// pybind11 module aiomfac_cpp._core: the C++ activity-coefficient core for Python.
//
// CoreModel mirrors the parts of aiomfac_py.ActivityModel that the solvers call (evaluate, lr_mr_sr,
// _x_from_molalities); aiomfac_cpp.patch puts them behind aiomfac_py's own ActivityModel.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "aiomfac/activity_model.hpp"
#include "aiomfac/species_model.hpp"
#include "aiomfac/lle.hpp"
#include "aiomfac/spinodal.hpp"
#include "aiomfac/gp_partition.hpp"

namespace py = pybind11;
using namespace aiomfac;

namespace {

using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

py::array_t<double> to_np(const std::vector<double>& v) {
    py::array_t<double> a(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

const double* ptr(const Arr& a, py::ssize_t need, const char* what) {
    if (a.ndim() != 1 || a.shape(0) < need)
        throw std::invalid_argument(std::string(what) + ": expected a 1-d array with at least " + std::to_string(need) +
                                    " entries");
    return a.data();
}

// result objects with the attribute names of aiomfac_py's LRTerms / MRTerms / SRTerms
struct PyLR {
    py::array_t<double> ln_gamma_neutral, ln_gamma_cation, ln_gamma_anion;
    double ionic_strength;
};
struct PyMR {
    py::array_t<double> ln_gamma_neutral, ln_gamma_cation, ln_gamma_anion;
    double tmolal;
};
struct PySR {
    py::array_t<double> ln_gamma_c, ln_gamma_r, ln_gamma_r_ref, ln_gamma_c_inf, ln_gamma_sr;
};

class CoreModel {
public:
    CoreModel(const std::vector<std::tuple<int, std::string, std::vector<std::pair<int, int>>>>& comps,
              bool assume_complete) {
        std::vector<Component> cs;
        for (const auto& c : comps) cs.push_back({std::get<0>(c), std::get<1>(c), std::get<2>(c)});
        model_ = std::make_unique<ActivityModel>(cs, assume_complete);
    }

    py::array_t<double> x_from_molalities(const Arr& xn, const Arr& smc, const Arr& sma) {
        const Mixture& m = model_->mixture();
        model_->x_from_molalities(ptr(xn, m.n_neutral, "xn"), ptr(smc, m.n_cation(), "smc"), ptr(sma, m.n_anion(), "sma"),
                                  x_);
        return to_np(x_);
    }

    py::tuple lr_mr_sr(double T_K, const Arr& smc, const Arr& sma, const Arr& xn, const Arr& x) {
        const Mixture& m = model_->mixture();
        model_->lr_mr_sr(T_K, ptr(smc, m.ngi, "smc"), ptr(sma, m.ngi, "sma"), ptr(xn, m.n_neutral, "xn"),
                         ptr(x, m.sr.n_species(), "x"), terms_);
        PyLR lr{to_np(terms_.lr.ln_gamma_neutral), to_np(terms_.lr.ln_gamma_cation), to_np(terms_.lr.ln_gamma_anion),
                terms_.lr.ionic_strength};
        PyMR mr{to_np(terms_.mr.ln_gamma_neutral), to_np(terms_.mr.ln_gamma_cation), to_np(terms_.mr.ln_gamma_anion),
                terms_.mr.tmolal};
        PySR sr{to_np(terms_.sr.ln_gamma_c), to_np(terms_.sr.ln_gamma_r), to_np(terms_.sr.ln_gamma_r_ref),
                to_np(terms_.sr.ln_gamma_c_inf), to_np(terms_.sr.ln_gamma_sr)};
        return py::make_tuple(lr, mr, sr);
    }

    /// keyword arguments of aiomfac_py.model.ActivityTerms
    py::dict evaluate(const Arr& composition, double T_K, const std::string& basis) {
        if (basis != "mass" && basis != "mole") throw std::invalid_argument("basis must be 'mass' or 'mole'");
        if (composition.ndim() != 1) throw std::invalid_argument("composition must be 1-d");
        std::vector<double> comp(composition.data(), composition.data() + composition.shape(0));
        ActivityTerms r = model_->evaluate(comp, T_K, basis == "mole" ? Basis::Mole : Basis::Mass);
        py::dict d;
        d["T_K"] = r.T_K;
        d["wtf"] = to_np(r.wtf);
        d["x"] = to_np(r.x);
        d["xn"] = to_np(r.xn);
        d["smc"] = to_np(r.smc);
        d["sma"] = to_np(r.sma);
        d["ln_gamma_lr"] = to_np(r.ln_gamma_lr);
        d["ln_gamma_mr"] = to_np(r.ln_gamma_mr);
        d["ln_gamma_sr"] = to_np(r.ln_gamma_sr);
        d["tmolal"] = r.tmolal;
        d["ln_gamma"] = to_np(r.ln_gamma);
        d["gamma_neutral"] = to_np(r.gamma_neutral);
        d["activity"] = to_np(r.activity);
        d["ionic_strength"] = r.ionic_strength;
        return d;
    }

    const Mixture& mixture() const { return model_->mixture(); }

private:
    std::unique_ptr<ActivityModel> model_;
    std::vector<double> x_;
    RangeTerms terms_;
};

using CompList = std::vector<std::tuple<int, std::string, std::vector<std::pair<int, int>>>>;

/// ln a(n) of a liquid with explicit species and its exact Jacobian (aiomfac_py.ad_activity in C++)
class PySpeciesModel {
public:
    PySpeciesModel(const CompList& comps, bool assume_complete, const std::vector<std::pair<bool, int>>& ions,
                   bool co2) {
        std::vector<Component> cs;
        for (const auto& c : comps) cs.push_back({std::get<0>(c), std::get<1>(c), std::get<2>(c)});
        m_ = std::make_unique<SpeciesModel>(cs, assume_complete, ions, co2);
    }
    int n_species() const { return m_->n_species(); }

    py::array_t<double> ln_a(const Arr& n, double T_K) {
        const int N = m_->n_species();
        py::array_t<double> out(N);
        m_->ln_a(ptr(n, N, "n"), T_K, out.mutable_data());
        return out;
    }
    py::array_t<double> jacobian(const Arr& n, double T_K) {
        const int N = m_->n_species();
        py::array_t<double> J({N, N});
        m_->jacobian(ptr(n, N, "n"), T_K, J.mutable_data());
        return J;
    }
    py::tuple ln_a_and_jacobian(const Arr& n, double T_K) {
        const int N = m_->n_species();
        py::array_t<double> out(N), J({N, N});
        m_->ln_a_and_jacobian(ptr(n, N, "n"), T_K, out.mutable_data(), J.mutable_data());
        return py::make_tuple(out, J);
    }
    /// ln a for many compositions: n of shape (B, N)
    py::array_t<double> ln_a_batch(const py::array_t<double, py::array::c_style | py::array::forcecast>& n, double T_K) {
        const int N = m_->n_species();
        if (n.ndim() != 2 || n.shape(1) != N) throw std::invalid_argument("n must have shape (B, N)");
        const py::ssize_t B = n.shape(0);
        py::array_t<double> out({B, static_cast<py::ssize_t>(N)});
        const double* src = n.data();
        double* dst = out.mutable_data();
        {
            py::gil_scoped_release release;
            for (py::ssize_t b = 0; b < B; ++b) m_->ln_a(src + b * N, T_K, dst + b * N);
        }
        return out;
    }

private:
    std::unique_ptr<SpeciesModel> m_;
};

std::vector<Component> to_components(const CompList& comps) {
    std::vector<Component> cs;
    for (const auto& c : comps) cs.push_back({std::get<0>(c), std::get<1>(c), std::get<2>(c)});
    return cs;
}

/// aiomfac_py.lle.AiomfacGFE in C++
class PyGFE {
public:
    PyGFE(const CompList& comps, double T_K) : g_(to_components(comps), T_K) {}
    int n() const { return g_.n_species(); }
    double g(const Arr& x) { return g_.g(ptr(x, n(), "x")); }
    py::array_t<double> grad(const Arr& x) {
        py::array_t<double> o(n());
        g_.grad(ptr(x, n(), "x"), o.mutable_data());
        return o;
    }
    py::array_t<double> activities(const Arr& x) {
        py::array_t<double> o(n());
        g_.activities(ptr(x, n(), "x"), o.mutable_data());
        return o;
    }
    py::array_t<double> hess(const Arr& x, double h) {
        py::array_t<double> H({n(), n()});
        g_.hess(ptr(x, n(), "x"), H.mutable_data(), h);
        return H;
    }
    std::vector<bool> is_electrolyte() const { return g_.is_electrolyte(); }
    AiomfacGFE& gfe() { return g_; }

private:
    AiomfacGFE g_;
};

py::dict pep_dict(const PhaseSplitResult& r) {
    py::array_t<double> y(r.n_phases), x({r.n_phases, r.n_species});
    std::copy(r.y.begin(), r.y.end(), y.mutable_data());
    std::copy(r.x.begin(), r.x.end(), x.mutable_data());
    py::dict d;
    d["y"] = y;
    d["x"] = x;
    d["converged"] = r.converged;
    d["n_outer_iter"] = r.n_outer_iter;
    d["nu_final"] = r.nu_final;
    return d;
}

PepOptions pep_opts(double eps_init, int max_outer, double tol, double eps_y, double merge_tol, bool verbose) {
    PepOptions o;
    o.eps_init = eps_init;
    o.max_outer = max_outer;
    o.tol = tol;
    o.eps_y = eps_y;
    o.merge_tol = merge_tol;
    o.verbose = verbose;
    return o;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ core of aiomfac_py (activity coefficients)";
    py::class_<PyLR>(m, "LRTerms")
        .def_readonly("ln_gamma_neutral", &PyLR::ln_gamma_neutral)
        .def_readonly("ln_gamma_cation", &PyLR::ln_gamma_cation)
        .def_readonly("ln_gamma_anion", &PyLR::ln_gamma_anion)
        .def_readonly("ionic_strength", &PyLR::ionic_strength);
    py::class_<PyMR>(m, "MRTerms")
        .def_readonly("ln_gamma_neutral", &PyMR::ln_gamma_neutral)
        .def_readonly("ln_gamma_cation", &PyMR::ln_gamma_cation)
        .def_readonly("ln_gamma_anion", &PyMR::ln_gamma_anion)
        .def_readonly("tmolal", &PyMR::tmolal);
    py::class_<PySR>(m, "SRTerms")
        .def_readonly("ln_gamma_c", &PySR::ln_gamma_c)
        .def_readonly("ln_gamma_r", &PySR::ln_gamma_r)
        .def_readonly("ln_gamma_r_ref", &PySR::ln_gamma_r_ref)
        .def_readonly("ln_gamma_c_inf", &PySR::ln_gamma_c_inf)
        .def_readonly("ln_gamma_sr", &PySR::ln_gamma_sr);
    py::class_<CoreModel>(m, "CoreModel")
        .def(py::init<const std::vector<std::tuple<int, std::string, std::vector<std::pair<int, int>>>>&, bool>(),
             py::arg("components"), py::arg("assume_complete") = false)
        .def("x_from_molalities", &CoreModel::x_from_molalities, py::arg("xn"), py::arg("smc"), py::arg("sma"))
        .def("lr_mr_sr", &CoreModel::lr_mr_sr, py::arg("T_K"), py::arg("smc"), py::arg("sma"), py::arg("xn"),
             py::arg("x"))
        .def("evaluate", &CoreModel::evaluate, py::arg("composition"), py::arg("T_K"), py::arg("basis") = "mass")
        .def_property_readonly("n_neutral", [](const CoreModel& c) { return c.mixture().n_neutral; })
        .def_property_readonly("n_cation", [](const CoreModel& c) { return c.mixture().n_cation(); })
        .def_property_readonly("n_anion", [](const CoreModel& c) { return c.mixture().n_anion(); })
        .def_property_readonly("ngi", [](const CoreModel& c) { return c.mixture().ngi; });
    py::class_<PySpeciesModel>(m, "SpeciesModel")
        .def(py::init<const CompList&, bool, const std::vector<std::pair<bool, int>>&, bool>(), py::arg("components"),
             py::arg("assume_complete"), py::arg("ions"), py::arg("co2") = false)
        .def_property_readonly("n_species", &PySpeciesModel::n_species)
        .def("ln_a", &PySpeciesModel::ln_a, py::arg("n"), py::arg("T_K"))
        .def("jacobian", &PySpeciesModel::jacobian, py::arg("n"), py::arg("T_K"))
        .def("ln_a_and_jacobian", &PySpeciesModel::ln_a_and_jacobian, py::arg("n"), py::arg("T_K"))
        .def("ln_a_batch", &PySpeciesModel::ln_a_batch, py::arg("n"), py::arg("T_K"));
    py::class_<PyGFE>(m, "AiomfacGFE")
        .def(py::init<const CompList&, double>(), py::arg("components"), py::arg("T_K"))
        .def_property_readonly("n_species", &PyGFE::n)
        .def_property_readonly("is_electrolyte", &PyGFE::is_electrolyte)
        .def("g", &PyGFE::g, py::arg("x"))
        .def("grad", &PyGFE::grad, py::arg("x"))
        .def("activities", &PyGFE::activities, py::arg("x"))
        .def("hess", &PyGFE::hess, py::arg("x"), py::arg("h") = 2.0e-4);
    m.def(
        "solve_pep_gfe",
        [](PyGFE& gfe, const std::vector<double>& b, double eps_init, int max_outer, double tol, double eps_y,
           double merge_tol, bool verbose) {
            return pep_dict(solve_pep_gfe(gfe.gfe(), b, pep_opts(eps_init, max_outer, tol, eps_y, merge_tol, verbose)));
        },
        py::arg("gfe"), py::arg("b"), py::arg("eps_init") = 0.03, py::arg("max_outer") = 200, py::arg("tol") = 1.0e-9,
        py::arg("eps_y") = 1.0e-8, py::arg("merge_tol") = 1.0e-3, py::arg("verbose") = false,
        "interior-point LLE (aiomfac_py.lle.solve_pep_gfe) for a C++ AiomfacGFE; returns a dict");
    m.def(
        "reduced_hessian",
        [](PyGFE& gfe, const std::vector<double>& x, int dep_index, double h) {
            const int k = gfe.n() - 1;
            const std::vector<double> H = reduced_hessian(gfe.gfe(), x, dep_index, h);
            py::array_t<double> a({k, k});
            std::copy(H.begin(), H.end(), a.mutable_data());
            return a;
        },
        py::arg("gfe"), py::arg("x"), py::arg("dep_index") = -1, py::arg("h") = 5.0e-4);
    m.def(
        "stability_determinant",
        [](PyGFE& gfe, const std::vector<double>& x, int dep_index) {
            return stability_determinant(gfe.gfe(), x, dep_index);
        },
        py::arg("gfe"), py::arg("x"), py::arg("dep_index") = -1);
    m.def(
        "stability_map",
        [](const CompList& comps, double T_K, const py::array_t<double, py::array::c_style | py::array::forcecast>& X,
           int dep_index) {
            if (X.ndim() != 2 || X.shape(1) != static_cast<py::ssize_t>(comps.size()))
                throw std::invalid_argument("compositions must have shape (n_points, n_species)");
            std::vector<double> xs(X.data(), X.data() + X.size());
            const std::vector<double> L = stability_map(to_components(comps), T_K, xs, dep_index);
            return to_np(L);
        },
        py::arg("components"), py::arg("T_K"), py::arg("compositions"), py::arg("dep_index") = -1);
    using CompT = std::tuple<int, std::string, std::vector<std::pair<int, int>>>;
    m.def(
        "gp_partition",
        [](const CompT& salt, const std::vector<std::tuple<CompT, double, double, double>>& orgs, double n_salt,
           double T_K, double RH, double V_gas_m3, int max_iter, double relax, double tol,
           std::optional<std::pair<double, double>> bracket, bool check_lle, const std::string& method, int n_stages) {
            std::vector<VolatileSpecies> vs;
            for (const auto& o : orgs) {
                const CompT& c = std::get<0>(o);
                vs.push_back({{std::get<0>(c), std::get<1>(c), std::get<2>(c)}, std::get<1>(o), std::get<2>(o),
                              std::get<3>(o)});
            }
            GPOptions opt;
            opt.max_iter = max_iter;
            opt.relax = relax;
            opt.tol = tol;
            if (bracket) {
                opt.has_bracket = true;
                opt.bracket_lo = bracket->first;
                opt.bracket_hi = bracket->second;
            }
            opt.check_lle = check_lle;
            if (method == "lm")
                opt.method = GPMethod::LM;
            else if (method == "pseudo_transient")
                opt.method = GPMethod::PseudoTransient;
            else if (method == "successive_substitution")
                opt.method = GPMethod::SuccessiveSubstitution;
            else
                throw std::invalid_argument("method must be 'lm', 'pseudo_transient', or 'successive_substitution'");
            opt.n_stages = n_stages;
            GPResult r;
            {
                py::gil_scoped_release release;
                r = gp_partition({std::get<0>(salt), std::get<1>(salt), std::get<2>(salt)}, vs, n_salt, T_K, RH,
                                 V_gas_m3, opt);
            }
            py::dict d;
            d["RH"] = r.RH;
            d["converged"] = r.converged;
            d["n_iter"] = r.n_iter;
            d["n_water_PM"] = r.n_water_PM;
            d["n_org_PM"] = to_np(r.n_org_PM);
            d["n_org_gas"] = to_np(r.n_org_gas);
            d["activities_org"] = to_np(r.activities_org);
            d["aw"] = r.aw;
            d["phases"] = pep_dict(r.phases);
            return d;
        },
        py::arg("salt"), py::arg("organics"), py::arg("n_salt"), py::arg("T_K"), py::arg("RH"), py::arg("V_gas_m3"),
        py::arg("max_iter") = 60, py::arg("relax") = 0.5, py::arg("tol") = 1.0e-6, py::arg("n_water_bracket") = py::none(),
        py::arg("check_lle") = true, py::arg("method") = "lm", py::arg("n_stages") = 8);
}
