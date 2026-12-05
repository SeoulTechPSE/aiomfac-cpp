#include "aiomfac/aiomfac_c.h"

#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

#include "aiomfac/activity_model.hpp"

struct aiomfac_model {
    std::unique_ptr<aiomfac::ActivityModel> model;
    int n_input = 0;
    std::string last_error;
};

namespace {
void copy_msg(const char* msg, char* buf, int len) {
    if (!buf || len <= 0) return;
    std::strncpy(buf, msg, static_cast<size_t>(len) - 1);
    buf[len - 1] = '\0';
}
}  // namespace

extern "C" {

int aiomfac_model_create(const aiomfac_component* components, int n_components, aiomfac_model** out, char* errbuf,
                         int errlen) {
    if (!out) return AIOMFAC_ERR_INVALID;
    *out = nullptr;
    try {
        if (!components || n_components <= 0) throw std::invalid_argument("no components");
        std::vector<aiomfac::Component> comps;
        for (int i = 0; i < n_components; ++i) {
            aiomfac::Component c;
            c.number = i + 1;
            c.name = components[i].name ? components[i].name : "";
            for (int k = 0; k < components[i].n_subgroups; ++k)
                c.subgroups.emplace_back(components[i].subgroups[2 * k], components[i].subgroups[2 * k + 1]);
            comps.push_back(c);
        }
        auto h = std::make_unique<aiomfac_model>();
        h->model = std::make_unique<aiomfac::ActivityModel>(comps);
        h->n_input = n_components;
        *out = h.release();
        return AIOMFAC_OK;
    } catch (const std::invalid_argument& e) {
        copy_msg(e.what(), errbuf, errlen);
        return AIOMFAC_ERR_INVALID;
    } catch (const std::exception& e) {
        copy_msg(e.what(), errbuf, errlen);
        return AIOMFAC_ERR_INTERNAL;
    } catch (...) {
        copy_msg("unknown error", errbuf, errlen);
        return AIOMFAC_ERR_INTERNAL;
    }
}

void aiomfac_model_free(aiomfac_model* model) { delete model; }

int aiomfac_model_dims(const aiomfac_model* model, int* n_input, int* n_neutral, int* n_cation, int* n_anion,
                       int* n_indcomp) {
    if (!model) return AIOMFAC_ERR_INVALID;
    const aiomfac::Mixture& m = model->model->mixture();
    if (n_input) *n_input = model->n_input;
    if (n_neutral) *n_neutral = m.n_neutral;
    if (n_cation) *n_cation = m.n_cation();
    if (n_anion) *n_anion = m.n_anion();
    if (n_indcomp) *n_indcomp = m.n_indcomp;
    return AIOMFAC_OK;
}

int aiomfac_activity(aiomfac_model* model, const double* composition, int n_input, double T_K, int basis,
                     double* ln_gamma, double* activity, double* ionic_strength) {
    if (!model) return AIOMFAC_ERR_INVALID;
    model->last_error.clear();
    try {
        if (!composition || n_input != model->n_input) throw std::invalid_argument("composition length mismatch");
        if (basis != AIOMFAC_BASIS_MASS && basis != AIOMFAC_BASIS_MOLE) throw std::invalid_argument("unknown basis");
        if (!(T_K > 0.0)) throw std::invalid_argument("temperature must be positive");
        std::vector<double> comp(composition, composition + n_input);
        aiomfac::ActivityTerms r = model->model->evaluate(
            comp, T_K, basis == AIOMFAC_BASIS_MOLE ? aiomfac::Basis::Mole : aiomfac::Basis::Mass);
        bool finite = std::isfinite(r.ionic_strength);
        for (double v : r.ln_gamma) finite = finite && std::isfinite(v);
        if (ln_gamma) std::copy(r.ln_gamma.begin(), r.ln_gamma.end(), ln_gamma);
        if (activity) std::copy(r.activity.begin(), r.activity.end(), activity);
        if (ionic_strength) *ionic_strength = r.ionic_strength;
        if (!finite) {
            model->last_error = "non-finite activity coefficient";
            return AIOMFAC_ERR_NUMERIC;
        }
        return AIOMFAC_OK;
    } catch (const std::invalid_argument& e) {
        model->last_error = e.what();
        return AIOMFAC_ERR_INVALID;
    } catch (const std::exception& e) {
        model->last_error = e.what();
        return AIOMFAC_ERR_INTERNAL;
    } catch (...) {
        model->last_error = "unknown error";
        return AIOMFAC_ERR_INTERNAL;
    }
}

const char* aiomfac_last_error(const aiomfac_model* model) { return model ? model->last_error.c_str() : ""; }

}  // extern "C"
