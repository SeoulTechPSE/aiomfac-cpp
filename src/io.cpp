// Reader for AIOMFAC-web input files (port of aiomfac_py/io.py).
#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "aiomfac/activity_model.hpp"

namespace aiomfac {

namespace {
std::string strip(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}
std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
std::vector<std::string> tokens(const std::string& s) {   // split on commas and whitespace
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == ',' || std::isspace(static_cast<unsigned char>(c))) {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}
std::vector<double> floats(const std::string& s) {
    std::vector<double> v;
    for (const auto& t : tokens(s)) v.push_back(std::stod(t));
    return v;
}
}  // namespace

InputCase read_input_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
    }
    if (lines.empty() || !starts_with(lower(lines[0]), "input file for aiomfac"))
        throw std::invalid_argument("not an AIOMFAC input file (first line check failed)");
    InputCase ic;
    ic.title = strip(lines[0]);
    std::string section;
    bool have_cur = false;
    Component cur;
    std::map<std::string, int> basis_flags;
    std::vector<std::vector<double>> rows;
    int ncols_expected = -1;
    auto flush = [&]() {
        if (have_cur) ic.components.push_back(cur);
        have_cur = false;
    };
    for (size_t li = 1; li < lines.size(); ++li) {
        const std::string s = strip(lines[li]);
        const std::string low = lower(s);
        if (starts_with(low, "mixture components")) { section = "components"; continue; }
        if (starts_with(s, "@@@@")) { flush(); section = "options_hdr"; continue; }
        if (starts_with(s, "++++")) { flush(); section = "comp_hdr"; continue; }
        if (starts_with(s, "----")) {
            flush();
            if (section == "options") section.clear();
            continue;
        }
        if (section == "options_hdr") { section = "options"; continue; }
        if (section == "comp_hdr") { section = "basis"; continue; }
        if (section == "components") {
            if (starts_with(low, "component no.")) {
                flush();
                cur = Component();
                cur.number = std::stoi(strip(s.substr(s.find(':') + 1)));
                have_cur = true;
            } else if (starts_with(low, "component name")) {
                std::string nm = strip(s.substr(s.find(':') + 1));
                while (!nm.empty() && nm.front() == '\'') nm.erase(nm.begin());   // strip("'")
                while (!nm.empty() && nm.back() == '\'') nm.pop_back();
                cur.name = nm;
            } else if (starts_with(low, "subgroup no.")) {
                auto v = floats(s.substr(s.find(':') + 1));
                cur.subgroups.emplace_back(static_cast<int>(v.at(0)), static_cast<int>(v.at(1)));
            }
        } else if (section == "basis") {
            auto q = s.find('?');
            if (q != std::string::npos) {
                basis_flags[lower(strip(s.substr(0, q)))] = static_cast<int>(floats(s.substr(q + 1)).at(0));
            } else if (starts_with(low, "point")) {
                ncols_expected = static_cast<int>(tokens(s).size());
                section = "table";
            }
        } else if (section == "table") {
            if (starts_with(s, "====")) break;
            if (!s.empty()) rows.push_back(floats(s));
        }
    }
    flush();
    if (ic.components.empty()) throw std::invalid_argument("no components found");
    const int mf = basis_flags.count("mass fraction") ? basis_flags["mass fraction"] : 0;
    const int xf = basis_flags.count("mole fraction") ? basis_flags["mole fraction"] : 0;
    if (mf == xf) throw std::invalid_argument("exactly one of 'mass fraction?' / 'mole fraction?' must be 1");
    ic.basis = mf == 1 ? Basis::Mass : Basis::Mole;
    const int ncp = static_cast<int>(ic.components.size());
    if (ncols_expected != ncp + 1) throw std::invalid_argument("composition header has the wrong number of columns");
    for (const auto& r : rows) {
        if (static_cast<int>(r.size()) != ncp + 1) throw std::invalid_argument("composition table row has the wrong length");
        ic.T_K.push_back(r[1]);
        std::vector<double> fr(ncp, 0.0);
        double s = 0.0;
        for (int j = 1; j < ncp; ++j) {
            fr[j] = r[j + 1];
            s += fr[j];
        }
        fr[0] = 1.0 - s;
        ic.fractions.push_back(fr);
    }
    return ic;
}

}  // namespace aiomfac
