// Time per ActivityModel::evaluate on the golden reference points (same points as tools/bench_python.py).
// usage: aiomfac_bench [repeats]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "aiomfac/activity_model.hpp"

using namespace aiomfac;

// Minimal reader of tests/golden/bench_points.txt (written by tools/bench_python.py):
//   SYSTEM id basis ncomp
//   COMP n sub q sub q ...       (ncomp lines)
//   POINT T c1 c2 ...            (any number)
int main(int argc, char** argv) {
    const int repeats = argc > 1 ? std::atoi(argv[1]) : 200;
    const std::string path = std::string(AIOMFAC_GOLDEN_DIR) + "/bench_points.txt";
    std::ifstream f(path);
    if (!f) {
        std::printf("cannot open %s (run tools/bench_python.py first)\n", path.c_str());
        return 1;
    }
    struct Sys {
        std::string id;
        Basis basis;
        std::vector<Component> comps;
        std::vector<double> T;
        std::vector<std::vector<double>> pts;
    };
    std::vector<Sys> systems;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string tag;
        is >> tag;
        if (tag == "SYSTEM") {
            Sys s;
            std::string basis;
            int nc;
            is >> s.id >> basis >> nc;
            s.basis = basis == "mole" ? Basis::Mole : Basis::Mass;
            systems.push_back(s);
        } else if (tag == "COMP") {
            Component c;
            int n;
            is >> n;
            c.number = static_cast<int>(systems.back().comps.size()) + 1;
            for (int k = 0; k < n; ++k) {
                int sub, q;
                is >> sub >> q;
                c.subgroups.emplace_back(sub, q);
            }
            systems.back().comps.push_back(c);
        } else if (tag == "POINT") {
            double T, v;
            is >> T;
            std::vector<double> c;
            while (is >> v) c.push_back(v);
            systems.back().T.push_back(T);
            systems.back().pts.push_back(c);
        }
    }
    std::printf("%-16s %6s %14s\n", "system", "points", "us/evaluate");
    for (auto& s : systems) {
        ActivityModel model(s.comps);
        double sink = 0.0;
        for (size_t k = 0; k < s.pts.size(); ++k) sink += model.evaluate(s.pts[k], s.T[k], s.basis).ln_gamma[0];
        const int reps = std::max(1, repeats);
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r)
            for (size_t k = 0; k < s.pts.size(); ++k) sink += model.evaluate(s.pts[k], s.T[k], s.basis).ln_gamma[0];
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (reps * s.pts.size());
        std::printf("%-16s %6zu %14.2f   (%g)\n", s.id.c_str(), s.pts.size(), us, sink * 0.0);
    }
    return 0;
}
