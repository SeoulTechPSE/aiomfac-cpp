#pragma once

#include <string>
#include <utility>
#include <vector>

namespace aiomfac {

/// A mixture component given by its AIOMFAC subgroups (aiomfac_py.io.Component).
struct Component {
    int number = 0;                                  // 1-based component number
    std::string name;
    std::vector<std::pair<int, int>> subgroups;      // (subgroup number, quantity)
};

}  // namespace aiomfac
