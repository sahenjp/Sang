#include "input.hpp"
#include <vector>

int main(int argc, char** argv) {
    const auto n = read_size(argc, argv);
    std::vector<int64_t> data(n);
    for (int64_t i = 0; i < n; ++i)
        data[i] = i & 255;
    int64_t prefix = 0, total = 0;
    for (auto value : data) {
        prefix += value;
        total += prefix;
    }
    std::cout << total << '\n';
}
