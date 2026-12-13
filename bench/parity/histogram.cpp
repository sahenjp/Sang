#include "input.hpp"
#include <vector>

int main(int argc, char** argv) {
    const auto n = read_size(argc, argv);
    std::vector<int64_t> bins(65536);
    int64_t state = 1;
    for (int64_t i = 0; i < n; ++i) {
        state = state * 48271 % 2147483647;
        ++bins[state % 65536];
    }
    int64_t sum = 0;
    for (int64_t i = 0; i < 65536; ++i)
        sum += bins[i] * bins[i] * (i + 1);
    std::cout << sum << '\n';
}
