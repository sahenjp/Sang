#include "input.hpp"
#include <vector>

int main(int argc, char** argv) {
    const auto n = read_size(argc, argv);
    std::vector<int64_t> a(n), b(n);
    for (int64_t i = 0; i < n; ++i) {
        a[i] = i % 17;
        b[i] = i % 23;
    }
    int64_t sum = 0;
    for (int64_t i = 0; i < n; ++i)
        sum += a[i] * b[i];
    std::cout << sum << '\n';
}
