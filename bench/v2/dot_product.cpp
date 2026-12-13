#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

static std::int64_t dot(const std::vector<std::int64_t> &a,
                        const std::vector<std::int64_t> &b) {
    std::int64_t sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const auto n = static_cast<std::int64_t>(std::strtoll(argv[1], nullptr, 10));
    std::vector<std::int64_t> a(static_cast<std::size_t>(n));
    std::vector<std::int64_t> b(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        a[static_cast<std::size_t>(i)] = i % 17;
        b[static_cast<std::size_t>(i)] = i % 23;
    }
    std::cout << dot(a, b) << '\n';
}
