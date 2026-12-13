#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

// Sang wraps signed 64-bit arithmetic; C++ signed overflow is undefined, so each
// arithmetic step is performed in unsigned and converted back, which C++20
// defines as modular.
static std::int64_t wrap_add(std::int64_t a, std::int64_t b) {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) +
                                     static_cast<std::uint64_t>(b));
}

static std::int64_t wrap_mul(std::int64_t a, std::int64_t b) {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) *
                                     static_cast<std::uint64_t>(b));
}

static std::int64_t parse_argument(const char *text) {
    errno = 0;
    char *end = nullptr;
    const long long value = std::strtoll(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value < 0) {
        std::cerr << "invalid integer argument: " << text << '\n';
        std::exit(1);
    }
    return static_cast<std::int64_t>(value);
}

static std::int64_t dot(const std::vector<std::int64_t> &a,
                        const std::vector<std::int64_t> &b) {
    std::int64_t sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum = wrap_add(sum, wrap_mul(a[i], b[i]));
    }
    return sum;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " N SEED\n";
        return 2;
    }
    const std::int64_t n = parse_argument(argv[1]);
    const std::int64_t seed = parse_argument(argv[2]);
    const auto length = static_cast<std::size_t>(n);
    std::vector<std::int64_t> a(length);
    std::vector<std::int64_t> b(length);
    for (std::int64_t i = 0; i < n; ++i) {
        const auto index = static_cast<std::size_t>(i);
        a[index] = wrap_add(i, seed) % 17;
        b[index] = wrap_add(wrap_mul(i, 3), seed) % 23;
    }
    std::cout << dot(a, b) << '\n';
}
