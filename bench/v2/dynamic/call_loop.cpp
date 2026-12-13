#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <iostream>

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

// The driver never passes a negative argument and the suite depends on that:
// `arg(n)` in Sang accepts a sign while Python's `%` is not the C-family
// remainder, so a negative value has no single meaning across the three
// implementations. Reject one here instead of diverging silently.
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

static std::int64_t inc(std::int64_t x) { return wrap_add(x, 1); }

static std::int64_t twice(std::int64_t x) { return inc(inc(x)); }

static std::int64_t mix(std::int64_t x, std::int64_t k) {
    return wrap_add(wrap_mul(twice(x), 3), k);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " N SEED\n";
        return 2;
    }
    const std::int64_t n = parse_argument(argv[1]);
    const std::int64_t seed = parse_argument(argv[2]);
    std::int64_t total = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        total = wrap_add(total, mix(wrap_add(i, seed), seed));
    }
    std::cout << total << '\n';
}
