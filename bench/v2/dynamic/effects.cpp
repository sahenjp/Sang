#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <iostream>

// The hand-written equivalent of the two `perform`s in one `step` call: the
// `State` handler keeps the state in `total`, `get` resumes with it, and `set`
// stores the new state and resumes with 0.
static std::int64_t wrap_add(std::int64_t a, std::int64_t b) {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) +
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

static std::int64_t step(std::int64_t n, std::int64_t k, std::int64_t *total) {
    const std::int64_t current = *total;
    *total = wrap_add(current, n) % k;
    return *total;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " N SEED\n";
        return 2;
    }
    const std::int64_t n = parse_argument(argv[1]);
    const std::int64_t seed = parse_argument(argv[2]);
    const std::int64_t k = seed % 50 + 50;
    std::int64_t total = seed;
    for (std::int64_t i = 0; i < n; ++i) {
        step(i + 1, k, &total);
    }
    std::cout << total << '\n';
}
