#include <cstdint>
#include <iostream>

static std::int64_t inc(std::int64_t x) { return x + 1; }

static std::int64_t twice(std::int64_t x) { return inc(inc(x)); }

int main() {
    std::int64_t total = 0;
    for (std::int64_t i = 0; i < 2000000; ++i) {
        total += twice(i);
    }
    std::cout << total << '\n';
}
