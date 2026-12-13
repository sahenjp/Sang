#include <cstdint>
#include <iostream>

// The hand-written equivalent of one `perform Counter::bump(1)` with a handler
// that resumes: the caller's state lives in `total` and the operation returns
// the resumed value directly.
static std::int64_t bump(std::int64_t n, std::int64_t *total) {
    *total += n;
    return *total;
}

int main() {
    std::int64_t total = 0;
    for (std::int64_t i = 0; i < 1000000; ++i) {
        bump(1, &total);
    }
    std::cout << total << '\n';
}
