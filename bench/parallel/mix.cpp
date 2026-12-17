#include "../parity/input.hpp"
#include <algorithm>
#include <thread>
#include <vector>

static int64_t mix(int64_t state) {
#ifdef COMPOSED
    // For the validated input interval every product fits in int64_t.
    constexpr auto coefficients = [] {
        struct Linear { int64_t a, b; };
        Linear f{1, 0};
        for (int64_t step = 0; step < 8; ++step) {
            f.a = f.a * 48271 % 2147483647;
            f.b = (f.b * 48271 + step) % 2147483647;
        }
        return f;
    }();
    return (state * coefficients.a + coefficients.b) % 2147483647;
#elif defined(SCRAMBLE)
    for (int64_t step = 0; step < 8; ++step)
        state = ((state * 1664525 + 1013904223) ^ (state / 128)) & 2147483647;
    return state;
#else
    for (int64_t step = 0; step < 8; ++step)
        state = (state * 48271 + step) % 2147483647;
    return state;
#endif
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const auto n = read_size(2, argv);
    const auto workers = read_size(2, argv + 1);
    if (workers < 1 || workers > 64) return 2;
    const auto count = std::min(n, workers);
    std::vector<int64_t> partial(count);
    std::vector<std::thread> handles;
    auto run = [&](int64_t slot) {
        auto start = n / count * slot + std::min(slot, n % count);
        auto end = start + n / count + (slot < n % count);
        int64_t sum = 0;
        for (auto i = start; i < end; ++i) sum += mix(i);
        partial[slot] = sum;
    };
    for (int64_t slot = 1; slot < count; ++slot) handles.emplace_back(run, slot);
    if (count) run(0);
    for (auto& thread : handles) thread.join();
    int64_t sum = 0;
    for (auto value : partial) sum += value;
    std::cout << sum << '\n';
}
