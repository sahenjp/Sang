#include "input.hpp"

int main(int argc, char** argv) {
    const auto n = read_size(argc, argv);
    int64_t state = 1;
    for (int64_t i = 0; i < n; ++i)
        state = (state * 48271 + i) % 2147483647;
    std::cout << state << '\n';
}
