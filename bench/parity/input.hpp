#pragma once
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>

using std::int64_t;

inline int64_t read_size(int argc, char** argv) {
    if (argc != 2) std::exit(2);
    std::string_view arg(argv[1]);
    int64_t n;
    const auto end = arg.data() + arg.size();
    auto [ptr, error] = std::from_chars(arg.data(), end, n);
    if (error != std::errc{} || ptr != end || n < 0 || n > 10000000)
        std::exit(2);
    return n;
}
