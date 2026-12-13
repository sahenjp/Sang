#include <cstdint>
#include <iostream>
#include <vector>

int64_t dot(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    int64_t sum = 0;
    for (size_t i = 0; i < a.size(); ++i)
        sum += a[i] * b[i];
    return sum;
}

int main() {
    const int n = 10000000;
    std::vector<int64_t> a(n), b(n);
    for (int i = 0; i < n; ++i) {
        a[i] = i % 17;
        b[i] = i % 23;
    }
    std::cout << dot(a, b) << '\n';
}
