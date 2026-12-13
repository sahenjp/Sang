#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
typedef struct { bool valid; int64_t value; const char *error; } tagged;
static inline int64_t unwrap(tagged x, int64_t fallback) {
    return x.valid ? x.value : fallback;
}
static inline const char *error_or(tagged x, const char *fallback) {
    return x.valid ? fallback : x.error;
}
static inline void fail(const char *message) {
    fprintf(stderr, "Sang: %s\n", message);
    exit(1);
}
static inline void *allocate(int64_t count, size_t width) {
    if (count < 0 || (uint64_t)count > SIZE_MAX / width) fail("invalid length");
    void *data = malloc(count ? count * width : width);
    if (!data) fail("allocation failed");
    return data;
}
static inline int64_t idx(int64_t i, int64_t n) {
    if ((uint64_t)i >= (uint64_t)n) fail("index out of bounds");
    return i;
}
static inline int64_t divide(int64_t a, int64_t b, bool rem) {
    if (!b || (a == INT64_MIN && b == -1)) fail("invalid division");
    return rem ? a % b : a / b;
}
