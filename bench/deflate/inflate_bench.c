/* CLI wrapper: decode / bench / fuzz for sang_inflate_raw vs zlib and libdeflate. */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "inflate_avx2.h"

#ifdef HAVE_ZLIB
#include <zlib.h>
#endif
#ifdef HAVE_LIBDEFLATE
#include <libdeflate.h>
#endif

typedef int (*engine_fn)(const uint8_t *, size_t, uint8_t *, size_t, size_t *);

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint8_t *read_file(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    uint8_t *buf;
    long sz;
    if (!f) {
        perror(path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = malloc(sz ? (size_t)sz : 1);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "read failed: %s\n", path);
        exit(2);
    }
    fclose(f);
    *n = (size_t)sz;
    return buf;
}

static int eng_sang(const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *olen)
{
    return sang_inflate_raw(in, n, out, cap, olen);
}

#ifdef HAVE_ZLIB
static z_stream g_zs;
static int g_zs_init;

static int eng_zlib(const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *olen)
{
    int rc;
    if (!g_zs_init) {
        memset(&g_zs, 0, sizeof g_zs);
        if (inflateInit2(&g_zs, -15) != Z_OK)
            return -100;
        g_zs_init = 1;
    } else {
        inflateReset(&g_zs);
    }
    g_zs.next_in = (Bytef *)in;
    g_zs.avail_in = (uInt)n;
    g_zs.next_out = out;
    g_zs.avail_out = (uInt)cap;
    rc = inflate(&g_zs, Z_FINISH);
    if (rc != Z_STREAM_END)
        return -101;
    *olen = g_zs.total_out;
    return 0;
}
#endif

#ifdef HAVE_LIBDEFLATE
static struct libdeflate_decompressor *g_ld;

static int eng_libdeflate(const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *olen)
{
    if (!g_ld)
        g_ld = libdeflate_alloc_decompressor();
    return libdeflate_deflate_decompress(g_ld, in, n, out, cap, olen) == LIBDEFLATE_SUCCESS
               ? 0
               : -102;
}
#endif

static void engines_cleanup(void)
{
#ifdef HAVE_ZLIB
    if (g_zs_init)
        inflateEnd(&g_zs);
    g_zs_init = 0;
#endif
#ifdef HAVE_LIBDEFLATE
    if (g_ld)
        libdeflate_free_decompressor(g_ld);
    g_ld = 0;
#endif
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Warm-cache median over samples; each sample batches reps to >= ~3 ms. */
static int bench_engine(const char *name, engine_fn fn, const uint8_t *in, size_t n,
                        const uint8_t *ref, size_t ref_len, size_t samples)
{
    uint8_t *out = malloc(ref_len ? ref_len : 1);
    size_t olen = 0, reps = 1, s, r;
    double *mibs = malloc(samples * sizeof(double));
    double t0, t1, per;
    int rc, ok;

    rc = fn(in, n, out, ref_len, &olen);
    ok = rc == 0 && olen == ref_len && memcmp(out, ref, ref_len) == 0;
    if (!ok) {
        printf("engine=%s ok=0 rc=%d\n", name, rc);
        free(out);
        free(mibs);
        return 1;
    }
    for (r = 0; r < 3; r++)
        fn(in, n, out, ref_len, &olen);
    t0 = now_s();
    fn(in, n, out, ref_len, &olen);
    t1 = now_s();
    per = t1 - t0;
    if (per < 3e-3)
        reps = (size_t)(3e-3 / (per > 1e-8 ? per : 1e-8)) + 1;
    if (reps > 2000000)
        reps = 2000000;
    for (s = 0; s < samples; s++) {
        t0 = now_s();
        for (r = 0; r < reps; r++)
            fn(in, n, out, ref_len, &olen);
        t1 = now_s();
        mibs[s] = (double)ref_len * (double)reps / (t1 - t0) / (1024.0 * 1024.0);
    }
    qsort(mibs, samples, sizeof(double), cmp_double);
    printf("engine=%s ok=1 median_mibs=%.1f min_mibs=%.1f max_mibs=%.1f reps=%zu samples=%zu\n",
           name, mibs[samples / 2], mibs[0], mibs[samples - 1], reps, samples);
    free(out);
    free(mibs);
    return 0;
}

static int do_engines(void)
{
    printf("engine=sang available=1 version=%s\n", "sang_inflate_raw avx2/bmi2");
#ifdef HAVE_ZLIB
    printf("engine=zlib available=1 version=%s\n", zlibVersion());
#else
    printf("engine=zlib available=0\n");
#endif
#ifdef HAVE_LIBDEFLATE
    printf("engine=libdeflate available=1\n");
#else
    printf("engine=libdeflate available=0\n");
#endif
    return 0;
}

static int do_decode(int argc, char **argv)
{
    size_t n, olen = 0, cap;
    uint8_t *in, *out;
    int rc;
    FILE *f;
    if (argc < 5) {
        fprintf(stderr, "usage: decode <in.deflate> <out> <out_cap>\n");
        return 2;
    }
    in = read_file(argv[2], &n);
    cap = (size_t)strtoull(argv[4], 0, 10);
    out = malloc(cap ? cap : 1);
    rc = sang_inflate_raw(in, n, out, cap, &olen);
    if (rc != 0) {
        fprintf(stderr, "error %d: %s\n", rc, sang_inflate_strerror(rc));
        return 1;
    }
    f = fopen(argv[3], "wb");
    if (!f || fwrite(out, 1, olen, f) != olen) {
        perror(argv[3]);
        return 2;
    }
    fclose(f);
    free(in);
    free(out);
    printf("decoded %zu -> %zu bytes\n", n, olen);
    return 0;
}

static int do_bench(int argc, char **argv)
{
    size_t n, ref_len, samples = 21, got = 0;
    uint8_t *in, *ref;
    int rc, bad = 0;
    if (argc < 4) {
        fprintf(stderr, "usage: bench <in.deflate> <out_size> [samples]\n");
        return 2;
    }
    in = read_file(argv[2], &n);
    ref_len = (size_t)strtoull(argv[3], 0, 10);
    if (argc > 4)
        samples = (size_t)strtoull(argv[4], 0, 10);
    ref = malloc(ref_len ? ref_len : 1);
    rc = sang_inflate_raw(in, n, ref, ref_len, &got);
    if (rc != 0 || got != ref_len) {
        fprintf(stderr, "reference decode failed: rc=%d got=%zu\n", rc, got);
        return 1;
    }
    bad |= bench_engine("sang", eng_sang, in, n, ref, ref_len, samples);
#ifdef HAVE_ZLIB
    bad |= bench_engine("zlib", eng_zlib, in, n, ref, ref_len, samples);
#endif
#ifdef HAVE_LIBDEFLATE
    bad |= bench_engine("libdeflate", eng_libdeflate, in, n, ref, ref_len, samples);
#endif
    engines_cleanup();
    free(in);
    free(ref);
    return bad;
}

static uint64_t rng_state = 88172645463325252ull;
static uint64_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

/* Exact-size heap buffers so ASan flags any out-of-bounds read or write. */
static int do_fuzz(int argc, char **argv)
{
    size_t n, osz, iters, i, mismatches = 0, both_ok = 0, both_bad = 0;
    uint8_t *in;
    if (argc < 6) {
        fprintf(stderr, "usage: fuzz <in.deflate> <out_size> <iters> <seed>\n");
        return 2;
    }
    in = read_file(argv[2], &n);
    osz = (size_t)strtoull(argv[3], 0, 10);
    iters = (size_t)strtoull(argv[4], 0, 10);
    rng_state ^= strtoull(argv[5], 0, 10) * 0x9e3779b97f4a7c15ull;
    for (i = 0; i < iters; i++) {
        size_t m = n, k, olen_a = 0;
        uint8_t *mut, *out_a;
        int ra;
        if (n == 0)
            break;
        mut = malloc(n);
        memcpy(mut, in, n);
        switch (rng() % 4) {
        case 0:
            for (k = 0, m = 1 + rng() % 3; k < m; k++)
                mut[rng() % n] ^= (uint8_t)(1u << (rng() % 8));
            m = n;
            break;
        case 1:
            m = rng() % n;
            break;
        case 2:
            mut[rng() % n] = (uint8_t)rng();
            break;
        default:
            for (k = 0; k < n; k++)
                if (rng() % 64 == 0)
                    mut[k] = (uint8_t)rng();
            break;
        }
        {
            uint8_t *exact = malloc(m ? m : 1);
            memcpy(exact, mut, m);
            free(mut);
            mut = exact;
        }
        out_a = malloc(osz ? osz : 1);
        ra = sang_inflate_raw(mut, m, out_a, osz, &olen_a);
#ifdef HAVE_ZLIB
        {
            uint8_t *out_b = malloc(osz ? osz : 1);
            size_t olen_b = 0;
            int rb = eng_zlib(mut, m, out_b, osz, &olen_b);
            if ((ra == 0) != (rb == 0) ||
                (ra == 0 && (olen_a != olen_b || memcmp(out_a, out_b, olen_a) != 0))) {
                if (mismatches++ < 5)
                    fprintf(stderr, "MISMATCH iter=%zu sang=%d zlib=%d\n", i, ra, rb);
            } else if (ra == 0) {
                both_ok++;
            } else {
                both_bad++;
            }
            free(out_b);
        }
#else
        (void)both_ok;
        (void)both_bad;
#endif
        free(out_a);
        free(mut);
    }
    engines_cleanup();
    free(in);
    printf("fuzz iters=%zu both_ok=%zu both_rejected=%zu mismatches=%zu\n", iters, both_ok,
           both_bad, mismatches);
    return mismatches ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "engines"))
        return do_engines();
    if (argc >= 2 && !strcmp(argv[1], "decode"))
        return do_decode(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "bench"))
        return do_bench(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "fuzz"))
        return do_fuzz(argc, argv);
    fprintf(stderr, "usage: %s engines | decode in out cap | bench in out_size [samples] | "
                    "fuzz in out_size iters seed\n", argv[0]);
    return 2;
}
