/* Raw DEFLATE (RFC 1951) decoder: no libc, no malloc, AVX2/BMI2 fast paths. */
#include "inflate_avx2.h"

#if defined(__GNUC__) && !defined(__clang__)
/* Keeps GCC from lowering copy loops into memcpy/memset calls (no libc here). */
#pragma GCC optimize("no-tree-loop-distribute-patterns")
#endif

#if defined(__AVX2__) || defined(__BMI2__)
#include <immintrin.h>
#endif

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "little-endian target required for unaligned 64-bit bit-buffer loads"
#endif

#define LIKELY(x) __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)

#ifdef __BMI2__
#define BZHI(x, n) _bzhi_u64((x), (n))
#else
#define BZHI(x, n) ((x) & ((1ull << (n)) - 1))
#endif

/*
 * Decode-table entry: bits[7:0] type[11:8] extra[15:12] value[31:16].
 * bits = code length + extra-bit count, so one shift consumes both; for T_SUB
 * entries extra is the subtable index width and value its start offset.
 */
enum { T_LIT = 0, T_LEN = 1, T_EOB = 2, T_SUB = 3, T_BAD = 4 };
#define MKE(t, x, v, l) \
    ((uint32_t)(l) | ((uint32_t)(t) << 8) | ((uint32_t)(x) << 12) | ((uint32_t)(v) << 16))
#define E_LEN(e) ((e) & 0xffu) /* total bits to consume */
#define E_TYPE(e) (((e) >> 8) & 15u)
#define E_EXTRA(e) (((e) >> 12) & 15u)
#define E_VAL(e) ((e) >> 16)
#define E_IS_LIT(e) (((e) & 0xf00u) == 0)

#define LIT_ROOT 11
#define DST_ROOT 8
#define PRE_ROOT 7
/* libdeflate's worst-case sizes for 15-bit codes; build_table checks anyway. */
#define LIT_CAP 2560
#define DST_CAP 512

typedef struct {
    uint32_t lit[LIT_CAP];
    uint32_t dst[DST_CAP];
} tables_t;

static const uint16_t k_len_base[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27,
    31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
static const uint8_t k_len_extra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
    2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const uint16_t k_dst_base[30] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129,
    193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577};
static const uint8_t k_dst_extra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
    6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
static const uint8_t k_pre_order[19] = {
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

/* Row d: byte i of the period-d repetition, used to expand short-distance matches. */
static const uint8_t k_rep[16][16] __attribute__((aligned(16))) = {
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1},
    {0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0},
    {0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3},
    {0,1,2,3,4,0,1,2,3,4,0,1,2,3,4,0},
    {0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3},
    {0,1,2,3,4,5,6,0,1,2,3,4,5,6,0,1},
    {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7},
    {0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6},
    {0,1,2,3,4,5,6,7,8,9,0,1,2,3,4,5},
    {0,1,2,3,4,5,6,7,8,9,10,0,1,2,3,4},
    {0,1,2,3,4,5,6,7,8,9,10,11,0,1,2,3},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,0,1,2},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,0,1},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,0},
};

enum { KIND_PRE = 0, KIND_LIT = 1, KIND_DST = 2 };

static uint32_t entry_base(unsigned kind, unsigned sym)
{
    if (kind == KIND_PRE)
        return MKE(T_LIT, 0, sym, 0);
    if (kind == KIND_LIT) {
        if (sym < 256)
            return MKE(T_LIT, 0, sym, 0);
        if (sym == 256)
            return MKE(T_EOB, 0, 0, 0);
        if (sym < 286)
            return MKE(T_LEN, k_len_extra[sym - 257], k_len_base[sym - 257], 0);
        return MKE(T_BAD, 0, 0, 0);
    }
    if (sym < 30)
        return MKE(T_LEN, k_dst_extra[sym], k_dst_base[sym], 0);
    return MKE(T_BAD, 0, 0, 0);
}

static uint32_t bit_reverse(uint32_t code, unsigned len)
{
    code = ((code & 0x5555u) << 1) | ((code >> 1) & 0x5555u);
    code = ((code & 0x3333u) << 2) | ((code >> 2) & 0x3333u);
    code = ((code & 0x0f0fu) << 4) | ((code >> 4) & 0x0f0fu);
    code = ((code & 0x00ffu) << 8) | ((code >> 8) & 0x00ffu);
    return code >> (16 - len);
}

/*
 * Builds a two-level canonical-Huffman decode table (root + subtables).
 * Rejects over-subscribed codes and incomplete codes, except a lone 1-bit
 * code when allow_single is set (same policy as zlib). Unused slots decode to
 * T_BAD so an invalid code is caught at decode time.
 */
static int build_table(uint32_t *tab, uint32_t cap, unsigned root,
                       const uint8_t *lens, unsigned n, unsigned kind,
                       int allow_single)
{
    unsigned count[16], remain[16], next[16], offs[17];
    uint16_t sorted[288];
    const uint32_t rsize = 1u << root;
    unsigned i, len, max, total = 0;
    int left;

    for (len = 0; len < 16; len++)
        count[len] = 0;
    for (i = 0; i < n; i++)
        count[lens[i]]++;
    count[0] = 0;
    for (max = 15; max > 0 && !count[max]; max--)
        ;

    if (max == 0) {
        for (i = 0; i < rsize; i++)
            tab[i] = MKE(T_BAD, 0, 0, 1);
        return 0;
    }

    left = 1;
    for (len = 1; len < 16; len++) {
        left = (left << 1) - (int)count[len];
        if (left < 0)
            return SANG_INFLATE_E_BAD_TABLE;
    }
    if (left > 0 && !(allow_single && max == 1))
        return SANG_INFLATE_E_BAD_TABLE;
    /* A complete code overwrites every slot below; only a lone code leaves gaps. */
    if (left > 0)
        for (i = 0; i < rsize; i++)
            tab[i] = MKE(T_BAD, 0, 0, 1);

    offs[1] = 0;
    for (len = 1; len < 16; len++)
        offs[len + 1] = offs[len] + count[len];
    for (i = 0; i < n; i++)
        if (lens[i])
            sorted[offs[lens[i]]++] = (uint16_t)i;
    total = offs[16];

    {
        unsigned code = 0, prev = 0;
        for (len = 1; len < 16; len++) {
            code = (code + prev) << 1;
            next[len] = code;
            prev = count[len];
            remain[len] = count[len];
        }
    }

    {
        uint32_t used = rsize, sub_start = 0, sub_size = 0;
        uint32_t cur_prefix = 0xffffffffu;
        unsigned k;
        for (k = 0; k < total; k++) {
            unsigned sym = sorted[k];
            uint32_t base, j;
            len = lens[sym];
            uint32_t rev = bit_reverse(next[len]++, len);
            base = entry_base(kind, sym);
            if (len <= root) {
                uint32_t e = base | (len + E_EXTRA(base));
                for (j = rev; j < rsize; j += 1u << len)
                    tab[j] = e;
            } else {
                uint32_t prefix = rev & (rsize - 1);
                if (prefix != cur_prefix) {
                    unsigned cb = len - root;
                    int lf = 1 << cb;
                    while (cb + root < max) {
                        lf -= (int)remain[cb + root];
                        if (lf <= 0)
                            break;
                        cb++;
                        lf <<= 1;
                    }
                    sub_size = 1u << cb;
                    if (used + sub_size > cap)
                        return SANG_INFLATE_E_BAD_TABLE;
                    sub_start = used;
                    used += sub_size;
                    cur_prefix = prefix;
                    if (left > 0)
                        for (j = 0; j < sub_size; j++)
                            tab[sub_start + j] = MKE(T_BAD, 0, 0, 1);
                    tab[prefix] = MKE(T_SUB, cb, sub_start, root);
                }
                {
                    uint32_t e = base | (len + E_EXTRA(base));
                    for (j = rev >> root; j < sub_size; j += 1u << (len - root))
                        tab[sub_start + j] = e;
                }
            }
            remain[len]--;
        }
    }
    return 0;
}

const char *sang_inflate_strerror(int code)
{
    switch (code) {
    case SANG_INFLATE_OK: return "ok";
    case SANG_INFLATE_E_TRUNCATED: return "truncated input";
    case SANG_INFLATE_E_BAD_BLOCK_TYPE: return "invalid block type";
    case SANG_INFLATE_E_STORED_LEN: return "stored block length mismatch";
    case SANG_INFLATE_E_BAD_TABLE: return "invalid dynamic Huffman table";
    case SANG_INFLATE_E_BAD_SYMBOL: return "invalid Huffman symbol";
    case SANG_INFLATE_E_BAD_DISTANCE: return "distance too far back";
    case SANG_INFLATE_E_OVERFLOW: return "output buffer overflow";
    case SANG_INFLATE_E_ARG: return "invalid argument";
    default: return "unknown error";
    }
}

static inline uint64_t load64(const uint8_t *p)
{
    uint64_t v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

/* Plain forward copy for stored blocks and match tails near the buffer end. */
static inline void copy_bytes(uint8_t *dst, const uint8_t *src, size_t n)
{
#ifdef __AVX2__
    while (n >= 32) {
        _mm256_storeu_si256((__m256i *)dst, _mm256_loadu_si256((const __m256i *)src));
        dst += 32;
        src += 32;
        n -= 32;
    }
#endif
    while (n--)
        *dst++ = *src++;
}

int sang_inflate_raw(const uint8_t *in, size_t in_len, uint8_t *out,
                     size_t out_cap, size_t *out_len)
{
    return sang_inflate_raw_ex(in, in_len, out, out_cap, out_len, 0);
}

#define FAIL(c) return (*out_len = 0, (c))

/*
 * Bit buffer: after REFILL() at least 56 bits are valid. Past the real end of
 * input, zero "virtual" bytes are appended and counted in ov; consuming any of
 * them means the stream was truncated, detected on the next slow refill or at
 * block end, so the hot path pays nothing for it.
 */
#define REFILL()                                                              \
    do {                                                                      \
        if (LIKELY(ip + 8 <= in_len)) {                                       \
            bb |= load64(in + ip) << bc;                                      \
            ip += (63 - bc) >> 3;                                             \
            bc |= 56;                                                         \
        } else {                                                              \
            if (UNLIKELY(ov * 8u > bc))                                       \
                FAIL(SANG_INFLATE_E_TRUNCATED);                               \
            while (bc <= 56) {                                                \
                if (ip < in_len)                                              \
                    bb |= (uint64_t)in[ip++] << bc;                           \
                else                                                          \
                    ov++;                                                     \
                bc += 8;                                                      \
            }                                                                 \
        }                                                                     \
    } while (0)

#define DROP(n) (bb >>= (n), bc -= (n))
#define GETBITS(v, n)                                                         \
    do {                                                                      \
        REFILL();                                                             \
        (v) = (unsigned)BZHI(bb, (n));                                        \
        DROP(n);                                                              \
    } while (0)

/* Pure lookup (root, then subtable); the entry is consumed separately. */
#define FETCH(e, tab, root)                                                   \
    do {                                                                      \
        (e) = (tab)[BZHI(bb, (root))];                                        \
        if (UNLIKELY(E_TYPE(e) == T_SUB))                                     \
            (e) = (tab)[E_VAL(e) + BZHI(bb >> (root), E_EXTRA(e))];           \
    } while (0)

/* Consumes the entry and yields base + extra bits (the extra bits sit above the code). */
#define TAKE(v, e)                                                            \
    do {                                                                      \
        uint64_t saved_ = bb;                                                 \
        DROP(E_LEN(e));                                                       \
        (v) = E_VAL(e) + (size_t)(BZHI(saved_, E_LEN(e)) >> (E_LEN(e) - E_EXTRA(e))); \
    } while (0)

/* Caller guarantees ip + 8 <= in_len. */
#define REFILL_FAST()                                                         \
    do {                                                                      \
        bb |= load64(in + ip) << bc;                                          \
        ip += (63 - bc) >> 3;                                                 \
        bc |= 56;                                                             \
    } while (0)

#define PUT_LIT(e)                                                            \
    do {                                                                      \
        if (UNLIKELY(op >= out_cap))                                          \
            FAIL(SANG_INFLATE_E_OVERFLOW);                                    \
        out[op++] = (uint8_t)E_VAL(e);                                        \
    } while (0)

/* Unaligned 8-byte load/store helpers for branchless short-match copies. */
static inline void copy8(uint8_t *dst, const uint8_t *src)
{
    uint64_t v;
    __builtin_memcpy(&v, src, 8);
    __builtin_memcpy(dst, &v, 8);
}

/* Needs 32 spare bytes after dp + length: vector stores overshoot the match. */
static inline void copy_match_slack(uint8_t *dp, size_t dist, size_t length)
{
    const uint8_t *sp = dp - dist;
#ifdef __AVX2__
    if (LIKELY(dist >= 32)) {
        _mm256_storeu_si256((__m256i *)dp, _mm256_loadu_si256((const __m256i *)sp));
        if (UNLIKELY(length > 32)) {
            uint8_t *end = dp + length;
            dp += 32;
            sp += 32;
            do {
                _mm256_storeu_si256((__m256i *)dp, _mm256_loadu_si256((const __m256i *)sp));
                dp += 32;
                sp += 32;
            } while (dp < end);
        }
        return;
    }
    if (LIKELY(dist >= 8)) {
        if (LIKELY(length <= 16)) {
            copy8(dp, sp);
            copy8(dp + 8, sp + 8);
            return;
        }
        if (dist >= 16) {
            uint8_t *end = dp + length;
            do {
                _mm_storeu_si128((__m128i *)dp, _mm_loadu_si128((const __m128i *)sp));
                dp += 16;
                sp += 16;
            } while (dp < end);
            return;
        }
        {
            uint8_t *end = dp + length;
            __m128i pat = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)sp),
                                           _mm_load_si128((const __m128i *)k_rep[dist]));
            size_t step = 16 - 16 % dist;
            do {
                _mm_storeu_si128((__m128i *)dp, pat);
                dp += step;
            } while (dp < end);
            return;
        }
    }
    if (dist == 1) {
        __m256i v = _mm256_set1_epi8((char)*sp);
        _mm256_storeu_si256((__m256i *)dp, v);
        if (UNLIKELY(length > 32)) {
            uint8_t *end = dp + length;
            dp += 32;
            do {
                _mm256_storeu_si256((__m256i *)dp, v);
                dp += 32;
            } while (dp < end);
        }
        return;
    }
    {
        uint8_t *end = dp + length;
        /* Step is a multiple of dist so the pattern phase stays aligned. */
        __m128i pat = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)sp),
                                       _mm_load_si128((const __m128i *)k_rep[dist]));
        size_t step = 16 - 16 % dist;
        do {
            _mm_storeu_si128((__m128i *)dp, pat);
            dp += step;
        } while (dp < end);
    }
#else
    uint8_t *end = dp + length;
    while (dp < end)
        *dp++ = *sp++;
#endif
}

int sang_inflate_raw_ex(const uint8_t *in, size_t in_len, uint8_t *out,
                        size_t out_cap, size_t *out_len, size_t *in_used)
{
    tables_t T __attribute__((aligned(64)));
    uint8_t ll[288 + 32];
    uint64_t bb = 0;
    unsigned bc = 0, ov = 0;
    size_t ip = 0, op = 0;
    int cur = 0, final;

    if (!out_len)
        return SANG_INFLATE_E_ARG;
    *out_len = 0;
    if ((in_len && !in) || (out_cap && !out))
        return SANG_INFLATE_E_ARG;

    do {
        unsigned hdr, btype;
        GETBITS(hdr, 3);
        final = (int)(hdr & 1);
        btype = hdr >> 1;

        if (btype == 0) {
            size_t len, nlen, nbytes;
            unsigned drop = bc & 7;
            DROP(drop);
            nbytes = bc >> 3;
            if (nbytes < ov)
                FAIL(SANG_INFLATE_E_TRUNCATED);
            ip -= nbytes - ov; /* hand whole buffered bytes back */
            bb = 0;
            bc = 0;
            ov = 0;
            if (in_len - ip < 4)
                FAIL(SANG_INFLATE_E_TRUNCATED);
            len = (size_t)in[ip] | ((size_t)in[ip + 1] << 8);
            nlen = (size_t)in[ip + 2] | ((size_t)in[ip + 3] << 8);
            if ((len ^ nlen) != 0xffff)
                FAIL(SANG_INFLATE_E_STORED_LEN);
            ip += 4;
            if (in_len - ip < len)
                FAIL(SANG_INFLATE_E_TRUNCATED);
            if (out_cap - op < len)
                FAIL(SANG_INFLATE_E_OVERFLOW);
            copy_bytes(out + op, in + ip, len);
            ip += len;
            op += len;
            continue;
        }

        if (btype == 1) {
            if (cur != 1) {
                unsigned i;
                for (i = 0; i < 144; i++) ll[i] = 8;
                for (; i < 256; i++) ll[i] = 9;
                for (; i < 280; i++) ll[i] = 7;
                for (; i < 288; i++) ll[i] = 8;
                for (; i < 320; i++) ll[i] = 5;
                if (build_table(T.lit, LIT_CAP, LIT_ROOT, ll, 288, KIND_LIT, 0) ||
                    build_table(T.dst, DST_CAP, DST_ROOT, ll + 288, 32, KIND_DST, 0))
                    FAIL(SANG_INFLATE_E_BAD_TABLE);
                cur = 1;
            }
        } else if (btype == 2) {
            uint32_t pre[1u << PRE_ROOT];
            uint8_t pl[19];
            unsigned hlit, hdist, hclen, total, i = 0, v;

            cur = 0; /* tables are about to be overwritten */
            GETBITS(v, 14);
            hlit = (v & 31) + 257;
            hdist = ((v >> 5) & 31) + 1;
            hclen = (v >> 10) + 4;
            if (hlit > 286 || hdist > 30)
                FAIL(SANG_INFLATE_E_BAD_TABLE);
            for (i = 0; i < 19; i++)
                pl[i] = 0;
            for (i = 0; i < hclen; i++) {
                GETBITS(v, 3);
                pl[k_pre_order[i]] = (uint8_t)v;
            }
            if (build_table(pre, 1u << PRE_ROOT, PRE_ROOT, pl, 19, KIND_PRE, 0))
                FAIL(SANG_INFLATE_E_BAD_TABLE);

            total = hlit + hdist;
            i = 0;
            while (i < total) {
                uint32_t e;
                unsigned sym, rep, val;
                REFILL();
                e = pre[BZHI(bb, PRE_ROOT)];
                if (UNLIKELY(E_TYPE(e) == T_BAD))
                    FAIL(SANG_INFLATE_E_BAD_TABLE);
                DROP(E_LEN(e));
                sym = E_VAL(e);
                if (sym < 16) {
                    ll[i++] = (uint8_t)sym;
                    continue;
                }
                if (sym == 16) {
                    if (i == 0)
                        FAIL(SANG_INFLATE_E_BAD_TABLE);
                    val = ll[i - 1];
                    rep = 3 + (unsigned)BZHI(bb, 2);
                    DROP(2);
                } else if (sym == 17) {
                    val = 0;
                    rep = 3 + (unsigned)BZHI(bb, 3);
                    DROP(3);
                } else {
                    val = 0;
                    rep = 11 + (unsigned)BZHI(bb, 7);
                    DROP(7);
                }
                if (rep > total - i)
                    FAIL(SANG_INFLATE_E_BAD_TABLE);
                while (rep--)
                    ll[i++] = (uint8_t)val;
            }
            if (ll[256] == 0) /* no end-of-block code */
                FAIL(SANG_INFLATE_E_BAD_TABLE);
            if (build_table(T.lit, LIT_CAP, LIT_ROOT, ll, hlit, KIND_LIT, 1) ||
                build_table(T.dst, DST_CAP, DST_ROOT, ll + hlit, hdist, KIND_DST, 1))
                FAIL(SANG_INFLATE_E_BAD_TABLE);
        } else {
            FAIL(SANG_INFLATE_E_BAD_BLOCK_TYPE);
        }

        {
            uint32_t e;

            /*
             * Hot loop: needs 16 input bytes (two unchecked refills) and 290 output
             * bytes (max RFC 1951 match 258 + 32-byte AVX2 store slack).
             */
            if (ip + 16 <= in_len && out_cap - op >= 290) {
                const size_t in_fast = in_len - 16;
                const size_t out_fast = out_cap - 290;
                REFILL_FAST();
                FETCH(e, T.lit, LIT_ROOT);
                while (LIKELY(ip <= in_fast && op <= out_fast)) {
                    if (E_IS_LIT(e)) {
                        DROP(E_LEN(e));
                        out[op++] = (uint8_t)E_VAL(e);
                        FETCH(e, T.lit, LIT_ROOT);
                        if (E_IS_LIT(e)) {
                            DROP(E_LEN(e));
                            out[op++] = (uint8_t)E_VAL(e);
                            FETCH(e, T.lit, LIT_ROOT);
                            if (E_IS_LIT(e)) {
                                DROP(E_LEN(e));
                                out[op++] = (uint8_t)E_VAL(e);
                                REFILL_FAST();
                                FETCH(e, T.lit, LIT_ROOT);
                                continue;
                            }
                        }
                        REFILL_FAST();
                    }
                    if (LIKELY(E_TYPE(e) == T_LEN)) {
                        uint32_t d;
                        size_t length, dist;
                        TAKE(length, e);
                        FETCH(d, T.dst, DST_ROOT);
                        if (UNLIKELY(E_TYPE(d) != T_LEN))
                            FAIL(SANG_INFLATE_E_BAD_SYMBOL);
                        TAKE(dist, d);
                        REFILL_FAST();
                        FETCH(e, T.lit, LIT_ROOT);
                        if (UNLIKELY(dist > op))
                            FAIL(SANG_INFLATE_E_BAD_DISTANCE);
                        copy_match_slack(out + op, dist, length);
                        op += length;
                        continue;
                    }
                    if (E_TYPE(e) == T_EOB) {
                        DROP(E_LEN(e));
                        goto block_done;
                    }
                    FAIL(SANG_INFLATE_E_BAD_SYMBOL);
                }
            }

            /* Careful loop for the stream tail: one symbol per iteration, fully checked. */
            for (;;) {
                REFILL();
                FETCH(e, T.lit, LIT_ROOT);
                if (E_IS_LIT(e)) {
                    DROP(E_LEN(e));
                    PUT_LIT(e);
                    continue;
                }
                if (LIKELY(E_TYPE(e) == T_LEN)) {
                    uint32_t d;
                    size_t length, dist;
                    TAKE(length, e);
                    FETCH(d, T.dst, DST_ROOT);
                    if (UNLIKELY(E_TYPE(d) != T_LEN))
                        FAIL(SANG_INFLATE_E_BAD_SYMBOL);
                    TAKE(dist, d);
                    if (UNLIKELY(dist > op))
                        FAIL(SANG_INFLATE_E_BAD_DISTANCE);
                    if (UNLIKELY(length > out_cap - op))
                        FAIL(SANG_INFLATE_E_OVERFLOW);
                    {
                        const uint8_t *sp = out + op - dist;
                        uint8_t *dp = out + op, *end = dp + length;
                        op += length;
                        while (dp < end)
                            *dp++ = *sp++;
                    }
                    continue;
                }
                if (E_TYPE(e) == T_EOB) {
                    DROP(E_LEN(e));
                    break;
                }
                FAIL(SANG_INFLATE_E_BAD_SYMBOL);
            }
        }
    block_done:
        if (ov * 8u > bc)
            FAIL(SANG_INFLATE_E_TRUNCATED);
    } while (!final);

    if (ov * 8u > bc)
        FAIL(SANG_INFLATE_E_TRUNCATED);
    *out_len = op;
    if (in_used)
        *in_used = ip - ((bc - ov * 8u) >> 3);
    return SANG_INFLATE_OK;
}
