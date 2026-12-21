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
/* shrx masks the count to 6 bits, so the full entry acts as its own count. */
static inline uint64_t shrx64(uint64_t v, uint32_t n)
{
    __asm__("shrxq %2, %1, %0" : "=r"(v) : "r"(v), "r"((uint64_t)n));
    return v;
}
#define SHRX(v, n) shrx64((v), (n))
#else
#define BZHI(x, n) ((x) & (((uint64_t)1 << ((n) & 31)) - 1))
#define SHRX(v, n) ((v) >> ((n) & 31))
#endif

/*
 * Decode-table entry (u32), consumed by one bit-buffer shift:
 *   bits  4-0:  bits consumed here (codeword + extra; root for sub pointers)
 *   bits 11-8:  codeword bits at this lookup; extra bits sit right above them
 *   bits 15-12: flags X_EXC/X_SUB/X_EOB/X_BAD
 *   bit  31:    literal; bits 30-16: value (literal, base, or subtable offset)
 * Consumed entries always keep bits 7-5 zero, so a hardware-masked 64-bit
 * shift by the entry (or BZHI of it) acts on exactly bits 4-0.
 */
enum { X_LIT = 0x80000000u, X_EXC = 0x8000u, X_SUB = 0x4000u,
       X_EOB = 0x2000u, X_BAD = 0x1000u };
#define E_BITS(e) ((e) & 31u)        /* bits consumed by this entry */
#define E_CODE(e) (((e) >> 8) & 15u) /* codeword bits; extra-bits shift */
#define E_VAL(e) ((e) >> 16)
#define E_IS_LIT(e) ((int32_t)(e) < 0)
#define BAD_ENTRY (X_EXC | X_BAD | 1u)
#define SUB_MASK(e) (((uint32_t)1 << E_CODE(e)) - 1)

#define LIT_ROOT_MAX 11
#define DST_ROOT_MAX 8
#define PRE_ROOT_MAX 7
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

/* Combines the symbol's static result with the codeword bits at this lookup. */
static uint32_t make_entry(unsigned kind, unsigned sym, unsigned code)
{
    if (kind == KIND_PRE)
        return ((uint32_t)sym << 16) | code;
    if (kind == KIND_LIT) {
        if (sym < 256)
            return X_LIT | ((uint32_t)sym << 16) | code;
        if (sym == 256)
            return X_EXC | X_EOB | code;
        if (sym < 286)
            return ((uint32_t)k_len_base[sym - 257] << 16) |
                   ((uint32_t)code << 8) | (code + k_len_extra[sym - 257]);
        return BAD_ENTRY;
    }
    if (sym < 30)
        return ((uint32_t)k_dst_base[sym] << 16) |
               ((uint32_t)code << 8) | (code + k_dst_extra[sym]);
    return BAD_ENTRY;
}

static inline unsigned bsr32(uint32_t x)
{
    return 31 - __builtin_clz(x);
}

static void copy_entries(uint32_t *dst, const uint32_t *src, unsigned n)
{
#ifdef __AVX2__
    while (n >= 8) {
        _mm256_storeu_si256((__m256i *)dst, _mm256_loadu_si256((const __m256i *)src));
        dst += 8;
        src += 8;
        n -= 8;
    }
#endif
    while (n--)
        *dst++ = *src++;
}

/*
 * Builds a two-level canonical-Huffman decode table (root + subtables) and
 * returns the root bits actually used. The root is capped at the longest
 * codeword so small blocks stay cheap to build and incomplete lone-code
 * tables stay tiny. Root entries are placed by processing codewords in
 * canonical order and doubling the filled prefix whenever the length grows,
 * which fills the table with sequential vectorizable copies. Subtables are
 * sized with the classic codespace walk over the remaining counts.
 * Rejects over-subscribed codes; incomplete codes only as a lone 1-bit code
 * when allow_single is set (zlib policy), with the unused slots decoding to
 * X_BAD so an invalid stream fails at decode time.
 */
static int build_table(uint32_t *tab, unsigned cap, const uint8_t *lens,
                       unsigned n, unsigned kind, int allow_single,
                       unsigned root_max, unsigned *root_ret)
{
    unsigned count[16], remain[16], offs[17];
    uint16_t sorted[288];
    unsigned root, max_len = 0, rsize, total, k, len;
    unsigned cur_end = 1;
    uint32_t codeword = 0, used;
    int left;

    for (len = 0; len < 16; len++)
        count[len] = 0;
    for (k = 0; k < n; k++) {
        count[lens[k]]++;
        if (lens[k] > max_len)
            max_len = lens[k];
    }

    root = root_max < max_len ? root_max : max_len;
    if (root < 1)
        root = 1;
    rsize = 1u << root;
    *root_ret = root;

    if (max_len == 0) {
        for (k = 0; k < rsize; k++)
            tab[k] = BAD_ENTRY;
        return 0;
    }

    left = 1;
    for (len = 1; len < 16; len++) {
        left = (left << 1) - (int)count[len];
        if (left < 0)
            return SANG_INFLATE_E_BAD_TABLE;
    }
    if (left > 0) {
        if (!(allow_single && max_len == 1))
            return SANG_INFLATE_E_BAD_TABLE;
        /* Lone 1-bit code; the unused codeword decodes to X_BAD. */
        for (k = 0; k < rsize; k++)
            tab[k] = BAD_ENTRY;
        for (k = 0; k < n; k++)
            if (lens[k]) {
                tab[0] = make_entry(kind, k, 1);
                break;
            }
        return 0;
    }

    offs[1] = 0;
    for (len = 1; len < 16; len++) {
        offs[len + 1] = offs[len] + count[len];
        remain[len] = count[len];
    }
    total = offs[16];
    for (k = 0; k < n; k++)
        if (lens[k])
            sorted[offs[lens[k]]++] = (uint16_t)k;

    /* Root pass: codewords of length <= root, in canonical order. */
    for (k = 0; k < total && lens[sorted[k]] <= root; k++) {
        unsigned sym = sorted[k];
        len = lens[sym];
        /* Grow the filled prefix to 2^len, copying the old half up. */
        while (cur_end < (1u << len)) {
            copy_entries(tab + cur_end, tab, cur_end);
            cur_end <<= 1;
        }
        tab[codeword] = make_entry(kind, sym, len);
        remain[len]--;
        if (k + 1 < total) {
            uint32_t bit = 1u << bsr32(codeword ^ ((1u << len) - 1));
            codeword = (codeword & (bit - 1)) | bit;
        }
    }
    /* Replicate the filled prefix across the whole root table. */
    while (cur_end < rsize) {
        copy_entries(tab + cur_end, tab, cur_end);
        cur_end <<= 1;
    }
    if (k == total)
        return 0;

    /* Subtable pass: same enumeration continues for codewords > root bits. */
    used = rsize;
    {
        uint32_t cur_prefix = 0xffffffffu, sub_start = 0, sub_size = 0;
        for (; k < total; k++) {
            unsigned sym = sorted[k];
            uint32_t prefix = codeword & (rsize - 1);
            uint32_t e, j;
            len = lens[sym];
            if (prefix != cur_prefix) {
                unsigned cb = len - root;
                int lf = 1 << cb;
                while (cb + root < max_len) {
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
                tab[prefix] = X_EXC | X_SUB | ((uint32_t)cb << 8) | root |
                              ((uint32_t)sub_start << 16);
            }
            e = make_entry(kind, sym, len - root);
            for (j = sub_start + (codeword >> root); j < sub_start + sub_size;
                 j += 1u << (len - root))
                tab[j] = e;
            remain[len]--;
            if (k + 1 < total) {
                uint32_t bit = 1u << bsr32(codeword ^ ((1u << len) - 1));
                codeword = (codeword & (bit - 1)) | bit;
            }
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
 * Bit buffer: after REFILL at least 56 consumable bits are valid. Past the
 * real end of input, zero "virtual" bytes are appended and counted in ov;
 * consuming any of them means the stream was truncated, detected on the next
 * slow refill or at block end, so the hot path pays nothing for it.
 *
 * bc's low byte is the exact valid-bit count; higher bits hold garbage
 * because consumption does bc -= entry with the full entry. All uses read
 * bc through a 6-bit mask. Consumed entries keep bits 7-5 of the entry
 * zero, so the count and the entry share the low byte.
 */
#define REFILL()                                                              \
    do {                                                                      \
        if (LIKELY(in_len - ip >= 8)) {                                       \
            bb |= load64(in + ip) << (bc & 63);                               \
            ip += 7 - ((bc >> 3) & 7);                                        \
            bc |= 56;                                                         \
        } else {                                                              \
            if (UNLIKELY(ov * 8u > (bc & 63)))                                \
                FAIL(SANG_INFLATE_E_TRUNCATED);                                \
            while ((bc & 63) < 56) {                                          \
                if (ip < in_len)                                              \
                    bb |= (uint64_t)in[ip++] << (bc & 63);                    \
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
        (v) = (unsigned)(bb & (((uint64_t)1 << (n)) - 1));                    \
        DROP(n);                                                              \
    } while (0)

/* Caller guarantees ip + 8 <= in_len (fast loop keeps 16 bytes of slack). */
#define REFILL_FAST()                                                         \
    do {                                                                      \
        bb |= load64(in_p) << (bc & 63);                                      \
        in_p += 7 - ((bc >> 3) & 7);                                          \
        bc |= 56;                                                             \
    } while (0)

/* Consume an already-fetched entry; needs its bits present in bb. */
#define CONSUME(e) (saved = bb, bb = SHRX(bb, (e)), bc -= (e))

/* Value = base + extra bits of a consumed length/distance entry. */
#define TAKE_EXTRA(e) ((size_t)(BZHI(saved, (e)) >> E_CODE(e)))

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

/*
 * Fast-loop match copy; the caller guarantees 290 spare bytes after op, so
 * vector stores may overshoot the match by up to 31 bytes but stay inside
 * out[] (the API permits clobbering bytes past *out_len up to out_cap).
 */
static inline void copy_match_slack(uint8_t *dp, size_t dist, size_t length)
{
    const uint8_t *sp = dp - dist;
#ifdef __AVX2__
    if (LIKELY(dist >= 32)) {
        uint8_t *end = dp + length;
        if (LIKELY(length <= 32)) {
            _mm256_storeu_si256((__m256i *)dp, _mm256_loadu_si256((const __m256i *)sp));
            return;
        }
        /* Paired 32B stores only read past dp - dist when dist >= 64. */
        if (LIKELY(dist >= 64)) {
            while (dp + 64 <= end) {
                _mm256_storeu_si256((__m256i *)dp, _mm256_loadu_si256((const __m256i *)sp));
                _mm256_storeu_si256((__m256i *)(dp + 32),
                                    _mm256_loadu_si256((const __m256i *)(sp + 32)));
                dp += 64;
                sp += 64;
            }
        }
        do {
            _mm256_storeu_si256((__m256i *)dp, _mm256_loadu_si256((const __m256i *)sp));
            dp += 32;
            sp += 32;
        } while (dp < end);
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
    uint64_t bb = 0, saved = 0;
    unsigned bc = 0, ov = 0;
    unsigned lit_root, dst_root, pre_root;
    uint32_t lit_mask, dst_mask, pre_mask;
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
            nbytes = (bc & 63) >> 3;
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
                if (build_table(T.lit, LIT_CAP, ll, 288, KIND_LIT, 0, LIT_ROOT_MAX,
                                &lit_root) ||
                    build_table(T.dst, DST_CAP, ll + 288, 32, KIND_DST, 0, DST_ROOT_MAX,
                                &dst_root))
                    FAIL(SANG_INFLATE_E_BAD_TABLE);
                cur = 1;
            }
        } else if (btype == 2) {
            uint32_t pre[1u << PRE_ROOT_MAX];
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
            if (build_table(pre, 1u << PRE_ROOT_MAX, pl, 19, KIND_PRE, 0, PRE_ROOT_MAX,
                            &pre_root))
                FAIL(SANG_INFLATE_E_BAD_TABLE);
            pre_mask = (1u << pre_root) - 1;

            total = hlit + hdist;
            i = 0;
            while (i < total) {
                uint32_t e;
                unsigned sym, rep, val;
                /* 15 bits cover any precode codeword plus repeat extras. */
                if (UNLIKELY((bc & 63) < 15))
                    REFILL();
                e = pre[bb & pre_mask];
                if (UNLIKELY(e & X_EXC))
                    FAIL(SANG_INFLATE_E_BAD_TABLE);
                DROP(E_BITS(e));
                sym = E_VAL(e);
                if (sym < 16) {
                    ll[i++] = (uint8_t)sym;
                    continue;
                }
                if (sym == 16) {
                    if (i == 0)
                        FAIL(SANG_INFLATE_E_BAD_TABLE);
                    val = ll[i - 1];
                    rep = 3 + (unsigned)(bb & 3u);
                    DROP(2);
                } else if (sym == 17) {
                    val = 0;
                    rep = 3 + (unsigned)(bb & 7u);
                    DROP(3);
                } else {
                    val = 0;
                    rep = 11 + (unsigned)(bb & 0x7fu);
                    DROP(7);
                }
                if (rep > total - i)
                    FAIL(SANG_INFLATE_E_BAD_TABLE);
                while (rep--)
                    ll[i++] = (uint8_t)val;
            }
            if (ll[256] == 0) /* no end-of-block code */
                FAIL(SANG_INFLATE_E_BAD_TABLE);
            if (build_table(T.lit, LIT_CAP, ll, hlit, KIND_LIT, 1, LIT_ROOT_MAX,
                            &lit_root) ||
                build_table(T.dst, DST_CAP, ll + hlit, hdist, KIND_DST, 1,
                            DST_ROOT_MAX, &dst_root))
                FAIL(SANG_INFLATE_E_BAD_TABLE);
        } else {
            FAIL(SANG_INFLATE_E_BAD_BLOCK_TYPE);
        }

        lit_mask = (1u << lit_root) - 1;
        dst_mask = (1u << dst_root) - 1;

        {
            uint32_t e;

            /*
             * Hot loop: needs 16 input bytes (unchecked 8-byte refills) and
             * 290 output bytes (max match 258 + 31-byte copy overshoot).
             * The next litlen entry is preloaded before each item so the
             * table load latency overlaps with the current item's work.
             * Bit accounting: a refill restores 56 bits; a literal run
             * consumes at most 45 before its refill; the post-run check
             * guarantees 28 bits for the distance, so no chain reaches 56.
             */
            if (ip + 16 <= in_len && out_cap - op >= 290) {
                const uint8_t *in_p = in + ip;
                const uint8_t *in_fast = in + in_len - 16;
                uint8_t *out_p = out + op;
                uint8_t *out_fast = out + out_cap - 290;

                REFILL_FAST();
                e = T.lit[bb & lit_mask];
                while (LIKELY(in_p <= in_fast && out_p <= out_fast)) {
                    size_t length, dist;
                    uint32_t d;

                    CONSUME(e);
                    if (LIKELY(E_IS_LIT(e))) {
                        uint8_t l1 = (uint8_t)E_VAL(e);
                        e = T.lit[bb & lit_mask];
                        CONSUME(e);
                        *out_p++ = l1;
                        if (LIKELY(E_IS_LIT(e))) {
                            uint8_t l2 = (uint8_t)E_VAL(e);
                            e = T.lit[bb & lit_mask];
                            CONSUME(e);
                            *out_p++ = l2;
                            if (LIKELY(E_IS_LIT(e))) {
                                *out_p++ = (uint8_t)E_VAL(e);
                                REFILL_FAST();
                                e = T.lit[bb & lit_mask];
                                continue;
                            }
                        }
                        /* A length after literals may lack the 28 distance
                         * bits; direct matches always have them (56 - 16). */
                        if (UNLIKELY((bc & 63) < 28))
                            REFILL_FAST();
                    }
                    /* e is a consumed non-literal: length, EOB, bad, or done. */
                    if (UNLIKELY(e & X_EXC)) {
                        if (e & X_EOB) {
                            ip = (size_t)(in_p - in);
                            op = (size_t)(out_p - out);
                            goto block_done;
                        }
                        if (e & X_BAD)
                            FAIL(SANG_INFLATE_E_BAD_SYMBOL);
                        /* Subtable entry: root bits were consumed above. */
                        e = T.lit[E_VAL(e) + (bb & SUB_MASK(e))];
                        CONSUME(e);
                        if (LIKELY(E_IS_LIT(e))) {
                            *out_p++ = (uint8_t)E_VAL(e);
                            REFILL_FAST();
                            e = T.lit[bb & lit_mask];
                            continue;
                        }
                        if (e & X_EOB) {
                            ip = (size_t)(in_p - in);
                            op = (size_t)(out_p - out);
                            goto block_done;
                        }
                        /* Subtable length: the 9 sub bits may have dropped
                         * bc below the 28 the distance decode needs. */
                        if (UNLIKELY((bc & 63) < 28))
                            REFILL_FAST();
                    }
                    /* Length entry (from root or subtable). */
                    length = E_VAL(e) + TAKE_EXTRA(e);
                    d = T.dst[bb & dst_mask];
                    CONSUME(d);
                    if (UNLIKELY(d & X_EXC)) {
                        if (d & X_BAD)
                            FAIL(SANG_INFLATE_E_BAD_SYMBOL);
                        d = T.dst[E_VAL(d) + (bb & SUB_MASK(d))];
                        CONSUME(d);
                    }
                    dist = E_VAL(d) + TAKE_EXTRA(d);
                    if (UNLIKELY(dist > (size_t)(out_p - out)))
                        FAIL(SANG_INFLATE_E_BAD_DISTANCE);
                    /* The lookup needs lit_root real bits, so refill first
                     * when the offset decode left too few; the refill after
                     * only adds bits above them, leaving the entry valid. */
                    if (UNLIKELY((bc & 63) < lit_root))
                        REFILL_FAST();
                    e = T.lit[bb & lit_mask];
                    REFILL_FAST();
                    copy_match_slack(out_p, dist, length);
                    out_p += length;
                }
                ip = (size_t)(in_p - in);
                op = (size_t)(out_p - out);
            }

            /* Careful loop for the stream tail: one symbol per iteration. */
            for (;;) {
                REFILL();
                e = T.lit[bb & lit_mask];
                CONSUME(e);
                if (E_IS_LIT(e)) {
                    PUT_LIT(e);
                    continue;
                }
                if (e & X_EXC) {
                    if (e & X_EOB)
                        break;
                    if (e & X_BAD)
                        FAIL(SANG_INFLATE_E_BAD_SYMBOL);
                    e = T.lit[E_VAL(e) + (bb & SUB_MASK(e))];
                    CONSUME(e);
                    if (E_IS_LIT(e)) {
                        PUT_LIT(e);
                        continue;
                    }
                    if (e & X_EOB)
                        break;
                    if (e & X_BAD)
                        FAIL(SANG_INFLATE_E_BAD_SYMBOL);
                }
                {
                    size_t length, dist;
                    uint32_t d;
                    length = E_VAL(e) + TAKE_EXTRA(e);
                    REFILL();
                    d = T.dst[bb & dst_mask];
                    CONSUME(d);
                    if (UNLIKELY(d & X_EXC)) {
                        if (d & X_BAD)
                            FAIL(SANG_INFLATE_E_BAD_SYMBOL);
                        d = T.dst[E_VAL(d) + (bb & SUB_MASK(d))];
                        CONSUME(d);
                    }
                    dist = E_VAL(d) + TAKE_EXTRA(d);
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
            }
        }
    block_done:
        if (ov * 8u > (bc & 63))
            FAIL(SANG_INFLATE_E_TRUNCATED);
    } while (!final);

    if (ov * 8u > (bc & 63))
        FAIL(SANG_INFLATE_E_TRUNCATED);
    *out_len = op;
    if (in_used)
        *in_used = ip - (((bc & 63) - ov * 8u) >> 3);
    return SANG_INFLATE_OK;
}
