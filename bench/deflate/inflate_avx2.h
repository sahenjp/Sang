/* Raw DEFLATE (RFC 1951) decoder, freestanding-friendly, AVX2/BMI2 fast paths. */
#ifndef SANG_INFLATE_AVX2_H
#define SANG_INFLATE_AVX2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    SANG_INFLATE_OK = 0,
    SANG_INFLATE_E_TRUNCATED = -1,      /* input ended inside the stream */
    SANG_INFLATE_E_BAD_BLOCK_TYPE = -2, /* BTYPE == 3 */
    SANG_INFLATE_E_STORED_LEN = -3,     /* LEN != ~NLEN */
    SANG_INFLATE_E_BAD_TABLE = -4,      /* malformed dynamic Huffman header */
    SANG_INFLATE_E_BAD_SYMBOL = -5,     /* code maps to no valid symbol */
    SANG_INFLATE_E_BAD_DISTANCE = -6,   /* distance reaches before output start */
    SANG_INFLATE_E_OVERFLOW = -7,       /* output would exceed out_cap */
    SANG_INFLATE_E_ARG = -8             /* NULL pointer with non-zero size */
};

/*
 * Decodes one complete raw DEFLATE stream. Trailing input after the final
 * block is ignored. On success *out_len is the decoded size; on error it is 0.
 * Bytes of out[] beyond *out_len (up to out_cap) are clobbered by SIMD copies.
 * Needs ~14 KiB of stack; never allocates.
 */
int sang_inflate_raw(const uint8_t *in, size_t in_len, uint8_t *out,
                     size_t out_cap, size_t *out_len);

/* As above; *in_used (optional) receives the input bytes consumed. */
int sang_inflate_raw_ex(const uint8_t *in, size_t in_len, uint8_t *out,
                        size_t out_cap, size_t *out_len, size_t *in_used);

const char *sang_inflate_strerror(int code);

#ifdef __cplusplus
}
#endif

#endif
