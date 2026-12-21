// Regenerate the embedded PTX with:
//   nvcc --ptx -arch=sm_75 -O3 -o src/v2/gpu_myers.ptx src/v2/gpu/gpu_myers.cu
#include <cuda_runtime.h>
#include <cstdint>

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr int PEQ_CHUNKS = 24;
constexpr int PEQ_STRIDE = 128 * PEQ_CHUNKS;
constexpr int SHORT_UNROLL = 8;
constexpr int WAVE_UNROLL = 4;
constexpr u32 FULL_MASK = 0xffffffffu;

// Peq is laid out as [word][byte][chunk] so a chunk lane reads consecutive words.
extern "C" __global__ void build_peq_u32(
    const u8* __restrict__ bytes,
    const int* __restrict__ offs,
    const int* __restrict__ lens,
    int count,
    u32* __restrict__ peq)
{
    const int word = blockIdx.x;
    if (word >= count) return;
    const int chunk = blockIdx.y;
    const int c = threadIdx.x;
    const int len = lens[word];
    const int begin = chunk * 32;
    u32 bits = 0;
    if (begin < len) {
        const int end = min(begin + 32, len);
        const u8* base = bytes + offs[word];
        for (int pos = begin; pos < end; ++pos) {
            if ((base[pos] & 127) == c) {
                bits |= 1u << (pos - begin);
            }
        }
    }
    peq[word * PEQ_STRIDE + c * PEQ_CHUNKS + chunk] = bits;
}

__device__ __forceinline__ int myers_short32(
    const u8* __restrict__ text,
    const u32* __restrict__ peq_row,
    int m,
    int n)
{
    const u32 top = 1u << (m - 1);
    u32 pv = 0xffffffffu;
    u32 mv = 0;
    int score = m;
    int pos = 0;
    // Loads are issued ahead of the dependent bit-parallel chain to hide latency.
    for (; pos + SHORT_UNROLL <= n; pos += SHORT_UNROLL) {
        u32 eq[SHORT_UNROLL];
        #pragma unroll
        for (int u = 0; u < SHORT_UNROLL; ++u) {
            eq[u] = text[pos + u];
        }
        #pragma unroll
        for (int u = 0; u < SHORT_UNROLL; ++u) {
            eq[u] = peq_row[(eq[u] & 127) * PEQ_CHUNKS];
        }
        #pragma unroll
        for (int u = 0; u < SHORT_UNROLL; ++u) {
            const u32 e = eq[u];
            const u32 xv = e | mv;
            const u32 xh = (((e & pv) + pv) ^ pv) | e;
            const u32 ph0 = mv | ~(xh | pv);
            const u32 mh0 = pv & xh;
            score += int((ph0 & top) != 0) - int((mh0 & top) != 0);
            const u32 ph = (ph0 << 1) | 1;
            const u32 mh = mh0 << 1;
            pv = mh | ~(xv | ph);
            mv = ph & xv;
        }
    }
    for (; pos < n; ++pos) {
        const u32 e = peq_row[(text[pos] & 127) * PEQ_CHUNKS];
        const u32 xv = e | mv;
        const u32 xh = (((e & pv) + pv) ^ pv) | e;
        const u32 ph0 = mv | ~(xh | pv);
        const u32 mh0 = pv & xh;
        score += int((ph0 & top) != 0) - int((mh0 & top) != 0);
        const u32 ph = (ph0 << 1) | 1;
        const u32 mh = mh0 << 1;
        pv = mh | ~(xv | ph);
        mv = ph & xv;
    }
    return score;
}

__device__ __forceinline__ int myers_short64(
    const u8* __restrict__ text,
    const u32* __restrict__ peq_row,
    int m,
    int n)
{
    const u64 top = 1ull << (m - 1);
    u64 pv = ~0ull;
    u64 mv = 0;
    int score = m;
    int pos = 0;
    for (; pos + SHORT_UNROLL <= n; pos += SHORT_UNROLL) {
        u32 idx[SHORT_UNROLL];
        u64 eq[SHORT_UNROLL];
        #pragma unroll
        for (int u = 0; u < SHORT_UNROLL; ++u) {
            idx[u] = text[pos + u];
        }
        #pragma unroll
        for (int u = 0; u < SHORT_UNROLL; ++u) {
            const uint2 cell = *reinterpret_cast<const uint2*>(
                peq_row + (idx[u] & 127) * PEQ_CHUNKS);
            eq[u] = u64(cell.x) | (u64(cell.y) << 32);
        }
        #pragma unroll
        for (int u = 0; u < SHORT_UNROLL; ++u) {
            const u64 e = eq[u];
            const u64 xv = e | mv;
            const u64 xh = (((e & pv) + pv) ^ pv) | e;
            const u64 ph0 = mv | ~(xh | pv);
            const u64 mh0 = pv & xh;
            score += int((ph0 & top) != 0) - int((mh0 & top) != 0);
            const u64 ph = (ph0 << 1) | 1;
            const u64 mh = mh0 << 1;
            pv = mh | ~(xv | ph);
            mv = ph & xv;
        }
    }
    for (; pos < n; ++pos) {
        const uint2 cell = *reinterpret_cast<const uint2*>(
            peq_row + (text[pos] & 127) * PEQ_CHUNKS);
        const u64 e = u64(cell.x) | (u64(cell.y) << 32);
        const u64 xv = e | mv;
        const u64 xh = (((e & pv) + pv) ^ pv) | e;
        const u64 ph0 = mv | ~(xh | pv);
        const u64 mh0 = pv & xh;
        score += int((ph0 & top) != 0) - int((mh0 & top) != 0);
        const u64 ph = (ph0 << 1) | 1;
        const u64 mh = mh0 << 1;
        pv = mh | ~(xv | ph);
        mv = ph & xv;
    }
    return score;
}

// One warp per pair: lane k owns 32-bit pattern chunk k and runs text column
// (step - k), so each step needs a single upward shuffle of
// {addition carry, horizontal +1, horizontal -1} from the lower chunk.
// Requires m <= 32 * PEQ_CHUNKS so every chunk fits in one lane.
__device__ __forceinline__ int myers_wavefront(
    const u8* __restrict__ text,
    const u32* __restrict__ peq_row,
    int m,
    int n,
    int lane)
{
    const int chunks = (m + 31) >> 5;
    const int last = chunks - 1;
    const u32 top = 1u << ((m - 1) & 31);
    const u32* lane_peq = peq_row + lane;
    const bool in_range_lane = lane < chunks;
    const bool owner = lane == last;
    // Lane 0 sees a constant boundary: no carry, horizontal delta +1.
    constexpr u32 BOUNDARY = 2u;
    u32 pv = 0xffffffffu;
    u32 mv = 0;
    u32 msg = 0;
    int score = m;
    const int steps = n + last;
    for (int t0 = 0; t0 < steps; t0 += WAVE_UNROLL) {
        u32 eq[WAVE_UNROLL];
        #pragma unroll
        for (int u = 0; u < WAVE_UNROLL; ++u) {
            const int col = t0 + u - lane;
            u32 c = 0;
            if (in_range_lane && col >= 0 && col < n) {
                c = text[col];
            }
            eq[u] = c;
        }
        #pragma unroll
        for (int u = 0; u < WAVE_UNROLL; ++u) {
            const int col = t0 + u - lane;
            const bool active = in_range_lane && col >= 0 && col < n;
            eq[u] = active ? lane_peq[(eq[u] & 127) * PEQ_CHUNKS] : 0;
        }
        #pragma unroll
        for (int u = 0; u < WAVE_UNROLL; ++u) {
            const int col = t0 + u - lane;
            const bool active = in_range_lane && col >= 0 && col < n;
            const u32 recv = __shfl_up_sync(FULL_MASK, msg, 1);
            const u32 in = lane == 0 ? BOUNDARY : recv;
            const u32 carry_in = in & 1;
            const u32 ph_in = (in >> 1) & 1;
            const u32 mh_in = (in >> 2) & 1;
            const u32 e = eq[u];
            const u32 x = e & pv;
            const u32 s0 = x + pv;
            const u32 sum = s0 + carry_in;
            const u32 carry_out = u32(s0 < x) | u32(sum < s0);
            const u32 xh = (sum ^ pv) | e;
            const u32 xv = e | mv;
            const u32 ph0 = mv | ~(xh | pv);
            const u32 mh0 = pv & xh;
            msg = carry_out | ((ph0 >> 31) << 1) | ((mh0 >> 31) << 2);
            const u32 ph = (ph0 << 1) | ph_in;
            const u32 mh = (mh0 << 1) | mh_in;
            if (active) {
                if (owner) {
                    score += int((ph0 & top) != 0) - int((mh0 & top) != 0);
                }
                pv = mh | ~(xv | ph);
                mv = ph & xv;
            }
        }
    }
    return owner ? score : 0;
}

extern "C" __global__ void myers_turbo_kernel(
    const u8* __restrict__ bytes,
    const int* __restrict__ offs,
    const int* __restrict__ lens,
    const u32* __restrict__ peq,
    const int* __restrict__ long_pat,
    const int* __restrict__ long_txt,
    int nl,
    int long_blocks,
    const int* __restrict__ short_pat,
    const int* __restrict__ short_txt,
    int ns,
    u64* __restrict__ sums,
    int iter)
{
    u64 result = 0;
    const int lane = threadIdx.x & 31;
    // Alternating accumulators let the next launch start from zero without a memset.
    u64* sum = sums + (iter & 1);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        sums[(iter + 1) & 1] = 0;
    }
    if (blockIdx.x < unsigned(long_blocks)) {
        const int warp = threadIdx.x >> 5;
        const int pair = blockIdx.x * (blockDim.x >> 5) + warp;
        if (pair < nl) {
            const int pat = long_pat[pair];
            const int txt = long_txt[pair];
            result = u64(myers_wavefront(
                bytes + offs[txt], peq + pat * PEQ_STRIDE, lens[pat], lens[txt], lane));
        }
    } else {
        const int pair = (blockIdx.x - long_blocks) * blockDim.x + threadIdx.x;
        if (pair < ns) {
            const int pat = short_pat[pair];
            const int txt = short_txt[pair];
    const int m = lens[pat];
    const int n = lens[txt];
    if (m == 0) {
        result = u64(n);
    } else {
        const u8* text = bytes + offs[txt];
        const u32* row = peq + pat * PEQ_STRIDE;
        const int distance = m <= 32
            ? myers_short32(text, row, m, n)
            : myers_short64(text, row, m, n);
        result = u64(distance);
    }
        }
    }

    #pragma unroll
    for (int width = 16; width > 0; width >>= 1) {
        result += __shfl_down_sync(FULL_MASK, result, width);
    }
    if (lane == 0 && result != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(sum),
                  static_cast<unsigned long long>(result));
    }
}
