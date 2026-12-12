/*
 * V3 BREAKTHROUGH: 4-State ILP + 100% Coalesced Cooperative SMEM Stream Prefetch Fused rANS10 + GEMV
 *
 * Eliminates the final V2 bottleneck (uncoalesced per-lane uint16 global memory traffic amplification):
 *   1. Before the K_TILE loop, all 32 lanes of each warp cooperatively load their ENTIRE tile's
 *      compressed stream (~2.7-5.4 KB for BF16, ~6.5 KB for FP8) from HBM into Shared Memory
 *      using 100% COALESCED 32-bit/16-bit warp-wide loads (ZERO memory traffic amplification!).
 *   2. Inside the K_TILE loop, EVERY rANS refill reads directly from Shared Memory (20 cycles,
 *      ZERO HBM/L2 stalls, ZERO __ballot_sync, ZERO warp divergence stall!).
 *   3. 4-State ILP (s0, s1, s2, s3) + 4 KB Pre-Shifted FP32 Exponent LUT + __ldg float4 x broadcast!
 *   4. Uses exact same V2 packer binary format (tile_bases[tile_id+1] - tile_bases[tile_id] = tile words!).
 */
#include <stdint.h>

#define WARPS_PER_CTA 4
#define THREADS_PER_CTA (WARPS_PER_CTA * 32)

__device__ __forceinline__ float fuse_bf16_to_f32(uint32_t sm_byte, uint32_t lut_entry) {
    uint32_t f32_bits = ((sm_byte & 0x80u) << 24) | (lut_entry & 0x7F800000u) | ((sm_byte & 0x7Fu) << 16);
    return __uint_as_float(f32_bits);
}

/* Cooperative warp-level 100% coalesced copy from global uint16 stream -> SMEM uint16 buffer */
__device__ __forceinline__ void warp_load_stream_smem(
    const uint16_t * __restrict__ g_src,
    uint16_t       * __restrict__ s_dst,
    int n_u16,
    int lane
) {
    /* Vectorize as uint32 when aligned to 4 bytes (2x fewer instructions, 128B coalesced transactions!) */
    uintptr_t addr = (uintptr_t)g_src;
    if ((addr & 3u) == 0u) {
        const uint32_t *g32 = (const uint32_t *)g_src;
        uint32_t *s32 = (uint32_t *)s_dst;
        int n32 = n_u16 >> 1;
        for (int i = lane; i < n32; i += 32) {
            s32[i] = __ldg(&g32[i]);
        }
        if ((n_u16 & 1) && lane == 0) {
            s_dst[n_u16 - 1] = __ldg(&g_src[n_u16 - 1]);
        }
    } else {
        for (int i = lane; i < n_u16; i += 32) {
            s_dst[i] = __ldg(&g_src[i]);
        }
    }
    __syncwarp();
}

template <int B_SZ>
__device__ __forceinline__ void fused_bf16_v3_gemv_impl(
    const uint32_t * __restrict__ sm_packed,
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_bases,
    const uint16_t * __restrict__ lane_rel_off,
    const uint16_t * __restrict__ stream,
    const uint32_t * __restrict__ g_lut,
    const float4   * __restrict__ x4,
    float          * __restrict__ y,
    int M_rows,
    int K_cols,
    int K_TILE,
    int max_tile_u16  /* stride in uint16 words per warp in dynamic SMEM (aligned to even) */
) {
    __shared__ uint32_t s_lut[1024]; /* 4 KB SMEM */
    extern __shared__ uint16_t s_stream_all[]; /* [WARPS_PER_CTA * max_tile_u16] */

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    #pragma unroll
    for (int i = tid; i < 1024; i += THREADS_PER_CTA) {
        s_lut[i] = g_lut[i];
    }
    __syncthreads();

    int kt = blockIdx.x;
    int n_kt = K_cols / K_TILE;
    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    int n_rb = M_rows >> 5;
    if (rb >= n_rb) return;

    int tile_id = rb * n_kt + kt;
    uint32_t t_base = tile_bases[tile_id];
    uint32_t t_end  = tile_bases[tile_id + 1];
    int n_u16 = (int)(t_end - t_base);

    /* 100% COALESCED warp-wide prefetch of the ENTIRE tile's compressed exponent stream into SMEM! */
    uint16_t *s_wstream = s_stream_all + warp_id * max_tile_u16;
    warp_load_stream_smem(stream + t_base, s_wstream, n_u16, lane);

    const uint32_t *st_base = init_states + (size_t)tile_id * 128 + lane;
    uint32_t s0 = st_base[0];
    uint32_t s1 = st_base[32];
    uint32_t s2 = st_base[64];
    uint32_t s3 = st_base[96];

    const uint16_t *p = s_wstream + lane_rel_off[(size_t)tile_id * 32 + lane];
    int n_k4 = K_TILE >> 2;
    const uint32_t *sm_tile = sm_packed + (size_t)tile_id * (size_t)n_k4 * 32 + lane;
    int k4_stride = K_cols >> 2;
    int k4_base = (kt * K_TILE) >> 2;

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    for (int k4 = 0; k4 < n_k4; ++k4) {
        uint32_t sm4 = __ldg(&sm_tile[(size_t)k4 * 32]);

        uint32_t e0 = s_lut[s0 & 1023u];
        uint32_t e1 = s_lut[s1 & 1023u];
        uint32_t e2 = s_lut[s2 & 1023u];
        uint32_t e3 = s_lut[s3 & 1023u];

        s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
        s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
        s2 = ((e2 >> 10) & 0x7FFu) * (s2 >> 10) + (e2 & 0x3FFu);
        s3 = ((e3 >> 10) & 0x7FFu) * (s3 >> 10) + (e3 & 0x3FFu);

        /* 100% SMEM REFILLS — ZERO global memory traffic amplification! */
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);
        if (s2 < 65536u) s2 = (s2 << 16) | (uint32_t)(*p++);
        if (s3 < 65536u) s3 = (s3 << 16) | (uint32_t)(*p++);

        float w0 = fuse_bf16_to_f32(sm4 & 0xFFu, e0);
        float w1 = fuse_bf16_to_f32((sm4 >> 8) & 0xFFu, e1);
        float w2 = fuse_bf16_to_f32((sm4 >> 16) & 0xFFu, e2);
        float w3 = fuse_bf16_to_f32(sm4 >> 24, e3);

        int x_idx = k4_base + k4;
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            float4 xv = __ldg(&x4[(size_t)b * k4_stride + x_idx]);
            acc[b] = fmaf(w0, xv.x, acc[b]);
            acc[b] = fmaf(w1, xv.y, acc[b]);
            acc[b] = fmaf(w2, xv.z, acc[b]);
            acc[b] = fmaf(w3, xv.w, acc[b]);
        }
    }

    int row = rb * 32 + lane;
    if (n_kt == 1) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) y[(size_t)b * M_rows + row] = acc[b];
    } else {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) atomicAdd(&y[(size_t)b * M_rows + row], acc[b]);
    }
}

template <int B_SZ>
__device__ __forceinline__ void fused_u8_v3_gemv_impl(
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_bases,
    const uint16_t * __restrict__ lane_rel_off,
    const uint16_t * __restrict__ stream,
    const uint32_t * __restrict__ g_lut,
    const float    * __restrict__ g_deq_lut,
    const float    * __restrict__ row_scales,
    const float4   * __restrict__ x4,
    float          * __restrict__ y,
    int M_rows,
    int K_cols,
    int K_TILE,
    int max_tile_u16
) {
    __shared__ uint32_t s_lut[1024];
    __shared__ float s_deq[256];
    extern __shared__ uint16_t s_stream_all[];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    #pragma unroll
    for (int i = tid; i < 1024; i += THREADS_PER_CTA) s_lut[i] = g_lut[i];
    #pragma unroll
    for (int i = tid; i < 256; i += THREADS_PER_CTA) s_deq[i] = g_deq_lut[i];
    __syncthreads();

    int kt = blockIdx.x;
    int n_kt = K_cols / K_TILE;
    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    if (rb >= (M_rows >> 5)) return;

    int tile_id = rb * n_kt + kt;
    uint32_t t_base = tile_bases[tile_id];
    int n_u16 = (int)(tile_bases[tile_id + 1] - t_base);

    uint16_t *s_wstream = s_stream_all + warp_id * max_tile_u16;
    warp_load_stream_smem(stream + t_base, s_wstream, n_u16, lane);

    const uint32_t *st_base = init_states + (size_t)tile_id * 128 + lane;
    uint32_t s0 = st_base[0], s1 = st_base[32], s2 = st_base[64], s3 = st_base[96];
    const uint16_t *p = s_wstream + lane_rel_off[(size_t)tile_id * 32 + lane];
    int n_k4 = K_TILE >> 2;
    int k4_stride = K_cols >> 2;
    int k4_base = (kt * K_TILE) >> 2;

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    for (int k4 = 0; k4 < n_k4; ++k4) {
        uint32_t e0 = s_lut[s0 & 1023u];
        uint32_t e1 = s_lut[s1 & 1023u];
        uint32_t e2 = s_lut[s2 & 1023u];
        uint32_t e3 = s_lut[s3 & 1023u];

        s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
        s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
        s2 = ((e2 >> 10) & 0x7FFu) * (s2 >> 10) + (e2 & 0x3FFu);
        s3 = ((e3 >> 10) & 0x7FFu) * (s3 >> 10) + (e3 & 0x3FFu);

        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);
        if (s2 < 65536u) s2 = (s2 << 16) | (uint32_t)(*p++);
        if (s3 < 65536u) s3 = (s3 << 16) | (uint32_t)(*p++);

        float w0 = s_deq[e0 >> 24];
        float w1 = s_deq[e1 >> 24];
        float w2 = s_deq[e2 >> 24];
        float w3 = s_deq[e3 >> 24];

        int x_idx = k4_base + k4;
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            float4 xv = __ldg(&x4[(size_t)b * k4_stride + x_idx]);
            acc[b] = fmaf(w0, xv.x, acc[b]);
            acc[b] = fmaf(w1, xv.y, acc[b]);
            acc[b] = fmaf(w2, xv.z, acc[b]);
            acc[b] = fmaf(w3, xv.w, acc[b]);
        }
    }

    int row = rb * 32 + lane;
    float sc = row_scales[row];
    if (n_kt == 1) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) y[(size_t)b * M_rows + row] = acc[b] * sc;
    } else {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) atomicAdd(&y[(size_t)b * M_rows + row], acc[b] * sc);
    }
}

extern "C" {

__global__ void fused_bf16_v3_b1(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_bases,
    const uint16_t *lane_rel_off, const uint16_t *stream, const uint32_t *g_lut,
    const float4 *x4, float *y, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_bf16_v3_gemv_impl<1>(sm_packed, init_states, tile_bases, lane_rel_off, stream, g_lut, x4, y, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ void fused_bf16_v3_b2(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_bases,
    const uint16_t *lane_rel_off, const uint16_t *stream, const uint32_t *g_lut,
    const float4 *x4, float *y, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_bf16_v3_gemv_impl<2>(sm_packed, init_states, tile_bases, lane_rel_off, stream, g_lut, x4, y, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ void fused_bf16_v3_b4(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_bases,
    const uint16_t *lane_rel_off, const uint16_t *stream, const uint32_t *g_lut,
    const float4 *x4, float *y, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_bf16_v3_gemv_impl<4>(sm_packed, init_states, tile_bases, lane_rel_off, stream, g_lut, x4, y, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ void fused_bf16_v3_b8(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_bases,
    const uint16_t *lane_rel_off, const uint16_t *stream, const uint32_t *g_lut,
    const float4 *x4, float *y, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_bf16_v3_gemv_impl<8>(sm_packed, init_states, tile_bases, lane_rel_off, stream, g_lut, x4, y, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ void fused_u8_v3_b1(
    const uint32_t *init_states, const uint32_t *tile_bases, const uint16_t *lane_rel_off,
    const uint16_t *stream, const uint32_t *g_lut, const float *g_deq_lut, const float *row_scales,
    const float4 *x4, float *y, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_u8_v3_gemv_impl<1>(init_states, tile_bases, lane_rel_off, stream, g_lut, g_deq_lut, row_scales, x4, y, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ void fused_u8_v3_b4(
    const uint32_t *init_states, const uint32_t *tile_bases, const uint16_t *lane_rel_off,
    const uint16_t *stream, const uint32_t *g_lut, const float *g_deq_lut, const float *row_scales,
    const float4 *x4, float *y, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_u8_v3_gemv_impl<4>(init_states, tile_bases, lane_rel_off, stream, g_lut, g_deq_lut, row_scales, x4, y, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ void fused_u8_v3_b8(
    const uint32_t *init_states, const uint32_t *tile_bases, const uint16_t *lane_rel_off,
    const uint16_t *stream, const uint32_t *g_lut, const float *g_deq_lut, const float *row_scales,
    const float4 *x4, float *y, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_u8_v3_gemv_impl<8>(init_states, tile_bases, lane_rel_off, stream, g_lut, g_deq_lut, row_scales, x4, y, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ void gpu_bf16_v3_decompress_verify(
    const uint32_t * __restrict__ sm_packed,
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_bases,
    const uint16_t * __restrict__ lane_rel_off,
    const uint16_t * __restrict__ stream,
    const uint32_t * __restrict__ g_lut,
    uint16_t       * __restrict__ out_u16,
    int M_rows,
    int K_cols,
    int K_TILE,
    int max_tile_u16
) {
    __shared__ uint32_t s_lut[1024];
    extern __shared__ uint16_t s_stream_all[];
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 1024; i += THREADS_PER_CTA) s_lut[i] = g_lut[i];
    __syncthreads();

    int kt = blockIdx.x, n_kt = K_cols / K_TILE;
    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    if (rb >= (M_rows >> 5)) return;

    int tile_id = rb * n_kt + kt;
    uint32_t t_base = tile_bases[tile_id];
    int n_u16 = (int)(tile_bases[tile_id + 1] - t_base);
    uint16_t *s_wstream = s_stream_all + warp_id * max_tile_u16;
    warp_load_stream_smem(stream + t_base, s_wstream, n_u16, lane);

    const uint32_t *st_base = init_states + (size_t)tile_id * 128 + lane;
    uint32_t s0 = st_base[0], s1 = st_base[32], s2 = st_base[64], s3 = st_base[96];
    const uint16_t *p = s_wstream + lane_rel_off[(size_t)tile_id * 32 + lane];
    int n_k4 = K_TILE >> 2;
    const uint32_t *sm_tile = sm_packed + (size_t)tile_id * (size_t)n_k4 * 32 + lane;
    int row = rb * 32 + lane, col0 = kt * K_TILE;

    for (int k4 = 0; k4 < n_k4; ++k4) {
        uint32_t sm4 = sm_tile[(size_t)k4 * 32];
        uint32_t e0 = s_lut[s0 & 1023u], e1 = s_lut[s1 & 1023u], e2 = s_lut[s2 & 1023u], e3 = s_lut[s3 & 1023u];
        s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
        s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
        s2 = ((e2 >> 10) & 0x7FFu) * (s2 >> 10) + (e2 & 0x3FFu);
        s3 = ((e3 >> 10) & 0x7FFu) * (s3 >> 10) + (e3 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);
        if (s2 < 65536u) s2 = (s2 << 16) | (uint32_t)(*p++);
        if (s3 < 65536u) s3 = (s3 << 16) | (uint32_t)(*p++);

        uint32_t exps[4] = {(e0 >> 23) & 0xFFu, (e1 >> 23) & 0xFFu, (e2 >> 23) & 0xFFu, (e3 >> 23) & 0xFFu};
        uint16_t *dst = out_u16 + (size_t)row * K_cols + col0 + (k4 << 2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t sm_b = (sm4 >> (j * 8)) & 0xFFu;
            dst[j] = (uint16_t)(((sm_b & 0x80u) << 8) | (exps[j] << 7) | (sm_b & 0x7Fu));
        }
    }
}

} /* extern "C" */
