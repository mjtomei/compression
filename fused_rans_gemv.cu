/*
 * Track 4: Real Fused GPU Decompression + GEMV CUDA Kernels
 *
 * Implements Warp-Coalesced 32-Lane 16-bit-Renorm rANS Decompression FUSED directly
 * into registers with multi-batch GEMV (batch = 1, 2, 4, 8):
 *   - NEVER writes decompressed weights back to HBM/VRAM!
 *   - Uses __ballot_sync + __popc for 100% coalesced warp-wide uint16 rANS refills!
 *   - Packed uint32 SMEM LUT (8 KB for 1-ctx M=2048; 32 KB for 8-row-ctx M=1024)!
 *   - Coalesced uint32 sign+mantissa loads (4 weights / thread / load = 128B cache line)!
 *   - 1-instruction BF16->FP32 conversion via __uint_as_float(bf16_u32 << 16)!
 *   - Also includes bit-exact GPU weight reconstruction kernel for 0-bit-error proof,
 *     plus Fused FP8-E4M3 rANS GEMV and Fused INT8 rANS GEMV!
 *
 * Portable compilation:
 *   - Local GB10 (SM 12.1): nvcc -O3 -ptx -arch=sm_120 fused_rans_gemv.cu -o fused_rans_gemv_sm120.ptx
 *   - Remote RTX 3080 Ti (SM 8.6): nvcc -O3 -ptx -arch=sm_86 fused_rans_gemv.cu -o fused_rans_gemv_sm86.ptx
 *   Loaded cleanly via libcuda.so (cuModuleLoadData + cuLaunchKernel) on PyTorch CUDA tensors!
 */
#include <stdint.h>
#include <cuda_bf16.h>

#define WARPS_PER_CTA 4
#define THREADS_PER_CTA (WARPS_PER_CTA * 32)

/* Helper: load x[B, K_TILE] (FP32) into shared memory cooperatively */
template <int B_SZ>
__device__ __forceinline__ void load_x_smem(
    const float * __restrict__ x, /* [B_SZ, K_cols] */
    float * __restrict__ s_x,     /* [K_TILE, B_SZ] */
    int K_cols,
    int col0,
    int K_TILE,
    int tid
) {
    int total = B_SZ * K_TILE;
    for (int idx = tid; idx < total; idx += THREADS_PER_CTA) {
        int b = idx / K_TILE;
        int k = idx % K_TILE;
        s_x[k * B_SZ + b] = x[b * K_cols + col0 + k];
    }
}

/* ===============================================================================
 * 1. Fused BF16 Exponent-rANS32 (1-ctx, M=2048, 8 KB SMEM LUT) + GEMV
 *    Grid: (n_kt, (n_rb + WARPS_PER_CTA - 1) / WARPS_PER_CTA, 1)
 *    Block: (THREADS_PER_CTA = 128, 1, 1) -> 4 warps = 128 output rows per CTA!
 *    All 4 warps in a CTA share the SAME k_tile -> share x[B, K_TILE] in SMEM!
 * =============================================================================== */
template <int B_SZ>
__device__ __forceinline__ void fused_bf16_rans11_gemv_impl(
    const uint32_t * __restrict__ sm_packed,
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_offsets,
    const uint16_t * __restrict__ warp_stream,
    const uint32_t * __restrict__ g_lut,  /* [2048] packed (sym<<24)|(freq<<12)|off */
    const float    * __restrict__ x,      /* [B_SZ, K_cols] */
    float          * __restrict__ y,      /* [B_SZ, M_rows] (zero-initialized if n_kt > 1) */
    int M_rows,
    int K_cols,
    int K_TILE
) {
    __shared__ uint32_t s_lut[2048];
    extern __shared__ float s_x[]; /* [K_TILE * B_SZ] */

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    /* Cooperatively load 8 KB LUT into SMEM */
    #pragma unroll
    for (int i = tid; i < 2048; i += THREADS_PER_CTA) {
        s_lut[i] = g_lut[i];
    }

    int kt = blockIdx.x;
    int n_kt = K_cols / K_TILE;
    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    int n_rb = M_rows >> 5;

    load_x_smem<B_SZ>(x, s_x, K_cols, kt * K_TILE, K_TILE, tid);
    __syncthreads();

    if (rb >= n_rb) return;

    int tile_id = rb * n_kt + kt;
    uint32_t s = init_states[(size_t)tile_id * 32 + lane];
    uint32_t ptr = tile_offsets[tile_id];
    const uint32_t *sm_tile = sm_packed + (size_t)tile_id * (size_t)(K_TILE >> 2) * 32 + lane;
    const uint32_t lane_mask = (1u << lane) - 1u;

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    int n_k4 = K_TILE >> 2;
    for (int k4 = 0; k4 < n_k4; ++k4) {
        uint32_t sm4 = sm_tile[(size_t)k4 * 32];
        int kbase = k4 << 2;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t entry = s_lut[s & 2047u];
            uint32_t exp_u = entry >> 24;
            s = ((entry >> 12) & 0xFFFu) * (s >> 11) + (entry & 0xFFFu);

            bool need = (s < 65536u);
            unsigned mask = __ballot_sync(0xFFFFFFFFu, need);
            if (mask) {
                if (need) {
                    int rank = __popc(mask & lane_mask);
                    s = (s << 16) | (uint32_t)warp_stream[ptr + rank];
                }
                ptr += __popc(mask);
            }

            uint32_t sm_b = (sm4 >> (j * 8)) & 0xFFu;
            uint32_t bf16 = ((sm_b & 0x80u) << 8) | (exp_u << 7) | (sm_b & 0x7Fu);
            float w = __uint_as_float(bf16 << 16);

            const float *xk = s_x + (kbase + j) * B_SZ;
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                acc[b] = fmaf(w, xk[b], acc[b]);
            }
        }
    }

    int row = rb * 32 + lane;
    if (n_kt == 1) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) y[b * M_rows + row] = acc[b];
    } else {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) atomicAdd(&y[b * M_rows + row], acc[b]);
    }
}

/* ===============================================================================
 * 2. Fused BF16 Row-Context-8 Exponent-rANS32 (8 ctx, M=1024, 32 KB SMEM LUT) + GEMV
 *    Captures Track 3A per-row channel exponent conditioning with ZERO extra loop ops!
 * =============================================================================== */
template <int B_SZ>
__device__ __forceinline__ void fused_bf16_rans10_rowctx8_gemv_impl(
    const uint32_t * __restrict__ sm_packed,
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_offsets,
    const uint16_t * __restrict__ warp_stream,
    const uint32_t * __restrict__ g_luts,  /* [8 * 1024] packed LUTs */
    const uint8_t  * __restrict__ row_ctx, /* [M_rows] in 0..7 */
    const float    * __restrict__ x,
    float          * __restrict__ y,
    int M_rows,
    int K_cols,
    int K_TILE
) {
    __shared__ uint32_t s_luts[8 * 1024]; /* 32 KB SMEM */
    extern __shared__ float s_x[];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    for (int i = tid; i < 8 * 1024; i += THREADS_PER_CTA) {
        s_luts[i] = g_luts[i];
    }

    int kt = blockIdx.x;
    int n_kt = K_cols / K_TILE;
    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    int n_rb = M_rows >> 5;

    load_x_smem<B_SZ>(x, s_x, K_cols, kt * K_TILE, K_TILE, tid);
    __syncthreads();

    if (rb >= n_rb) return;

    int row = rb * 32 + lane;
    const uint32_t *my_lut = s_luts + ((int)row_ctx[row] << 10);

    int tile_id = rb * n_kt + kt;
    uint32_t s = init_states[(size_t)tile_id * 32 + lane];
    uint32_t ptr = tile_offsets[tile_id];
    const uint32_t *sm_tile = sm_packed + (size_t)tile_id * (size_t)(K_TILE >> 2) * 32 + lane;
    const uint32_t lane_mask = (1u << lane) - 1u;

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    int n_k4 = K_TILE >> 2;
    for (int k4 = 0; k4 < n_k4; ++k4) {
        uint32_t sm4 = sm_tile[(size_t)k4 * 32];
        int kbase = k4 << 2;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t entry = my_lut[s & 1023u];
            uint32_t exp_u = entry >> 24;
            s = ((entry >> 12) & 0xFFFu) * (s >> 10) + (entry & 0xFFFu);

            bool need = (s < 65536u);
            unsigned mask = __ballot_sync(0xFFFFFFFFu, need);
            if (mask) {
                if (need) {
                    int rank = __popc(mask & lane_mask);
                    s = (s << 16) | (uint32_t)warp_stream[ptr + rank];
                }
                ptr += __popc(mask);
            }

            uint32_t sm_b = (sm4 >> (j * 8)) & 0xFFu;
            uint32_t bf16 = ((sm_b & 0x80u) << 8) | (exp_u << 7) | (sm_b & 0x7Fu);
            float w = __uint_as_float(bf16 << 16);

            const float *xk = s_x + (kbase + j) * B_SZ;
            #pragma unroll
            for (int b = 0; b < B_SZ; ++b) {
                acc[b] = fmaf(w, xk[b], acc[b]);
            }
        }
    }

    if (n_kt == 1) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) y[b * M_rows + row] = acc[b];
    } else {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) atomicAdd(&y[b * M_rows + row], acc[b]);
    }
}

/* ===============================================================================
 * 3. Fused 8-Bit (FP8 E4M3 or INT8) rANS32 (M=2048) + Dequant-LUT + Per-Channel Scale GEMV
 *    ZERO secondary raw stream! 100% of weights come from warp-coalesced rANS!
 * =============================================================================== */
template <int B_SZ>
__device__ __forceinline__ void fused_u8_rans11_gemv_impl(
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_offsets,
    const uint16_t * __restrict__ warp_stream,
    const uint32_t * __restrict__ g_lut,        /* [2048] rANS LUT */
    const float    * __restrict__ g_deq_lut,    /* [256] byte -> float (FP8 E4M3 or INT8) */
    const float    * __restrict__ row_scales,   /* [M_rows] per-channel scale */
    const float    * __restrict__ x,
    float          * __restrict__ y,
    int M_rows,
    int K_cols,
    int K_TILE
) {
    __shared__ uint32_t s_lut[2048];
    __shared__ float s_deq[256];
    extern __shared__ float s_x[];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    for (int i = tid; i < 2048; i += THREADS_PER_CTA) s_lut[i] = g_lut[i];
    for (int i = tid; i < 256; i += THREADS_PER_CTA) s_deq[i] = g_deq_lut[i];

    int kt = blockIdx.x;
    int n_kt = K_cols / K_TILE;
    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    int n_rb = M_rows >> 5;

    load_x_smem<B_SZ>(x, s_x, K_cols, kt * K_TILE, K_TILE, tid);
    __syncthreads();

    if (rb >= n_rb) return;

    int tile_id = rb * n_kt + kt;
    uint32_t s = init_states[(size_t)tile_id * 32 + lane];
    uint32_t ptr = tile_offsets[tile_id];
    const uint32_t lane_mask = (1u << lane) - 1u;

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    for (int k = 0; k < K_TILE; ++k) {
        uint32_t entry = s_lut[s & 2047u];
        uint32_t sym = entry >> 24;
        s = ((entry >> 12) & 0xFFFu) * (s >> 11) + (entry & 0xFFFu);

        bool need = (s < 65536u);
        unsigned mask = __ballot_sync(0xFFFFFFFFu, need);
        if (mask) {
            if (need) {
                int rank = __popc(mask & lane_mask);
                s = (s << 16) | (uint32_t)warp_stream[ptr + rank];
            }
            ptr += __popc(mask);
        }

        float w = s_deq[sym];
        const float *xk = s_x + k * B_SZ;
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            acc[b] = fmaf(w, xk[b], acc[b]);
        }
    }

    int row = rb * 32 + lane;
    float sc = row_scales[row];
    if (n_kt == 1) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) y[b * M_rows + row] = acc[b] * sc;
    } else {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) atomicAdd(&y[b * M_rows + row], acc[b] * sc);
    }
}

/* ===============================================================================
 * Exported extern "C" Entry Points for PTX / Driver API Loading on ANY GPU!
 * =============================================================================== */
extern "C" {

__global__ void fused_bf16_rans11_gemv_b1(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_offsets,
    const uint16_t *warp_stream, const uint32_t *g_lut, const float *x, float *y,
    int M_rows, int K_cols, int K_TILE
) { fused_bf16_rans11_gemv_impl<1>(sm_packed, init_states, tile_offsets, warp_stream, g_lut, x, y, M_rows, K_cols, K_TILE); }

__global__ void fused_bf16_rans11_gemv_b2(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_offsets,
    const uint16_t *warp_stream, const uint32_t *g_lut, const float *x, float *y,
    int M_rows, int K_cols, int K_TILE
) { fused_bf16_rans11_gemv_impl<2>(sm_packed, init_states, tile_offsets, warp_stream, g_lut, x, y, M_rows, K_cols, K_TILE); }

__global__ void fused_bf16_rans11_gemv_b4(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_offsets,
    const uint16_t *warp_stream, const uint32_t *g_lut, const float *x, float *y,
    int M_rows, int K_cols, int K_TILE
) { fused_bf16_rans11_gemv_impl<4>(sm_packed, init_states, tile_offsets, warp_stream, g_lut, x, y, M_rows, K_cols, K_TILE); }

__global__ void fused_bf16_rans11_gemv_b8(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_offsets,
    const uint16_t *warp_stream, const uint32_t *g_lut, const float *x, float *y,
    int M_rows, int K_cols, int K_TILE
) { fused_bf16_rans11_gemv_impl<8>(sm_packed, init_states, tile_offsets, warp_stream, g_lut, x, y, M_rows, K_cols, K_TILE); }

__global__ void fused_bf16_rans10_rowctx8_gemv_b1(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_offsets,
    const uint16_t *warp_stream, const uint32_t *g_luts, const uint8_t *row_ctx,
    const float *x, float *y, int M_rows, int K_cols, int K_TILE
) { fused_bf16_rans10_rowctx8_gemv_impl<1>(sm_packed, init_states, tile_offsets, warp_stream, g_luts, row_ctx, x, y, M_rows, K_cols, K_TILE); }

__global__ void fused_bf16_rans10_rowctx8_gemv_b4(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_offsets,
    const uint16_t *warp_stream, const uint32_t *g_luts, const uint8_t *row_ctx,
    const float *x, float *y, int M_rows, int K_cols, int K_TILE
) { fused_bf16_rans10_rowctx8_gemv_impl<4>(sm_packed, init_states, tile_offsets, warp_stream, g_luts, row_ctx, x, y, M_rows, K_cols, K_TILE); }

__global__ void fused_bf16_rans10_rowctx8_gemv_b8(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_offsets,
    const uint16_t *warp_stream, const uint32_t *g_luts, const uint8_t *row_ctx,
    const float *x, float *y, int M_rows, int K_cols, int K_TILE
) { fused_bf16_rans10_rowctx8_gemv_impl<8>(sm_packed, init_states, tile_offsets, warp_stream, g_luts, row_ctx, x, y, M_rows, K_cols, K_TILE); }

__global__ void fused_u8_rans11_gemv_b1(
    const uint32_t *init_states, const uint32_t *tile_offsets, const uint16_t *warp_stream,
    const uint32_t *g_lut, const float *g_deq_lut, const float *row_scales,
    const float *x, float *y, int M_rows, int K_cols, int K_TILE
) { fused_u8_rans11_gemv_impl<1>(init_states, tile_offsets, warp_stream, g_lut, g_deq_lut, row_scales, x, y, M_rows, K_cols, K_TILE); }

__global__ void fused_u8_rans11_gemv_b4(
    const uint32_t *init_states, const uint32_t *tile_offsets, const uint16_t *warp_stream,
    const uint32_t *g_lut, const float *g_deq_lut, const float *row_scales,
    const float *x, float *y, int M_rows, int K_cols, int K_TILE
) { fused_u8_rans11_gemv_impl<4>(init_states, tile_offsets, warp_stream, g_lut, g_deq_lut, row_scales, x, y, M_rows, K_cols, K_TILE); }

__global__ void fused_u8_rans11_gemv_b8(
    const uint32_t *init_states, const uint32_t *tile_offsets, const uint16_t *warp_stream,
    const uint32_t *g_lut, const float *g_deq_lut, const float *row_scales,
    const float *x, float *y, int M_rows, int K_cols, int K_TILE
) { fused_u8_rans11_gemv_impl<8>(init_states, tile_offsets, warp_stream, g_lut, g_deq_lut, row_scales, x, y, M_rows, K_cols, K_TILE); }

/* Bit-exact GPU weight reconstruction proof kernel (BF16 1-ctx M=2048) */
__global__ void gpu_bf16_rans11_decompress_verify(
    const uint32_t * __restrict__ sm_packed,
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_offsets,
    const uint16_t * __restrict__ warp_stream,
    const uint32_t * __restrict__ g_lut,
    uint16_t       * __restrict__ out_u16,
    int M_rows,
    int K_cols,
    int K_TILE
) {
    __shared__ uint32_t s_lut[2048];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    for (int i = tid; i < 2048; i += THREADS_PER_CTA) s_lut[i] = g_lut[i];
    __syncthreads();

    int kt = blockIdx.x;
    int n_kt = K_cols / K_TILE;
    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    if (rb >= (M_rows >> 5)) return;

    int tile_id = rb * n_kt + kt;
    uint32_t s = init_states[(size_t)tile_id * 32 + lane];
    uint32_t ptr = tile_offsets[tile_id];
    const uint32_t *sm_tile = sm_packed + (size_t)tile_id * (size_t)(K_TILE >> 2) * 32 + lane;
    const uint32_t lane_mask = (1u << lane) - 1u;
    int row = rb * 32 + lane;
    int col0 = kt * K_TILE;

    for (int k4 = 0; k4 < (K_TILE >> 2); ++k4) {
        uint32_t sm4 = sm_tile[(size_t)k4 * 32];
        int kbase = col0 + (k4 << 2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t entry = s_lut[s & 2047u];
            uint32_t exp_u = entry >> 24;
            s = ((entry >> 12) & 0xFFFu) * (s >> 11) + (entry & 0xFFFu);
            bool need = (s < 65536u);
            unsigned mask = __ballot_sync(0xFFFFFFFFu, need);
            if (mask) {
                if (need) {
                    int rank = __popc(mask & lane_mask);
                    s = (s << 16) | (uint32_t)warp_stream[ptr + rank];
                }
                ptr += __popc(mask);
            }
            uint32_t sm_b = (sm4 >> (j * 8)) & 0xFFu;
            uint16_t bf16 = (uint16_t)(((sm_b & 0x80u) << 8) | (exp_u << 7) | (sm_b & 0x7Fu));
            out_u16[(size_t)row * K_cols + kbase + j] = bf16;
        }
    }
}

} /* extern "C" */
