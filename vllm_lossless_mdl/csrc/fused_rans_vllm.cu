/*
 * vllm-lossless-mdl: Multi-Precision V4.1 Fused GPU Decompression + GEMV & Fast Decompress CUDA Kernels
 *
 * Includes:
 *   1. Native-BF16 V4.1 Fused rANS10 + GEMV (B in {1, 2, 3, 4, 8}):
 *        - B=1, 2: Direct L1-broadcast uint2 BF16 loads (0 extra SMEM -> max occupancy!)
 *        - B=3, 4, 8: Cooperative CTA SMEM pre-load & pre-conversion of x[B, K_TILE] -> float4
 *          (only 1.5-4.0 KB SMEM!) eliminating 8-16 redundant __bfloat1622float2 converts & strided __ldg
 *          per k4 iteration across all 4 warps!
 *   2. Native-FP8 (E4M3) V4.1 Fused rANS10 + GEMV (B in {1, 2, 4, 8}) + Fast Decompress:
 *        - 2-state ILP rANS10 with coalesced SMEM stream prefetch + 256-entry FP8->FP32 SMEM LUT
 *          + per-channel or per-tensor scale!
 *   3. Native-NVFP4 (4-bit packed nibbles + 16-ctx vertical nibble rANS10!) Fast GPU Decompress:
 *        - Exploits our Track 3 discovery (1.427x lossless ON TOP of 4-bit NVFP4 weights!):
 *          Each lane decodes its column vertically down the tile using ctx = prev_nibble in [0..15]
 *          (16 tiny 512-entry LUTs = 32 KB SMEM -> 100% warp-parallel, zero cross-lane sync!)
 *   4. Fused Epilogue (FP32 -> BF16 + optional bias + in-place zeroing of FP32 accumulator).
 */
#include <stdint.h>
#include <cuda_bf16.h>

#define WARPS_PER_CTA 4
#define THREADS_PER_CTA (WARPS_PER_CTA * 32)

__device__ __forceinline__ float fuse_bf16_to_f32(uint32_t sm_byte, uint32_t lut_entry) {
    uint32_t f32_bits = ((sm_byte & 0x80u) << 24) | (lut_entry & 0x7F800000u) | ((sm_byte & 0x7Fu) << 16);
    return __uint_as_float(f32_bits);
}

__device__ __forceinline__ void warp_load_stream_u32(
    const uint16_t * __restrict__ g_src,
    uint16_t       * __restrict__ s_dst,
    int n_u16,
    int lane
) {
    const uint32_t *g32 = (const uint32_t *)g_src;
    uint32_t *s32 = (uint32_t *)s_dst;
    int n32 = n_u16 >> 1;
    for (int i = lane; i < n32; i += 32) {
        s32[i] = __ldg(&g32[i]);
    }
    __syncwarp();
}

__device__ __forceinline__ float4 load_bf16x4_as_f32(const uint2 * __restrict__ x_u2, size_t idx) {
    uint2 raw = __ldg(&x_u2[idx]);
    __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162 *>(&raw.x);
    __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162 *>(&raw.y);
    float2 f0 = __bfloat1622float2(h0);
    float2 f1 = __bfloat1622float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

extern __shared__ uint8_t s_dyn_raw[];

/* ===============================================================================
 * 1A. BF16 V4.1 Fused rANS10 + GEMV (Direct L1 x load for B = 1, 2)
 * =============================================================================== */
template <int B_SZ>
__device__ __forceinline__ void fused_bf16_direct_v4_impl(
    const uint32_t * __restrict__ sm_packed,
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_bases,
    const uint16_t * __restrict__ lane_rel_off,
    const uint16_t * __restrict__ stream,
    const uint32_t * __restrict__ g_lut,
    const uint2    * __restrict__ x_bf16x4,
    float          * __restrict__ y_f32,
    int M_rows,
    int K_cols,
    int K_TILE,
    int max_tile_u16
) {
    __shared__ uint32_t s_lut[1024];
    uint16_t *s_stream_dyn = reinterpret_cast<uint16_t *>(s_dyn_raw);

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    #pragma unroll
    for (int i = tid; i < 1024; i += THREADS_PER_CTA) s_lut[i] = g_lut[i];
    __syncthreads();

    int kt = blockIdx.x;
    int n_kt = K_cols / K_TILE;
    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    if (rb >= (M_rows >> 5)) return;

    int tile_id = rb * n_kt + kt;
    uint32_t t_base = tile_bases[tile_id];
    int n_u16 = (int)(tile_bases[tile_id + 1] - t_base);

    uint16_t *s_wstream = s_stream_dyn + warp_id * max_tile_u16;
    warp_load_stream_u32(stream + t_base, s_wstream, n_u16, lane);

    const uint32_t *st_base = init_states + (size_t)tile_id * 64 + lane;
    uint32_t s0 = st_base[0], s1 = st_base[32];
    const uint16_t *p = s_wstream + lane_rel_off[(size_t)tile_id * 32 + lane];
    int n_k4 = K_TILE >> 2;
    const uint32_t *sm_tile = sm_packed + (size_t)tile_id * (size_t)n_k4 * 32 + lane;
    size_t k4_stride = (size_t)(K_cols >> 2);
    size_t k4_base = (size_t)((kt * K_TILE) >> 2);

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    for (int k4 = 0; k4 < n_k4; ++k4) {
        uint32_t sm4 = __ldg(&sm_tile[(size_t)k4 * 32]);

        uint32_t e0 = s_lut[s0 & 1023u];
        uint32_t e1 = s_lut[s1 & 1023u];
        s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
        s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);
        float w0 = fuse_bf16_to_f32(sm4 & 0xFFu, e0);
        float w1 = fuse_bf16_to_f32((sm4 >> 8) & 0xFFu, e1);

        uint32_t e2 = s_lut[s0 & 1023u];
        uint32_t e3 = s_lut[s1 & 1023u];
        s0 = ((e2 >> 10) & 0x7FFu) * (s0 >> 10) + (e2 & 0x3FFu);
        s1 = ((e3 >> 10) & 0x7FFu) * (s1 >> 10) + (e3 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);
        float w2 = fuse_bf16_to_f32((sm4 >> 16) & 0xFFu, e2);
        float w3 = fuse_bf16_to_f32(sm4 >> 24, e3);

        size_t x_idx = k4_base + (size_t)k4;
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            float4 xv = load_bf16x4_as_f32(x_bf16x4, (size_t)b * k4_stride + x_idx);
            acc[b] = fmaf(w0, xv.x, acc[b]);
            acc[b] = fmaf(w1, xv.y, acc[b]);
            acc[b] = fmaf(w2, xv.z, acc[b]);
            acc[b] = fmaf(w3, xv.w, acc[b]);
        }
    }

    int row = rb * 32 + lane;
    if (n_kt == 1) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) y_f32[(size_t)b * M_rows + row] = acc[b];
    } else {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) atomicAdd(&y_f32[(size_t)b * M_rows + row], acc[b]);
    }
}

/* ===============================================================================
 * 1B. BF16 V4.1 SMEM-Preconverted-X Fused rANS10 + GEMV (Optimized for B = 3, 4, 8!)
 *     Cooperatively loads & converts x[B_SZ, K_TILE] -> s_x[K_TILE/4, B_SZ] (float4) ONCE per CTA!
 *     For K_TILE=128: B=4 uses only 2.0 KB SMEM, B=8 uses only 4.0 KB SMEM!
 *     Eliminates 100% of inner-loop __bfloat1622float2 converts & strided L1 loads!
 * =============================================================================== */
template <int B_SZ>
__device__ __forceinline__ void fused_bf16_smemx_v4_impl(
    const uint32_t * __restrict__ sm_packed,
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_bases,
    const uint16_t * __restrict__ lane_rel_off,
    const uint16_t * __restrict__ stream,
    const uint32_t * __restrict__ g_lut,
    const uint2    * __restrict__ x_bf16x4,
    float          * __restrict__ y_f32,
    int M_rows,
    int K_cols,
    int K_TILE,
    int max_tile_u16
) {
    __shared__ uint32_t s_lut[1024];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kt = blockIdx.x;
    int n_kt = K_cols / K_TILE;
    int n_k4 = K_TILE >> 2;

    /* Layout dynamic SMEM: [float4 s_x[n_k4 * B_SZ]] followed by [uint16 s_stream[4 * max_tile_u16]] */
    float4 *s_x4 = reinterpret_cast<float4 *>(s_dyn_raw);
    uint16_t *s_stream_dyn = reinterpret_cast<uint16_t *>(s_x4 + n_k4 * B_SZ);

    #pragma unroll
    for (int i = tid; i < 1024; i += THREADS_PER_CTA) s_lut[i] = g_lut[i];

    /* Cooperatively load & convert ALL B_SZ * n_k4 float4 activations ONCE per CTA! */
    size_t k4_stride = (size_t)(K_cols >> 2);
    size_t k4_base = (size_t)((kt * K_TILE) >> 2);
    int total_x4 = B_SZ * n_k4;
    for (int idx = tid; idx < total_x4; idx += THREADS_PER_CTA) {
        int b = idx / n_k4;
        int k4 = idx % n_k4;
        s_x4[k4 * B_SZ + b] = load_bf16x4_as_f32(x_bf16x4, (size_t)b * k4_stride + k4_base + (size_t)k4);
    }
    __syncthreads();

    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    if (rb >= (M_rows >> 5)) return;

    int tile_id = rb * n_kt + kt;
    uint32_t t_base = tile_bases[tile_id];
    int n_u16 = (int)(tile_bases[tile_id + 1] - t_base);

    uint16_t *s_wstream = s_stream_dyn + warp_id * max_tile_u16;
    warp_load_stream_u32(stream + t_base, s_wstream, n_u16, lane);

    const uint32_t *st_base = init_states + (size_t)tile_id * 64 + lane;
    uint32_t s0 = st_base[0], s1 = st_base[32];
    const uint16_t *p = s_wstream + lane_rel_off[(size_t)tile_id * 32 + lane];
    const uint32_t *sm_tile = sm_packed + (size_t)tile_id * (size_t)n_k4 * 32 + lane;

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    for (int k4 = 0; k4 < n_k4; ++k4) {
        uint32_t sm4 = __ldg(&sm_tile[(size_t)k4 * 32]);

        uint32_t e0 = s_lut[s0 & 1023u];
        uint32_t e1 = s_lut[s1 & 1023u];
        s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
        s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);
        float w0 = fuse_bf16_to_f32(sm4 & 0xFFu, e0);
        float w1 = fuse_bf16_to_f32((sm4 >> 8) & 0xFFu, e1);

        uint32_t e2 = s_lut[s0 & 1023u];
        uint32_t e3 = s_lut[s1 & 1023u];
        s0 = ((e2 >> 10) & 0x7FFu) * (s0 >> 10) + (e2 & 0x3FFu);
        s1 = ((e3 >> 10) & 0x7FFu) * (s1 >> 10) + (e3 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);
        float w2 = fuse_bf16_to_f32((sm4 >> 16) & 0xFFu, e2);
        float w3 = fuse_bf16_to_f32(sm4 >> 24, e3);

        const float4 *xk = s_x4 + k4 * B_SZ;
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            float4 xv = xk[b]; /* 1-cycle SMEM broadcast, ZERO BF16->FP32 converts! */
            acc[b] = fmaf(w0, xv.x, acc[b]);
            acc[b] = fmaf(w1, xv.y, acc[b]);
            acc[b] = fmaf(w2, xv.z, acc[b]);
            acc[b] = fmaf(w3, xv.w, acc[b]);
        }
    }

    int row = rb * 32 + lane;
    if (n_kt == 1) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) y_f32[(size_t)b * M_rows + row] = acc[b];
    } else {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) atomicAdd(&y_f32[(size_t)b * M_rows + row], acc[b]);
    }
}

/* ===============================================================================
 * 2. Native-FP8 (E4M3) / INT8 V4.1 Fused rANS10 + GEMV (B in {1, 2, 4, 8})
 *    + Fast Coalesced GPU Decompress!
 * =============================================================================== */
template <int B_SZ>
__device__ __forceinline__ void fused_u8_v4_gemv_impl(
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_bases,
    const uint16_t * __restrict__ lane_rel_off,
    const uint16_t * __restrict__ stream,
    const uint32_t * __restrict__ g_lut,      /* [1024] (sym<<24)|(freq<<10)|off */
    const float    * __restrict__ g_deq_lut,  /* [256] FP8-E4M3 or INT8 -> FP32 */
    const float    * __restrict__ row_scales, /* [M_rows] or single-element [1] if per_tensor!=0 */
    const uint2    * __restrict__ x_bf16x4,
    float          * __restrict__ y_f32,
    int M_rows,
    int K_cols,
    int K_TILE,
    int max_tile_u16,
    int per_tensor_scale
) {
    __shared__ uint32_t s_lut[1024];
    __shared__ float s_deq[256];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kt = blockIdx.x;
    int n_kt = K_cols / K_TILE;
    int n_k4 = K_TILE >> 2;

    float4 *s_x4 = reinterpret_cast<float4 *>(s_dyn_raw);
    uint16_t *s_stream_dyn = reinterpret_cast<uint16_t *>(s_x4 + n_k4 * B_SZ);

    #pragma unroll
    for (int i = tid; i < 1024; i += THREADS_PER_CTA) s_lut[i] = g_lut[i];
    #pragma unroll
    for (int i = tid; i < 256; i += THREADS_PER_CTA) s_deq[i] = g_deq_lut[i];

    size_t k4_stride = (size_t)(K_cols >> 2);
    size_t k4_base = (size_t)((kt * K_TILE) >> 2);
    int total_x4 = B_SZ * n_k4;
    for (int idx = tid; idx < total_x4; idx += THREADS_PER_CTA) {
        int b = idx / n_k4;
        int k4 = idx % n_k4;
        s_x4[k4 * B_SZ + b] = load_bf16x4_as_f32(x_bf16x4, (size_t)b * k4_stride + k4_base + (size_t)k4);
    }
    __syncthreads();

    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    if (rb >= (M_rows >> 5)) return;

    int tile_id = rb * n_kt + kt;
    uint32_t t_base = tile_bases[tile_id];
    int n_u16 = (int)(tile_bases[tile_id + 1] - t_base);

    uint16_t *s_wstream = s_stream_dyn + warp_id * max_tile_u16;
    warp_load_stream_u32(stream + t_base, s_wstream, n_u16, lane);

    const uint32_t *st_base = init_states + (size_t)tile_id * 64 + lane;
    uint32_t s0 = st_base[0], s1 = st_base[32];
    const uint16_t *p = s_wstream + lane_rel_off[(size_t)tile_id * 32 + lane];

    float acc[B_SZ];
    #pragma unroll
    for (int b = 0; b < B_SZ; ++b) acc[b] = 0.0f;

    for (int k4 = 0; k4 < n_k4; ++k4) {
        uint32_t e0 = s_lut[s0 & 1023u];
        uint32_t e1 = s_lut[s1 & 1023u];
        s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
        s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);
        float w0 = s_deq[e0 >> 24];
        float w1 = s_deq[e1 >> 24];

        uint32_t e2 = s_lut[s0 & 1023u];
        uint32_t e3 = s_lut[s1 & 1023u];
        s0 = ((e2 >> 10) & 0x7FFu) * (s0 >> 10) + (e2 & 0x3FFu);
        s1 = ((e3 >> 10) & 0x7FFu) * (s1 >> 10) + (e3 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);
        float w2 = s_deq[e2 >> 24];
        float w3 = s_deq[e3 >> 24];

        const float4 *xk = s_x4 + k4 * B_SZ;
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) {
            float4 xv = xk[b];
            acc[b] = fmaf(w0, xv.x, acc[b]);
            acc[b] = fmaf(w1, xv.y, acc[b]);
            acc[b] = fmaf(w2, xv.z, acc[b]);
            acc[b] = fmaf(w3, xv.w, acc[b]);
        }
    }

    int row = rb * 32 + lane;
    float sc = per_tensor_scale ? row_scales[0] : row_scales[row];
    if (n_kt == 1) {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) y_f32[(size_t)b * M_rows + row] = acc[b] * sc;
    } else {
        #pragma unroll
        for (int b = 0; b < B_SZ; ++b) atomicAdd(&y_f32[(size_t)b * M_rows + row], acc[b] * sc);
    }
}

/* ===============================================================================
 * 3. Native-NVFP4 (16-Context Vertical-Nibble rANS9, M=512 -> 32 KB SMEM LUTs!)
 *    Achieves ~1.43x BIT-EXACT lossless compression ON TOP OF 4-bit NVIDIA NVFP4 weights!
 *    Each tile is R_TILE rows x 32 nibble-columns (= 16 packed uint8 bytes wide!).
 *    Each warp thread (lane 0..31) owns ONE nibble-column and scans vertically r = 0..R_TILE-1
 *    using ctx = prev_nibble in [0..15] -> 100% warp-parallel, ZERO cross-lane sync!
 * =============================================================================== */
extern "C" __global__ __launch_bounds__(128, 2) void gpu_nvfp4_vert16_decompress(
    const uint32_t * __restrict__ init_states,  /* [n_tiles, 32] */
    const uint32_t * __restrict__ tile_bases,   /* [n_tiles + 1] */
    const uint16_t * __restrict__ lane_rel_off, /* [n_tiles, 32] */
    const uint16_t * __restrict__ stream,
    const uint32_t * __restrict__ g_luts16,     /* [16 * 512] packed (nib<<24)|(freq<<9)|off */
    uint8_t        * __restrict__ out_packed,   /* [M_rows, K_bytes] (K_bytes = K_nibs / 2) */
    int M_rows,
    int K_bytes,
    int R_TILE,
    int max_tile_u16
) {
    __shared__ uint32_t s_luts[16 * 512]; /* 32 KB SMEM */
    uint16_t *s_stream_dyn = reinterpret_cast<uint16_t *>(s_dyn_raw);

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    for (int i = tid; i < 16 * 512; i += THREADS_PER_CTA) s_luts[i] = g_luts16[i];
    __syncthreads();

    /* Grid: (n_cb = K_bytes / 16, (n_rt + 3) / 4, 1) -> each warp outputs R_TILE rows x 16 bytes (32 nibbles)! */
    int cb = blockIdx.x;
    int n_cb = K_bytes >> 4;
    int rt = blockIdx.y * WARPS_PER_CTA + warp_id;
    int n_rt = M_rows / R_TILE;
    if (rt >= n_rt) return;

    int tile_id = rt * n_cb + cb;
    uint32_t t_base = tile_bases[tile_id];
    int n_u16 = (int)(tile_bases[tile_id + 1] - t_base);

    uint16_t *s_wstream = s_stream_dyn + warp_id * max_tile_u16;
    warp_load_stream_u32(stream + t_base, s_wstream, n_u16, lane);

    uint32_t s = init_states[(size_t)tile_id * 32 + lane];
    const uint16_t *p = s_wstream + lane_rel_off[(size_t)tile_id * 32 + lane];
    uint32_t ctx = 0u; /* Row 0 starts with prev_nibble = 0 */

    int row0 = rt * R_TILE;
    int byte_col = cb * 16 + (lane >> 1);
    int is_hi = lane & 1;

    for (int r = 0; r < R_TILE; ++r) {
        uint32_t entry = s_luts[(ctx << 9) | (s & 511u)];
        uint32_t nib = entry >> 24;
        s = ((entry >> 9) & 0x3FFu) * (s >> 9) + (entry & 0x1FFu);
        if (s < 65536u) s = (s << 16) | (uint32_t)(*p++);
        ctx = nib;

        /* Pair adjacent even/odd lanes (nib0, nib1) via __shfl_xor_sync -> 1 packed uint8 byte! */
        uint32_t partner = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
        if (!is_hi) {
            out_packed[(size_t)(row0 + r) * K_bytes + byte_col] = (uint8_t)((nib & 0xFu) | ((partner & 0xFu) << 4));
        }
    }
}

/* ===============================================================================
 * 4. Epilogue & Fast Decompress Kernels (BF16 & U8)
 * =============================================================================== */
extern "C" {

__global__ void epilogue_f32_to_bf16_bias_zero(
    float               * __restrict__ y_f32,
    __nv_bfloat16       * __restrict__ y_bf16,
    const __nv_bfloat16 * __restrict__ bias,
    int B,
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * M;
    if (idx >= total) return;
    float v = y_f32[idx];
    y_f32[idx] = 0.0f;
    if (bias != nullptr) {
        int col = idx % M;
        v += __bfloat162float(bias[col]);
    }
    y_bf16[idx] = __float2bfloat16(v);
}

__global__ __launch_bounds__(128, 6) void gpu_bf16_v4_decompress_fast(
    const uint32_t * __restrict__ sm_packed,
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_bases,
    const uint16_t * __restrict__ lane_rel_off,
    const uint16_t * __restrict__ stream,
    const uint32_t * __restrict__ g_lut,
    uint2          * __restrict__ out_bf16x4,
    int M_rows,
    int K_cols,
    int K_TILE,
    int max_tile_u16
) {
    __shared__ uint32_t s_lut[1024];
    uint16_t *s_stream_dyn = reinterpret_cast<uint16_t *>(s_dyn_raw);
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int i = tid; i < 1024; i += THREADS_PER_CTA) s_lut[i] = g_lut[i];
    __syncthreads();

    int kt = blockIdx.x, n_kt = K_cols / K_TILE;
    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    if (rb >= (M_rows >> 5)) return;

    int tile_id = rb * n_kt + kt;
    uint32_t t_base = tile_bases[tile_id];
    int n_u16 = (int)(tile_bases[tile_id + 1] - t_base);
    uint16_t *s_wstream = s_stream_dyn + warp_id * max_tile_u16;
    warp_load_stream_u32(stream + t_base, s_wstream, n_u16, lane);

    const uint32_t *st_base = init_states + (size_t)tile_id * 64 + lane;
    uint32_t s0 = st_base[0], s1 = st_base[32];
    const uint16_t *p = s_wstream + lane_rel_off[(size_t)tile_id * 32 + lane];
    int n_k4 = K_TILE >> 2;
    const uint32_t *sm_tile = sm_packed + (size_t)tile_id * (size_t)n_k4 * 32 + lane;
    int row = rb * 32 + lane;
    size_t row_k4_off = (size_t)row * (size_t)(K_cols >> 2) + (size_t)((kt * K_TILE) >> 2);

    for (int k4 = 0; k4 < n_k4; ++k4) {
        uint32_t sm4 = __ldg(&sm_tile[(size_t)k4 * 32]);
        uint32_t e0 = s_lut[s0 & 1023u], e1 = s_lut[s1 & 1023u];
        s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
        s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);

        uint32_t e2 = s_lut[s0 & 1023u], e3 = s_lut[s1 & 1023u];
        s0 = ((e2 >> 10) & 0x7FFu) * (s0 >> 10) + (e2 & 0x3FFu);
        s1 = ((e3 >> 10) & 0x7FFu) * (s1 >> 10) + (e3 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);

        uint32_t sm0 = sm4 & 0xFFu, sm1 = (sm4 >> 8) & 0xFFu, sm2 = (sm4 >> 16) & 0xFFu, sm3 = sm4 >> 24;
        uint32_t h0 = ((sm0 & 0x80u) << 8) | (((e0 >> 23) & 0xFFu) << 7) | (sm0 & 0x7Fu);
        uint32_t h1 = ((sm1 & 0x80u) << 8) | (((e1 >> 23) & 0xFFu) << 7) | (sm1 & 0x7Fu);
        uint32_t h2 = ((sm2 & 0x80u) << 8) | (((e2 >> 23) & 0xFFu) << 7) | (sm2 & 0x7Fu);
        uint32_t h3 = ((sm3 & 0x80u) << 8) | (((e3 >> 23) & 0xFFu) << 7) | (sm3 & 0x7Fu);
        out_bf16x4[row_k4_off + (size_t)k4] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
    }
}

__global__ __launch_bounds__(128, 4) void gpu_u8_v4_decompress_fast(
    const uint32_t * __restrict__ init_states,
    const uint32_t * __restrict__ tile_bases,
    const uint16_t * __restrict__ lane_rel_off,
    const uint16_t * __restrict__ stream,
    const uint32_t * __restrict__ g_lut,
    uint32_t       * __restrict__ out_u8x4, /* [M_rows, K_cols/4] row-major! */
    int M_rows,
    int K_cols,
    int K_TILE,
    int max_tile_u16
) {
    __shared__ uint32_t s_lut[1024];
    uint16_t *s_stream_dyn = reinterpret_cast<uint16_t *>(s_dyn_raw);
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int i = tid; i < 1024; i += THREADS_PER_CTA) s_lut[i] = g_lut[i];
    __syncthreads();

    int kt = blockIdx.x, n_kt = K_cols / K_TILE;
    int rb = blockIdx.y * WARPS_PER_CTA + warp_id;
    if (rb >= (M_rows >> 5)) return;

    int tile_id = rb * n_kt + kt;
    uint32_t t_base = tile_bases[tile_id];
    int n_u16 = (int)(tile_bases[tile_id + 1] - t_base);
    uint16_t *s_wstream = s_stream_dyn + warp_id * max_tile_u16;
    warp_load_stream_u32(stream + t_base, s_wstream, n_u16, lane);

    const uint32_t *st_base = init_states + (size_t)tile_id * 64 + lane;
    uint32_t s0 = st_base[0], s1 = st_base[32];
    const uint16_t *p = s_wstream + lane_rel_off[(size_t)tile_id * 32 + lane];
    int n_k4 = K_TILE >> 2;
    int row = rb * 32 + lane;
    size_t row_k4_off = (size_t)row * (size_t)(K_cols >> 2) + (size_t)((kt * K_TILE) >> 2);

    for (int k4 = 0; k4 < n_k4; ++k4) {
        uint32_t e0 = s_lut[s0 & 1023u], e1 = s_lut[s1 & 1023u];
        s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
        s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);

        uint32_t e2 = s_lut[s0 & 1023u], e3 = s_lut[s1 & 1023u];
        s0 = ((e2 >> 10) & 0x7FFu) * (s0 >> 10) + (e2 & 0x3FFu);
        s1 = ((e3 >> 10) & 0x7FFu) * (s1 >> 10) + (e3 & 0x3FFu);
        if (s0 < 65536u) s0 = (s0 << 16) | (uint32_t)(*p++);
        if (s1 < 65536u) s1 = (s1 << 16) | (uint32_t)(*p++);

        out_u8x4[row_k4_off + (size_t)k4] =
            (e0 >> 24) | ((e1 >> 24) << 8) | ((e2 >> 24) << 16) | ((e3 >> 24) << 24);
    }
}

/* BF16 Entry Points */
__global__ __launch_bounds__(128, 6) void fused_bf16_io_v4_b1(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_bases,
    const uint16_t *lane_rel_off, const uint16_t *stream, const uint32_t *g_lut,
    const uint2 *x_bf16x4, float *y_f32, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_bf16_direct_v4_impl<1>(sm_packed, init_states, tile_bases, lane_rel_off, stream, g_lut, x_bf16x4, y_f32, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ __launch_bounds__(128, 6) void fused_bf16_io_v4_b2(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_bases,
    const uint16_t *lane_rel_off, const uint16_t *stream, const uint32_t *g_lut,
    const uint2 *x_bf16x4, float *y_f32, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_bf16_direct_v4_impl<2>(sm_packed, init_states, tile_bases, lane_rel_off, stream, g_lut, x_bf16x4, y_f32, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ __launch_bounds__(128, 6) void fused_bf16_io_v4_b3(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_bases,
    const uint16_t *lane_rel_off, const uint16_t *stream, const uint32_t *g_lut,
    const uint2 *x_bf16x4, float *y_f32, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_bf16_smemx_v4_impl<3>(sm_packed, init_states, tile_bases, lane_rel_off, stream, g_lut, x_bf16x4, y_f32, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ __launch_bounds__(128, 6) void fused_bf16_io_v4_b4(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_bases,
    const uint16_t *lane_rel_off, const uint16_t *stream, const uint32_t *g_lut,
    const uint2 *x_bf16x4, float *y_f32, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_bf16_smemx_v4_impl<4>(sm_packed, init_states, tile_bases, lane_rel_off, stream, g_lut, x_bf16x4, y_f32, M_rows, K_cols, K_TILE, max_tile_u16); }

__global__ __launch_bounds__(128, 4) void fused_bf16_io_v4_b8(
    const uint32_t *sm_packed, const uint32_t *init_states, const uint32_t *tile_bases,
    const uint16_t *lane_rel_off, const uint16_t *stream, const uint32_t *g_lut,
    const uint2 *x_bf16x4, float *y_f32, int M_rows, int K_cols, int K_TILE, int max_tile_u16
) { fused_bf16_smemx_v4_impl<8>(sm_packed, init_states, tile_bases, lane_rel_off, stream, g_lut, x_bf16x4, y_f32, M_rows, K_cols, K_TILE, max_tile_u16); }

/* FP8-E4M3 / INT8 Entry Points */
__global__ __launch_bounds__(128, 4) void fused_u8_io_v4_b1(
    const uint32_t *init_states, const uint32_t *tile_bases, const uint16_t *lane_rel_off,
    const uint16_t *stream, const uint32_t *g_lut, const float *g_deq_lut, const float *row_scales,
    const uint2 *x_bf16x4, float *y_f32, int M_rows, int K_cols, int K_TILE, int max_tile_u16, int per_tensor_scale
) { fused_u8_v4_gemv_impl<1>(init_states, tile_bases, lane_rel_off, stream, g_lut, g_deq_lut, row_scales, x_bf16x4, y_f32, M_rows, K_cols, K_TILE, max_tile_u16, per_tensor_scale); }

__global__ __launch_bounds__(128, 4) void fused_u8_io_v4_b2(
    const uint32_t *init_states, const uint32_t *tile_bases, const uint16_t *lane_rel_off,
    const uint16_t *stream, const uint32_t *g_lut, const float *g_deq_lut, const float *row_scales,
    const uint2 *x_bf16x4, float *y_f32, int M_rows, int K_cols, int K_TILE, int max_tile_u16, int per_tensor_scale
) { fused_u8_v4_gemv_impl<2>(init_states, tile_bases, lane_rel_off, stream, g_lut, g_deq_lut, row_scales, x_bf16x4, y_f32, M_rows, K_cols, K_TILE, max_tile_u16, per_tensor_scale); }

__global__ __launch_bounds__(128, 4) void fused_u8_io_v4_b4(
    const uint32_t *init_states, const uint32_t *tile_bases, const uint16_t *lane_rel_off,
    const uint16_t *stream, const uint32_t *g_lut, const float *g_deq_lut, const float *row_scales,
    const uint2 *x_bf16x4, float *y_f32, int M_rows, int K_cols, int K_TILE, int max_tile_u16, int per_tensor_scale
) { fused_u8_v4_gemv_impl<4>(init_states, tile_bases, lane_rel_off, stream, g_lut, g_deq_lut, row_scales, x_bf16x4, y_f32, M_rows, K_cols, K_TILE, max_tile_u16, per_tensor_scale); }

__global__ __launch_bounds__(128, 4) void fused_u8_io_v4_b8(
    const uint32_t *init_states, const uint32_t *tile_bases, const uint16_t *lane_rel_off,
    const uint16_t *stream, const uint32_t *g_lut, const float *g_deq_lut, const float *row_scales,
    const uint2 *x_bf16x4, float *y_f32, int M_rows, int K_cols, int K_TILE, int max_tile_u16, int per_tensor_scale
) { fused_u8_v4_gemv_impl<8>(init_states, tile_bases, lane_rel_off, stream, g_lut, g_deq_lut, row_scales, x_bf16x4, y_f32, M_rows, K_cols, K_TILE, max_tile_u16, per_tensor_scale); }

} /* extern "C" */
