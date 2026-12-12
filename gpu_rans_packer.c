/*
 * Fast OpenMP-Parallel C Packer for Warp-Coalesced 32-Lane 16-bit-Renorm rANS GPU Kernels
 * Matches fused_rans_gemv.cu (__ballot_sync + __popc coalesced warp stream) BIT-FOR-BIT!
 *
 * Tile geometry:
 *   Matrix W[M_rows, K_cols] (M_rows % 32 == 0, K_cols % K_TILE == 0, K_TILE % 4 == 0)
 *   n_row_blocks = M_rows / 32, n_k_tiles = K_cols / K_TILE
 *   tile_id = rb * n_k_tiles + kt
 *   In each tile (32 rows x K_TILE cols):
 *     - lane in 0..31 corresponds to row m = rb * 32 + lane
 *     - step in 0..K_TILE-1 corresponds to col k = kt * K_TILE + step
 *     - For BF16:
 *         * sm_packed[tile_id, step/4, lane] packs 4 bytes of sign+mantissa:
 *             sm_byte(lane, step) = ((u16 >> 8) & 0x80) | (u16 & 0x7F)
 *             sm_u32 = sm[0] | (sm[1]<<8) | (sm[2]<<16) | (sm[3]<<24)
 *         * warp_stream (uint16[]) holds __ballot_sync-ordered refills for all 32 lanes!
 *         * init_states[tile_id * 32 + lane] holds initial uint32 rANS state for lane
 *         * tile_stream_offsets[tile_id] holds uint32 base offset into warp_stream (in uint16 units)
 *     - Supports BOTH single-table (n_ctx=1, prob_bits=11, M=2048) AND row-bucket context
 *       (n_ctx=8, prob_bits=10, M=1024, row_ctx[m] in 0..7)!
 *
 * Build: gcc -O3 -march=native -fopenmp -shared -fPIC gpu_rans_packer.c -o libgpu_rans_packer.so -lm
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

static void build_packed_lut_u32(
    const uint16_t *freq,
    const uint16_t *cum,
    int M,
    uint32_t *lut_u32
) {
    for (int s = 0; s < 256; ++s) {
        uint32_t c = cum[s];
        uint32_t f = freq[s];
        for (uint32_t j = 0; j < f; ++j) {
            if (c + j < (uint32_t)M) {
                lut_u32[c + j] = ((uint32_t)s << 24) | (f << 12) | j;
            }
        }
    }
}

void build_all_packed_luts_u32(
    const uint16_t *freq_tables, /* [n_ctx, 256] */
    const uint16_t *cum_tables,  /* [n_ctx, 256] */
    int n_ctx,
    int prob_bits,
    uint32_t *out_luts           /* [n_ctx, 1 << prob_bits] */
) {
    int M = 1 << prob_bits;
    for (int c = 0; c < n_ctx; ++c) {
        build_packed_lut_u32(
            freq_tables + (size_t)c * 256,
            cum_tables  + (size_t)c * 256,
            M,
            out_luts    + (size_t)c * M
        );
    }
}

/* Pack BF16 matrix [M_rows, K_cols] (uint16) into:
 *   - sm_packed: uint32 [n_tiles, K_TILE/4, 32]
 *   - init_states: uint32 [n_tiles, 32]
 *   - tile_stream_offsets: uint32 [n_tiles + 1] (in uint16 units; last element = total uint16 words!)
 *   - warp_stream: uint16 [cap_u16]
 * Returns total uint16 words written, or <0 on error/verify failure.
 */
int64_t pack_bf16_warp_coalesced_rans(
    const uint16_t *w_u16,         /* [M_rows, K_cols] row-major */
    int M_rows,
    int K_cols,
    int K_TILE,
    int prob_bits,                 /* 11 (1-ctx) or 10 (8-ctx) */
    int n_ctx,
    const uint8_t  *row_ctx,       /* [M_rows] in 0..n_ctx-1 (NULL => all 0) */
    const uint16_t *freq_tables,   /* [n_ctx, 256] */
    const uint16_t *cum_tables,    /* [n_ctx, 256] */
    uint32_t *out_sm_packed,       /* [n_tiles * (K_TILE/4) * 32] */
    uint32_t *out_init_states,     /* [n_tiles * 32] */
    uint32_t *out_tile_offsets,    /* [n_tiles + 1] */
    uint16_t *out_warp_stream,     /* [cap_u16] */
    int64_t   cap_u16,
    int       verify
) {
    if ((M_rows % 32) != 0 || (K_cols % K_TILE) != 0 || (K_TILE % 4) != 0) return -1;
    const int n_rb = M_rows / 32;
    const int n_kt = K_cols / K_TILE;
    const int n_tiles = n_rb * n_kt;
    const uint32_t M = 1u << prob_bits;
    const uint32_t RANS_L = 1u << 16;

    /* Per-tile temporary buffers so we can encode all tiles in parallel with OpenMP! */
    uint16_t **tile_bufs = (uint16_t **)calloc((size_t)n_tiles, sizeof(uint16_t *));
    int32_t  *tile_lens  = (int32_t *)calloc((size_t)n_tiles, sizeof(int32_t));
    int err = 0;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int tid = 0; tid < n_tiles; ++tid) {
        if (err) continue;
        int rb = tid / n_kt;
        int kt = tid % n_kt;
        int row0 = rb * 32;
        int col0 = kt * K_TILE;

        /* 1. Pack sm_packed[tid, k4, lane] (100% coalesced uint32 per lane!) */
        uint32_t *sm_dst = out_sm_packed + (size_t)tid * (size_t)(K_TILE / 4) * 32;
        for (int k4 = 0; k4 < K_TILE / 4; ++k4) {
            int cbase = col0 + k4 * 4;
            for (int lane = 0; lane < 32; ++lane) {
                const uint16_t *row_p = w_u16 + (size_t)(row0 + lane) * K_cols + cbase;
                uint32_t b0 = ((row_p[0] >> 8) & 0x80u) | (row_p[0] & 0x7Fu);
                uint32_t b1 = ((row_p[1] >> 8) & 0x80u) | (row_p[1] & 0x7Fu);
                uint32_t b2 = ((row_p[2] >> 8) & 0x80u) | (row_p[2] & 0x7Fu);
                uint32_t b3 = ((row_p[3] >> 8) & 0x80u) | (row_p[3] & 0x7Fu);
                sm_dst[(size_t)k4 * 32 + lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }

        /* 2. Encode 32 lanes in STRICT REVERSE (step = K_TILE-1..0, lane = 31..0) into single warp stack! */
        size_t max_words = (size_t)K_TILE * 32 + 64;
        uint16_t *rev = (uint16_t *)malloc(max_words * sizeof(uint16_t));
        if (!rev) { err = -2; continue; }

        uint32_t state[32];
        int lctx[32];
        for (int lane = 0; lane < 32; ++lane) {
            state[lane] = RANS_L;
            lctx[lane] = row_ctx ? (int)row_ctx[row0 + lane] : 0;
        }
        int32_t n_emit = 0;

        for (int step = K_TILE - 1; step >= 0; --step) {
            int col = col0 + step;
            for (int lane = 31; lane >= 0; --lane) {
                uint16_t u = w_u16[(size_t)(row0 + lane) * K_cols + col];
                uint8_t exp_sym = (uint8_t)((u >> 7) & 0xFFu);
                int cid = lctx[lane];
                uint32_t f = freq_tables[(size_t)cid * 256 + exp_sym];
                uint32_t c = cum_tables[(size_t)cid * 256 + exp_sym];
                if (f == 0) { err = -3; break; }
                uint32_t s = state[lane];
                uint64_t x_max = ((uint64_t)(RANS_L >> prob_bits) << 16) * (uint64_t)f;
                if ((uint64_t)s >= x_max) {
                    rev[n_emit++] = (uint16_t)(s & 0xFFFFu);
                    s >>= 16;
                }
                state[lane] = ((s / f) << prob_bits) + (s % f) + c;
            }
            if (err) break;
        }

        for (int lane = 0; lane < 32; ++lane) {
            out_init_states[(size_t)tid * 32 + lane] = state[lane];
        }

        /* Reverse into forward-order buffer for this tile */
        uint16_t *fwd = (uint16_t *)malloc((size_t)(n_emit > 0 ? n_emit : 1) * sizeof(uint16_t));
        for (int j = 0; j < n_emit; ++j) {
            fwd[j] = rev[n_emit - 1 - j];
        }
        free(rev);
        tile_bufs[tid] = fwd;
        tile_lens[tid] = n_emit;
    }

    if (err) {
        for (int t = 0; t < n_tiles; ++t) free(tile_bufs[t]);
        free(tile_bufs); free(tile_lens);
        return err;
    }

    /* Prefix-sum tile offsets and copy into single contiguous warp_stream */
    int64_t cursor = 0;
    for (int t = 0; t < n_tiles; ++t) {
        out_tile_offsets[t] = (uint32_t)cursor;
        if (cursor + tile_lens[t] > cap_u16) {
            for (int j = t; j < n_tiles; ++j) free(tile_bufs[j]);
            free(tile_bufs); free(tile_lens);
            return -4;
        }
        if (tile_lens[t] > 0) {
            memcpy(out_warp_stream + cursor, tile_bufs[t], (size_t)tile_lens[t] * sizeof(uint16_t));
        }
        cursor += tile_lens[t];
        free(tile_bufs[t]);
    }
    out_tile_offsets[n_tiles] = (uint32_t)cursor;
    free(tile_bufs); free(tile_lens);

    /* Exact GPU-identical forward decode verification (__ballot_sync simulation!) */
    if (verify) {
        uint32_t *luts = (uint32_t *)malloc((size_t)n_ctx * M * sizeof(uint32_t));
        build_all_packed_luts_u32(freq_tables, cum_tables, n_ctx, prob_bits, luts);

        for (int tid = 0; tid < n_tiles; ++tid) {
            int rb = tid / n_kt;
            int kt = tid % n_kt;
            int row0 = rb * 32;
            int col0 = kt * K_TILE;
            uint32_t state[32];
            int lctx[32];
            for (int lane = 0; lane < 32; ++lane) {
                state[lane] = out_init_states[(size_t)tid * 32 + lane];
                lctx[lane] = row_ctx ? (int)row_ctx[row0 + lane] : 0;
            }
            uint32_t ptr = out_tile_offsets[tid];
            const uint32_t *sm_src = out_sm_packed + (size_t)tid * (size_t)(K_TILE / 4) * 32;

            for (int step = 0; step < K_TILE; ++step) {
                int k4 = step >> 2;
                int j = step & 3;
                uint32_t mask = 0;
                uint32_t exp_dec[32];
                for (int lane = 0; lane < 32; ++lane) {
                    uint32_t slot = state[lane] & (M - 1u);
                    uint32_t entry = luts[(size_t)lctx[lane] * M + slot];
                    exp_dec[lane] = entry >> 24;
                    uint32_t f = (entry >> 12) & 0xFFFu;
                    uint32_t off = entry & 0xFFFu;
                    state[lane] = f * (state[lane] >> prob_bits) + off;
                    if (state[lane] < RANS_L) mask |= (1u << lane);
                }
                int cnt = 0;
                for (int lane = 0; lane < 32; ++lane) {
                    if ((mask >> lane) & 1u) {
                        state[lane] = (state[lane] << 16) | (uint32_t)out_warp_stream[ptr + cnt];
                        cnt++;
                    }
                    uint32_t sm_b = (sm_src[(size_t)k4 * 32 + lane] >> (j * 8)) & 0xFFu;
                    uint16_t rec = (uint16_t)(((sm_b & 0x80u) << 8) | (exp_dec[lane] << 7) | (sm_b & 0x7Fu));
                    uint16_t orig = w_u16[(size_t)(row0 + lane) * K_cols + col0 + step];
                    if (rec != orig) {
                        free(luts);
                        return -5;
                    }
                }
                ptr += (uint32_t)cnt;
            }
            if (ptr != out_tile_offsets[tid + 1]) {
                free(luts);
                return -6;
            }
        }
        free(luts);
    }

    return cursor; /* total uint16 words */
}

/* Pack 8-bit matrix (FP8 E4M3 or INT8) [M_rows, K_cols] into Warp-Coalesced 32-lane rANS! */
int64_t pack_u8_warp_coalesced_rans(
    const uint8_t  *w_u8,
    int M_rows,
    int K_cols,
    int K_TILE,
    int prob_bits,
    const uint16_t *freq,
    const uint16_t *cum,
    uint32_t *out_init_states,
    uint32_t *out_tile_offsets,
    uint16_t *out_warp_stream,
    int64_t   cap_u16,
    int       verify
) {
    if ((M_rows % 32) != 0 || (K_cols % K_TILE) != 0) return -1;
    const int n_rb = M_rows / 32;
    const int n_kt = K_cols / K_TILE;
    const int n_tiles = n_rb * n_kt;
    const uint32_t M = 1u << prob_bits;
    const uint32_t RANS_L = 1u << 16;

    uint16_t **tile_bufs = (uint16_t **)calloc((size_t)n_tiles, sizeof(uint16_t *));
    int32_t  *tile_lens  = (int32_t *)calloc((size_t)n_tiles, sizeof(int32_t));
    int err = 0;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int tid = 0; tid < n_tiles; ++tid) {
        if (err) continue;
        int rb = tid / n_kt;
        int kt = tid % n_kt;
        int row0 = rb * 32;
        int col0 = kt * K_TILE;

        size_t max_words = (size_t)K_TILE * 32 + 64;
        uint16_t *rev = (uint16_t *)malloc(max_words * sizeof(uint16_t));
        uint32_t state[32];
        for (int lane = 0; lane < 32; ++lane) state[lane] = RANS_L;
        int32_t n_emit = 0;

        for (int step = K_TILE - 1; step >= 0; --step) {
            int col = col0 + step;
            for (int lane = 31; lane >= 0; --lane) {
                uint8_t sym = w_u8[(size_t)(row0 + lane) * K_cols + col];
                uint32_t f = freq[sym];
                uint32_t c = cum[sym];
                if (f == 0) { err = -3; break; }
                uint32_t s = state[lane];
                uint64_t x_max = ((uint64_t)(RANS_L >> prob_bits) << 16) * (uint64_t)f;
                if ((uint64_t)s >= x_max) {
                    rev[n_emit++] = (uint16_t)(s & 0xFFFFu);
                    s >>= 16;
                }
                state[lane] = ((s / f) << prob_bits) + (s % f) + c;
            }
            if (err) break;
        }
        for (int lane = 0; lane < 32; ++lane) out_init_states[(size_t)tid * 32 + lane] = state[lane];
        uint16_t *fwd = (uint16_t *)malloc((size_t)(n_emit > 0 ? n_emit : 1) * sizeof(uint16_t));
        for (int j = 0; j < n_emit; ++j) fwd[j] = rev[n_emit - 1 - j];
        free(rev);
        tile_bufs[tid] = fwd;
        tile_lens[tid] = n_emit;
    }

    if (err) {
        for (int t = 0; t < n_tiles; ++t) free(tile_bufs[t]);
        free(tile_bufs); free(tile_lens);
        return err;
    }

    int64_t cursor = 0;
    for (int t = 0; t < n_tiles; ++t) {
        out_tile_offsets[t] = (uint32_t)cursor;
        if (cursor + tile_lens[t] > cap_u16) {
            for (int j = t; j < n_tiles; ++j) free(tile_bufs[j]);
            free(tile_bufs); free(tile_lens);
            return -4;
        }
        if (tile_lens[t] > 0) memcpy(out_warp_stream + cursor, tile_bufs[t], (size_t)tile_lens[t] * sizeof(uint16_t));
        cursor += tile_lens[t];
        free(tile_bufs[t]);
    }
    out_tile_offsets[n_tiles] = (uint32_t)cursor;
    free(tile_bufs); free(tile_lens);

    if (verify) {
        uint32_t *lut = (uint32_t *)malloc(M * sizeof(uint32_t));
        build_packed_lut_u32(freq, cum, (int)M, lut);
        for (int tid = 0; tid < n_tiles; ++tid) {
            int rb = tid / n_kt, kt = tid % n_kt;
            int row0 = rb * 32, col0 = kt * K_TILE;
            uint32_t state[32];
            for (int lane = 0; lane < 32; ++lane) state[lane] = out_init_states[(size_t)tid * 32 + lane];
            uint32_t ptr = out_tile_offsets[tid];
            for (int step = 0; step < K_TILE; ++step) {
                uint32_t mask = 0;
                uint8_t sym_dec[32];
                for (int lane = 0; lane < 32; ++lane) {
                    uint32_t entry = lut[state[lane] & (M - 1u)];
                    sym_dec[lane] = (uint8_t)(entry >> 24);
                    state[lane] = ((entry >> 12) & 0xFFFu) * (state[lane] >> prob_bits) + (entry & 0xFFFu);
                    if (state[lane] < RANS_L) mask |= (1u << lane);
                }
                int cnt = 0;
                for (int lane = 0; lane < 32; ++lane) {
                    if ((mask >> lane) & 1u) {
                        state[lane] = (state[lane] << 16) | (uint32_t)out_warp_stream[ptr + cnt];
                        cnt++;
                    }
                    if (sym_dec[lane] != w_u8[(size_t)(row0 + lane) * K_cols + col0 + step]) {
                        free(lut);
                        return -5;
                    }
                }
                ptr += (uint32_t)cnt;
            }
            if (ptr != out_tile_offsets[tid + 1]) { free(lut); return -6; }
        }
        free(lut);
    }
    return cursor;
}
