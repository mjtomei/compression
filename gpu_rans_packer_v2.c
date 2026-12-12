/*
 * V2 Ultra-Fast OpenMP C Packer: 4-State ILP Independent-Lane 16-bit-Renorm rANS
 * Matches fused_rans_gemv_v2.cu BIT-FOR-BIT!
 *
 * Key V2 Breakthroughs:
 *   - 4 independent rANS states (s0, s1, s2, s3) per thread sharing ONE L1-hot uint16 lane stream!
 *     -> 4x ILP hides 100% of SMEM LUT latency!
 *     -> ZERO __ballot_sync, ZERO __popc, ZERO warp-wide stall on refills!
 *   - prob_bits = 10 (M = 1024) => 4 KB packed uint32 LUT in SMEM!
 *     Pre-shifted FP32 exponent layout:
 *       entry = (exp << 23) | (freq << 10) | offset
 *       -> (entry & 0x7F800000u) IS ALREADY the exact IEEE-754 FP32 exponent!!
 *   - Compact metadata: uint32 tile_base[n_tiles] + uint16 lane_rel_off[n_tiles, 32]
 *     + uint32 init_states[n_tiles, 4, 32] (coalesced uint32x4 per lane!)
 *
 * Build: gcc -O3 -march=native -fopenmp -shared -fPIC gpu_rans_packer_v2.c -o libgpu_rans_packer_v2.so -lm
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void build_preshifted_lut10_u32(
    const uint16_t *freq, /* [256] sum == 1024 */
    const uint16_t *cum,  /* [256] */
    uint32_t *lut_u32     /* [1024] */
) {
    for (int s = 0; s < 256; ++s) {
        uint32_t c = cum[s];
        uint32_t f = freq[s];
        for (uint32_t j = 0; j < f; ++j) {
            if (c + j < 1024u) {
                /* bits 30..23: exp (exact FP32 position!), bits 20..10: freq (1..1024), bits 9..0: offset (0..1023) */
                lut_u32[c + j] = ((uint32_t)s << 23) | (f << 10) | j;
            }
        }
    }
}

void build_u8_lut10_u32(
    const uint16_t *freq,
    const uint16_t *cum,
    uint32_t *lut_u32
) {
    for (int s = 0; s < 256; ++s) {
        uint32_t c = cum[s];
        uint32_t f = freq[s];
        for (uint32_t j = 0; j < f; ++j) {
            if (c + j < 1024u) {
                /* bits 31..24: sym, bits 20..10: freq, bits 9..0: offset */
                lut_u32[c + j] = ((uint32_t)s << 24) | (f << 10) | j;
            }
        }
    }
}

int64_t pack_bf16_ilp4_rans10(
    const uint16_t *w_u16,         /* [M_rows, K_cols] */
    int M_rows,
    int K_cols,
    int K_TILE,
    const uint16_t *freq,          /* [256] sum == 1024 */
    const uint16_t *cum,           /* [256] */
    uint32_t *out_sm_packed,       /* [n_tiles, K_TILE/4, 32] */
    uint32_t *out_init_states,     /* [n_tiles, 4, 32] (SoA for coalesced loads!) */
    uint32_t *out_tile_bases,      /* [n_tiles + 1] (in uint16 units) */
    uint16_t *out_lane_rel_off,    /* [n_tiles, 32] (relative uint16 offset within tile) */
    uint16_t *out_stream,          /* [cap_u16] */
    int64_t   cap_u16,
    int       verify
) {
    if ((M_rows % 32) != 0 || (K_cols % K_TILE) != 0 || (K_TILE % 4) != 0) return -1;
    const int n_rb = M_rows / 32;
    const int n_kt = K_cols / K_TILE;
    const int n_tiles = n_rb * n_kt;
    const int n_k4 = K_TILE / 4;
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

        /* 1. Pack sm_packed[tid, k4, lane] */
        uint32_t *sm_dst = out_sm_packed + (size_t)tid * (size_t)n_k4 * 32;
        for (int k4 = 0; k4 < n_k4; ++k4) {
            int cbase = col0 + k4 * 4;
            for (int lane = 0; lane < 32; ++lane) {
                const uint16_t *rp = w_u16 + (size_t)(row0 + lane) * K_cols + cbase;
                uint32_t b0 = ((rp[0] >> 8) & 0x80u) | (rp[0] & 0x7Fu);
                uint32_t b1 = ((rp[1] >> 8) & 0x80u) | (rp[1] & 0x7Fu);
                uint32_t b2 = ((rp[2] >> 8) & 0x80u) | (rp[2] & 0x7Fu);
                uint32_t b3 = ((rp[3] >> 8) & 0x80u) | (rp[3] & 0x7Fu);
                sm_dst[(size_t)k4 * 32 + lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }

        /* 2. Encode each lane independently with 4-state ILP (s0, s1, s2, s3) sharing 1 lane stream! */
        uint16_t *lane_rev = (uint16_t *)malloc((size_t)(K_TILE + 32) * sizeof(uint16_t));
        uint16_t *tbuf = (uint16_t *)malloc((size_t)(K_TILE * 32 + 128) * sizeof(uint16_t));
        if (!lane_rev || !tbuf) { free(lane_rev); free(tbuf); err = -2; continue; }

        int32_t t_cursor = 0;
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t st[4] = {RANS_L, RANS_L, RANS_L, RANS_L};
            int n_emit = 0;
            const uint16_t *row_ptr = w_u16 + (size_t)(row0 + lane) * K_cols + col0;

            /* Reverse k4 = n_k4-1..0, j = 3..0 (matches forward decode s0, s1, s2, s3!) */
            for (int k4 = n_k4 - 1; k4 >= 0; --k4) {
                int cbase = k4 * 4;
                for (int j = 3; j >= 0; --j) {
                    uint8_t sym = (uint8_t)((row_ptr[cbase + j] >> 7) & 0xFFu);
                    uint32_t f = freq[sym];
                    uint32_t c = cum[sym];
                    if (f == 0) { err = -3; break; }
                    uint32_t s = st[j];
                    uint64_t x_max = ((uint64_t)(RANS_L >> 10) << 16) * (uint64_t)f;
                    if ((uint64_t)s >= x_max) {
                        lane_rev[n_emit++] = (uint16_t)(s & 0xFFFFu);
                        s >>= 16;
                    }
                    st[j] = ((s / f) << 10) + (s % f) + c;
                }
                if (err) break;
            }
            if (err) break;

            for (int j = 0; j < 4; ++j) {
                out_init_states[(size_t)tid * 128 + j * 32 + lane] = st[j];
            }
            if (t_cursor > 65535) { err = -7; break; }
            out_lane_rel_off[(size_t)tid * 32 + lane] = (uint16_t)t_cursor;
            for (int q = 0; q < n_emit; ++q) {
                tbuf[t_cursor++] = lane_rev[n_emit - 1 - q];
            }
        }
        free(lane_rev);
        if (err) { free(tbuf); continue; }
        /* Shrink to exact size */
        uint16_t *exact = (uint16_t *)malloc((size_t)(t_cursor > 0 ? t_cursor : 1) * sizeof(uint16_t));
        if (t_cursor > 0) memcpy(exact, tbuf, (size_t)t_cursor * sizeof(uint16_t));
        free(tbuf);
        tile_bufs[tid] = exact;
        tile_lens[tid] = t_cursor;
    }

    if (err) {
        for (int t = 0; t < n_tiles; ++t) free(tile_bufs[t]);
        free(tile_bufs); free(tile_lens);
        return err;
    }

    int64_t cursor = 0;
    for (int t = 0; t < n_tiles; ++t) {
        out_tile_bases[t] = (uint32_t)cursor;
        if (cursor + tile_lens[t] > cap_u16) {
            for (int j = t; j < n_tiles; ++j) free(tile_bufs[j]);
            free(tile_bufs); free(tile_lens);
            return -4;
        }
        if (tile_lens[t] > 0) memcpy(out_stream + cursor, tile_bufs[t], (size_t)tile_lens[t] * sizeof(uint16_t));
        cursor += tile_lens[t];
        free(tile_bufs[t]);
    }
    out_tile_bases[n_tiles] = (uint32_t)cursor;
    free(tile_bufs); free(tile_lens);

    if (verify) {
        uint32_t lut[1024];
        build_preshifted_lut10_u32(freq, cum, lut);
        for (int tid = 0; tid < n_tiles; ++tid) {
            int rb = tid / n_kt, kt = tid % n_kt;
            int row0 = rb * 32, col0 = kt * K_TILE;
            const uint32_t *sm_src = out_sm_packed + (size_t)tid * (size_t)n_k4 * 32;
            uint32_t base = out_tile_bases[tid];
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t s0 = out_init_states[(size_t)tid * 128 + 0 * 32 + lane];
                uint32_t s1 = out_init_states[(size_t)tid * 128 + 1 * 32 + lane];
                uint32_t s2 = out_init_states[(size_t)tid * 128 + 2 * 32 + lane];
                uint32_t s3 = out_init_states[(size_t)tid * 128 + 3 * 32 + lane];
                const uint16_t *p = out_stream + base + out_lane_rel_off[(size_t)tid * 32 + lane];
                const uint16_t *orig_row = w_u16 + (size_t)(row0 + lane) * K_cols + col0;
                for (int k4 = 0; k4 < n_k4; ++k4) {
                    uint32_t sm4 = sm_src[(size_t)k4 * 32 + lane];
                    uint32_t e0 = lut[s0 & 1023u];
                    uint32_t e1 = lut[s1 & 1023u];
                    uint32_t e2 = lut[s2 & 1023u];
                    uint32_t e3 = lut[s3 & 1023u];
                    s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
                    s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
                    s2 = ((e2 >> 10) & 0x7FFu) * (s2 >> 10) + (e2 & 0x3FFu);
                    s3 = ((e3 >> 10) & 0x7FFu) * (s3 >> 10) + (e3 & 0x3FFu);
                    if (s0 < RANS_L) s0 = (s0 << 16) | (uint32_t)(*p++);
                    if (s1 < RANS_L) s1 = (s1 << 16) | (uint32_t)(*p++);
                    if (s2 < RANS_L) s2 = (s2 << 16) | (uint32_t)(*p++);
                    if (s3 < RANS_L) s3 = (s3 << 16) | (uint32_t)(*p++);

                    uint32_t exps[4] = {(e0 >> 23) & 0xFFu, (e1 >> 23) & 0xFFu, (e2 >> 23) & 0xFFu, (e3 >> 23) & 0xFFu};
                    for (int j = 0; j < 4; ++j) {
                        uint32_t sm_b = (sm4 >> (j * 8)) & 0xFFu;
                        uint16_t rec = (uint16_t)(((sm_b & 0x80u) << 8) | (exps[j] << 7) | (sm_b & 0x7Fu));
                        if (rec != orig_row[k4 * 4 + j]) return -5;
                    }
                }
            }
        }
    }
    return cursor;
}

int64_t pack_u8_ilp4_rans10(
    const uint8_t  *w_u8,
    int M_rows,
    int K_cols,
    int K_TILE,
    const uint16_t *freq,
    const uint16_t *cum,
    uint32_t *out_init_states,
    uint32_t *out_tile_bases,
    uint16_t *out_lane_rel_off,
    uint16_t *out_stream,
    int64_t   cap_u16,
    int       verify
) {
    if ((M_rows % 32) != 0 || (K_cols % K_TILE) != 0 || (K_TILE % 4) != 0) return -1;
    const int n_rb = M_rows / 32;
    const int n_kt = K_cols / K_TILE;
    const int n_tiles = n_rb * n_kt;
    const int n_k4 = K_TILE / 4;
    const uint32_t RANS_L = 1u << 16;

    uint16_t **tile_bufs = (uint16_t **)calloc((size_t)n_tiles, sizeof(uint16_t *));
    int32_t  *tile_lens  = (int32_t *)calloc((size_t)n_tiles, sizeof(int32_t));
    int err = 0;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int tid = 0; tid < n_tiles; ++tid) {
        if (err) continue;
        int rb = tid / n_kt, kt = tid % n_kt;
        int row0 = rb * 32, col0 = kt * K_TILE;
        uint16_t *lane_rev = (uint16_t *)malloc((size_t)(K_TILE + 32) * sizeof(uint16_t));
        uint16_t *tbuf = (uint16_t *)malloc((size_t)(K_TILE * 32 + 128) * sizeof(uint16_t));
        int32_t t_cursor = 0;

        for (int lane = 0; lane < 32; ++lane) {
            uint32_t st[4] = {RANS_L, RANS_L, RANS_L, RANS_L};
            int n_emit = 0;
            const uint8_t *rp = w_u8 + (size_t)(row0 + lane) * K_cols + col0;
            for (int k4 = n_k4 - 1; k4 >= 0; --k4) {
                int cbase = k4 * 4;
                for (int j = 3; j >= 0; --j) {
                    uint8_t sym = rp[cbase + j];
                    uint32_t f = freq[sym], c = cum[sym];
                    if (f == 0) { err = -3; break; }
                    uint32_t s = st[j];
                    uint64_t x_max = ((uint64_t)(RANS_L >> 10) << 16) * (uint64_t)f;
                    if ((uint64_t)s >= x_max) {
                        lane_rev[n_emit++] = (uint16_t)(s & 0xFFFFu);
                        s >>= 16;
                    }
                    st[j] = ((s / f) << 10) + (s % f) + c;
                }
                if (err) break;
            }
            if (err) break;
            for (int j = 0; j < 4; ++j) out_init_states[(size_t)tid * 128 + j * 32 + lane] = st[j];
            if (t_cursor > 65535) { err = -7; break; }
            out_lane_rel_off[(size_t)tid * 32 + lane] = (uint16_t)t_cursor;
            for (int q = 0; q < n_emit; ++q) tbuf[t_cursor++] = lane_rev[n_emit - 1 - q];
        }
        free(lane_rev);
        if (err) { free(tbuf); continue; }
        uint16_t *exact = (uint16_t *)malloc((size_t)(t_cursor > 0 ? t_cursor : 1) * sizeof(uint16_t));
        if (t_cursor > 0) memcpy(exact, tbuf, (size_t)t_cursor * sizeof(uint16_t));
        free(tbuf);
        tile_bufs[tid] = exact;
        tile_lens[tid] = t_cursor;
    }

    if (err) {
        for (int t = 0; t < n_tiles; ++t) free(tile_bufs[t]);
        free(tile_bufs); free(tile_lens);
        return err;
    }

    int64_t cursor = 0;
    for (int t = 0; t < n_tiles; ++t) {
        out_tile_bases[t] = (uint32_t)cursor;
        if (cursor + tile_lens[t] > cap_u16) {
            for (int j = t; j < n_tiles; ++j) free(tile_bufs[j]);
            free(tile_bufs); free(tile_lens);
            return -4;
        }
        if (tile_lens[t] > 0) memcpy(out_stream + cursor, tile_bufs[t], (size_t)tile_lens[t] * sizeof(uint16_t));
        cursor += tile_lens[t];
        free(tile_bufs[t]);
    }
    out_tile_bases[n_tiles] = (uint32_t)cursor;
    free(tile_bufs); free(tile_lens);

    if (verify) {
        uint32_t lut[1024];
        build_u8_lut10_u32(freq, cum, lut);
        for (int tid = 0; tid < n_tiles; ++tid) {
            int rb = tid / n_kt, kt = tid % n_kt;
            int row0 = rb * 32, col0 = kt * K_TILE;
            uint32_t base = out_tile_bases[tid];
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t s0 = out_init_states[(size_t)tid * 128 + 0 * 32 + lane];
                uint32_t s1 = out_init_states[(size_t)tid * 128 + 1 * 32 + lane];
                uint32_t s2 = out_init_states[(size_t)tid * 128 + 2 * 32 + lane];
                uint32_t s3 = out_init_states[(size_t)tid * 128 + 3 * 32 + lane];
                const uint16_t *p = out_stream + base + out_lane_rel_off[(size_t)tid * 32 + lane];
                const uint8_t *orig_row = w_u8 + (size_t)(row0 + lane) * K_cols + col0;
                for (int k4 = 0; k4 < n_k4; ++k4) {
                    uint32_t e0 = lut[s0 & 1023u], e1 = lut[s1 & 1023u], e2 = lut[s2 & 1023u], e3 = lut[s3 & 1023u];
                    s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
                    s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
                    s2 = ((e2 >> 10) & 0x7FFu) * (s2 >> 10) + (e2 & 0x3FFu);
                    s3 = ((e3 >> 10) & 0x7FFu) * (s3 >> 10) + (e3 & 0x3FFu);
                    if (s0 < RANS_L) s0 = (s0 << 16) | (uint32_t)(*p++);
                    if (s1 < RANS_L) s1 = (s1 << 16) | (uint32_t)(*p++);
                    if (s2 < RANS_L) s2 = (s2 << 16) | (uint32_t)(*p++);
                    if (s3 < RANS_L) s3 = (s3 << 16) | (uint32_t)(*p++);
                    if ((uint8_t)(e0 >> 24) != orig_row[k4 * 4 + 0]) return -5;
                    if ((uint8_t)(e1 >> 24) != orig_row[k4 * 4 + 1]) return -5;
                    if ((uint8_t)(e2 >> 24) != orig_row[k4 * 4 + 2]) return -5;
                    if ((uint8_t)(e3 >> 24) != orig_row[k4 * 4 + 3]) return -5;
                }
            }
        }
    }
    return cursor;
}
