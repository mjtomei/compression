/*
 * vllm-lossless-mdl: Multi-Precision OpenMP C Packers (BF16, FP8-E4M3/INT8, NVFP4)
 *   1. BF16: 2-State ILP rANS10 (M=1024, pre-shifted FP32 LUT)
 *   2. FP8-E4M3 / INT8: 2-State ILP rANS10 (M=1024, sym<<24 LUT)
 *   3. NVFP4 (4-bit packed uint8): 16-Context Vertical-Nibble rANS9 (M=512, 16x512 = 32 KB SMEM LUTs!)
 *      Matches fused_rans_vllm.cu BIT-FOR-BIT with OpenMP-parallel round-trip verification!
 *
 * Build: gcc -O3 -march=native -fopenmp -shared -fPIC rans_packer.c -o librans_packer.so -lm
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void quantize_counts_to_M(const uint64_t *counts, int n_syms, int M, uint16_t *freq, uint16_t *cum) {
    uint64_t total = 0, max_c = 0;
    int active = 0, max_s = 0;
    for (int s = 0; s < n_syms; ++s) {
        total += counts[s];
        if (counts[s] > 0) active++;
        if (counts[s] > max_c) { max_c = counts[s]; max_s = s; }
    }
    if (total == 0) {
        for (int s = 0; s < n_syms; ++s) freq[s] = 0;
        freq[0] = (uint16_t)M;
    } else {
        int rem = M - active;
        int sum = 0;
        for (int s = 0; s < n_syms; ++s) {
            if (counts[s] == 0) {
                freq[s] = 0;
            } else {
                int f = 1 + (int)((double)counts[s] * (double)rem / (double)total + 0.5);
                freq[s] = (uint16_t)f;
                sum += f;
            }
        }
        int diff = M - sum;
        if (diff > 0) {
            freq[max_s] = (uint16_t)(freq[max_s] + diff);
        } else if (diff < 0) {
            int need = -diff;
            while (need > 0) {
                int best = -1, best_f = 1;
                for (int s = 0; s < n_syms; ++s) {
                    if (freq[s] > best_f) { best_f = freq[s]; best = s; }
                }
                if (best < 0) break;
                int take = best_f - 1;
                if (take > need) take = need;
                freq[best] = (uint16_t)(freq[best] - take);
                need -= take;
            }
        }
    }
    uint16_t acc = 0;
    for (int s = 0; s < n_syms; ++s) {
        cum[s] = acc;
        acc = (uint16_t)(acc + freq[s]);
    }
}

void build_preshifted_lut10_u32(const uint16_t *freq, const uint16_t *cum, uint32_t *lut_u32) {
    for (int s = 0; s < 256; ++s) {
        uint32_t c = cum[s], f = freq[s];
        for (uint32_t j = 0; j < f; ++j) {
            if (c + j < 1024u) lut_u32[c + j] = ((uint32_t)s << 23) | (f << 10) | j;
        }
    }
}

void build_u8_lut10_u32(const uint16_t *freq, const uint16_t *cum, uint32_t *lut_u32) {
    for (int s = 0; s < 256; ++s) {
        uint32_t c = cum[s], f = freq[s];
        for (uint32_t j = 0; j < f; ++j) {
            if (c + j < 1024u) lut_u32[c + j] = ((uint32_t)s << 24) | (f << 10) | j;
        }
    }
}

void build_nvfp4_luts16_u32(const uint16_t *freq16, const uint16_t *cum16, uint32_t *out_luts16) {
    /* 16 contexts x 512 slots (M=512, prob_bits=9), 16 symbols (nibbles 0..15) */
    for (int ctx = 0; ctx < 16; ++ctx) {
        const uint16_t *fr = freq16 + ctx * 16;
        const uint16_t *cu = cum16 + ctx * 16;
        uint32_t *dst = out_luts16 + ctx * 512;
        for (int s = 0; s < 16; ++s) {
            uint32_t c = cu[s], f = fr[s];
            for (uint32_t j = 0; j < f; ++j) {
                if (c + j < 512u) dst[c + j] = ((uint32_t)s << 24) | (f << 9) | j;
            }
        }
    }
}

/* ===================== 1. BF16 2-State ILP rANS10 Packer ===================== */
int64_t pack_bf16_ilp2_rans10(
    const uint16_t *w_u16,
    int M_rows,
    int K_cols,
    int K_TILE,
    const uint16_t *freq,
    const uint16_t *cum,
    uint32_t *out_sm_packed,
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
    const int n_k2 = K_TILE / 2;
    const uint32_t RANS_L = 1u << 16;

    uint16_t **tile_bufs = (uint16_t **)calloc((size_t)n_tiles, sizeof(uint16_t *));
    int32_t  *tile_lens  = (int32_t *)calloc((size_t)n_tiles, sizeof(int32_t));
    int err = 0;

    #pragma omp parallel for num_threads(16) schedule(dynamic, 16)
    for (int tid = 0; tid < n_tiles; ++tid) {
        if (err) continue;
        int rb = tid / n_kt, kt = tid % n_kt;
        int row0 = rb * 32, col0 = kt * K_TILE;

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

        uint16_t *lane_rev = (uint16_t *)malloc((size_t)(K_TILE + 32) * sizeof(uint16_t));
        uint16_t *tbuf = (uint16_t *)malloc((size_t)(K_TILE * 32 + 128) * sizeof(uint16_t));
        if (!lane_rev || !tbuf) { free(lane_rev); free(tbuf); err = -2; continue; }
        int32_t t_cursor = 0;

        for (int lane = 0; lane < 32; ++lane) {
            uint32_t st[2] = {RANS_L, RANS_L};
            int n_emit = 0;
            const uint16_t *rp = w_u16 + (size_t)(row0 + lane) * K_cols + col0;

            for (int k2 = n_k2 - 1; k2 >= 0; --k2) {
                int cbase = k2 * 2;
                for (int j = 1; j >= 0; --j) {
                    uint8_t sym = (uint8_t)((rp[cbase + j] >> 7) & 0xFFu);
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
            out_init_states[(size_t)tid * 64 + 0 * 32 + lane] = st[0];
            out_init_states[(size_t)tid * 64 + 1 * 32 + lane] = st[1];
            if (t_cursor > 65535) { err = -7; break; }
            out_lane_rel_off[(size_t)tid * 32 + lane] = (uint16_t)t_cursor;
            for (int q = 0; q < n_emit; ++q) tbuf[t_cursor++] = lane_rev[n_emit - 1 - q];
        }
        free(lane_rev);
        if (err) { free(tbuf); continue; }
        if (t_cursor & 1) tbuf[t_cursor++] = 0;
        uint16_t *exact = (uint16_t *)malloc((size_t)(t_cursor > 0 ? t_cursor : 2) * sizeof(uint16_t));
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
        int verr = 0;
        #pragma omp parallel for schedule(dynamic, 16)
        for (int tid = 0; tid < n_tiles; ++tid) {
            if (verr) continue;
            int rb = tid / n_kt, kt = tid % n_kt;
            int row0 = rb * 32, col0 = kt * K_TILE;
            const uint32_t *sm_src = out_sm_packed + (size_t)tid * (size_t)n_k4 * 32;
            uint32_t base = out_tile_bases[tid];
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t s0 = out_init_states[(size_t)tid * 64 + 0 * 32 + lane];
                uint32_t s1 = out_init_states[(size_t)tid * 64 + 1 * 32 + lane];
                const uint16_t *p = out_stream + base + out_lane_rel_off[(size_t)tid * 32 + lane];
                const uint16_t *orig_row = w_u16 + (size_t)(row0 + lane) * K_cols + col0;
                for (int k4 = 0; k4 < n_k4; ++k4) {
                    uint32_t sm4 = sm_src[(size_t)k4 * 32 + lane];
                    for (int h = 0; h < 2; ++h) {
                        uint32_t e0 = lut[s0 & 1023u], e1 = lut[s1 & 1023u];
                        s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
                        s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
                        if (s0 < RANS_L) s0 = (s0 << 16) | (uint32_t)(*p++);
                        if (s1 < RANS_L) s1 = (s1 << 16) | (uint32_t)(*p++);
                        uint32_t sm_b0 = (sm4 >> ((h * 2 + 0) * 8)) & 0xFFu;
                        uint32_t sm_b1 = (sm4 >> ((h * 2 + 1) * 8)) & 0xFFu;
                        uint16_t r0 = (uint16_t)(((sm_b0 & 0x80u) << 8) | (((e0 >> 23) & 0xFFu) << 7) | (sm_b0 & 0x7Fu));
                        uint16_t r1 = (uint16_t)(((sm_b1 & 0x80u) << 8) | (((e1 >> 23) & 0xFFu) << 7) | (sm_b1 & 0x7Fu));
                        if (r0 != orig_row[k4 * 4 + h * 2 + 0] || r1 != orig_row[k4 * 4 + h * 2 + 1]) {
                            verr = -5; break;
                        }
                    }
                    if (verr) break;
                }
                if (verr) break;
            }
        }
        if (verr) return verr;
    }
    return cursor;
}

/* ===================== 2. FP8-E4M3 / INT8 2-State ILP rANS10 Packer ===================== */
int64_t pack_u8_ilp2_rans10(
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
    const int n_k2 = K_TILE / 2;
    const uint32_t RANS_L = 1u << 16;

    uint16_t **tile_bufs = (uint16_t **)calloc((size_t)n_tiles, sizeof(uint16_t *));
    int32_t  *tile_lens  = (int32_t *)calloc((size_t)n_tiles, sizeof(int32_t));
    int err = 0;

    #pragma omp parallel for num_threads(16) schedule(dynamic, 16)
    for (int tid = 0; tid < n_tiles; ++tid) {
        if (err) continue;
        int rb = tid / n_kt, kt = tid % n_kt;
        int row0 = rb * 32, col0 = kt * K_TILE;
        uint16_t *lane_rev = (uint16_t *)malloc((size_t)(K_TILE + 32) * sizeof(uint16_t));
        uint16_t *tbuf = (uint16_t *)malloc((size_t)(K_TILE * 32 + 128) * sizeof(uint16_t));
        int32_t t_cursor = 0;

        for (int lane = 0; lane < 32; ++lane) {
            uint32_t st[2] = {RANS_L, RANS_L};
            int n_emit = 0;
            const uint8_t *rp = w_u8 + (size_t)(row0 + lane) * K_cols + col0;
            for (int k2 = n_k2 - 1; k2 >= 0; --k2) {
                int cbase = k2 * 2;
                for (int j = 1; j >= 0; --j) {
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
            out_init_states[(size_t)tid * 64 + 0 * 32 + lane] = st[0];
            out_init_states[(size_t)tid * 64 + 1 * 32 + lane] = st[1];
            if (t_cursor > 65535) { err = -7; break; }
            out_lane_rel_off[(size_t)tid * 32 + lane] = (uint16_t)t_cursor;
            for (int q = 0; q < n_emit; ++q) tbuf[t_cursor++] = lane_rev[n_emit - 1 - q];
        }
        free(lane_rev);
        if (err) { free(tbuf); continue; }
        if (t_cursor & 1) tbuf[t_cursor++] = 0;
        uint16_t *exact = (uint16_t *)malloc((size_t)(t_cursor > 0 ? t_cursor : 2) * sizeof(uint16_t));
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
        int verr = 0;
        #pragma omp parallel for schedule(dynamic, 16)
        for (int tid = 0; tid < n_tiles; ++tid) {
            if (verr) continue;
            int rb = tid / n_kt, kt = tid % n_kt;
            int row0 = rb * 32, col0 = kt * K_TILE;
            uint32_t base = out_tile_bases[tid];
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t s0 = out_init_states[(size_t)tid * 64 + 0 * 32 + lane];
                uint32_t s1 = out_init_states[(size_t)tid * 64 + 1 * 32 + lane];
                const uint16_t *p = out_stream + base + out_lane_rel_off[(size_t)tid * 32 + lane];
                const uint8_t *orig_row = w_u8 + (size_t)(row0 + lane) * K_cols + col0;
                for (int k2 = 0; k2 < n_k2; ++k2) {
                    uint32_t e0 = lut[s0 & 1023u], e1 = lut[s1 & 1023u];
                    s0 = ((e0 >> 10) & 0x7FFu) * (s0 >> 10) + (e0 & 0x3FFu);
                    s1 = ((e1 >> 10) & 0x7FFu) * (s1 >> 10) + (e1 & 0x3FFu);
                    if (s0 < RANS_L) s0 = (s0 << 16) | (uint32_t)(*p++);
                    if (s1 < RANS_L) s1 = (s1 << 16) | (uint32_t)(*p++);
                    if ((uint8_t)(e0 >> 24) != orig_row[k2 * 2] || (uint8_t)(e1 >> 24) != orig_row[k2 * 2 + 1]) {
                        verr = -5; break;
                    }
                }
                if (verr) break;
            }
        }
        if (verr) return verr;
    }
    return cursor;
}

/* ===================== 3. NVFP4 16-Ctx Vertical-Nibble rANS9 Packer ===================== */
int64_t pack_nvfp4_vert16_rans9(
    const uint8_t  *w_packed,      /* [M_rows, K_bytes] (2 FP4 nibbles/byte) */
    int M_rows,
    int K_bytes,                   /* must be multiple of 16 (32 nibbles/warp!) */
    int R_TILE,                    /* e.g. 256 rows per tile (M_rows % R_TILE == 0) */
    const uint16_t *freq16,        /* [16, 16] each row sums to 512 */
    const uint16_t *cum16,         /* [16, 16] */
    uint32_t *out_init_states,     /* [n_tiles, 32] */
    uint32_t *out_tile_bases,      /* [n_tiles + 1] */
    uint16_t *out_lane_rel_off,    /* [n_tiles, 32] */
    uint16_t *out_stream,
    int64_t   cap_u16,
    int       verify
) {
    if ((M_rows % R_TILE) != 0 || (K_bytes % 16) != 0) return -1;
    const int n_rt = M_rows / R_TILE;
    const int n_cb = K_bytes / 16;
    const int n_tiles = n_rt * n_cb;
    const uint32_t RANS_L = 1u << 16;

    uint16_t **tile_bufs = (uint16_t **)calloc((size_t)n_tiles, sizeof(uint16_t *));
    int32_t  *tile_lens  = (int32_t *)calloc((size_t)n_tiles, sizeof(int32_t));
    int err = 0;

    #pragma omp parallel for num_threads(16) schedule(dynamic, 16)
    for (int tid = 0; tid < n_tiles; ++tid) {
        if (err) continue;
        int rt = tid / n_cb, cb = tid % n_cb;
        int row0 = rt * R_TILE;
        uint16_t *lane_rev = (uint16_t *)malloc((size_t)(R_TILE + 32) * sizeof(uint16_t));
        uint16_t *tbuf = (uint16_t *)malloc((size_t)(R_TILE * 32 + 128) * sizeof(uint16_t));
        int32_t t_cursor = 0;

        for (int lane = 0; lane < 32; ++lane) {
            uint32_t s = RANS_L;
            int n_emit = 0;
            int byte_col = cb * 16 + (lane >> 1);
            int shift = (lane & 1) ? 4 : 0;

            /* Reverse rows r = R_TILE-1 down to 0; ctx[r] = nib[r-1] (0 for r==0) */
            for (int r = R_TILE - 1; r >= 0; --r) {
                uint8_t sym = (w_packed[(size_t)(row0 + r) * K_bytes + byte_col] >> shift) & 0xFu;
                uint8_t ctx = (r == 0) ? 0u : ((w_packed[(size_t)(row0 + r - 1) * K_bytes + byte_col] >> shift) & 0xFu);
                uint32_t f = freq16[ctx * 16 + sym];
                uint32_t c = cum16[ctx * 16 + sym];
                if (f == 0) { err = -3; break; }
                uint64_t x_max = ((uint64_t)(RANS_L >> 9) << 16) * (uint64_t)f;
                if ((uint64_t)s >= x_max) {
                    lane_rev[n_emit++] = (uint16_t)(s & 0xFFFFu);
                    s >>= 16;
                }
                s = ((s / f) << 9) + (s % f) + c;
            }
            if (err) break;
            out_init_states[(size_t)tid * 32 + lane] = s;
            if (t_cursor > 65535) { err = -7; break; }
            out_lane_rel_off[(size_t)tid * 32 + lane] = (uint16_t)t_cursor;
            for (int q = 0; q < n_emit; ++q) tbuf[t_cursor++] = lane_rev[n_emit - 1 - q];
        }
        free(lane_rev);
        if (err) { free(tbuf); continue; }
        if (t_cursor & 1) tbuf[t_cursor++] = 0;
        uint16_t *exact = (uint16_t *)malloc((size_t)(t_cursor > 0 ? t_cursor : 2) * sizeof(uint16_t));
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
        uint32_t luts[16 * 512];
        build_nvfp4_luts16_u32(freq16, cum16, luts);
        int verr = 0;
        #pragma omp parallel for schedule(dynamic, 16)
        for (int tid = 0; tid < n_tiles; ++tid) {
            if (verr) continue;
            int rt = tid / n_cb, cb = tid % n_cb;
            int row0 = rt * R_TILE;
            uint32_t base = out_tile_bases[tid];
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t s = out_init_states[(size_t)tid * 32 + lane];
                const uint16_t *p = out_stream + base + out_lane_rel_off[(size_t)tid * 32 + lane];
                int byte_col = cb * 16 + (lane >> 1);
                int shift = (lane & 1) ? 4 : 0;
                uint32_t ctx = 0u;
                for (int r = 0; r < R_TILE; ++r) {
                    uint32_t entry = luts[(ctx << 9) | (s & 511u)];
                    uint32_t nib = entry >> 24;
                    s = ((entry >> 9) & 0x3FFu) * (s >> 9) + (entry & 0x1FFu);
                    if (s < RANS_L) s = (s << 16) | (uint32_t)(*p++);
                    ctx = nib;
                    uint8_t orig = (w_packed[(size_t)(row0 + r) * K_bytes + byte_col] >> shift) & 0xFu;
                    if ((uint8_t)nib != orig) { verr = -5; break; }
                }
                if (verr) break;
            }
        }
        if (verr) return verr;
    }
    return cursor;
}
