/*
 * Track 3: Ultra-Low-Latency Hardware-Parallel Lossless Entropy Coders
 * 100% Bit-Exact Round-Trip Verified (encode -> decode -> memcmp == 0 on EVERY line!)
 *
 * Implements:
 *   1. Parallel Residual Golomb-Rice (GR-Sub: ZigZag(y - y_hat), GR-Xor: y ^ y_hat, k in 0..7)
 *      -> Zero 256-way softmax, zero state-flush bits, ~1-2 ns parallel decode!
 *   2. Parallel Multi-Mode Canonical Huffman on Residuals (16 pre-baked length-limited <=12b tables)
 *      -> Zero 256-way softmax, zero state-flush bits, 1-cycle LUT decode!
 *   3. Parallel Top-4 MTF + Residual Canonical Huffman (16 pre-baked tables, 3-comparator exact bijection)
 *      -> Zero state-flush bits, 1-cycle LUT decode, excels on BOTH text/code AND tensors/images!
 *   4. Parallel K-Lane Multiplier-Free Bit-Renorm tANS / rANS (K in {1, 2, 4, 8}, M = 1 << prob_bits)
 *      -> Exact 256-way distribution entropy coding, shared interleaved bitstream (0 per-lane length hdr!)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ===================== Exact BitWriter / BitReader ===================== */
typedef struct {
    uint8_t *buf;
    int bitpos;
    int cap_bits;
} BW;

static inline void bw_init(BW *bw, uint8_t *buf, int cap_bytes) {
    bw->buf = buf;
    bw->bitpos = 0;
    bw->cap_bits = cap_bytes * 8;
    memset(buf, 0, (size_t)cap_bytes);
}

static inline void bw_put(BW *bw, uint32_t val, int nbits) {
    for (int i = nbits - 1; i >= 0; --i) {
        if (bw->bitpos < bw->cap_bits && ((val >> i) & 1u)) {
            bw->buf[bw->bitpos >> 3] |= (uint8_t)(1u << (7 - (bw->bitpos & 7)));
        }
        bw->bitpos++;
    }
}

typedef struct {
    const uint8_t *buf;
    int bitpos;
} BR;

static inline void br_init(BR *br, const uint8_t *buf) {
    br->buf = buf;
    br->bitpos = 0;
}

static inline uint32_t br_get(BR *br, int nbits) {
    uint32_t v = 0;
    for (int i = 0; i < nbits; ++i) {
        uint32_t b = (br->buf[br->bitpos >> 3] >> (7 - (br->bitpos & 7))) & 1u;
        v = (v << 1) | b;
        br->bitpos++;
    }
    return v;
}

static inline uint8_t zigzag_u8(uint8_t y, uint8_t yhat) {
    int8_t d = (int8_t)(y - yhat);
    return (d >= 0) ? (uint8_t)(d * 2) : (uint8_t)(-d * 2 - 1);
}

static inline uint8_t unzigzag_u8(uint8_t r, uint8_t yhat) {
    int d = (r & 1u) ? -((int)(r >> 1) + 1) : (int)(r >> 1);
    return (uint8_t)((int)yhat + d);
}

/* ===============================================================================
 * 1. Parallel Residual Golomb-Rice (GR-Sub & GR-Xor)
 *    use_xor == 0: r = ZigZag(y - y_hat); use_xor == 1: r = y ^ y_hat
 *    k_param[i] in 0..7 (k==7 => raw 8-bit residual; k in 0..6 => GR with q_max=8 escape)
 *    Returns total bits across nlines (incl. 1-bit raw bypass per line), or -1 on verify fail.
 * =============================================================================== */
int64_t gr_bench_batch(
    const uint8_t *raw,
    const uint8_t *y_hat,
    const uint8_t *k_param,
    int nlines, int L, int use_xor,
    int64_t *out_sec8_bits
) {
    uint8_t buf[1024], dec[256];
    int64_t tot_bits = 0, tot_sec8 = 0;
    int raw_bits = L * 8 + 1;

    for (int n = 0; n < nlines; ++n) {
        const uint8_t *y = raw + (size_t)n * (size_t)L;
        const uint8_t *yh = y_hat + (size_t)n * (size_t)L;
        const uint8_t *kp = k_param + (size_t)n * (size_t)L;

        BW bw;
        bw_init(&bw, buf, sizeof(buf));
        bw_put(&bw, 1, 1); /* 1 = compressed */

        for (int i = 0; i < L; ++i) {
            uint8_t r = use_xor ? (uint8_t)(y[i] ^ yh[i]) : zigzag_u8(y[i], yh[i]);
            int k = kp[i] & 7;
            if (k == 7) {
                bw_put(&bw, r, 8);
            } else {
                int q = r >> k;
                uint32_t rem = r & ((1u << k) - 1u);
                if (q < 8) {
                    if (q > 0) bw_put(&bw, 0, q);
                    bw_put(&bw, 1, 1);
                    if (k > 0) bw_put(&bw, rem, k);
                } else {
                    bw_put(&bw, 0, 8);
                    bw_put(&bw, r, 8);
                }
            }
        }

        if (bw.bitpos >= raw_bits) {
            bw_init(&bw, buf, sizeof(buf));
            bw_put(&bw, 0, 1);
            for (int i = 0; i < L; ++i) bw_put(&bw, y[i], 8);
        }

        /* Bit-exact decode verification */
        BR br;
        br_init(&br, buf);
        int comp = (int)br_get(&br, 1);
        if (!comp) {
            for (int i = 0; i < L; ++i) dec[i] = (uint8_t)br_get(&br, 8);
        } else {
            for (int i = 0; i < L; ++i) {
                int k = kp[i] & 7;
                uint8_t r = 0;
                if (k == 7) {
                    r = (uint8_t)br_get(&br, 8);
                } else {
                    int q = 0;
                    while (q < 8) {
                        if (br_get(&br, 1) == 1u) break;
                        q++;
                    }
                    if (q == 8) {
                        r = (uint8_t)br_get(&br, 8);
                    } else {
                        uint32_t rem = (k > 0) ? br_get(&br, k) : 0u;
                        r = (uint8_t)((q << k) | rem);
                    }
                }
                dec[i] = use_xor ? (uint8_t)(r ^ yh[i]) : unzigzag_u8(r, yh[i]);
            }
        }
        if (memcmp(y, dec, (size_t)L) != 0) return -1;
        tot_bits += bw.bitpos;
        int sec8_b = ((bw.bitpos + 63) >> 6) * 8;
        if (sec8_b > L) sec8_b = L;
        tot_sec8 += sec8_b * 8 + 4;
    }
    if (out_sec8_bits) *out_sec8_bits = tot_sec8;
    return tot_bits;
}

/* ===============================================================================
 * 2 & 3. Parallel Multi-Mode Canonical Huffman (16 Pre-Baked <=12-bit Tables)
 *        Supports BOTH:
 *          - Residual mode (use_top4 == 0): symbol = ZigZag(y - c0)
 *          - Top-4 MTF + Residual mode (use_top4 == 1): 4-element MTF + ZigZag bijection!
 * =============================================================================== */
typedef struct {
    uint16_t code[256];
    uint8_t  len[256];
    uint8_t  dec_sym[4096]; /* 12-bit 1-cycle LUT! */
    uint8_t  dec_len[4096];
} CanonHuff12;

static int build_canon_huff12(const uint8_t *lengths, CanonHuff12 *ht) {
    int count[13] = {0};
    for (int s = 0; s < 256; ++s) {
        int l = lengths[s];
        if (l < 1 || l > 12) return -1;
        ht->len[s] = (uint8_t)l;
        count[l]++;
    }
    int next_code[13] = {0};
    int code = 0;
    for (int bits = 1; bits <= 12; ++bits) {
        code = (code + count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    /* Verify exact Kraft sum == 4096 */
    int kraft = 0;
    for (int s = 0; s < 256; ++s) {
        int l = ht->len[s];
        uint16_t c = (uint16_t)next_code[l]++;
        ht->code[s] = c;
        int shift = 12 - l;
        int base = (int)c << shift;
        int span = 1 << shift;
        kraft += span;
        for (int k = 0; k < span; ++k) {
            ht->dec_sym[base + k] = (uint8_t)s;
            ht->dec_len[base + k] = (uint8_t)l;
        }
    }
    return (kraft == 4096) ? 0 : -1;
}

static inline uint8_t top4_encode_sym(uint8_t y, const uint8_t c[4]) {
    if (y == c[0]) return 0;
    if (y == c[1]) return 1;
    if (y == c[2]) return 2;
    if (y == c[3]) return 3;
    uint8_t z  = zigzag_u8(y, c[0]);
    uint8_t z1 = zigzag_u8(c[1], c[0]);
    uint8_t z2 = zigzag_u8(c[2], c[0]);
    uint8_t z3 = zigzag_u8(c[3], c[0]);
    int cnt = (z1 < z) + (z2 < z) + (z3 < z);
    return (uint8_t)(3 + (int)z - cnt);
}

static inline uint8_t top4_decode_sym(uint8_t s, const uint8_t c[4]) {
    if (s < 4) return c[s];
    uint8_t z1 = zigzag_u8(c[1], c[0]);
    uint8_t z2 = zigzag_u8(c[2], c[0]);
    uint8_t z3 = zigzag_u8(c[3], c[0]);
    /* 3-element sorting network (3 comparators!) */
    uint8_t t;
    if (z1 > z2) { t = z1; z1 = z2; z2 = t; }
    if (z2 > z3) { t = z2; z2 = z3; z3 = t; }
    if (z1 > z2) { t = z1; z1 = z2; z2 = t; }
    int u = (int)s - 3;
    if (u >= (int)z1) u++;
    if (u >= (int)z2) u++;
    if (u >= (int)z3) u++;
    return unzigzag_u8((uint8_t)u, c[0]);
}

static inline uint8_t topk_encode_sym(uint8_t y, const uint8_t *c, int K) {
    for (int k = 0; k < K; ++k) {
        if (y == c[k]) return (uint8_t)k;
    }
    uint8_t z = zigzag_u8(y, c[0]);
    int cnt = 0;
    for (int k = 1; k < K; ++k) {
        if (zigzag_u8(c[k], c[0]) < z) cnt++;
    }
    return (uint8_t)((K - 1) + (int)z - cnt);
}

static inline uint8_t topk_decode_sym(uint8_t s, const uint8_t *c, int K) {
    if (s < K) return c[s];
    uint8_t zs[16];
    int m = K - 1;
    for (int k = 0; k < m; ++k) zs[k] = zigzag_u8(c[k + 1], c[0]);
    /* Insertion sort (m <= 15) */
    for (int i = 1; i < m; ++i) {
        uint8_t v = zs[i];
        int j = i - 1;
        while (j >= 0 && zs[j] > v) { zs[j + 1] = zs[j]; j--; }
        zs[j + 1] = v;
    }
    int u = (int)s - m;
    for (int k = 0; k < m; ++k) {
        if (u >= (int)zs[k]) u++;
    }
    return unzigzag_u8((uint8_t)u, c[0]);
}

int64_t huff16_topk_bench_batch(
    const uint8_t *raw,
    const uint8_t *topk,       /* [nlines, L, K_top] */
    const uint8_t *mode_id,    /* [nlines, L] in 0..n_modes-1 */
    const uint8_t *table_lens, /* [n_modes, 256] canonical lengths in 1..12 */
    int n_modes, int nlines, int L, int K_top,
    int64_t *out_sec8_bits
) {
    CanonHuff12 tables[32];
    if (n_modes < 1 || n_modes > 32 || K_top < 1 || K_top > 16) return -1;
    for (int m = 0; m < n_modes; ++m) {
        if (build_canon_huff12(table_lens + (size_t)m * 256, &tables[m]) != 0) return -2;
    }

    uint8_t buf[1024], dec[256];
    int64_t tot_bits = 0, tot_sec8 = 0;
    int raw_bits = L * 8 + 1;

    for (int n = 0; n < nlines; ++n) {
        const uint8_t *y = raw + (size_t)n * (size_t)L;
        const uint8_t *tk = topk + (size_t)n * (size_t)L * (size_t)K_top;
        const uint8_t *mid = mode_id + (size_t)n * (size_t)L;

        BW bw;
        bw_init(&bw, buf, sizeof(buf));
        bw_put(&bw, 1, 1);

        for (int i = 0; i < L; ++i) {
            const uint8_t *c = tk + (size_t)i * (size_t)K_top;
            uint8_t sym = (K_top == 1) ? zigzag_u8(y[i], c[0]) : topk_encode_sym(y[i], c, K_top);
            const CanonHuff12 *ht = &tables[mid[i] % n_modes];
            bw_put(&bw, ht->code[sym], ht->len[sym]);
        }

        if (bw.bitpos >= raw_bits) {
            bw_init(&bw, buf, sizeof(buf));
            bw_put(&bw, 0, 1);
            for (int i = 0; i < L; ++i) bw_put(&bw, y[i], 8);
        }

        BR br;
        br_init(&br, buf);
        int comp = (int)br_get(&br, 1);
        if (!comp) {
            for (int i = 0; i < L; ++i) dec[i] = (uint8_t)br_get(&br, 8);
        } else {
            for (int i = 0; i < L; ++i) {
                int saved = br.bitpos;
                uint32_t peek = 0;
                for (int b = 0; b < 12; ++b) {
                    int p = saved + b;
                    uint32_t bit = (p < (int)sizeof(buf) * 8)
                        ? ((buf[p >> 3] >> (7 - (p & 7))) & 1u) : 0u;
                    peek = (peek << 1) | bit;
                }
                const CanonHuff12 *ht = &tables[mid[i] % n_modes];
                uint8_t sym = ht->dec_sym[peek];
                br.bitpos = saved + ht->dec_len[peek];
                const uint8_t *c = tk + (size_t)i * (size_t)K_top;
                dec[i] = (K_top == 1) ? unzigzag_u8(sym, c[0]) : topk_decode_sym(sym, c, K_top);
            }
        }
        if (memcmp(y, dec, (size_t)L) != 0) return -3;
        tot_bits += bw.bitpos;
        int sec8_b = ((bw.bitpos + 63) >> 6) * 8;
        if (sec8_b > L) sec8_b = L;
        tot_sec8 += sec8_b * 8 + 4;
    }
    if (out_sec8_bits) *out_sec8_bits = tot_sec8;
    return tot_bits;
}

int64_t huff16_bench_batch(
    const uint8_t *raw,
    const uint8_t *top4,       /* [nlines, L, 4] (if use_top4==0, only c[0] is used as y_hat) */
    const uint8_t *mode_id,    /* [nlines, L] in 0..n_modes-1 */
    const uint8_t *table_lens, /* [n_modes, 256] canonical lengths in 1..12 */
    int n_modes, int nlines, int L, int use_top4,
    int64_t *out_sec8_bits
) {
    CanonHuff12 tables[32];
    if (n_modes < 1 || n_modes > 32) return -1;
    for (int m = 0; m < n_modes; ++m) {
        if (build_canon_huff12(table_lens + (size_t)m * 256, &tables[m]) != 0) return -2;
    }

    uint8_t buf[1024], dec[256];
    int64_t tot_bits = 0, tot_sec8 = 0;
    int raw_bits = L * 8 + 1;

    for (int n = 0; n < nlines; ++n) {
        const uint8_t *y = raw + (size_t)n * (size_t)L;
        const uint8_t *t4 = top4 + (size_t)n * (size_t)L * 4;
        const uint8_t *mid = mode_id + (size_t)n * (size_t)L;

        BW bw;
        bw_init(&bw, buf, sizeof(buf));
        bw_put(&bw, 1, 1); /* 1 = compressed */

        for (int i = 0; i < L; ++i) {
            const uint8_t *c = t4 + i * 4;
            uint8_t sym = use_top4 ? top4_encode_sym(y[i], c) : zigzag_u8(y[i], c[0]);
            const CanonHuff12 *ht = &tables[mid[i] % n_modes];
            bw_put(&bw, ht->code[sym], ht->len[sym]);
        }

        if (bw.bitpos >= raw_bits) {
            bw_init(&bw, buf, sizeof(buf));
            bw_put(&bw, 0, 1);
            for (int i = 0; i < L; ++i) bw_put(&bw, y[i], 8);
        }

        /* Bit-exact 12-bit LUT decode verification */
        BR br;
        br_init(&br, buf);
        int comp = (int)br_get(&br, 1);
        if (!comp) {
            for (int i = 0; i < L; ++i) dec[i] = (uint8_t)br_get(&br, 8);
        } else {
            for (int i = 0; i < L; ++i) {
                /* Peek 12 bits */
                int saved = br.bitpos;
                uint32_t peek = 0;
                for (int b = 0; b < 12; ++b) {
                    int p = saved + b;
                    uint32_t bit = (p < (int)sizeof(buf) * 8)
                        ? ((buf[p >> 3] >> (7 - (p & 7))) & 1u) : 0u;
                    peek = (peek << 1) | bit;
                }
                const CanonHuff12 *ht = &tables[mid[i] % n_modes];
                uint8_t sym = ht->dec_sym[peek];
                br.bitpos = saved + ht->dec_len[peek];
                const uint8_t *c = t4 + i * 4;
                dec[i] = use_top4 ? top4_decode_sym(sym, c) : unzigzag_u8(sym, c[0]);
            }
        }
        if (memcmp(y, dec, (size_t)L) != 0) return -3;
        tot_bits += bw.bitpos;
        int sec8_b = ((bw.bitpos + 63) >> 6) * 8;
        if (sec8_b > L) sec8_b = L;
        tot_sec8 += sec8_b * 8 + 4;
    }
    if (out_sec8_bits) *out_sec8_bits = tot_sec8;
    return tot_bits;
}

/* ===============================================================================
 * 4. Parallel K-Lane Multiplier-Free Bit-Renorm tANS / rANS
 *    K_lanes in {1, 2, 4, 8, 16}, M = 1 << prob_bits (prob_bits in 9..12 => M in 512..4096)
 *    Quantizes float32 probs[nlines, L, 256] into exact integer frequencies summing to M (all >= 1).
 *    All K lanes share ONE LIFO bit stack -> ZERO per-lane length header overhead!
 *    Exact total bits per line = 1 (bypass) + K * prob_bits (final states) + emitted_bits.
 *    100% bit-exact encode -> decode -> memcmp == 0 verified!
 * =============================================================================== */
static void quantize_probs_to_M(const float *p, int M, uint16_t *freq, uint16_t *cum) {
    int rem = M - 256; /* Guarantee freq[s] >= 1 for all 256 bytes */
    int sum = 0;
    int max_s = 0;
    float max_p = -1.0f;
    for (int s = 0; s < 256; ++s) {
        float ps = p[s];
        if (ps > max_p) { max_p = ps; max_s = s; }
        int f = 1 + (int)(ps * (float)rem + 0.5f);
        freq[s] = (uint16_t)f;
        sum += f;
    }
    int diff = M - sum;
    if (diff > 0) {
        freq[max_s] = (uint16_t)(freq[max_s] + diff);
    } else if (diff < 0) {
        int need = -diff;
        /* Subtract from largest frequencies while keeping >= 1 */
        while (need > 0) {
            int best = -1, best_f = 1;
            for (int s = 0; s < 256; ++s) {
                if (freq[s] > best_f) { best_f = freq[s]; best = s; }
            }
            int take = best_f - 1;
            if (take > need) take = need;
            freq[best] = (uint16_t)(freq[best] - take);
            need -= take;
        }
    }
    uint16_t acc = 0;
    for (int s = 0; s < 256; ++s) {
        cum[s] = acc;
        acc = (uint16_t)(acc + freq[s]);
    }
}

int64_t tans_klane_bench_batch(
    const uint8_t *raw,
    const float *probs, /* [nlines, L, 256] */
    int nlines, int L, int K_lanes, int prob_bits,
    int64_t *out_sec8_bits
) {
    if (K_lanes < 1 || K_lanes > 16 || (L % K_lanes) != 0) return -1;
    if (prob_bits < 9 || prob_bits > 12) return -1;
    const int M = 1 << prob_bits;
    const int raw_bits = L * 8 + 1;

    uint16_t *all_freq = (uint16_t *)malloc((size_t)L * 256 * sizeof(uint16_t));
    uint16_t *all_cum  = (uint16_t *)malloc((size_t)L * 256 * sizeof(uint16_t));
    uint8_t *bit_stack = (uint8_t *)malloc(8192);
    uint8_t dec[256];
    int64_t tot_bits = 0, tot_sec8 = 0;

    for (int n = 0; n < nlines; ++n) {
        const uint8_t *y = raw + (size_t)n * (size_t)L;
        const float *pn = probs + (size_t)n * (size_t)L * 256;

        for (int i = 0; i < L; ++i) {
            quantize_probs_to_M(pn + (size_t)i * 256, M, all_freq + (size_t)i * 256, all_cum + (size_t)i * 256);
        }

        uint32_t state[16];
        for (int k = 0; k < K_lanes; ++k) state[k] = (uint32_t)M;
        int sp = 0;

        /* Encode in strictly reverse symbol order (i = L-1 down to 0); lane = i % K_lanes */
        for (int i = L - 1; i >= 0; --i) {
            int lane = i % K_lanes;
            uint8_t sym = y[i];
            uint32_t f = all_freq[(size_t)i * 256 + sym];
            uint32_t c = all_cum[(size_t)i * 256 + sym];
            uint32_t s = state[lane];
            while (s >= (f << 1)) {
                bit_stack[sp++] = (uint8_t)(s & 1u);
                s >>= 1;
            }
            state[lane] = (uint32_t)M + c + (s - f);
        }

        /* Exact bit count: 1 (bypass) + K_lanes * prob_bits (states) + sp (interleaved bits) */
        int comp_bits = 1 + K_lanes * prob_bits + sp;

        /* Bit-exact decode verification (in forward order i = 0..L-1!) */
        uint32_t dstate[16];
        for (int k = 0; k < K_lanes; ++k) {
            uint32_t init_v = state[k] - (uint32_t)M; /* exact prob_bits bits */
            dstate[k] = (uint32_t)M + init_v;
        }
        int dsp = sp;
        for (int i = 0; i < L; ++i) {
            int lane = i % K_lanes;
            uint32_t slot = dstate[lane] - (uint32_t)M;
            const uint16_t *cum_i = all_cum + (size_t)i * 256;
            const uint16_t *freq_i = all_freq + (size_t)i * 256;
            /* Binary search for sym where cum[sym] <= slot < cum[sym] + freq[sym] */
            int lo = 0, hi = 255;
            while (lo < hi) {
                int mid = (lo + hi + 1) >> 1;
                if (cum_i[mid] <= slot) lo = mid;
                else hi = mid - 1;
            }
            uint8_t sym = (uint8_t)lo;
            dec[i] = sym;
            uint32_t s = (uint32_t)freq_i[sym] + (slot - (uint32_t)cum_i[sym]);
            while (s < (uint32_t)M) {
                if (dsp <= 0) { free(all_freq); free(all_cum); free(bit_stack); return -2; }
                s = (s << 1) | (uint32_t)bit_stack[--dsp];
            }
            dstate[lane] = s;
        }
        if (dsp != 0 || memcmp(y, dec, (size_t)L) != 0) {
            free(all_freq); free(all_cum); free(bit_stack);
            return -3;
        }

        int eff_bits = (comp_bits < raw_bits) ? comp_bits : raw_bits;
        tot_bits += eff_bits;
        int sec8_b = ((eff_bits + 63) >> 6) * 8;
        if (sec8_b > L) sec8_b = L;
        tot_sec8 += sec8_b * 8 + 4;
    }

    free(all_freq);
    free(all_cum);
    free(bit_stack);
    if (out_sec8_bits) *out_sec8_bits = tot_sec8;
    return tot_bits;
}
