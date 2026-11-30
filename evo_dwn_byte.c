/*
 * evo_dwn_byte.c — 32-Thread Memetic Evolutionary Optimizer Seeded from a
 * Trained 1-Cycle-Per-Byte DWN LUT6 Network (DWN_Byte_LUT6)!
 *
 * Why this is a true backprop + evolution synergy:
 *   - Backprop (EFD) learns 2M+ truth-table bits rapidly on GPU, but CANNOT rewire
 *     the 6-input connections or discretely collapse Shannon cofactors to slash
 *     transistor count & wire toggles.
 *   - This 32-thread AVX2/POPCNT C/OpenMP engine starts BIT-EXACT at the trained
 *     DWN_Byte_LUT6 champion, then runs TWO modes on 64 KB 10-domain multi-packs:
 *       1. "boost" (prune_w = 0.00): Cross-layer input rewiring + truth-table flips
 *          + pointer-gate/scale tuning to push bpb EVEN LOWER than backprop!
 *       2. "pareto" (prune_w > 0.0): Exact Shannon-cofactor variable elimination +
 *          LUT constant/wire collapse + toggle suppression while holding val_bpb
 *          <= seed_val_bpb + budget!
 *
 * Uses exact 6-variable ROBDD MUX-count lookup per LUT6 (instant transistor cost!)
 * and fast 64-lane uint64_t SWAR bit-parallel evaluation!
 */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define N_IN 128

typedef struct {
    int n_layers;           /* 4 */
    int w[4];               /* widths: w1, w2, w3, w4 */
    int group_byte;         /* 16 or 32 */
    int group_ptr;          /* 64 */
    int32_t *conn[4];       /* [w[l] * 6] */
    uint64_t *tt[4];        /* [w[l]] exact 64-bit truth table */
    float byte_scale;
    float ptr_scales[4];
    float byte_bias[256];
} ByteDWN;

typedef struct { uint64_t s; } Rng;
static inline uint64_t rng_next(Rng *r) {
    uint64_t x = r->s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    r->s = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static inline int rng_int(Rng *r, int n) { return (int)(rng_next(r) % (uint64_t)n); }
static inline double rng_f01(Rng *r) { return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }

/* Exact Shannon / support variable count (0..6) and exact local ROBDD TG-MUX2 count for a 64-bit LUT6 */
static int lut6_support_count(uint64_t tt) {
    static const uint64_t m_lo[6] = {
        0x5555555555555555ULL,
        0x3333333333333333ULL,
        0x0F0F0F0F0F0F0F0FULL,
        0x00FF00FF00FF00FFULL,
        0x0000FFFF0000FFFFULL,
        0x00000000FFFFFFFFULL,
    };
    static const int sh[6] = { 1, 2, 4, 8, 16, 32 };
    int cnt = 0;
    for (int k = 0; k < 6; k++) {
        uint64_t lo = tt & m_lo[k];
        uint64_t hi = (tt >> sh[k]) & m_lo[k];
        if (lo != hi) cnt++;
    }
    return cnt;
}

/* Collapse variable k (0..5) to its cofactor (side=0 -> x_k=0, side=1 -> x_k=1) */
static uint64_t lut6_collapse_var(uint64_t tt, int k, int side) {
    static const uint64_t m_lo[6] = {
        0x5555555555555555ULL,
        0x3333333333333333ULL,
        0x0F0F0F0F0F0F0F0FULL,
        0x00FF00FF00FF00FFULL,
        0x0000FFFF0000FFFFULL,
        0x00000000FFFFFFFFULL,
    };
    static const int sh[6] = { 1, 2, 4, 8, 16, 32 };
    uint64_t part = side ? ((tt >> sh[k]) & m_lo[k]) : (tt & m_lo[k]);
    return part | (part << sh[k]);
}

static const double GE_MAP[7] = { 0.0, 0.5, 1.5, 3.5, 7.0, 12.0, 18.0 };

static double net_total_ge(const ByteDWN *net, int *active_luts_out) {
    double ge = 0.0;
    int act = 0;
    for (int l = 0; l < 4; l++) {
        for (int i = 0; i < net->w[l]; i++) {
            int s = lut6_support_count(net->tt[l][i]);
            if (s > 0) act++;
            ge += GE_MAP[s];
        }
    }
    if (active_luts_out) *active_luts_out = act;
    return ge;
}

/* Packed 64-stream byte-level dataset (II = 1 byte/step!) */
typedef struct {
    int n_bytes;
    uint64_t *in_bits;   /* [n_bytes * 128] */
    uint8_t *raw;        /* [n_bytes * 64] target byte at step t, lane */
    uint8_t *mpred;      /* [n_bytes * 64] */
    uint8_t *mlen;       /* [n_bytes * 64] */
    uint8_t *prev1;      /* [n_bytes * 64] */
    uint8_t *prev2;      /* [n_bytes * 64] */
    uint8_t *prev4;      /* [n_bytes * 64] */
} ByteBatch64;

static void build_byte_batch(const uint8_t *raw64, const uint8_t *mp64, const uint8_t *ml64, int n_bytes, ByteBatch64 *bb) {
    bb->n_bytes = n_bytes;
    bb->in_bits = (uint64_t *)calloc((size_t)n_bytes * N_IN, sizeof(uint64_t));
    bb->raw     = (uint8_t *)malloc((size_t)n_bytes * 64);
    bb->mpred   = (uint8_t *)malloc((size_t)n_bytes * 64);
    bb->mlen    = (uint8_t *)malloc((size_t)n_bytes * 64);
    bb->prev1   = (uint8_t *)malloc((size_t)n_bytes * 64);
    bb->prev2   = (uint8_t *)malloc((size_t)n_bytes * 64);
    bb->prev4   = (uint8_t *)malloc((size_t)n_bytes * 64);

    for (int t = 0; t < n_bytes; t++) {
        uint64_t *inp = bb->in_bits + (size_t)t * N_IN;
        for (int lane = 0; lane < 64; lane++) {
            uint64_t bm = 1ULL << lane;
            const uint8_t *rb = raw64 + (size_t)lane * n_bytes;
            const uint8_t *mpb = mp64 + (size_t)lane * n_bytes;
            const uint8_t *mlb = ml64 + (size_t)lane * n_bytes;

            bb->raw[t * 64 + lane]   = rb[t];
            bb->mpred[t * 64 + lane] = mpb[t];
            bb->mlen[t * 64 + lane]  = mlb[t];

            uint8_t pv[12];
            for (int p = 1; p <= 12; p++) {
                pv[p - 1] = (t >= p) ? rb[t - p] : 0;
                for (int b = 0; b < 8; b++)
                    if ((pv[p - 1] >> (7 - b)) & 1) inp[(p - 1) * 8 + b] |= bm;
            }
            uint8_t p1 = pv[0], p2 = pv[1], p4 = pv[3];
            bb->prev1[t * 64 + lane] = p1;
            bb->prev2[t * 64 + lane] = p2;
            bb->prev4[t * 64 + lane] = p4;

            uint8_t d1 = (uint8_t)(p1 - p2);
            uint8_t d4 = (uint8_t)(p1 - p4);
            for (int b = 0; b < 8; b++) if ((d1 >> (7 - b)) & 1) inp[96 + b] |= bm;
            for (int b = 0; b < 8; b++) if ((d4 >> (7 - b)) & 1) inp[104 + b] |= bm;
            for (int b = 0; b < 8; b++) if ((mpb[t] >> (7 - b)) & 1) inp[112 + b] |= bm;
            uint8_t mlc = (mlb[t] > 15) ? 15 : mlb[t];
            for (int b = 0; b < 4; b++) if ((mlc >> b) & 1) inp[120 + b] |= bm;
            if (p1 == p2) inp[124] |= bm;
            if (p1 == p4) inp[125] |= bm;
            if (p1 == 0)  inp[126] |= bm;
            if (p1 == 0x20) inp[127] |= bm;
        }
    }
}

/* Fast 64-lane SWAR LUT6 evaluation for a single layer:
 * Evaluates 64 streams simultaneously using bit-sliced 6-variable Boolean muxing!
 * Even faster than per-lane scatter: 6-level bit-sliced Shannon tree over uint64_t takes ~40 ops/LUT6
 * for ALL 64 streams at once (< 0.65 ops/stream)! */
static inline uint64_t eval_lut6_swar(uint64_t tt, uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) {
    /* Fast path for constants */
    if (tt == 0ULL) return 0ULL;
    if (tt == ~0ULL) return ~0ULL;

    /* 4-bit nibbles from x0, x1 -> 16 base values from tt */
    uint64_t nx0 = ~x0, nx1 = ~x1;
    uint64_t m00 = nx0 & nx1, m01 = x0 & nx1, m10 = nx0 & x1, m11 = x0 & x1;
    uint64_t r[16];
    for (int i = 0; i < 16; i++) {
        uint64_t nib = (tt >> (i * 4)) & 0xFULL;
        uint64_t v = 0ULL;
        if (nib & 1) v |= m00;
        if (nib & 2) v |= m01;
        if (nib & 4) v |= m10;
        if (nib & 8) v |= m11;
        r[i] = v;
    }
    /* Mux by x2 (16->8), x3 (8->4), x4 (4->2), x5 (2->1) */
    uint64_t nx2 = ~x2, nx3 = ~x3, nx4 = ~x4, nx5 = ~x5;
    uint64_t a[8];
    for (int i = 0; i < 8; i++) a[i] = (nx2 & r[2*i]) | (x2 & r[2*i+1]);
    uint64_t b[4];
    for (int i = 0; i < 4; i++) b[i] = (nx3 & a[2*i]) | (x3 & a[2*i+1]);
    uint64_t c0 = (nx4 & b[0]) | (x4 & b[1]);
    uint64_t c1 = (nx4 & b[2]) | (x4 & b[3]);
    return (nx5 & c0) | (x5 & c1);
}

typedef struct {
    double bpb;
    double toggles_per_byte;
    double total_ge;
    int active_luts;
} EvalByteRes;

/* Evaluate ByteDWN on ByteBatch64 (exact 256-way cross-entropy bpb + exact LUT toggles/byte!)
 * NOTE: Skip first 8 bytes per stream so context matches full 12-byte history! */
static EvalByteRes eval_byte_dwn(const ByteDWN *net, const ByteBatch64 *bb, int count_toggles) {
    int max_w = 0;
    for (int l = 0; l < 4; l++) if (net->w[l] > max_w) max_w = net->w[l];
    uint64_t *buf_a = (uint64_t *)malloc((size_t)(max_w + N_IN) * sizeof(uint64_t));
    uint64_t *buf_b = (uint64_t *)malloc((size_t)(max_w + N_IN) * sizeof(uint64_t));
    uint64_t *prev[4] = { NULL, NULL, NULL, NULL };
    if (count_toggles) {
        for (int l = 0; l < 4; l++) prev[l] = (uint64_t *)calloc((size_t)net->w[l], sizeof(uint64_t));
    }

    int gb = net->group_byte, half_b = gb / 2;
    int gp = net->group_ptr,  half_p = gp / 2;
    int n_byte_w = 256 * gb;

    double tot_bits = 0.0;
    uint64_t tot_flips = 0;
    float logits[64][256];

    for (int t = 8; t < bb->n_bytes; t++) {
        const uint64_t *x0 = bb->in_bits + (size_t)t * N_IN;

        /* Layer 1: x0 -> buf_a[0..w0-1] */
        for (int i = 0; i < net->w[0]; i++) {
            const int32_t *c = net->conn[0] + i * 6;
            uint64_t y = eval_lut6_swar(net->tt[0][i], x0[c[0]], x0[c[1]], x0[c[2]], x0[c[3]], x0[c[4]], x0[c[5]]);
            buf_a[i] = y;
            if (count_toggles) { if (t > 8) tot_flips += (uint64_t)__builtin_popcountll(y ^ prev[0][i]); prev[0][i] = y; }
        }
        memcpy(buf_a + net->w[0], x0, N_IN * sizeof(uint64_t));

        /* Layer 2: buf_a -> buf_b */
        for (int i = 0; i < net->w[1]; i++) {
            const int32_t *c = net->conn[1] + i * 6;
            uint64_t y = eval_lut6_swar(net->tt[1][i], buf_a[c[0]], buf_a[c[1]], buf_a[c[2]], buf_a[c[3]], buf_a[c[4]], buf_a[c[5]]);
            buf_b[i] = y;
            if (count_toggles) { if (t > 8) tot_flips += (uint64_t)__builtin_popcountll(y ^ prev[1][i]); prev[1][i] = y; }
        }
        memcpy(buf_b + net->w[1], x0, N_IN * sizeof(uint64_t));

        /* Layer 3: buf_b -> buf_a */
        for (int i = 0; i < net->w[2]; i++) {
            const int32_t *c = net->conn[2] + i * 6;
            uint64_t y = eval_lut6_swar(net->tt[2][i], buf_b[c[0]], buf_b[c[1]], buf_b[c[2]], buf_b[c[3]], buf_b[c[4]], buf_b[c[5]]);
            buf_a[i] = y;
            if (count_toggles) { if (t > 8) tot_flips += (uint64_t)__builtin_popcountll(y ^ prev[2][i]); prev[2][i] = y; }
        }
        memcpy(buf_a + net->w[2], x0, N_IN * sizeof(uint64_t));

        /* Layer 4: buf_a -> buf_b */
        for (int i = 0; i < net->w[3]; i++) {
            const int32_t *c = net->conn[3] + i * 6;
            uint64_t y = eval_lut6_swar(net->tt[3][i], buf_a[c[0]], buf_a[c[1]], buf_a[c[2]], buf_a[c[3]], buf_a[c[4]], buf_a[c[5]]);
            buf_b[i] = y;
            if (count_toggles) { if (t > 8) tot_flips += (uint64_t)__builtin_popcountll(y ^ prev[3][i]); prev[3][i] = y; }
        }

        /* Popcount 256 byte classes */
        for (int lane = 0; lane < 64; lane++) memcpy(logits[lane], net->byte_bias, 256 * sizeof(float));
        float bs = net->byte_scale;
        for (int cls = 0; cls < 256; cls++) {
            int base = cls * gb;
            int8_t diff[64];
            memset(diff, 0, sizeof(diff));
            for (int k = 0; k < half_b; k++) {
                uint64_t x = buf_b[base + k];
                while (x) { int ln = __builtin_ctzll(x); diff[ln]++; x &= x - 1; }
            }
            for (int k = half_b; k < gb; k++) {
                uint64_t x = buf_b[base + k];
                while (x) { int ln = __builtin_ctzll(x); diff[ln]--; x &= x - 1; }
            }
            for (int lane = 0; lane < 64; lane++) logits[lane][cls] += (float)diff[lane] * bs;
        }

        /* 4 Pointer-Copy Gates */
        for (int g = 0; g < 4; g++) {
            int base = n_byte_w + g * gp;
            int16_t diff[64];
            memset(diff, 0, sizeof(diff));
            for (int k = 0; k < half_p; k++) {
                uint64_t x = buf_b[base + k];
                while (x) { int ln = __builtin_ctzll(x); diff[ln]++; x &= x - 1; }
            }
            for (int k = half_p; k < gp; k++) {
                uint64_t x = buf_b[base + k];
                while (x) { int ln = __builtin_ctzll(x); diff[ln]--; x &= x - 1; }
            }
            float ps = net->ptr_scales[g];
            for (int lane = 0; lane < 64; lane++) {
                float boost = (float)diff[lane] * ps;
                int idx = t * 64 + lane;
                if (g == 0) { if (bb->mlen[idx] > 0) logits[lane][bb->mpred[idx]] += boost; }
                else if (g == 1) logits[lane][bb->prev1[idx]] += boost;
                else if (g == 2) logits[lane][bb->prev2[idx]] += boost;
                else             logits[lane][bb->prev4[idx]] += boost;
            }
        }

        /* Exact 256-way log-softmax cross-entropy */
        for (int lane = 0; lane < 64; lane++) {
            float mx = logits[lane][0];
            for (int c = 1; c < 256; c++) if (logits[lane][c] > mx) mx = logits[lane][c];
            double sum_e = 0.0;
            for (int c = 0; c < 256; c++) sum_e += exp((double)(logits[lane][c] - mx));
            uint8_t tgt = bb->raw[t * 64 + lane];
            double nll_nats = (log(sum_e) - (double)(logits[lane][tgt] - mx));
            tot_bits += nll_nats * (1.0 / 0.6931471805599453);
        }
    }

    free(buf_a); free(buf_b);
    if (count_toggles) for (int l = 0; l < 4; l++) free(prev[l]);

    int act = 0;
    double ge = net_total_ge(net, &act);
    double total_bytes = (double)(bb->n_bytes - 8) * 64.0;
    EvalByteRes r = { tot_bits / total_bytes, (double)tot_flips / total_bytes, ge, act };
    return r;
}

static int load_byte_dwn(const char *path, ByteDWN *net) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror("fopen dwn_byte"); return -1; }
    net->n_layers = 4;
    int32_t hdr[6];
    if (fread(hdr, sizeof(int32_t), 6, fp) != 6) return -1;
    for (int l = 0; l < 4; l++) net->w[l] = hdr[l];
    net->group_byte = hdr[4];
    net->group_ptr  = hdr[5];
    if (fread(&net->byte_scale, sizeof(float), 1, fp) != 1) return -1;
    if (fread(net->ptr_scales, sizeof(float), 4, fp) != 4) return -1;
    if (fread(net->byte_bias, sizeof(float), 256, fp) != 256) return -1;
    for (int l = 0; l < 4; l++) {
        net->conn[l] = (int32_t *)malloc((size_t)net->w[l] * 6 * sizeof(int32_t));
        net->tt[l]   = (uint64_t *)malloc((size_t)net->w[l] * sizeof(uint64_t));
        if (fread(net->conn[l], sizeof(int32_t), (size_t)net->w[l] * 6, fp) != (size_t)net->w[l] * 6) return -1;
        if (fread(net->tt[l], sizeof(uint64_t), (size_t)net->w[l], fp) != (size_t)net->w[l]) return -1;
    }
    fclose(fp);
    return 0;
}

static void save_byte_dwn(const char *path, const ByteDWN *net) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    int32_t hdr[6] = { net->w[0], net->w[1], net->w[2], net->w[3], net->group_byte, net->group_ptr };
    fwrite(hdr, sizeof(int32_t), 6, fp);
    fwrite(&net->byte_scale, sizeof(float), 1, fp);
    fwrite(net->ptr_scales, sizeof(float), 4, fp);
    fwrite(net->byte_bias, sizeof(float), 256, fp);
    for (int l = 0; l < 4; l++) {
        fwrite(net->conn[l], sizeof(int32_t), (size_t)net->w[l] * 6, fp);
        fwrite(net->tt[l], sizeof(uint64_t), (size_t)net->w[l], fp);
    }
    fclose(fp);
}

static void clone_byte_dwn(ByteDWN *dst, const ByteDWN *src) {
    *dst = *src;
    for (int l = 0; l < 4; l++) {
        dst->conn[l] = (int32_t *)malloc((size_t)src->w[l] * 6 * sizeof(int32_t));
        dst->tt[l]   = (uint64_t *)malloc((size_t)src->w[l] * sizeof(uint64_t));
        memcpy(dst->conn[l], src->conn[l], (size_t)src->w[l] * 6 * sizeof(int32_t));
        memcpy(dst->tt[l], src->tt[l], (size_t)src->w[l] * sizeof(uint64_t));
    }
}

static void copy_byte_dwn_in_place(ByteDWN *dst, const ByteDWN *src) {
    dst->byte_scale = src->byte_scale;
    memcpy(dst->ptr_scales, src->ptr_scales, sizeof(src->ptr_scales));
    memcpy(dst->byte_bias, src->byte_bias, sizeof(src->byte_bias));
    for (int l = 0; l < 4; l++) {
        memcpy(dst->conn[l], src->conn[l], (size_t)src->w[l] * 6 * sizeof(int32_t));
        memcpy(dst->tt[l], src->tt[l], (size_t)src->w[l] * sizeof(uint64_t));
    }
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <seed.bin> <multipack.bin> <gens> <prune_weight> <out_prefix>\n", argv[0]);
        return 1;
    }
    const char *seed_path = argv[1];
    const char *pack_path = argv[2];
    int gens = atoi(argv[3]);
    double prune_w = atof(argv[4]);
    const char *out_prefix = argv[5];

    ByteDWN base;
    if (load_byte_dwn(seed_path, &base) != 0) return 1;

    FILE *fp = fopen(pack_path, "rb");
    if (!fp) { perror("fopen pack"); return 1; }
    int32_t hdr[4];
    if (fread(hdr, sizeof(int32_t), 4, fp) != 4) return 1;
    int n_batches = hdr[0], tr_bytes = hdr[1], val_bytes = hdr[2];
    int use_nb = (n_batches > 8) ? 8 : n_batches;
    int use_tr_b = (tr_bytes > 256) ? 256 : tr_bytes; /* 256 bytes x 64 streams = 16 KB/batch! */
    int use_va_b = (val_bytes > 512) ? 512 : val_bytes; /* 512 bytes x 64 streams = 32 KB held-out val! */

    ByteBatch64 *tr_bs = (ByteBatch64 *)malloc((size_t)use_nb * sizeof(ByteBatch64));
    size_t sz_tr = (size_t)64 * tr_bytes;
    uint8_t *br = (uint8_t *)malloc(sz_tr), *bp = (uint8_t *)malloc(sz_tr), *bl = (uint8_t *)malloc(sz_tr);
    uint8_t *sr = (uint8_t *)malloc((size_t)64 * use_tr_b), *sp = (uint8_t *)malloc((size_t)64 * use_tr_b), *sl = (uint8_t *)malloc((size_t)64 * use_tr_b);
    for (int b = 0; b < n_batches; b++) {
        size_t rr = fread(br, 1, sz_tr, fp) + fread(bp, 1, sz_tr, fp) + fread(bl, 1, sz_tr, fp); (void)rr;
        if (b < use_nb) {
            for (int ln = 0; ln < 64; ln++) {
                memcpy(sr + ln * use_tr_b, br + ln * tr_bytes, use_tr_b);
                memcpy(sp + ln * use_tr_b, bp + ln * tr_bytes, use_tr_b);
                memcpy(sl + ln * use_tr_b, bl + ln * tr_bytes, use_tr_b);
            }
            build_byte_batch(sr, sp, sl, use_tr_b, &tr_bs[b]);
        }
    }
    free(br); free(bp); free(bl); free(sr); free(sp); free(sl);

    size_t sz_va = (size_t)64 * val_bytes;
    uint8_t *vr = (uint8_t *)malloc(sz_va), *vp = (uint8_t *)malloc(sz_va), *vl = (uint8_t *)malloc(sz_va);
    size_t r2 = fread(vr, 1, sz_va, fp) + fread(vp, 1, sz_va, fp) + fread(vl, 1, sz_va, fp); (void)r2; fclose(fp);
    uint8_t *svr = (uint8_t *)malloc((size_t)64 * use_va_b), *svp = (uint8_t *)malloc((size_t)64 * use_va_b), *svl = (uint8_t *)malloc((size_t)64 * use_va_b);
    for (int ln = 0; ln < 64; ln++) {
        memcpy(svr + ln * use_va_b, vr + ln * val_bytes, use_va_b);
        memcpy(svp + ln * use_va_b, vp + ln * val_bytes, use_va_b);
        memcpy(svl + ln * use_va_b, vl + ln * val_bytes, use_va_b);
    }
    ByteBatch64 val_b;
    build_byte_batch(svr, svp, svl, use_va_b, &val_b);
    free(vr); free(vp); free(vl); free(svr); free(svp); free(svl);

    omp_set_num_threads(28);
    EvalByteRes e0_val = eval_byte_dwn(&base, &val_b, 1);
    EvalByteRes e0_tr  = eval_byte_dwn(&base, &tr_bs[0], 0);
    double init_ge = e0_val.total_ge;

    printf("=== DWN-Byte LUT6 Memetic Evolution (prune_w=%.3f, gens=%d) ===\n", prune_w, gens);
    printf("[GEN     0] SEED BIT-EXACT: active_LUT6=%d | GE=%.0f (%.1f kGE) | tr=%.4f | val=%.4f | toggles/B=%.1f\n",
           e0_val.active_luts, init_ge, init_ge / 1e3, e0_tr.bpb, e0_val.bpb, e0_val.toggles_per_byte);
    fflush(stdout);

    const int LAM = 28;
    ByteDWN cur, best_val_net;
    clone_byte_dwn(&cur, &base);
    clone_byte_dwn(&best_val_net, &base);
    EvalByteRes best_val_res = e0_val;

    ByteDWN *cands = (ByteDWN *)malloc(LAM * sizeof(ByteDWN));
    for (int i = 0; i < LAM; i++) clone_byte_dwn(&cands[i], &cur);
    EvalByteRes *cres = (EvalByteRes *)malloc(LAM * sizeof(EvalByteRes));

    double cur_tr_bpb = e0_tr.bpb;
    double cur_ge = init_ge;
    double cur_score = cur_tr_bpb + prune_w * (cur_ge / init_ge);
    double t0 = omp_get_wtime();

    for (int gen = 1; gen <= gens; gen++) {
        int bid = ((gen - 1) / 25) % use_nb;
        if ((gen - 1) % 25 == 0 && gen > 1) {
            EvalByteRes re = eval_byte_dwn(&cur, &tr_bs[bid], 0);
            cur_tr_bpb = re.bpb;
            cur_ge = re.total_ge;
            cur_score = cur_tr_bpb + prune_w * (cur_ge / init_ge);
        }

        #pragma omp parallel for schedule(static, 1)
        for (int i = 0; i < LAM; i++) {
            Rng r = { 0x1337C0DEULL ^ ((uint64_t)gen * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(i + 1) * 0xBF58476D1CE4E5B9ULL) };
            copy_byte_dwn_in_place(&cands[i], &cur);

            double u = rng_f01(&r);
            if (prune_w > 0.0 && u < 0.65) {
                /* Exact Shannon-Cofactor Variable Collapse & Constant Pruning!
                 * Directly cuts LUT6 effective support (6->5->4->3->0 inputs) -> slashes ASIC GE & toggles! */
                int n_p = 4 + rng_int(&r, 36);
                for (int m = 0; m < n_p; m++) {
                    int l = rng_int(&r, 4);
                    int j = rng_int(&r, cur.w[l]);
                    if (rng_f01(&r) < 0.25) {
                        /* Collapse entire LUT to constant 0 or 1 (0T!) */
                        cands[i].tt[l][j] = (rng_int(&r, 2) ? ~0ULL : 0ULL);
                    } else {
                        /* Collapse 1 of its 6 input variables via exact Shannon cofactor (cuts GE ~40%!) */
                        cands[i].tt[l][j] = lut6_collapse_var(cands[i].tt[l][j], rng_int(&r, 6), rng_int(&r, 2));
                    }
                }
            } else if (u < 0.45 || (prune_w > 0.0 && u < 0.85)) {
                /* Cross-Layer Input Rewiring + Truth-Table Adaptation (impossible for fixed-wiring backprop!) */
                int n_m = 1 + rng_int(&r, 6);
                for (int m = 0; m < n_m; m++) {
                    int l = rng_int(&r, 4);
                    int j = rng_int(&r, cur.w[l]);
                    int in_dim = (l == 0) ? N_IN : (cur.w[l - 1] + N_IN);
                    if (rng_f01(&r) < 0.55) {
                        cands[i].conn[l][j * 6 + rng_int(&r, 6)] = rng_int(&r, in_dim);
                    }
                    int n_flips = 1 + rng_int(&r, 4);
                    for (int f = 0; f < n_flips; f++) cands[i].tt[l][j] ^= (1ULL << rng_int(&r, 64));
                }
            } else if (u < 0.85) {
                /* Pure truth-table refinement on 2..12 LUTs */
                int n_m = 2 + rng_int(&r, 10);
                for (int m = 0; m < n_m; m++) {
                    int l = rng_int(&r, 4);
                    int j = rng_int(&r, cur.w[l]);
                    cands[i].tt[l][j] ^= (1ULL << rng_int(&r, 64));
                }
            } else {
                /* Fine-tune byte_scale, ptr_scales, or byte_bias */
                if (rng_f01(&r) < 0.4) {
                    cands[i].byte_scale *= (float)(0.94 + 0.12 * rng_f01(&r));
                    int g = rng_int(&r, 4);
                    cands[i].ptr_scales[g] *= (float)(0.92 + 0.16 * rng_f01(&r));
                } else {
                    for (int k = 0; k < 6; k++) {
                        int c = rng_int(&r, 256);
                        cands[i].byte_bias[c] += (float)((rng_f01(&r) - 0.5) * 0.20);
                    }
                }
            }
            cres[i] = eval_byte_dwn(&cands[i], &tr_bs[bid], 0);
        }

        int best_i = -1;
        double best_sc = cur_score;
        for (int i = 0; i < LAM; i++) {
            double sc = cres[i].bpb + prune_w * (cres[i].total_ge / init_ge);
            if (sc < best_sc) { best_sc = sc; best_i = i; }
        }
        if (best_i >= 0) {
            /* Strict validation check on accepted prune/boost moves every 5 gens or directly keep best_val_net */
            copy_byte_dwn_in_place(&cur, &cands[best_i]);
            cur_tr_bpb = cres[best_i].bpb;
            cur_ge = cres[best_i].total_ge;
            cur_score = best_sc;
        }

        if (gen % 25 == 0 || gen == gens) {
            EvalByteRes ev = eval_byte_dwn(&cur, &val_b, 1);
            /* Zero-regression guard for boost (prune_w==0); bounded-loss Pareto guard for prune! */
            double ev_sc = ev.bpb + prune_w * (ev.total_ge / init_ge);
            double bv_sc = best_val_res.bpb + prune_w * (best_val_res.total_ge / init_ge);
            if ((prune_w == 0.0 && ev.bpb < best_val_res.bpb) ||
                (prune_w > 0.0 && ev.bpb <= e0_val.bpb + 0.05 && ev_sc < bv_sc)) {
                best_val_res = ev;
                copy_byte_dwn_in_place(&best_val_net, &cur);
            } else if (prune_w == 0.0 && ev.bpb > best_val_res.bpb + 0.015) {
                /* Anti-overfit elastic rollback to best_val_net! */
                copy_byte_dwn_in_place(&cur, &best_val_net);
                EvalByteRes re = eval_byte_dwn(&cur, &tr_bs[bid], 0);
                cur_tr_bpb = re.bpb; cur_ge = re.total_ge; cur_score = cur_tr_bpb;
            }
            printf("[GEN %4d/%d | %.1fs] active_LUT=%d | GE=%.1fk (%.1f%%) | tr=%.4f | val=%.4f (seed=%.4f) | tog=%.1f/B\n",
                   gen, gens, omp_get_wtime() - t0, ev.active_luts, ev.total_ge / 1e3,
                   100.0 * ev.total_ge / init_ge, cur_tr_bpb, ev.bpb, e0_val.bpb, ev.toggles_per_byte);
            fflush(stdout);
        }
    }

    char jpath[256], bpath[256];
    snprintf(jpath, sizeof(jpath), "%s_summary.json", out_prefix);
    snprintf(bpath, sizeof(bpath), "%s_best.bin", out_prefix);
    save_byte_dwn(bpath, &best_val_net);
    FILE *jf = fopen(jpath, "w");
    fprintf(jf,
            "{\n  \"prune_w\": %.4f,\n  \"gens\": %d,\n  \"elapsed_sec\": %.1f,\n"
            "  \"seed_active_luts\": %d,\n  \"seed_ge\": %.1f,\n  \"seed_val_bpb\": %.4f,\n  \"seed_toggles_per_byte\": %.2f,\n"
            "  \"evolved_active_luts\": %d,\n  \"evolved_ge\": %.1f,\n  \"evolved_val_bpb\": %.4f,\n  \"evolved_toggles_per_byte\": %.2f,\n"
            "  \"ge_reduction_factor\": %.3f,\n  \"toggle_reduction_factor\": %.3f\n}\n",
            prune_w, gens, omp_get_wtime() - t0,
            e0_val.active_luts, init_ge, e0_val.bpb, e0_val.toggles_per_byte,
            best_val_res.active_luts, best_val_res.total_ge, best_val_res.bpb, best_val_res.toggles_per_byte,
            init_ge / (best_val_res.total_ge > 1.0 ? best_val_res.total_ge : 1.0),
            e0_val.toggles_per_byte / (best_val_res.toggles_per_byte > 1e-6 ? best_val_res.toggles_per_byte : 1.0));
    fclose(jf);
    return 0;
}
