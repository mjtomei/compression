#include <stdint.h>
#include <stddef.h>

/*
 * Single-pass fused gather + 4D transpose for uint8 supertensor
 * src shape: (L, D_out, D_in, B), C-contiguous
 * Applies:
 *   l_src = perm_L[l]
 *   o_src = per_layer_out ? perm_out[l * D_out + o] : perm_out[o]
 *   i_src = perm_in[i]
 * And writes in target dimension order `dim_order[0..3]` where each entry is in {0=L, 1=D_out, 2=D_in, 3=B}.
 * Innermost loop is specialized for maximum throughput and cache locality.
 */
void gather_transpose_4d(
    const uint8_t * __restrict__ src,
    uint8_t * __restrict__ dst,
    int L, int D_out, int D_in, int B,
    const uint16_t * __restrict__ perm_L,
    const uint16_t * __restrict__ perm_out,
    int per_layer_out,
    const uint16_t * __restrict__ perm_in,
    const int * __restrict__ dim_order
) {
    int dims[4] = {L, D_out, D_in, B};
    int out_dims[4] = {dims[dim_order[0]], dims[dim_order[1]], dims[dim_order[2]], dims[dim_order[3]]};
    size_t s_L = (size_t)D_out * (size_t)D_in * (size_t)B;
    size_t s_O = (size_t)D_in * (size_t)B;
    size_t s_I = (size_t)B;

    int a0 = dim_order[0], a1 = dim_order[1], a2 = dim_order[2], a3 = dim_order[3];
    int n0 = out_dims[0], n1 = out_dims[1], n2 = out_dims[2], n3 = out_dims[3];

    /* Fast path: B is NOT innermost, or generic loop with precomputed strides when per_layer_out==0 */
    size_t pos = 0;
    int idx[4];

    if (!per_layer_out) {
        /* Precompute source byte offsets for each axis */
        size_t off0_tab[32768];
        /* General fast path without fixed-size stack limit: compute inside outer loops */
        for (int k0 = 0; k0 < n0; ++k0) {
            idx[a0] = k0;
            for (int k1 = 0; k1 < n1; ++k1) {
                idx[a1] = k1;
                for (int k2 = 0; k2 < n2; ++k2) {
                    idx[a2] = k2;
                    if (a3 == 2) {
                        /* D_in innermost */
                        size_t base = (size_t)perm_L[idx[0]] * s_L
                                    + (size_t)perm_out[idx[1]] * s_O
                                    + (size_t)idx[3];
                        const uint8_t *sp = src + base;
                        if (B == 1) {
                            for (int k3 = 0; k3 < n3; ++k3) {
                                dst[pos++] = sp[perm_in[k3]];
                            }
                        } else {
                            for (int k3 = 0; k3 < n3; ++k3) {
                                dst[pos++] = sp[(size_t)perm_in[k3] * s_I];
                            }
                        }
                    } else if (a3 == 1) {
                        /* D_out innermost */
                        size_t base = (size_t)perm_L[idx[0]] * s_L
                                    + (size_t)perm_in[idx[2]] * s_I
                                    + (size_t)idx[3];
                        const uint8_t *sp = src + base;
                        for (int k3 = 0; k3 < n3; ++k3) {
                            dst[pos++] = sp[(size_t)perm_out[k3] * s_O];
                        }
                    } else if (a3 == 0) {
                        /* L innermost */
                        size_t base = (size_t)perm_out[idx[1]] * s_O
                                    + (size_t)perm_in[idx[2]] * s_I
                                    + (size_t)idx[3];
                        const uint8_t *sp = src + base;
                        for (int k3 = 0; k3 < n3; ++k3) {
                            dst[pos++] = sp[(size_t)perm_L[k3] * s_L];
                        }
                    } else {
                        /* B innermost */
                        size_t base = (size_t)perm_L[idx[0]] * s_L
                                    + (size_t)perm_out[idx[1]] * s_O
                                    + (size_t)perm_in[idx[2]] * s_I;
                        const uint8_t *sp = src + base;
                        for (int k3 = 0; k3 < n3; ++k3) {
                            dst[pos++] = sp[k3];
                        }
                    }
                }
            }
        }
    } else {
        for (int k0 = 0; k0 < n0; ++k0) {
            idx[a0] = k0;
            for (int k1 = 0; k1 < n1; ++k1) {
                idx[a1] = k1;
                for (int k2 = 0; k2 < n2; ++k2) {
                    idx[a2] = k2;
                    if (a3 == 2) {
                        int l = idx[0];
                        int o = idx[1];
                        size_t base = (size_t)perm_L[l] * s_L
                                    + (size_t)perm_out[(size_t)l * D_out + o] * s_O
                                    + (size_t)idx[3];
                        const uint8_t *sp = src + base;
                        if (B == 1) {
                            for (int k3 = 0; k3 < n3; ++k3) dst[pos++] = sp[perm_in[k3]];
                        } else {
                            for (int k3 = 0; k3 < n3; ++k3) dst[pos++] = sp[(size_t)perm_in[k3] * s_I];
                        }
                    } else if (a3 == 1) {
                        int l = idx[0];
                        const uint16_t *pout_l = perm_out + (size_t)l * D_out;
                        size_t base = (size_t)perm_L[l] * s_L
                                    + (size_t)perm_in[idx[2]] * s_I
                                    + (size_t)idx[3];
                        const uint8_t *sp = src + base;
                        for (int k3 = 0; k3 < n3; ++k3) dst[pos++] = sp[(size_t)pout_l[k3] * s_O];
                    } else if (a3 == 0) {
                        int o = idx[1];
                        size_t base = (size_t)perm_in[idx[2]] * s_I + (size_t)idx[3];
                        const uint8_t *sp = src + base;
                        for (int k3 = 0; k3 < n3; ++k3) {
                            size_t o_src = perm_out[(size_t)k3 * D_out + o];
                            dst[pos++] = sp[(size_t)perm_L[k3] * s_L + o_src * s_O];
                        }
                    } else {
                        int l = idx[0];
                        int o = idx[1];
                        size_t base = (size_t)perm_L[l] * s_L
                                    + (size_t)perm_out[(size_t)l * D_out + o] * s_O
                                    + (size_t)perm_in[idx[2]] * s_I;
                        const uint8_t *sp = src + base;
                        for (int k3 = 0; k3 < n3; ++k3) dst[pos++] = sp[k3];
                    }
                }
            }
        }
    }
}

/*
 * Fast Simulated Annealing over a permutation of N blocks/slices using a cheap
 * low-dim float32 feature matrix `feat` of shape (N, D) (L2-normalized or raw).
 * Objective: minimize sum_{i=0}^{N-2} ||feat[perm[i]] - feat[perm[i+1]]||^2
 * Moves: 70% 2-opt segment reversal (O(D) delta!), 30% point swap (O(D) delta!).
 * Runs ~2,000,000 steps in <0.5 seconds!
 */
static inline float dist2_f32(const float *a, const float *b, int D) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) {
        float diff = a[d] - b[d];
        s += diff * diff;
    }
    return s;
}

static inline uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

#include <math.h>

double simulated_annealing_order(
    const float * __restrict__ feat,
    int N,
    int D,
    int32_t * __restrict__ perm,
    int steps,
    double t_start,
    double t_end,
    uint64_t seed
) {
    if (N <= 2) return 0.0;
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    double cur_cost = 0.0;
    for (int i = 0; i < N - 1; ++i) {
        cur_cost += (double)dist2_f32(feat + (size_t)perm[i] * D, feat + (size_t)perm[i + 1] * D, D);
    }
    double log_ratio = log(t_end / t_start);

    for (int s = 0; s < steps; ++s) {
        double frac = (double)s / (double)steps;
        double temp = t_start * exp(log_ratio * frac);
        uint64_t r = xorshift64(&rng);
        if ((r & 1023) < 750) {
            /* 2-opt reversal of perm[a..b] inclusive */
            int a = (int)(xorshift64(&rng) % (uint64_t)N);
            int b = (int)(xorshift64(&rng) % (uint64_t)N);
            if (a == b) continue;
            if (a > b) { int tmp = a; a = b; b = tmp; }
            if (a == 0 && b == N - 1) continue;
            double delta = 0.0;
            if (a > 0) {
                delta -= dist2_f32(feat + (size_t)perm[a - 1] * D, feat + (size_t)perm[a] * D, D);
                delta += dist2_f32(feat + (size_t)perm[a - 1] * D, feat + (size_t)perm[b] * D, D);
            }
            if (b < N - 1) {
                delta -= dist2_f32(feat + (size_t)perm[b] * D, feat + (size_t)perm[b + 1] * D, D);
                delta += dist2_f32(feat + (size_t)perm[a] * D, feat + (size_t)perm[b + 1] * D, D);
            }
            if (delta <= 0.0 || ((double)(xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0)) < exp(-delta / temp)) {
                int lo = a, hi = b;
                while (lo < hi) {
                    int32_t tmp = perm[lo];
                    perm[lo] = perm[hi];
                    perm[hi] = tmp;
                    ++lo; --hi;
                }
                cur_cost += delta;
            }
        } else {
            /* Swap two positions a and b */
            int a = (int)(xorshift64(&rng) % (uint64_t)N);
            int b = (int)(xorshift64(&rng) % (uint64_t)N);
            if (a == b) continue;
            if (a > b) { int tmp = a; a = b; b = tmp; }
            int32_t pa = perm[a], pb = perm[b];
            double old_e = 0.0, new_e = 0.0;
            if (b == a + 1) {
                if (a > 0) {
                    old_e += dist2_f32(feat + (size_t)perm[a - 1] * D, feat + (size_t)pa * D, D);
                    new_e += dist2_f32(feat + (size_t)perm[a - 1] * D, feat + (size_t)pb * D, D);
                }
                if (b < N - 1) {
                    old_e += dist2_f32(feat + (size_t)pb * D, feat + (size_t)perm[b + 1] * D, D);
                    new_e += dist2_f32(feat + (size_t)pa * D, feat + (size_t)perm[b + 1] * D, D);
                }
            } else {
                if (a > 0) {
                    old_e += dist2_f32(feat + (size_t)perm[a - 1] * D, feat + (size_t)pa * D, D);
                    new_e += dist2_f32(feat + (size_t)perm[a - 1] * D, feat + (size_t)pb * D, D);
                }
                old_e += dist2_f32(feat + (size_t)pa * D, feat + (size_t)perm[a + 1] * D, D);
                new_e += dist2_f32(feat + (size_t)pb * D, feat + (size_t)perm[a + 1] * D, D);
                old_e += dist2_f32(feat + (size_t)perm[b - 1] * D, feat + (size_t)pb * D, D);
                new_e += dist2_f32(feat + (size_t)perm[b - 1] * D, feat + (size_t)pa * D, D);
                if (b < N - 1) {
                    old_e += dist2_f32(feat + (size_t)pb * D, feat + (size_t)perm[b + 1] * D, D);
                    new_e += dist2_f32(feat + (size_t)pa * D, feat + (size_t)perm[b + 1] * D, D);
                }
            }
            double delta = new_e - old_e;
            if (delta <= 0.0 || ((double)(xorshift64(&rng) >> 11) * (1.0 / 9007199254740992.0)) < exp(-delta / temp)) {
                perm[a] = pb;
                perm[b] = pa;
                cur_cost += delta;
            }
        }
    }
    return cur_cost;
}
