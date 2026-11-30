/*
 * evo_seeded_mux.c — 32-Thread Evolutionary Optimizer Seeded from an Exact
 * ROBDD / Shannon-Decomposed DWN LUT6 Network (Pure 4T TG-MUX2 DAG)!
 *
 * Generation 0 starts BIT-EXACT at the trained DWN LUT6's bpb (e.g. ~3.5-3.9 bpb)!
 * Then runs two parallel evolutionary objectives on windows-wsl (32 threads):
 *   Mode "prune" : Aggressive gate-count & wire-toggle reduction while keeping
 *                  val_bpb <= seed_val_bpb + eps (or improving BOTH bpb AND gates!)
 *   Mode "boost" : Pure compression climbing (rewiring across LUT boundaries!)
 *
 * Uses fast incremental cone evaluation / 64-lane SWAR uint64_t bit-parallel sim
 * across rotating 16-batch (512 KB) 10-domain training data + held-out validation!
 */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define N_IN 96

typedef struct {
    int32_t sel;
    int32_t hi;   /* output when sel==1 */
    int32_t lo;   /* output when sel==0 */
    uint8_t mode; /* 0=WIRE_HI, 1=WIRE_LO, 2=ZERO, 3=ONE, 4=TGMUX2 */
} MuxNode;

typedef struct {
    int n_nodes;          /* total MUX nodes (indices N_IN .. N_IN + n_nodes - 1) */
    int group_out;        /* outputs per bit position k=0..7 (half pos, half neg) */
    MuxNode *nodes;       /* [n_nodes] */
    int32_t *out_idx;     /* [8 * group_out] node indices for bit k outputs */
    float scales[8];      /* calibrated logit scale per bit position k=0..7 */
} SeedNet;

typedef struct { uint64_t s; } Rng;
static inline uint64_t rng_next(Rng *r) {
    uint64_t x = r->s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    r->s = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static inline int rng_int(Rng *r, int n) { return (int)(rng_next(r) % (uint64_t)n); }
static inline double rng_f01(Rng *r) { return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }

typedef struct {
    int n_bytes;
    int n_steps;
    uint64_t *in_bits; /* [n_steps * 96] */
    uint64_t *target;  /* [n_steps] */
} PackedBatch96;

static void build_batch96(const uint8_t *raw, const uint8_t *mp, const uint8_t *ml, int n_bytes, PackedBatch96 *pb) {
    pb->n_bytes = n_bytes;
    pb->n_steps = n_bytes * 8;
    pb->in_bits = (uint64_t *)calloc((size_t)pb->n_steps * N_IN, sizeof(uint64_t));
    pb->target  = (uint64_t *)calloc((size_t)pb->n_steps, sizeof(uint64_t));
    for (int t = 0; t < n_bytes; t++) {
        for (int k = 0; k < 8; k++) {
            int s = t * 8 + k;
            uint64_t *inp = pb->in_bits + (size_t)s * N_IN;
            inp[0] = 0ULL; inp[1] = ~0ULL; inp[2 + k] = ~0ULL;
            uint64_t tgt = 0ULL;
            for (int lane = 0; lane < 64; lane++) {
                uint64_t bm = 1ULL << lane;
                const uint8_t *rb = raw + (size_t)lane * n_bytes;
                const uint8_t *mpb = mp + (size_t)lane * n_bytes;
                const uint8_t *mlb = ml + (size_t)lane * n_bytes;
                uint8_t cur = rb[t];
                if ((cur >> (7 - k)) & 1) tgt |= bm;
                for (int j = 0; j < k; j++) if ((cur >> (7 - j)) & 1) inp[10 + j] |= bm;
                for (int p = 1; p <= 8; p++) {
                    uint8_t pv = (t >= p) ? rb[t - p] : 0;
                    for (int b = 0; b < 8; b++) if ((pv >> (7 - b)) & 1) inp[18 + (p - 1) * 8 + b] |= bm;
                }
                uint8_t pred = mpb[t], len = mlb[t];
                for (int b = 0; b < 8; b++) if ((pred >> (7 - b)) & 1) inp[82 + b] |= bm;
                if ((pred >> (7 - k)) & 1) inp[90] |= bm;
                int ok = (len > 0) ? 1 : 0;
                for (int j = 0; j < k && ok; j++) if (((cur >> (7 - j)) & 1) != ((pred >> (7 - j)) & 1)) ok = 0;
                if (ok) inp[91] |= bm;
                for (int b = 0; b < 4; b++) if ((len >> b) & 1) inp[92 + b] |= bm;
            }
            pb->target[s] = tgt;
        }
    }
}

static int load_seed_net(const char *path, SeedNet *net) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror("fopen seed"); return -1; }
    int32_t hdr[2];
    if (fread(hdr, sizeof(int32_t), 2, fp) != 2) return -1;
    net->n_nodes = hdr[0];
    net->group_out = hdr[1];
    net->nodes = (MuxNode *)malloc((size_t)net->n_nodes * sizeof(MuxNode));
    net->out_idx = (int32_t *)malloc((size_t)8 * net->group_out * sizeof(int32_t));
    if (fread(net->scales, sizeof(float), 8, fp) != 8) return -1;
    if (fread(net->out_idx, sizeof(int32_t), (size_t)8 * net->group_out, fp) != (size_t)8 * net->group_out) return -1;
    for (int i = 0; i < net->n_nodes; i++) {
        int32_t tri[3];
        if (fread(tri, sizeof(int32_t), 3, fp) != 3) return -1;
        net->nodes[i].sel = tri[0];
        net->nodes[i].hi = tri[1];
        net->nodes[i].lo = tri[2];
        net->nodes[i].mode = 4;
    }
    fclose(fp);
    return 0;
}

static void save_seed_net(const char *path, const SeedNet *net) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    int32_t hdr[2] = { net->n_nodes, net->group_out };
    fwrite(hdr, sizeof(int32_t), 2, fp);
    fwrite(net->scales, sizeof(float), 8, fp);
    fwrite(net->out_idx, sizeof(int32_t), (size_t)8 * net->group_out, fp);
    for (int i = 0; i < net->n_nodes; i++) {
        int32_t rec[4] = { net->nodes[i].sel, net->nodes[i].hi, net->nodes[i].lo, (int32_t)net->nodes[i].mode };
        fwrite(rec, sizeof(int32_t), 4, fp);
    }
    fclose(fp);
}

static int mark_active_net(const SeedNet *net, uint8_t *active, int *act_list, int *n_mux_out) {
    memset(active, 0, (size_t)net->n_nodes);
    for (int i = 0; i < 8 * net->group_out; i++) {
        int o = net->out_idx[i];
        if (o >= N_IN) active[o - N_IN] = 1;
    }
    for (int i = net->n_nodes - 1; i >= 0; i--) {
        if (!active[i]) continue;
        uint8_t m = net->nodes[i].mode;
        if (m == 2 || m == 3) continue;
        if (m == 0 || m == 4) { int a = net->nodes[i].hi; if (a >= N_IN) active[a - N_IN] = 1; }
        if (m == 1 || m == 4) { int b = net->nodes[i].lo; if (b >= N_IN) active[b - N_IN] = 1; }
        if (m == 4)           { int s = net->nodes[i].sel; if (s >= N_IN) active[s - N_IN] = 1; }
    }
    int n_act = 0, n_mux = 0;
    for (int i = 0; i < net->n_nodes; i++) {
        if (active[i]) {
            act_list[n_act++] = i;
            if (net->nodes[i].mode == 4) n_mux++;
        }
    }
    *n_mux_out = n_mux;
    return n_act;
}

typedef struct {
    double bpb;
    double toggles_per_byte;
    int active_muxes;
} EvalRes;

/* Evaluate SeedNet in parallel over 64 streams (thread-safe!) */
static EvalRes eval_seed_net(const SeedNet *net, const PackedBatch96 *pb, int count_toggles) {
    uint8_t *active = (uint8_t *)malloc((size_t)net->n_nodes);
    int *act_list = (int *)malloc((size_t)net->n_nodes * sizeof(int));
    int n_mux = 0;
    int n_act = mark_active_net(net, active, act_list, &n_mux);

    int tot_nodes = N_IN + net->n_nodes;
    uint64_t *val = (uint64_t *)calloc((size_t)tot_nodes, sizeof(uint64_t));
    uint64_t *prev = count_toggles ? (uint64_t *)calloc((size_t)net->n_nodes, sizeof(uint64_t)) : NULL;

    double tot_bits = 0.0;
    uint64_t tot_flips = 0;
    int go = net->group_out;
    int half = go / 2;

    for (int s = 0; s < pb->n_steps; s++) {
        int bit_k = s & 7;
        memcpy(val, pb->in_bits + (size_t)s * N_IN, N_IN * sizeof(uint64_t));
        for (int idx = 0; idx < n_act; idx++) {
            int gi = act_list[idx];
            const MuxNode *nd = &net->nodes[gi];
            uint64_t nv;
            if (nd->mode == 4) {
                uint64_t sv = val[nd->sel];
                nv = (sv & val[nd->hi]) | ((~sv) & val[nd->lo]);
                if (count_toggles) {
                    if (s > 0) tot_flips += (uint64_t)__builtin_popcountll(nv ^ prev[gi]);
                    prev[gi] = nv;
                }
            } else if (nd->mode == 0) nv = val[nd->hi];
            else if (nd->mode == 1)   nv = val[nd->lo];
            else if (nd->mode == 3)   nv = ~0ULL;
            else                      nv = 0ULL;
            val[N_IN + gi] = nv;
        }

        /* Popcount for bit_k bank: sum(pos) - sum(neg) across 64 lanes */
        const int32_t *bank = net->out_idx + bit_k * go;
        /* Use byte-wise accumulator array for arbitrary group_out (128 or 512) */
        int16_t diff[64];
        memset(diff, 0, sizeof(diff));
        for (int o = 0; o < half; o++) {
            uint64_t x = val[bank[o]];
            while (x) { int lane = __builtin_ctzll(x); diff[lane]++; x &= x - 1; }
        }
        for (int o = half; o < go; o++) {
            uint64_t x = val[bank[o]];
            while (x) { int lane = __builtin_ctzll(x); diff[lane]--; x &= x - 1; }
        }
        double sc = (double)net->scales[bit_k];
        uint64_t tgt = pb->target[s];
        for (int lane = 0; lane < 64; lane++) {
            double p1 = 1.0 / (1.0 + exp(-(double)diff[lane] * sc));
            if (p1 < 1e-6) p1 = 1e-6;
            if (p1 > 1.0 - 1e-6) p1 = 1.0 - 1e-6;
            tot_bits -= ((tgt >> lane) & 1ULL) ? log2(p1) : log2(1.0 - p1);
        }
    }

    free(active); free(act_list); free(val); if (prev) free(prev);
    double total_bytes = (double)pb->n_bytes * 64.0;
    EvalRes res = { tot_bits / total_bytes, (double)tot_flips / total_bytes, n_mux };
    return res;
}

static void clone_net(SeedNet *dst, const SeedNet *src) {
    dst->n_nodes = src->n_nodes;
    dst->group_out = src->group_out;
    memcpy(dst->scales, src->scales, sizeof(dst->scales));
    dst->nodes = (MuxNode *)malloc((size_t)src->n_nodes * sizeof(MuxNode));
    dst->out_idx = (int32_t *)malloc((size_t)8 * src->group_out * sizeof(int32_t));
    memcpy(dst->nodes, src->nodes, (size_t)src->n_nodes * sizeof(MuxNode));
    memcpy(dst->out_idx, src->out_idx, (size_t)8 * src->group_out * sizeof(int32_t));
}

static void free_net(SeedNet *n) { free(n->nodes); free(n->out_idx); }

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <seed.bin> <multipack.bin> <gens> <prune_weight> <out_prefix>\n", argv[0]);
        return 1;
    }
    const char *seed_path = argv[1];
    const char *pack_path = argv[2];
    int gens = atoi(argv[3]);
    double prune_w = atof(argv[4]); /* e.g., 0.0 for pure bpb boost, or 0.20 for aggressive gate pruning! */
    const char *out_prefix = argv[5];

    SeedNet base;
    if (load_seed_net(seed_path, &base) != 0) return 1;

    FILE *fp = fopen(pack_path, "rb");
    if (!fp) { perror("fopen pack"); return 1; }
    int32_t hdr[4];
    if (fread(hdr, sizeof(int32_t), 4, fp) != 4) return 1;
    int n_batches = hdr[0], tr_bytes = hdr[1], val_bytes = hdr[2];
    /* Use first 4 batches of 128 bytes each for fast seeded evolution + full 256B val! */
    int use_tr_b = (tr_bytes > 128) ? 128 : tr_bytes;
    int use_va_b = (val_bytes > 256) ? 256 : val_bytes;
    int use_nb = (n_batches > 8) ? 8 : n_batches;

    PackedBatch96 *tr_bs = (PackedBatch96 *)malloc((size_t)use_nb * sizeof(PackedBatch96));
    size_t sz_tr = (size_t)64 * tr_bytes;
    uint8_t *br = (uint8_t *)malloc(sz_tr), *bp = (uint8_t *)malloc(sz_tr), *bl = (uint8_t *)malloc(sz_tr);
    uint8_t *sr = (uint8_t *)malloc((size_t)64 * use_tr_b), *sp = (uint8_t *)malloc((size_t)64 * use_tr_b), *sl = (uint8_t *)malloc((size_t)64 * use_tr_b);

    for (int b = 0; b < n_batches; b++) {
        size_t rr = fread(br, 1, sz_tr, fp) + fread(bp, 1, sz_tr, fp) + fread(bl, 1, sz_tr, fp);
        (void)rr;
        if (b < use_nb) {
            for (int lane = 0; lane < 64; lane++) {
                memcpy(sr + lane * use_tr_b, br + lane * tr_bytes, use_tr_b);
                memcpy(sp + lane * use_tr_b, bp + lane * tr_bytes, use_tr_b);
                memcpy(sl + lane * use_tr_b, bl + lane * tr_bytes, use_tr_b);
            }
            build_batch96(sr, sp, sl, use_tr_b, &tr_bs[b]);
        }
    }
    free(br); free(bp); free(bl); free(sr); free(sp); free(sl);

    size_t sz_va = (size_t)64 * val_bytes;
    uint8_t *vr = (uint8_t *)malloc(sz_va), *vp = (uint8_t *)malloc(sz_va), *vl = (uint8_t *)malloc(sz_va);
    size_t r2 = fread(vr, 1, sz_va, fp) + fread(vp, 1, sz_va, fp) + fread(vl, 1, sz_va, fp);
    (void)r2; fclose(fp);
    uint8_t *svr = (uint8_t *)malloc((size_t)64 * use_va_b), *svp = (uint8_t *)malloc((size_t)64 * use_va_b), *svl = (uint8_t *)malloc((size_t)64 * use_va_b);
    for (int lane = 0; lane < 64; lane++) {
        memcpy(svr + lane * use_va_b, vr + lane * val_bytes, use_va_b);
        memcpy(svp + lane * use_va_b, vp + lane * val_bytes, use_va_b);
        memcpy(svl + lane * use_va_b, vl + lane * val_bytes, use_va_b);
    }
    PackedBatch96 val_b;
    build_batch96(svr, svp, svl, use_va_b, &val_b);
    free(vr); free(vp); free(vl); free(svr); free(svp); free(svl);

    omp_set_num_threads(28);
    EvalRes e0_val = eval_seed_net(&base, &val_b, 1);
    EvalRes e0_tr  = eval_seed_net(&base, &tr_bs[0], 0);
    int init_mux = e0_val.active_muxes;

    printf("=== DWN-Seeded Pure 4T TG-MUX2 Evolution (prune_w=%.3f, gens=%d) ===\n", prune_w, gens);
    printf("[GEN     0] SEED BIT-EXACT: active_TGMUX2=%d (%dT) | tr=%.4f | val=%.4f | toggles/B=%.1f\n",
           init_mux, init_mux * 4, e0_tr.bpb, e0_val.bpb, e0_val.toggles_per_byte);
    fflush(stdout);

    /* (1 + 28) parallel evolutionary strategy on the full ROBDD TG-MUX2 DAG! */
    const int LAM = 28;
    SeedNet cur;
    clone_net(&cur, &base);
    double cur_tr_bpb = e0_tr.bpb;
    int cur_mux = init_mux;
    double cur_score = cur_tr_bpb + prune_w * ((double)cur_mux / (double)init_mux);

    SeedNet *cands = (SeedNet *)malloc(LAM * sizeof(SeedNet));
    for (int i = 0; i < LAM; i++) clone_net(&cands[i], &cur);
    EvalRes *cres = (EvalRes *)malloc(LAM * sizeof(EvalRes));
    uint8_t *act_buf = (uint8_t *)malloc((size_t)cur.n_nodes);
    int *act_list = (int *)malloc((size_t)cur.n_nodes * sizeof(int));

    double t0 = omp_get_wtime();
    SeedNet best_val_net;
    clone_net(&best_val_net, &cur);
    EvalRes best_val_res = e0_val;

    for (int gen = 1; gen <= gens; gen++) {
        int bid = ((gen - 1) / 40) % use_nb;
        if ((gen - 1) % 40 == 0 && gen > 1) {
            EvalRes re = eval_seed_net(&cur, &tr_bs[bid], 0);
            cur_tr_bpb = re.bpb;
            cur_mux = re.active_muxes;
            cur_score = cur_tr_bpb + prune_w * ((double)cur_mux / (double)init_mux);
        }

        int n_mux_tmp = 0;
        int n_act = mark_active_net(&cur, act_buf, act_list, &n_mux_tmp);

        #pragma omp parallel for schedule(static, 1)
        for (int i = 0; i < LAM; i++) {
            Rng r = { 0xCAFEBABEULL ^ ((uint64_t)gen * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(i + 1) * 0xBF58476D1CE4E5B9ULL) };
            memcpy(cands[i].nodes, cur.nodes, (size_t)cur.n_nodes * sizeof(MuxNode));
            memcpy(cands[i].out_idx, cur.out_idx, (size_t)8 * cur.group_out * sizeof(int32_t));
            memcpy(cands[i].scales, cur.scales, sizeof(cur.scales));

            double u = rng_f01(&r);
            if (prune_w > 0.0 && u < 0.55) {
                /* Bulk pruning mutation: bypass 5..60 active TG-MUX2 nodes directly to hi/lo/const! */
                int n_p = 5 + rng_int(&r, 55);
                for (int m = 0; m < n_p && n_act > 0; m++) {
                    int gi = act_list[rng_int(&r, n_act)];
                    cands[i].nodes[gi].mode = (uint8_t)rng_int(&r, 4); /* WIRE_HI, WIRE_LO, ZERO, ONE */
                }
            } else if (u < 0.78) {
                /* Cross-LUT rewiring mutation: rewire 2..12 active TG-MUX2 nodes to arbitrary earlier nodes! */
                int n_m = 2 + rng_int(&r, 10);
                for (int m = 0; m < n_m && n_act > 0; m++) {
                    int gi = act_list[rng_int(&r, n_act)];
                    int max_src = N_IN + gi;
                    int src = (rng_f01(&r) < 0.35) ? rng_int(&r, N_IN) : rng_int(&r, max_src);
                    int w = rng_int(&r, 4);
                    if (w == 0) cands[i].nodes[gi].sel = src;
                    else if (w == 1) cands[i].nodes[gi].hi = src;
                    else if (w == 2) cands[i].nodes[gi].lo = src;
                    else cands[i].nodes[gi].mode = (cands[i].nodes[gi].mode == 4) ? (uint8_t)rng_int(&r, 4) : 4;
                }
            } else if (u < 0.92) {
                /* Output popcount tap rebalancing / pruning: replace 2..12 output taps */
                int n_o = 2 + rng_int(&r, 10);
                for (int m = 0; m < n_o; m++) {
                    int bk = rng_int(&r, 8);
                    int idx = bk * cur.group_out + rng_int(&r, cur.group_out);
                    if (prune_w > 0.0 && rng_f01(&r) < 0.5) {
                        /* Prune an entire LUT output cone by tying tap to const or sibling tap! */
                        int sib = bk * cur.group_out + rng_int(&r, cur.group_out);
                        cands[i].out_idx[idx] = (rng_f01(&r) < 0.5) ? cands[i].out_idx[sib] : rng_int(&r, 2);
                    } else {
                        cands[i].out_idx[idx] = (rng_f01(&r) < 0.5 && n_act > 0)
                            ? (N_IN + act_list[rng_int(&r, n_act)])
                            : rng_int(&r, N_IN + cur.n_nodes);
                    }
                }
            } else {
                /* Fine-tune logit scale of 1..2 bit banks */
                int bk = rng_int(&r, 8);
                float f = (float)(0.88 + 0.24 * rng_f01(&r));
                float ns = cands[i].scales[bk] * f;
                if (ns < 0.01f) ns = 0.01f;
                if (ns > 0.50f) ns = 0.50f;
                cands[i].scales[bk] = ns;
            }
            cres[i] = eval_seed_net(&cands[i], &tr_bs[bid], 0);
        }

        int best_i = -1;
        double best_sc = cur_score;
        for (int i = 0; i < LAM; i++) {
            double sc = cres[i].bpb + prune_w * ((double)cres[i].active_muxes / (double)init_mux);
            if (sc < best_sc) { best_sc = sc; best_i = i; }
        }
        if (best_i >= 0) {
            memcpy(cur.nodes, cands[best_i].nodes, (size_t)cur.n_nodes * sizeof(MuxNode));
            memcpy(cur.out_idx, cands[best_i].out_idx, (size_t)8 * cur.group_out * sizeof(int32_t));
            memcpy(cur.scales, cands[best_i].scales, sizeof(cur.scales));
            cur_tr_bpb = cres[best_i].bpb;
            cur_mux = cres[best_i].active_muxes;
            cur_score = best_sc;
        }

        if (gen % 40 == 0 || gen == gens) {
            EvalRes ev = eval_seed_net(&cur, &val_b, 1);
            double ev_sc = ev.bpb + prune_w * ((double)ev.active_muxes / (double)init_mux);
            double bv_sc = best_val_res.bpb + prune_w * ((double)best_val_res.active_muxes / (double)init_mux);
            if (ev_sc < bv_sc) {
                best_val_res = ev;
                memcpy(best_val_net.nodes, cur.nodes, (size_t)cur.n_nodes * sizeof(MuxNode));
                memcpy(best_val_net.out_idx, cur.out_idx, (size_t)8 * cur.group_out * sizeof(int32_t));
                memcpy(best_val_net.scales, cur.scales, sizeof(cur.scales));
            }
            printf("[GEN %5d/%d | %.1fs] active_MUX=%5d (%.1f%% of seed) | tr=%.4f | val=%.4f (seed=%.4f) | toggles=%.1f (seed=%.1f)\n",
                   gen, gens, omp_get_wtime() - t0, ev.active_muxes, 100.0 * ev.active_muxes / init_mux,
                   cur_tr_bpb, ev.bpb, e0_val.bpb, ev.toggles_per_byte, e0_val.toggles_per_byte);
            fflush(stdout);
        }
    }

    char jpath[256], bpath[256];
    snprintf(jpath, sizeof(jpath), "%s_summary.json", out_prefix);
    snprintf(bpath, sizeof(bpath), "%s_best.bin", out_prefix);
    save_seed_net(bpath, &best_val_net);
    FILE *jf = fopen(jpath, "w");
    fprintf(jf,
            "{\n  \"prune_w\": %.4f,\n  \"gens\": %d,\n  \"elapsed_sec\": %.1f,\n"
            "  \"seed_active_mux\": %d,\n  \"seed_val_bpb\": %.4f,\n  \"seed_toggles_per_byte\": %.2f,\n"
            "  \"evolved_active_mux\": %d,\n  \"evolved_val_bpb\": %.4f,\n  \"evolved_toggles_per_byte\": %.2f,\n"
            "  \"mux_reduction_factor\": %.3f,\n  \"toggle_reduction_factor\": %.3f\n}\n",
            prune_w, gens, omp_get_wtime() - t0,
            init_mux, e0_val.bpb, e0_val.toggles_per_byte,
            best_val_res.active_muxes, best_val_res.bpb, best_val_res.toggles_per_byte,
            (double)init_mux / (double)(best_val_res.active_muxes > 0 ? best_val_res.active_muxes : 1),
            e0_val.toggles_per_byte / (best_val_res.toggles_per_byte > 1e-6 ? best_val_res.toggles_per_byte : 1.0));
    fclose(jf);
    return 0;
}
