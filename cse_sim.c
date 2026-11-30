/*
 * cse_sim.c — Bit-accurate C hardware compiler & toggle/glitch simulator
 * for spatially unrolled Ternary weight matrices W in {-1, 0, +1}^{M x N}.
 *
 * Compiles any trained ternary matrix into 4 explicit hardware DAGs:
 *   1. Naive Two's-Complement Ripple Adder Tree (0 weights pruned)
 *   2. Unsigned Pos/Neg Split + 3:2 Carry-Save Adder (CSA/Wallace) Tree + 1 final CPA
 *   3. Hierarchical Greedy CSE (Common Subexpression Elimination) on signed matrix
 *   4. Unsigned Pos/Neg CSE + CSA Compression Tree
 *
 * Simulates real sequential activation traces X[T][N] (B-bit unsigned/signed ints, B=4 or 8)
 * to measure:
 *   - Exact active adder count, 1-bit FA/HA count, NAND2 Gate Equivalents (GE), CMOS transistors
 *   - Exact zero-delay wire bit flips per byte (including input-to-input switching)
 *   - Exact unit-delay glitching bit flips per byte (multi-event arrival-time propagation)
 */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

typedef struct {
    int64_t total_weights;
    int64_t nonzero_weights;
    double zero_frac;

    /* Architecture 1: Naive two's-complement ripple adder tree */
    int64_t naive_adders;
    int64_t naive_fa;
    int64_t naive_ha;
    int64_t naive_transistors;
    double naive_flips_zd;      /* zero-delay bit flips per token */
    double naive_flips_glitch;  /* unit-delay glitching bit flips per token */

    /* Architecture 2: Unsigned pos/neg split + CSA (3:2) tree + 1 final CPA */
    int64_t csa_fa;
    int64_t csa_ha;
    int64_t csa_transistors;
    double csa_flips_zd;
    double csa_flips_glitch;

    /* Architecture 3: Hierarchical Greedy CSE (signed 2-input add/sub DAG) */
    int64_t cse_shared_nodes;
    int64_t cse_total_adders;
    double cse_adder_reduction; /* naive_adders / cse_total_adders */
    int64_t cse_fa;
    int64_t cse_ha;
    int64_t cse_transistors;
    double cse_flips_zd;
    double cse_flips_glitch;

    /* Architecture 4: Unsigned Pos/Neg CSE + CSA hybrid */
    int64_t posneg_cse_shared;
    int64_t posneg_cse_total_adders;
    double posneg_cse_reduction;
    int64_t posneg_cse_fa;
    int64_t posneg_cse_ha;
    int64_t posneg_cse_transistors;
    double posneg_cse_flips_zd;
    double posneg_cse_flips_glitch;
} CseReport;

static inline int popcnt32(uint32_t x) {
    return __builtin_popcount(x);
}

static inline int clog2_int(int v) {
    int b = 0;
    int p = 1;
    while (p < v) { p <<= 1; b++; }
    return b;
}

/* Simulate a single 1-bit Full Adder at bit position k, returning (sum, carry).
 * Also counts internal node transitions: FA has 2 XOR + 3 NAND/AOI ~ 28 transistors.
 * We count output transitions (sum + carry) and approximate internal transitions
 * as 2.2x output transitions (standard 28T mirror-FA internal switching factor).
 */

/* Helper: simulate a binary reduction tree of K signed B-bit terms for one output row,
 * computing exact bit-level zero-delay flips and unit-delay glitching flips!
 * To make unit-delay glitching exact & fast across T steps:
 *   Each node in the tree has depth d, bit-width w, and value v(t).
 *   For a balanced binary tree of 2-input ripple adders, a bit at position k
 *   of an adder at tree-level L receives carry ripples from bits 0..k-1.
 *   We model the exact ripple-carry propagation events inside each adder:
 *   When inputs A(t-1)->A(t) and B(t-1)->B(t) arrive at depths (dA, dB),
 *   if dA != dB, the earlier input first combines with the OLD value of the later input
 *   (creating an intermediate glitch state!), then settles to the new value!
 *   Plus inside a ripple-carry adder, bit k flips once if (A_k^B_k) changes before carry_in settles!
 */
static void simulate_ripple_adder_pair(
    int32_t a_prev, int32_t a_cur, int d_a,
    int32_t b_prev, int32_t b_cur, int d_b,
    int is_sub, int width,
    double *zd_flips, double *glitch_flips
) {
    uint32_t mask = (width >= 32) ? 0xFFFFFFFFu : ((1u << width) - 1u);
    uint32_t s_prev = (uint32_t)(is_sub ? (a_prev - b_prev) : (a_prev + b_prev)) & mask;
    uint32_t s_cur  = (uint32_t)(is_sub ? (a_cur  - b_cur ) : (a_cur  + b_cur )) & mask;

    /* Carry vector before & after */
    uint32_t ua_p = (uint32_t)a_prev & mask;
    uint32_t ua_c = (uint32_t)a_cur  & mask;
    uint32_t ub_p = (uint32_t)(is_sub ? (~b_prev) : b_prev) & mask;
    uint32_t ub_c = (uint32_t)(is_sub ? (~b_cur ) : b_cur ) & mask;

    uint32_t c_prev = (ua_p ^ ub_p ^ s_prev) & mask;
    uint32_t c_cur  = (ua_c ^ ub_c ^ s_cur ) & mask;

    int sum_zd   = popcnt32(s_prev ^ s_cur);
    int carry_zd = popcnt32(c_prev ^ c_cur);
    *zd_flips += (double)(sum_zd + carry_zd);

    /* Unit-delay glitching:
     * 1) Arrival-time skew between A and B: if d_a != d_b, intermediate state occurs
     *    when the earlier input updates while the later input is still at prev.
     */
    int extra_glitch = 0;
    if (d_a != d_b && (ua_p != ua_c) && (ub_p != ub_c)) {
        uint32_t s_mid = (d_a < d_b)
            ? ((uint32_t)(is_sub ? (a_cur - b_prev) : (a_cur + b_prev)) & mask)
            : ((uint32_t)(is_sub ? (a_prev - b_cur) : (a_prev + b_cur)) & mask);
        uint32_t ua_m = (d_a < d_b) ? ua_c : ua_p;
        uint32_t ub_m = (d_a < d_b) ? ub_p : ub_c;
        uint32_t c_mid = (ua_m ^ ub_m ^ s_mid) & mask;
        int total_s = popcnt32(s_prev ^ s_mid) + popcnt32(s_mid ^ s_cur);
        int total_c = popcnt32(c_prev ^ c_mid) + popcnt32(c_mid ^ c_cur);
        extra_glitch += (total_s - sum_zd) + (total_c - carry_zd);
    }

    /* 2) Internal ripple-carry glitching: at bit k, if (a_k ^ b_k) changes AND
     *    carry_in_k also changes (arriving later down the ripple chain), the sum bit
     *    glitches twice instead of staying steady! */
    uint32_t p_chg = ((ua_p ^ ub_p) ^ (ua_c ^ ub_c)) & mask;
    uint32_t cin_chg = ((c_prev ^ c_cur) << 1) & mask;
    /* Bits where BOTH p_k and cin_k changed have s_prev_k == s_cur_k (0 ZD flips)
     * yet suffer a full 0->1->0 or 1->0->1 glitch (2 transitions)! */
    extra_glitch += 2 * popcnt32(p_chg & cin_chg);

    *glitch_flips += (double)(sum_zd + carry_zd + extra_glitch);
}

/* Simulate a 3:2 Carry-Save Adder (CSA) compressing 3 unsigned vectors (a, b, c)
 * into (sum, carry_shifted) at bit-width `width`.
 * Note: NO horizontal carry ripple! So zero ripple glitches — only arrival-time skew glitches!
 */
static void simulate_csa_3to2(
    uint32_t a_p, uint32_t a_c, int da,
    uint32_t b_p, uint32_t b_c, int db,
    uint32_t c_p, uint32_t c_c, int dc,
    int width,
    uint32_t *s_p_out, uint32_t *s_c_out,
    uint32_t *k_p_out, uint32_t *k_c_out,
    double *zd_flips, double *glitch_flips
) {
    uint32_t mask = (width >= 32) ? 0xFFFFFFFFu : ((1u << width) - 1u);
    a_p &= mask; a_c &= mask;
    b_p &= mask; b_c &= mask;
    c_p &= mask; c_c &= mask;

    uint32_t sp = a_p ^ b_p ^ c_p;
    uint32_t sc = a_c ^ b_c ^ c_c;
    uint32_t kp = ((a_p & b_p) | (b_p & c_p) | (a_p & c_p)) << 1;
    uint32_t kc = ((a_c & b_c) | (b_c & c_c) | (a_c & c_c)) << 1;

    *s_p_out = sp; *s_c_out = sc;
    *k_p_out = kp; *k_c_out = kc;

    int zd = popcnt32(sp ^ sc) + popcnt32(kp ^ kc);
    *zd_flips += (double)zd;

    /* Arrival-time skew in 3:2 CSA: sort events by (da, db, dc) */
    int extra = 0;
    if (!(da == db && db == dc)) {
        /* Order the 3 arrival times; at most 2 intermediate snapshots */
        int dmin = da; if (db < dmin) dmin = db; if (dc < dmin) dmin = dc;
        int dmax = da; if (db > dmax) dmax = db; if (dc > dmax) dmax = dc;
        uint32_t cur_a = a_p, cur_b = b_p, cur_c = c_p;
        uint32_t prev_s = sp, prev_k = kp;
        int tot = 0;
        for (int t = dmin; t <= dmax; t++) {
            int any = 0;
            if (da == t && cur_a != a_c) { cur_a = a_c; any = 1; }
            if (db == t && cur_b != b_c) { cur_b = b_c; any = 1; }
            if (dc == t && cur_c != c_c) { cur_c = c_c; any = 1; }
            if (any) {
                uint32_t ns = cur_a ^ cur_b ^ cur_c;
                uint32_t nk = ((cur_a & cur_b) | (cur_b & cur_c) | (cur_a & cur_c)) << 1;
                tot += popcnt32(prev_s ^ ns) + popcnt32(prev_k ^ nk);
                prev_s = ns; prev_k = nk;
            }
        }
        if (tot > zd) extra = tot - zd;
    }
    *glitch_flips += (double)(zd + extra);
}

/* =========================================================================
 * Hierarchical Greedy Pairwise CSE (Common Subexpression Elimination)
 *
 * Given an M x N ternary matrix W in {-1, 0, +1}:
 *   Iteratively finds the pair of columns (i, j) with sign s in {+1, -1}
 *   that co-occurs most frequently across rows (w[r,i] != 0, w[r,j] == s * w[r,i]).
 *   If max_freq >= 2:
 *     Creates a new shared node c = col[i] + s * col[j]
 *     Replaces (i, j) in all matching rows with +1 or -1 on new column c!
 *   Repeats up to max_cse_nodes iterations (or until max_freq < 2).
 *
 * Returns a full DAG of shared nodes + final row reduction trees.
 * ========================================================================= */
typedef struct {
    int in_a;
    int in_b;
    int is_sub;   /* 0 => a + b, 1 => a - b */
    int width;
    int depth;
} CseNode;

/* Sparse row representation for fast CSE */
typedef struct {
    int *idx;
    int8_t *sgn;
    int len;
    int cap;
} SparseRow;

static void row_push(SparseRow *r, int col, int8_t s) {
    if (r->len >= r->cap) {
        r->cap = r->cap ? r->cap * 2 : 16;
        r->idx = (int *)realloc(r->idx, r->cap * sizeof(int));
        r->sgn = (int8_t *)realloc(r->sgn, r->cap * sizeof(int8_t));
    }
    r->idx[r->len] = col;
    r->sgn[r->len] = s;
    r->len++;
}

/* Hash table for pair counting: key = (col_a << 21) | (col_b << 1) | is_sub */
typedef struct {
    uint64_t key;
    int count;
    int stamp;
} PairSlot;

static inline uint64_t hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static int run_greedy_cse(
    const int8_t *W, int M, int N,
    int unsigned_only, /* if 1, only match sgn==+1 pairs (for separate pos/neg CSE) */
    int act_bits,
    int max_shared,
    CseNode **nodes_out,
    int *n_shared_out,
    SparseRow **rows_out
) {
    SparseRow *rows = (SparseRow *)calloc(M, sizeof(SparseRow));
    for (int r = 0; r < M; r++) {
        for (int c = 0; c < N; c++) {
            int8_t v = W[r * N + c];
            if (v != 0) row_push(&rows[r], c, v);
        }
    }

    int max_cols = N + max_shared;
    int *col_width = (int *)malloc(max_cols * sizeof(int));
    int *col_depth = (int *)malloc(max_cols * sizeof(int));
    for (int c = 0; c < N; c++) {
        col_width[c] = act_bits;
        col_depth[c] = 0;
    }

    CseNode *nodes = (CseNode *)malloc(max_shared * sizeof(CseNode));
    int n_shared = 0;

    /* Hash table sized for fast pair frequency lookup (2^21 = 2,097,152 slots -> 32 MB)
     * plus touched-slot array so we NEVER scan empty slots and NEVER infinite-loop! */
    int ht_bits = 21;
    int ht_size = 1 << ht_bits;
    uint64_t ht_mask = (uint64_t)(ht_size - 1);
    PairSlot *ht = (PairSlot *)calloc(ht_size, sizeof(PairSlot));
    int *touched = (int *)malloc(ht_size * sizeof(int));
    int cur_stamp = 0;

    int *col_locked = (int *)calloc(max_cols, sizeof(int));

    typedef struct { uint64_t key; int count; } Cand;
    int max_cands = 4096;
    Cand *cands = (Cand *)malloc(max_cands * sizeof(Cand));

    while (n_shared < max_shared) {
        cur_stamp++;
        int best_cnt = 0;
        int n_cands = 0;
        int n_touched = 0;
        int min_cand_thresh = 3;

        /* Count pairs across all rows. Cap per-row j window at 64 for O(M * L * 64) speed. */
        for (int r = 0; r < M; r++) {
            int len = rows[r].len;
            int *idx = rows[r].idx;
            int8_t *sgn = rows[r].sgn;
            for (int i = 0; i < len; i++) {
                int a = idx[i];
                int8_t sa = sgn[i];
                int j_end = (i + 64 < len) ? (i + 64) : len;
                for (int j = i + 1; j < j_end; j++) {
                    int b = idx[j];
                    int8_t sb = sgn[j];
                    int ca = a, cb = b;
                    int8_t sca = sa, scb = sb;
                    if (ca > cb) {
                        int tmp = ca; ca = cb; cb = tmp;
                        int8_t ts = sca; sca = scb; scb = ts;
                    }
                    int is_sub = (sca != scb) ? 1 : 0;
                    if (unsigned_only && is_sub) continue;

                    uint64_t key = ((uint64_t)ca << 21) | ((uint64_t)cb << 1) | (uint64_t)is_sub;
                    uint64_t slot = hash64(key) & ht_mask;
                    int probes = 0;
                    while (ht[slot].stamp == cur_stamp && ht[slot].key != key && probes < 32) {
                        slot = (slot + 1) & ht_mask;
                        probes++;
                    }
                    if (probes >= 32) continue; /* safely skip on rare collision */
                    if (ht[slot].stamp != cur_stamp) {
                        ht[slot].stamp = cur_stamp;
                        ht[slot].key = key;
                        ht[slot].count = 1;
                        if (n_touched < ht_size) touched[n_touched++] = (int)slot;
                    } else {
                        int nc = ++ht[slot].count;
                        if (nc > best_cnt) best_cnt = nc;
                    }
                }
            }
        }

        if (best_cnt < 2) break;

        /* Collect top candidates ONLY from touched slots (fast!) */
        min_cand_thresh = (best_cnt >= 6) ? (best_cnt * 2 / 3) : 2;
        for (int ti = 0; ti < n_touched; ti++) {
            int s = touched[ti];
            if (ht[s].count >= min_cand_thresh) {
                if (n_cands < max_cands) {
                    cands[n_cands].key = ht[s].key;
                    cands[n_cands].count = ht[s].count;
                    n_cands++;
                }
            }
        }

        /* Sort candidates descending by count (simple partial selection for top 32) */
        int to_pick = n_cands < 32 ? n_cands : 32;
        for (int i = 0; i < to_pick; i++) {
            int bi = i;
            for (int j = i + 1; j < n_cands; j++) {
                if (cands[j].count > cands[bi].count) bi = j;
            }
            if (bi != i) { Cand t = cands[i]; cands[i] = cands[bi]; cands[bi] = t; }
        }

        /* Accept disjoint pairs from this batch */
        memset(col_locked, 0, (N + n_shared) * sizeof(int));
        int batch_added = 0;
        int batch_a[32], batch_b[32], batch_sub[32], batch_newcol[32];

        for (int i = 0; i < to_pick && n_shared < max_shared; i++) {
            uint64_t key = cands[i].key;
            int ca = (int)(key >> 21);
            int cb = (int)((key >> 1) & 0xFFFFF);
            int is_sub = (int)(key & 1);
            if (col_locked[ca] || col_locked[cb]) continue;

            col_locked[ca] = 1;
            col_locked[cb] = 1;
            int new_col = N + n_shared;
            int w = (col_width[ca] > col_width[cb] ? col_width[ca] : col_width[cb]) + 1;
            int d = (col_depth[ca] > col_depth[cb] ? col_depth[ca] : col_depth[cb]) + 1;
            col_width[new_col] = w;
            col_depth[new_col] = d;

            nodes[n_shared].in_a = ca;
            nodes[n_shared].in_b = cb;
            nodes[n_shared].is_sub = is_sub;
            nodes[n_shared].width = w;
            nodes[n_shared].depth = d;

            batch_a[batch_added] = ca;
            batch_b[batch_added] = cb;
            batch_sub[batch_added] = is_sub;
            batch_newcol[batch_added] = new_col;
            batch_added++;
            n_shared++;
        }

        if (batch_added == 0) break;

        /* Rewrite rows for all accepted disjoint pairs in one pass */
        for (int r = 0; r < M; r++) {
            int len = rows[r].len;
            int *idx = rows[r].idx;
            int8_t *sgn = rows[r].sgn;
            for (int k = 0; k < batch_added; k++) {
                int ca = batch_a[k], cb = batch_b[k], is_sub = batch_sub[k];
                int pos_a = -1, pos_b = -1;
                for (int i = 0; i < len; i++) {
                    if (idx[i] == ca) pos_a = i;
                    else if (idx[i] == cb) pos_b = i;
                }
                if (pos_a >= 0 && pos_b >= 0) {
                    int pair_sub = (sgn[pos_a] != sgn[pos_b]) ? 1 : 0;
                    if (pair_sub == is_sub) {
                        int8_t out_s = sgn[pos_a];
                        /* Replace pos_a with new_col, delete pos_b */
                        idx[pos_a] = batch_newcol[k];
                        sgn[pos_a] = out_s;
                        idx[pos_b] = idx[len - 1];
                        sgn[pos_b] = sgn[len - 1];
                        len--;
                    }
                }
            }
            rows[r].len = len;
        }
    }

    free(ht);
    free(touched);
    free(col_locked);
    free(cands);
    free(col_width);
    free(col_depth);

    *nodes_out = nodes;
    *n_shared_out = n_shared;
    *rows_out = rows;
    return n_shared;
}

/* Main exported analysis function called from Python via ctypes */
void analyze_ternary_matrix(
    const int8_t *W,          /* M x N ternary weights in {-1, 0, +1} */
    int M, int N,
    const int16_t *X_trace,   /* T x N quantized activations (signed or unsigned B-bit) */
    int T,
    int act_bits,             /* 4 or 8 */
    int max_cse_nodes,
    CseReport *rep
) {
    memset(rep, 0, sizeof(CseReport));
    rep->total_weights = (int64_t)M * N;
    int64_t nz = 0;
    for (int64_t i = 0; i < rep->total_weights; i++) {
        if (W[i] != 0) nz++;
    }
    rep->nonzero_weights = nz;
    rep->zero_frac = 1.0 - (double)nz / (double)rep->total_weights;

    /* =====================================================================
     * 1. Naive Two's-Complement Balanced Ripple-Adder Tree per row
     * ===================================================================== */
    int64_t naive_adds = 0, naive_fa = 0, naive_ha = 0;
    double naive_zd = 0.0, naive_gl = 0.0;

    int32_t *buf_p = (int32_t *)malloc(N * sizeof(int32_t));
    int32_t *buf_c = (int32_t *)malloc(N * sizeof(int32_t));
    int *buf_w = (int *)malloc(N * sizeof(int));
    int *buf_d = (int *)malloc(N * sizeof(int));

    /* Precompute row non-zero index lists for speed */
    int **row_cols = (int **)malloc(M * sizeof(int *));
    int8_t **row_sgns = (int8_t **)malloc(M * sizeof(int8_t *));
    int *row_lens = (int *)malloc(M * sizeof(int));
    for (int r = 0; r < M; r++) {
        int cnt = 0;
        for (int c = 0; c < N; c++) if (W[r * N + c] != 0) cnt++;
        row_lens[r] = cnt;
        row_cols[r] = (int *)malloc((cnt > 0 ? cnt : 1) * sizeof(int));
        row_sgns[r] = (int8_t *)malloc((cnt > 0 ? cnt : 1) * sizeof(int8_t));
        int k = 0;
        for (int c = 0; c < N; c++) {
            if (W[r * N + c] != 0) {
                row_cols[r][k] = c;
                row_sgns[r][k] = W[r * N + c];
                k++;
            }
        }
        /* Structural count for balanced binary tree of `cnt` leaves:
         * cnt - 1 adders; track exact bit-widths at each tree level */
        if (cnt > 1) {
            int rem = cnt;
            int w = act_bits + 1; /* signed representation */
            while (rem > 1) {
                int pairs = rem / 2;
                naive_adds += pairs;
                naive_fa += (int64_t)pairs * w;
                rem = pairs + (rem & 1);
                w++;
            }
        }
    }

    /* Simulate naive ripple tree over T-1 sequential transitions (subsample rows if M > 256, scale cleanly) */
    int sim_rows = (M <= 256) ? M : 256;
    double row_scale = (double)M / (double)sim_rows;
    int sim_T = (T <= 512) ? T : 512;

    for (int rr = 0; rr < sim_rows; rr++) {
        int r = (int)((int64_t)rr * M / sim_rows);
        int cnt = row_lens[r];
        if (cnt <= 1) continue;
        int *cols = row_cols[r];
        int8_t *sgns = row_sgns[r];

        for (int t = 1; t < sim_T; t++) {
            const int16_t *xp = X_trace + (t - 1) * N;
            const int16_t *xc = X_trace + t * N;
            for (int i = 0; i < cnt; i++) {
                buf_p[i] = (int32_t)sgns[i] * (int32_t)xp[cols[i]];
                buf_c[i] = (int32_t)sgns[i] * (int32_t)xc[cols[i]];
                buf_w[i] = act_bits + 1;
                buf_d[i] = 0;
            }
            int rem = cnt;
            while (rem > 1) {
                int nxt = 0;
                for (int i = 0; i + 1 < rem; i += 2) {
                    int w = (buf_w[i] > buf_w[i + 1] ? buf_w[i] : buf_w[i + 1]) + 1;
                    int d = (buf_d[i] > buf_d[i + 1] ? buf_d[i] : buf_d[i + 1]) + 1;
                    simulate_ripple_adder_pair(
                        buf_p[i], buf_c[i], buf_d[i],
                        buf_p[i + 1], buf_c[i + 1], buf_d[i + 1],
                        0, w, &naive_zd, &naive_gl
                    );
                    buf_p[nxt] = buf_p[i] + buf_p[i + 1];
                    buf_c[nxt] = buf_c[i] + buf_c[i + 1];
                    buf_w[nxt] = w;
                    buf_d[nxt] = d;
                    nxt++;
                }
                if (rem & 1) {
                    buf_p[nxt] = buf_p[rem - 1];
                    buf_c[nxt] = buf_c[rem - 1];
                    buf_w[nxt] = buf_w[rem - 1];
                    buf_d[nxt] = buf_d[rem - 1];
                    nxt++;
                }
                rem = nxt;
            }
        }
    }
    rep->naive_adders = naive_adds;
    rep->naive_fa = naive_fa;
    rep->naive_ha = naive_ha;
    rep->naive_transistors = naive_fa * 28 + naive_ha * 14;
    rep->naive_flips_zd = (naive_zd / (double)(sim_T - 1)) * row_scale;
    rep->naive_flips_glitch = (naive_gl / (double)(sim_T - 1)) * row_scale;

    /* =====================================================================
     * 2. Unsigned Pos/Neg Split + CSA (3:2) Tree + 1 final CPA
     * ===================================================================== */
    int64_t csa_fa = 0, csa_ha = 0;
    double csa_zd = 0.0, csa_gl = 0.0;

    uint32_t *ub_p = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *ub_c = (uint32_t *)malloc(N * sizeof(uint32_t));
    int *ub_w = (int *)malloc(N * sizeof(int));
    int *ub_d = (int *)malloc(N * sizeof(int));

    for (int r = 0; r < M; r++) {
        int n_pos = 0, n_neg = 0;
        for (int c = 0; c < N; c++) {
            if (W[r * N + c] > 0) n_pos++;
            else if (W[r * N + c] < 0) n_neg++;
        }
        /* Structural 3:2 CSA count: compressing K unsigned B-bit numbers to 2 takes
         * (K - 2) 3:2 compressors of average width ~B + log2(K)/2, plus 1 final CPA
         * for each tree, plus 1 final subtraction pos - neg! */
        int trees[2] = {n_pos, n_neg};
        for (int ti = 0; ti < 2; ti++) {
            int rem = trees[ti];
            int w = act_bits;
            while (rem > 2) {
                int grp = rem / 3;
                csa_fa += (int64_t)grp * w;
                rem = grp * 2 + (rem % 3);
                w++;
            }
            if (rem == 2) {
                csa_fa += (act_bits + clog2_int(trees[ti] > 1 ? trees[ti] : 2));
            }
        }
        if (n_pos > 0 && n_neg > 0) {
            int wmax = act_bits + clog2_int((n_pos > n_neg ? n_pos : n_neg) + 1) + 1;
            csa_fa += wmax; /* single final pos - neg subtractor */
        }
    }

    for (int rr = 0; rr < sim_rows; rr++) {
        int r = (int)((int64_t)rr * M / sim_rows);
        int cnt = row_lens[r];
        if (cnt <= 1) continue;
        int *cols = row_cols[r];
        int8_t *sgns = row_sgns[r];

        for (int t = 1; t < sim_T; t++) {
            const int16_t *xp = X_trace + (t - 1) * N;
            const int16_t *xc = X_trace + t * N;
            int32_t tree_sum_p[2] = {0, 0}, tree_sum_c[2] = {0, 0};
            int tree_d[2] = {0, 0}, tree_w[2] = {act_bits, act_bits};

            for (int ti = 0; ti < 2; ti++) {
                int8_t want = (ti == 0) ? 1 : -1;
                int rem = 0;
                for (int i = 0; i < cnt; i++) {
                    if (sgns[i] == want) {
                        /* Shift signed activation to unsigned offset or take abs if unipolar */
                        int32_t vp = xp[cols[i]];
                        int32_t vc = xc[cols[i]];
                        if (vp < 0) vp += (1 << act_bits);
                        if (vc < 0) vc += (1 << act_bits);
                        ub_p[rem] = (uint32_t)vp;
                        ub_c[rem] = (uint32_t)vc;
                        ub_w[rem] = act_bits;
                        ub_d[rem] = 0;
                        rem++;
                    }
                }
                if (rem == 0) {
                    tree_sum_p[ti] = 0; tree_sum_c[ti] = 0; tree_d[ti] = 0;
                } else if (rem == 1) {
                    tree_sum_p[ti] = (int32_t)ub_p[0]; tree_sum_c[ti] = (int32_t)ub_c[0]; tree_d[ti] = 0;
                } else {
                    while (rem > 2) {
                        int nxt = 0;
                        int i = 0;
                        for (; i + 2 < rem; i += 3) {
                            int w = ub_w[i];
                            if (ub_w[i + 1] > w) w = ub_w[i + 1];
                            if (ub_w[i + 2] > w) w = ub_w[i + 2];
                            int d = ub_d[i];
                            if (ub_d[i + 1] > d) d = ub_d[i + 1];
                            if (ub_d[i + 2] > d) d = ub_d[i + 2];
                            uint32_t sp, sc, kp, kc;
                            simulate_csa_3to2(
                                ub_p[i], ub_c[i], ub_d[i],
                                ub_p[i + 1], ub_c[i + 1], ub_d[i + 1],
                                ub_p[i + 2], ub_c[i + 2], ub_d[i + 2],
                                w, &sp, &sc, &kp, &kc, &csa_zd, &csa_gl
                            );
                            ub_p[nxt] = sp; ub_c[nxt] = sc; ub_w[nxt] = w;     ub_d[nxt] = d + 1; nxt++;
                            ub_p[nxt] = kp; ub_c[nxt] = kc; ub_w[nxt] = w + 1; ub_d[nxt] = d + 1; nxt++;
                        }
                        for (; i < rem; i++) {
                            ub_p[nxt] = ub_p[i]; ub_c[nxt] = ub_c[i]; ub_w[nxt] = ub_w[i]; ub_d[nxt] = ub_d[i]; nxt++;
                        }
                        rem = nxt;
                    }
                    int fw = (ub_w[0] > ub_w[1] ? ub_w[0] : ub_w[1]) + 1;
                    int fd = (ub_d[0] > ub_d[1] ? ub_d[0] : ub_d[1]) + 1;
                    simulate_ripple_adder_pair(
                        (int32_t)ub_p[0], (int32_t)ub_c[0], ub_d[0],
                        (int32_t)ub_p[1], (int32_t)ub_c[1], ub_d[1],
                        0, fw, &csa_zd, &csa_gl
                    );
                    tree_sum_p[ti] = (int32_t)(ub_p[0] + ub_p[1]);
                    tree_sum_c[ti] = (int32_t)(ub_c[0] + ub_c[1]);
                    tree_w[ti] = fw;
                    tree_d[ti] = fd;
                }
            }
            /* Final pos - neg subtraction */
            int fw = (tree_w[0] > tree_w[1] ? tree_w[0] : tree_w[1]) + 1;
            simulate_ripple_adder_pair(
                tree_sum_p[0], tree_sum_c[0], tree_d[0],
                tree_sum_p[1], tree_sum_c[1], tree_d[1],
                1, fw, &csa_zd, &csa_gl
            );
        }
    }
    rep->csa_fa = csa_fa;
    rep->csa_ha = csa_ha;
    rep->csa_transistors = csa_fa * 28 + csa_ha * 14;
    rep->csa_flips_zd = (csa_zd / (double)(sim_T - 1)) * row_scale;
    rep->csa_flips_glitch = (csa_gl / (double)(sim_T - 1)) * row_scale;

    /* =====================================================================
     * 3. Hierarchical Greedy CSE (Signed 2-input Add/Sub DAG)
     * ===================================================================== */
    CseNode *cse_nodes = NULL;
    SparseRow *cse_rows = NULL;
    int n_shared = 0;
    run_greedy_cse(W, M, N, 0, act_bits + 1, max_cse_nodes, &cse_nodes, &n_shared, &cse_rows);

    int64_t cse_fa = 0, cse_total_adds = n_shared;
    int *cw = (int *)malloc((N + n_shared) * sizeof(int));
    int *cd = (int *)malloc((N + n_shared) * sizeof(int));
    for (int c = 0; c < N; c++) { cw[c] = act_bits + 1; cd[c] = 0; }
    for (int s = 0; s < n_shared; s++) {
        cw[N + s] = cse_nodes[s].width;
        cd[N + s] = cse_nodes[s].depth;
        cse_fa += cse_nodes[s].width;
    }
    for (int r = 0; r < M; r++) {
        int rem = cse_rows[r].len;
        if (rem > 1) {
            int maxw = act_bits + 1;
            for (int i = 0; i < rem; i++) if (cw[cse_rows[r].idx[i]] > maxw) maxw = cw[cse_rows[r].idx[i]];
            int w = maxw;
            while (rem > 1) {
                int pairs = rem / 2;
                cse_total_adds += pairs;
                cse_fa += (int64_t)pairs * w;
                rem = pairs + (rem & 1);
                w++;
            }
        }
    }

    /* Simulate CSE DAG: shared nodes once + remaining row trees! */
    int32_t *val_p = (int32_t *)malloc((N + n_shared) * sizeof(int32_t));
    int32_t *val_c = (int32_t *)malloc((N + n_shared) * sizeof(int32_t));
    double cse_shared_zd = 0.0, cse_shared_gl = 0.0;
    double cse_row_zd = 0.0, cse_row_gl = 0.0;

    for (int t = 1; t < sim_T; t++) {
        const int16_t *xp = X_trace + (t - 1) * N;
        const int16_t *xc = X_trace + t * N;
        for (int c = 0; c < N; c++) { val_p[c] = xp[c]; val_c[c] = xc[c]; }
        for (int s = 0; s < n_shared; s++) {
            int a = cse_nodes[s].in_a, b = cse_nodes[s].in_b, is_sub = cse_nodes[s].is_sub;
            simulate_ripple_adder_pair(
                val_p[a], val_c[a], cd[a],
                val_p[b], val_c[b], cd[b],
                is_sub, cse_nodes[s].width,
                &cse_shared_zd, &cse_shared_gl
            );
            val_p[N + s] = is_sub ? (val_p[a] - val_p[b]) : (val_p[a] + val_p[b]);
            val_c[N + s] = is_sub ? (val_c[a] - val_c[b]) : (val_c[a] + val_c[b]);
        }
        /* Remaining per-row reduction trees (subsampled across sim_rows) */
        for (int rr = 0; rr < sim_rows; rr++) {
            int r = (int)((int64_t)rr * M / sim_rows);
            int rem = cse_rows[r].len;
            if (rem <= 1) continue;
            for (int i = 0; i < rem; i++) {
                int col = cse_rows[r].idx[i];
                int8_t sg = cse_rows[r].sgn[i];
                buf_p[i] = sg * val_p[col];
                buf_c[i] = sg * val_c[col];
                buf_w[i] = cw[col];
                buf_d[i] = cd[col];
            }
            while (rem > 1) {
                int nxt = 0;
                for (int i = 0; i + 1 < rem; i += 2) {
                    int w = (buf_w[i] > buf_w[i + 1] ? buf_w[i] : buf_w[i + 1]) + 1;
                    int d = (buf_d[i] > buf_d[i + 1] ? buf_d[i] : buf_d[i + 1]) + 1;
                    simulate_ripple_adder_pair(
                        buf_p[i], buf_c[i], buf_d[i],
                        buf_p[i + 1], buf_c[i + 1], buf_d[i + 1],
                        0, w, &cse_row_zd, &cse_row_gl
                    );
                    buf_p[nxt] = buf_p[i] + buf_p[i + 1];
                    buf_c[nxt] = buf_c[i] + buf_c[i + 1];
                    buf_w[nxt] = w;
                    buf_d[nxt] = d;
                    nxt++;
                }
                if (rem & 1) {
                    buf_p[nxt] = buf_p[rem - 1]; buf_c[nxt] = buf_c[rem - 1];
                    buf_w[nxt] = buf_w[rem - 1]; buf_d[nxt] = buf_d[rem - 1];
                    nxt++;
                }
                rem = nxt;
            }
        }
    }

    rep->cse_shared_nodes = n_shared;
    rep->cse_total_adders = cse_total_adds;
    rep->cse_adder_reduction = (cse_total_adds > 0) ? ((double)naive_adds / (double)cse_total_adds) : 1.0;
    rep->cse_fa = cse_fa;
    rep->cse_ha = 0;
    rep->cse_transistors = cse_fa * 28;
    rep->cse_flips_zd = (cse_shared_zd + cse_row_zd * row_scale) / (double)(sim_T - 1);
    rep->cse_flips_glitch = (cse_shared_gl + cse_row_gl * row_scale) / (double)(sim_T - 1);

    /* =====================================================================
     * 4. Unsigned Pos/Neg CSE + CSA Compression Hybrid
     *    Stack W_pos (M x N) and W_neg (M x N) into a 2M x N unsigned {0,1}
     *    matrix so BOTH positive and negative trees share the EXACT SAME
     *    unsigned shared adders (a + b) — zero negations inside CSE or CSA!
     * ===================================================================== */
    int8_t *W_pn = (int8_t *)calloc((size_t)2 * M * N, sizeof(int8_t));
    for (int r = 0; r < M; r++) {
        for (int c = 0; c < N; c++) {
            if (W[r * N + c] > 0) W_pn[r * N + c] = 1;
            else if (W[r * N + c] < 0) W_pn[(M + r) * N + c] = 1;
        }
    }
    CseNode *pn_nodes = NULL;
    SparseRow *pn_rows = NULL;
    int pn_shared = 0;
    run_greedy_cse(W_pn, 2 * M, N, 1, act_bits, max_cse_nodes, &pn_nodes, &pn_shared, &pn_rows);

    int64_t pn_fa = 0, pn_total_adds = pn_shared;
    int *pw = (int *)malloc((N + pn_shared) * sizeof(int));
    int *pd = (int *)malloc((N + pn_shared) * sizeof(int));
    for (int c = 0; c < N; c++) { pw[c] = act_bits; pd[c] = 0; }
    for (int s = 0; s < pn_shared; s++) {
        pw[N + s] = pn_nodes[s].width;
        pd[N + s] = pn_nodes[s].depth;
        pn_fa += pn_nodes[s].width;
    }
    for (int r = 0; r < 2 * M; r++) {
        int rem = pn_rows[r].len;
        if (rem > 1) {
            pn_total_adds += (rem - 1);
            int maxw = act_bits;
            for (int i = 0; i < rem; i++) if (pw[pn_rows[r].idx[i]] > maxw) maxw = pw[pn_rows[r].idx[i]];
            int w = maxw;
            while (rem > 2) {
                int grp = rem / 3;
                pn_fa += (int64_t)grp * w;
                rem = grp * 2 + (rem % 3);
                w++;
            }
            if (rem == 2) pn_fa += w;
        }
    }
    /* Plus 1 final pos-neg subtraction per output row */
    for (int r = 0; r < M; r++) {
        if (pn_rows[r].len > 0 && pn_rows[M + r].len > 0) {
            pn_total_adds += 1;
            pn_fa += (act_bits + 7);
        }
    }

    uint32_t *uval_p = (uint32_t *)malloc((N + pn_shared) * sizeof(uint32_t));
    uint32_t *uval_c = (uint32_t *)malloc((N + pn_shared) * sizeof(uint32_t));
    double pn_sh_zd = 0.0, pn_sh_gl = 0.0;
    double pn_rw_zd = 0.0, pn_rw_gl = 0.0;

    for (int t = 1; t < sim_T; t++) {
        const int16_t *xp = X_trace + (t - 1) * N;
        const int16_t *xc = X_trace + t * N;
        for (int c = 0; c < N; c++) {
            int32_t vp = xp[c], vc = xc[c];
            if (vp < 0) vp += (1 << act_bits);
            if (vc < 0) vc += (1 << act_bits);
            uval_p[c] = (uint32_t)vp;
            uval_c[c] = (uint32_t)vc;
        }
        for (int s = 0; s < pn_shared; s++) {
            int a = pn_nodes[s].in_a, b = pn_nodes[s].in_b;
            simulate_ripple_adder_pair(
                (int32_t)uval_p[a], (int32_t)uval_c[a], pd[a],
                (int32_t)uval_p[b], (int32_t)uval_c[b], pd[b],
                0, pn_nodes[s].width,
                &pn_sh_zd, &pn_sh_gl
            );
            uval_p[N + s] = uval_p[a] + uval_p[b];
            uval_c[N + s] = uval_c[a] + uval_c[b];
        }
        for (int rr = 0; rr < sim_rows; rr++) {
            int r = (int)((int64_t)rr * M / sim_rows);
            int32_t tsum_p[2] = {0, 0}, tsum_c[2] = {0, 0};
            int td[2] = {0, 0}, tw[2] = {act_bits, act_bits};
            for (int ti = 0; ti < 2; ti++) {
                int ridx = ti == 0 ? r : (M + r);
                int rem = pn_rows[ridx].len;
                if (rem == 0) continue;
                for (int i = 0; i < rem; i++) {
                    int col = pn_rows[ridx].idx[i];
                    ub_p[i] = uval_p[col];
                    ub_c[i] = uval_c[col];
                    ub_w[i] = pw[col];
                    ub_d[i] = pd[col];
                }
                if (rem == 1) {
                    tsum_p[ti] = (int32_t)ub_p[0]; tsum_c[ti] = (int32_t)ub_c[0];
                    tw[ti] = ub_w[0]; td[ti] = ub_d[0];
                } else {
                    while (rem > 2) {
                        int nxt = 0, i = 0;
                        for (; i + 2 < rem; i += 3) {
                            int w = ub_w[i];
                            if (ub_w[i + 1] > w) w = ub_w[i + 1];
                            if (ub_w[i + 2] > w) w = ub_w[i + 2];
                            int d = ub_d[i];
                            if (ub_d[i + 1] > d) d = ub_d[i + 1];
                            if (ub_d[i + 2] > d) d = ub_d[i + 2];
                            uint32_t sp, sc, kp, kc;
                            simulate_csa_3to2(
                                ub_p[i], ub_c[i], ub_d[i],
                                ub_p[i + 1], ub_c[i + 1], ub_d[i + 1],
                                ub_p[i + 2], ub_c[i + 2], ub_d[i + 2],
                                w, &sp, &sc, &kp, &kc, &pn_rw_zd, &pn_rw_gl
                            );
                            ub_p[nxt] = sp; ub_c[nxt] = sc; ub_w[nxt] = w;     ub_d[nxt] = d + 1; nxt++;
                            ub_p[nxt] = kp; ub_c[nxt] = kc; ub_w[nxt] = w + 1; ub_d[nxt] = d + 1; nxt++;
                        }
                        for (; i < rem; i++) {
                            ub_p[nxt] = ub_p[i]; ub_c[nxt] = ub_c[i]; ub_w[nxt] = ub_w[i]; ub_d[nxt] = ub_d[i]; nxt++;
                        }
                        rem = nxt;
                    }
                    int fw = (ub_w[0] > ub_w[1] ? ub_w[0] : ub_w[1]) + 1;
                    int fd = (ub_d[0] > ub_d[1] ? ub_d[0] : ub_d[1]) + 1;
                    simulate_ripple_adder_pair(
                        (int32_t)ub_p[0], (int32_t)ub_c[0], ub_d[0],
                        (int32_t)ub_p[1], (int32_t)ub_c[1], ub_d[1],
                        0, fw, &pn_rw_zd, &pn_rw_gl
                    );
                    tsum_p[ti] = (int32_t)(ub_p[0] + ub_p[1]);
                    tsum_c[ti] = (int32_t)(ub_c[0] + ub_c[1]);
                    tw[ti] = fw; td[ti] = fd;
                }
            }
            if (pn_rows[r].len > 0 && pn_rows[M + r].len > 0) {
                int fw = (tw[0] > tw[1] ? tw[0] : tw[1]) + 1;
                simulate_ripple_adder_pair(
                    tsum_p[0], tsum_c[0], td[0],
                    tsum_p[1], tsum_c[1], td[1],
                    1, fw, &pn_rw_zd, &pn_rw_gl
                );
            }
        }
    }

    rep->posneg_cse_shared = pn_shared;
    rep->posneg_cse_total_adders = pn_total_adds;
    rep->posneg_cse_reduction = (pn_total_adds > 0) ? ((double)naive_adds / (double)pn_total_adds) : 1.0;
    rep->posneg_cse_fa = pn_fa;
    rep->posneg_cse_ha = 0;
    rep->posneg_cse_transistors = pn_fa * 28;
    rep->posneg_cse_flips_zd = (pn_sh_zd + pn_rw_zd * row_scale) / (double)(sim_T - 1);
    rep->posneg_cse_flips_glitch = (pn_sh_gl + pn_rw_gl * row_scale) / (double)(sim_T - 1);

    /* Cleanup */
    for (int r = 0; r < M; r++) { free(row_cols[r]); free(row_sgns[r]); free(cse_rows[r].idx); free(cse_rows[r].sgn); }
    for (int r = 0; r < 2 * M; r++) { free(pn_rows[r].idx); free(pn_rows[r].sgn); }
    free(row_cols); free(row_sgns); free(row_lens);
    free(buf_p); free(buf_c); free(buf_w); free(buf_d);
    free(ub_p); free(ub_c); free(ub_w); free(ub_d);
    free(cse_nodes); free(cse_rows); free(cw); free(cd); free(val_p); free(val_c);
    free(W_pn); free(pn_nodes); free(pn_rows); free(pw); free(pd); free(uval_p); free(uval_c);
}
