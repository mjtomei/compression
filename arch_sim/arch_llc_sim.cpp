// arch_llc_sim.cpp
// Publication-grade Trace-Driven Compressed-LLC (Q24-Cap {1x,2x,4x} PRIMARY + DCC-8B Reference)
// + DDR5/CXL 3.0 Architectural Simulator + Closed-Loop Simulator Feedback Exporter!
//
// Compile on x86_64:
//   g++ -O3 -march=native -fopenmp -std=c++17 arch_llc_sim.cpp /home/matt/compression/cache_classical_codecs.c -o arch_llc_sim -lm

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
int bdi_bench_line(const uint8_t *in, int nbytes);
int fpc_bench_line(const uint8_t *in, int nbytes);
int bpc_bench_line(const uint8_t *in, int nbytes);
int cpack_bench_line(const uint8_t *in, int nbytes);
}

#pragma pack(push, 1)
struct LlcTraceHeader {
    uint32_t magic0;
    uint32_t magic1;
    uint32_t version;
    uint32_t record_size;
    uint32_t l1_kb;
    uint32_t l1_ways;
    uint32_t l2_kb;
    uint32_t l2_ways;
    uint64_t skip_insns;
    uint64_t reserved[3];
};

struct LlcTraceRec {
    uint64_t instr_count;
    uint64_t line_addr;
    uint32_t flags;      // bit 0: is_writeback, bit 1: is_write_miss, bits 8..15: subline64
    uint32_t valid_mask;
    uint8_t  data[256];
};

struct NeuralSidecarHeader {
    char     magic[8];          // "NSIDE001"
    char     model_name[64];
    uint32_t line_bytes;        // 64, 128, or 256
    uint32_t num_records;
    float    decode_cycles;
    float    energy_d2_nj;
    float    energy_b2_nj;
    float    area_7nm_mm2;
    float    area_3nm_mm2;
    uint32_t reserved[4];
};

struct FeedbackRec {
    int32_t  target_bits;
    int32_t  current_bits;
    int32_t  gap_bits;
    int32_t  set_free_qslots;
    float    miss_weight;          // Clean raw causal indicator (1.0=confirmed reref miss/trigger, 0.25=eviction)
    float    neighbor_incomp_frac; // Raw fraction [0..1] of set slots held by 1x incompressible neighbors
    uint32_t line_bytes;
    uint32_t event_type;           // 1=victim_reref, 2=trigger_of_reref, 3=eviction_victim, 4=eviction_trigger
    uint8_t  line_data[256];       // first line_bytes valid
};
#pragma pack(pop)

static_assert(sizeof(LlcTraceRec) == 280, "LlcTraceRec must be 280B");

static inline const uint8_t *extract_line_ptr(const LlcTraceRec &rec, int L) {
    if (L == 256) return rec.data;
    if (L == 128) return rec.data + (rec.line_addr & 128ULL);
    return rec.data + (rec.line_addr & 192ULL);
}

// ============================================================================
// 1. BIT-EXACT ROUND-TRIP VERIFIED CLASSICAL CODECS (FP-XOR, EBPC, SC2-Byte, SC2-Word32)
// ============================================================================

struct BitWriter {
    std::vector<uint8_t> buf;
    uint64_t acc = 0;
    int nbits = 0;
    int total_bits = 0;

    inline void push(uint64_t val, int len) {
        total_bits += len;
        if (buf.capacity() == 0) return;
        acc = (acc << len) | (val & ((len == 64) ? ~0ULL : ((1ULL << len) - 1ULL)));
        nbits += len;
        while (nbits >= 8) {
            nbits -= 8;
            buf.push_back((uint8_t)((acc >> nbits) & 0xFF));
        }
    }
    inline void finish() {
        if (buf.capacity() == 0) return;
        if (nbits > 0) {
            buf.push_back((uint8_t)((acc << (8 - nbits)) & 0xFF));
            nbits = 0;
        }
    }
};

struct BitReader {
    const uint8_t *data;
    size_t len;
    size_t byte_pos = 0;
    uint64_t acc = 0;
    int nbits = 0;

    inline uint64_t read(int n) {
        while (nbits < n) {
            acc = (acc << 8) | (byte_pos < len ? data[byte_pos++] : 0);
            nbits += 8;
        }
        nbits -= n;
        return (acc >> nbits) & ((n == 64) ? ~0ULL : ((1ULL << n) - 1ULL));
    }
};

static int fpxor_bench_line(const uint8_t *blk, int nbytes, bool verify) {
    int nw = nbytes / 4;
    int raw_bits = nbytes * 8 + 1;
    uint32_t ws[64];
    memcpy(ws, blk, nbytes);

    BitWriter bw;
    if (verify) bw.buf.reserve(nbytes + 8);
    bw.push(1, 1);
    if (ws[0] == 0) {
        bw.push(0, 1);
    } else {
        bw.push(1, 1);
        bw.push(ws[0], 32);
    }
    for (int i = 1; i < nw; i++) {
        uint32_t x = ws[i] ^ ws[i - 1];
        if (x == 0) {
            bw.push(0, 1);
        } else {
            int lz = __builtin_clz(x);
            int tz = __builtin_ctz(x);
            if (lz > 15) lz = 15;
            if (tz > 15) tz = 15;
            if (lz + tz >= 32) tz = 31 - lz;
            int mid_len = 32 - lz - tz;
            uint32_t mid_val = (x >> tz) & ((mid_len == 32) ? 0xFFFFFFFFu : ((1u << mid_len) - 1u));
            bw.push(1, 1);
            bw.push((uint32_t)lz, 4);
            bw.push((uint32_t)tz, 4);
            bw.push(mid_val, mid_len);
        }
    }
    if (bw.total_bits >= raw_bits) return raw_bits;

    if (verify) {
        bw.finish();
        BitReader br{bw.buf.data(), bw.buf.size()};
        assert(br.read(1) == 1);
        uint32_t out_w[64];
        out_w[0] = (br.read(1) == 0) ? 0u : (uint32_t)br.read(32);
        for (int i = 1; i < nw; i++) {
            if (br.read(1) == 0) out_w[i] = out_w[i - 1];
            else {
                int lz = (int)br.read(4);
                int tz = (int)br.read(4);
                int mid_len = 32 - lz - tz;
                uint32_t mid_val = (uint32_t)br.read(mid_len);
                out_w[i] = out_w[i - 1] ^ (mid_val << tz);
            }
        }
        if (memcmp(out_w, blk, nbytes) != 0) {
            fprintf(stderr, "FATAL: FP-XOR round-trip verify failed!\n");
            exit(1);
        }
    }
    return bw.total_bits;
}

static int ebpc_bench_line(const uint8_t *blk, int nbytes, int bpc_bits_already, bool verify) {
    int nhw = nbytes / 2;
    int raw_bits = nbytes * 8 + 1;
    uint16_t hws[128];
    memcpy(hws, blk, nbytes);

    int nz_cnt = 0;
    for (int i = 0; i < nhw; i++) if (hws[i] != 0) nz_cnt++;
    int zrl_bits = 0;
    if (nz_cnt == 0) {
        zrl_bits = 2;
    } else {
        BitWriter bw;
        if (verify) bw.buf.reserve(nbytes + 8);
        bw.push(1, 1);
        bw.push(1, 1);
        for (int i = 0; i < nhw; i++) bw.push(hws[i] != 0 ? 1 : 0, 1);
        int prev_hi = -1;
        for (int i = 0; i < nhw; i++) {
            if (hws[i] == 0) continue;
            int hi = (hws[i] >> 8) & 0xFF;
            int lo = hws[i] & 0xFF;
            if (hi == prev_hi) {
                bw.push(1, 1);
                bw.push(lo, 8);
            } else {
                bw.push(0, 1);
                bw.push(hws[i], 16);
                prev_hi = hi;
            }
        }
        zrl_bits = bw.total_bits;
        if (verify && zrl_bits < raw_bits) {
            bw.finish();
            BitReader br{bw.buf.data(), bw.buf.size()};
            assert(br.read(1) == 1 && br.read(1) == 1);
            uint8_t bm[128];
            for (int i = 0; i < nhw; i++) bm[i] = (uint8_t)br.read(1);
            uint16_t dec[128];
            int p_hi = -1;
            for (int i = 0; i < nhw; i++) {
                if (!bm[i]) dec[i] = 0;
                else if (br.read(1) == 1) dec[i] = (uint16_t)((p_hi << 8) | (uint16_t)br.read(8));
                else {
                    dec[i] = (uint16_t)br.read(16);
                    p_hi = (dec[i] >> 8) & 0xFF;
                }
            }
            if (memcmp(dec, blk, nbytes) != 0) {
                fprintf(stderr, "FATAL: EBPC round-trip verify failed!\n");
                exit(1);
            }
        }
    }
    return std::min(raw_bits, std::min(bpc_bits_already + 1, zrl_bits));
}

struct CanonHuff {
    std::vector<uint32_t> code;
    std::vector<uint8_t> len;
    std::vector<int> left, right, sym;

    void build(const std::vector<double> &weights) {
        int n = (int)weights.size();
        code.assign(n, 0);
        len.assign(n, 0);
        if (n <= 1) {
            if (n == 1) { code[0] = 0; len[0] = 1; }
            return;
        }
        std::vector<int> parent(2 * n - 1, -1);
        using PQItem = std::pair<double, int>;
        std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
        for (int i = 0; i < n; i++) pq.push({std::max(weights[i], 1e-9), i});
        int nxt = n;
        while (pq.size() > 1) {
            auto a = pq.top(); pq.pop();
            auto b = pq.top(); pq.pop();
            parent[a.second] = nxt;
            parent[b.second] = nxt;
            pq.push({a.first + b.first, nxt});
            nxt++;
        }
        std::vector<std::pair<int, int>> lens;
        lens.reserve(n);
        for (int i = 0; i < n; i++) {
            int d = 0, c = i;
            while (parent[c] != -1) { d++; c = parent[c]; }
            lens.push_back({d, i});
        }
        std::sort(lens.begin(), lens.end());
        uint32_t cur_code = 0;
        int prev_l = 0;
        left.assign(1, -1);
        right.assign(1, -1);
        sym.assign(1, -1);
        for (auto [l, s] : lens) {
            if (l > prev_l) { cur_code <<= (l - prev_l); prev_l = l; }
            code[s] = cur_code;
            len[s] = (uint8_t)l;
            int node = 0;
            for (int b = l - 1; b >= 0; b--) {
                int bit = (cur_code >> b) & 1;
                int next_node = bit ? right[node] : left[node];
                if (next_node == -1) {
                    next_node = (int)left.size();
                    if (bit) right[node] = next_node;
                    else     left[node] = next_node;
                    left.push_back(-1);
                    right.push_back(-1);
                    sym.push_back(-1);
                }
                node = next_node;
            }
            sym[node] = s;
            cur_code++;
        }
    }

    inline int decode_one(BitReader &br) const {
        int node = 0;
        while (sym[node] == -1) {
            int bit = (int)br.read(1);
            node = bit ? right[node] : left[node];
            assert(node != -1);
        }
        return sym[node];
    }
};

struct Sc2Word32 {
    static constexpr int TOP_K = 1024;
    std::unordered_map<uint32_t, int> word_to_id;
    std::vector<uint32_t> id_to_word;
    CanonHuff huff;
    int esc_id = 0;

    void train_from_records(const std::vector<LlcTraceRec> &recs, size_t n_train, int L) {
        std::unordered_map<uint32_t, uint64_t> counts;
        counts.reserve(1 << 16);
        size_t stride = std::max<size_t>(1, n_train / 50000);
        uint64_t total_w = 0;
        for (size_t i = 0; i < n_train; i += stride) {
            const uint8_t *p = extract_line_ptr(recs[i], L);
            int nw = L / 4;
            for (int j = 0; j < nw; j++) {
                uint32_t w;
                memcpy(&w, p + j * 4, 4);
                counts[w]++;
                total_w++;
            }
        }
        std::vector<std::pair<uint64_t, uint32_t>> items;
        items.reserve(counts.size());
        for (auto &kv : counts) items.push_back({kv.second, kv.first});
        size_t k = std::min<size_t>(TOP_K, items.size());
        std::partial_sort(items.begin(), items.begin() + k, items.end(),
                          [](const auto &a, const auto &b) { return a.first > b.first; });
        word_to_id.clear();
        word_to_id.reserve(k * 2);
        id_to_word.resize(k);
        std::vector<double> weights;
        weights.reserve(k + 1);
        uint64_t top_sum = 0;
        for (size_t i = 0; i < k; i++) {
            word_to_id[items[i].second] = (int)i;
            id_to_word[i] = items[i].second;
            weights.push_back((double)items[i].first);
            top_sum += items[i].first;
        }
        esc_id = (int)k;
        weights.push_back((double)((total_w > top_sum) ? (total_w - top_sum) : 1));
        huff.build(weights);
    }

    int bench_line(const uint8_t *blk, int nbytes, bool verify) const {
        int nw = nbytes / 4;
        int raw_bits = nbytes * 8 + 1;
        uint32_t ws[64];
        memcpy(ws, blk, nbytes);
        int esc_len = huff.len[esc_id];
        int total = 1;
        for (int i = 0; i < nw; i++) {
            auto it = word_to_id.find(ws[i]);
            total += (it != word_to_id.end()) ? huff.len[it->second] : (esc_len + 32);
        }
        if (total >= raw_bits) return raw_bits;
        if (verify) {
            BitWriter bw;
            bw.buf.reserve(nbytes + 8);
            bw.push(1, 1);
            for (int i = 0; i < nw; i++) {
                auto it = word_to_id.find(ws[i]);
                if (it != word_to_id.end()) bw.push(huff.code[it->second], huff.len[it->second]);
                else {
                    bw.push(huff.code[esc_id], huff.len[esc_id]);
                    bw.push(ws[i], 32);
                }
            }
            bw.finish();
            BitReader br{bw.buf.data(), bw.buf.size()};
            assert(br.read(1) == 1);
            uint32_t dec[64];
            for (int i = 0; i < nw; i++) {
                int s = huff.decode_one(br);
                dec[i] = (s == esc_id) ? (uint32_t)br.read(32) : id_to_word[s];
            }
            if (memcmp(dec, blk, nbytes) != 0) {
                fprintf(stderr, "FATAL: SC2-Word32 round-trip verify failed!\n");
                exit(1);
            }
        }
        return total;
    }
};

struct Sc2ByteUniv {
    CanonHuff huff;
    void init_universal() {
        std::vector<double> w(256, 1.0);
        w[0] = 60.0; w[255] = 8.0;
        for (int b = 1; b < 32; b++) w[b] = 3.5;
        for (int b = 32; b < 127; b++) w[b] = 4.0;
        w[' '] = 14.0; w['e'] = 10.0; w['t'] = 8.0; w['a'] = 7.5; w['o'] = 7.0;
        w['i'] = 7.0; w['n'] = 7.0; w['s'] = 6.5; w['r'] = 6.5; w['0'] = 6.0;
        huff.build(w);
    }
    int bench_line(const uint8_t *blk, int nbytes, bool verify) const {
        int raw_bits = nbytes * 8 + 1;
        int total = 1;
        for (int i = 0; i < nbytes; i++) total += huff.len[blk[i]];
        if (total >= raw_bits) return raw_bits;
        if (verify) {
            BitWriter bw;
            bw.buf.reserve(nbytes + 8);
            bw.push(1, 1);
            for (int i = 0; i < nbytes; i++) bw.push(huff.code[blk[i]], huff.len[blk[i]]);
            bw.finish();
            BitReader br{bw.buf.data(), bw.buf.size()};
            assert(br.read(1) == 1);
            uint8_t dec[256];
            for (int i = 0; i < nbytes; i++) dec[i] = (uint8_t)huff.decode_one(br);
            if (memcmp(dec, blk, nbytes) != 0) {
                fprintf(stderr, "FATAL: SC2-Byte-Univ round-trip verify failed!\n");
                exit(1);
            }
        }
        return total;
    }
};

// ============================================================================
// 2. PRECOMPUTED PER-RECORD CODEC OUTCOME
// ============================================================================

struct CodecLineResult {
    uint16_t bits;
    uint8_t  decode_cyc;
    uint8_t  mode;          // 0=Raw, 1=BDI, 2=BPC/EBPC, 3=Other/Neural
    float    codec_d2_nj;
    float    codec_b2_nj;
};

struct CodecSpec {
    std::string name;
    bool is_compressed = true;
    float enc_d2_nj = 0.0f;
    float enc_b2_nj = 0.0f;
    float area_7nm_mm2 = 0.0f;
    float area_3nm_mm2 = 0.0f;
    std::vector<CodecLineResult> per_rec;
};

// ============================================================================
// 3. Q24-CAP ({1x, 2x, 4x} PRIMARY) & DCC-8B COMPRESSED-LLC + DDR5/CXL SIMULATOR
// ============================================================================

enum class CacheArch {
    Q24_CAP,  // Primary hardware quantization: {1x (<=100%), 2x (<=50%), 4x (<=25%)} quarter-slots
    Q248_CAP, // Extended power-of-2 quantization: {1x, 2x, 4x, 8x (<=12.5%)} eighth-slots (32B @ 256B!)
    DCC_8B    // Fine-grained 8B decoupled sectors reference
};

struct CacheEntry {
    uint64_t tag = 0;
    uint64_t lru = 0;
    uint16_t units = 0;         // Q24_CAP: quarter-slots in {1, 2, 4}; DCC_8B: 8B sectors in [1..L/8]
    uint16_t comp_bytes = 0;    // bytes transferred on compressed CXL/DRAM link
    uint16_t raw_bits = 0;      // original compressed bit count (for feedback exporter)
    uint32_t rec_idx = 0;       // trace index of payload (for feedback exporter)
    uint8_t  decode_cyc = 0;
    float    dec_d2_nj = 0.0f;
    float    dec_b2_nj = 0.0f;
    bool     valid = false;
    bool     dirty = false;
};

struct SimMetrics {
    std::string codec_name;
    std::string arch_name;
    int line_bytes = 64;
    int llc_mb = 8;
    int tag_mult = 2;

    double mean_bpb = 8.0;
    double comp_ratio = 1.0;
    double q24_ratio = 1.0;     // Exact {1x, 2x, 4x} theoretical packing capacity
    double q248_ratio = 1.0;    // Exact {1x, 2x, 4x, 8x} theoretical packing capacity
    double sec8_ratio = 1.0;    // Exact 8B-sector packing capacity
    double q24_bucket_pct[3] = {100.0, 0.0, 0.0};       // {1x full, 2x half, 4x quarter}
    double q248_bucket_pct[4] = {100.0, 0.0, 0.0, 0.0}; // {1x, 2x, 4x, 8x}
    double mode_pct[4] = {0, 0, 0, 0};

    uint64_t roi_insns = 0;
    uint64_t llc_reads = 0;
    uint64_t llc_read_misses = 0;
    uint64_t llc_wb_in = 0;
    uint64_t llc_wb_out = 0;
    double llc_mpki = 0.0;
    double llc_hit_rate_pct = 0.0;
    double eff_capacity_x = 1.0;
    double avg_hit_decode_cyc = 0.0;
    double dram_uncomp_b_per_ki = 0.0;
    double dram_comp_b_per_ki = 0.0;

    double amat_ddr5_cyc = 0.0;
    double amat_cxl_cyc = 0.0;
    double cpi_ddr5 = 0.0;
    double cpi_cxl = 0.0;
    double energy_ddr5_d2_nj_ki = 0.0;
    double energy_ddr5_b2_nj_ki = 0.0;
    double energy_cxl_d2_nj_ki = 0.0;
    double energy_cxl_b2_nj_ki = 0.0;
    double energy_cxl_comp_d2_nj_ki = 0.0;
    double energy_cxl_comp_b2_nj_ki = 0.0;
};

static SimMetrics run_compressed_llc_sim(
    const std::vector<LlcTraceRec> &recs,
    const CodecSpec &cspec,
    CacheArch arch,
    int L,
    int llc_mb,
    int tag_mult,
    size_t warmup_recs,
    std::vector<FeedbackRec> *feedback_out = nullptr,
    size_t max_feedback_samples = 4096,
    bool only_reref_triggers = false)
{
    SimMetrics m;
    m.codec_name = cspec.name;
    m.arch_name = (arch == CacheArch::Q24_CAP) ? "Q24_Cap"
                  : (arch == CacheArch::Q248_CAP ? "Q248_Cap" : "DCC_8B");
    m.line_bytes = L;
    m.llc_mb = llc_mb;
    m.tag_mult = cspec.is_compressed ? tag_mult : 1;

    constexpr int BASE_WAYS = 16;
    const int units_per_line = (arch == CacheArch::Q24_CAP) ? 4
                               : (arch == CacheArch::Q248_CAP ? 8 : (L / 8));
    const int units_per_set = BASE_WAYS * units_per_line;
    const int ways_tags = BASE_WAYS * m.tag_mult;
    uint64_t llc_bytes = (uint64_t)llc_mb * 1024ULL * 1024ULL;
    uint64_t num_sets = llc_bytes / ((uint64_t)BASE_WAYS * (uint64_t)L);
    assert(num_sets > 0 && (num_sets & (num_sets - 1)) == 0);
    uint64_t set_mask = num_sets - 1;
    int line_shift = (L == 64) ? 6 : (L == 128 ? 7 : 8);

    std::vector<CacheEntry> table(num_sets * (uint64_t)ways_tags);
    std::vector<int> used_units(num_sets, 0);
    std::vector<int> used_ways(num_sets, 0);

    // Exact per-tag shadow map storing BOTH victim AND the triggering line that evicted it!
    // When ANY evicted victim is later re-referenced (at ANY reuse distance!), we log its exact causal trigger!
    struct EvictShadow {
        uint64_t victim_tag = UINT64_MAX;
        uint32_t victim_rec_idx = 0;
        uint16_t victim_bits = 0;
        uint32_t trigger_rec_idx = 0;
        uint16_t trigger_bits = 0;
        float    incomp_frac = 0.0f;
        int16_t  free_qslots = 0;
        bool     logged_reref = false;
    };
    std::unordered_map<uint64_t, EvictShadow> evict_map;
    if (feedback_out) {
        evict_map.reserve(1 << 18);
    }

    uint64_t clock_lru = 1;
    uint64_t live_lines_total = 0;

    double sum_bits = 0.0;
    double sum_q24_qslots = 0.0;
    double sum_q248_eslots = 0.0;
    double sum_sec8_bytes = 0.0;
    uint64_t roi_cnt = 0;
    uint64_t mode_cnt[4] = {0, 0, 0, 0};
    uint64_t q24_cnt[3] = {0, 0, 0};     // 0=1x, 1=2x, 2=4x
    uint64_t q248_cnt[4] = {0, 0, 0, 0}; // 0=1x, 1=2x, 2=4x, 3=8x

    double sum_hit_dec_cyc = 0.0;
    double sum_codec_d2_nj = 0.0;
    double sum_codec_b2_nj = 0.0;
    uint64_t dram_read_uncomp_bytes = 0;
    uint64_t dram_wb_uncomp_bytes = 0;
    uint64_t dram_read_comp_bytes = 0;
    uint64_t dram_wb_comp_bytes = 0;

    double cap_samples_sum = 0.0;
    uint64_t cap_samples_cnt = 0;

    // Feedback reservoir helpers (stores RAW observables — no baked-in heuristic weighting!)
    uint64_t fb_seen = 0;
    uint64_t fb_rng = 0x517CC1B727220A95ULL ^ ((uint64_t)L << 32) ^ (uint64_t)llc_mb;
    auto maybe_record_feedback = [&](const uint8_t *line_ptr, int cur_bits, float incomp_frac,
                                     int free_qslots, uint32_t ev_type) {
        if (!feedback_out) return;
        if (only_reref_triggers && ev_type != 2u) return;
        int half_b = L * 4; // 2x threshold
        int qtr_b  = L * 2; // 4x threshold
        if (cur_bits <= qtr_b) return; // already at max 4x quarter-slot

        int tgt_bits = (cur_bits > half_b) ? half_b : qtr_b;
        FeedbackRec fr{};
        fr.target_bits = tgt_bits;
        fr.current_bits = cur_bits;
        fr.gap_bits = cur_bits - tgt_bits;
        fr.set_free_qslots = free_qslots;
        fr.miss_weight = (ev_type == 1u || ev_type == 2u) ? 1.0f : 0.25f; // raw causal indicator
        fr.neighbor_incomp_frac = incomp_frac;
        fr.line_bytes = (uint32_t)L;
        fr.event_type = ev_type; // 1=victim_reref, 2=trigger_of_reref, 3=eviction_victim, 4=eviction_trigger
        memcpy(fr.line_data, line_ptr, L);

        fb_seen++;
        if (feedback_out->size() < max_feedback_samples) {
            feedback_out->push_back(fr);
        } else {
            fb_rng ^= fb_rng >> 12; fb_rng ^= fb_rng << 25; fb_rng ^= fb_rng >> 27;
            uint64_t r = (fb_rng * 2685821657736338717ULL) % fb_seen;
            if (r < max_feedback_samples) {
                (*feedback_out)[r] = fr;
            }
        }
    };

    auto calc_incomp_frac = [&](uint64_t set_idx) -> float {
        const CacheEntry *set_ptr = &table[set_idx * ways_tags];
        int incomp_u = 0;
        for (int w = 0; w < ways_tags; w++) {
            if (set_ptr[w].valid && set_ptr[w].units == units_per_line) {
                incomp_u += set_ptr[w].units;
            }
        }
        return (float)incomp_u / (float)units_per_set;
    };

    auto evict_until_fit = [&](uint64_t set_idx, int need_u, int need_way, int protect_way,
                               bool in_roi, uint32_t trig_rec_idx, uint16_t trig_bits) -> bool {
        CacheEntry *set_ptr = &table[set_idx * ways_tags];
        bool evicted_any = false;
        while ((units_per_set - used_units[set_idx]) < need_u ||
               (ways_tags - used_ways[set_idx]) < need_way) {
            int vic = -1;
            uint64_t min_l = UINT64_MAX;
            for (int w = 0; w < ways_tags; w++) {
                if (w == protect_way || !set_ptr[w].valid) continue;
                if (set_ptr[w].lru < min_l) {
                    min_l = set_ptr[w].lru;
                    vic = w;
                }
            }
            if (vic < 0) break;
            evicted_any = true;
            if (feedback_out && in_roi) {
                float incomp_f = calc_incomp_frac(set_idx);
                int free_q = units_per_set - used_units[set_idx];
                evict_map[set_ptr[vic].tag] = {
                    set_ptr[vic].tag,
                    set_ptr[vic].rec_idx,
                    set_ptr[vic].raw_bits,
                    trig_rec_idx,
                    trig_bits,
                    incomp_f,
                    (int16_t)free_q,
                    false
                };
                if (set_ptr[vic].units > 1) {
                    maybe_record_feedback(extract_line_ptr(recs[set_ptr[vic].rec_idx], L),
                                          set_ptr[vic].raw_bits, incomp_f, free_q, 3u);
                }
            }
            if (set_ptr[vic].dirty && in_roi) {
                m.llc_wb_out++;
                dram_wb_uncomp_bytes += (uint64_t)L;
                dram_wb_comp_bytes += (uint64_t)set_ptr[vic].comp_bytes;
            }
            used_units[set_idx] -= set_ptr[vic].units;
            used_ways[set_idx]--;
            live_lines_total--;
            set_ptr[vic].valid = false;
            set_ptr[vic].dirty = false;
        }
        return evicted_any;
    };

    size_t N = recs.size();
    uint64_t roi_start_insn = (warmup_recs < N) ? recs[warmup_recs].instr_count : 0;
    uint64_t roi_end_insn = (N > 0) ? recs[N - 1].instr_count : 0;
    const int half_bits = L * 4;
    const int qtr_bits = L * 2;
    const int eth_bits = L * 1; // 12.5% = 8x (64b @ 64B, 128b @ 128B, 256b @ 256B)
    const int sec8_per_line = L / 8;

    for (size_t i = 0; i < N; i++) {
        bool in_roi = (i >= warmup_recs);
        const LlcTraceRec &rec = recs[i];
        const CodecLineResult &cr = cspec.per_rec[i];
        bool is_wb = (rec.flags & 1u) != 0;

        uint64_t llc_tag = rec.line_addr >> line_shift;
        uint64_t set_idx = llc_tag & set_mask;
        CacheEntry *set_ptr = &table[set_idx * ways_tags];

        // Compute Q24-Cap {1x,2x,4x}, Q248-Cap {1x,2x,4x,8x}, & DCC-8B sectors
        int q_slots = 4, q_bucket = 0;
        int e_slots = 8, e_bucket = 0;
        if (cspec.is_compressed) {
            if ((int)cr.bits <= qtr_bits)       { q_slots = 1; q_bucket = 2; }
            else if ((int)cr.bits <= half_bits) { q_slots = 2; q_bucket = 1; }
            else                                { q_slots = 4; q_bucket = 0; }

            if ((int)cr.bits <= eth_bits)       { e_slots = 1; e_bucket = 3; } // 8x eighth-slot!
            else if ((int)cr.bits <= qtr_bits)  { e_slots = 2; e_bucket = 2; } // 4x quarter-slot
            else if ((int)cr.bits <= half_bits) { e_slots = 4; e_bucket = 1; } // 2x half-slot
            else                                { e_slots = 8; e_bucket = 0; } // 1x full-slot (raw!)
        }
        int sec8_k = cspec.is_compressed
                         ? std::min(sec8_per_line, std::max(1, (int)((cr.bits + 63) / 64)))
                         : sec8_per_line;

        int alloc_u = (arch == CacheArch::Q24_CAP) ? q_slots
                      : (arch == CacheArch::Q248_CAP ? e_slots : sec8_k);
        // Hardware bonus: if a line falls in 1x (full-slot), store UNCOMPRESSED -> 0 decode cycles & 0 decode energy!
        bool stored_raw = (!cspec.is_compressed) ||
                          (arch == CacheArch::Q24_CAP ? (q_slots == 4)
                           : (arch == CacheArch::Q248_CAP ? (e_slots == 8) : (sec8_k == sec8_per_line)));
        uint8_t eff_dec_cyc = stored_raw ? 0 : cr.decode_cyc;
        float eff_d2_nj = stored_raw ? 0.0f : cr.codec_d2_nj;
        float eff_b2_nj = stored_raw ? 0.0f : cr.codec_b2_nj;
        int cbytes = (arch == CacheArch::Q24_CAP) ? (q_slots * (L / 4))
                     : (arch == CacheArch::Q248_CAP ? (e_slots * (L / 8)) : (sec8_k * 8));

        if (in_roi) {
            roi_cnt++;
            sum_bits += (double)cr.bits;
            sum_q24_qslots += (double)q_slots;
            sum_q248_eslots += (double)e_slots;
            sum_sec8_bytes += (double)(sec8_k * 8);
            q24_cnt[q_bucket]++;
            q248_cnt[e_bucket]++;
            mode_cnt[stored_raw ? 0 : (cr.mode & 3)]++;
            if ((roi_cnt & 1023ULL) == 0) {
                cap_samples_sum += (double)(live_lines_total * (uint64_t)L) / (double)llc_bytes;
                cap_samples_cnt++;
            }
        }

        int hit_w = -1;
        for (int w = 0; w < ways_tags; w++) {
            if (set_ptr[w].valid && set_ptr[w].tag == llc_tag) {
                hit_w = w;
                break;
            }
        }

        if (!is_wb) {
            if (in_roi) m.llc_reads++;
            if (hit_w >= 0) {
                set_ptr[hit_w].lru = ++clock_lru;
                if (in_roi) {
                    sum_hit_dec_cyc += (double)set_ptr[hit_w].decode_cyc;
                    sum_codec_d2_nj += (double)set_ptr[hit_w].dec_d2_nj;
                    sum_codec_b2_nj += (double)set_ptr[hit_w].dec_b2_nj;
                }
            } else {
                if (in_roi) {
                    m.llc_read_misses++;
                    dram_read_uncomp_bytes += (uint64_t)L;
                    dram_read_comp_bytes += (uint64_t)cbytes;
                    sum_codec_d2_nj += (double)cspec.enc_d2_nj;
                    sum_codec_b2_nj += (double)cspec.enc_b2_nj;
                }
                // Check if this miss was previously evicted -> CONFIRMED CAPACITY MISS!
                // Attribute cleanly to BOTH the re-referenced victim (ev=1) AND the triggering line that evicted it (ev=2)!
                if (feedback_out && in_roi) {
                    auto it = evict_map.find(llc_tag);
                    if (it != evict_map.end() && !it->second.logged_reref) {
                        EvictShadow &es = it->second;
                        es.logged_reref = true;
                        // 1. Log the re-referenced victim line (ev_type=1)
                        maybe_record_feedback(extract_line_ptr(recs[es.victim_rec_idx], L),
                                              es.victim_bits, es.incomp_frac, es.free_qslots, 1u);
                        // 2. Log the triggering line that caused this victim's eviction (ev_type=2)!
                        maybe_record_feedback(extract_line_ptr(recs[es.trigger_rec_idx], L),
                                              es.trigger_bits, es.incomp_frac, es.free_qslots, 2u);
                    }
                }
                int free_before = units_per_set - used_units[set_idx];
                bool did_evict = evict_until_fit(set_idx, alloc_u, 1, -1, in_roi, (uint32_t)i, cr.bits);
                if (feedback_out && in_roi && did_evict) {
                    float incomp_f = calc_incomp_frac(set_idx);
                    maybe_record_feedback(extract_line_ptr(rec, L), cr.bits, incomp_f, free_before, 4u);
                }
                int slot = -1;
                for (int w = 0; w < ways_tags; w++) if (!set_ptr[w].valid) { slot = w; break; }
                assert(slot >= 0);
                set_ptr[slot].valid = true;
                set_ptr[slot].dirty = false;
                set_ptr[slot].tag = llc_tag;
                set_ptr[slot].lru = ++clock_lru;
                set_ptr[slot].units = (uint16_t)alloc_u;
                set_ptr[slot].comp_bytes = (uint16_t)cbytes;
                set_ptr[slot].raw_bits = cr.bits;
                set_ptr[slot].rec_idx = (uint32_t)i;
                set_ptr[slot].decode_cyc = eff_dec_cyc;
                set_ptr[slot].dec_d2_nj = eff_d2_nj;
                set_ptr[slot].dec_b2_nj = eff_b2_nj;
                used_units[set_idx] += alloc_u;
                used_ways[set_idx]++;
                live_lines_total++;
            }
        } else {
            if (in_roi) {
                m.llc_wb_in++;
                sum_codec_d2_nj += (double)cspec.enc_d2_nj;
                sum_codec_b2_nj += (double)cspec.enc_b2_nj;
            }
            if (hit_w >= 0) {
                int delta = alloc_u - (int)set_ptr[hit_w].units;
                if (delta > 0) evict_until_fit(set_idx, delta, 0, hit_w, in_roi, (uint32_t)i, cr.bits);
                used_units[set_idx] += delta;
                set_ptr[hit_w].units = (uint16_t)alloc_u;
                set_ptr[hit_w].comp_bytes = (uint16_t)cbytes;
                set_ptr[hit_w].raw_bits = cr.bits;
                set_ptr[hit_w].rec_idx = (uint32_t)i;
                set_ptr[hit_w].decode_cyc = eff_dec_cyc;
                set_ptr[hit_w].dec_d2_nj = eff_d2_nj;
                set_ptr[hit_w].dec_b2_nj = eff_b2_nj;
                set_ptr[hit_w].dirty = true;
                set_ptr[hit_w].lru = ++clock_lru;
            } else {
                evict_until_fit(set_idx, alloc_u, 1, -1, in_roi, (uint32_t)i, cr.bits);
                int slot = -1;
                for (int w = 0; w < ways_tags; w++) if (!set_ptr[w].valid) { slot = w; break; }
                assert(slot >= 0);
                set_ptr[slot].valid = true;
                set_ptr[slot].dirty = true;
                set_ptr[slot].tag = llc_tag;
                set_ptr[slot].lru = ++clock_lru;
                set_ptr[slot].units = (uint16_t)alloc_u;
                set_ptr[slot].comp_bytes = (uint16_t)cbytes;
                set_ptr[slot].raw_bits = cr.bits;
                set_ptr[slot].rec_idx = (uint32_t)i;
                set_ptr[slot].decode_cyc = eff_dec_cyc;
                set_ptr[slot].dec_d2_nj = eff_d2_nj;
                set_ptr[slot].dec_b2_nj = eff_b2_nj;
                used_units[set_idx] += alloc_u;
                used_ways[set_idx]++;
                live_lines_total++;
            }
        }
    }

    m.roi_insns = (roi_end_insn > roi_start_insn) ? (roi_end_insn - roi_start_insn) : 1;
    double ki = (double)m.roi_insns / 1000.0;

    if (roi_cnt > 0) {
        m.mean_bpb = sum_bits / ((double)roi_cnt * (double)L);
        m.comp_ratio = 8.0 / std::max(m.mean_bpb, 0.01);
        m.q24_ratio = (4.0 * (double)roi_cnt) / std::max(sum_q24_qslots, 1.0);
        m.q248_ratio = (8.0 * (double)roi_cnt) / std::max(sum_q248_eslots, 1.0);
        m.sec8_ratio = ((double)roi_cnt * (double)L) / std::max(sum_sec8_bytes, 1.0);
        for (int k = 0; k < 3; k++) m.q24_bucket_pct[k] = 100.0 * (double)q24_cnt[k] / (double)roi_cnt;
        for (int k = 0; k < 4; k++) m.q248_bucket_pct[k] = 100.0 * (double)q248_cnt[k] / (double)roi_cnt;
        for (int k = 0; k < 4; k++) m.mode_pct[k] = 100.0 * (double)mode_cnt[k] / (double)roi_cnt;
    }

    uint64_t llc_hits = (m.llc_reads >= m.llc_read_misses) ? (m.llc_reads - m.llc_read_misses) : 0;
    m.llc_mpki = (double)m.llc_read_misses / ki;
    m.llc_hit_rate_pct = (m.llc_reads > 0) ? (100.0 * (double)llc_hits / (double)m.llc_reads) : 0.0;
    m.eff_capacity_x = (cap_samples_cnt > 0) ? (cap_samples_sum / (double)cap_samples_cnt) : 1.0;
    m.avg_hit_decode_cyc = (llc_hits > 0) ? (sum_hit_dec_cyc / (double)llc_hits) : 0.0;
    m.dram_uncomp_b_per_ki = (double)(dram_read_uncomp_bytes + dram_wb_uncomp_bytes) / ki;
    m.dram_comp_b_per_ki = (double)(dram_read_comp_bytes + dram_wb_comp_bytes) / ki;

    // 2.0 GHz OoO Core + CACTI 7nm LLC + DDR5-4800 / CXL 3.0 Pooled Memory
    double t_llc_hit = 14.0 + (L == 128 ? 1.0 : (L == 256 ? 2.0 : 0.0));
    double t_ddr5_miss = 160.0 + ((double)(L / 64) - 1.0) * 4.0;
    double t_cxl_miss  = 320.0 + ((double)(L / 64) - 1.0) * 8.0;

    double miss_rate = (m.llc_reads > 0) ? ((double)m.llc_read_misses / (double)m.llc_reads) : 0.0;
    double hit_rate = 1.0 - miss_rate;
    m.amat_ddr5_cyc = t_llc_hit + hit_rate * m.avg_hit_decode_cyc + miss_rate * t_ddr5_miss;
    m.amat_cxl_cyc  = t_llc_hit + hit_rate * m.avg_hit_decode_cyc + miss_rate * t_cxl_miss;

    constexpr double CPI_BASE = 0.70;
    constexpr double MLP_LLC = 2.0;
    constexpr double MLP_MEM = 4.0;
    double llc_hit_ki = (double)llc_hits / ki;

    m.cpi_ddr5 = CPI_BASE
                 + (llc_hit_ki / 1000.0) * (t_llc_hit + m.avg_hit_decode_cyc) / MLP_LLC
                 + (m.llc_mpki / 1000.0) * (t_llc_hit + t_ddr5_miss) / MLP_MEM;
    m.cpi_cxl  = CPI_BASE
                 + (llc_hit_ki / 1000.0) * (t_llc_hit + m.avg_hit_decode_cyc) / MLP_LLC
                 + (m.llc_mpki / 1000.0) * (t_llc_hit + t_cxl_miss) / MLP_MEM;

    double e_llc_access_nj = 0.28 + ((double)(L / 64) - 1.0) * 0.08;
    double e_llc_sram_nj_ki = ((double)(m.llc_reads + m.llc_wb_in) * e_llc_access_nj) / ki;
    double e_codec_d2_nj_ki = sum_codec_d2_nj / ki;
    double e_codec_b2_nj_ki = sum_codec_b2_nj / ki;
    double e_ddr5_nj_ki = m.dram_uncomp_b_per_ki * 0.12;
    double e_cxl_uncomp_nj_ki = m.dram_uncomp_b_per_ki * 0.224;
    double e_cxl_comp_nj_ki = m.dram_comp_b_per_ki * 0.224;

    m.energy_ddr5_d2_nj_ki = e_llc_sram_nj_ki + e_codec_d2_nj_ki + e_ddr5_nj_ki;
    m.energy_ddr5_b2_nj_ki = e_llc_sram_nj_ki + e_codec_b2_nj_ki + e_ddr5_nj_ki;
    m.energy_cxl_d2_nj_ki  = e_llc_sram_nj_ki + e_codec_d2_nj_ki + e_cxl_uncomp_nj_ki;
    m.energy_cxl_b2_nj_ki  = e_llc_sram_nj_ki + e_codec_b2_nj_ki + e_cxl_uncomp_nj_ki;
    m.energy_cxl_comp_d2_nj_ki = e_llc_sram_nj_ki + e_codec_d2_nj_ki + e_cxl_comp_nj_ki;
    m.energy_cxl_comp_b2_nj_ki = e_llc_sram_nj_ki + e_codec_b2_nj_ki + e_cxl_comp_nj_ki;

    return m;
}

// ============================================================================
// 3B. 3-TIER ADAPTIVE EVICTION-BOUND LLC POLICY (ADDENDUM #4)
//     + Alameldeen-Wood (ISCA '04) Global Compression Predictor (GCCP)
//   - Tier 0 (Hot MRU ways, K_HOT=4): Uncompressed (0-cyc hits, 0 codec energy!)
//   - Tier 1 (Warm ways): Fast BDI (1-cyc) / NanoCache-4C (4-6 cyc) when hitting Q24 2x/4x
//   - Tier 2 (Cold / Eviction-Bound): Deep Neural (8P-Stride8 / AR 16-35 cyc) ONLY on
//     eviction-bound victims! Hit to Tier 2 pays 16-35 cyc instead of 160-320 cyc DRAM/CXL
//     miss AND promotes line back to Tier 0 uncompressed MRU (0-cyc subsequent hits)!
// ============================================================================

struct Tier3Entry {
    uint64_t tag = 0;
    uint64_t lru = 0;
    uint8_t  tier = 0;       // 0=Hot Uncomp, 1=Warm Fast, 2=Cold Deep
    uint16_t q_slots = 4;    // 4=1x, 2=2x, 1=4x
    uint16_t comp_bytes = 64;
    uint8_t  decode_cyc = 0;
    float    dec_d2_nj = 0.0f;
    float    dec_b2_nj = 0.0f;
    // Pre-recorded Tier 1 & Tier 2 capability for this resident line
    uint16_t t1_q = 4;
    uint8_t  t1_cyc = 0;
    float    t1_d2 = 0.0f, t1_b2 = 0.0f;
    uint16_t t2_q = 4;
    uint8_t  t2_cyc = 0;
    float    t2_d2 = 0.0f, t2_b2 = 0.0f;
    uint16_t t2_bits = 0;
    bool     valid = false;
    bool     dirty = false;
};

static SimMetrics run_tier3_adaptive_llc_sim(
    const std::vector<LlcTraceRec> &recs,
    const CodecSpec &t1_spec,
    const CodecSpec &t2_spec,
    const std::string &policy_name,
    int L,
    int llc_mb,
    int tag_mult,
    size_t warmup_recs,
    int k_hot_ways = 4,
    int t2_lat_override = 0)
{
    SimMetrics m;
    m.codec_name = policy_name;
    m.arch_name = "Tier3_Adaptive_Q24";
    m.line_bytes = L;
    m.llc_mb = llc_mb;
    m.tag_mult = tag_mult;

    constexpr int BASE_WAYS = 16;
    constexpr int UNITS_PER_LINE = 4; // Q24-Cap {1x, 2x, 4x}
    constexpr int UNITS_PER_SET = BASE_WAYS * UNITS_PER_LINE; // 64 qslots
    const int ways_tags = BASE_WAYS * tag_mult;
    uint64_t llc_bytes = (uint64_t)llc_mb * 1024ULL * 1024ULL;
    uint64_t num_sets = llc_bytes / ((uint64_t)BASE_WAYS * (uint64_t)L);
    assert(num_sets > 0 && (num_sets & (num_sets - 1)) == 0);
    uint64_t set_mask = num_sets - 1;
    int line_shift = (L == 64) ? 6 : (L == 128 ? 7 : 8);

    std::vector<Tier3Entry> table(num_sets * (uint64_t)ways_tags);
    std::vector<int> used_units(num_sets, 0);
    std::vector<int> used_ways(num_sets, 0);
    std::vector<int> hot_ways(num_sets, 0);

    // Ghost eviction history per set (16 entries) for Alameldeen-Wood GCCP recovery
    constexpr int GHOST_N = 16;
    std::vector<uint64_t> ghost_tags(num_sets * GHOST_N, UINT64_MAX);
    std::vector<uint32_t> ghost_pos(num_sets, 0);
    int gccp_ctr = 256; // [-1024, +1024]; <0 => bypass compression (0-cyc uncompressed!)

    uint64_t clock_lru = 1;
    uint64_t live_lines_total = 0;

    double sum_bits = 0.0;
    double sum_q_slots = 0.0;
    uint64_t roi_cnt = 0;
    uint64_t tier_hits[3] = {0, 0, 0};
    uint64_t t2_rescues = 0;
    uint64_t q24_cnt[3] = {0, 0, 0};

    double sum_hit_dec_cyc = 0.0;
    double sum_codec_d2_nj = 0.0;
    double sum_codec_b2_nj = 0.0;
    uint64_t dram_read_uncomp_bytes = 0;
    uint64_t dram_wb_uncomp_bytes = 0;
    uint64_t dram_read_comp_bytes = 0;
    uint64_t dram_wb_comp_bytes = 0;

    double cap_samples_sum = 0.0;
    uint64_t cap_samples_cnt = 0;

    const int half_b = L * 4;
    const int qtr_b = L * 2;

    auto bits_to_q = [&](int b) -> int {
        if (b <= qtr_b) return 1;
        if (b <= half_b) return 2;
        return 4;
    };

    auto rebalance_set = [&](uint64_t set_idx, int protect_w, bool in_roi) {
        Tier3Entry *sp = &table[set_idx * ways_tags];
        int eff_k_hot = (gccp_ctr < 0) ? BASE_WAYS : k_hot_ways;

        // 1. Demote LRU Tier-0 ways -> Tier 1 (fast BDI / NanoCache-4C off critical path!)
        while (hot_ways[set_idx] > eff_k_hot) {
            int vic = -1;
            uint64_t min_l = UINT64_MAX;
            for (int w = 0; w < ways_tags; w++) {
                if (w == protect_w || !sp[w].valid || sp[w].tier != 0) continue;
                if (sp[w].lru < min_l) { min_l = sp[w].lru; vic = w; }
            }
            if (vic < 0) break;
            sp[vic].tier = 1;
            hot_ways[set_idx]--;
            if (in_roi) {
                sum_codec_d2_nj += (double)t1_spec.enc_d2_nj;
                sum_codec_b2_nj += (double)t1_spec.enc_b2_nj;
            }
            if (sp[vic].t1_q < sp[vic].q_slots) {
                used_units[set_idx] -= (sp[vic].q_slots - sp[vic].t1_q);
                sp[vic].q_slots = sp[vic].t1_q;
                sp[vic].comp_bytes = (uint16_t)(sp[vic].q_slots * (L / 4));
                sp[vic].decode_cyc = sp[vic].t1_cyc;
                sp[vic].dec_d2_nj = sp[vic].t1_d2;
                sp[vic].dec_b2_nj = sp[vic].t1_b2;
            }
        }

        // 2. If over physical capacity, rescue eviction-bound Tier-1 lines via Tier-2 Deep Neural!
        if (gccp_ctr >= 0) {
            while (used_units[set_idx] > UNITS_PER_SET) {
                int vic = -1;
                uint64_t min_l = UINT64_MAX;
                for (int w = 0; w < ways_tags; w++) {
                    if (w == protect_w || !sp[w].valid || sp[w].tier != 1) continue;
                    if (sp[w].t2_q < sp[w].q_slots && sp[w].lru < min_l) {
                        min_l = sp[w].lru;
                        vic = w;
                    }
                }
                if (vic < 0) break;
                // Eviction-bound Tier-2 Deep Neural compression (off critical path!)
                used_units[set_idx] -= (sp[vic].q_slots - sp[vic].t2_q);
                sp[vic].q_slots = sp[vic].t2_q;
                sp[vic].comp_bytes = (uint16_t)(sp[vic].q_slots * (L / 4));
                sp[vic].tier = 2;
                sp[vic].decode_cyc = sp[vic].t2_cyc;
                sp[vic].dec_d2_nj = sp[vic].t2_d2;
                sp[vic].dec_b2_nj = sp[vic].t2_b2;
                if (in_roi) {
                    t2_rescues++;
                    sum_codec_d2_nj += (double)t2_spec.enc_d2_nj;
                    sum_codec_b2_nj += (double)t2_spec.enc_b2_nj;
                }
            }
        }

        // 3. Evict LRU victims until both units and tags fit
        while (used_units[set_idx] > UNITS_PER_SET || used_ways[set_idx] > ways_tags) {
            int vic = -1;
            uint64_t min_l = UINT64_MAX;
            for (int w = 0; w < ways_tags; w++) {
                if (w == protect_w || !sp[w].valid) continue;
                if (sp[w].lru < min_l) { min_l = sp[w].lru; vic = w; }
            }
            if (vic < 0) break;
            uint32_t gp = ghost_pos[set_idx]++ & (GHOST_N - 1);
            ghost_tags[set_idx * GHOST_N + gp] = sp[vic].tag;
            if (sp[vic].dirty && in_roi) {
                m.llc_wb_out++;
                dram_wb_uncomp_bytes += (uint64_t)L;
                dram_wb_comp_bytes += (uint64_t)sp[vic].comp_bytes;
            }
            if (sp[vic].tier == 0) hot_ways[set_idx]--;
            used_units[set_idx] -= sp[vic].q_slots;
            used_ways[set_idx]--;
            live_lines_total--;
            sp[vic].valid = false;
            sp[vic].dirty = false;
        }
    };

    size_t N = recs.size();
    uint64_t roi_start_insn = (warmup_recs < N) ? recs[warmup_recs].instr_count : 0;
    uint64_t roi_end_insn = (N > 0) ? recs[N - 1].instr_count : 0;

    for (size_t i = 0; i < N; i++) {
        bool in_roi = (i >= warmup_recs);
        const LlcTraceRec &rec = recs[i];
        const CodecLineResult &r1 = t1_spec.per_rec[i];
        const CodecLineResult &r2 = t2_spec.per_rec[i];
        bool is_wb = (rec.flags & 1u) != 0;

        uint64_t llc_tag = rec.line_addr >> line_shift;
        uint64_t set_idx = llc_tag & set_mask;
        Tier3Entry *sp = &table[set_idx * ways_tags];

        int q1 = bits_to_q(r1.bits);
        int q2 = bits_to_q(r2.bits);
        uint8_t cyc1 = (q1 == 4) ? 0 : r1.decode_cyc;
        uint8_t cyc2 = (q2 == 4) ? 0 : (uint8_t)(t2_lat_override > 0 && r2.mode == 3 ? t2_lat_override : r2.decode_cyc);

        if (in_roi) {
            roi_cnt++;
            sum_bits += (double)r2.bits;
            sum_q_slots += (double)std::min(q1, q2);
            int qb = (std::min(q1, q2) == 1) ? 2 : (std::min(q1, q2) == 2 ? 1 : 0);
            q24_cnt[qb]++;
            if ((roi_cnt & 1023ULL) == 0) {
                cap_samples_sum += (double)(live_lines_total * (uint64_t)L) / (double)llc_bytes;
                cap_samples_cnt++;
            }
        }

        int hit_w = -1;
        for (int w = 0; w < ways_tags; w++) {
            if (sp[w].valid && sp[w].tag == llc_tag) { hit_w = w; break; }
        }

        if (!is_wb) {
            if (in_roi) m.llc_reads++;
            if (hit_w >= 0) {
                uint8_t hit_tier = sp[hit_w].tier;
                uint8_t hit_cyc = sp[hit_w].decode_cyc;
                if (in_roi) {
                    tier_hits[hit_tier < 3 ? hit_tier : 2]++;
                    sum_hit_dec_cyc += (double)hit_cyc;
                    sum_codec_d2_nj += (double)sp[hit_w].dec_d2_nj;
                    sum_codec_b2_nj += (double)sp[hit_w].dec_b2_nj;
                }
                // Alameldeen-Wood GCCP update: count LRU rank of hit line!
                if (hit_tier > 0) {
                    int rank = 0;
                    uint64_t hl = sp[hit_w].lru;
                    for (int w = 0; w < ways_tags; w++) {
                        if (sp[w].valid && sp[w].lru > hl) rank++;
                    }
                    if (rank >= BASE_WAYS) gccp_ctr = std::min(1024, gccp_ctr + 24); // Saved a real DRAM miss!
                    else if (hit_cyc > 0)  gccp_ctr = std::max(-1024, gccp_ctr - (int)hit_cyc);
                }
                // Promote hit line back to Tier 0 (uncompressed MRU -> 0-cyc subsequent hits!)
                if (sp[hit_w].tier != 0) {
                    used_units[set_idx] += (4 - sp[hit_w].q_slots);
                    sp[hit_w].q_slots = 4;
                    sp[hit_w].comp_bytes = (uint16_t)L;
                    sp[hit_w].tier = 0;
                    sp[hit_w].decode_cyc = 0;
                    sp[hit_w].dec_d2_nj = 0.0f;
                    sp[hit_w].dec_b2_nj = 0.0f;
                    hot_ways[set_idx]++;
                }
                sp[hit_w].lru = ++clock_lru;
                rebalance_set(set_idx, hit_w, in_roi);
            } else {
                if (in_roi) {
                    m.llc_read_misses++;
                    dram_read_uncomp_bytes += (uint64_t)L;
                    dram_read_comp_bytes += (uint64_t)(std::min(q1, q2) * (L / 4));
                }
                // GCCP recovery check against ghost eviction history
                for (int g = 0; g < GHOST_N; g++) {
                    if (ghost_tags[set_idx * GHOST_N + g] == llc_tag) {
                        gccp_ctr = std::min(1024, gccp_ctr + 16);
                        break;
                    }
                }
                // Ensure room for a new tag slot
                if (used_ways[set_idx] >= ways_tags) {
                    rebalance_set(set_idx, -1, in_roi);
                    if (used_ways[set_idx] >= ways_tags) {
                        int vic = -1; uint64_t min_l = UINT64_MAX;
                        for (int w = 0; w < ways_tags; w++) {
                            if (sp[w].valid && sp[w].lru < min_l) { min_l = sp[w].lru; vic = w; }
                        }
                        if (vic >= 0) {
                            if (sp[vic].dirty && in_roi) {
                                m.llc_wb_out++;
                                dram_wb_uncomp_bytes += (uint64_t)L;
                                dram_wb_comp_bytes += (uint64_t)sp[vic].comp_bytes;
                            }
                            if (sp[vic].tier == 0) hot_ways[set_idx]--;
                            used_units[set_idx] -= sp[vic].q_slots;
                            used_ways[set_idx]--;
                            live_lines_total--;
                            sp[vic].valid = false;
                        }
                    }
                }
                int slot = -1;
                for (int w = 0; w < ways_tags; w++) if (!sp[w].valid) { slot = w; break; }
                assert(slot >= 0);
                sp[slot].valid = true;
                sp[slot].dirty = false;
                sp[slot].tag = llc_tag;
                sp[slot].lru = ++clock_lru;
                sp[slot].tier = 0;
                sp[slot].q_slots = 4;
                sp[slot].comp_bytes = (uint16_t)L;
                sp[slot].decode_cyc = 0;
                sp[slot].dec_d2_nj = 0.0f;
                sp[slot].dec_b2_nj = 0.0f;
                sp[slot].t1_q = (uint16_t)q1; sp[slot].t1_cyc = cyc1;
                sp[slot].t1_d2 = (q1 == 4 ? 0.0f : r1.codec_d2_nj);
                sp[slot].t1_b2 = (q1 == 4 ? 0.0f : r1.codec_b2_nj);
                sp[slot].t2_q = (uint16_t)q2; sp[slot].t2_cyc = cyc2;
                sp[slot].t2_d2 = (q2 == 4 ? 0.0f : r2.codec_d2_nj);
                sp[slot].t2_b2 = (q2 == 4 ? 0.0f : r2.codec_b2_nj);
                sp[slot].t2_bits = r2.bits;
                used_units[set_idx] += 4;
                used_ways[set_idx]++;
                hot_ways[set_idx]++;
                live_lines_total++;
                rebalance_set(set_idx, slot, in_roi);
            }
        } else {
            // LLC Writeback: update existing line or install in Tier 1 (warm writeback)
            if (in_roi) m.llc_wb_in++;
            if (hit_w >= 0) {
                sp[hit_w].dirty = true;
                sp[hit_w].t1_q = (uint16_t)q1; sp[hit_w].t1_cyc = cyc1;
                sp[hit_w].t1_d2 = (q1 == 4 ? 0.0f : r1.codec_d2_nj);
                sp[hit_w].t1_b2 = (q1 == 4 ? 0.0f : r1.codec_b2_nj);
                sp[hit_w].t2_q = (uint16_t)q2; sp[hit_w].t2_cyc = cyc2;
                sp[hit_w].t2_d2 = (q2 == 4 ? 0.0f : r2.codec_d2_nj);
                sp[hit_w].t2_b2 = (q2 == 4 ? 0.0f : r2.codec_b2_nj);
                if (sp[hit_w].tier == 1) {
                    used_units[set_idx] += (q1 - sp[hit_w].q_slots);
                    sp[hit_w].q_slots = (uint16_t)q1;
                    sp[hit_w].decode_cyc = cyc1;
                } else if (sp[hit_w].tier == 2) {
                    used_units[set_idx] += (q2 - sp[hit_w].q_slots);
                    sp[hit_w].q_slots = (uint16_t)q2;
                    sp[hit_w].decode_cyc = cyc2;
                }
                sp[hit_w].comp_bytes = (uint16_t)(sp[hit_w].q_slots * (L / 4));
                sp[hit_w].lru = ++clock_lru;
                rebalance_set(set_idx, hit_w, in_roi);
            } else {
                if (used_ways[set_idx] >= ways_tags) {
                    int vic = -1; uint64_t min_l = UINT64_MAX;
                    for (int w = 0; w < ways_tags; w++) {
                        if (sp[w].valid && sp[w].lru < min_l) { min_l = sp[w].lru; vic = w; }
                    }
                    if (vic >= 0) {
                        if (sp[vic].dirty && in_roi) {
                            m.llc_wb_out++;
                            dram_wb_uncomp_bytes += (uint64_t)L;
                            dram_wb_comp_bytes += (uint64_t)sp[vic].comp_bytes;
                        }
                        if (sp[vic].tier == 0) hot_ways[set_idx]--;
                        used_units[set_idx] -= sp[vic].q_slots;
                        used_ways[set_idx]--;
                        live_lines_total--;
                        sp[vic].valid = false;
                    }
                }
                int slot = -1;
                for (int w = 0; w < ways_tags; w++) if (!sp[w].valid) { slot = w; break; }
                assert(slot >= 0);
                int init_q = (gccp_ctr < 0) ? 4 : q1;
                sp[slot].valid = true;
                sp[slot].dirty = true;
                sp[slot].tag = llc_tag;
                sp[slot].lru = ++clock_lru;
                sp[slot].tier = (gccp_ctr < 0) ? 0 : 1;
                sp[slot].q_slots = (uint16_t)init_q;
                sp[slot].comp_bytes = (uint16_t)(init_q * (L / 4));
                sp[slot].decode_cyc = (gccp_ctr < 0) ? 0 : cyc1;
                sp[slot].dec_d2_nj = (init_q == 4 ? 0.0f : r1.codec_d2_nj);
                sp[slot].dec_b2_nj = (init_q == 4 ? 0.0f : r1.codec_b2_nj);
                sp[slot].t1_q = (uint16_t)q1; sp[slot].t1_cyc = cyc1;
                sp[slot].t1_d2 = (q1 == 4 ? 0.0f : r1.codec_d2_nj);
                sp[slot].t1_b2 = (q1 == 4 ? 0.0f : r1.codec_b2_nj);
                sp[slot].t2_q = (uint16_t)q2; sp[slot].t2_cyc = cyc2;
                sp[slot].t2_d2 = (q2 == 4 ? 0.0f : r2.codec_d2_nj);
                sp[slot].t2_b2 = (q2 == 4 ? 0.0f : r2.codec_b2_nj);
                if (in_roi && gccp_ctr >= 0) {
                    sum_codec_d2_nj += (double)t1_spec.enc_d2_nj;
                    sum_codec_b2_nj += (double)t1_spec.enc_b2_nj;
                }
                used_units[set_idx] += init_q;
                used_ways[set_idx]++;
                if (sp[slot].tier == 0) hot_ways[set_idx]++;
                live_lines_total++;
                rebalance_set(set_idx, slot, in_roi);
            }
        }
    }

    m.roi_insns = (roi_end_insn > roi_start_insn) ? (roi_end_insn - roi_start_insn) : 1;
    double ki = (double)m.roi_insns / 1000.0;

    if (roi_cnt > 0) {
        m.mean_bpb = sum_bits / ((double)roi_cnt * (double)L);
        m.comp_ratio = 8.0 / std::max(m.mean_bpb, 0.01);
        m.q24_ratio = (4.0 * (double)roi_cnt) / std::max(sum_q_slots, 1.0);
        m.q248_ratio = m.q24_ratio;
        m.sec8_ratio = m.q24_ratio;
        for (int k = 0; k < 3; k++) m.q24_bucket_pct[k] = 100.0 * (double)q24_cnt[k] / (double)roi_cnt;
    }

    uint64_t llc_hits = (m.llc_reads >= m.llc_read_misses) ? (m.llc_reads - m.llc_read_misses) : 0;
    if (llc_hits > 0) {
        // Store Tier0/Tier1/Tier2 hit breakdown in mode_pct!
        m.mode_pct[0] = 100.0 * (double)tier_hits[0] / (double)llc_hits; // Tier 0 (0-cyc MRU!)
        m.mode_pct[1] = 100.0 * (double)tier_hits[1] / (double)llc_hits; // Tier 1 (Warm BDI/Nano4C)
        m.mode_pct[2] = 100.0 * (double)tier_hits[2] / (double)llc_hits; // Tier 2 (Cold Deep Neural!)
        m.mode_pct[3] = 100.0 * (double)t2_rescues / (double)std::max<uint64_t>(1, m.llc_read_misses);
    }

    m.llc_mpki = (double)m.llc_read_misses / ki;
    m.llc_hit_rate_pct = (m.llc_reads > 0) ? (100.0 * (double)llc_hits / (double)m.llc_reads) : 0.0;
    m.eff_capacity_x = (cap_samples_cnt > 0) ? (cap_samples_sum / (double)cap_samples_cnt) : 1.0;
    m.avg_hit_decode_cyc = (llc_hits > 0) ? (sum_hit_dec_cyc / (double)llc_hits) : 0.0;
    m.dram_uncomp_b_per_ki = (double)(dram_read_uncomp_bytes + dram_wb_uncomp_bytes) / ki;
    m.dram_comp_b_per_ki = (double)(dram_read_comp_bytes + dram_wb_comp_bytes) / ki;

    double t_llc_hit = 14.0 + (L == 128 ? 1.0 : (L == 256 ? 2.0 : 0.0));
    double t_ddr5_miss = 160.0 + ((double)(L / 64) - 1.0) * 4.0;
    double t_cxl_miss  = 320.0 + ((double)(L / 64) - 1.0) * 8.0;
    double miss_rate = (m.llc_reads > 0) ? ((double)m.llc_read_misses / (double)m.llc_reads) : 0.0;
    double hit_rate = 1.0 - miss_rate;
    m.amat_ddr5_cyc = t_llc_hit + hit_rate * m.avg_hit_decode_cyc + miss_rate * t_ddr5_miss;
    m.amat_cxl_cyc  = t_llc_hit + hit_rate * m.avg_hit_decode_cyc + miss_rate * t_cxl_miss;

    constexpr double CPI_BASE = 0.70, MLP_LLC = 2.0, MLP_MEM = 4.0;
    double llc_hit_ki = (double)llc_hits / ki;
    m.cpi_ddr5 = CPI_BASE
                 + (llc_hit_ki / 1000.0) * (t_llc_hit + m.avg_hit_decode_cyc) / MLP_LLC
                 + (m.llc_mpki / 1000.0) * (t_llc_hit + t_ddr5_miss) / MLP_MEM;
    m.cpi_cxl  = CPI_BASE
                 + (llc_hit_ki / 1000.0) * (t_llc_hit + m.avg_hit_decode_cyc) / MLP_LLC
                 + (m.llc_mpki / 1000.0) * (t_llc_hit + t_cxl_miss) / MLP_MEM;

    double e_llc_access_nj = 0.28 + ((double)(L / 64) - 1.0) * 0.08;
    double e_llc_sram_nj_ki = ((double)(m.llc_reads + m.llc_wb_in) * e_llc_access_nj) / ki;
    double e_codec_d2_nj_ki = sum_codec_d2_nj / ki;
    double e_codec_b2_nj_ki = sum_codec_b2_nj / ki;
    double e_ddr5_nj_ki = m.dram_uncomp_b_per_ki * 0.12;
    double e_cxl_uncomp_nj_ki = m.dram_uncomp_b_per_ki * 0.224;
    double e_cxl_comp_nj_ki = m.dram_comp_b_per_ki * 0.224;

    m.energy_ddr5_d2_nj_ki = e_llc_sram_nj_ki + e_codec_d2_nj_ki + e_ddr5_nj_ki;
    m.energy_ddr5_b2_nj_ki = e_llc_sram_nj_ki + e_codec_b2_nj_ki + e_ddr5_nj_ki;
    m.energy_cxl_d2_nj_ki  = e_llc_sram_nj_ki + e_codec_d2_nj_ki + e_cxl_uncomp_nj_ki;
    m.energy_cxl_b2_nj_ki  = e_llc_sram_nj_ki + e_codec_b2_nj_ki + e_cxl_uncomp_nj_ki;
    m.energy_cxl_comp_d2_nj_ki = e_llc_sram_nj_ki + e_codec_d2_nj_ki + e_cxl_comp_nj_ki;
    m.energy_cxl_comp_b2_nj_ki = e_llc_sram_nj_ki + e_codec_b2_nj_ki + e_cxl_comp_nj_ki;

    return m;
}

// ============================================================================
// 4. TRACE LOADER, FEEDBACK WRITER, & MAIN DRIVER
// ============================================================================

static bool load_trace(const std::string &path, std::vector<LlcTraceRec> &recs, size_t max_recs) {
    FILE *fp = fopen(path.c_str(), "rb");
    if (!fp) { fprintf(stderr, "Cannot open trace: %s\n", path.c_str()); return false; }
    LlcTraceHeader hdr{};
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic0 != 0x43544C4C) {
        fprintf(stderr, "Invalid trace header: %s\n", path.c_str());
        fclose(fp);
        return false;
    }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, sizeof(hdr), SEEK_SET);
    size_t n_avail = (size_t)(fsz - (long)sizeof(hdr)) / sizeof(LlcTraceRec);
    size_t n_read = (max_recs > 0 && max_recs < n_avail) ? max_recs : n_avail;
    recs.resize(n_read);
    size_t got = fread(recs.data(), sizeof(LlcTraceRec), n_read, fp);
    recs.resize(got);
    fclose(fp);
    return got > 0;
}

static bool load_neural_sidecar(const std::string &path, NeuralSidecarHeader &hdr, std::vector<uint16_t> &bits) {
    FILE *fp = fopen(path.c_str(), "rb");
    if (!fp) return false;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || memcmp(hdr.magic, "NSIDE001", 8) != 0) {
        fclose(fp);
        return false;
    }
    bits.resize(hdr.num_records);
    size_t got = fread(bits.data(), sizeof(uint16_t), hdr.num_records, fp);
    fclose(fp);
    return got == hdr.num_records;
}

static void print_metric_json(FILE *out, const SimMetrics &m, bool first) {
    if (!first) fprintf(out, ",\n");
    fprintf(out,
            "    {\n"
            "      \"codec\": \"%s\", \"arch\": \"%s\", \"L\": %d, \"llc_mb\": %d, \"tag_mult\": %d,\n"
            "      \"mean_bpb\": %.4f, \"comp_ratio\": %.4f, \"q24_ratio\": %.4f, \"q248_ratio\": %.4f, \"sec8_ratio\": %.4f,\n"
            "      \"q24_bucket_pct\": {\"x1\": %.1f, \"x2\": %.1f, \"x4\": %.1f},\n"
            "      \"q248_bucket_pct\": {\"x1\": %.1f, \"x2\": %.1f, \"x4\": %.1f, \"x8\": %.1f},\n"
            "      \"mode_pct\": {\"raw\": %.1f, \"bdi\": %.1f, \"bpc_ebpc\": %.1f, \"other_neural\": %.1f},\n"
            "      \"roi_insns\": %llu, \"llc_reads\": %llu, \"llc_read_misses\": %llu, \"llc_wb_out\": %llu,\n"
            "      \"llc_mpki\": %.4f, \"llc_hit_rate_pct\": %.2f, \"eff_capacity_x\": %.4f,\n"
            "      \"avg_hit_decode_cyc\": %.3f,\n"
            "      \"dram_uncomp_b_per_ki\": %.2f, \"dram_comp_b_per_ki\": %.2f,\n"
            "      \"amat_ddr5_cyc\": %.3f, \"amat_cxl_cyc\": %.3f,\n"
            "      \"cpi_ddr5\": %.5f, \"cpi_cxl\": %.5f,\n"
            "      \"energy_ddr5_d2_nj_ki\": %.3f, \"energy_ddr5_b2_nj_ki\": %.3f,\n"
            "      \"energy_cxl_d2_nj_ki\": %.3f, \"energy_cxl_b2_nj_ki\": %.3f,\n"
            "      \"energy_cxl_comp_d2_nj_ki\": %.3f, \"energy_cxl_comp_b2_nj_ki\": %.3f\n"
            "    }",
            m.codec_name.c_str(), m.arch_name.c_str(), m.line_bytes, m.llc_mb, m.tag_mult,
            m.mean_bpb, m.comp_ratio, m.q24_ratio, m.q248_ratio, m.sec8_ratio,
            m.q24_bucket_pct[0], m.q24_bucket_pct[1], m.q24_bucket_pct[2],
            m.q248_bucket_pct[0], m.q248_bucket_pct[1], m.q248_bucket_pct[2], m.q248_bucket_pct[3],
            m.mode_pct[0], m.mode_pct[1], m.mode_pct[2], m.mode_pct[3],
            (unsigned long long)m.roi_insns, (unsigned long long)m.llc_reads,
            (unsigned long long)m.llc_read_misses, (unsigned long long)m.llc_wb_out,
            m.llc_mpki, m.llc_hit_rate_pct, m.eff_capacity_x,
            m.avg_hit_decode_cyc,
            m.dram_uncomp_b_per_ki, m.dram_comp_b_per_ki,
            m.amat_ddr5_cyc, m.amat_cxl_cyc,
            m.cpi_ddr5, m.cpi_cxl,
            m.energy_ddr5_d2_nj_ki, m.energy_ddr5_b2_nj_ki,
            m.energy_cxl_d2_nj_ki, m.energy_cxl_b2_nj_ki,
            m.energy_cxl_comp_d2_nj_ki, m.energy_cxl_comp_b2_nj_ki);
}

int main(int argc, char **argv) {
    std::string trace_path;
    std::string out_json;
    std::string feedback_prefix;
    std::string feedback_codec = "HyComp-ZeroProf";
    std::string workload_name = "unknown";
    std::vector<int> line_sizes = {64, 128, 256};
    std::vector<int> llc_sizes_mb = {4, 8, 16};
    std::vector<std::string> sidecar_paths;
    bool run_dcc8 = true;
    bool fast_eval = false;
    bool fb_only_reref_triggers = false;
    size_t fb_max_samples = 4096;
    int fb_llc_mb = 8;
    size_t warmup_recs = 200000;
    size_t max_recs = 0;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--trace" && i + 1 < argc) trace_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--name" && i + 1 < argc) workload_name = argv[++i];
        else if (a == "--warmup" && i + 1 < argc) warmup_recs = strtoull(argv[++i], nullptr, 10);
        else if (a == "--max_recs" && i + 1 < argc) max_recs = strtoull(argv[++i], nullptr, 10);
        else if (a == "--sidecar" && i + 1 < argc) sidecar_paths.push_back(argv[++i]);
        else if (a == "--feedback_prefix" && i + 1 < argc) feedback_prefix = argv[++i];
        else if (a == "--feedback_codec" && i + 1 < argc) feedback_codec = argv[++i];
        else if (a == "--feedback_only_reref_triggers") fb_only_reref_triggers = true;
        else if (a == "--feedback_max" && i + 1 < argc) fb_max_samples = strtoull(argv[++i], nullptr, 10);
        else if (a == "--feedback_llc_mb" && i + 1 < argc) fb_llc_mb = std::stoi(argv[++i]);
        else if (a == "--fast_eval") { fast_eval = true; run_dcc8 = false; }
        else if (a == "--q24_only") run_dcc8 = false;
        else if (a == "--L" && i + 1 < argc) {
            line_sizes.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) line_sizes.push_back(std::stoi(tok));
        } else if (a == "--llc_mb" && i + 1 < argc) {
            llc_sizes_mb.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) llc_sizes_mb.push_back(std::stoi(tok));
        }
    }

    if (trace_path.empty() || out_json.empty()) {
        fprintf(stderr, "Usage: %s --trace <path> --out <json> [--name <wl>] [--L 64,128,256] [--llc_mb 4,8,16] [--sidecar <path>] [--feedback_prefix <path>]\n", argv[0]);
        return 1;
    }

    std::vector<LlcTraceRec> recs;
    if (!load_trace(trace_path, recs, max_recs)) return 1;
    if (warmup_recs >= recs.size() / 2) warmup_recs = recs.size() / 5;
    size_t N = recs.size();
    fprintf(stderr, "[%s] Loaded %zu trace records (warmup=%zu, ROI=%zu)\n",
            workload_name.c_str(), N, warmup_recs, N - warmup_recs);

    struct LoadedSidecar {
        NeuralSidecarHeader hdr;
        std::vector<uint16_t> bits;
    };
    std::vector<LoadedSidecar> sidecars;
    for (const auto &sp : sidecar_paths) {
        LoadedSidecar ls;
        if (load_neural_sidecar(sp, ls.hdr, ls.bits) && ls.bits.size() >= N) {
            fprintf(stderr, "  Loaded neural sidecar: %s (L=%u, lat=%.1f cyc, D2=%.3f nJ)\n",
                    ls.hdr.model_name, ls.hdr.line_bytes, ls.hdr.decode_cycles, ls.hdr.energy_d2_nj);
            sidecars.push_back(std::move(ls));
        }
    }

    Sc2ByteUniv sc2_univ;
    sc2_univ.init_universal();

    FILE *out = fopen(out_json.c_str(), "w");
    if (!out) { fprintf(stderr, "Cannot open output json: %s\n", out_json.c_str()); return 1; }
    fprintf(out, "{\n  \"workload\": \"%s\",\n  \"total_records\": %zu,\n  \"warmup_records\": %zu,\n  \"results\": [\n",
            workload_name.c_str(), N, warmup_recs);

    bool first_json = true;

    for (int L : line_sizes) {
        Sc2Word32 sc2_w32;
        sc2_w32.train_from_records(recs, warmup_recs, L);

        std::vector<uint16_t> b_bdi(N), b_fpc(N), b_cpack(N), b_bpc(N), b_fpxor(N), b_ebpc(N), b_sc2u(N), b_sc2w(N);
        #pragma omp parallel for schedule(static, 4096)
        for (size_t i = 0; i < N; i++) {
            const uint8_t *p = extract_line_ptr(recs[i], L);
            bool ver = (i < 2048) || ((i & 63ULL) == 0);
            int bb = bdi_bench_line(p, L);
            int bf = fpc_bench_line(p, L);
            int bc = cpack_bench_line(p, L);
            int bp = bpc_bench_line(p, L);
            if (bb < 0 || bf < 0 || bc < 0 || bp < 0) {
                fprintf(stderr, "FATAL: C classical verify fail at rec %zu L=%d\n", i, L);
                exit(1);
            }
            b_bdi[i]   = (uint16_t)bb;
            b_fpc[i]   = (uint16_t)bf;
            b_cpack[i] = (uint16_t)bc;
            b_bpc[i]   = (uint16_t)bp;
            b_fpxor[i] = (uint16_t)fpxor_bench_line(p, L, ver);
            b_ebpc[i]  = (uint16_t)ebpc_bench_line(p, L, bp, ver);
            b_sc2u[i]  = (uint16_t)sc2_univ.bench_line(p, L, ver);
            b_sc2w[i]  = (uint16_t)sc2_w32.bench_line(p, L, ver);
        }

        uint16_t raw_0 = (uint16_t)(L * 8);
        uint16_t raw_2b = (uint16_t)(L * 8 + 2);
        float lscale = (float)L / 64.0f;

        std::vector<CodecSpec> specs;
        auto add_single = [&](const std::string &name, bool is_comp, const std::vector<uint16_t> *arr,
                              uint8_t dec_cyc, float e_nj, float a7, float a3, uint8_t mode_id) {
            CodecSpec cs;
            cs.name = name;
            cs.is_compressed = is_comp;
            cs.enc_d2_nj = e_nj * lscale;
            cs.enc_b2_nj = e_nj * lscale;
            cs.area_7nm_mm2 = a7;
            cs.area_3nm_mm2 = a3;
            cs.per_rec.resize(N);
            for (size_t i = 0; i < N; i++) {
                uint16_t bits = arr ? (*arr)[i] : raw_0;
                bool is_raw = (!is_comp) || (bits >= raw_0);
                cs.per_rec[i] = {bits, is_raw ? (uint8_t)0 : dec_cyc, is_raw ? (uint8_t)0 : mode_id,
                                 is_raw ? 0.0f : (e_nj * lscale), is_raw ? 0.0f : (e_nj * lscale)};
            }
            specs.push_back(std::move(cs));
        };

        add_single("Uncompressed", false, nullptr, 0, 0.0f, 0.0f, 0.0f, 0);
        add_single("BDI",           true, &b_bdi,   1, 0.002f, 0.004f, 0.001f, 1);
        add_single("FPC",           true, &b_fpc,   3, 0.004f, 0.006f, 0.002f, 3);
        add_single("C-Pack",        true, &b_cpack, 5, 0.008f, 0.012f, 0.003f, 3);
        add_single("BPC",           true, &b_bpc,   6, 0.006f, 0.008f, 0.002f, 2);
        add_single("FP-XOR",        true, &b_fpxor, 4, 0.004f, 0.006f, 0.002f, 3);
        add_single("EBPC",          true, &b_ebpc,  6, 0.007f, 0.010f, 0.003f, 2);
        add_single("SC2-Byte-Univ", true, &b_sc2u,  2, 0.003f, 0.008f, 0.002f, 3);
        add_single("SC2-Word32",    true, &b_sc2w,  4, 0.015f, 0.045f, 0.014f, 3);

        // HyComp-ZeroProf
        {
            CodecSpec cs;
            cs.name = "HyComp-ZeroProf";
            cs.is_compressed = true;
            cs.enc_d2_nj = (0.002f + 0.007f + 0.008f) * lscale;
            cs.enc_b2_nj = cs.enc_d2_nj;
            cs.per_rec.resize(N);
            for (size_t i = 0; i < N; i++) {
                uint16_t opts[4] = {raw_2b, (uint16_t)(b_bdi[i] + 2), (uint16_t)(b_ebpc[i] + 1), (uint16_t)(b_cpack[i] + 1)};
                int best = 0;
                for (int m = 1; m < 4; m++) if (opts[m] < opts[best]) best = m;
                static const uint8_t lat[4] = {0, 1, 6, 5};
                static const float eng[4] = {0.0f, 0.002f, 0.007f, 0.008f};
                cs.per_rec[i] = {opts[best], lat[best], (uint8_t)best, eng[best] * lscale, eng[best] * lscale};
            }
            specs.push_back(std::move(cs));
        }

        // HyComp-ISCA15
        {
            CodecSpec cs;
            cs.name = "HyComp-ISCA15";
            cs.is_compressed = true;
            cs.enc_d2_nj = (0.002f + 0.007f + 0.015f) * lscale;
            cs.enc_b2_nj = cs.enc_d2_nj;
            cs.per_rec.resize(N);
            for (size_t i = 0; i < N; i++) {
                uint16_t fp_b = std::min(b_ebpc[i], b_fpxor[i]);
                uint16_t opts[4] = {raw_2b, (uint16_t)(b_bdi[i] + 2), (uint16_t)(fp_b + 1), (uint16_t)(b_sc2w[i] + 1)};
                int best = 0;
                for (int m = 1; m < 4; m++) if (opts[m] < opts[best]) best = m;
                uint8_t fp_lat = (b_fpxor[i] < b_ebpc[i]) ? 4 : 6;
                uint8_t lat[4] = {0, 1, fp_lat, 4};
                float eng[4] = {0.0f, 0.002f, 0.007f, 0.015f};
                cs.per_rec[i] = {opts[best], lat[best], (uint8_t)best, eng[best] * lscale, eng[best] * lscale};
            }
            specs.push_back(std::move(cs));
        }

        // HyComp-CPack-SC2 ({Raw, C-Pack, min(EBPC, FP-XOR), SC2-Word32})
        {
            CodecSpec cs;
            cs.name = "HyComp-CPack-SC2";
            cs.is_compressed = true;
            cs.enc_d2_nj = (0.008f + 0.007f + 0.015f) * lscale;
            cs.enc_b2_nj = cs.enc_d2_nj;
            cs.per_rec.resize(N);
            for (size_t i = 0; i < N; i++) {
                uint16_t fp_b = std::min(b_ebpc[i], b_fpxor[i]);
                uint16_t opts[4] = {raw_2b, (uint16_t)(b_cpack[i] + 1), (uint16_t)(fp_b + 2), (uint16_t)(b_sc2w[i] + 1)};
                int best = 0;
                for (int m = 1; m < 4; m++) if (opts[m] < opts[best]) best = m;
                uint8_t fp_lat = (b_fpxor[i] < b_ebpc[i]) ? 4 : 6;
                uint8_t lat[4] = {0, 5, fp_lat, 4};
                float eng[4] = {0.0f, 0.008f, 0.007f, 0.015f};
                cs.per_rec[i] = {opts[best], lat[best], (uint8_t)best, eng[best] * lscale, eng[best] * lscale};
            }
            specs.push_back(std::move(cs));
        }

        // Neural Sidecars -> Pure + Hybrid (BDI+BPC+Neural) + HyCompCPack (C-Pack+EBPC/FP+Neural)
        for (const auto &sc : sidecars) {
            if ((int)sc.hdr.line_bytes != L) continue;
            uint8_t nlat = (uint8_t)std::max(1, (int)std::round(sc.hdr.decode_cycles));
            float nd2 = sc.hdr.energy_d2_nj;
            float nb2 = sc.hdr.energy_b2_nj;
            std::string mname(sc.hdr.model_name);

            // Pure Neural
            {
                CodecSpec cs;
                cs.name = mname + "_Pure";
                cs.is_compressed = true;
                cs.enc_d2_nj = nd2; cs.enc_b2_nj = nb2;
                cs.per_rec.resize(N);
                for (size_t i = 0; i < N; i++) {
                    uint16_t nb = sc.bits[i];
                    bool is_raw = (nb >= raw_0);
                    cs.per_rec[i] = {nb, is_raw ? (uint8_t)0 : nlat, is_raw ? (uint8_t)0 : (uint8_t)3,
                                     is_raw ? 0.0f : nd2, is_raw ? 0.0f : nb2};
                }
                specs.push_back(std::move(cs));
            }
            // Hybrid BDI + BPC + Neural
            {
                CodecSpec cs;
                cs.name = mname + "_Hybrid";
                cs.is_compressed = true;
                cs.enc_d2_nj = nd2 + (0.002f + 0.006f) * lscale;
                cs.enc_b2_nj = nb2 + (0.002f + 0.006f) * lscale;
                cs.per_rec.resize(N);
                for (size_t i = 0; i < N; i++) {
                    uint16_t opts[4] = {raw_2b, (uint16_t)(b_bdi[i] + 2), (uint16_t)(b_bpc[i] + 1), (uint16_t)(sc.bits[i] + 1)};
                    int best = 0;
                    for (int m = 1; m < 4; m++) if (opts[m] < opts[best]) best = m;
                    uint8_t lat[4] = {0, 1, 6, nlat};
                    float ed2[4] = {0.0f, 0.002f * lscale, 0.006f * lscale, nd2};
                    float eb2[4] = {0.0f, 0.002f * lscale, 0.006f * lscale, nb2};
                    cs.per_rec[i] = {opts[best], lat[best], (uint8_t)best, ed2[best], eb2[best]};
                }
                specs.push_back(std::move(cs));
            }
            // HyComp-CPack + Neural: 2-bit selector {Raw, C-Pack, min(EBPC, FP-XOR), Neural}
            // Note: in HW, C-Pack + EBPC/FP run first (<0.02 nJ); neural encode only runs if classical fails <=2x!
            {
                CodecSpec cs;
                cs.name = mname + "_HyCompCPack";
                cs.is_compressed = true;
                cs.enc_d2_nj = nd2 + (0.008f + 0.007f) * lscale;
                cs.enc_b2_nj = nb2 + (0.008f + 0.007f) * lscale;
                cs.per_rec.resize(N);
                for (size_t i = 0; i < N; i++) {
                    uint16_t fp_b = std::min(b_ebpc[i], b_fpxor[i]);
                    uint16_t opts[4] = {raw_2b, (uint16_t)(b_cpack[i] + 1), (uint16_t)(fp_b + 2), (uint16_t)(sc.bits[i] + 1)};
                    int best = 0;
                    for (int m = 1; m < 4; m++) if (opts[m] < opts[best]) best = m;
                    uint8_t fp_lat = (b_fpxor[i] < b_ebpc[i]) ? 4 : 6;
                    uint8_t lat[4] = {0, 5, fp_lat, nlat};
                    float ed2[4] = {0.0f, 0.008f * lscale, 0.007f * lscale, nd2};
                    float eb2[4] = {0.0f, 0.008f * lscale, 0.007f * lscale, nb2};
                    cs.per_rec[i] = {opts[best], lat[best], (uint8_t)best, ed2[best], eb2[best]};
                }
                specs.push_back(std::move(cs));
            }
            // HyComp-Full (C-Pack + EBPC/FP-XOR + SC2-Word32 + Neural):
            // Prefix-free 2-bit top-level selector:
            //   00: Raw (+2b), 01: SC2-Word32 (+1b net over 1b bypass), 10: Neural (+1b net over 1b bypass),
            //   11 + 1b sub-mode: 0 -> C-Pack (+2b net), 1 -> min(EBPC, FP-XOR) (+3b net)
            {
                CodecSpec cs;
                cs.name = mname + "_HyCompFull";
                cs.is_compressed = true;
                cs.enc_d2_nj = nd2 + (0.008f + 0.007f + 0.015f) * lscale;
                cs.enc_b2_nj = nb2 + (0.008f + 0.007f + 0.015f) * lscale;
                cs.per_rec.resize(N);
                for (size_t i = 0; i < N; i++) {
                    uint16_t fp_b = std::min(b_ebpc[i], b_fpxor[i]);
                    uint16_t c_cp = (uint16_t)(b_cpack[i] + 2);
                    uint16_t c_fp = (uint16_t)(fp_b + 3);
                    uint16_t c_cl = std::min(c_cp, c_fp);
                    uint16_t opts[4] = {raw_2b, (uint16_t)(b_sc2w[i] + 1), c_cl, (uint16_t)(sc.bits[i] + 1)};
                    int best = 0;
                    for (int m = 1; m < 4; m++) if (opts[m] < opts[best]) best = m;
                    uint8_t cl_lat = (c_cp <= c_fp) ? 5 : ((b_fpxor[i] < b_ebpc[i]) ? 4 : 6);
                    float cl_eng = (c_cp <= c_fp) ? 0.008f : 0.007f;
                    uint8_t lat[4] = {0, 4, cl_lat, nlat};
                    float ed2[4] = {0.0f, 0.015f * lscale, cl_eng * lscale, nd2};
                    float eb2[4] = {0.0f, 0.015f * lscale, cl_eng * lscale, nb2};
                    cs.per_rec[i] = {opts[best], lat[best], (uint8_t)best, ed2[best], eb2[best]};
                }
                specs.push_back(std::move(cs));
            }
        }

        // Export closed-loop Q24-Cap simulator feedback if requested!
        if (!feedback_prefix.empty()) {
            int fb_si = -1;
            for (size_t si = 0; si < specs.size(); si++) {
                if (specs[si].name == feedback_codec) { fb_si = (int)si; break; }
            }
            if (fb_si < 0) fb_si = (int)specs.size() - 1;
            std::vector<FeedbackRec> fb_recs;
            fb_recs.reserve(fb_max_samples);
            int fb_tm = (L == 64) ? 2 : 4;
            run_compressed_llc_sim(recs, specs[fb_si], CacheArch::Q24_CAP, L, fb_llc_mb, fb_tm, warmup_recs,
                                   &fb_recs, fb_max_samples, fb_only_reref_triggers);
            std::string fpath = feedback_prefix + "_L" + std::to_string(L) + ".fbbin";
            FILE *ff = fopen(fpath.c_str(), "wb");
            if (ff) {
                uint32_t cnt = (uint32_t)fb_recs.size();
                fwrite(&cnt, sizeof(cnt), 1, ff);
                if (cnt > 0) fwrite(fb_recs.data(), sizeof(FeedbackRec), cnt, ff);
                fclose(ff);
                fprintf(stderr, "  [%s] Exported %u Q24-Cap critical feedback lines (L=%d, codec=%s, only_reref_trig=%d) -> %s\n",
                        workload_name.c_str(), cnt, L, specs[fb_si].name.c_str(), (int)fb_only_reref_triggers, fpath.c_str());
            }
        }

        // Run Q24-Cap (PRIMARY: tag_mult=2 & 4) + Q248-Cap + DCC-8B (or fast_eval Q24-only)
        struct Job { size_t si; CacheArch arch; int mb; int tm; };
        std::vector<Job> jobs;
        std::vector<int> q24_tms = fast_eval ? std::vector<int>{(L == 64) ? 2 : 4} : std::vector<int>{2, 4};
        for (size_t si = 0; si < specs.size(); si++) {
            for (int mb : llc_sizes_mb) {
                for (int tm : q24_tms) {
                    if (!specs[si].is_compressed && tm != q24_tms[0]) continue;
                    jobs.push_back({si, CacheArch::Q24_CAP, mb, tm});
                }
                if (!fast_eval && mb == 8 && specs[si].is_compressed) {
                    // Q248-Cap {1x,2x,4x,8x}: test 4x tags (and 8x tags at L=256 where 8x tags == 2x 64B tag SRAM!)
                    jobs.push_back({si, CacheArch::Q248_CAP, mb, 4});
                    if (L == 256) jobs.push_back({si, CacheArch::Q248_CAP, mb, 8});
                }
                if (run_dcc8 && mb == 8) {
                    int dcc_tm = (L == 64) ? 2 : 4;
                    jobs.push_back({si, CacheArch::DCC_8B, mb, dcc_tm});
                }
            }
        }

        std::vector<SimMetrics> job_res(jobs.size());
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t j = 0; j < jobs.size(); j++) {
            job_res[j] = run_compressed_llc_sim(recs, specs[jobs[j].si], jobs[j].arch, L, jobs[j].mb, jobs[j].tm, warmup_recs);
        }

        for (const auto &res : job_res) {
            print_metric_json(out, res, first_json);
            first_json = false;
        }

        // Run 3-Tier Adaptive Eviction-Bound LLC Policies (Addendum #4 + Alameldeen-Wood GCCP)!
        auto find_spec_substr = [&](const std::string &sub) -> int {
            for (size_t si = 0; si < specs.size(); si++) {
                if (specs[si].name.find(sub) != std::string::npos) return (int)si;
            }
            return -1;
        };
        int idx_bdi  = find_spec_substr("BDI");
        int idx_cpack = find_spec_substr("C-Pack");
        int idx_hycomp_sc2 = find_spec_substr("HyComp-CPack-SC2");
        int idx_nano = find_spec_substr("Nano4C_2P");
        int idx_nano_hc = -1, idx_nano8p_hc = -1, idx_nano8p_full = -1, idx_nano8p_tans_full = -1;
        // Prefer Hybrid/HyCompCPack/HyCompFull versions of Nano4C & 8P!
        for (size_t si = 0; si < specs.size(); si++) {
            const std::string &nm = specs[si].name;
            if (nm.find("Nano4C_2P") != std::string::npos && nm.find("_Hybrid") != std::string::npos) {
                idx_nano = (int)si;
            }
            if (nm.find("Nano4C_2P") != std::string::npos && nm.find("_HyCompCPack") != std::string::npos) {
                idx_nano_hc = (int)si;
            }
            if (nm == "Nano4C_8P_HyCompCPack") {
                idx_nano8p_hc = (int)si;
            }
            if (nm == "Nano4C_8P_HyCompFull") {
                idx_nano8p_full = (int)si;
            }
            if (nm == "Nano4C_8P_tANS_HyCompFull") {
                idx_nano8p_tans_full = (int)si;
            }
        }
        int idx_8p_h16 = -1, idx_8p_tans = -1;
        for (size_t si = 0; si < specs.size(); si++) {
            if (specs[si].name.find("8P_Str8_500K") != std::string::npos && specs[si].name.find("_Hybrid") != std::string::npos) {
                if (specs[si].name.find("tANS") != std::string::npos) idx_8p_tans = (int)si;
                else if (idx_8p_h16 < 0) idx_8p_h16 = (int)si;
            }
        }
        int idx_deep = (idx_8p_tans >= 0) ? idx_8p_tans : idx_8p_h16;

        {
            struct T3Job { int t1; int t2; std::string name; int mb; int tm; int lat_ov; };
            std::vector<T3Job> t3_jobs;
            for (int mb : llc_sizes_mb) {
                for (int tm : q24_tms) {
                    if (idx_bdi >= 0 && idx_deep >= 0) {
                        t3_jobs.push_back({idx_bdi, idx_deep, "Tier3_BDI_8P_GCCP", mb, tm, 0});
                        if (idx_nano >= 0) {
                            t3_jobs.push_back({idx_nano, idx_deep, "Tier3_Nano4C_8P_GCCP", mb, tm, 0});
                            if (!fast_eval && mb == 8) {
                                t3_jobs.push_back({idx_nano, idx_deep, "Tier3_Nano4C_AR35_GCCP", mb, tm, 35});
                            }
                        }
                    }
                    // Pure-Nano4C 3-Tier Adaptive Eviction-Bound LLC
                    if (idx_nano_hc >= 0 && idx_nano8p_hc >= 0) {
                        t3_jobs.push_back({idx_nano_hc, idx_nano8p_hc, "Tier3_Nano2P_Nano8P_HyCompCPack", mb, tm, 0});
                    }
                    if (idx_cpack >= 0 && idx_nano8p_hc >= 0) {
                        t3_jobs.push_back({idx_cpack, idx_nano8p_hc, "Tier3_CPack_Nano8P_HyCompCPack", mb, tm, 0});
                    }
                    // HyComp-Full (SC2 + C-Pack + EBPC/FP-XOR) as Tier 1 + Eviction-Bound Universal Nano4C-8P as Tier 2!
                    if (idx_hycomp_sc2 >= 0 && idx_nano8p_full >= 0) {
                        t3_jobs.push_back({idx_hycomp_sc2, idx_nano8p_full, "Tier3_HyCompSC2_Nano8P_Full", mb, tm, 0});
                    }
                    if (idx_hycomp_sc2 >= 0 && idx_nano8p_tans_full >= 0) {
                        t3_jobs.push_back({idx_hycomp_sc2, idx_nano8p_tans_full, "Tier3_HyCompSC2_Nano8P_tANS_Full", mb, tm, 0});
                    }
                    if (idx_bdi >= 0 && idx_hycomp_sc2 >= 0) {
                        t3_jobs.push_back({idx_bdi, idx_hycomp_sc2, "Tier3_BDI_HyCompSC2", mb, tm, 0});
                    }
                    if (idx_bdi >= 0 && idx_nano8p_full >= 0) {
                        t3_jobs.push_back({idx_bdi, idx_nano8p_full, "Tier3_BDI_Nano8P_Full", mb, tm, 0});
                    }
                    if (idx_bdi >= 0 && idx_nano8p_tans_full >= 0) {
                        t3_jobs.push_back({idx_bdi, idx_nano8p_tans_full, "Tier3_BDI_Nano8P_tANS_Full", mb, tm, 0});
                    }
                }
            }
            if (!t3_jobs.empty()) {
                std::vector<SimMetrics> t3_res(t3_jobs.size());
                #pragma omp parallel for schedule(dynamic, 1)
                for (size_t j = 0; j < t3_jobs.size(); j++) {
                    t3_res[j] = run_tier3_adaptive_llc_sim(
                        recs, specs[t3_jobs[j].t1], specs[t3_jobs[j].t2],
                        t3_jobs[j].name, L, t3_jobs[j].mb, t3_jobs[j].tm,
                        warmup_recs, 4, t3_jobs[j].lat_ov);
                }
                for (const auto &res : t3_res) {
                    print_metric_json(out, res, first_json);
                    first_json = false;
                }
            }
        }
    }

    fprintf(out, "\n  ]\n}\n");
    fclose(out);
    fprintf(stderr, "[%s] Done -> %s\n", workload_name.c_str(), out_json.c_str());
    return 0;
}
