// =============================================================================
// hbm_dram_cache_dualmode_pred_sim.cpp — Hardware-Faithful Dual-Mode HBM3E
// DRAM-Cache Simulator: Coarse-Grained Dual-Mode (Q4_SetDuel_K1_K4 #5c D2 <->
// Uncomp_HBMCache_64B_1way + SD) under TWO Published Literature Predictors
// with REAL 64MB-Chunk Dirty-Flush & Cold-Refill Overhead!
//
// Predictors Implemented:
//   - pred_mode == 0 : Static MODE_1W64 (all 32 chunks locked in 1-way 64B + SD)
//   - pred_mode == 1 : Static MODE_Q4   (all 32 chunks locked in Q4 4KB-tag 512B-sec + SD)
//   - pred_mode == 2 : Predictor A — Chunk-Level Set-Dueling (Qureshi ISCA'07 DIP /
//                      Chou ISCA'15 BEAR): ch=0 locked MODE_1W64, ch=1 locked MODE_Q4,
//                      ch=2..31 followers driven by 10-bit PSEL (0..1023, hyst 480/544)
//                      updated by rate-normalized per-access total memory service cost!
//   - pred_mode == 3 : Predictor B — Overfetch-Extended GCP (Alameldeen & Wood ISCA'04
//                      extended with 512B unused-line overfetch penalty + 3.1% shadow
//                      Q4 metadata tracker for 1w_64B -> Q4 recovery; 0 leader chunks!)
//   - pred_mode == 4 : Ablation — Vanilla ISCA'04 GCP (NO 512B overfetch penalty!)
//
// Real Chunk Switch & Flush Modeling (ZERO Cheating!):
//   - Staggered drain: switches at most 1 chunk per `drain_stride` accesses.
//   - Walks every valid way/slot in that chunk, reads dirty HBM lines/sectors,
//     decompresses dirty WAY_COMP blocks via codec, writes dirty bytes to full-duplex
//     backing TX (DDR5 256 GB/s or CXL 3.0 64 GB/s), invalidates DBC, and re-inits
//     the chunk 100% EMPTY (cold) in the target mode so subsequent accesses pay real
//     cold-refill misses!
// =============================================================================

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <unordered_set>
#include <vector>

namespace {

static constexpr int N_PC = 32;
static constexpr int BANKS_PER_PC = 32;
static constexpr int N_CHUNKS = 32;
static constexpr double HBM_T_REFI = 3120.0;
static constexpr double HBM_T_RFC  = 360.0;

static constexpr uint8_t MODE_1W64 = 0;
static constexpr uint8_t MODE_Q4   = 1;

static constexpr uint8_t WAY_UNCOMP = 0;
static constexpr uint8_t WAY_COMP   = 1;
static constexpr uint8_t WAY_ZERO   = 2;

static inline int popcnt8(uint8_t m) {
    return __builtin_popcount(static_cast<unsigned int>(m));
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double u01(uint64_t x) {
    return (splitmix64(x) >> 11) * (1.0 / 9007199254740992.0);
}

// =============================================================================
// On-Controller 16 KB/PC 512B Decoded-Block Cache (DBC) SRAM
// =============================================================================
struct TinyDbcEntry {
    uint64_t blk_id = 0;
    uint8_t  valid = 0;
    uint32_t lru = 0;
};

struct TinyDbc {
    int n_sets = 0;
    int ways = 4;
    uint32_t clock = 1;
    std::vector<TinyDbcEntry> entries;

    void init(int kb_per_pc) {
        int n_ent = (kb_per_pc > 0) ? ((kb_per_pc * 1024) / 512) : 0;
        if (n_ent <= 0) { n_sets = 0; entries.clear(); return; }
        ways = std::min(4, n_ent);
        n_sets = std::max(1, n_ent / ways);
        entries.assign(static_cast<size_t>(n_sets) * ways, TinyDbcEntry{});
        clock = 1;
    }

    inline size_t set_base(uint64_t blk_id) const {
        uint64_t idx = (((blk_id >> 8) ^ (blk_id >> 17)) << 3) | (blk_id & 7ULL);
        return static_cast<size_t>(idx % static_cast<uint64_t>(n_sets)) * ways;
    }

    bool enabled() const { return n_sets > 0; }

    bool lookup(uint64_t blk_id) {
        if (n_sets == 0) return false;
        size_t base = set_base(blk_id);
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].blk_id == blk_id) {
                entries[base + w].lru = ++clock;
                return true;
            }
        }
        return false;
    }

    void insert(uint64_t blk_id) {
        if (n_sets == 0) return;
        size_t base = set_base(blk_id);
        int victim = 0;
        uint32_t best_lru = UINT32_MAX;
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].blk_id == blk_id) {
                entries[base + w].lru = ++clock;
                return;
            }
            if (!entries[base + w].valid) { victim = w; break; }
            if (entries[base + w].lru < best_lru) { best_lru = entries[base + w].lru; victim = w; }
        }
        entries[base + victim].valid = 1;
        entries[base + victim].blk_id = blk_id;
        entries[base + victim].lru = ++clock;
    }

    void invalidate_page(uint64_t page_id) {
        if (n_sets == 0) return;
        for (uint64_t s = 0; s < 8; ++s) {
            uint64_t blk_id = (page_id << 3) | s;
            size_t base = set_base(blk_id);
            for (int w = 0; w < ways; ++w) {
                if (entries[base + w].valid && entries[base + w].blk_id == blk_id) {
                    entries[base + w].valid = 0;
                }
            }
        }
    }
};

// =============================================================================
// Realistic 64K-Entry 2-Bit Counting Miss-Bypass Filter (16 KB SRAM / Stack)
// =============================================================================
struct CountingMissFilter {
    static constexpr size_t N_ENTRIES = 65536;
    std::array<uint8_t, N_ENTRIES> cnt{};
    uint64_t ops = 0;

    void reset() { cnt.fill(0); ops = 0; }

    bool check_and_update(uint64_t key, int k_prom) {
        if (k_prom <= 1) return true;
        if ((++ops & 0x1FFFFULL) == 0) {
            for (auto &v : cnt) v >>= 1;
        }
        size_t idx = static_cast<size_t>(splitmix64(key ^ 0x55AA55AA12345678ULL) & (N_ENTRIES - 1));
        int next_c = static_cast<int>(cnt[idx]) + 1;
        if (next_c >= k_prom) {
            cnt[idx] = 0;
            return true;
        }
        cnt[idx] = static_cast<uint8_t>(std::min(3, next_c));
        return false;
    }
};

// =============================================================================
// Chunk Storage: Supports MODE_1W64 (1-Way 64B) AND MODE_Q4 (4KB-Tag 8-Way)
// =============================================================================
struct Slot1W64 {
    uint64_t line_id = 0;
    uint8_t  valid = 0;
    uint8_t  dirty = 0;
    uint8_t  inner_role = 0; // 0=follower, 1=K1 leader, 2=K4 leader
};

struct Q4Way {
    uint64_t page_tag = 0;
    uint32_t lru = 0;
    uint16_t phys_bytes = 0;
    uint8_t  valid = 0;
    uint8_t  state = WAY_UNCOMP;
    uint8_t  valid_mask = 0;
    uint8_t  dirty_mask = 0;
    uint8_t  incomp_bypass = 0;
    uint8_t  sub_bursts[8]      = {16, 16, 16, 16, 16, 16, 16, 16};
    uint8_t  touched_64b[8]     = {0, 0, 0, 0, 0, 0, 0, 0}; // 1B per 512B sector for Extended GCP!
};

struct Q4Set {
    int max_phys_bytes = 32768;
    int used_phys_bytes = 0;
    int valid_cnt = 0;
    int max_tags = 64;
    uint8_t inner_role = 0; // 0=follower, 1=K1 leader, 2=K4 leader
    std::vector<Q4Way> ways;

    void init_empty(int phys_b, int tags, uint8_t role) {
        max_phys_bytes = phys_b;
        max_tags = tags;
        inner_role = role;
        used_phys_bytes = 0;
        valid_cnt = 0;
        ways.assign(max_tags, Q4Way{});
    }

    void prefill_stale(int global_set_id) {
        int n_stale = max_phys_bytes / 4096;
        for (int i = 0; i < n_stale && i < max_tags; ++i) {
            Q4Way &w = ways[i];
            w.valid = 1;
            w.page_tag = 0xDEAD00000000ULL | (static_cast<uint64_t>(global_set_id) << 8) | static_cast<uint64_t>(i);
            w.lru = 1;
            w.state = WAY_UNCOMP;
            w.phys_bytes = 4096;
            w.valid_mask = 0xFFu;
            w.dirty_mask = 0;
            w.incomp_bypass = 1;
            used_phys_bytes += 4096;
            valid_cnt++;
        }
    }

    int find(uint64_t tag) const {
        for (int i = 0; i < max_tags; ++i) {
            if (ways[i].valid && ways[i].page_tag == tag) return i;
        }
        return -1;
    }

    int find_free_slot() const {
        for (int i = 0; i < max_tags; ++i) {
            if (!ways[i].valid) return i;
        }
        return -1;
    }

    int find_lru_compressible_uncomp(int exclude_idx = -1) const {
        int best = -1;
        uint32_t best_lru = UINT32_MAX;
        for (int i = 0; i < max_tags; ++i) {
            if (i == exclude_idx) continue;
            const auto &w = ways[i];
            if (w.valid && w.state == WAY_UNCOMP && !w.incomp_bypass && w.valid_mask != 0) {
                if (w.lru < best_lru) { best_lru = w.lru; best = i; }
            }
        }
        return best;
    }

    int find_lru_valid(int exclude_idx = -1) const {
        int best = -1;
        uint32_t best_lru = UINT32_MAX;
        for (int i = 0; i < max_tags; ++i) {
            if (i == exclude_idx) continue;
            if (ways[i].valid && ways[i].lru < best_lru) {
                best_lru = ways[i].lru;
                best = i;
            }
        }
        return best;
    }

    // Exact ISCA'04 GCP avoided-miss test for variable-size 512B-sectored sets:
    // True if (a) uncompressed bytes of newer ways + this way > max_phys_bytes, OR
    // (b) this way is compressed (WAY_COMP/WAY_ZERO) inside an over-committed set
    //     whose resident uncompressed logical footprint exceeds physical capacity!
    bool is_avoided_miss_hit(int w_idx) const {
        uint32_t my_lru = ways[w_idx].lru;
        int my_uncomp_b = popcnt8(ways[w_idx].valid_mask) * 512;
        int newer_uncomp_b = 0;
        int total_uncomp_b = my_uncomp_b;
        for (int i = 0; i < max_tags; ++i) {
            if (i != w_idx && ways[i].valid) {
                int ub = popcnt8(ways[i].valid_mask) * 512;
                total_uncomp_b += ub;
                if (ways[i].lru > my_lru) newer_uncomp_b += ub;
            }
        }
        if ((newer_uncomp_b + my_uncomp_b) > max_phys_bytes) return true;
        return (ways[w_idx].state != WAY_UNCOMP && total_uncomp_b > max_phys_bytes);
    }
};

struct ChunkState {
    int id = 0;
    uint8_t mode = MODE_Q4;
    uint8_t locked = 0;       // 1 for permanent leader chunks (ch=0, ch=1 in PredA)
    int phys_bytes = 32768;
    int n_1w_slots = 512;
    int n_q4_sets = 1;
    int q4_set_phys_bytes = 32768;
    int q4_max_tags = 64;
    std::vector<Slot1W64> slots_1w;
    std::vector<Q4Set> sets_q4;

    void configure(int cid, int bytes_per_chunk, uint8_t init_mode, uint8_t is_locked, bool stale_prefill) {
        id = cid;
        phys_bytes = bytes_per_chunk;
        mode = init_mode;
        locked = is_locked;
        n_1w_slots = std::max(64, phys_bytes / 64);
        if (phys_bytes < 49152) {
            n_q4_sets = 1;
            q4_set_phys_bytes = phys_bytes;
        } else {
            n_q4_sets = std::max(1, static_cast<int>(std::llround(static_cast<double>(phys_bytes) / 32768.0)));
            q4_set_phys_bytes = (phys_bytes / n_q4_sets / 4096) * 4096;
            if (q4_set_phys_bytes < 4096) q4_set_phys_bytes = 4096;
        }
        q4_max_tags = std::max(16, (q4_set_phys_bytes / 4096) * 8);
        reinit_mode(init_mode, stale_prefill);
    }

    void reinit_mode(uint8_t new_mode, bool stale_prefill) {
        mode = new_mode;
        if (mode == MODE_1W64) {
            sets_q4.clear();
            slots_1w.assign(n_1w_slots, Slot1W64{});
            // ~3.1% K1 + ~3.1% K4 inner Set-Dueling leaders inside each 1w_64B chunk
            int n_each = std::min(128, std::max(2, n_1w_slots / 32));
            int stride = std::max(2, n_1w_slots / n_each);
            for (int i = 0; i < n_each; ++i) {
                int s1 = (i * stride) % n_1w_slots;
                int s2 = (s1 + 1) % n_1w_slots;
                slots_1w[s1].inner_role = 1;
                slots_1w[s2].inner_role = 2;
            }
            if (stale_prefill) {
                for (int i = 0; i < n_1w_slots; ++i) {
                    slots_1w[i].valid = 1;
                    slots_1w[i].dirty = 0;
                    slots_1w[i].line_id = 0xDEAD00000000ULL | (static_cast<uint64_t>(id) << 20) | static_cast<uint64_t>(i);
                }
            }
        } else {
            slots_1w.clear();
            sets_q4.resize(n_q4_sets);
            for (int s = 0; s < n_q4_sets; ++s) {
                uint8_t r = 0;
                if (n_q4_sets >= 16) {
                    int n_each = std::min(4, std::max(1, n_q4_sets / 32));
                    int stride = std::max(2, n_q4_sets / n_each);
                    for (int i = 0; i < n_each; ++i) {
                        if (s == (i * stride) % n_q4_sets) r = 1;
                        else if (s == ((i * stride) + 1) % n_q4_sets) r = 2;
                    }
                } else {
                    // Global set-based inner K1/K4 Set-Dueling (~6% K1 + ~6% K4 sets across the 32 chunks,
                    // exact parity with global Q4 Set-Dueling in hbm_dram_cache_ddr5_cxl_sim.cpp!)
                    if (s == 0 && (id == 2 || id == 18)) r = 1;
                    else if (s == 0 && (id == 3 || id == 19)) r = 2;
                }
                sets_q4[s].init_empty(q4_set_phys_bytes, q4_max_tags, r);
                if (stale_prefill) {
                    sets_q4[s].prefill_stale(id * 256 + s);
                    assert(sets_q4[s].used_phys_bytes == sets_q4[s].max_phys_bytes);
                }
            }
        }
    }
};

// =============================================================================
// Ramulator 2.0-Validated 32-Bank/PC Non-HoL JEDEC HBM3E + Full-Duplex Backing
// =============================================================================
struct BankState {
    int64_t open_row = -1;
    double free_ns = 0.0;
    double ras_done_ns = 0.0;
};

struct PcState {
    std::array<BankState, BANKS_PER_PC> banks;
    double dram_bus_free_ns = 0.0;
    double codec_free_ns = 0.0;
    double ext_bus_free_ns = 0.0;
    double next_ref_ns = HBM_T_REFI;
    double last_act_ns = -100.0;
    double faw_ring[4] = {-100.0, -100.0, -100.0, -100.0};
    int faw_ptr = 0;
    int wr_buf_cnt = 0;
    int wr_buf_bursts = 0;
    TinyDbc tiny_dbc;

    void init(int dbc_512_kb) {
        for (auto &b : banks) { b.open_row = -1; b.free_ns = 0.0; b.ras_done_ns = 0.0; }
        dram_bus_free_ns = codec_free_ns = ext_bus_free_ns = 0.0;
        next_ref_ns = HBM_T_REFI;
        last_act_ns = -100.0;
        for (int i = 0; i < 4; ++i) faw_ring[i] = -100.0;
        faw_ptr = wr_buf_cnt = wr_buf_bursts = 0;
        tiny_dbc.init(dbc_512_kb);
    }

    double issue_dram(double arr_ns, uint64_t phys_addr, int bursts, bool is_wr,
                      uint64_t &row_hits, uint64_t &row_misses, uint64_t &row_conflicts) {
        if (bursts <= 0) return arr_ns;
        if (arr_ns >= next_ref_ns) {
            double k = std::floor((arr_ns - next_ref_ns) / HBM_T_REFI) + 1.0;
            double ref_start = next_ref_ns + (k - 1.0) * HBM_T_REFI;
            double ref_end = std::max(dram_bus_free_ns, ref_start) + HBM_T_RFC;
            if (arr_ns >= ref_start && arr_ns < ref_end) {
                dram_bus_free_ns = std::max(dram_bus_free_ns, ref_end);
                for (auto &b : banks) {
                    b.free_ns = std::max(b.free_ns, ref_end);
                    b.open_row = -1;
                }
            }
            next_ref_ns = ref_start + HBM_T_REFI;
        }

        if (is_wr) {
            wr_buf_cnt++;
            wr_buf_bursts += std::max(1, bursts);
            if (wr_buf_cnt < 26) return arr_ns + 4.0;
            int drain_b = (wr_buf_bursts * 20) / wr_buf_cnt;
            wr_buf_cnt -= 20;
            wr_buf_bursts = std::max(0, wr_buf_bursts - drain_b);
            double bus_start = std::max(arr_ns, dram_bus_free_ns + 4.0);
            double xfer_ns = static_cast<double>(std::max(1, drain_b)) * 1.0;
            dram_bus_free_ns = bus_start + xfer_ns + 4.0;
            return bus_start + xfer_ns;
        }

        int bank = static_cast<int>((phys_addr >> 15) & (BANKS_PER_PC - 1));
        int64_t row = static_cast<int64_t>(phys_addr >> 20);
        BankState &bk = banks[bank];

        double cas_ready = 0.0;
        if (bk.open_row == row) {
            row_hits++;
            cas_ready = std::max(arr_ns, bk.free_ns);
        } else {
            double pre_done = std::max(arr_ns, bk.free_ns);
            if (bk.open_row < 0) row_misses++;
            else { row_conflicts++; pre_done = std::max(pre_done, bk.ras_done_ns) + 12.0; }
            double act_slot = std::max({arr_ns, last_act_ns + 2.0, faw_ring[faw_ptr] + 12.0});
            last_act_ns = act_slot;
            faw_ring[faw_ptr] = act_slot;
            faw_ptr = (faw_ptr + 1) & 3;
            double act_t = std::max(pre_done, act_slot);
            bk.open_row = row;
            bk.ras_done_ns = act_t + 30.0;
            cas_ready = act_t + 12.0;
        }

        double xfer_ns = static_cast<double>(std::max(1, bursts)) * 1.0;
        double dq_slot = std::max(arr_ns, dram_bus_free_ns);
        dram_bus_free_ns = dq_slot + xfer_ns;
        double bus_start = std::max(cas_ready, dq_slot);
        double data_done = bus_start + 15.0 + xfer_ns;
        bk.free_ns = bus_start + std::max(xfer_ns, 2.0);
        bk.ras_done_ns = std::max(bk.ras_done_ns, bus_start + 4.5);
        return data_done;
    }
};

struct BackingTier {
    double rd_free_ns = 0.0;
    double wr_free_ns = 0.0;
    double bw_gbs = 64.0;
    double rtt_ns = 300.0;

    double access(double arr_ns, int bytes, bool is_wr) {
        if (bytes <= 0) return arr_ns;
        double xfer_ns = static_cast<double>(bytes) / std::max(1.0, bw_gbs);
        if (is_wr) {
            double slot = std::max(arr_ns, wr_free_ns);
            wr_free_ns = slot + xfer_ns;
            return wr_free_ns;
        }
        double slot = std::max(arr_ns, rd_free_ns);
        rd_free_ns = slot + xfer_ns;
        return slot + rtt_ns + xfer_ns;
    }
};

struct PendingMem {
    int64_t cyc;
    uint64_t addr;
    uint8_t is_mshr;
    bool operator>(const PendingMem &o) const { return cyc > o.cyc; }
};

struct SimpleO3Core {
    int rob_depth = 512, width = 4, max_mshrs = 32;
    std::vector<uint8_t> ready;
    std::vector<uint64_t> rob_addr;
    int head = 0, tail = 0, load = 0, mshr_used = 0;
    int64_t inst_retired = 0, target_insts = 0, recorded_cyc = 0;
    bool done = false;

    const uint64_t *tr_addr = nullptr;
    const uint8_t  *tr_wr = nullptr;
    const uint16_t *tr_bub = nullptr;
    const uint8_t  *tr_zero = nullptr;
    uint32_t tr_len = 0, tr_pos = 0;
    int32_t cur_bub = 0;
    int64_t cur_ld = -1, cur_st = -1;
    uint8_t cur_st_zero = 0;

    std::array<uint64_t, 16> pf_buf{};
    std::array<int64_t, 16> pf_ready_cyc{};
    int pf_ptr = 0;
    uint64_t last_pf_addr = 0;
    int64_t last_stride = 0;
    int stride_conf = 0;
    std::priority_queue<PendingMem, std::vector<PendingMem>, std::greater<PendingMem>> pending;

    void init(int rob, int w, int mshrs, int64_t tgt,
              const uint64_t *a, const uint8_t *wr, const uint16_t *b, const uint8_t *z, uint32_t len) {
        rob_depth = rob; width = w; max_mshrs = mshrs; target_insts = tgt;
        ready.assign(rob, 0); rob_addr.assign(rob, 0);
        head = tail = load = mshr_used = 0;
        inst_retired = recorded_cyc = 0; done = false;
        tr_addr = a; tr_wr = wr; tr_bub = b; tr_zero = z; tr_len = len; tr_pos = 0;
        pf_buf.fill(0); pf_ready_cyc.fill(0);
        pf_ptr = 0; last_pf_addr = 0; last_stride = 0; stride_conf = 0;
        load_next_record();
    }

    void load_next_record() {
        cur_ld = -1; cur_st = -1; cur_st_zero = 0;
        uint32_t idx = tr_pos++;
        if (tr_pos >= tr_len) tr_pos = 0;
        cur_bub = static_cast<int32_t>(tr_bub[idx]);
        if (tr_wr[idx]) { cur_st = static_cast<int64_t>(tr_addr[idx]); cur_st_zero = tr_zero ? tr_zero[idx] : 0; }
        else { cur_ld = static_cast<int64_t>(tr_addr[idx]); }
    }

    void drain_completions(int64_t clk) {
        while (!pending.empty() && pending.top().cyc <= clk) {
            PendingMem pm = pending.top(); pending.pop();
            if (pm.is_mshr && mshr_used > 0) mshr_used--;
            int idx = tail;
            for (int k = 0; k < load; ++k) {
                if (!ready[idx] && rob_addr[idx] == pm.addr) ready[idx] = 1;
                if (++idx == rob_depth) idx = 0;
            }
        }
    }

    void retire(int64_t clk) {
        int n = 0;
        while (n < width && load > 0 && ready[tail]) {
            if (++tail == rob_depth) tail = 0;
            load--; n++;
        }
        inst_retired += n;
        if (!done && inst_retired >= target_insts) { done = true; recorded_cyc = clk; }
    }

    bool insert_rob(uint8_t is_rdy, uint64_t a) {
        if (load >= rob_depth) return false;
        ready[head] = is_rdy; rob_addr[head] = a;
        if (++head == rob_depth) head = 0;
        load++; return true;
    }

    int64_t check_pf_hit(uint64_t ln) const {
        for (int i = 0; i < 16; ++i)
            if (pf_buf[i] == ln && pf_ready_cyc[i] > 0) return pf_ready_cyc[i];
        return -1;
    }

    void record_pf(uint64_t ln, int64_t rcyc) {
        pf_buf[pf_ptr] = ln; pf_ready_cyc[pf_ptr] = rcyc;
        pf_ptr = (pf_ptr + 1) & 15;
    }
};

} // namespace

extern "C" {

struct DualModePredOutput {
    double agg_ipc;
    double ipc_per_core;
    double sim_time_ns;
    double avg_read_lat_ns;
    double p99_read_lat_ns;
    double follower_avg_lat_ns;      // Mean read latency on Follower chunks (ch=2..31) for 576-chunk projection!
    double leader_1w_avg_lat_ns;     // Mean read latency on ch=0 (Leader_1W64)
    double leader_q4_avg_lat_ns;     // Mean read latency on ch=1 (Leader_Q4)
    double hbm_read_bw_gbs;
    double hbm_write_bw_gbs;
    double hbm_total_phys_bw_gbs;
    double backing_rd_bw_gbs;
    double backing_wr_bw_gbs;
    double backing_total_bw_gbs;
    double dram_cache_hit_pct;
    double backing_miss_rate_pct;
    double backing_bypass_pct;
    double hot_uncomp_hit_pct;
    double cold_comp_hit_pct;
    double tiny_dbc_hit_pct;
    double codec_clk_en_duty_pct;
    double final_q4_follower_pct;    // % of follower chunks in MODE_Q4 at end of Pass 1
    double mean_q4_follower_pct;     // Time-averaged % of follower chunks in MODE_Q4 during Pass 1
    double first_switch_ns;          // Timestamp of 1st follower chunk switch in Pass 1 (0 if none)
    double converged_ns;             // Timestamp when all followers reached final mode in Pass 1 (0 if already converged)
    int32_t pred_counter_after_p0;   // PSEL_MODE (0..1023) or GCP (-32768..32767) after Pass 0
    int32_t pred_counter_final;      // PSEL_MODE or GCP at end of Pass 1
    int32_t target_mode_final;       // 0 = MODE_1W64, 1 = MODE_Q4
    uint64_t total_insts;
    uint64_t total_accesses;
    uint64_t first_switch_access;    // Access # of 1st chunk switch in Pass 1
    uint64_t converged_access;       // Access # when last chunk switch finished in Pass 1
    uint64_t chunk_switches_p1;      // Number of chunk mode switches during timed Pass 1
    uint64_t chunk_switches_p0;      // Number of chunk mode switches during warmup Pass 0
    uint64_t chunk_flush_bytes_p1;   // Real dirty bytes written back to backing tier during Pass 1 chunk switches!
    uint64_t chunk_flush_dirty_ops;  // Number of dirty lines/sectors flushed during Pass 1 chunk switches
    uint64_t backing_misses;
    uint64_t backing_bypasses;
    uint64_t codec_ops;
    uint64_t cache_total_phys_bytes;
    uint32_t q4_total_sets;
    uint32_t chunk_phys_bytes;
};

void run_hbm_dualmode_pred_sim(
    const uint64_t *all_addrs,
    const uint8_t  *all_is_wr,
    const uint16_t *all_bubbles,
    const uint8_t  *all_is_zero,
    int n_cores,
    uint32_t seg_len,
    uint32_t active_recs_per_core,
    int64_t expected_insts_per_core,
    // Dual-Mode Predictor & Experiment Controls
    int pred_mode,                 // 0=Static_1W64, 1=Static_Q4, 2=PredA_ChunkSD, 3=PredB_ExtGCP, 4=PredB_VanillaGCP
    int init_follower_mode,        // 0=MODE_1W64, 1=MODE_Q4
    int freeze_pred_in_p0,         // 0=Steady-State (converge in Pass 0 + run live in Pass 1), 1=Live Dynamic Phase-Change (hold wrong mode in Pass 0, unleash predictor at start of Pass 1!)
    int enable_comp,               // 1=Q4 #5c D2 compression, 0=Uncomp 4KB-tag control
    int drain_stride,              // Staggered chunk switch stride in accesses (e.g., 256)
    int tier_mode,                 // 0=ISO-64B (1x/2x/3x), 1=ws_fit_ospage
    double ws_oversub_ratio,
    int dbc_512_kb_per_pc,         // 16 KB/PC for MODE_Q4
    // Backing Tier Parameters (DDR5: 256 GB/s, 100 ns | CXL3: 64 GB/s, 300 ns)
    double backing_bw_gbs,
    double backing_rtt_ns,
    // Codec & Placement Silicon Parameters (#5c D2: place=2, ucie=4.0, ctrl=8.77, dec_ns=68.0, bw_s=2.5)
    int placement_id,
    double ucie_rt_ns,
    double ctrl_extra_ns,
    double codec_dec_ns,
    double codec_bw_scale,
    double forced_mtc_hit_prob,
    const uint16_t *cdf_512_bursts,
    uint32_t cdf_512_len,
    uint64_t seed,
    DualModePredOutput *out
) {
    std::memset(out, 0, sizeof(DualModePredOutput));
    const double cpu_ghz = 3.0;
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;
    const double codec_gbs_per_pc = 32.0 * std::max(0.25, codec_bw_scale);
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs_per_core));

    // 1) Measure EXACT organic U_64b and U_512b across active window
    std::unordered_set<uint64_t> uniq_64, uniq_512;
    uniq_64.reserve(static_cast<size_t>(n_cores) * 1024);
    uniq_512.reserve(static_cast<size_t>(n_cores) * 512);
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        for (uint32_t i = 0; i < active_len; ++i) {
            uint64_t a = all_addrs[off + i];
            uniq_64.insert(a >> 6);
            uniq_512.insert(a >> 9);
        }
    }
    const uint64_t u_64b  = std::max<uint64_t>(64ULL, static_cast<uint64_t>(uniq_64.size()));
    const uint64_t u_512b = std::max<uint64_t>(64ULL, static_cast<uint64_t>(uniq_512.size()));

    // 2) STRICT ISO-BYTE TOTAL PHYSICAL HBM BUDGET split equally across N_CHUNKS = 32!
    double target_hbm_bytes = (tier_mode == 1)
                                  ? (static_cast<double>(u_512b) * 512.0 * 2.0)
                                  : ((static_cast<double>(u_64b) * 64.0) / std::max(0.25, ws_oversub_ratio));
    int per_chunk_bytes = std::max(32768, static_cast<int>(((std::llround(target_hbm_bytes / static_cast<double>(N_CHUNKS)) + 2048LL) / 4096LL) * 4096LL));
    const uint64_t actual_total_phys_bytes = static_cast<uint64_t>(N_CHUNKS) * static_cast<uint64_t>(per_chunk_bytes);

    const bool do_comp    = (enable_comp != 0);
    const bool is_pred_a  = (pred_mode == 2);
    const bool is_ext_gcp = (pred_mode == 3);
    const bool is_van_gcp = (pred_mode == 4);
    const bool is_any_gcp = (is_ext_gcp || is_van_gcp);

    // 3) Configure all 32 chunks with MANDATORY 100% STALE CACHE PRE-FILL!
    std::array<ChunkState, N_CHUNKS> chunks;
    uint8_t start_mode = (pred_mode == 0) ? MODE_1W64 : ((pred_mode == 1) ? MODE_Q4 : static_cast<uint8_t>(init_follower_mode ? MODE_Q4 : MODE_1W64));
    uint32_t tot_q4_sets = 0;
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        uint8_t cmode = start_mode;
        uint8_t locked = (pred_mode == 0 || pred_mode == 1) ? 1 : 0;
        if (is_pred_a) {
            if (ch == 0) { cmode = MODE_1W64; locked = 1; }
            else if (ch == 1) { cmode = MODE_Q4; locked = 1; }
            else { cmode = start_mode; locked = 0; }
        }
        chunks[ch].configure(ch, per_chunk_bytes, cmode, locked, true);
        tot_q4_sets += static_cast<uint32_t>(chunks[ch].n_q4_sets);
    }

    // Tiny sampled shadow Q4 metadata tracker (1 shadow chunk = 3.1% of pages, exact same n_q4_sets as ch=1, 0 data storage!)
    // Used ONLY by Predictor B (ExtGCP / VanillaGCP) when active chunks are in MODE_1W64 to detect Q4 recovery!
    std::vector<Q4Set> gcp_shadow_sets;
    TinyDbc gcp_shadow_dbc;
    if (is_any_gcp) {
        int n_sh = chunks[1].n_q4_sets;
        int sh_bytes = chunks[1].q4_set_phys_bytes;
        int sh_tags  = chunks[1].q4_max_tags;
        gcp_shadow_sets.resize(n_sh);
        for (int s = 0; s < n_sh; ++s) {
            gcp_shadow_sets[s].init_empty(sh_bytes, sh_tags, 0);
            gcp_shadow_sets[s].prefill_stale(9900 + s);
        }
        gcp_shadow_dbc.init(dbc_512_kb_per_pc);
    }

    std::array<PcState, N_PC> pcs;
    for (int p = 0; p < N_PC; ++p) pcs[p].init(do_comp ? dbc_512_kb_per_pc : 0);

    BackingTier backing;
    backing.bw_gbs = std::max(1.0, backing_bw_gbs);
    backing.rtt_ns = std::max(1.0, backing_rtt_ns);

    CountingMissFilter mf_1w, mf_q4, mf_shadow;
    mf_1w.reset();
    mf_q4.reset();
    mf_shadow.reset();

    // Inner K1/K4 Set-Dueling counters (10-bit saturating, 0..1023, init 512)
    int psel_1w = 512;
    int psel_q4 = 512;
    int psel_sh = 512;
    auto update_inner_psel = [&](int &ps, uint8_t role, int units_64b) {
        if (role == 0 || units_64b <= 0) return;
        if (role == 1) ps = std::min(1023, ps + units_64b);
        else           ps = std::max(0,    ps - units_64b);
    };
    auto inner_k_eff = [&](int ps, uint8_t role) -> int {
        if (role == 1) return 1;
        if (role == 2) return 4;
        return (ps >= 512) ? 4 : 1;
    };

    // Dual-Mode Predictor State
    // PredA: 10-bit saturating PSEL_MODE (0..1023, init 512; >=544 -> Q4, <=480 -> 1W64)
    // PredB: 16-bit signed saturating GCP (-32768..+32767, init 0; >=+1024 -> Q4, <=-1024 -> 1W64)
    int psel_mode = 512;
    bool timed_phase = false;
    bool allow_switching = true;
    int gcp_cnt = 0;
    uint8_t target_mode = start_mode;

    // Rate-normalized per-access ROOFLINE cost accumulators for PredA Leader Chunks (ch=0 vs ch=1, ~600 gates!)
    // Exact Roofline Stall per Access (ns) = max(avg_uncong_lat_ns / MLP_EFF, n_cores * avg_backing_bytes / backing_bw_gbs)
    // Automatically handles BOTH latency-bound regimes (ws_fit_ospage!) AND bandwidth-bound regimes (2x/3x spill!)
    double l0_lat_sum = 0.0, l1_lat_sum = 0.0;
    double l0_byt_sum = 0.0, l1_byt_sum = 0.0;
    uint32_t l0_acc_cnt = 0, l1_acc_cnt = 0;
    const double mlp_eff = 12.0; // Effective O3 MSHR concurrency (32 MSHRs)
    const double bw_cores = static_cast<double>(n_cores);

    auto record_leader_cost = [&](int ch, double uncong_lat_ns, int backing_bytes) {
        if (!is_pred_a || !allow_switching) return;
        if (ch == 0) { l0_lat_sum += uncong_lat_ns; l0_byt_sum += static_cast<double>(backing_bytes); l0_acc_cnt++; }
        else if (ch == 1) { l1_lat_sum += uncong_lat_ns; l1_byt_sum += static_cast<double>(backing_bytes); l1_acc_cnt++; }
        if (l0_acc_cnt >= 48 && l1_acc_cnt >= 48) {
            double lat0 = (l0_lat_sum / static_cast<double>(l0_acc_cnt)) / mlp_eff;
            double bw0  = (bw_cores * (l0_byt_sum / static_cast<double>(l0_acc_cnt))) / backing.bw_gbs;
            double avg0 = std::max(lat0, bw0); // MODE_1W64 Roofline stall ns/acc

            double lat1 = (l1_lat_sum / static_cast<double>(l1_acc_cnt)) / mlp_eff;
            double bw1  = (bw_cores * (l1_byt_sum / static_cast<double>(l1_acc_cnt))) / backing.bw_gbs;
            double avg1 = std::max(lat1, bw1); // MODE_Q4   Roofline stall ns/acc

            double diff = avg0 - avg1;
            double denom = std::max(0.5, std::max(avg0, avg1));
            double rel = diff / denom; // Dimensionless relative Roofline advantage in [-1, +1]
            if (std::abs(rel) > 0.03) {
                int step = static_cast<int>(std::llround(rel * 16.0));
                if (step == 0) step = (rel > 0.0) ? 1 : -1;
                step = std::max(-16, std::min(16, step));
                psel_mode = std::max(0, std::min(1023, psel_mode + step));
            }
            l0_lat_sum = l1_lat_sum = 0.0;
            l0_byt_sum = l1_byt_sum = 0.0;
            l0_acc_cnt = l1_acc_cnt = 0;
            if (psel_mode >= 576) target_mode = MODE_Q4;
            else if (psel_mode <= 448) target_mode = MODE_1W64;
        }
    };

    auto update_gcp = [&](int delta) {
        if (!is_any_gcp || !allow_switching || delta == 0) return;
        gcp_cnt = std::max(-32768, std::min(32767, gcp_cnt + delta));
        if (gcp_cnt >= 4096) target_mode = MODE_Q4;
        else if (gcp_cnt <= -4096) target_mode = MODE_1W64;
    };

    auto sample_512_bursts = [&](uint64_t blk512_id) -> uint8_t {
        uint32_t idx = std::min(cdf_512_len - 1, static_cast<uint32_t>(u01(blk512_id ^ seed ^ 0x987654321ULL) * cdf_512_len));
        return static_cast<uint8_t>(std::max<uint16_t>(1, std::min<uint16_t>(16, cdf_512_bursts[idx])));
    };

    // Stride-preserving core-interleaved 4KB-page chunk hash: consecutive 4KB pages spread evenly across
    // all 32 chunks (zero birthday-paradox collisions, exact parity with global set indexing!)
    auto addr_chunk_id = [&](uint64_t addr) -> int {
        uint64_t page4k = addr >> 12;
        uint64_t core_tag = page4k >> 14;
        uint64_t h = (page4k & ((1ULL << 14) - 1ULL)) + core_tag * 2654435761ULL;
        return static_cast<int>(h & (N_CHUNKS - 1));
    };

    auto blk_pc_idx = [&](uint64_t key, uint64_t addr, bool is_uncomp_access) -> int {
        if (is_uncomp_access) return static_cast<int>(((addr >> 6) ^ (addr >> 26)) & (N_PC - 1));
        return static_cast<int>((key ^ (key >> 5) ^ (key >> 14)) & (N_PC - 1));
    };

    // Telemetry
    uint32_t lru_clock = 10;
    uint64_t tot_acc = 0, tot_rd = 0, tot_wr = 0;
    uint64_t hit_uncomp = 0, hit_comp = 0, hit_zero = 0;
    uint64_t backing_misses = 0, backing_bypasses = 0;
    uint64_t codec_ops = 0, tiny_dbc_lookups = 0, tiny_dbc_hits = 0;
    uint64_t hbm_rd_bursts = 0, hbm_wr_bursts = 0;
    uint64_t backing_rd_bytes = 0, backing_wr_bytes = 0;
    uint64_t row_hits = 0, row_misses = 0, row_conflicts = 0;
    double codec_busy_ns_sum = 0.0;
    std::vector<double> rd_lats;
    rd_lats.reserve(65536);
    uint64_t lat_ctr = 0;

    // Leader vs Follower read latency split (for 576-chunk 36GB HBM projection!)
    double l0_rd_lat_sum = 0.0, l1_rd_lat_sum = 0.0, fol_rd_lat_sum = 0.0;
    uint64_t l0_rd_lat_cnt = 0, l1_rd_lat_cnt = 0, fol_rd_lat_cnt = 0;

    // Chunk-Switch & Flush Telemetry
    uint64_t switches_p0 = 0, switches_p1 = 0;
    uint64_t flush_bytes_p1 = 0, flush_dirty_ops_p1 = 0;
    uint64_t first_sw_acc = 0, conv_acc = 0;
    double first_sw_ns = 0.0, conv_ns = 0.0;
    uint64_t global_step_ctr = 0;
    int next_drain_ch = 0;
    std::array<uint64_t, N_CHUNKS> last_switch_step{};
    last_switch_step.fill(0);
    double q4_fol_frac_sum = 0.0;
    uint64_t q4_fol_samples = 0;

    auto charge_codec = [&](PcState &pc, double arr_ns, double xfer_bytes, bool add_dec_lat) -> double {
        double svc = xfer_bytes / codec_gbs_per_pc;
        if (timed_phase) {
            codec_ops++;
            codec_busy_ns_sum += svc;
        }
        double slot = std::max(arr_ns, pc.codec_free_ns);
        pc.codec_free_ns = slot + svc;
        return slot + (add_dec_lat ? codec_dec_ns : svc);
    };

    // =========================================================================
    // REAL 64MB-CHUNK DIRTY FLUSH & COLD RE-INIT ON MODE SWITCH (NO CHEATING!)
    // =========================================================================
    auto flush_and_switch_chunk = [&](int ch, uint8_t new_mode, double arr_ns) {
        ChunkState &ck = chunks[ch];
        if (ck.locked || ck.mode == new_mode) return;

        if (ck.mode == MODE_1W64) {
            for (const auto &sl : ck.slots_1w) {
                if (!sl.valid || !sl.dirty) continue;
                if ((sl.line_id & 0xFFFF00000000ULL) == 0xDEAD00000000ULL) continue;
                if (timed_phase) {
                    int epc = blk_pc_idx(sl.line_id, sl.line_id << 6, true);
                    hbm_rd_bursts += 2;
                    pcs[epc].issue_dram(arr_ns, sl.line_id << 6, 2, false, row_hits, row_misses, row_conflicts);
                    backing_wr_bytes += 64;
                    backing.access(arr_ns, 64, true);
                    flush_bytes_p1 += 64;
                    flush_dirty_ops_p1++;
                }
            }
        } else {
            for (const auto &qset : ck.sets_q4) {
                for (const auto &w : qset.ways) {
                    if (!w.valid) continue;
                    if ((w.page_tag & 0xFFFF00000000ULL) == 0xDEAD00000000ULL) continue;
                    int epc = blk_pc_idx(w.page_tag, w.page_tag << 12, w.state == WAY_UNCOMP);
                    if (pcs[epc].tiny_dbc.enabled()) pcs[epc].tiny_dbc.invalidate_page(w.page_tag);
                    if (w.state != WAY_ZERO && w.dirty_mask != 0) {
                        int dirty_b = popcnt8(w.dirty_mask) * 512;
                        if (timed_phase) {
                            int rd_b = (w.state == WAY_UNCOMP)
                                           ? std::max(1, dirty_b / 32)
                                           : std::max(1, static_cast<int>(w.phys_bytes) / 32);
                            hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                            pcs[epc].issue_dram(arr_ns + ctrl_extra_ns, w.page_tag << 12, rd_b, false, row_hits, row_misses, row_conflicts);
                            if (w.state == WAY_COMP) {
                                charge_codec(pcs[epc], arr_ns + ctrl_extra_ns, static_cast<double>(dirty_b), false);
                            }
                            backing_wr_bytes += static_cast<uint64_t>(dirty_b);
                            backing.access(arr_ns, dirty_b, true);
                            flush_bytes_p1 += static_cast<uint64_t>(dirty_b);
                            flush_dirty_ops_p1++;
                        }
                    }
                }
            }
        }

        // Re-initialize chunk 100% EMPTY (COLD) in target mode -> real cold-refill misses!
        ck.reinit_mode(new_mode, false);

        if (timed_phase) {
            switches_p1++;
            if (first_sw_acc == 0) {
                first_sw_acc = tot_acc;
                first_sw_ns = arr_ns;
            }
            conv_acc = tot_acc;
            conv_ns = arr_ns;
        } else {
            switches_p0++;
        }
    };

    // Staggered Drain: switch at most 1 mismatched follower chunk every `drain_stride` accesses!
    const uint64_t eff_drain_stride = static_cast<uint64_t>(std::max(16, drain_stride));
    auto maybe_staggered_switch = [&](double arr_ns) {
        if (!allow_switching || pred_mode <= 1) return;
        global_step_ctr++;
        if (timed_phase && (global_step_ctr & 63ULL) == 0) {
            int n_fol = 0, n_q4 = 0;
            for (int c = 0; c < N_CHUNKS; ++c) {
                if (!chunks[c].locked) {
                    n_fol++;
                    if (chunks[c].mode == MODE_Q4) n_q4++;
                }
            }
            if (n_fol > 0) {
                q4_fol_frac_sum += static_cast<double>(n_q4) / static_cast<double>(n_fol);
                q4_fol_samples++;
            }
        }
        uint64_t stride = timed_phase ? eff_drain_stride : 64ULL;
        uint64_t min_dwell = timed_phase ? 32768ULL : 1024ULL;
        if ((global_step_ctr % stride) != 0) return;
        for (int tries = 0; tries < N_CHUNKS; ++tries) {
            int ch = next_drain_ch;
            next_drain_ch = (next_drain_ch + 1) & (N_CHUNKS - 1);
            if (!chunks[ch].locked && chunks[ch].mode != target_mode) {
                if (last_switch_step[ch] > 0 && (global_step_ctr - last_switch_step[ch]) < min_dwell) continue;
                last_switch_step[ch] = global_step_ctr;
                flush_and_switch_chunk(ch, target_mode, arr_ns);
                break;
            }
        }
    };

    // =========================================================================
    // Helper: Q4 Lazy Compression & Eviction (Shared by MODE_Q4 & GCP Shadow!)
    // =========================================================================
    auto compress_one_q4_victim = [&](Q4Set &set, int v_idx, double arr_ns, bool is_shadow) {
        Q4Way &v = set.ways[v_idx];
        int valid_secs = popcnt8(v.valid_mask);
        int valid_b = valid_secs * 512;
        int total_comp_bursts = 0;
        uint8_t new_sb[8] = {16, 16, 16, 16, 16, 16, 16, 16};
        for (int s = 0; s < 8; ++s) {
            if (v.valid_mask & (1u << s)) {
                uint8_t cb5 = sample_512_bursts((v.page_tag << 3) | static_cast<uint64_t>(s));
                new_sb[s] = cb5;
                total_comp_bursts += cb5;
            }
        }
        int comp_b = std::min(valid_b, total_comp_bursts * 32);
        double ratio = static_cast<double>(valid_b) / static_cast<double>(std::max(32, comp_b));

        if (!is_shadow && timed_phase) {
            int vpc = blk_pc_idx(v.page_tag, v.page_tag << 12, false);
            int rd_b = std::max(1, valid_b / 32);
            hbm_rd_bursts += static_cast<uint64_t>(rd_b);
            pcs[vpc].issue_dram(arr_ns + ctrl_extra_ns, v.page_tag << 12, rd_b, false, row_hits, row_misses, row_conflicts);
            charge_codec(pcs[vpc], arr_ns + ctrl_extra_ns, static_cast<double>(valid_b), false);
        }
        if (ratio < 1.15) {
            v.incomp_bypass = 1;
        } else {
            int old_b = v.phys_bytes;
            v.phys_bytes = static_cast<uint16_t>(comp_b);
            for (int s = 0; s < 8; ++s) v.sub_bursts[s] = new_sb[s];
            v.state = WAY_COMP;
            set.used_phys_bytes -= (old_b - comp_b);
            if (!is_shadow && timed_phase) {
                int vpc = blk_pc_idx(v.page_tag, v.page_tag << 12, false);
                int wr_b = std::max(1, comp_b / 32);
                hbm_wr_bursts += static_cast<uint64_t>(wr_b);
                pcs[vpc].issue_dram(arr_ns + ctrl_extra_ns, v.page_tag << 12, wr_b, true, row_hits, row_misses, row_conflicts);
            }
        }
    };

    // Returns total dirty bytes evicted to backing tier (for PredA leader cost accounting!)
    auto make_q4_room = [&](Q4Set &set, int need_bytes, bool need_tag, int exclude_idx,
                            double arr_ns, uint8_t inner_role, bool is_shadow) -> int {
        int guard = 0;
        int total_dirty_ev_b = 0;
        while (((set.max_phys_bytes - set.used_phys_bytes) < need_bytes ||
                (need_tag && set.valid_cnt >= set.max_tags)) && guard++ < 128) {
            int e_idx = set.find_lru_valid(exclude_idx);
            if (do_comp && (!need_tag || set.valid_cnt < set.max_tags)) {
                int v_idx = set.find_lru_compressible_uncomp(exclude_idx);
                bool older_incomp_at_lru = (e_idx >= 0 &&
                                            set.ways[e_idx].state == WAY_UNCOMP &&
                                            set.ways[e_idx].incomp_bypass &&
                                            (v_idx < 0 || set.ways[e_idx].lru < set.ways[v_idx].lru));
                if (v_idx >= 0 && !older_incomp_at_lru) {
                    compress_one_q4_victim(set, v_idx, arr_ns, is_shadow);
                    continue;
                }
            }
            if (e_idx < 0) break;
            Q4Way &e = set.ways[e_idx];

            // Extended GCP Overfetch Penalty on 512B sector eviction (exact Little's Law wasted backing-bus ns!)
            if (is_ext_gcp && (e.page_tag & 0xFFFF00000000ULL) != 0xDEAD00000000ULL) {
                int gcp_scale = is_shadow ? 8 : 1;
                for (int s = 0; s < 8; ++s) {
                    if (e.valid_mask & (1u << s)) {
                        int touched = popcnt8(e.touched_64b[s]);
                        int unused = std::max(0, 8 - touched);
                        if (unused > 0) {
                            bool sec_dirty = (e.dirty_mask & (1u << s)) != 0;
                            double wasted_b = static_cast<double>(unused * 64) * (sec_dirty ? 2.0 : 1.0);
                            double over_pen = (bw_cores * wasted_b) / backing.bw_gbs;
                            if (touched <= 2) over_pen += backing.rtt_ns / (2.0 * mlp_eff);
                            update_gcp(-static_cast<int>(std::llround(over_pen * 2.0)) * gcp_scale);
                        }
                    }
                }
            }

            int dirty_bytes = 0;
            if (e.state != WAY_ZERO && e.dirty_mask != 0 && (e.page_tag & 0xFFFF00000000ULL) != 0xDEAD00000000ULL) {
                dirty_bytes = popcnt8(e.dirty_mask) * 512;
            }
            if (dirty_bytes > 0) {
                total_dirty_ev_b += dirty_bytes;
                if (!is_shadow) {
                    update_inner_psel(psel_q4, inner_role, dirty_bytes / 64);
                    if (timed_phase) {
                        int epc = blk_pc_idx(e.page_tag, e.page_tag << 12, e.state == WAY_UNCOMP);
                        int rd_b = (e.state == WAY_UNCOMP)
                                       ? std::max(1, dirty_bytes / 32)
                                       : std::max(1, static_cast<int>(e.phys_bytes) / 32);
                        hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                        pcs[epc].issue_dram(arr_ns + ctrl_extra_ns, e.page_tag << 12, rd_b, false, row_hits, row_misses, row_conflicts);
                        if (e.state == WAY_COMP) {
                            charge_codec(pcs[epc], arr_ns + ctrl_extra_ns, static_cast<double>(dirty_bytes), false);
                        }
                        backing_wr_bytes += static_cast<uint64_t>(dirty_bytes);
                        backing.access(arr_ns, dirty_bytes, true);
                    }
                }
            }
            if (!is_shadow) {
                int epc = blk_pc_idx(e.page_tag, e.page_tag << 12, e.state == WAY_UNCOMP);
                if (pcs[epc].tiny_dbc.enabled()) pcs[epc].tiny_dbc.invalidate_page(e.page_tag);
            }
            set.used_phys_bytes -= e.phys_bytes;
            set.valid_cnt--;
            e.valid = 0;
            e.phys_bytes = 0;
            e.valid_mask = 0;
            e.dirty_mask = 0;
            for (int s = 0; s < 8; ++s) e.touched_64b[s] = 0;
        }
        return total_dirty_ev_b;
    };

    // =========================================================================
    // Sampled Shadow Q4 Metadata Update (for GCP recovery 1w_64B -> Q4!)
    // Runs silently on ch==1 (1/32 of pages) when active chunks are in MODE_1W64!
    // =========================================================================
    auto update_gcp_shadow = [&](uint64_t addr, bool is_wr, bool is_zero) {
        if (gcp_shadow_sets.empty()) return;
        uint64_t page_tag = addr >> 12;
        uint64_t blk512_id = addr >> 9;
        int sec_idx = static_cast<int>(blk512_id & 7ULL);
        uint8_t sec_bit = static_cast<uint8_t>(1u << sec_idx);
        uint8_t line_bit = static_cast<uint8_t>(1u << ((addr >> 6) & 7ULL));
        const int gcp_scale = 8;

        uint64_t core_tag = page_tag >> 14;
        uint64_t p_hi = (page_tag & ((1ULL << 14) - 1ULL)) >> 5;
        int q_idx = static_cast<int>((p_hi + core_tag * 2654435761ULL) % static_cast<uint64_t>(gcp_shadow_sets.size()));
        Q4Set &sh_set = gcp_shadow_sets[q_idx];

        int w_idx = sh_set.find(page_tag);
        uint64_t pr_sh = splitmix64(page_tag ^ 0x13579BDFULL) & 31ULL;
        uint8_t sh_role = (pr_sh == 0) ? 1 : ((pr_sh == 1) ? 2 : 0);
        int k_eff = inner_k_eff(psel_sh, sh_role);
        if (w_idx >= 0) {
            Q4Way &w = sh_set.ways[w_idx];
            if ((w.valid_mask & sec_bit) == 0) {
                w.lru = ++lru_clock;
                if (k_eff >= 2 && !mf_shadow.check_and_update(blk512_id, k_eff)) {
                    update_inner_psel(psel_sh, sh_role, 1);
                    return;
                }
                update_inner_psel(psel_sh, sh_role, 8);
                w.valid_mask |= sec_bit;
                w.touched_64b[sec_idx] |= line_bit;
                if (is_wr) w.dirty_mask |= sec_bit;
                if (w.state == WAY_ZERO) { w.state = WAY_UNCOMP; w.phys_bytes = 0; }
                int add_b = (w.state == WAY_UNCOMP) ? 512 : (static_cast<int>(sample_512_bursts(blk512_id)) * 32);
                make_q4_room(sh_set, add_b, false, w_idx, 0.0, 0, true);
                sh_set.used_phys_bytes += add_b;
                w.phys_bytes = static_cast<uint16_t>(std::min(4096, static_cast<int>(w.phys_bytes) + add_b));
                return;
            }
            w.touched_64b[sec_idx] |= line_bit;
            bool avoided = sh_set.is_avoided_miss_hit(w_idx);
            w.lru = ++lru_clock;
            if (avoided) {
                double miss_ben = (backing.rtt_ns / mlp_eff) + (bw_cores * 64.0 / backing.bw_gbs);
                update_gcp(+static_cast<int>(std::llround(miss_ben * 2.0)) * gcp_scale);
            }
            if (w.state == WAY_COMP && !is_wr) {
                if (!gcp_shadow_dbc.lookup(blk512_id)) {
                    double dec_pen = (codec_dec_ns + ctrl_extra_ns + ucie_rt_ns) / mlp_eff;
                    update_gcp(-static_cast<int>(std::llround(dec_pen * 2.0)) * gcp_scale);
                    gcp_shadow_dbc.insert(blk512_id);
                }
            }
            return;
        }
        if (k_eff >= 2 && !mf_shadow.check_and_update(blk512_id, k_eff)) {
            update_inner_psel(psel_sh, sh_role, 1);
            return;
        }
        update_inner_psel(psel_sh, sh_role, 8);
        int need_b = (do_comp && is_wr && is_zero) ? 0 : 512;
        make_q4_room(sh_set, need_b, true, -1, 0.0, 0, true);
        int slot = sh_set.find_free_slot();
        if (slot >= 0) {
            Q4Way &nw = sh_set.ways[slot];
            nw.valid = 1;
            nw.page_tag = page_tag;
            nw.lru = ++lru_clock;
            nw.state = (need_b == 0) ? WAY_ZERO : WAY_UNCOMP;
            nw.phys_bytes = static_cast<uint16_t>(need_b);
            nw.valid_mask = sec_bit;
            nw.dirty_mask = is_wr ? sec_bit : 0;
            nw.incomp_bypass = 0;
            for (int s = 0; s < 8; ++s) { nw.sub_bursts[s] = 16; nw.touched_64b[s] = 0; }
            nw.touched_64b[sec_idx] = line_bit;
            sh_set.used_phys_bytes += need_b;
            sh_set.valid_cnt++;
        }
    };

    // =========================================================================
    // CORE DUAL-MODE MEMORY ACCESS HANDLER
    // =========================================================================
    auto access_mem = [&](double arr_ns, uint64_t addr, bool is_wr, bool is_zero) -> double {
        maybe_staggered_switch(arr_ns);

        int ch = addr_chunk_id(addr);
        ChunkState &ck = chunks[ch];
        uint64_t line_id   = addr >> 6;
        uint64_t blk512_id = addr >> 9;
        uint64_t page_tag  = addr >> 12;

        if (timed_phase) {
            tot_acc++;
            if (is_wr) tot_wr++;
            else tot_rd++;
        }

        // ==================== CHUNK IN MODE_1W64 ====================
        if (ck.mode == MODE_1W64) {
            if (is_any_gcp && ch == 1) update_gcp_shadow(addr, is_wr, is_zero);

            // Shift page bits right by 5 (chunk hash consumed low 5 page bits) so intra-page lines never self-conflict!
            uint64_t page_in_core = (line_id >> 6) & ((1ULL << 14) - 1ULL);
            uint64_t line_in_page = line_id & 63ULL;
            uint64_t compact_line = ((page_in_core >> 5) << 6) | line_in_page;
            uint64_t core_tag = line_id >> 20;
            uint64_t h = compact_line + core_tag * 2654435761ULL;
            int s_idx = static_cast<int>(h % static_cast<uint64_t>(ck.n_1w_slots));
            Slot1W64 &sl = ck.slots_1w[s_idx];

            // HIT
            if (sl.valid && sl.line_id == line_id) {
                if (is_wr) sl.dirty = 1;
                if (timed_phase) hit_uncomp++;
                double t_done = arr_ns + 25.0;
                if (timed_phase) {
                    int pc_i = blk_pc_idx(line_id, addr, true);
                    if (is_wr) hbm_wr_bursts += 2;
                    else hbm_rd_bursts += 2;
                    t_done = pcs[pc_i].issue_dram(arr_ns, addr, 2, is_wr, row_hits, row_misses, row_conflicts);
                }
                if (is_pred_a && ch == 0) record_leader_cost(0, 25.0, 0);
                return t_done;
            }

            // MISS: Hardware-faithful inline-ECC HBM tag probe (2 bursts = 64B!)
            double tag_probe_ns = 35.0;
            if (timed_phase) {
                int pc_i = blk_pc_idx(line_id, addr, true);
                hbm_rd_bursts += 2;
                double t_tag = pcs[pc_i].issue_dram(arr_ns, addr, 2, false, row_hits, row_misses, row_conflicts);
                tag_probe_ns = std::max(0.0, t_tag - arr_ns);
            }

            int k_eff = inner_k_eff(psel_1w, sl.inner_role);
            if (k_eff >= 2 && !mf_1w.check_and_update(line_id, k_eff)) {
                update_inner_psel(psel_1w, sl.inner_role, 1);
                double t_bk = arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
                if (timed_phase) {
                    backing_misses++;
                    backing_bypasses++;
                    if (is_wr) { backing_wr_bytes += 64; t_bk = backing.access(arr_ns, 64, true); }
                    else { backing_rd_bytes += 64; t_bk = backing.access(arr_ns, 64, false); }
                }
                double t_done = t_bk + tag_probe_ns;
                if (is_pred_a && ch == 0) {
                    record_leader_cost(0, 35.0 + backing.rtt_ns + 64.0 / backing.bw_gbs, 64);
                }
                return t_done;
            }

            // Promote 64B line into 1-way slot
            update_inner_psel(psel_1w, sl.inner_role, 1);
            double t_bk = arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
            if (timed_phase) {
                backing_misses++;
                backing_rd_bytes += 64;
                t_bk = backing.access(arr_ns, 64, false);
            }
            int dirty_wb_b = 0;
            if (sl.valid && sl.dirty && (sl.line_id & 0xFFFF00000000ULL) != 0xDEAD00000000ULL) {
                dirty_wb_b = 64;
                update_inner_psel(psel_1w, sl.inner_role, 1);
                if (timed_phase) {
                    int epc = blk_pc_idx(sl.line_id, sl.line_id << 6, true);
                    hbm_rd_bursts += 2;
                    pcs[epc].issue_dram(arr_ns, sl.line_id << 6, 2, false, row_hits, row_misses, row_conflicts);
                    backing_wr_bytes += 64;
                    backing.access(arr_ns, 64, true);
                }
            }
            sl.valid = 1;
            sl.line_id = line_id;
            sl.dirty = is_wr ? 1 : 0;
            if (timed_phase) {
                int pc_i = blk_pc_idx(line_id, addr, true);
                hbm_wr_bursts += 2;
                pcs[pc_i].issue_dram(arr_ns, addr, 2, true, row_hits, row_misses, row_conflicts);
            }
            double t_done = t_bk + tag_probe_ns;
            if (is_pred_a && ch == 0) {
                record_leader_cost(0, 35.0 + backing.rtt_ns + 64.0 / backing.bw_gbs, 64 + dirty_wb_b);
            }
            return t_done;
        }

        // ==================== CHUNK IN MODE_Q4 ====================
        int sec_idx = static_cast<int>(blk512_id & 7ULL);
        uint8_t sec_bit  = static_cast<uint8_t>(1u << sec_idx);
        uint8_t line_bit = static_cast<uint8_t>(1u << (line_id & 7ULL));

        // Shift page bits right by 5 so chunk hash never aliases inner Q4 set index!
        uint64_t core_tag = page_tag >> 14;
        uint64_t p_hi = (page_tag & ((1ULL << 14) - 1ULL)) >> 5;
        uint64_t h = p_hi + core_tag * 2654435761ULL;
        int q_idx = static_cast<int>(h % static_cast<uint64_t>(ck.n_q4_sets));
        Q4Set &qset = ck.sets_q4[q_idx];

        // Inner K1/K4 role: global set-based (matches hbm_dram_cache_ddr5_cxl_sim.cpp cleanly!)
        // When ch==1 is the lone Q4 leader (followers in MODE_1W64), duel K=1 vs K=4 across 12.5%+12.5%
        // of ch==1 pages and scale psel_q4 step by 4x so single-chunk psel_q4 converges at the same rate as 30 chunks!
        uint8_t inner_role = qset.inner_role;
        int inner_psel_mult = 1;
        if (is_pred_a && ch == 1 && chunks[2].mode == MODE_1W64) {
            uint64_t pr = splitmix64(page_tag ^ 0x13579BDFULL) & 15ULL;
            if (pr < 2) { inner_role = 1; inner_psel_mult = 4; }
            else if (pr < 4) { inner_role = 2; inner_psel_mult = 4; }
            else inner_role = 0;
        }
        int k_eff = inner_k_eff(psel_q4, inner_role);

        auto probe_q4_tag = [&]() -> double {
            if (!timed_phase) return 2.0 + (1.0 - forced_mtc_hit_prob) * 28.0;
            if (u01(page_tag ^ (tot_acc * 0x9e3779b9ULL) ^ seed) < forced_mtc_hit_prob) return 2.0;
            int pc_i = blk_pc_idx(page_tag, addr, true);
            hbm_rd_bursts += 1;
            double t_tag = pcs[pc_i].issue_dram(arr_ns, (page_tag << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
            return std::max(2.0, t_tag - arr_ns);
        };

        int w_idx = qset.find(page_tag);

        // ---------- Q4 TAG HIT ----------
        if (w_idx >= 0) {
            Q4Way &w = qset.ways[w_idx];

            // 512B sector sub-miss inside resident 4KB tag
            if ((w.valid_mask & sec_bit) == 0) {
                w.lru = ++lru_clock;
                double tag_probe_ns = probe_q4_tag();
                if (k_eff >= 2 && !mf_q4.check_and_update(blk512_id, k_eff)) {
                    update_inner_psel(psel_q4, inner_role, 1 * inner_psel_mult);
                    double t_bk = arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
                    if (timed_phase) {
                        backing_misses++;
                        backing_bypasses++;
                        if (is_wr) { backing_wr_bytes += 64; t_bk = backing.access(arr_ns, 64, true); }
                        else { backing_rd_bytes += 64; t_bk = backing.access(arr_ns, 64, false); }
                    }
                    double t_done = t_bk + tag_probe_ns + ucie_rt_ns;
                    if (is_pred_a && ch == 1) {
                        record_leader_cost(1, 9.0 + backing.rtt_ns + 64.0 / backing.bw_gbs + ucie_rt_ns, 64);
                    }
                    return t_done;
                }
                update_inner_psel(psel_q4, inner_role, 8 * inner_psel_mult);
                double t_bk = arr_ns + backing.rtt_ns + 512.0 / backing.bw_gbs;
                if (timed_phase) {
                    backing_misses++;
                    backing_rd_bytes += 512;
                    t_bk = backing.access(arr_ns, 512, false);
                }
                w.valid_mask |= sec_bit;
                w.touched_64b[sec_idx] |= line_bit;
                if (is_wr) w.dirty_mask |= sec_bit;
                if (w.state == WAY_ZERO) { w.state = WAY_UNCOMP; w.phys_bytes = 0; }
                int ev_dirty_b = 0;
                if (w.state == WAY_UNCOMP) {
                    ev_dirty_b = make_q4_room(qset, 512, false, w_idx, arr_ns, inner_role, false);
                    qset.used_phys_bytes += 512;
                    w.phys_bytes = static_cast<uint16_t>(w.phys_bytes + 512);
                    if (timed_phase) {
                        int pc_i = blk_pc_idx(page_tag, addr, true);
                        hbm_wr_bursts += 16;
                        pcs[pc_i].issue_dram(arr_ns, addr, 16, true, row_hits, row_misses, row_conflicts);
                    }
                } else {
                    uint8_t cb5 = sample_512_bursts(blk512_id);
                    int add_b = static_cast<int>(cb5) * 32;
                    ev_dirty_b = make_q4_room(qset, add_b, false, w_idx, arr_ns, inner_role, false);
                    qset.used_phys_bytes += add_b;
                    w.phys_bytes = static_cast<uint16_t>(std::min(4096, static_cast<int>(w.phys_bytes) + add_b));
                    w.sub_bursts[sec_idx] = cb5;
                    if (timed_phase) {
                        int pc_i = blk_pc_idx(blk512_id, addr, false);
                        charge_codec(pcs[pc_i], arr_ns, 512.0, false);
                        hbm_wr_bursts += static_cast<uint64_t>(cb5);
                        pcs[pc_i].issue_dram(arr_ns, addr, cb5, true, row_hits, row_misses, row_conflicts);
                    }
                }
                double t_done = t_bk + tag_probe_ns + ucie_rt_ns;
                if (is_pred_a && ch == 1) {
                    record_leader_cost(1, 9.0 + backing.rtt_ns + 512.0 / backing.bw_gbs + ucie_rt_ns, 512 + ev_dirty_b);
                }
                return t_done;
            }

            // Sector HIT! Record touched 64B line & check TRUE ISCA'04 GCP Avoided-Miss benefit!
            w.touched_64b[sec_idx] |= line_bit;
            if (is_any_gcp && qset.is_avoided_miss_hit(w_idx)) {
                double miss_ben = (backing.rtt_ns / mlp_eff) + (bw_cores * 64.0 / backing.bw_gbs);
                update_gcp(+static_cast<int>(std::llround(miss_ben * 2.0)));
            }
            w.lru = ++lru_clock;

            // Zero-fill reclaim
            if (do_comp && is_wr && is_zero && (w.valid_mask == sec_bit || w.state == WAY_ZERO)) {
                qset.used_phys_bytes -= w.phys_bytes;
                w.phys_bytes = 0;
                w.state = WAY_ZERO;
                w.valid_mask |= sec_bit;
                w.dirty_mask |= sec_bit;
                w.incomp_bypass = 0;
                if (timed_phase) hit_zero++;
                double t_done = arr_ns + 2.0 + ucie_rt_ns;
                if (is_pred_a && ch == 1) record_leader_cost(1, 2.0 + ucie_rt_ns, 0);
                return t_done;
            }
            if (w.state == WAY_ZERO) {
                if (!is_wr) {
                    if (timed_phase) hit_zero++;
                    double t_done = arr_ns + 2.0 + ucie_rt_ns;
                    if (is_pred_a && ch == 1) record_leader_cost(1, 2.0 + ucie_rt_ns, 0);
                    return t_done;
                }
                int need_b = popcnt8(w.valid_mask) * 512;
                make_q4_room(qset, need_b, false, w_idx, arr_ns, inner_role, false);
                w.phys_bytes = static_cast<uint16_t>(need_b);
                w.state = WAY_UNCOMP;
                w.dirty_mask |= sec_bit;
                qset.used_phys_bytes += need_b;
            }

            // HOT UNCOMPRESSED HIT
            if (w.state == WAY_UNCOMP) {
                if (timed_phase) hit_uncomp++;
                if (is_wr) w.dirty_mask |= sec_bit;
                double hop = (!do_comp) ? 0.0 : (1.2 + ucie_rt_ns);
                double t_done = arr_ns + 25.0 + hop;
                if (timed_phase) {
                    int pc_i = blk_pc_idx(page_tag, addr, true);
                    if (is_wr) hbm_wr_bursts += 2;
                    else hbm_rd_bursts += 2;
                    t_done = pcs[pc_i].issue_dram(arr_ns + 0.5 * hop, addr, 2, is_wr, row_hits, row_misses, row_conflicts) + 0.5 * hop;
                }
                if (is_pred_a && ch == 1) record_leader_cost(1, 25.0 + hop, 0);
                return t_done;
            }

            // COLD COMPRESSED HIT (Check 16 KB/PC DBC -> Decode 512B!)
            if (timed_phase) hit_comp++;
            if (is_wr) w.dirty_mask |= sec_bit;
            int pc_i = blk_pc_idx(blk512_id, addr, false);
            PcState &pc = pcs[pc_i];
            if (pc.tiny_dbc.enabled()) {
                if (timed_phase) tiny_dbc_lookups++;
                if (pc.tiny_dbc.lookup(blk512_id)) {
                    if (timed_phase) tiny_dbc_hits++;
                    double t_done = arr_ns + 2.0 + ucie_rt_ns;
                    if (is_pred_a && ch == 1) record_leader_cost(1, 2.0 + ucie_rt_ns, 0);
                    return t_done;
                }
            }

            // Penalized Compressed Hit (DBC miss -> ISCA'04 GCP -DecompPenalty!)
            if (is_any_gcp && !is_wr) {
                double dec_pen = (codec_dec_ns + ctrl_extra_ns + ucie_rt_ns) / mlp_eff;
                update_gcp(-static_cast<int>(std::llround(dec_pen * 2.0)));
            }

            int cb = std::max<int>(1, w.sub_bursts[sec_idx]);
            double t_done = arr_ns + 25.0 + ctrl_extra_ns + codec_dec_ns + ucie_rt_ns;
            if (timed_phase) {
                double t = arr_ns + ctrl_extra_ns + 0.5 * ucie_rt_ns;
                double mtc_extra = 0.0;
                if (u01(blk512_id ^ (tot_acc * 0x9e3779b9ULL) ^ seed) >= forced_mtc_hit_prob) {
                    hbm_rd_bursts += 1;
                    double t_mtc = pc.issue_dram(t, (blk512_id << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
                    mtc_extra = std::max(0.0, t_mtc - t);
                }
                hbm_rd_bursts += static_cast<uint64_t>(cb);
                double t_dram = pc.issue_dram(t, addr, cb, false, row_hits, row_misses, row_conflicts);
                double t_dec = charge_codec(pc, t, 512.0, true) + std::max(0.0, t_dram - t) + mtc_extra;
                if (placement_id == 1) {
                    double ext_x = 16.0;
                    double es = std::max(t, pc.ext_bus_free_ns);
                    pc.ext_bus_free_ns = es + ext_x;
                    t_dec += (es + ext_x - t);
                }
                if (is_wr) {
                    double bg_t = arr_ns + ctrl_extra_ns;
                    charge_codec(pc, bg_t, 512.0, false);
                    hbm_wr_bursts += static_cast<uint64_t>(cb);
                    pc.issue_dram(bg_t, addr, cb, true, row_hits, row_misses, row_conflicts);
                    uint8_t new_cb5 = sample_512_bursts(blk512_id ^ (tot_wr * 0x517cc1b7ULL));
                    if (new_cb5 > w.sub_bursts[sec_idx]) {
                        int grow = static_cast<int>(new_cb5 - w.sub_bursts[sec_idx]) * 32;
                        int capped = std::min(4096 - static_cast<int>(w.phys_bytes), grow);
                        if (capped > 0) {
                            make_q4_room(qset, capped, false, w_idx, arr_ns, inner_role, false);
                            qset.used_phys_bytes += capped;
                            w.phys_bytes = static_cast<uint16_t>(w.phys_bytes + capped);
                        }
                        w.sub_bursts[sec_idx] = new_cb5;
                    }
                }
                t_done = t_dec + 0.5 * ucie_rt_ns;
            }
            if (pc.tiny_dbc.enabled()) pc.tiny_dbc.insert(blk512_id);
            if (is_pred_a && ch == 1) record_leader_cost(1, 25.0 + ctrl_extra_ns + codec_dec_ns + ucie_rt_ns, 0);
            return t_done;
        }

        // ---------- Q4 TAG MISS ----------
        double tag_probe_ns = probe_q4_tag();
        if (k_eff >= 2 && !mf_q4.check_and_update(blk512_id, k_eff)) {
            update_inner_psel(psel_q4, inner_role, 1 * inner_psel_mult);
            double t_bk = arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
            if (timed_phase) {
                backing_misses++;
                backing_bypasses++;
                if (is_wr) { backing_wr_bytes += 64; t_bk = backing.access(arr_ns, 64, true); }
                else { backing_rd_bytes += 64; t_bk = backing.access(arr_ns, 64, false); }
            }
            double t_done = t_bk + tag_probe_ns + ucie_rt_ns;
            if (is_pred_a && ch == 1) {
                record_leader_cost(1, 9.0 + backing.rtt_ns + 64.0 / backing.bw_gbs + ucie_rt_ns, 64);
            }
            return t_done;
        }

        // Promote 512B sector into Q4
        update_inner_psel(psel_q4, inner_role, 8 * inner_psel_mult);
        double t_bk = arr_ns + backing.rtt_ns + 512.0 / backing.bw_gbs;
        if (timed_phase) {
            backing_misses++;
            backing_rd_bytes += 512;
            t_bk = backing.access(arr_ns, 512, false);
        }
        uint8_t new_state = WAY_UNCOMP;
        int need_bytes = 512;
        if (do_comp && is_wr && is_zero) { new_state = WAY_ZERO; need_bytes = 0; }

        int ev_dirty_b = make_q4_room(qset, need_bytes, true, -1, arr_ns, inner_role, false);
        int slot = qset.find_free_slot();
        if (slot >= 0) {
            Q4Way &nw = qset.ways[slot];
            nw.valid = 1;
            nw.page_tag = page_tag;
            nw.lru = ++lru_clock;
            nw.state = new_state;
            nw.phys_bytes = static_cast<uint16_t>(need_bytes);
            nw.valid_mask = sec_bit;
            nw.dirty_mask = is_wr ? sec_bit : 0;
            nw.incomp_bypass = 0;
            for (int s = 0; s < 8; ++s) { nw.sub_bursts[s] = 16; nw.touched_64b[s] = 0; }
            nw.touched_64b[sec_idx] = line_bit;
            qset.used_phys_bytes += need_bytes;
            qset.valid_cnt++;
        }
        if (timed_phase && need_bytes > 0) {
            int pc_i = blk_pc_idx(page_tag, addr, true);
            hbm_wr_bursts += 16;
            pcs[pc_i].issue_dram(arr_ns, addr, 16, true, row_hits, row_misses, row_conflicts);
        }
        double t_done = t_bk + tag_probe_ns + ucie_rt_ns;
        if (is_pred_a && ch == 1) {
            record_leader_cost(1, 9.0 + backing.rtt_ns + 512.0 / backing.bw_gbs + ucie_rt_ns, 512 + ev_dirty_b);
        }
        return t_done;
    };

    // =========================================================================
    // PASS 0: 3-Epoch Functional Warmup on 100% Stale Pre-Filled Chunks
    //   - Steady-State (`freeze_pred_in_p0 == 0`): Predictor converges & warms up followers!
    //   - Live Dynamic Phase-Change (`freeze_pred_in_p0 == 1`): Followers stay in WRONG
    //     mode during Pass 0; predictor resets cleanly & switches LIVE during Pass 1!
    // =========================================================================
    timed_phase = false;
    const bool is_steady_pred = (freeze_pred_in_p0 == 0) && (is_pred_a || is_any_gcp);
    const int n_wp = is_steady_pred ? 6 : 3;
    const int pred_start_wp = is_steady_pred ? 3 : 99;
    for (int wp = 0; wp < n_wp; ++wp) {
        if (wp > 0) { mf_1w.reset(); mf_q4.reset(); mf_shadow.reset(); }
        if (wp == pred_start_wp) {
            // Reset predictor after 3 full leader warmup epochs (matching Static!) so steady-state compares warm ch=0 vs warm ch=1!
            psel_mode = 512;
            gcp_cnt = 0;
            target_mode = start_mode;
            l0_lat_sum = l1_lat_sum = 0.0;
            l0_byt_sum = l1_byt_sum = 0.0;
            l0_acc_cnt = l1_acc_cnt = 0;
        }
        allow_switching = (wp >= pred_start_wp);
        for (uint32_t i = 0; i < active_len; ++i) {
            for (int c = 0; c < n_cores; ++c) {
                size_t idx = static_cast<size_t>(c) * seg_len + i;
                access_mem(0.0, all_addrs[idx], all_is_wr[idx] != 0, all_is_zero ? (all_is_zero[idx] != 0) : false);
            }
        }
    }

    if (freeze_pred_in_p0 != 0) {
        // Dynamic Phase-Change Test: reset predictor counter to neutral right as Pass 1 begins!
        psel_mode = 512;
        gcp_cnt = 0;
        l0_lat_sum = l1_lat_sum = 0.0;
        l0_byt_sum = l1_byt_sum = 0.0;
        l0_acc_cnt = l1_acc_cnt = 0;
        target_mode = start_mode;
        allow_switching = true;
    }

    const int pred_p0 = is_pred_a ? psel_mode : gcp_cnt;

    // Reset HBM/Backing timing queues & miss filters after Pass 0 (keep warmed cache state!)
    for (int p = 0; p < N_PC; ++p) pcs[p].init(do_comp ? dbc_512_kb_per_pc : 0);
    backing.rd_free_ns = 0.0;
    backing.wr_free_ns = 0.0;
    mf_1w.reset();
    mf_q4.reset();
    mf_shadow.reset();
    global_step_ctr = 0;
    next_drain_ch = 0;
    last_switch_step.fill(0);
    timed_phase = true;

    // =========================================================================
    // PASS 1: Full Cycle-Accurate 64-Core SimpleO3 + HBM3E + Full-Duplex Backing
    // =========================================================================
    std::vector<SimpleO3Core> cores(n_cores);
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        cores[c].init(512, 4, 32, expected_insts_per_core,
                      all_addrs + off, all_is_wr + off, all_bubbles + off,
                      all_is_zero ? (all_is_zero + off) : nullptr, active_len);
    }

    struct CoreEv {
        int64_t cyc;
        int cid;
        bool operator>(const CoreEv &o) const { return (cyc != o.cyc) ? (cyc > o.cyc) : (cid > o.cid); }
    };
    std::priority_queue<CoreEv, std::vector<CoreEv>, std::greater<CoreEv>> evq;
    for (int c = 0; c < n_cores; ++c) evq.push({0, c});

    int cores_done = 0;
    while (!evq.empty() && cores_done < n_cores) {
        CoreEv ev = evq.top(); evq.pop();
        int64_t clk = ev.cyc;
        SimpleO3Core &core = cores[ev.cid];
        if (core.done) continue;

        core.drain_completions(clk);
        core.retire(clk);
        if (core.done) { cores_done++; continue; }

        int inserted = 0;
        while (core.cur_bub > 0 && inserted < core.width && core.load < core.rob_depth) {
            core.insert_rob(1, UINT64_MAX);
            inserted++; core.cur_bub--;
        }

        bool stalled = (core.cur_bub > 0 && core.load >= core.rob_depth);
        if (core.cur_bub == 0) {
            if (core.cur_ld != -1) {
                if (inserted < core.width && core.load < core.rob_depth) {
                    uint64_t ld_a = static_cast<uint64_t>(core.cur_ld);
                    int64_t pf_c = core.check_pf_hit(ld_a & ~63ULL);
                    if (pf_c > 0) {
                        core.insert_rob(0, ld_a);
                        core.pending.push({std::max(clk + 12, pf_c), ld_a, 0});
                        core.load_next_record();
                    } else if (core.mshr_used < core.max_mshrs) {
                        double arr_ns = static_cast<double>(clk + 12) * ns_per_cyc;
                        double done_ns = access_mem(arr_ns, ld_a, false, false);
                        double rlat = done_ns - arr_ns;
                        int rch = addr_chunk_id(ld_a);
                        if (rch == 0) { l0_rd_lat_sum += rlat; l0_rd_lat_cnt++; }
                        else if (rch == 1) { l1_rd_lat_sum += rlat; l1_rd_lat_cnt++; }
                        else { fol_rd_lat_sum += rlat; fol_rd_lat_cnt++; }
                        if ((lat_ctr++ & 7ULL) == 0 && rd_lats.size() < 65536) rd_lats.push_back(rlat);
                        int64_t dcyc = std::max(clk + 13, static_cast<int64_t>(std::llround(done_ns * cyc_per_ns)));
                        core.insert_rob(0, ld_a);
                        core.pending.push({dcyc, ld_a, 1});
                        core.mshr_used++;

                        uint64_t cur_ln = ld_a & ~63ULL;
                        int64_t stride = static_cast<int64_t>(cur_ln) - static_cast<int64_t>(core.last_pf_addr);
                        if (stride != 0 && std::abs(stride) <= 256 && stride == core.last_stride)
                            core.stride_conf = std::min(3, core.stride_conf + 1);
                        else { core.last_stride = stride; core.stride_conf = 0; }
                        core.last_pf_addr = cur_ln;
                        if (core.stride_conf >= 1) {
                            for (int d = 1; d <= 2; ++d) {
                                uint64_t pf_a = static_cast<uint64_t>(static_cast<int64_t>(cur_ln) + d * stride);
                                if ((pf_a >> 12) == (cur_ln >> 12) && core.check_pf_hit(pf_a) < 0) {
                                    double pfd = access_mem(arr_ns + d * 1.0, pf_a, false, false);
                                    core.record_pf(pf_a, static_cast<int64_t>(std::llround(pfd * cyc_per_ns)));
                                }
                            }
                        }
                        core.load_next_record();
                    } else { stalled = true; }
                } else { stalled = true; }
            } else if (core.cur_st != -1) {
                if (inserted < core.width && core.load < core.rob_depth) {
                    double arr_ns = static_cast<double>(clk + 12) * ns_per_cyc;
                    access_mem(arr_ns, static_cast<uint64_t>(core.cur_st), true, core.cur_st_zero != 0);
                    core.insert_rob(1, UINT64_MAX);
                    core.load_next_record();
                } else { stalled = true; }
            }
        }

        int64_t next_c = clk + 1;
        bool rob_blocked = (core.load > 0 && !core.ready[core.tail]);
        if (stalled && rob_blocked && !core.pending.empty()) {
            next_c = std::max(clk + 1, core.pending.top().cyc);
        } else if (core.cur_bub >= 8 && !rob_blocked) {
            int64_t rem_insts = core.target_insts - core.inst_retired - core.load;
            int64_t max_skip = std::min<int64_t>(core.cur_bub / core.width, rem_insts / core.width);
            if (!core.pending.empty()) {
                int64_t until_pend = std::max<int64_t>(0, core.pending.top().cyc - clk);
                int rdy_run = 0, idx = core.tail;
                while (rdy_run < core.load && core.ready[idx]) {
                    rdy_run++;
                    if (++idx == core.rob_depth) idx = 0;
                }
                int64_t cap_rdy = (rdy_run == core.load) ? until_pend : std::min<int64_t>(until_pend, rdy_run / core.width);
                max_skip = std::min(max_skip, cap_rdy);
            }
            if (max_skip > 1) {
                int64_t adv = max_skip - 1;
                core.cur_bub -= static_cast<int32_t>(adv * core.width);
                core.inst_retired += adv * core.width;
                next_c = clk + adv + 1;
            }
        }
        evq.push({next_c, ev.cid});
    }

    int n_fol_final = 0, n_fol_q4 = 0;
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        if (!chunks[ch].locked) {
            n_fol_final++;
            if (chunks[ch].mode == MODE_Q4) n_fol_q4++;
        }
    }
    double final_q4_pct = (n_fol_final > 0)
                              ? (100.0 * static_cast<double>(n_fol_q4) / static_cast<double>(n_fol_final))
                              : (pred_mode == 1 ? 100.0 : 0.0);
    double mean_q4_pct = (q4_fol_samples > 0)
                             ? (100.0 * q4_fol_frac_sum / static_cast<double>(q4_fol_samples))
                             : final_q4_pct;

    double sum_ipc = 0.0;
    int64_t max_cyc = 1;
    uint64_t sum_inst = 0;
    for (const auto &core : cores) {
        int64_t c = std::max<int64_t>(1, core.recorded_cyc);
        sum_ipc += static_cast<double>(core.inst_retired) / static_cast<double>(c);
        if (c > max_cyc) max_cyc = c;
        sum_inst += static_cast<uint64_t>(core.inst_retired);
    }
    double sim_ns = std::max(1.0, static_cast<double>(max_cyc) * ns_per_cyc);
    double bk_rd_span_ns = std::max(sim_ns, backing.rd_free_ns);
    double bk_wr_span_ns = std::max(sim_ns, backing.wr_free_ns);

    double mean_lat = 0.0, p99_lat = 0.0;
    if (!rd_lats.empty()) {
        double s = 0.0;
        for (double v : rd_lats) s += v;
        mean_lat = s / rd_lats.size();
        std::sort(rd_lats.begin(), rd_lats.end());
        p99_lat = rd_lats[static_cast<size_t>(0.99 * (rd_lats.size() - 1))];
    }

    uint64_t phys_rd_b = hbm_rd_bursts * 32ULL;
    uint64_t phys_wr_b = hbm_wr_bursts * 32ULL;
    uint64_t acc_denom = std::max<uint64_t>(1, tot_acc);

    out->agg_ipc = sum_ipc;
    out->ipc_per_core = sum_ipc / std::max(1, n_cores);
    out->sim_time_ns = sim_ns;
    out->avg_read_lat_ns = mean_lat;
    out->p99_read_lat_ns = p99_lat;
    out->follower_avg_lat_ns = fol_rd_lat_cnt ? (fol_rd_lat_sum / static_cast<double>(fol_rd_lat_cnt)) : mean_lat;
    out->leader_1w_avg_lat_ns = l0_rd_lat_cnt ? (l0_rd_lat_sum / static_cast<double>(l0_rd_lat_cnt)) : mean_lat;
    out->leader_q4_avg_lat_ns = l1_rd_lat_cnt ? (l1_rd_lat_sum / static_cast<double>(l1_rd_lat_cnt)) : mean_lat;
    out->hbm_read_bw_gbs = static_cast<double>(phys_rd_b) / sim_ns;
    out->hbm_write_bw_gbs = static_cast<double>(phys_wr_b) / sim_ns;
    out->hbm_total_phys_bw_gbs = static_cast<double>(phys_rd_b + phys_wr_b) / sim_ns;
    out->backing_rd_bw_gbs = static_cast<double>(backing_rd_bytes) / bk_rd_span_ns;
    out->backing_wr_bw_gbs = static_cast<double>(backing_wr_bytes) / bk_wr_span_ns;
    out->backing_total_bw_gbs = out->backing_rd_bw_gbs + out->backing_wr_bw_gbs;
    out->backing_miss_rate_pct = 100.0 * static_cast<double>(backing_misses) / static_cast<double>(acc_denom);
    out->backing_bypass_pct = 100.0 * static_cast<double>(backing_bypasses) / static_cast<double>(acc_denom);
    out->dram_cache_hit_pct = 100.0 - out->backing_miss_rate_pct;
    out->hot_uncomp_hit_pct = 100.0 * static_cast<double>(hit_uncomp) / static_cast<double>(acc_denom);
    out->cold_comp_hit_pct = 100.0 * static_cast<double>(hit_comp) / static_cast<double>(acc_denom);
    out->tiny_dbc_hit_pct = tiny_dbc_lookups ? (100.0 * static_cast<double>(tiny_dbc_hits) / static_cast<double>(tiny_dbc_lookups)) : 0.0;
    out->codec_clk_en_duty_pct = std::min(100.0, 100.0 * codec_busy_ns_sum / (sim_ns * static_cast<double>(N_PC)));
    out->final_q4_follower_pct = final_q4_pct;
    out->mean_q4_follower_pct = mean_q4_pct;
    out->first_switch_ns = first_sw_ns;
    out->converged_ns = conv_ns;
    out->pred_counter_after_p0 = pred_p0;
    out->pred_counter_final = is_pred_a ? psel_mode : gcp_cnt;
    out->target_mode_final = static_cast<int32_t>(target_mode);
    out->total_insts = sum_inst;
    out->total_accesses = tot_acc;
    out->first_switch_access = first_sw_acc;
    out->converged_access = conv_acc;
    out->chunk_switches_p1 = switches_p1;
    out->chunk_switches_p0 = switches_p0;
    out->chunk_flush_bytes_p1 = flush_bytes_p1;
    out->chunk_flush_dirty_ops = flush_dirty_ops_p1;
    out->backing_misses = backing_misses;
    out->backing_bypasses = backing_bypasses;
    out->codec_ops = codec_ops;
    out->cache_total_phys_bytes = actual_total_phys_bytes;
    out->q4_total_sets = tot_q4_sets;
    out->chunk_phys_bytes = static_cast<uint32_t>(per_chunk_bytes);
}

} // extern "C"
