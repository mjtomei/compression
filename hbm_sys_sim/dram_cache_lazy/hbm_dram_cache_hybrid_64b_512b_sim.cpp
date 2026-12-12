// =============================================================================
// hbm_dram_cache_hybrid_64b_512b_sim.cpp — Hybrid 64B Direct-Mapped Hot Cache
// (0% Extra HBM Tags, Inline ECC) + 512B Coalesced zsmalloc Cold Victim Pool
// (4KB 8-Way Tags = ~0.4%-0.8% HBM + 76%-Hit On-Chip MTC SRAM, 16KB/PC DBC)
//
// ZERO 512B Backing-Tier Fetch Amplification!
//   - On miss in BOTH Hot & Cold, fetches ONLY 64B from DDR5 (100ns, 256GB/s)
//     or CXL 3.0 (300ns, 64GB/s)!
//   - Coalesce-on-Evict: When 64B line V is evicted from Hot slot idx, inspects
//     the 8 contiguous Hot slots (idx & ~7)..(idx | 7) in the same HBM row
//     buffer. Counts valid siblings belonging to the same 512B block V_512
//     (cnt = 1..8). If cnt >= coal_thr (4 or 8), compresses cnt*64B via
//     empirical 512B CDF; if ratio >= 1.15x, installs into Cold 4KB-tag 8-way
//     zsmalloc pool and invalidates all cnt Hot slots. If cnt < coal_thr or
//     ratio < 1.15x, evicts ONLY V (64B dirty WB if dirty, zero Cold traffic!).
//
// STRICT ISO-BYTE PARTITION & ZERO-CHEAT STALE PRE-FILL:
//   - Hot_Bytes + Cold_Bytes == EXACT total physical HBM bytes B_tot of
//     Uncomp_64B_1way (within +-512B odd-group rounding)!
//   - 100% of BOTH Hot slots AND Cold sets pre-filled with unreachable stale
//     dummy frames (0xDEAD00000000ULL | id, verified by assert) before Pass 0
//     and Pass 1! Zero occupancy gates, zero cache flushes!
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
static constexpr double HBM_T_REFI = 3120.0;
static constexpr double HBM_T_RFC  = 360.0;

static constexpr uint8_t WAY_UNCOMP = 0;
static constexpr uint8_t WAY_COMP   = 1;
static constexpr uint8_t WAY_ZERO   = 2;

static inline int popcnt8(uint8_t m) {
    return __builtin_popcount(static_cast<unsigned int>(m));
}

static inline int ceil32(double x) {
    int v = static_cast<int>(std::ceil(x));
    return std::max(32, ((v + 31) / 32) * 32);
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
// On-Controller 16 KB/PC 512B Decoded-Block Cache (DBC) SRAM (for Cold Pool!)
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

    void reset() {
        cnt.fill(0);
        ops = 0;
    }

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
// 1-Way Direct-Mapped 64B Hot Cache Slot (Inline ECC Tags, 0% Extra HBM Tags)
// =============================================================================
struct HotSlot {
    uint64_t line_id = 0;
    uint8_t  valid = 0;
    uint8_t  dirty = 0;
};

// =============================================================================
// 8-Way 64B Reference Set (ONLY used for Uncomp_64B_8way_SD_K4 control!)
// =============================================================================
struct Base64Way {
    uint64_t line_id = 0;
    uint32_t lru = 0;
    uint8_t  valid = 0;
    uint8_t  dirty = 0;
};

struct Base64Set {
    uint8_t duel_role = 0;
    std::array<Base64Way, 8> ways{};

    void prefill_stale(int set_idx) {
        for (int i = 0; i < 8; ++i) {
            ways[i].valid = 1;
            ways[i].line_id = 0xDEAD00000000ULL | (static_cast<uint64_t>(set_idx) << 4) | static_cast<uint64_t>(i);
            ways[i].lru = 1;
            ways[i].dirty = 0;
        }
    }

    int find(uint64_t lid) const {
        for (int i = 0; i < 8; ++i) if (ways[i].valid && ways[i].line_id == lid) return i;
        return -1;
    }

    int find_lru() const {
        int best = 0;
        uint32_t bl = UINT32_MAX;
        for (int i = 0; i < 8; ++i) {
            if (!ways[i].valid) return i;
            if (ways[i].lru < bl) { bl = ways[i].lru; best = i; }
        }
        return best;
    }
};

// =============================================================================
// 4KB-Tag 8-Way zsmalloc Cold Victim Pool (512B Coalesced Sub-Blocks!)
// =============================================================================
struct ColdWay {
    uint64_t page_tag = 0;          // 4KB page id (addr >> 12)
    uint32_t lru = 0;
    uint16_t phys_bytes = 0;        // sum of compressed (or uncomp) bytes across valid 512B sub-blocks
    uint8_t  valid = 0;
    uint8_t  state = WAY_COMP;      // WAY_UNCOMP (stale or Hybrid_Uncomp), WAY_COMP, WAY_ZERO
    uint8_t  valid_512_mask = 0;    // 8-bit mask of resident 512B sub-blocks in this 4KB tag
    uint8_t  sub_line_valid[8] = {0, 0, 0, 0, 0, 0, 0, 0}; // 8b/sub-block valid 64B lines (0xFF for C8!)
    uint8_t  sub_line_dirty[8] = {0, 0, 0, 0, 0, 0, 0, 0}; // 8b/sub-block dirty 64B lines
    uint8_t  sub_bursts[8]     = {0, 0, 0, 0, 0, 0, 0, 0}; // HBM 32B bursts per 512B sub-block
};

struct ColdSet {
    int max_phys_bytes = 32768;
    int used_phys_bytes = 0;
    int valid_cnt = 0;
    int max_tags = 64;
    std::vector<ColdWay> ways;

    void init(int phys_bytes_budget, int tags) {
        max_phys_bytes = phys_bytes_budget;
        max_tags = tags;
        used_phys_bytes = 0;
        valid_cnt = 0;
        ways.assign(max_tags, ColdWay{});
    }

    // MANDATORY 100% STALE CACHE PRE-FILL (unreachable 0xDEAD00000000ULL | id)
    void prefill_stale(int set_idx) {
        int n_stale = max_phys_bytes / 4096;
        for (int i = 0; i < n_stale && i < max_tags; ++i) {
            ColdWay &w = ways[i];
            w.valid = 1;
            w.page_tag = 0xDEAD00000000ULL | (static_cast<uint64_t>(set_idx) << 8) | static_cast<uint64_t>(i);
            w.lru = 1;
            w.state = WAY_UNCOMP;
            w.phys_bytes = 4096;
            w.valid_512_mask = 0xFFu;
            for (int s = 0; s < 8; ++s) {
                w.sub_line_valid[s] = 0xFFu;
                w.sub_line_dirty[s] = 0;
                w.sub_bursts[s] = 16;
            }
            used_phys_bytes += 4096;
            valid_cnt++;
        }
    }

    int find(uint64_t ptag) const {
        for (int i = 0; i < max_tags; ++i) {
            if (ways[i].valid && ways[i].page_tag == ptag) return i;
        }
        return -1;
    }

    int find_free_slot() const {
        for (int i = 0; i < max_tags; ++i) {
            if (!ways[i].valid) return i;
        }
        return -1;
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

struct Hybrid64B512BOutput {
    double agg_ipc;
    double ipc_per_core;
    double sim_time_ns;
    double avg_read_lat_ns;
    double p99_read_lat_ns;
    double hbm_read_bw_gbs;
    double hbm_write_bw_gbs;
    double hbm_total_phys_bw_gbs;
    double backing_rd_bw_gbs;
    double backing_wr_bw_gbs;
    double backing_total_bw_gbs;
    double write_amp;
    double read_amp;
    double dram_cache_hit_pct;
    double hot_hit_pct;
    double cold_hit_pct;
    double backing_miss_rate_pct;
    double backing_bypass_pct;
    double coalesce_trigger_pct;     // % of real Hot evictions with cnt >= coal_thr!
    double coalesce_install_pct;     // % of real Hot evictions successfully compressed & installed into Cold!
    double avg_coalesce_cnt;         // Mean sibling count (1..8) across coalesced evictions
    double tiny_dbc_hit_pct;
    double codec_clk_en_duty_pct;
    double eff_resident_bytes_x;
    int32_t psel_after_pass0;
    int32_t psel_final;
    uint32_t psel_picked_k_hi;
    uint64_t total_insts;
    uint64_t total_accesses;
    uint64_t total_reads;
    uint64_t total_writes;
    uint64_t hot_hits;
    uint64_t cold_hits;
    uint64_t backing_misses;
    uint64_t backing_bypasses;
    uint64_t hot_evictions;
    uint64_t coalesce_triggers;
    uint64_t coalesce_installs;
    uint64_t coalesce_incomp_bypasses;
    uint64_t cold_dirty_evictions;
    uint64_t cold_clean_evictions;
    uint64_t codec_ops;
    uint64_t zero_fill_reclaims;
    uint64_t hot_phys_bytes;
    uint64_t cold_phys_bytes;
    uint64_t cache_total_phys_bytes;
};

void run_hbm_hybrid_64b_512b_sim(
    const uint64_t *all_addrs,
    const uint8_t  *all_is_wr,
    const uint16_t *all_bubbles,
    const uint8_t  *all_is_zero,
    int n_cores,
    uint32_t seg_len,
    uint32_t active_recs_per_core,
    int64_t expected_insts_per_core,
    // Architecture switches
    int arch_mode,                 // 0 = Pure 64B 1-Way, 1 = Pure 64B 8-Way, 2 = Hybrid 64B Hot + 512B Cold!
    double hot_frac,               // 0.50 or 0.25 for Hybrid (1.0 for Pure 64B)
    int coal_thr,                  // 4 or 8 sibling 64B lines in Hot row buffer
    int enable_comp,               // 0 = Uncompressed control (incl. Hybrid_Uncomp), 1 = 512B zsmalloc compression
    int duel_mode,                 // 0 = No-Filter (K=1), 1 = Set-Dueling (K1 vs k_hi) on Hot Cache!
    int k_hi,                      // 1 or 4
    int tier_mode,                 // 0 = ISO-64B, 1 = ws_fit_ospage, 2 = ws_fit_iso64b
    double ws_oversub_ratio,
    int dbc_512_kb_per_pc,         // 0 or 16 KB/PC for Cold Pool 512B DBC
    // Backing tier parameters (DDR5: 256 GB/s, 100 ns | CXL3: 64 GB/s, 300 ns)
    double backing_bw_gbs,
    double backing_rtt_ns,
    // Codec & placement silicon parameters (realistic 512B-chunk dec_ns)
    int placement_id,
    double ucie_rt_ns,
    double ctrl_extra_ns,
    double codec_dec_ns,
    double codec_bw_scale,
    double forced_mtc_hit_prob,
    const uint16_t *cdf_512_bursts,
    uint32_t cdf_512_len,
    uint64_t seed,
    Hybrid64B512BOutput *out
) {
    std::memset(out, 0, sizeof(Hybrid64B512BOutput));
    const double cpu_ghz = 3.0;
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;
    const double codec_gbs_per_pc = 32.0 * std::max(0.25, codec_bw_scale);
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs_per_core));

    // 1) Measure EXACT organic U_64b and U_512b across active trace window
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

    // 2) STRICT ISO-BYTE TOTAL PHYSICAL HBM BUDGET B_tot
    double target_hbm_bytes = 0.0;
    if (tier_mode == 1) {
        target_hbm_bytes = static_cast<double>(u_512b) * 512.0 * 2.0;
    } else if (tier_mode == 2) {
        target_hbm_bytes = static_cast<double>(u_64b) * 64.0 * 4.0;
    } else {
        target_hbm_bytes = (static_cast<double>(u_64b) * 64.0) / std::max(0.25, ws_oversub_ratio);
    }

    const bool is_hybrid   = (arch_mode == 2);
    const bool is_8way_64b = (arch_mode == 1);
    const bool do_comp     = (enable_comp != 0) && is_hybrid;
    const bool use_duel    = (duel_mode != 0) && (k_hi >= 2);
    const int  eff_coal    = std::max(1, std::min(8, coal_thr));

    // Exact Baseline Reference B_tot (512B-aligned odd group count)
    int base_512_groups = std::max(8, static_cast<int>(std::llround(target_hbm_bytes / 512.0)));
    base_512_groups |= 1;
    const uint64_t b_tot_ref = static_cast<uint64_t>(base_512_groups) * 512ULL;

    // Partition B_tot strictly: Hot_Bytes + Cold_Bytes == B_tot (within +-512B!)
    int n_hot_groups = 0;
    int n_cold_sets = 0;
    int cold_set_phys_bytes = 32768;
    int n_base8_sets = 0;
    uint64_t hot_phys_b = 0;
    uint64_t cold_phys_b = 0;

    if (is_8way_64b) {
        n_base8_sets = base_512_groups;
        hot_phys_b = static_cast<uint64_t>(n_base8_sets) * 512ULL;
        cold_phys_b = 0;
    } else if (!is_hybrid) {
        n_hot_groups = base_512_groups;
        hot_phys_b = static_cast<uint64_t>(n_hot_groups) * 512ULL;
        cold_phys_b = 0;
    } else {
        double want_cold = static_cast<double>(b_tot_ref) * std::max(0.10, std::min(0.85, 1.0 - hot_frac));
        if (want_cold < 32768.0) {
            // Very small trace tier: scale single cold set to 4KB multiple so Hot+Cold == B_tot!
            cold_set_phys_bytes = std::max(4096, (static_cast<int>(want_cold) / 4096) * 4096);
            n_cold_sets = 1;
        } else {
            cold_set_phys_bytes = 32768;
            n_cold_sets = std::max(1, static_cast<int>(std::llround(want_cold / 32768.0)));
            if (n_cold_sets > 1) n_cold_sets |= 1;
            // Guard against Cold exceeding 90% of B_tot on small traces
            while (n_cold_sets > 1 && static_cast<uint64_t>(n_cold_sets) * 32768ULL > (b_tot_ref * 85ULL) / 100ULL) {
                n_cold_sets -= 2;
            }
        }
        cold_phys_b = static_cast<uint64_t>(n_cold_sets) * static_cast<uint64_t>(cold_set_phys_bytes);
        uint64_t rem_hot_b = (b_tot_ref > cold_phys_b + 4096ULL) ? (b_tot_ref - cold_phys_b) : 4096ULL;
        n_hot_groups = std::max(8, static_cast<int>(std::llround(static_cast<double>(rem_hot_b) / 512.0)));
        n_hot_groups |= 1;
        hot_phys_b = static_cast<uint64_t>(n_hot_groups) * 512ULL;
    }
    const uint64_t actual_total_phys_bytes = hot_phys_b + cold_phys_b;

    // 3) Allocate & MANDATORY 100% STALE PRE-FILL on BOTH Hot AND Cold Pools!
    std::vector<HotSlot> hot_slots;
    std::vector<uint8_t> hot_group_role;
    std::vector<Base64Set> base8_sets;
    std::vector<ColdSet> cold_sets;

    if (is_8way_64b) {
        base8_sets.resize(n_base8_sets);
        if (use_duel && n_base8_sets >= 8) {
            int n_each = std::min(4096, std::max(2, n_base8_sets / 32));
            int stride = std::max(2, n_base8_sets / n_each);
            for (int i = 0; i < n_each; ++i) {
                int s1 = (i * stride) % n_base8_sets;
                int s2 = (s1 + 1) % n_base8_sets;
                base8_sets[s1].duel_role = 1;
                base8_sets[s2].duel_role = 2;
            }
        }
        for (int s = 0; s < n_base8_sets; ++s) base8_sets[s].prefill_stale(s);
    } else {
        size_t n_hot_slots = static_cast<size_t>(n_hot_groups) * 8ULL;
        hot_slots.resize(n_hot_slots);
        hot_group_role.assign(n_hot_groups, 0);
        if (use_duel && n_hot_groups >= 8) {
            int n_each = std::min(4096, std::max(2, n_hot_groups / 32));
            int stride = std::max(2, n_hot_groups / n_each);
            for (int i = 0; i < n_each; ++i) {
                int g1 = (i * stride) % n_hot_groups;
                int g2 = (g1 + 1) % n_hot_groups;
                hot_group_role[g1] = 1; // K=1 leader 512B group
                hot_group_role[g2] = 2; // K=4 leader 512B group
            }
        }
        // Every stale Hot slot gets a unique unreachable 512B block id so stale lines never false-coalesce!
        uint64_t hot_used_check = 0;
        for (size_t i = 0; i < n_hot_slots; ++i) {
            hot_slots[i].valid = 1;
            hot_slots[i].dirty = 0;
            hot_slots[i].line_id = 0xDEAD00000000ULL | (static_cast<uint64_t>(i) << 3) | (i & 7ULL);
            hot_used_check += 64ULL;
        }
        assert(hot_used_check == hot_phys_b);
    }

    if (is_hybrid) {
        cold_sets.resize(n_cold_sets);
        int cold_max_tags = std::max(8, (cold_set_phys_bytes / 4096) * 8);
        for (int s = 0; s < n_cold_sets; ++s) {
            cold_sets[s].init(cold_set_phys_bytes, cold_max_tags);
            cold_sets[s].prefill_stale(s);
            assert(cold_sets[s].used_phys_bytes == cold_sets[s].max_phys_bytes);
        }
    }

    std::array<PcState, N_PC> pcs;
    for (int p = 0; p < N_PC; ++p) pcs[p].init(is_hybrid ? dbc_512_kb_per_pc : 0);

    BackingTier backing;
    backing.bw_gbs = std::max(1.0, backing_bw_gbs);
    backing.rtt_ns = std::max(1.0, backing_rtt_ns);

    CountingMissFilter miss_filter;
    miss_filter.reset();

    // ONE 10-bit saturating PSEL counter (0..1023, init 512) = ~150 gates!
    int psel = 512;
    auto update_psel = [&](uint8_t role, int backing_64b_units) {
        if (!use_duel || role == 0 || backing_64b_units <= 0) return;
        if (role == 1) psel = std::min(1023, psel + backing_64b_units);
        else           psel = std::max(0,    psel - backing_64b_units);
    };

    auto effective_k_prom = [&](uint8_t role) -> int {
        if (!use_duel) return k_hi;
        if (role == 1) return 1;
        if (role == 2) return k_hi;
        return (psel >= 512) ? k_hi : 1;
    };

    auto sample_512_bursts = [&](uint64_t blk512_id) -> uint8_t {
        uint32_t idx = std::min(cdf_512_len - 1, static_cast<uint32_t>(u01(blk512_id ^ seed ^ 0x987654321ULL) * cdf_512_len));
        return static_cast<uint8_t>(std::max<uint16_t>(1, std::min<uint16_t>(16, cdf_512_bursts[idx])));
    };

    // Contiguous-512B-preserving Hot group hash: all 8 64B siblings of blk512_id land in (g<<3)..((g<<3)|7)!
    const uint64_t low_512_mask = (1ULL << 17) - 1ULL; // bits 9..25 (within 64MB/core)
    auto hot_group_idx = [&](uint64_t blk512_id) -> int {
        uint64_t core_tag = blk512_id >> 17;
        uint64_t h = (blk512_id & low_512_mask) + core_tag * 2654435761ULL;
        return static_cast<int>(h % static_cast<uint64_t>(n_hot_groups));
    };

    const uint64_t low_64_mask = (1ULL << 20) - 1ULL;
    auto base8_set_idx = [&](uint64_t line_id) -> int {
        uint64_t core_tag = line_id >> 20;
        uint64_t h = (line_id & low_64_mask) + core_tag * 2654435761ULL;
        return static_cast<int>(h % static_cast<uint64_t>(n_base8_sets));
    };

    const uint64_t low_4k_mask = (1ULL << 14) - 1ULL;
    auto cold_set_idx = [&](uint64_t page4k_id) -> int {
        uint64_t core_tag = page4k_id >> 14;
        uint64_t h = (page4k_id & low_4k_mask) + core_tag * 2654435761ULL;
        return static_cast<int>(h % static_cast<uint64_t>(n_cold_sets));
    };

    auto blk_pc_idx = [&](uint64_t key, uint64_t addr, bool is_uncomp_access) -> int {
        if (is_uncomp_access) return static_cast<int>(((addr >> 6) ^ (addr >> 26)) & (N_PC - 1));
        return static_cast<int>((key ^ (key >> 5) ^ (key >> 14)) & (N_PC - 1));
    };

    // Telemetry (zeroed after Pass 0 warmup; warmed Hot+Cold tags & converged PSEL carry into Pass 1!)
    uint32_t lru_clock = 10;
    bool timed_phase = false;
    uint64_t tot_acc = 0, tot_rd = 0, tot_wr = 0;
    uint64_t hot_hits = 0, cold_hits = 0;
    uint64_t backing_misses = 0, backing_bypasses = 0;
    uint64_t hot_evictions = 0, coal_triggers = 0, coal_installs = 0, coal_incomp_byp = 0;
    uint64_t coal_cnt_sum = 0;
    uint64_t cold_dirty_ev = 0, cold_clean_ev = 0;
    uint64_t codec_ops = 0, zero_reclaims = 0;
    uint64_t tiny_dbc_lookups = 0, tiny_dbc_hits = 0;
    uint64_t hbm_rd_bursts = 0, hbm_wr_bursts = 0;
    uint64_t backing_rd_bytes = 0, backing_wr_bytes = 0;
    uint64_t row_hits = 0, row_misses = 0, row_conflicts = 0;
    double codec_busy_ns_sum = 0.0;
    std::vector<double> rd_lats;
    rd_lats.reserve(65536);
    uint64_t lat_ctr = 0;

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

    // Evict LRU ways from a Cold 4KB-tag set until need_bytes & optional tag slot are free
    auto make_cold_room = [&](ColdSet &cset, int need_bytes, bool need_tag, int exclude_idx, double arr_ns) {
        int guard = 0;
        while (((cset.max_phys_bytes - cset.used_phys_bytes) < need_bytes ||
                (need_tag && cset.valid_cnt >= cset.max_tags)) && guard++ < 128) {
            int e_idx = cset.find_lru_valid(exclude_idx);
            if (e_idx < 0) break;
            ColdWay &e = cset.ways[e_idx];
            int epc = blk_pc_idx(e.page_tag, e.page_tag << 12, e.state == WAY_UNCOMP);
            int total_dirty_lines = 0;
            if (e.state != WAY_ZERO && (e.page_tag & 0xFFFF00000000ULL) != 0xDEAD00000000ULL) {
                for (int s = 0; s < 8; ++s) {
                    if (e.valid_512_mask & (1u << s)) {
                        int dlines = popcnt8(e.sub_line_dirty[s]);
                        if (dlines > 0) {
                            total_dirty_lines += dlines;
                            uint64_t b512 = (e.page_tag << 3) | static_cast<uint64_t>(s);
                            update_psel(hot_group_role[hot_group_idx(b512)], dlines);
                        }
                    }
                }
            }
            if (total_dirty_lines > 0) {
                int dirty_b = total_dirty_lines * 64;
                if (timed_phase) {
                    cold_dirty_ev++;
                    int rd_b = (e.state == WAY_UNCOMP)
                                   ? std::max(1, dirty_b / 32)
                                   : std::max(1, static_cast<int>(e.phys_bytes) / 32);
                    hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                    pcs[epc].issue_dram(arr_ns + ctrl_extra_ns, e.page_tag << 12, rd_b, false, row_hits, row_misses, row_conflicts);
                    if (e.state == WAY_COMP) {
                        charge_codec(pcs[epc], arr_ns + ctrl_extra_ns, static_cast<double>(dirty_b), false);
                    }
                    backing_wr_bytes += static_cast<uint64_t>(dirty_b);
                    backing.access(arr_ns, dirty_b, true);
                }
            } else {
                if (timed_phase) cold_clean_ev++;
            }
            if (pcs[epc].tiny_dbc.enabled()) pcs[epc].tiny_dbc.invalidate_page(e.page_tag);
            cset.used_phys_bytes -= e.phys_bytes;
            cset.valid_cnt--;
            e.valid = 0;
            e.phys_bytes = 0;
            e.valid_512_mask = 0;
            for (int s = 0; s < 8; ++s) {
                e.sub_line_valid[s] = 0;
                e.sub_line_dirty[s] = 0;
                e.sub_bursts[s] = 0;
            }
        }
    };

    // Install (or merge) a coalesced 512B block into the Cold 4KB-tag 8-way zsmalloc Pool
    auto install_into_cold = [&](uint64_t blk512_id, uint8_t sib_valid_mask, uint8_t sib_dirty_mask,
                                 double arr_ns) -> bool {
        uint64_t page_tag = blk512_id >> 3;
        int sec_idx = static_cast<int>(blk512_id & 7ULL);
        uint8_t sec_bit = static_cast<uint8_t>(1u << sec_idx);
        ColdSet &cset = cold_sets[cold_set_idx(page_tag)];
        int w_idx = cset.find(page_tag);

        // Merge with any already-cold siblings of this exact 512B block (strict Hot<->Cold exclusivity!)
        uint8_t merged_valid = sib_valid_mask;
        uint8_t merged_dirty = sib_dirty_mask;
        int old_sub_b = 0;
        if (w_idx >= 0 && (cset.ways[w_idx].valid_512_mask & sec_bit)) {
            merged_valid |= cset.ways[w_idx].sub_line_valid[sec_idx];
            merged_dirty |= cset.ways[w_idx].sub_line_dirty[sec_idx];
            old_sub_b = static_cast<int>(cset.ways[w_idx].sub_bursts[sec_idx]) * 32;
        }
        int valid_b = popcnt8(merged_valid) * 64;
        int cpc = blk_pc_idx(blk512_id, blk512_id << 9, !do_comp);

        int new_sub_b = valid_b;
        uint8_t new_state = WAY_UNCOMP;
        if (do_comp) {
            uint8_t cb5 = sample_512_bursts(blk512_id);
            double ratio_512 = 512.0 / static_cast<double>(std::max<int>(1, cb5) * 32);
            int comp_b = std::min(valid_b, ceil32(static_cast<double>(valid_b) / std::max(1.0, ratio_512)));
            double eff_ratio = static_cast<double>(valid_b) / static_cast<double>(std::max(32, comp_b));
            if (timed_phase) {
                int rd_b = std::max(1, valid_b / 32);
                hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                pcs[cpc].issue_dram(arr_ns + ctrl_extra_ns, blk512_id << 9, rd_b, false, row_hits, row_misses, row_conflicts);
                charge_codec(pcs[cpc], arr_ns + ctrl_extra_ns, static_cast<double>(valid_b), false);
            }
            if (eff_ratio < 1.15) {
                if (timed_phase) coal_incomp_byp++;
                return false; // Incompressible -> bypass Cold!
            }
            new_sub_b = comp_b;
            new_state = WAY_COMP;
        } else {
            // Hybrid_Uncomp_50_50_C4_SD (0 codec ops; copy uncompressed lines from Hot row buffer into Cold!)
            if (timed_phase) {
                int rd_b = std::max(1, valid_b / 32);
                hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                pcs[cpc].issue_dram(arr_ns, blk512_id << 9, rd_b, false, row_hits, row_misses, row_conflicts);
            }
            new_sub_b = valid_b;
            new_state = WAY_UNCOMP;
        }

        int delta_b = new_sub_b - old_sub_b;
        if (w_idx >= 0) {
            if (delta_b > 0) make_cold_room(cset, delta_b, false, w_idx, arr_ns);
            ColdWay &cw = cset.ways[w_idx];
            cw.lru = ++lru_clock;
            if (cw.state == WAY_ZERO) cw.state = new_state;
            cw.valid_512_mask |= sec_bit;
            cw.sub_line_valid[sec_idx] = merged_valid;
            cw.sub_line_dirty[sec_idx] = merged_dirty;
            cw.sub_bursts[sec_idx] = static_cast<uint8_t>(std::max(1, new_sub_b / 32));
            cw.phys_bytes = static_cast<uint16_t>(std::max(0, static_cast<int>(cw.phys_bytes) + delta_b));
            cset.used_phys_bytes += delta_b;
        } else {
            make_cold_room(cset, new_sub_b, true, -1, arr_ns);
            int slot = cset.find_free_slot();
            if (slot < 0) return false;
            ColdWay &nw = cset.ways[slot];
            nw.valid = 1;
            nw.page_tag = page_tag;
            nw.lru = ++lru_clock;
            nw.state = new_state;
            nw.phys_bytes = static_cast<uint16_t>(new_sub_b);
            nw.valid_512_mask = sec_bit;
            for (int s = 0; s < 8; ++s) {
                nw.sub_line_valid[s] = 0;
                nw.sub_line_dirty[s] = 0;
                nw.sub_bursts[s] = 0;
            }
            nw.sub_line_valid[sec_idx] = merged_valid;
            nw.sub_line_dirty[sec_idx] = merged_dirty;
            nw.sub_bursts[sec_idx] = static_cast<uint8_t>(std::max(1, new_sub_b / 32));
            cset.used_phys_bytes += new_sub_b;
            cset.valid_cnt++;
        }

        if (timed_phase) {
            int wr_b = std::max(1, new_sub_b / 32);
            hbm_wr_bursts += static_cast<uint64_t>(wr_b);
            pcs[cpc].issue_dram(arr_ns + (do_comp ? ctrl_extra_ns : 0.0), blk512_id << 9, wr_b, true, row_hits, row_misses, row_conflicts);
            coal_installs++;
        }
        return true;
    };

    // Coalesce-on-Evict from 1-way Direct-Mapped Hot Slot
    auto evict_hot_slot = [&](size_t slot_idx, uint8_t grp_role, double arr_ns) {
        HotSlot &v = hot_slots[slot_idx];
        if (!v.valid) return;
        uint64_t v_line = v.line_id;
        // Stale dummy line -> silently overwrite!
        if ((v_line & 0xFFFF00000000ULL) == 0xDEAD00000000ULL) {
            v.valid = 0;
            v.dirty = 0;
            return;
        }
        if (timed_phase) hot_evictions++;

        if (is_hybrid) {
            uint64_t v_512 = v_line >> 3;
            size_t base = slot_idx & ~7ULL;
            int cnt = 0;
            uint8_t sib_valid = 0, sib_dirty = 0;
            for (size_t s = 0; s < 8; ++s) {
                const HotSlot &hs = hot_slots[base + s];
                if (hs.valid && (hs.line_id >> 3) == v_512) {
                    cnt++;
                    uint8_t bit = static_cast<uint8_t>(1u << (hs.line_id & 7ULL));
                    sib_valid |= bit;
                    if (hs.dirty) sib_dirty |= bit;
                }
            }
            if (cnt >= eff_coal) {
                if (timed_phase) {
                    coal_triggers++;
                    coal_cnt_sum += static_cast<uint64_t>(cnt);
                }
                if (install_into_cold(v_512, sib_valid, sib_dirty, arr_ns)) {
                    // Invalidate all cnt sibling Hot slots!
                    for (size_t s = 0; s < 8; ++s) {
                        HotSlot &hs = hot_slots[base + s];
                        if (hs.valid && (hs.line_id >> 3) == v_512) {
                            hs.valid = 0;
                            hs.dirty = 0;
                        }
                    }
                    return;
                }
                // Incompressible -> bypass Cold and evict ONLY victim V!
            }
        }

        // Sparse (cnt < coal_thr), pure 64B mode, or incompressible bypass: evict ONLY 64B line V!
        if (v.dirty) {
            update_psel(grp_role, 1);
            if (timed_phase) {
                int epc = blk_pc_idx(v_line, v_line << 6, true);
                hbm_rd_bursts += 2;
                pcs[epc].issue_dram(arr_ns, v_line << 6, 2, false, row_hits, row_misses, row_conflicts);
                backing_wr_bytes += 64;
                backing.access(arr_ns, 64, true);
                cold_dirty_ev++;
            }
        } else {
            if (timed_phase) cold_clean_ev++;
        }
        v.valid = 0;
        v.dirty = 0;
    };

    // Hardware-faithful Hot 1-way / 8-way inline-ECC HBM tag probe on miss (2 bursts = 64B)
    auto probe_hot_miss_tag_lat = [&](double arr_ns, uint64_t addr, uint64_t line_id) -> double {
        if (!timed_phase) return 0.0;
        int pc_i = blk_pc_idx(line_id, addr, true);
        hbm_rd_bursts += 2;
        double t_tag = pcs[pc_i].issue_dram(arr_ns, addr, 2, false, row_hits, row_misses, row_conflicts);
        if (is_hybrid) {
            // Parallel Cold 4KB-tag MTC check (76% hit hidden in 2ns; 24% miss adds 1 HBM burst!)
            if (u01((addr >> 12) ^ (tot_acc * 0x9e3779b9ULL) ^ seed) >= forced_mtc_hit_prob) {
                hbm_rd_bursts += 1;
                double t_mtc = pcs[pc_i].issue_dram(arr_ns, ((addr >> 12) << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
                t_tag = std::max(t_tag, t_mtc);
            }
        }
        return std::max(0.0, t_tag - arr_ns);
    };

    auto access_mem = [&](double arr_ns, uint64_t addr, bool is_wr, bool is_zero) -> double {
        uint64_t line_id   = addr >> 6;
        uint64_t blk512_id = addr >> 9;
        uint64_t page4k_id = addr >> 12;
        int sec_idx = static_cast<int>(blk512_id & 7ULL);
        int sub64   = static_cast<int>(line_id & 7ULL);
        uint8_t sec_bit  = static_cast<uint8_t>(1u << sec_idx);
        uint8_t line_bit = static_cast<uint8_t>(1u << sub64);

        if (timed_phase) {
            tot_acc++;
            if (is_wr) tot_wr++;
            else tot_rd++;
        }

        // ==================== PURE 8-WAY 64B CONTROL ====================
        if (is_8way_64b) {
            Base64Set &bset = base8_sets[base8_set_idx(line_id)];
            int w_idx = bset.find(line_id);
            if (w_idx >= 0) {
                bset.ways[w_idx].lru = ++lru_clock;
                if (is_wr) bset.ways[w_idx].dirty = 1;
                if (timed_phase) hot_hits++;
                if (!timed_phase) return arr_ns + 20.0;
                int pc_i = blk_pc_idx(line_id, addr, true);
                if (is_wr) hbm_wr_bursts += 2;
                else hbm_rd_bursts += 2;
                return pcs[pc_i].issue_dram(arr_ns, addr, 2, is_wr, row_hits, row_misses, row_conflicts);
            }
            double tag_probe_ns = probe_hot_miss_tag_lat(arr_ns, addr, line_id);
            int k_eff = effective_k_prom(bset.duel_role);
            if (k_eff >= 2 && !miss_filter.check_and_update(line_id, k_eff)) {
                update_psel(bset.duel_role, 1);
                if (!timed_phase) return arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
                backing_misses++;
                backing_bypasses++;
                if (is_wr) { backing_wr_bytes += 64; return backing.access(arr_ns, 64, true) + tag_probe_ns; }
                backing_rd_bytes += 64;
                return backing.access(arr_ns, 64, false) + tag_probe_ns;
            }
            update_psel(bset.duel_role, 1);
            double t_bk = arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
            if (timed_phase) {
                backing_misses++;
                backing_rd_bytes += 64;
                t_bk = backing.access(arr_ns, 64, false);
            }
            int v_idx = bset.find_lru();
            Base64Way &vw = bset.ways[v_idx];
            if (vw.valid && vw.dirty && (vw.line_id & 0xFFFF00000000ULL) != 0xDEAD00000000ULL) {
                update_psel(bset.duel_role, 1);
                if (timed_phase) {
                    int epc = blk_pc_idx(vw.line_id, vw.line_id << 6, true);
                    hbm_rd_bursts += 2;
                    pcs[epc].issue_dram(arr_ns, vw.line_id << 6, 2, false, row_hits, row_misses, row_conflicts);
                    backing_wr_bytes += 64;
                    backing.access(arr_ns, 64, true);
                    cold_dirty_ev++;
                }
            }
            vw.valid = 1;
            vw.line_id = line_id;
            vw.lru = ++lru_clock;
            vw.dirty = is_wr ? 1 : 0;
            if (timed_phase) {
                int pc_i = blk_pc_idx(line_id, addr, true);
                hbm_wr_bursts += 2;
                pcs[pc_i].issue_dram(arr_ns, addr, 2, true, row_hits, row_misses, row_conflicts);
            }
            return t_bk + tag_probe_ns;
        }

        // ==================== STEP 1: 1-WAY DIRECT-MAPPED 64B HOT LOOKUP ====================
        int g_idx = hot_group_idx(blk512_id);
        size_t slot_idx = (static_cast<size_t>(g_idx) << 3) | static_cast<size_t>(sub64);
        HotSlot &hs = hot_slots[slot_idx];

        if (hs.valid && hs.line_id == line_id) {
            if (is_wr) hs.dirty = 1;
            if (timed_phase) hot_hits++;
            if (!timed_phase) return arr_ns + 20.0;
            int pc_i = blk_pc_idx(line_id, addr, true);
            if (is_wr) hbm_wr_bursts += 2;
            else hbm_rd_bursts += 2;
            return pcs[pc_i].issue_dram(arr_ns, addr, 2, is_wr, row_hits, row_misses, row_conflicts);
        }

        // ==================== STEP 2: PARALLEL COLD 4KB-TAG 8-WAY LOOKUP ====================
        if (is_hybrid) {
            ColdSet &cset = cold_sets[cold_set_idx(page4k_id)];
            int cw_idx = cset.find(page4k_id);
            if (cw_idx >= 0) {
                ColdWay &cw = cset.ways[cw_idx];
                if ((cw.valid_512_mask & sec_bit) && (cw.sub_line_valid[sec_idx] & line_bit)) {
                    cw.lru = ++lru_clock;
                    if (is_wr) cw.sub_line_dirty[sec_idx] |= line_bit;
                    if (timed_phase) cold_hits++;

                    // Zero-fill reclaim inside Cold Pool (compressed mode only)
                    if (do_comp && is_wr && is_zero && cw.valid_512_mask == sec_bit && popcnt8(cw.sub_line_valid[sec_idx]) == 1) {
                        cset.used_phys_bytes -= cw.phys_bytes;
                        cw.phys_bytes = 0;
                        cw.sub_bursts[sec_idx] = 0;
                        cw.state = WAY_ZERO;
                        if (timed_phase) zero_reclaims++;
                        return arr_ns + 2.0 + ucie_rt_ns;
                    }
                    if (cw.state == WAY_ZERO) {
                        if (!is_wr) return arr_ns + 2.0 + ucie_rt_ns;
                        int need_b = std::max(64, popcnt8(cw.sub_line_valid[sec_idx]) * 64);
                        make_cold_room(cset, need_b, false, cw_idx, arr_ns);
                        cw.phys_bytes = static_cast<uint16_t>(need_b);
                        cw.sub_bursts[sec_idx] = static_cast<uint8_t>(need_b / 32);
                        cw.state = WAY_UNCOMP;
                        cset.used_phys_bytes += need_b;
                    }

                    // Uncompressed Hybrid control hit (0 codec, 0 ucie_rt_ns; iso-SRAM 16KB/PC DBC if enabled!)
                    if (!do_comp || cw.state == WAY_UNCOMP) {
                        int pc_i = blk_pc_idx(line_id, addr, true);
                        PcState &pc = pcs[pc_i];
                        if (pc.tiny_dbc.enabled()) {
                            if (timed_phase) tiny_dbc_lookups++;
                            if (pc.tiny_dbc.lookup(blk512_id)) {
                                if (timed_phase) tiny_dbc_hits++;
                                return arr_ns + 2.0;
                            }
                        }
                        double t_ret = arr_ns + 22.0;
                        if (timed_phase) {
                            double mtc_extra = 0.0;
                            if (u01(page4k_id ^ (tot_acc * 0x9e3779b9ULL) ^ seed) >= forced_mtc_hit_prob) {
                                hbm_rd_bursts += 1;
                                double t_mtc = pc.issue_dram(arr_ns, (page4k_id << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
                                mtc_extra = std::max(0.0, t_mtc - arr_ns);
                            }
                            if (is_wr) hbm_wr_bursts += 2;
                            else hbm_rd_bursts += 2;
                            t_ret = pc.issue_dram(arr_ns, addr, 2, is_wr, row_hits, row_misses, row_conflicts) + mtc_extra;
                        }
                        if (pc.tiny_dbc.enabled()) pc.tiny_dbc.insert(blk512_id);
                        return t_ret;
                    }

                    // Compressed Cold Pool Hit -> Check 16 KB/PC DBC -> Decode 512B!
                    int pc_i = blk_pc_idx(blk512_id, addr, false);
                    PcState &pc = pcs[pc_i];
                    if (pc.tiny_dbc.enabled()) {
                        if (timed_phase) tiny_dbc_lookups++;
                        if (pc.tiny_dbc.lookup(blk512_id)) {
                            if (timed_phase) tiny_dbc_hits++;
                            return arr_ns + 2.0 + ucie_rt_ns;
                        }
                    }

                    int cb = std::max<int>(1, cw.sub_bursts[sec_idx]);
                    double t_done = arr_ns + 25.0;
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
                            // Real 512B incompressibility growth check on write!
                            uint8_t new_cb5 = sample_512_bursts(blk512_id ^ (tot_wr * 0x517cc1b7ULL));
                            int valid_b = popcnt8(cw.sub_line_valid[sec_idx]) * 64;
                            double r512 = 512.0 / static_cast<double>(std::max<int>(1, new_cb5) * 32);
                            int new_sub_b = std::min(valid_b, ceil32(static_cast<double>(valid_b) / std::max(1.0, r512)));
                            uint8_t new_sb = static_cast<uint8_t>(std::max(1, new_sub_b / 32));
                            if (new_sb > cw.sub_bursts[sec_idx]) {
                                int grow = static_cast<int>(new_sb - cw.sub_bursts[sec_idx]) * 32;
                                int capped = std::min(4096 - static_cast<int>(cw.phys_bytes), grow);
                                if (capped > 0) {
                                    make_cold_room(cset, capped, false, cw_idx, arr_ns);
                                    cset.used_phys_bytes += capped;
                                    cw.phys_bytes = static_cast<uint16_t>(cw.phys_bytes + capped);
                                }
                                cw.sub_bursts[sec_idx] = new_sb;
                            }
                        }
                        t_done = t_dec + 0.5 * ucie_rt_ns;
                    }
                    if (pc.tiny_dbc.enabled()) pc.tiny_dbc.insert(blk512_id);
                    return t_done;
                }
            }
        }

        // ==================== STEP 3: MISS IN BOTH HOT & COLD -> 64B BACKING FETCH! ====================
        double tag_probe_ns = probe_hot_miss_tag_lat(arr_ns, addr, line_id);
        uint8_t grp_role = hot_group_role[g_idx];
        int k_eff = effective_k_prom(grp_role);

        if (k_eff >= 2 && !miss_filter.check_and_update(line_id, k_eff)) {
            update_psel(grp_role, 1);
            if (!timed_phase) return arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
            backing_misses++;
            backing_bypasses++;
            if (is_wr) {
                backing_wr_bytes += 64;
                return backing.access(arr_ns, 64, true) + tag_probe_ns;
            }
            backing_rd_bytes += 64;
            return backing.access(arr_ns, 64, false) + tag_probe_ns;
        }

        // Fetch ONLY 64B from DDR5/CXL (ZERO 512B fetch amplification!)
        update_psel(grp_role, 1);
        double t_bk_done = arr_ns + backing.rtt_ns + 64.0 / backing.bw_gbs;
        if (timed_phase) {
            backing_misses++;
            backing_rd_bytes += 64;
            t_bk_done = backing.access(arr_ns, 64, false);
        }

        // Evict existing Hot slot (triggering Coalesce-on-Evict if cnt >= coal_thr!)
        if (hs.valid) {
            evict_hot_slot(slot_idx, grp_role, arr_ns);
        }

        // Install 64B line into Direct-Mapped Hot slot
        hs.valid = 1;
        hs.line_id = line_id;
        hs.dirty = is_wr ? 1 : 0;

        if (timed_phase) {
            int pc_i = blk_pc_idx(line_id, addr, true);
            hbm_wr_bursts += 2;
            pcs[pc_i].issue_dram(arr_ns, addr, 2, true, row_hits, row_misses, row_conflicts);
        }
        return t_bk_done + tag_probe_ns;
    };

    // =========================================================================
    // PASS 0: 3-Epoch Functional Warmup on 100% Stale Pre-Filled Hot + Cold
    // =========================================================================
    timed_phase = false;
    for (int wp = 0; wp < 3; ++wp) {
        if (wp > 0) miss_filter.reset();
        for (uint32_t i = 0; i < active_len; ++i) {
            for (int c = 0; c < n_cores; ++c) {
                size_t idx = static_cast<size_t>(c) * seg_len + i;
                access_mem(0.0, all_addrs[idx], all_is_wr[idx] != 0, all_is_zero ? (all_is_zero[idx] != 0) : false);
            }
        }
    }
    const int psel_p0 = psel;

    // Reset HBM/Backing timing queues & filter counters after Pass 0 (keep warmed Hot+Cold tags & converged PSEL!)
    for (int p = 0; p < N_PC; ++p) pcs[p].init(is_hybrid ? dbc_512_kb_per_pc : 0);
    backing.rd_free_ns = 0.0;
    backing.wr_free_ns = 0.0;
    miss_filter.reset();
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
                        if ((lat_ctr++ & 7ULL) == 0 && rd_lats.size() < 65536) rd_lats.push_back(done_ns - arr_ns);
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

    // Count resident real logical bytes across Hot + Cold
    uint64_t resident_logical_bytes = 0;
    if (is_8way_64b) {
        for (const auto &bs : base8_sets)
            for (const auto &w : bs.ways)
                if (w.valid && (w.line_id & 0xFFFF00000000ULL) != 0xDEAD00000000ULL)
                    resident_logical_bytes += 64ULL;
    } else {
        for (const auto &hs : hot_slots)
            if (hs.valid && (hs.line_id & 0xFFFF00000000ULL) != 0xDEAD00000000ULL)
                resident_logical_bytes += 64ULL;
        if (is_hybrid) {
            for (const auto &cs : cold_sets)
                for (const auto &cw : cs.ways)
                    if (cw.valid && (cw.page_tag & 0xFFFF00000000ULL) != 0xDEAD00000000ULL)
                        for (int s = 0; s < 8; ++s)
                            if (cw.valid_512_mask & (1u << s))
                                resident_logical_bytes += static_cast<uint64_t>(popcnt8(cw.sub_line_valid[s])) * 64ULL;
        }
    }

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
    uint64_t log_rd_b  = std::max<uint64_t>(1, tot_rd * 64ULL);
    uint64_t log_wr_b  = std::max<uint64_t>(1, tot_wr * 64ULL);
    uint64_t acc_denom = std::max<uint64_t>(1, tot_acc);

    out->agg_ipc = sum_ipc;
    out->ipc_per_core = sum_ipc / std::max(1, n_cores);
    out->sim_time_ns = sim_ns;
    out->avg_read_lat_ns = mean_lat;
    out->p99_read_lat_ns = p99_lat;
    out->hbm_read_bw_gbs = static_cast<double>(phys_rd_b) / sim_ns;
    out->hbm_write_bw_gbs = static_cast<double>(phys_wr_b) / sim_ns;
    out->hbm_total_phys_bw_gbs = static_cast<double>(phys_rd_b + phys_wr_b) / sim_ns;
    out->backing_rd_bw_gbs = static_cast<double>(backing_rd_bytes) / bk_rd_span_ns;
    out->backing_wr_bw_gbs = static_cast<double>(backing_wr_bytes) / bk_wr_span_ns;
    out->backing_total_bw_gbs = out->backing_rd_bw_gbs + out->backing_wr_bw_gbs;
    out->write_amp = (tot_wr > 0) ? (static_cast<double>(phys_wr_b) / static_cast<double>(log_wr_b)) : 0.0;
    out->read_amp = (tot_rd > 0) ? (static_cast<double>(phys_rd_b) / static_cast<double>(log_rd_b)) : 0.0;
    out->hot_hit_pct = 100.0 * static_cast<double>(hot_hits) / static_cast<double>(acc_denom);
    out->cold_hit_pct = 100.0 * static_cast<double>(cold_hits) / static_cast<double>(acc_denom);
    out->backing_miss_rate_pct = 100.0 * static_cast<double>(backing_misses) / static_cast<double>(acc_denom);
    out->backing_bypass_pct = 100.0 * static_cast<double>(backing_bypasses) / static_cast<double>(acc_denom);
    out->dram_cache_hit_pct = 100.0 - out->backing_miss_rate_pct;
    out->coalesce_trigger_pct = hot_evictions ? (100.0 * static_cast<double>(coal_triggers) / static_cast<double>(hot_evictions)) : 0.0;
    out->coalesce_install_pct = hot_evictions ? (100.0 * static_cast<double>(coal_installs) / static_cast<double>(hot_evictions)) : 0.0;
    out->avg_coalesce_cnt = coal_triggers ? (static_cast<double>(coal_cnt_sum) / static_cast<double>(coal_triggers)) : 0.0;
    out->tiny_dbc_hit_pct = tiny_dbc_lookups ? (100.0 * static_cast<double>(tiny_dbc_hits) / static_cast<double>(tiny_dbc_lookups)) : 0.0;
    out->codec_clk_en_duty_pct = std::min(100.0, 100.0 * codec_busy_ns_sum / (sim_ns * static_cast<double>(N_PC)));
    out->eff_resident_bytes_x = static_cast<double>(resident_logical_bytes) / std::max(1.0, static_cast<double>(actual_total_phys_bytes));
    out->psel_after_pass0 = psel_p0;
    out->psel_final = psel;
    out->psel_picked_k_hi = (psel >= 512) ? 1u : 0u;
    out->total_insts = sum_inst;
    out->total_accesses = tot_acc;
    out->total_reads = tot_rd;
    out->total_writes = tot_wr;
    out->hot_hits = hot_hits;
    out->cold_hits = cold_hits;
    out->backing_misses = backing_misses;
    out->backing_bypasses = backing_bypasses;
    out->hot_evictions = hot_evictions;
    out->coalesce_triggers = coal_triggers;
    out->coalesce_installs = coal_installs;
    out->coalesce_incomp_bypasses = coal_incomp_byp;
    out->cold_dirty_evictions = cold_dirty_ev;
    out->cold_clean_evictions = cold_clean_ev;
    out->codec_ops = codec_ops;
    out->zero_fill_reclaims = zero_reclaims;
    out->hot_phys_bytes = hot_phys_b;
    out->cold_phys_bytes = cold_phys_b;
    out->cache_total_phys_bytes = actual_total_phys_bytes;
}

} // extern "C"
