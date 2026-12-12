// =============================================================================
// hbm_dram_cache_true_tag_sim.cpp — Real Finite-MTC & True Serial HBM Tag-Array
// Overhead Audit (Zero-Shortcut Hardware-Faithful Model!)
//
// Eliminates ALL 3 optimistic shortcuts from hbm_dram_cache_ddr5_cxl_sim.cpp:
//   (1) Real Finite 4-Way LRU On-Chip SRAM MTC (0%, 2% min 16, or 8% min 64 of
//       scaled HBM 4KB frames) indexed by 4KB OS page (NO hardcoded 0.76 coin flip!).
//   (2) Strictly SERIAL HBM Tag-Array read on EVERY MTC miss for ALL hits
//       (WAY_UNCOMP, WAY_COMP, WAY_ZERO) AND ALL misses:
//         t_tag = issue_dram(arr_ns, tag_dram_addr, tag_bursts, false)
//         data read starts strictly at t_tag (or t_tag + hop)!
//   (3) Realistic multi-burst associative tag vectors (2B=64B, 4B=128B, 8B=256B)
//       across BOTH Separate Tag Array (SepRow) and Unison/Loh-Hill Same-Row
//       Co-Located Tags (SameRow), plus 4-way/16KB-set compact 2-burst Q4!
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
// Real Finite 4-Way LRU On-Chip SRAM Metadata/Tag Cache (MTC) Indexed by 4KB Page
// =============================================================================
struct FiniteMtcEntry {
    uint64_t page_id = 0;
    uint8_t  valid = 0;
    uint32_t lru = 0;
};

struct FiniteMtc {
    int n_sets = 0;
    int ways = 4;
    int total_entries = 0;
    uint32_t clock = 1;
    std::vector<FiniteMtcEntry> entries;

    void init(int num_entries) {
        if (num_entries <= 0) {
            n_sets = 0;
            total_entries = 0;
            entries.clear();
            return;
        }
        ways = 4;
        n_sets = std::max(1, (num_entries + ways - 1) / ways);
        total_entries = n_sets * ways;
        entries.assign(static_cast<size_t>(total_entries), FiniteMtcEntry{});
        clock = 1;
    }

    inline size_t set_base(uint64_t page_id) const {
        uint64_t idx = splitmix64(page_id ^ 0x3141592653589793ULL);
        return static_cast<size_t>(idx % static_cast<uint64_t>(n_sets)) * ways;
    }

    bool enabled() const { return n_sets > 0; }

    bool lookup(uint64_t page_id) {
        if (n_sets == 0) return false;
        size_t base = set_base(page_id);
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].page_id == page_id) {
                entries[base + w].lru = ++clock;
                return true;
            }
        }
        return false;
    }

    void insert(uint64_t page_id) {
        if (n_sets == 0) return;
        size_t base = set_base(page_id);
        int victim = 0;
        uint32_t best_lru = UINT32_MAX;
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].page_id == page_id) {
                entries[base + w].lru = ++clock;
                return;
            }
            if (!entries[base + w].valid) { victim = w; break; }
            if (entries[base + w].lru < best_lru) { best_lru = entries[base + w].lru; victim = w; }
        }
        entries[base + victim].valid = 1;
        entries[base + victim].page_id = page_id;
        entries[base + victim].lru = ++clock;
    }

    void invalidate(uint64_t page_id) {
        if (n_sets == 0) return;
        size_t base = set_base(page_id);
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].page_id == page_id) {
                entries[base + w].valid = 0;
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
// ISO-BYTE HBM DRAM-Cache Set (Supports 1-Way Direct-Mapped & 8-Way Assoc!)
// =============================================================================
struct CacheWay {
    uint64_t tag = 0;
    uint32_t lru = 0;
    uint16_t phys_bytes = 0;
    uint8_t  valid = 0;
    uint8_t  state = WAY_UNCOMP;
    uint8_t  valid_mask = 0;
    uint8_t  dirty_mask = 0;
    uint8_t  incomp_bypass = 0;
    uint8_t  sub_bursts[8] = {16, 16, 16, 16, 16, 16, 16, 16};
};

struct CacheSet {
    int max_phys_bytes = 32768;
    int used_phys_bytes = 0;
    int valid_cnt = 0;
    int max_tags = 64;
    uint8_t duel_role = 0; // 0=follower, 1=K1 leader, 2=K_hi leader
    std::vector<CacheWay> ways;

    void init(int phys_bytes_budget, int tags, uint8_t role) {
        max_phys_bytes = phys_bytes_budget;
        max_tags = tags;
        duel_role = role;
        used_phys_bytes = 0;
        valid_cnt = 0;
        ways.assign(max_tags, CacheWay{});
    }

    // MANDATORY 100% STALE CACHE PRE-FILL (unreachable 0xDEAD00000000ULL | id)
    void prefill_stale(int set_idx, int frame_bytes) {
        int n_stale = max_phys_bytes / frame_bytes;
        for (int i = 0; i < n_stale && i < max_tags; ++i) {
            CacheWay &w = ways[i];
            w.valid = 1;
            w.tag = 0xDEAD00000000ULL | (static_cast<uint64_t>(set_idx) << 8) | static_cast<uint64_t>(i);
            w.lru = 1;
            w.state = WAY_UNCOMP;
            w.phys_bytes = static_cast<uint16_t>(frame_bytes);
            w.valid_mask = 0xFFu;
            w.dirty_mask = 0;
            w.incomp_bypass = 1;
            used_phys_bytes += frame_bytes;
            valid_cnt++;
        }
    }

    int find(uint64_t tag) const {
        for (int i = 0; i < max_tags; ++i) {
            if (ways[i].valid && ways[i].tag == tag) return i;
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

    // Strictly serial Stage-2 DRAM op after Stage-1 (tag read) completed at `dep_ready_ns`:
    //   - Charges ALL shared HBM queues (DQ bus, bank, tFAW, row buffer) at monotonic `arr_ns`
    //     so Stage-2 NEVER snowballs `dram_bus_free_ns` into the future ahead of concurrent cores!
    //   - Computes exact bank row-buffer hit/miss/conflict latency after Stage-1's row state,
    //     and returns strictly serial completion >= `dep_ready_ns + bank_lat + tCAS + xfer_ns`!
    double issue_dram_serial_after(double arr_ns, double dep_ready_ns, uint64_t phys_addr, int bursts, bool is_wr,
                                   uint64_t &row_hits, uint64_t &row_misses, uint64_t &row_conflicts) {
        if (bursts <= 0) return dep_ready_ns;
        if (is_wr) {
            issue_dram(arr_ns, phys_addr, bursts, true, row_hits, row_misses, row_conflicts);
            return dep_ready_ns + 4.0;
        }
        int bank = static_cast<int>((phys_addr >> 15) & (BANKS_PER_PC - 1));
        int64_t row = static_cast<int64_t>(phys_addr >> 20);
        BankState &bk = banks[bank];

        double bank_lat = 0.0;
        if (bk.open_row == row) {
            bank_lat = 0.0;  // Real row-buffer HIT (e.g., SameRow Unison tag just opened this row!)
        } else if (bk.open_row < 0) {
            bank_lat = 12.0; // Real row miss (tRCD)
        } else {
            bank_lat = 24.0; // Real row conflict (tRP + tRCD)
        }

        double dq_before = dram_bus_free_ns;
        double t_at_arr = issue_dram(arr_ns, phys_addr, bursts, false, row_hits, row_misses, row_conflicts);
        double xfer_ns = static_cast<double>(std::max(1, bursts)) * 1.0;
        double extra_q = std::max(0.0, dq_before - dep_ready_ns);
        double serial_done = dep_ready_ns + extra_q + bank_lat + 15.0 + xfer_ns;
        return std::max(t_at_arr, serial_done);
    }
};

// Full-Duplex Backing Memory Tier (Local DDR5: 100ns/256GBs OR CXL 3.0: 300ns/64GBs)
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

struct BackingTierOutput {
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
    double backing_miss_rate_pct;
    double backing_bypass_pct;
    double hot_uncomp_hit_pct;
    double cold_comp_hit_pct;
    double zero_hit_pct;
    double tiny_dbc_hit_pct;
    double codec_clk_en_duty_pct;
    double eff_resident_bytes_x;
    double avg_valid_512b_per_4k;
    int32_t psel_after_pass0;
    int32_t psel_final;
    uint32_t psel_picked_k_hi;
    uint64_t total_insts;
    uint64_t total_accesses;
    uint64_t total_reads;
    uint64_t total_writes;
    uint64_t backing_misses;
    uint64_t backing_bypasses;
    uint64_t filter_promotions;
    uint64_t backing_dirty_evictions;
    uint64_t backing_clean_evictions;
    uint64_t lazy_compressions;
    uint64_t lazy_incomp_stamps;
    uint64_t incomp_growth_evictions;
    uint64_t zero_fill_reclaims;
    uint64_t codec_ops;
    uint64_t unique_active_64b_lines;
    uint64_t unique_active_512b_blks;
    uint64_t cache_total_phys_bytes;
    uint32_t cache_num_sets;
    // True-Tag & Finite-MTC Audit Telemetry
    double   mtc_hit_pct;
    uint64_t mtc_lookups;
    uint64_t mtc_hits;
    uint32_t mtc_entries;
    uint64_t tag_hbm_rd_bursts;
};

void run_hbm_true_tag_sim(
    const uint64_t *all_addrs,
    const uint8_t  *all_is_wr,
    const uint16_t *all_bubbles,
    const uint8_t  *all_is_zero,
    int n_cores,
    uint32_t seg_len,
    uint32_t active_recs_per_core,
    int64_t expected_insts_per_core,
    // Architecture & policy switches
    int is_64b_baseline,           // 1 = Uncomp 64B baseline, 0 = 4KB-tag OR ext fixed-block eager
    int ways_64b,                  // 1 = Direct-Mapped (Alloy/Xeon Max fair!), 8 = 8-way 64B
    int enable_comp,               // 0 = Uncompressed control, 1 = Compression enabled
    int duel_mode,                 // 0 = Static, 1 = Backing-Byte Set-Dueling (K=1 vs k_hi)
    int k_hi,                      // 1 (NoFilter), 3 (K=3), or 4 (K=4)
    int tier_mode,                 // 0 = ISO-64B, 1 = ws_fit_ospage, 2 = ws_fit_iso64b
    double ws_oversub_ratio,
    int dbc_512_kb_per_pc,         // 0 or 16 KB/PC for 512B DBC
    // External fixed-block eager baseline switches (0 = normal 64B base or 4KB-tag Q4; 64 = Compresso/HyComp64; 128 = BPC/HyComp128)
    int ext_fixed_blk_bytes,
    double fixed_block_ratio_x,
    // True-Tag & Finite-MTC Audit Switches (true_tag_mode=0 -> bit-for-bit identical to hbm_dram_cache_ddr5_cxl_sim.cpp!)
    int true_tag_mode,             // 0 = inline ECC / legacy, 1 = real finite MTC + serial HBM tag-array read on EVERY hit & miss!
    int mtc_pct,                   // 0 = 0% MTC (worst-case floor), 2 = 2% of HBM 4KB frames (min 16), 8 = 8% (min 64)
    int tag_bursts,                // 2 = 64B, 4 = 128B (24-32w 4KB tags), 8 = 256B
    int tag_same_row,              // 0 = SepRow (separate bank/row), 1 = SameRow (Unison/Loh-Hill co-located with hot ways)
    int q4_ways_uncomp,            // 8 = 32KB/set, 4 = 16KB/set
    int q4_max_tags_override,      // 0 = default (64), 32 (8-way Q4 TrueTag), 16 (4-way Q4 TrueTag)
    double tag_cap_overhead_frac,  // Mandatory ISO-total-physical-HBM-bytes tag capacity deduction (e.g. 0.0, 0.128, 0.024, 0.0234, 0.0156)
    // Backing memory tier parameters (DDR5: 256 GB/s, 100 ns | CXL3: 64 GB/s, 300 ns)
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
    BackingTierOutput *out
) {
    std::memset(out, 0, sizeof(BackingTierOutput));
    const double cpu_ghz = 3.0;
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;
    const double codec_gbs_per_pc = 32.0 * std::max(0.25, codec_bw_scale);
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs_per_core));

    // 1) Measure EXACT organic U_64b and U_512b across the active trace window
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

    // 2) STRICT ISO-BYTE TOTAL PHYSICAL HBM BUDGET identical for 1-way 64B, 8-way 64B, and 8-way 4KB-tag!
    double target_hbm_bytes = 0.0;
    if (tier_mode == 1) {
        target_hbm_bytes = static_cast<double>(u_512b) * 512.0 * 2.0;
    } else if (tier_mode == 2) {
        target_hbm_bytes = static_cast<double>(u_64b) * 64.0 * 4.0;
    } else {
        target_hbm_bytes = (static_cast<double>(u_64b) * 64.0) / std::max(0.25, ws_oversub_ratio);
    }
    const double cap_deduct = (tag_cap_overhead_frac > 0.0 && tag_cap_overhead_frac < 0.50) ? tag_cap_overhead_frac : 0.0;
    target_hbm_bytes *= (1.0 - cap_deduct);

    const bool is_ext_fixed  = (ext_fixed_blk_bytes == 64 || ext_fixed_blk_bytes == 128);
    const bool is_64b_base   = (is_64b_baseline != 0) && !is_ext_fixed;
    const bool use_true_tag  = (true_tag_mode != 0);
    const int assoc_64b      = (ways_64b <= 1) ? 1 : 8;
    const int q4_ways_u      = (q4_ways_uncomp == 4) ? 4 : 8;
    const bool do_comp       = (enable_comp != 0) && !is_64b_base;
    const bool use_duel      = (duel_mode != 0) && (k_hi >= 2);
    const int ext_blk_b      = is_ext_fixed ? ext_fixed_blk_bytes : 64;
    const int blk_shift      = is_ext_fixed ? ((ext_blk_b == 128) ? 7 : 6) : (is_64b_base ? 6 : 12);
    const int set_phys_bytes = is_ext_fixed ? (8 * ext_blk_b) : (is_64b_base ? (64 * assoc_64b) : (4096 * q4_ways_u));
    const int default_q4_tags = (q4_ways_u == 4) ? 16 : 64;
    const int max_tags       = is_ext_fixed ? 32 : (is_64b_base ? assoc_64b : ((q4_max_tags_override > 0) ? q4_max_tags_override : default_q4_tags));
    const int stale_frame_b  = is_ext_fixed ? ext_blk_b : (is_64b_base ? 64 : 4096);
    const int eff_tag_bursts = std::max(1, tag_bursts);
    const bool same_row_tag  = (tag_same_row != 0);

    int n_sets = std::max(1, static_cast<int>(std::llround(target_hbm_bytes / static_cast<double>(set_phys_bytes))));
    if (n_sets > 1) n_sets |= 1;
    const uint64_t actual_total_phys_bytes = static_cast<uint64_t>(n_sets) * static_cast<uint64_t>(set_phys_bytes);

    // Real Finite 4-Way LRU On-Chip SRAM MTC (sized proportionally to scaled HBM 4KB frames!)
    FiniteMtc finite_mtc;
    if (use_true_tag && mtc_pct > 0) {
        uint64_t n_4k_frames = std::max<uint64_t>(1ULL, actual_total_phys_bytes / 4096ULL);
        int min_ent = (mtc_pct >= 8) ? 64 : 16;
        int n_ent = std::max(min_ent, static_cast<int>(std::llround(static_cast<double>(n_4k_frames) * static_cast<double>(mtc_pct) / 100.0)));
        finite_mtc.init(n_ent);
    } else {
        finite_mtc.init(0);
    }

    // Assign Set-Dueling Leader Roles (~3.1% K=1 + ~3.1% K_hi leaders, capped cleanly for both 4KB & 64B/128B!)
    std::vector<uint8_t> roles(n_sets, 0);
    if (use_duel && n_sets >= 8) {
        int max_leaders = (is_64b_base || is_ext_fixed) ? 4096 : 32;
        int n_each = std::min(max_leaders, std::max(2, n_sets / 32));
        int stride = std::max(2, n_sets / n_each);
        for (int i = 0; i < n_each; ++i) {
            int s1 = (i * stride) % n_sets;
            int s2 = (s1 + 1) % n_sets;
            roles[s1] = 1; // K=1 leader
            roles[s2] = 2; // K_hi leader
        }
    }

    // 3) MANDATORY 100% STALE CACHE PRE-FILL ON EVERY SINGLE SET BEFORE PASS 0 & PASS 1!
    std::vector<CacheSet> dc_sets(n_sets);
    for (int s = 0; s < n_sets; ++s) {
        dc_sets[s].init(set_phys_bytes, max_tags, roles[s]);
        dc_sets[s].prefill_stale(s, stale_frame_b);
        assert(dc_sets[s].used_phys_bytes == dc_sets[s].max_phys_bytes);
    }

    std::array<PcState, N_PC> pcs;
    for (int p = 0; p < N_PC; ++p) pcs[p].init(dbc_512_kb_per_pc);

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

    // Exact fixed-block compression size (8B slot granularity; 0 phantom compression when ratio <= 1.0!)
    auto sample_fixed_bytes = [&](uint64_t blk_id, uint64_t salt) -> int {
        if (fixed_block_ratio_x <= 1.005) return ext_blk_b;
        double jitter = 0.85 + 0.30 * u01(blk_id ^ salt ^ seed ^ 0xA1B2C3D4ULL);
        double r = 1.0 + std::max(0.0, fixed_block_ratio_x - 1.0) * jitter;
        int cb = static_cast<int>(std::ceil(static_cast<double>(ext_blk_b) / std::max(1.0, r)));
        cb = ((cb + 7) / 8) * 8; // Generous 8B word-packed slot alignment for BDI/BPC/HyComp
        return std::max(8, std::min(ext_blk_b, cb));
    };

    const int core_shift_in_tag = 26 - blk_shift;
    const uint64_t low_tag_mask = (1ULL << core_shift_in_tag) - 1ULL;

    auto tag_set_idx = [&](uint64_t tag) -> int {
        uint64_t core_tag = tag >> core_shift_in_tag;
        uint64_t h = (tag & low_tag_mask) + core_tag * 2654435761ULL;
        return static_cast<int>(h % static_cast<uint64_t>(n_sets));
    };

    auto blk_pc_idx = [&](uint64_t page_or_blk, uint64_t addr, bool is_uncomp_access) -> int {
        if (is_uncomp_access) return static_cast<int>(((addr >> 6) ^ (addr >> 26)) & (N_PC - 1));
        return static_cast<int>((page_or_blk ^ (page_or_blk >> 5) ^ (page_or_blk >> 14)) & (N_PC - 1));
    };

    // Telemetry (zeroed after Pass 0 warmup; PSEL + warmed HBM tags carry into Pass 1!)
    uint32_t lru_clock = 10;
    bool timed_phase = false;
    uint64_t tot_acc = 0, tot_rd = 0, tot_wr = 0;
    uint64_t hit_uncomp = 0, hit_comp = 0, hit_zero = 0;
    uint64_t backing_misses = 0, backing_bypasses = 0, filter_proms = 0;
    uint64_t backing_dirty_ev = 0, backing_clean_ev = 0;
    uint64_t lazy_comps = 0, lazy_incomp_stamps = 0, incomp_growth_ev = 0;
    uint64_t zero_reclaims = 0, codec_ops = 0;
    uint64_t tiny_dbc_lookups = 0, tiny_dbc_hits = 0;
    uint64_t hbm_rd_bursts = 0, hbm_wr_bursts = 0;
    uint64_t backing_rd_bytes = 0, backing_wr_bytes = 0;
    uint64_t row_hits = 0, row_misses = 0, row_conflicts = 0;
    uint64_t mtc_lookups = 0, mtc_hits = 0, tag_hbm_rd_bursts = 0;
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

    auto compress_one_victim = [&](CacheSet &set, int v_idx, double arr_ns) {
        CacheWay &v = set.ways[v_idx];
        int vpc = blk_pc_idx(v.tag, v.tag << 12, false);
        int valid_secs = popcnt8(v.valid_mask);
        int valid_b = valid_secs * 512;
        int total_comp_bursts = 0;
        uint8_t new_sb[8] = {16, 16, 16, 16, 16, 16, 16, 16};
        for (int s = 0; s < 8; ++s) {
            if (v.valid_mask & (1u << s)) {
                uint8_t cb5 = sample_512_bursts((v.tag << 3) | static_cast<uint64_t>(s));
                new_sb[s] = cb5;
                total_comp_bursts += cb5;
            }
        }
        int comp_b = std::min(valid_b, total_comp_bursts * 32);
        double ratio = static_cast<double>(valid_b) / static_cast<double>(std::max(32, comp_b));

        if (timed_phase) {
            int rd_b = std::max(1, valid_b / 32);
            hbm_rd_bursts += static_cast<uint64_t>(rd_b);
            pcs[vpc].issue_dram(arr_ns + ctrl_extra_ns, v.tag << 12, rd_b, false, row_hits, row_misses, row_conflicts);
            charge_codec(pcs[vpc], arr_ns + ctrl_extra_ns, static_cast<double>(valid_b), false);
            lazy_comps++;
        }
        if (ratio < 1.15) {
            v.incomp_bypass = 1;
            if (timed_phase) lazy_incomp_stamps++;
        } else {
            int old_b = v.phys_bytes;
            v.phys_bytes = static_cast<uint16_t>(comp_b);
            for (int s = 0; s < 8; ++s) v.sub_bursts[s] = new_sb[s];
            v.state = WAY_COMP;
            set.used_phys_bytes -= (old_b - comp_b);
            if (timed_phase) {
                int wr_b = std::max(1, comp_b / 32);
                hbm_wr_bursts += static_cast<uint64_t>(wr_b);
                pcs[vpc].issue_dram(arr_ns + ctrl_extra_ns, v.tag << 12, wr_b, true, row_hits, row_misses, row_conflicts);
            }
        }
    };

    auto make_room = [&](CacheSet &set, int need_bytes, bool need_tag, int exclude_idx,
                         double arr_ns, bool is_growth_evict) {
        int guard = 0;
        while (((set.max_phys_bytes - set.used_phys_bytes) < need_bytes ||
                (need_tag && set.valid_cnt >= set.max_tags)) && guard++ < 128) {
            int e_idx = set.find_lru_valid(exclude_idx);
            if (do_comp && !is_ext_fixed && (!need_tag || set.valid_cnt < set.max_tags)) {
                int v_idx = set.find_lru_compressible_uncomp(exclude_idx);
                bool older_incomp_at_lru = (e_idx >= 0 &&
                                            set.ways[e_idx].state == WAY_UNCOMP &&
                                            set.ways[e_idx].incomp_bypass &&
                                            (v_idx < 0 || set.ways[e_idx].lru < set.ways[v_idx].lru));
                if (v_idx >= 0 && !older_incomp_at_lru) {
                    compress_one_victim(set, v_idx, arr_ns);
                    continue;
                }
            }
            if (e_idx < 0) break;
            CacheWay &e = set.ways[e_idx];
            int epc = blk_pc_idx(e.tag, e.tag << blk_shift, e.state == WAY_UNCOMP);
            int dirty_bytes = 0;
            if (e.state != WAY_ZERO && e.dirty_mask != 0) {
                dirty_bytes = is_ext_fixed ? ext_blk_b : (is_64b_base ? 64 : (popcnt8(e.dirty_mask) * 512));
            }
            if (dirty_bytes > 0) {
                update_psel(set.duel_role, dirty_bytes / 64);
                if (timed_phase) {
                    backing_dirty_ev++;
                    if (is_growth_evict) incomp_growth_ev++;
                    int rd_b = (e.state == WAY_UNCOMP)
                                   ? std::max(1, dirty_bytes / 32)
                                   : std::max(1, (static_cast<int>(e.phys_bytes) + 31) / 32);
                    hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                    pcs[epc].issue_dram(arr_ns + ctrl_extra_ns, e.tag << blk_shift, rd_b, false, row_hits, row_misses, row_conflicts);
                    if (e.state == WAY_COMP) {
                        charge_codec(pcs[epc], arr_ns + ctrl_extra_ns, static_cast<double>(dirty_bytes), false);
                    }
                    backing_wr_bytes += static_cast<uint64_t>(dirty_bytes);
                    backing.access(arr_ns, dirty_bytes, true);
                }
            } else {
                if (timed_phase) {
                    backing_clean_ev++;
                    if (is_growth_evict) incomp_growth_ev++;
                }
            }
            if (!is_64b_base && !is_ext_fixed && pcs[epc].tiny_dbc.enabled()) {
                pcs[epc].tiny_dbc.invalidate_page(e.tag);
            }
            if (use_true_tag && !is_64b_base && !is_ext_fixed && finite_mtc.enabled()) {
                finite_mtc.invalidate(e.tag);
            }
            set.used_phys_bytes -= e.phys_bytes;
            set.valid_cnt--;
            e.valid = 0;
            e.phys_bytes = 0;
            e.valid_mask = 0;
            e.dirty_mask = 0;
        }
    };

    // Real Finite-MTC + Strictly SERIAL HBM Tag-Array Read (used when use_true_tag == true!)
    // Returns absolute completion time `t_tag` of the tag lookup:
    //   - MTC hit : arr_ns + 2.0 ns (0 HBM bursts)
    //   - MTC miss: serial HBM read of `eff_tag_bursts` from SepRow or SameRow tag address!
    //               Caller MUST start data read (or backing fetch) strictly at t_tag!
    auto resolve_true_tag = [&](double arr_ns, uint64_t addr, int set_idx, int pc_i, bool insert_on_miss) -> double {
        uint64_t page_id = addr >> 12;
        if (timed_phase) mtc_lookups++;
        if (finite_mtc.enabled() && finite_mtc.lookup(page_id)) {
            if (timed_phase) mtc_hits++;
            return arr_ns + 2.0;
        }
        double t_tag = arr_ns + 25.0;
        if (timed_phase) {
            uint64_t tag_dram_addr = same_row_tag
                                         ? (addr & ~0x7FFFULL)
                                         : ((static_cast<uint64_t>(set_idx) << 12) ^ 0xF0000000ULL);
            hbm_rd_bursts += static_cast<uint64_t>(eff_tag_bursts);
            tag_hbm_rd_bursts += static_cast<uint64_t>(eff_tag_bursts);
            t_tag = pcs[pc_i].issue_dram(arr_ns, tag_dram_addr, eff_tag_bursts, false, row_hits, row_misses, row_conflicts);
        }
        if (insert_on_miss && finite_mtc.enabled()) {
            finite_mtc.insert(page_id);
        }
        return t_tag;
    };

    // Hardware-faithful HBM tag-probe on a cache miss / bypass:
    //   - Legacy mode (`!use_true_tag`): bit-for-bit identical to hbm_dram_cache_ddr5_cxl_sim.cpp!
    //   - True-Tag mode (`use_true_tag`): delegates to resolve_true_tag (real finite MTC + serial HBM tag read!)
    auto probe_miss_tag_lat = [&](double arr_ns, uint64_t addr, uint64_t blk_key, int set_idx) -> double {
        int pc_i = blk_pc_idx(blk_key, addr, true);
        if (use_true_tag) {
            double t_tag = resolve_true_tag(arr_ns, addr, set_idx, pc_i, false);
            return std::max(0.0, t_tag - arr_ns);
        }
        if (!timed_phase) return 0.0;
        if (is_64b_base || is_ext_fixed) {
            hbm_rd_bursts += 2;
            double t_tag = pcs[pc_i].issue_dram(arr_ns, addr, 2, false, row_hits, row_misses, row_conflicts);
            return std::max(0.0, t_tag - arr_ns);
        }
        if (u01(blk_key ^ (tot_acc * 0x9e3779b9ULL) ^ seed) < forced_mtc_hit_prob) {
            return 2.0; // On-chip 4KB Tag Cache (MTC) hit -> instant miss detection!
        }
        hbm_rd_bursts += 1;
        double t_tag = pcs[pc_i].issue_dram(arr_ns, (blk_key << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
        return std::max(2.0, t_tag - arr_ns);
    };

    // Standard 64B Backing-Tier Miss-Bypass (Unified 64B Bypass SRAM DROPPED!)
    auto do_64b_backing_bypass = [&](CacheSet &set, double arr_ns, double tag_probe_ns, bool is_wr) -> double {
        update_psel(set.duel_role, 1);
        if (!timed_phase) return arr_ns + backing.rtt_ns + (64.0 / backing.bw_gbs);
        backing_misses++;
        backing_bypasses++;
        if (is_wr) {
            backing_wr_bytes += 64;
            return backing.access(arr_ns, 64, true) + tag_probe_ns + ucie_rt_ns;
        }
        backing_rd_bytes += 64;
        return backing.access(arr_ns, 64, false) + tag_probe_ns + ucie_rt_ns;
    };

    auto access_mem = [&](double arr_ns, uint64_t addr, bool is_wr, bool is_zero) -> double {
        uint64_t tag = addr >> blk_shift;
        uint64_t blk512_id = addr >> 9;
        int sec_idx = static_cast<int>(blk512_id & 7ULL);
        uint8_t sec_bit = (is_64b_base || is_ext_fixed) ? 0xFFu : static_cast<uint8_t>(1u << sec_idx);
        const int set_idx = tag_set_idx(tag);
        CacheSet &set = dc_sets[set_idx];
        int w_idx = set.find(tag);
        int k_eff = effective_k_prom(set.duel_role);

        if (timed_phase) {
            tot_acc++;
            if (is_wr) tot_wr++;
            else tot_rd++;
        }

        // ==================== TAG HIT ====================
        if (w_idx >= 0) {
            CacheWay &w = set.ways[w_idx];
            w.lru = ++lru_clock;

            // 512B sector sub-miss inside a resident 4KB tag
            if (!is_64b_base && !is_ext_fixed && (w.valid_mask & sec_bit) == 0) {
                double tag_probe_ns = probe_miss_tag_lat(arr_ns, addr, tag, set_idx);
                if (k_eff >= 2 && !miss_filter.check_and_update(blk512_id, k_eff)) {
                    return do_64b_backing_bypass(set, arr_ns, tag_probe_ns, is_wr);
                }
                if (use_true_tag && finite_mtc.enabled()) finite_mtc.insert(addr >> 12);
                if (k_eff >= 2 && timed_phase) filter_proms++;
                update_psel(set.duel_role, 8);

                double t_bk_done = arr_ns + backing.rtt_ns + (512.0 / backing.bw_gbs);
                if (timed_phase) {
                    backing_misses++;
                    backing_rd_bytes += 512;
                    t_bk_done = backing.access(arr_ns, 512, false);
                }
                w.valid_mask |= sec_bit;
                if (is_wr) w.dirty_mask |= sec_bit;

                if (w.state == WAY_ZERO) { w.state = WAY_UNCOMP; w.phys_bytes = 0; }
                if (w.state == WAY_UNCOMP) {
                    make_room(set, 512, false, w_idx, arr_ns, false);
                    set.used_phys_bytes += 512;
                    w.phys_bytes = static_cast<uint16_t>(w.phys_bytes + 512);
                    if (timed_phase) {
                        int pc_i = blk_pc_idx(tag, addr, true);
                        hbm_wr_bursts += 16;
                        pcs[pc_i].issue_dram(arr_ns, addr, 16, true, row_hits, row_misses, row_conflicts);
                    }
                } else {
                    uint8_t cb5 = sample_512_bursts(blk512_id);
                    int add_b = static_cast<int>(cb5) * 32;
                    make_room(set, add_b, false, w_idx, arr_ns, false);
                    set.used_phys_bytes += add_b;
                    w.phys_bytes = static_cast<uint16_t>(std::min(4096, static_cast<int>(w.phys_bytes) + add_b));
                    w.sub_bursts[sec_idx] = cb5;
                    if (timed_phase) {
                        int pc_i = blk_pc_idx(blk512_id, addr, false);
                        charge_codec(pcs[pc_i], arr_ns, 512.0, false);
                        hbm_wr_bursts += static_cast<uint64_t>(cb5);
                        pcs[pc_i].issue_dram(arr_ns, addr, cb5, true, row_hits, row_misses, row_conflicts);
                    }
                }
                return t_bk_done + tag_probe_ns + ucie_rt_ns;
            }

            // Rule (d) Zero-Fill (only when compression enabled)
            if (do_comp && is_wr && is_zero && (w.valid_mask == sec_bit || w.state == WAY_ZERO)) {
                double t_after_tag = arr_ns + 2.0;
                if (use_true_tag) {
                    int tpc = blk_pc_idx(tag, addr, true);
                    t_after_tag = resolve_true_tag(arr_ns, addr, set_idx, tpc, true);
                }
                set.used_phys_bytes -= w.phys_bytes;
                w.phys_bytes = 0;
                w.state = WAY_ZERO;
                w.valid_mask |= sec_bit;
                w.dirty_mask |= sec_bit;
                w.incomp_bypass = 0;
                if (timed_phase) { zero_reclaims++; hit_zero++; }
                return t_after_tag + ucie_rt_ns;
            }

            if (w.state == WAY_ZERO) {
                double t_after_tag = arr_ns + 2.0;
                if (use_true_tag) {
                    int tpc = blk_pc_idx(tag, addr, true);
                    t_after_tag = resolve_true_tag(arr_ns, addr, set_idx, tpc, true);
                }
                if (!is_wr) {
                    if (timed_phase) hit_zero++;
                    return t_after_tag + ucie_rt_ns;
                }
                int need_b = is_ext_fixed ? ext_blk_b : (popcnt8(w.valid_mask) * 512);
                make_room(set, need_b, false, w_idx, arr_ns, true);
                w.phys_bytes = static_cast<uint16_t>(need_b);
                w.state = WAY_UNCOMP;
                w.dirty_mask |= sec_bit;
                set.used_phys_bytes += need_b;
                if (timed_phase) {
                    hit_uncomp++;
                    int pc_i = blk_pc_idx(tag, addr, true);
                    hbm_wr_bursts += 2;
                    if (use_true_tag) {
                        return pcs[pc_i].issue_dram_serial_after(arr_ns, t_after_tag + 1.2 + 0.5 * ucie_rt_ns, addr, 2, true, row_hits, row_misses, row_conflicts) + 0.5 * ucie_rt_ns;
                    }
                    return pcs[pc_i].issue_dram(arr_ns + 1.2 + 0.5 * ucie_rt_ns, addr, 2, true, row_hits, row_misses, row_conflicts) + 0.5 * ucie_rt_ns;
                }
                return arr_ns + 20.0;
            }

            // HOT UNCOMPRESSED HIT
            if (w.state == WAY_UNCOMP) {
                if (timed_phase) hit_uncomp++;
                if (is_wr) w.dirty_mask |= sec_bit;
                int pc_i = blk_pc_idx(tag, addr, true);
                double hop = (!do_comp) ? 0.0 : (1.2 + ucie_rt_ns);
                if (use_true_tag) {
                    // Strictly SERIAL (zero snowball): Stage-1 checks finite MTC / reads HBM tag at arr_ns,
                    // Stage-2 issues data read/write strictly after t_tag + 0.5*hop while charging HBM queues at arr_ns!
                    double t_tag = resolve_true_tag(arr_ns, addr, set_idx, pc_i, true);
                    if (!timed_phase) return t_tag + 20.0;
                    if (is_wr) hbm_wr_bursts += 2;
                    else hbm_rd_bursts += 2;
                    return pcs[pc_i].issue_dram_serial_after(arr_ns, t_tag + 0.5 * hop, addr, 2, is_wr, row_hits, row_misses, row_conflicts) + 0.5 * hop;
                }
                if (!timed_phase) return arr_ns + 20.0;
                if (is_wr) hbm_wr_bursts += 2;
                else hbm_rd_bursts += 2;
                return pcs[pc_i].issue_dram(arr_ns + 0.5 * hop, addr, 2, is_wr, row_hits, row_misses, row_conflicts) + 0.5 * hop;
            }

            // COLD COMPRESSED HIT (decode single demanded 512B chunk OR 64B/128B eager block!)
            if (timed_phase) hit_comp++;
            if (is_wr) w.dirty_mask |= sec_bit;

            if (is_ext_fixed) {
                int pc_i = blk_pc_idx(tag, addr, false);
                PcState &pc = pcs[pc_i];
                int cb = std::max(1, (static_cast<int>(w.phys_bytes) + 31) / 32);
                double blk_xfer_b = static_cast<double>(ext_blk_b);
                double t_done = arr_ns + 25.0;
                double t_after_tag = arr_ns;
                if (use_true_tag) {
                    int tpc = blk_pc_idx(tag, addr, true);
                    t_after_tag = resolve_true_tag(arr_ns, addr, set_idx, tpc, true);
                }
                if (timed_phase) {
                    double dep_t = t_after_tag + ctrl_extra_ns + 0.5 * ucie_rt_ns;
                    hbm_rd_bursts += static_cast<uint64_t>(cb);
                    double t_dram = use_true_tag
                                        ? pc.issue_dram_serial_after(arr_ns, dep_t, addr, cb, false, row_hits, row_misses, row_conflicts)
                                        : pc.issue_dram(dep_t, addr, cb, false, row_hits, row_misses, row_conflicts);
                    double t_dec = use_true_tag
                                       ? std::max(t_dram + codec_dec_ns, charge_codec(pc, arr_ns, blk_xfer_b, true))
                                       : charge_codec(pc, std::max(t_dram, dep_t), blk_xfer_b, true);
                    if (is_wr) {
                        double bg_t = arr_ns + ctrl_extra_ns;
                        charge_codec(pc, bg_t, blk_xfer_b, false);
                        hbm_wr_bursts += static_cast<uint64_t>(cb);
                        pc.issue_dram(bg_t, addr, cb, true, row_hits, row_misses, row_conflicts);
                        int new_b = sample_fixed_bytes(tag, tot_wr * 0x517cc1b7ULL);
                        if (new_b > static_cast<int>(w.phys_bytes)) {
                            int grow = new_b - static_cast<int>(w.phys_bytes);
                            make_room(set, grow, false, w_idx, arr_ns, true);
                            set.used_phys_bytes += grow;
                            w.phys_bytes = static_cast<uint16_t>(new_b);
                        }
                    }
                    t_done = t_dec + 0.5 * ucie_rt_ns;
                }
                return t_done;
            }

            int pc_i = blk_pc_idx(blk512_id, addr, false);
            PcState &pc = pcs[pc_i];

            // On-chip 16KB/PC write-back DBC sits in parallel with MTC (physical blk512_id tag match!)
            if (pc.tiny_dbc.enabled()) {
                if (timed_phase) tiny_dbc_lookups++;
                if (pc.tiny_dbc.lookup(blk512_id)) {
                    if (timed_phase) tiny_dbc_hits++;
                    return arr_ns + 2.0 + ucie_rt_ns;
                }
            }

            int cb = std::max<int>(1, w.sub_bursts[sec_idx]);
            double t_done = arr_ns + 25.0;
            if (use_true_tag) {
                int tpc = blk_pc_idx(tag, addr, true);
                double t_tag = resolve_true_tag(arr_ns, addr, set_idx, tpc, true);
                if (timed_phase) {
                    double dep_t = t_tag + ctrl_extra_ns + 0.5 * ucie_rt_ns;
                    // Compressed data lives in zsmalloc slab (separate HBM row from hot uncompressed ways!)
                    uint64_t comp_dram_addr = addr ^ 0x08000000ULL;
                    hbm_rd_bursts += static_cast<uint64_t>(cb);
                    double t_dram = pc.issue_dram_serial_after(arr_ns, dep_t, comp_dram_addr, cb, false, row_hits, row_misses, row_conflicts);
                    double t_dec = std::max(t_dram + codec_dec_ns, charge_codec(pc, arr_ns, 512.0, true));
                    if (placement_id == 1) {
                        double ext_x = 16.0;
                        double es = std::max(arr_ns, pc.ext_bus_free_ns);
                        pc.ext_bus_free_ns = es + ext_x;
                        t_dec = std::max(t_dec + ext_x, es + ext_x);
                    }
                    if (is_wr) {
                        double bg_t = arr_ns + ctrl_extra_ns;
                        charge_codec(pc, bg_t, 512.0, false);
                        hbm_wr_bursts += static_cast<uint64_t>(cb);
                        pc.issue_dram(bg_t, comp_dram_addr, cb, true, row_hits, row_misses, row_conflicts);
                        t_done = t_dec + 0.5 * ucie_rt_ns;
                        uint8_t new_cb5 = sample_512_bursts(blk512_id ^ (tot_wr * 0x517cc1b7ULL));
                        if (new_cb5 > w.sub_bursts[sec_idx]) {
                            int grow = static_cast<int>(new_cb5 - w.sub_bursts[sec_idx]) * 32;
                            int capped = std::min(4096 - static_cast<int>(w.phys_bytes), grow);
                            if (capped > 0) {
                                make_room(set, capped, false, w_idx, arr_ns, true);
                                set.used_phys_bytes += capped;
                                w.phys_bytes = static_cast<uint16_t>(w.phys_bytes + capped);
                            }
                            w.sub_bursts[sec_idx] = new_cb5;
                        }
                    } else {
                        t_done = t_dec + 0.5 * ucie_rt_ns;
                    }
                }
                if (pc.tiny_dbc.enabled()) pc.tiny_dbc.insert(blk512_id);
                return t_done;
            }
            if (timed_phase) {
                double t = arr_ns + ctrl_extra_ns + 0.5 * ucie_rt_ns;
                if (u01(blk512_id ^ (tot_acc * 0x9e3779b9ULL) ^ seed) >= forced_mtc_hit_prob) {
                    hbm_rd_bursts += 1;
                    t = pc.issue_dram(t, (blk512_id << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
                }
                hbm_rd_bursts += static_cast<uint64_t>(cb);
                double t_dram = pc.issue_dram(t, addr, cb, false, row_hits, row_misses, row_conflicts);
                double t_dec = charge_codec(pc, std::max(t_dram, t), 512.0, true);
                if (placement_id == 1) {
                    double ext_x = 16.0;
                    double es = std::max(t_dec, pc.ext_bus_free_ns);
                    pc.ext_bus_free_ns = es + ext_x;
                    t_dec = es + ext_x;
                }
                if (is_wr) {
                    double bg_t = arr_ns + ctrl_extra_ns;
                    charge_codec(pc, bg_t, 512.0, false);
                    hbm_wr_bursts += static_cast<uint64_t>(cb);
                    pc.issue_dram(bg_t, addr, cb, true, row_hits, row_misses, row_conflicts);
                    t_done = t_dec + 0.5 * ucie_rt_ns;
                    uint8_t new_cb5 = sample_512_bursts(blk512_id ^ (tot_wr * 0x517cc1b7ULL));
                    if (new_cb5 > w.sub_bursts[sec_idx]) {
                        int grow = static_cast<int>(new_cb5 - w.sub_bursts[sec_idx]) * 32;
                        int capped = std::min(4096 - static_cast<int>(w.phys_bytes), grow);
                        if (capped > 0) {
                            make_room(set, capped, false, w_idx, arr_ns, true);
                            set.used_phys_bytes += capped;
                            w.phys_bytes = static_cast<uint16_t>(w.phys_bytes + capped);
                        }
                        w.sub_bursts[sec_idx] = new_cb5;
                    }
                } else {
                    t_done = t_dec + 0.5 * ucie_rt_ns;
                }
            }
            if (pc.tiny_dbc.enabled()) pc.tiny_dbc.insert(blk512_id);
            return t_done;
        }

        // ==================== TAG MISS -> SET-DUELING / MISS FILTER ====================
        double tag_probe_ns = probe_miss_tag_lat(arr_ns, addr, tag, set_idx);
        if (k_eff >= 2) {
            uint64_t fkey = (is_64b_base || is_ext_fixed) ? tag : blk512_id;
            if (!miss_filter.check_and_update(fkey, k_eff)) {
                return do_64b_backing_bypass(set, arr_ns, tag_probe_ns, is_wr);
            }
            if (timed_phase) filter_proms++;
        }
        if (use_true_tag && finite_mtc.enabled()) finite_mtc.insert(addr >> 12);

        const int fetch_bytes = is_ext_fixed ? ext_blk_b : (is_64b_base ? 64 : 512);
        update_psel(set.duel_role, fetch_bytes / 64);

        double t_bk_done = arr_ns + backing.rtt_ns + static_cast<double>(fetch_bytes) / backing.bw_gbs;
        if (timed_phase) {
            backing_misses++;
            backing_rd_bytes += static_cast<uint64_t>(fetch_bytes);
            t_bk_done = backing.access(arr_ns, fetch_bytes, false);
        }

        uint8_t new_state = WAY_UNCOMP;
        int need_bytes = fetch_bytes;
        uint8_t init_incomp = 0;
        if (do_comp && is_wr && is_zero) {
            new_state = WAY_ZERO;
            need_bytes = 0;
            if (timed_phase) zero_reclaims++;
        } else if (is_ext_fixed && do_comp) {
            int comp_b = sample_fixed_bytes(tag, 0ULL);
            if (timed_phase) {
                int pc_i = blk_pc_idx(tag, addr, false);
                charge_codec(pcs[pc_i], arr_ns + ctrl_extra_ns, static_cast<double>(ext_blk_b), false);
            }
            if (comp_b < ext_blk_b) {
                new_state = WAY_COMP;
                need_bytes = comp_b;
            } else {
                new_state = WAY_UNCOMP;
                need_bytes = ext_blk_b;
                init_incomp = 1;
            }
        }

        make_room(set, need_bytes, true, -1, arr_ns, false);

        int slot = set.find_free_slot();
        if (slot >= 0) {
            CacheWay &nw = set.ways[slot];
            nw.valid = 1;
            nw.tag = tag;
            nw.lru = ++lru_clock;
            nw.state = new_state;
            nw.phys_bytes = static_cast<uint16_t>(need_bytes);
            nw.valid_mask = sec_bit;
            nw.dirty_mask = is_wr ? sec_bit : 0;
            nw.incomp_bypass = init_incomp;
            for (int s = 0; s < 8; ++s) nw.sub_bursts[s] = 16;
            set.used_phys_bytes += need_bytes;
            set.valid_cnt++;
        }

        if (timed_phase && need_bytes > 0) {
            int pc_i = blk_pc_idx(tag, addr, !is_ext_fixed || new_state == WAY_UNCOMP);
            int inst_b = std::max(1, (need_bytes + 31) / 32);
            hbm_wr_bursts += static_cast<uint64_t>(inst_b);
            pcs[pc_i].issue_dram(arr_ns, addr, inst_b, true, row_hits, row_misses, row_conflicts);
        }
        return t_bk_done + tag_probe_ns + ucie_rt_ns;
    };

    // =========================================================================
    // PASS 0: 3-Epoch Functional Warmup on 100% Stale Pre-Filled Cache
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

    // Reset HBM/Backing timing queues & filter counters after Pass 0 (keep warmed tags & converged PSEL!)
    for (int p = 0; p < N_PC; ++p) pcs[p].init(dbc_512_kb_per_pc);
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

    uint64_t resident_logical_bytes = 0, resident_blks = 0, resident_512_sum = 0;
    for (const auto &s : dc_sets) {
        for (const auto &w : s.ways) {
            if (!w.valid || (w.tag & 0xFFFF00000000ULL) == 0xDEAD00000000ULL) continue;
            resident_blks++;
            if (is_ext_fixed) {
                resident_logical_bytes += static_cast<uint64_t>(ext_blk_b);
            } else if (is_64b_base) {
                resident_logical_bytes += 64ULL;
            } else {
                int pc = popcnt8(w.valid_mask);
                resident_512_sum += static_cast<uint64_t>(pc);
                resident_logical_bytes += static_cast<uint64_t>(pc) * 512ULL;
            }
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
    out->backing_miss_rate_pct = 100.0 * static_cast<double>(backing_misses) / static_cast<double>(acc_denom);
    out->backing_bypass_pct = 100.0 * static_cast<double>(backing_bypasses) / static_cast<double>(acc_denom);
    out->dram_cache_hit_pct = 100.0 - out->backing_miss_rate_pct;
    out->hot_uncomp_hit_pct = 100.0 * static_cast<double>(hit_uncomp) / static_cast<double>(acc_denom);
    out->cold_comp_hit_pct = 100.0 * static_cast<double>(hit_comp) / static_cast<double>(acc_denom);
    out->zero_hit_pct = 100.0 * static_cast<double>(hit_zero) / static_cast<double>(acc_denom);
    out->tiny_dbc_hit_pct = tiny_dbc_lookups ? (100.0 * static_cast<double>(tiny_dbc_hits) / static_cast<double>(tiny_dbc_lookups)) : 0.0;
    out->codec_clk_en_duty_pct = std::min(100.0, 100.0 * codec_busy_ns_sum / (sim_ns * static_cast<double>(N_PC)));
    const double total_hbm_incl_tags_bytes = static_cast<double>(actual_total_phys_bytes) / std::max(0.5, 1.0 - cap_deduct);
    out->eff_resident_bytes_x = static_cast<double>(resident_logical_bytes) / std::max(1.0, total_hbm_incl_tags_bytes);
    out->avg_valid_512b_per_4k = resident_blks ? (static_cast<double>(resident_512_sum) / static_cast<double>(resident_blks)) : 0.0;
    out->psel_after_pass0 = psel_p0;
    out->psel_final = psel;
    out->psel_picked_k_hi = (psel >= 512) ? 1u : 0u;
    out->total_insts = sum_inst;
    out->total_accesses = tot_acc;
    out->total_reads = tot_rd;
    out->total_writes = tot_wr;
    out->backing_misses = backing_misses;
    out->backing_bypasses = backing_bypasses;
    out->filter_promotions = filter_proms;
    out->backing_dirty_evictions = backing_dirty_ev;
    out->backing_clean_evictions = backing_clean_ev;
    out->lazy_compressions = lazy_comps;
    out->lazy_incomp_stamps = lazy_incomp_stamps;
    out->incomp_growth_evictions = incomp_growth_ev;
    out->zero_fill_reclaims = zero_reclaims;
    out->codec_ops = codec_ops;
    out->unique_active_64b_lines = u_64b;
    out->unique_active_512b_blks = u_512b;
    out->cache_total_phys_bytes = actual_total_phys_bytes;
    out->cache_num_sets = static_cast<uint32_t>(n_sets);
    out->mtc_hit_pct = mtc_lookups ? (100.0 * static_cast<double>(mtc_hits) / static_cast<double>(mtc_lookups)) : 0.0;
    out->mtc_lookups = mtc_lookups;
    out->mtc_hits = mtc_hits;
    out->mtc_entries = static_cast<uint32_t>(finite_mtc.total_entries);
    out->tag_hbm_rd_bursts = tag_hbm_rd_bursts;
}

} // extern "C"
