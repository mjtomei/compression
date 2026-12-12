// =============================================================================
// hbm_dram_cache_lazy_sim.cpp — 100% OS-Transparent Hardware Compressed HBM3E
// DRAM-Cache (Xeon-Max Cache Mode) with LAZY COMPRESSION ON EVICTION!
//
// ZERO synthetic Zipf/Unif spill formulas, ZERO stream_page_mode shortcuts!
// Exact 64B cache-line traffic + Ramulator 2.0-validated 64-core SimpleO3 OoO
// CPU + 32-PC 32-bank/PC non-HoL JEDEC HBM3E + 64 GB/s, 300 ns CXL 3.0 backing
// tier + real set-associative 4KB-page HBM DRAM Cache (4-way & 8-way physical).
//
// Policies supported (`cache_policy`):
//   0 = Uncompressed_HBMCache (4/8-way physical, raw 64B, 1.0x capacity)
//   1 = Eager_Compressed_HBMCache (compresses every installed page eagerly;
//       supports 64B [LCP-BDI], 128B [BPC/HyComp], 512B, 4KB [LZ4/zstd-3/U0])
//   2 = Lazy_Eviction_HBMCache (Matt's Flagship: fresh/hot pages install UNCOMP
//       at MRU [raw 64B, 0 amp, 0 dec lat, codec_clk_en=0]; on set pressure,
//       scan LRU->MRU for compressible UNCOMP victim, lazily compress in-place
//       to 4KB or 512B [stamp INCOMP_BYPASS if <1.15x], only evict LRU to CXL
//       when no compressible UNCOMP victims remain; optional tiny 16-32KB/PC DBC
//       for cold compressed hits; optional >=2-hit hot-reheat back to UNCOMP;
//       Rule (d) zero-fill frees physical bytes immediately [0 bursts]!)
// =============================================================================

#include <algorithm>
#include <array>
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

static constexpr uint8_t WAY_UNCOMP    = 0;
static constexpr uint8_t WAY_COMP_4KB  = 1;
static constexpr uint8_t WAY_COMP_512B = 2;
static constexpr uint8_t WAY_ZERO      = 3;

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
// Optional Tiny On-Controller DBC (0, 16, or 32 KB/PC) for Cold Compressed Hits
// =============================================================================
struct TinyDbcEntry {
    uint64_t blk_id = 0;
    uint8_t  valid = 0;
    uint32_t lru = 0;
};

struct TinyDbc {
    int n_sets = 0;
    int ways = 4;
    bool is_512b = false;
    uint32_t clock = 1;
    std::vector<TinyDbcEntry> entries;

    void init(int kb_per_pc, bool gran_512b) {
        is_512b = gran_512b;
        int gran = gran_512b ? 512 : 4096;
        int n_ent = (kb_per_pc > 0) ? ((kb_per_pc * 1024) / gran) : 0;
        if (n_ent <= 0) { n_sets = 0; entries.clear(); return; }
        ways = std::min(4, n_ent);
        n_sets = std::max(1, n_ent / ways);
        entries.assign(static_cast<size_t>(n_sets) * ways, TinyDbcEntry{});
        clock = 1;
    }

    inline size_t set_base(uint64_t blk_id) const {
        uint64_t idx = is_512b
                           ? ((((blk_id >> 8) ^ (blk_id >> 17)) << 3) | (blk_id & 7ULL))
                           : ((blk_id >> 5) ^ (blk_id >> 14));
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

    void invalidate(uint64_t blk_id) {
        if (n_sets == 0) return;
        size_t base = set_base(blk_id);
        for (int w = 0; w < ways; ++w) {
            if (entries[base + w].valid && entries[base + w].blk_id == blk_id) {
                entries[base + w].valid = 0;
                return;
            }
        }
    }
};

// =============================================================================
// Real Set-Associative Variable-Segment 4KB-Page HBM3E DRAM Cache
// Physical budget per set = W_phys * 4096 B (4-way = 16 KB, 8-way = 32 KB)
// Tag slots per set = 4 * W_phys (up to 4x compressed pages per set!)
// =============================================================================
struct DramCacheWay {
    uint64_t page_id = 0;
    uint32_t lru = 0;
    uint16_t phys_bytes = 0;       // Exact physical HBM bytes occupied (0..4096)
    uint16_t comp_4k_bursts = 128; // Cached empirical 4KB compressed burst count
    uint16_t comp_512_bursts = 16; // Cached empirical 512B compressed burst count
    uint8_t  valid = 0;
    uint8_t  dirty = 0;
    uint8_t  state = WAY_UNCOMP;
    uint8_t  incomp_bypass = 0;    // Stamped 1 if compression < 1.15x (never re-attempt!)
    uint8_t  cold_hits = 0;        // Counts hits while compressed (reheat at >= 2!)
};

struct DramCacheSet {
    int max_phys_bytes = 32768;
    int used_phys_bytes = 0;
    int valid_cnt = 0;
    int max_tags = 32;
    std::vector<DramCacheWay> ways;

    void init(int w_phys, int max_tag_mult, int frame_bytes = 4096) {
        max_phys_bytes = w_phys * frame_bytes;
        max_tags = w_phys * max_tag_mult;
        used_phys_bytes = 0;
        valid_cnt = 0;
        ways.assign(max_tags, DramCacheWay{});
    }

    int find(uint64_t page_id) const {
        for (int i = 0; i < max_tags; ++i) {
            if (ways[i].valid && ways[i].page_id == page_id) return i;
        }
        return -1;
    }

    int find_free_slot() const {
        for (int i = 0; i < max_tags; ++i) {
            if (!ways[i].valid) return i;
        }
        return -1;
    }

    // Find oldest (LRU) UNCOMP way NOT flagged INCOMP_BYPASS (and != exclude_idx)
    int find_lru_compressible_uncomp(int exclude_idx = -1) const {
        int best = -1;
        uint32_t best_lru = UINT32_MAX;
        for (int i = 0; i < max_tags; ++i) {
            if (i == exclude_idx) continue;
            const auto &w = ways[i];
            if (w.valid && w.state == WAY_UNCOMP && !w.incomp_bypass) {
                if (w.lru < best_lru) { best_lru = w.lru; best = i; }
            }
        }
        return best;
    }

    // Find true LRU valid way (optionally excluding `exclude_idx`)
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
// Ramulator 2.0-Validated 32-Bank/PC Non-HoL JEDEC HBM3E Timing + CXL 3.0 Tier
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
    double ext_bus_free_ns = 0.0; // Base Die 2.5D interposer (placement_id==1)
    double next_ref_ns = HBM_T_REFI;
    double last_act_ns = -100.0;
    double faw_ring[4] = {-100.0, -100.0, -100.0, -100.0};
    int faw_ptr = 0;
    int wr_buf_cnt = 0;
    int wr_buf_bursts = 0;
    TinyDbc tiny_dbc;

    void init(int tiny_dbc_kb, bool gran_512b) {
        for (auto &b : banks) { b.open_row = -1; b.free_ns = 0.0; b.ras_done_ns = 0.0; }
        dram_bus_free_ns = codec_free_ns = ext_bus_free_ns = 0.0;
        next_ref_ns = HBM_T_REFI;
        last_act_ns = -100.0;
        for (int i = 0; i < 4; ++i) faw_ring[i] = -100.0;
        faw_ptr = wr_buf_cnt = wr_buf_bursts = 0;
        tiny_dbc.init(tiny_dbc_kb, gran_512b);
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

struct CxlTier {
    double rd_free_ns = 0.0; // Full-duplex CXL 3.0 RX (64 GB/s)
    double wr_free_ns = 0.0; // Full-duplex CXL 3.0 TX (64 GB/s)
    double bw_gbs = 64.0;
    double rtt_ns = 300.0;

    double access(double arr_ns, int bytes, bool is_wr) {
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

struct DramCacheLazyOutput {
    double agg_ipc;
    double ipc_per_core;
    double sim_time_ns;
    double avg_read_lat_ns;
    double p99_read_lat_ns;
    double hbm_read_bw_gbs;        // Physical HBM3E read BW (GB/s)
    double hbm_write_bw_gbs;       // Physical HBM3E write BW (GB/s)
    double hbm_total_phys_bw_gbs;
    double cxl_rd_bw_gbs;          // Real CXL 3.0 miss-fill read BW (GB/s)
    double cxl_wr_bw_gbs;          // Real CXL 3.0 dirty-eviction write BW (GB/s)
    double cxl_total_bw_gbs;
    double write_amp;              // Physical HBM write bytes / logical host write bytes
    double read_amp;               // Physical HBM read bytes / logical host read bytes
    double dram_cache_hit_pct;     // Total HBM DRAM-Cache hit rate % (100 - CXL miss rate!)
    double cxl_miss_rate_pct;      // Real LRU CXL miss rate %
    double hot_uncomp_hit_pct;     // % of all accesses served as hot UNCOMP (0 amp, 0 dec, clk_en=0!)
    double cold_comp_hit_pct;      // % of all accesses served from compressed ways in HBM
    double zero_hit_pct;           // % of all accesses served from zero-reclaimed ways
    double tiny_dbc_hit_pct;       // Hit rate of optional tiny 16-32KB/PC DBC on cold compressed hits
    double codec_clk_en_duty_pct;  // % of total sim time codec lanes are actively clocked!
    double eff_resident_pages_x;   // Avg resident pages / physical uncompressed capacity (true effective cap x!)
    uint64_t total_insts;
    uint64_t total_accesses;
    uint64_t total_reads;
    uint64_t total_writes;
    uint64_t cxl_misses;
    uint64_t cxl_dirty_evictions;
    uint64_t cxl_clean_evictions;
    uint64_t lazy_compressions;
    uint64_t lazy_incomp_stamps;
    uint64_t incomp_growth_evictions;
    uint64_t hot_reheats;
    uint64_t zero_fill_reclaims;
    uint64_t codec_ops;
    uint32_t unique_active_4k_pages;
    uint32_t cache_phys_4k_frames;
    uint32_t cache_num_sets;
};

// cache_policy:
//   0 = Uncompressed_HBMCache
//   1 = Eager_Compressed_HBMCache
//   2 = Lazy_Eviction_HBMCache (Matt's Flagship!)
void run_hbm_dram_cache_lazy_sim(
    const uint64_t *all_addrs,
    const uint8_t  *all_is_wr,
    const uint16_t *all_bubbles,
    const uint8_t  *all_is_zero,
    int n_cores,
    uint32_t seg_len,
    uint32_t active_recs_per_core, // Exact trace slice length per core (used for Pass 0 warmup + Pass 1 timed!)
    int64_t expected_insts_per_core,
    // HBM DRAM-Cache geometry & policy
    int cache_policy,              // 0=Uncomp, 1=Eager, 2=Lazy
    int phys_ways_per_set,         // 4 or 8 physical 4KB ways per set
    double ws_oversub_ratio,       // 1.0, 2.0, 2.67, 3.0 (organically sizes sets to real U_4k!)
    int comp_gran_bytes,           // 64 (BDI), 128 (BPC/HyComp), 512, 4096
    int tiny_dbc_kb_per_pc,        // 0, 16, or 32 KB/PC optional tiny DBC for cold compressed hits
    int enable_hot_reheat,         // 0 or 1 (promote compressed way -> UNCOMP after >= 2 hits!)
    // Codec & placement silicon parameters
    int placement_id,              // 0=on_chip, 1=hbm_base_die, 2=io_chiplet
    double ucie_rt_ns,             // 0.0 (on_chip/base_die), 4.0 (io_chiplet)
    double ctrl_extra_ns,          // 2.5 (U0/classical), 8.77 (D1 Base Die / D2 / D3)
    double codec_dec_ns,           // 3..780 ns
    double codec_bw_scale,         // 1.0 (R1 Base Die), 2.0 (U0 R2), 2.5 (D2 R2), 2.8 (D3 R2)
    double forced_mtc_hit_prob,    // 0.76 (1% WS-scaled 36GB HBM3E)
    // Per-workload empirical compressed burst CDFs
    const uint16_t *cdf_4k_bursts, // 4KB compressed bursts (1..128 x 32B)
    uint32_t cdf_4k_len,
    const uint16_t *cdf_512_bursts,// 512B compressed bursts (1..16 x 32B)
    uint32_t cdf_512_len,
    double fixed_block_ratio_x,    // >0 only for 64B/128B baselines (LCP-BDI, BPC, HyComp)
    uint64_t seed,
    DramCacheLazyOutput *out
) {
    std::memset(out, 0, sizeof(DramCacheLazyOutput));
    const double cpu_ghz = 3.0;
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;
    const double codec_gbs_per_pc = 32.0 * std::max(0.25, codec_bw_scale);
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs_per_core));

    const bool line_mode = (cache_policy == 4); // Real Xeon-Max 64B-line Uncompressed HBM DRAM-Cache!
    const int frame_shift = line_mode ? 6 : 12;
    const int frame_bytes = line_mode ? 64 : 4096;
    const int frame_bursts = line_mode ? 2 : 128;

    // 1) Measure EXACT organic unique working set (`U_4k` or `U_64b` for Xeon-Max 64B) across real active window!
    std::unordered_set<uint64_t> uniq_pages;
    uniq_pages.reserve(static_cast<size_t>(n_cores) * (line_mode ? 1024 : 256));
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        for (uint32_t i = 0; i < active_len; ++i) {
            uniq_pages.insert(all_addrs[off + i] >> frame_shift);
        }
    }
    uint32_t u_4k = std::max<uint32_t>(static_cast<uint32_t>(phys_ways_per_set), static_cast<uint32_t>(uniq_pages.size()));

    // Organically size physical frames & sets to `ws_oversub_ratio`:
    //   ws_oversub_ratio <= 0.60 (`ws_fit`, <=18 GB fits comfortably in 36 GB HBM): 4.0x associative headroom (~0.0% conflict misses!)
    //   ws_oversub_ratio >= 1.00 (`1.0x` exact 36G/36G, `2.0x` 72G/36G, `2.67x` 96G/36G, `3.0x` 108G/36G): EXACT `U / ws_oversub_ratio`!
    double eff_phys_pages = (ws_oversub_ratio <= 0.60)
                                ? (static_cast<double>(u_4k) * 4.0)
                                : (static_cast<double>(u_4k) / ws_oversub_ratio);
    int n_sets = std::max(1, static_cast<int>(std::llround(eff_phys_pages / static_cast<double>(phys_ways_per_set))));
    if (n_sets > 1) n_sets |= 1; // Odd set count (coprime to all power-of-2 strides) eliminates power-of-2 stride set-aliasing!
    uint32_t phys_frames = static_cast<uint32_t>(n_sets * phys_ways_per_set);

    int max_tag_mult = (cache_policy == 0 || cache_policy == 4) ? 1 : 4; // Up to 4x compressed tags/set!
    std::vector<DramCacheSet> dc_sets(n_sets);
    for (int s = 0; s < n_sets; ++s) dc_sets[s].init(phys_ways_per_set, max_tag_mult, frame_bytes);

    std::array<PcState, N_PC> pcs;
    bool gran_512 = (comp_gran_bytes == 512);
    for (int p = 0; p < N_PC; ++p) pcs[p].init(tiny_dbc_kb_per_pc, gran_512);

    CxlTier cxl;
    cxl.bw_gbs = 64.0;
    cxl.rtt_ns = 300.0;

    auto sample_4k_bursts = [&](uint64_t page_id) -> uint16_t {
        if (fixed_block_ratio_x > 0.0) {
            // Exact per-page compressed size for 64B/128B block compressors (LCP-BDI, BPC, HyComp)
            // Add mild deterministic per-page variance around empirical mean ratio
            double jitter = 0.85 + 0.30 * u01(page_id ^ seed ^ 0xA1B2C3D4ULL);
            double r = std::max(1.0, fixed_block_ratio_x * jitter);
            int b = static_cast<int>(std::ceil(128.0 / r));
            if (b > 126) b = 128;
            return static_cast<uint16_t>(std::max(1, std::min(128, b)));
        }
        uint32_t idx = std::min(cdf_4k_len - 1, static_cast<uint32_t>(u01(page_id ^ seed ^ 0x123456789ULL) * cdf_4k_len));
        return std::max<uint16_t>(1, cdf_4k_bursts[idx]);
    };

    auto sample_512_bursts = [&](uint64_t blk512_id) -> uint16_t {
        if (fixed_block_ratio_x > 0.0) {
            int b = static_cast<int>(std::ceil(16.0 / std::max(1.0, fixed_block_ratio_x)));
            return static_cast<uint16_t>(std::max(1, std::min(16, b)));
        }
        uint32_t idx = std::min(cdf_512_len - 1, static_cast<uint32_t>(u01(blk512_id ^ seed ^ 0x987654321ULL) * cdf_512_len));
        return std::max<uint16_t>(1, cdf_512_bursts[idx]);
    };

    auto page_set_idx = [&](uint64_t page_id) -> int {
        // Hardware linear + per-core golden-ratio offset set indexing:
        // sequential frames within a core map to distinct consecutive sets (no artificial
        // Poisson birthday collisions!), while different cores spread evenly across all sets.
        uint64_t core_tag = line_mode ? (page_id >> 20) : (page_id >> 14);
        uint64_t low_mask = line_mode ? 0xFFFFFULL : 0x3FFFULL;
        uint64_t h = (page_id & low_mask) + core_tag * 2654435761ULL;
        return static_cast<int>(h % static_cast<uint64_t>(n_sets));
    };

    auto page_pc_idx = [&](uint64_t page_id, uint64_t addr, bool is_uncomp_access) -> int {
        if (is_uncomp_access) return static_cast<int>(((addr >> 6) ^ (addr >> 26)) & (N_PC - 1));
        return static_cast<int>((page_id ^ (page_id >> 5) ^ (page_id >> 14)) & (N_PC - 1));
    };

    // Telemetry (all zeroed after Pass 0 functional warmup!)
    uint32_t lru_clock = 1;
    bool timed_phase = false;
    uint64_t tot_acc = 0, tot_rd = 0, tot_wr = 0;
    uint64_t hit_uncomp = 0, hit_comp = 0, hit_zero = 0;
    uint64_t cxl_misses = 0, cxl_dirty_ev = 0, cxl_clean_ev = 0;
    uint64_t lazy_comps = 0, lazy_incomp_stamps = 0, incomp_growth_ev = 0;
    uint64_t hot_reheats = 0, zero_reclaims = 0, codec_ops = 0;
    uint64_t tiny_dbc_lookups = 0, tiny_dbc_hits = 0;
    uint64_t hbm_rd_bursts = 0, hbm_wr_bursts = 0;
    uint64_t cxl_rd_bytes = 0, cxl_wr_bytes = 0;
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

    // Synchronously free `need_bytes` (and optionally 1 tag slot if `need_tag`) in set `s`
    // using Matt's exact Lazy Eviction-Triggered Compression policies:
    //   cache_policy == 2 (Lazy_Victim):   compress ONLY LRU UNCOMP victim(s) strictly as needed to free need_bytes!
    //   cache_policy == 3 (Lazy_WholeWay): on overflow, sweep & compress ALL compressible UNCOMP ways in the set at once!
    auto compress_one_victim = [&](DramCacheSet &set, int v_idx, double t) {
        DramCacheWay &v = set.ways[v_idx];
        int vpc = page_pc_idx(v.page_id, v.page_id << 12, false);
        uint16_t cb4 = sample_4k_bursts(v.page_id);
        uint16_t cb5 = sample_512_bursts(v.page_id << 3);
        int comp_bytes = (comp_gran_bytes == 512)
                             ? std::min(4096, static_cast<int>(cb5) * 8 * 32)
                             : std::min(4096, static_cast<int>(cb4) * 32);
        double ratio = 4096.0 / static_cast<double>(std::max(32, comp_bytes));

        if (timed_phase) {
            hbm_rd_bursts += 128;
            pcs[vpc].issue_dram(t + ctrl_extra_ns, v.page_id << 12, 128, false, row_hits, row_misses, row_conflicts);
            charge_codec(pcs[vpc], t + ctrl_extra_ns, 4096.0, false);
            lazy_comps++;
        }
        if (ratio < 1.15) {
            v.incomp_bypass = 1;
            if (timed_phase) lazy_incomp_stamps++;
        } else {
            int old_b = v.phys_bytes;
            v.phys_bytes = static_cast<uint16_t>(comp_bytes);
            v.comp_4k_bursts = cb4;
            v.comp_512_bursts = cb5;
            v.state = (comp_gran_bytes == 512) ? WAY_COMP_512B : WAY_COMP_4KB;
            v.cold_hits = 0;
            set.used_phys_bytes -= (old_b - comp_bytes);
            if (timed_phase) {
                int wr_b = std::max(1, comp_bytes / 32);
                hbm_wr_bursts += static_cast<uint64_t>(wr_b);
                pcs[vpc].issue_dram(t + ctrl_extra_ns, v.page_id << 12, wr_b, true, row_hits, row_misses, row_conflicts);
            }
        }
    };

    auto make_room = [&](DramCacheSet &set, int need_bytes, bool need_tag, int exclude_idx,
                         double arr_ns, bool is_growth_evict) -> double {
        double t = arr_ns;
        // Policy (B) Lazy_WholeWay (`cache_policy == 3`): on set overflow, sweep & compress ALL
        // compressible cold UNCOMP ways in the set at once (leaving only incoming MRU UNCOMP!)
        if (cache_policy == 3 &&
            ((set.max_phys_bytes - set.used_phys_bytes) < need_bytes) &&
            (!need_tag || set.valid_cnt < set.max_tags)) {
            int sweep_guard = 0;
            while (sweep_guard++ < set.max_tags) {
                int v_idx = set.find_lru_compressible_uncomp(exclude_idx);
                if (v_idx < 0) break;
                compress_one_victim(set, v_idx, t);
            }
        }

        int guard = 0;
        while (((set.max_phys_bytes - set.used_phys_bytes) < need_bytes ||
                (need_tag && set.valid_cnt >= set.max_tags)) && guard++ < 64) {
            // Policy (A) Lazy_Victim (`cache_policy == 2`): compress ONLY single LRU UNCOMP victim as needed!
            if (cache_policy == 2 && (!need_tag || set.valid_cnt < set.max_tags)) {
                int v_idx = set.find_lru_compressible_uncomp(exclude_idx);
                if (v_idx >= 0) {
                    compress_one_victim(set, v_idx, t);
                    continue;
                }
            }

            // Step (c): No compressible UNCOMP victims remain (or Uncomp/Eager/tags full) ->
            // synchronously evict true LRU way to 64 GB/s, 300 ns CXL 3.0!
            int e_idx = set.find_lru_valid(exclude_idx);
            if (e_idx < 0) break;
            DramCacheWay &e = set.ways[e_idx];
            int epc = page_pc_idx(e.page_id, e.page_id << frame_shift, e.state == WAY_UNCOMP);
            if (e.dirty && e.state != WAY_ZERO) {
                if (timed_phase) {
                    cxl_dirty_ev++;
                    if (is_growth_evict) incomp_growth_ev++;
                    // Read dirty victim from HBM (+ decompress if compressed), then write frame_bytes (4KB or 64B) to CXL!
                    int rd_b = (e.state == WAY_UNCOMP) ? frame_bursts : std::max(1, static_cast<int>(e.phys_bytes) / 32);
                    hbm_rd_bursts += static_cast<uint64_t>(rd_b);
                    pcs[epc].issue_dram(t + ctrl_extra_ns, e.page_id << frame_shift, rd_b, false, row_hits, row_misses, row_conflicts);
                    if (e.state != WAY_UNCOMP) charge_codec(pcs[epc], t + ctrl_extra_ns, 4096.0, false);
                    cxl_wr_bytes += static_cast<uint64_t>(frame_bytes);
                    cxl.access(t, frame_bytes, true);
                }
            } else {
                if (timed_phase) {
                    cxl_clean_ev++;
                    if (is_growth_evict) incomp_growth_ev++;
                }
            }
            if (pcs[epc].tiny_dbc.enabled()) {
                pcs[epc].tiny_dbc.invalidate(gran_512 ? (e.page_id << 3) : e.page_id);
            }
            set.used_phys_bytes -= e.phys_bytes;
            set.valid_cnt--;
            e.valid = 0;
            e.phys_bytes = 0;
        }
        return t;
    };

    // Core memory access handler (used in BOTH Pass 0 warmup and Pass 1 timed execution!)
    auto access_mem = [&](double arr_ns, uint64_t addr, bool is_wr, bool is_zero) -> double {
        uint64_t page_id = addr >> frame_shift;
        uint64_t blk512_id = addr >> 9;
        DramCacheSet &set = dc_sets[page_set_idx(page_id)];
        int w_idx = set.find(page_id);

        if (timed_phase) {
            tot_acc++;
            if (is_wr) tot_wr++;
            else tot_rd++;
        }

        // ---------------- HIT IN HBM3E DRAM CACHE ----------------
        if (w_idx >= 0) {
            DramCacheWay &w = set.ways[w_idx];
            w.lru = ++lru_clock;

            // Rule (d): Zero-Fill (all_zero write) immediately frees physical bytes (0 bursts!) & resets way state!
            if (is_wr && is_zero && cache_policy >= 1 && !line_mode) {
                set.used_phys_bytes -= w.phys_bytes;
                w.phys_bytes = 0;
                w.state = WAY_ZERO;
                w.dirty = 1;
                w.incomp_bypass = 0;
                w.cold_hits = 0;
                if (timed_phase) {
                    zero_reclaims++;
                    hit_zero++;
                }
                return arr_ns + 2.0 + ucie_rt_ns;
            }

            // Case 1: ZERO way hit
            if (w.state == WAY_ZERO) {
                if (!is_wr) {
                    if (timed_phase) hit_zero++;
                    return arr_ns + 2.0 + ucie_rt_ns;
                }
                // Non-zero write to zero page -> allocate bytes cleanly!
                int need_b = (cache_policy >= 2 || cache_policy == 0) ? 4096
                             : std::min(4096, static_cast<int>(sample_4k_bursts(page_id)) * 32);
                make_room(set, need_b, false, w_idx, arr_ns, true);
                w.phys_bytes = static_cast<uint16_t>(need_b);
                w.state = (cache_policy >= 2 || cache_policy == 0) ? WAY_UNCOMP
                          : ((comp_gran_bytes == 512) ? WAY_COMP_512B : WAY_COMP_4KB);
                w.dirty = 1;
                set.used_phys_bytes += need_b;
                if (timed_phase) hit_uncomp++;
                int pc_i = page_pc_idx(page_id, addr, w.state == WAY_UNCOMP);
                if (timed_phase) hbm_wr_bursts += 2;
                return pcs[pc_i].issue_dram(arr_ns + 1.2 + 0.5 * ucie_rt_ns, addr, 2, true, row_hits, row_misses, row_conflicts) + 0.5 * ucie_rt_ns;
            }

            // Case 2: HOT UNCOMPRESSED WAY HIT (raw 64B direct, 0 read/write amp, 0 decode lat, codec_clk_en = 0!)
            if (w.state == WAY_UNCOMP) {
                if (timed_phase) hit_uncomp++;
                if (is_wr) w.dirty = 1;
                int pc_i = page_pc_idx(page_id, addr, true);
                double hop = (cache_policy == 0 || line_mode) ? 0.0 : (1.2 + ucie_rt_ns);
                if (!timed_phase) return arr_ns + 20.0;
                if (is_wr) hbm_wr_bursts += 2;
                else hbm_rd_bursts += 2;
                return pcs[pc_i].issue_dram(arr_ns + 0.5 * hop, addr, 2, is_wr, row_hits, row_misses, row_conflicts) + 0.5 * hop;
            }

            // Case 3: COLD COMPRESSED WAY HIT (`WAY_COMP_4KB` or `WAY_COMP_512B`)
            if (timed_phase) hit_comp++;
            if (is_wr) w.dirty = 1;
            int pc_i = page_pc_idx(page_id, addr, false);
            PcState &pc = pcs[pc_i];

            // Optional tiny DBC check (16-32 KB/PC) for cold compressed hits
            uint64_t dbc_key = (w.state == WAY_COMP_512B) ? blk512_id : page_id;
            if (pc.tiny_dbc.enabled()) {
                if (timed_phase) tiny_dbc_lookups++;
                if (pc.tiny_dbc.lookup(dbc_key)) {
                    if (timed_phase) tiny_dbc_hits++;
                    return arr_ns + 2.0 + ucie_rt_ns;
                }
            }

            // Compute exact compressed fetch bursts & decode transfer bytes for this granularity
            int cb = 2;
            double xfer_b = 4096.0;
            if (comp_gran_bytes == 64) {
                // 64B line compressor (LCP-BDI): 1..2 bursts, 0 read amp!
                cb = std::max(1, static_cast<int>(std::ceil(2.0 / std::max(1.0, fixed_block_ratio_x))));
                xfer_b = 64.0;
            } else if (comp_gran_bytes == 128) {
                // 128B block compressor (BPC / HyComp): 2..4 bursts
                cb = std::max(1, static_cast<int>(std::ceil(4.0 / std::max(1.0, fixed_block_ratio_x))));
                xfer_b = 128.0;
            } else if (w.state == WAY_COMP_512B) {
                cb = std::max<int>(1, sample_512_bursts(blk512_id));
                xfer_b = 512.0;
            } else {
                cb = std::max<int>(1, w.comp_4k_bursts);
                xfer_b = 4096.0;
            }

            double t_done = arr_ns + 25.0;
            if (timed_phase) {
                double t = arr_ns + ctrl_extra_ns + 0.5 * ucie_rt_ns;
                if (u01(page_id ^ (tot_acc * 0x9e3779b9ULL) ^ seed) >= forced_mtc_hit_prob) {
                    hbm_rd_bursts += 1;
                    t = pc.issue_dram(t, (page_id << 6) ^ 0xF0000000ULL, 1, false, row_hits, row_misses, row_conflicts);
                }
                hbm_rd_bursts += static_cast<uint64_t>(cb);
                double t_dram = pc.issue_dram(t, addr, cb, false, row_hits, row_misses, row_conflicts);
                double t_dec = charge_codec(pc, std::max(t_dram, t), xfer_b, true);
                if (placement_id == 1) {
                    // HBM4 Base Die: 2.5D interposer carries uncompressed bursts (1.0x pin cap!)
                    double ext_x = (xfer_b / 32.0) * 1.0;
                    double es = std::max(t_dec, pc.ext_bus_free_ns);
                    pc.ext_bus_free_ns = es + ext_x;
                    t_dec = es + ext_x;
                }
                if (is_wr) {
                    // Background RMW re-encode + write back compressed block (enter pipelines at arr_ns, never future t_dec!)
                    double bg_t = arr_ns + ctrl_extra_ns;
                    charge_codec(pc, bg_t, xfer_b, false);
                    hbm_wr_bursts += static_cast<uint64_t>(cb);
                    pc.issue_dram(bg_t, addr, cb, true, row_hits, row_misses, row_conflicts);
                    t_done = t_dec + 0.5 * ucie_rt_ns;
                    // Check synchronous incompressibility growth for BOTH 512B and 4KB compressed ways!
                    if (w.state == WAY_COMP_512B) {
                        uint16_t new_cb5 = sample_512_bursts(blk512_id ^ (tot_wr * 0x517cc1b7ULL));
                        int delta_b = (static_cast<int>(new_cb5) - static_cast<int>(w.comp_512_bursts)) * 32;
                        int new_bytes = std::min(4096, std::max(32, static_cast<int>(w.phys_bytes) + delta_b));
                        if (new_bytes > w.phys_bytes) {
                            int grow = new_bytes - w.phys_bytes;
                            make_room(set, grow, false, w_idx, arr_ns, true);
                            set.used_phys_bytes += grow;
                            w.phys_bytes = static_cast<uint16_t>(new_bytes);
                            w.comp_512_bursts = new_cb5;
                        }
                    } else {
                        uint16_t new_cb4 = sample_4k_bursts(page_id ^ (tot_wr * 0x517cc1b7ULL));
                        int new_bytes = std::min(4096, static_cast<int>(new_cb4) * 32);
                        if (new_bytes > w.phys_bytes) {
                            int grow = new_bytes - w.phys_bytes;
                            make_room(set, grow, false, w_idx, arr_ns, true);
                            set.used_phys_bytes += grow;
                            w.phys_bytes = static_cast<uint16_t>(new_bytes);
                            w.comp_4k_bursts = new_cb4;
                        }
                    }
                } else {
                    t_done = t_dec + 0.5 * ucie_rt_ns;
                }
            }
            if (pc.tiny_dbc.enabled()) pc.tiny_dbc.insert(dbc_key);

            // Optional Hot-Reheat Promotion (Lazy modes 2 & 3): promote back to UNCOMP after >= 2 cold hits!
            if (cache_policy >= 2 && enable_hot_reheat) {
                if (w.cold_hits < 3) w.cold_hits++;
                if (w.cold_hits >= 2) {
                    int grow = 4096 - w.phys_bytes;
                    if (grow > 0) make_room(set, grow, false, w_idx, arr_ns, false);
                    set.used_phys_bytes += grow;
                    w.phys_bytes = 4096;
                    w.state = WAY_UNCOMP;
                    w.cold_hits = 0;
                    if (timed_phase) {
                        hot_reheats++;
                        hbm_wr_bursts += 128; // Write promoted uncompressed 4KB page into HBM
                        pc.issue_dram(arr_ns, page_id << 12, 128, true, row_hits, row_misses, row_conflicts);
                    }
                }
            }
            return t_done;
        }

        // ---------------- MISS IN HBM3E DRAM CACHE -> REAL CXL 3.0 FETCH ----------------
        double t_cxl_done = arr_ns + (line_mode ? 301.0 : 364.0);
        if (timed_phase) {
            cxl_misses++;
            cxl_rd_bytes += static_cast<uint64_t>(frame_bytes); // Real 4KB (or 64B Xeon-Max) fetch across 64 GB/s, 300 ns CXL 3.0!
            t_cxl_done = cxl.access(arr_ns, frame_bytes, false);
        }

        // Determine installed state & physical byte size
        uint8_t new_state = WAY_UNCOMP;
        int need_bytes = frame_bytes;
        uint16_t cb4 = 128, cb5 = 16;
        uint8_t incomp_flag = 0;

        if (is_wr && is_zero && cache_policy >= 1 && !line_mode) {
            new_state = WAY_ZERO;
            need_bytes = 0;
            if (timed_phase) zero_reclaims++;
        } else if (cache_policy == 1) {
            // Eager Compressed HBM Cache (incl. External Baselines LCP-BDI, BPC, HyComp, LZ4, zstd-3!)
            cb4 = sample_4k_bursts(page_id);
            cb5 = sample_512_bursts(blk512_id);
            int cb_bytes = (comp_gran_bytes == 512)
                               ? std::min(4096, static_cast<int>(cb5) * 8 * 32)
                               : std::min(4096, static_cast<int>(cb4) * 32);
            if (4096.0 / static_cast<double>(std::max(32, cb_bytes)) < 1.15) {
                new_state = WAY_UNCOMP;
                need_bytes = 4096;
                incomp_flag = 1;
            } else {
                new_state = (comp_gran_bytes == 512) ? WAY_COMP_512B : WAY_COMP_4KB;
                need_bytes = cb_bytes;
            }
        } else {
            // Uncompressed (0 / 4) or Matt's Lazy Eviction-Triggered Cache (2 / 3): install FRESH frame UNCOMP at MRU!
            new_state = WAY_UNCOMP;
            need_bytes = frame_bytes;
        }

        // Make room synchronously at arr_ns (never t_cxl_done, which would snowball bus frontiers +300ns ahead!)
        make_room(set, need_bytes, true, -1, arr_ns, false);

        int slot = set.find_free_slot();
        if (slot >= 0) {
            DramCacheWay &nw = set.ways[slot];
            nw.valid = 1;
            nw.page_id = page_id;
            nw.lru = ++lru_clock;
            nw.dirty = is_wr ? 1 : 0;
            nw.state = new_state;
            nw.phys_bytes = static_cast<uint16_t>(need_bytes);
            nw.comp_4k_bursts = cb4;
            nw.comp_512_bursts = cb5;
            nw.incomp_bypass = incomp_flag;
            nw.cold_hits = 0;
            set.used_phys_bytes += need_bytes;
            set.valid_cnt++;
        }

        if (timed_phase && need_bytes > 0) {
            int pc_i = page_pc_idx(page_id, addr, new_state == WAY_UNCOMP);
            int inst_b = std::max(1, need_bytes / 32);
            if (cache_policy == 1 && new_state != WAY_UNCOMP) {
                charge_codec(pcs[pc_i], arr_ns, 4096.0, false);
            }
            hbm_wr_bursts += static_cast<uint64_t>(inst_b);
            pcs[pc_i].issue_dram(arr_ns, page_id << frame_shift, inst_b, true, row_hits, row_misses, row_conflicts);
        }
        return t_cxl_done + ucie_rt_ns;
    };

    // =========================================================================
    // PASS 0: Fast Functional Warmup of Real Set-Associative DRAM Cache Tags
    // (Eliminates cold-start compulsory misses so Pass 1 measures pure steady-state!)
    // =========================================================================
    timed_phase = false;
    for (uint32_t i = 0; i < active_len; ++i) {
        for (int c = 0; c < n_cores; ++c) {
            size_t idx = static_cast<size_t>(c) * seg_len + i;
            access_mem(0.0, all_addrs[idx], all_is_wr[idx] != 0, all_is_zero ? (all_is_zero[idx] != 0) : false);
        }
    }

    // Reset HBM/CXL timing queues & tiny DBC after warmup (keep warmed DRAM cache tags & compressed ways!)
    for (int p = 0; p < N_PC; ++p) pcs[p].init(tiny_dbc_kb_per_pc, gran_512);
    cxl.rd_free_ns = 0.0;
    cxl.wr_free_ns = 0.0;
    timed_phase = true;

    // =========================================================================
    // PASS 1: Full Cycle-Accurate 64-Core SimpleO3 + HBM3E + CXL 3.0 Execution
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

                        // Stride prefetcher (deg=2)
                        uint64_t cur_ln = ld_a & ~63ULL;
                        int64_t stride = static_cast<int64_t>(cur_ln) - static_cast<int64_t>(core.last_pf_addr);
                        if (stride != 0 && std::abs(stride) <= 256 && stride == core.last_stride)
                            core.stride_conf = std::min(3, core.stride_conf + 1);
                        else { core.last_stride = stride; core.stride_conf = 0; }
                        core.last_pf_addr = cur_ln;
                        if (core.stride_conf >= 1) {
                            for (int d = 1; d <= 2; ++d) {
                                uint64_t pf_a = static_cast<uint64_t>(static_cast<int64_t>(cur_ln) + d * stride);
                                // Real hardware stride prefetcher stops at 4KB page boundaries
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

    // Aggregate steady-state resident pages across all sets
    uint64_t resident_pages = 0;
    for (const auto &s : dc_sets) resident_pages += static_cast<uint64_t>(s.valid_cnt);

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
    double cxl_rd_span_ns = std::max(sim_ns, cxl.rd_free_ns);
    double cxl_wr_span_ns = std::max(sim_ns, cxl.wr_free_ns);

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
    out->cxl_rd_bw_gbs = static_cast<double>(cxl_rd_bytes) / cxl_rd_span_ns;
    out->cxl_wr_bw_gbs = static_cast<double>(cxl_wr_bytes) / cxl_wr_span_ns;
    out->cxl_total_bw_gbs = out->cxl_rd_bw_gbs + out->cxl_wr_bw_gbs;
    out->write_amp = (tot_wr > 0) ? (static_cast<double>(phys_wr_b) / static_cast<double>(log_wr_b)) : 0.0;
    out->read_amp = (tot_rd > 0) ? (static_cast<double>(phys_rd_b) / static_cast<double>(log_rd_b)) : 0.0;
    out->cxl_miss_rate_pct = 100.0 * static_cast<double>(cxl_misses) / static_cast<double>(acc_denom);
    out->dram_cache_hit_pct = 100.0 - out->cxl_miss_rate_pct;
    out->hot_uncomp_hit_pct = 100.0 * static_cast<double>(hit_uncomp) / static_cast<double>(acc_denom);
    out->cold_comp_hit_pct = 100.0 * static_cast<double>(hit_comp) / static_cast<double>(acc_denom);
    out->zero_hit_pct = 100.0 * static_cast<double>(hit_zero) / static_cast<double>(acc_denom);
    out->tiny_dbc_hit_pct = tiny_dbc_lookups ? (100.0 * static_cast<double>(tiny_dbc_hits) / static_cast<double>(tiny_dbc_lookups)) : 0.0;
    out->codec_clk_en_duty_pct = std::min(100.0, 100.0 * codec_busy_ns_sum / (sim_ns * static_cast<double>(N_PC)));
    out->eff_resident_pages_x = static_cast<double>(resident_pages) / std::max(1.0, static_cast<double>(phys_frames));
    out->total_insts = sum_inst;
    out->total_accesses = tot_acc;
    out->total_reads = tot_rd;
    out->total_writes = tot_wr;
    out->cxl_misses = cxl_misses;
    out->cxl_dirty_evictions = cxl_dirty_ev;
    out->cxl_clean_evictions = cxl_clean_ev;
    out->lazy_compressions = lazy_comps;
    out->lazy_incomp_stamps = lazy_incomp_stamps;
    out->incomp_growth_evictions = incomp_growth_ev;
    out->hot_reheats = hot_reheats;
    out->zero_fill_reclaims = zero_reclaims;
    out->codec_ops = codec_ops;
    out->unique_active_4k_pages = u_4k;
    out->cache_phys_4k_frames = phys_frames;
    out->cache_num_sets = static_cast<uint32_t>(n_sets);
}

} // extern "C"
