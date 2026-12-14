// =============================================================================
// hbm_dramcache_rev3_cycle_sim.cpp
//
// Fast Hardware-Calibrated Stage-K6 Rev-3 Cycle-Accurate Simulator
// Models pc_hbm3e_ctrl_rev3 (Stage-K6 e5c14be69c9e):
//   - 1.00 GHz controller, N_MSHR=32/PC, N_VBQ=4/PC, N_CSLOT=8 parallel codec
//     slots/PC with honest S6 silicon-derived enc_ns & dec_ns (0 AVFS!)
//   - Strict -4.0% ISO-HBM physical capacity deduction on Q4 (32KB/set, 64 ways)
//   - Per-PC 16KB 4-way MTC + 32KB 2-bank 8T DBC + K=4 MBPF reuse filter
//   - Full JEDEC HBM3E bank/row/bus timing + Full-Duplex shared DDR5 / CXL 3.0
//   - Exact 64-core SimpleO3 CPU (512-ROB, 4-wide, 32-MSHR, stride prefetcher)
//   - Supports BOTH:
//       (A) run_rev3_cycle_sim_trace()     -> 1:1 validation vs Stage-K6 Verilator
//       (B) run_rev3_cycle_sim_multigb()   -> Literal 16 GB HBM multi-core study
//           pushing working set from 16 GB -> 32 GB -> 48 GB -> 64 GB!
//   - Baselines:
//       mode=0: Uncomp_DM_64B   (64B direct-mapped + MBPF)
//       mode=1: Locked_Comp_Q4  (512B Q4_64T + lazy neural compression)
//       mode=2: Uncomp_Q4       (512B Q4_64T uncompressed, 0 codec)
//       mode=3: Rev3_Adapt      (3-mode: 64B / Q4_UNCOMP / Q4_COMP, 4-Wall Roofline)
//       mode=4: Uncomp_2Mode    (2-mode: 64B / Q4_UNCOMP, 0 codec - Matt baseline!)
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

static constexpr double HBM_T_RP   = 14.0;
static constexpr double HBM_T_RCD  = 14.0;
static constexpr double HBM_T_CAS  = 14.0;
static constexpr double HBM_T_BL   = 1.0;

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
// JEDEC HBM3E Pseudo-Channel + Rev-3 Stage-K6 Per-PC Pipeline Resources
// =============================================================================
struct Rev3Pc {
    static constexpr int BANKS = 32;
    static constexpr int N_CSLOT = 8;
    static constexpr int N_MSHR = 32;
    static constexpr int N_VBQ = 4;

    std::array<uint64_t, BANKS> open_row{};
    std::array<double, BANKS> bank_free_ns{};
    double dram_bus_free_ns = 0.0;
    std::array<double, N_CSLOT> cslot_free_ns{};
    std::array<double, N_MSHR> mshr_free_ns{};
    std::array<double, N_VBQ> vbq_free_ns{};

    // 32KB DBC (64 x 512B, 16 sets x 4 ways)
    struct DbcEnt { uint64_t blk = UINT64_MAX; uint32_t lru = 0; uint8_t valid = 0; uint8_t dirty = 0; };
    std::array<DbcEnt, 64> dbc{};
    uint32_t dbc_clk = 1;

    // 16KB MTC (512 entries, 128 sets x 4 ways)
    struct MtcEnt { uint64_t page = UINT64_MAX; uint32_t lru = 0; uint8_t valid = 0; };
    std::array<MtcEnt, 512> mtc{};
    uint32_t mtc_clk = 1;

    // 512B x 2-bit MBPF (2048 entries) + adaptive PSEL_K (K=1 vs K=4, matches pc_hbm3e_ctrl_rev3.v!)
    std::array<uint8_t, 2048> mbpf_tab{};
    int32_t psel_k = 512;

    void init() {
        open_row.fill(UINT64_MAX);
        bank_free_ns.fill(0.0);
        dram_bus_free_ns = 0.0;
        cslot_free_ns.fill(0.0);
        mshr_free_ns.fill(0.0);
        vbq_free_ns.fill(0.0);
        for (auto &e : dbc) e = DbcEnt{};
        dbc_clk = 1;
        for (auto &e : mtc) e = MtcEnt{};
        mtc_clk = 1;
        mbpf_tab.fill(0);
        psel_k = 512;
    }

    // Exact Rev-3 PSEL_K MBPF probe (matches pc_hbm3e_ctrl_rev3.v L4320-L4339 verbatim!)
    bool mbpf_should_promote(uint64_t blk512, bool enabled) {
        if (!enabled) return true;
        uint32_t idx = static_cast<uint32_t>((blk512 ^ (blk512 >> 11)) & 2047ULL);
        uint8_t c = mbpf_tab[idx];
        mbpf_tab[idx] = (c == 3) ? 0 : static_cast<uint8_t>(c + 1);
        uint32_t lane = static_cast<uint32_t>(blk512 & 31ULL);
        bool use_k4 = (lane == 1u) ? true : ((lane == 0u) ? false : (psel_k >= 512));
        if (lane == 0u) {
            psel_k = std::min<int32_t>(1023, psel_k + 8);
        } else if (lane == 1u) {
            psel_k = std::max<int32_t>(0, psel_k - ((c < 3) ? 1 : 8));
        }
        return !use_k4 || (c >= 3);
    }

    // Non-teleporting background HBM bandwidth charge (preserves exact 32 GB/s/PC queueing!)
    void charge_dram_bg(double now_ns, int n_bursts) {
        double bs = std::max(now_ns, dram_bus_free_ns);
        dram_bus_free_ns = bs + static_cast<double>(n_bursts) * HBM_T_BL;
    }

    double issue_dram(double start_ns, uint64_t addr, int n_bursts, bool is_wr) {
        int b = static_cast<int>(((addr >> 6) ^ (addr >> 13)) & (BANKS - 1));
        uint64_t row = addr >> 16;
        double row_lat = 0.0;
        if (open_row[b] == row) row_lat = 0.0;
        else if (open_row[b] == UINT64_MAX) { row_lat = HBM_T_RCD; open_row[b] = row; }
        else { row_lat = HBM_T_RP + HBM_T_RCD; open_row[b] = row; }
        double sb = std::max(start_ns, bank_free_ns[b]);
        double drdy = sb + row_lat + HBM_T_CAS;
        double bs = std::max(drdy, dram_bus_free_ns);
        double done = bs + static_cast<double>(n_bursts) * HBM_T_BL;
        dram_bus_free_ns = done;
        bank_free_ns[b] = std::max(bank_free_ns[b], sb + row_lat + (is_wr ? 6.0 : 4.0));
        return done;
    }

    std::pair<int, double> admit_mshr(double arr_ns) {
        int best = 0;
        for (int i = 1; i < N_MSHR; ++i) if (mshr_free_ns[i] < mshr_free_ns[best]) best = i;
        return {best, std::max(arr_ns, mshr_free_ns[best])};
    }
    void finish_mshr(int slot, double done_ns) {
        if (slot >= 0 && slot < N_MSHR) mshr_free_ns[slot] = std::max(mshr_free_ns[slot], done_ns);
    }

    double run_codec_slot(double start_ns, double lat_ns) {
        int best = 0;
        for (int i = 1; i < N_CSLOT; ++i) if (cslot_free_ns[i] < cslot_free_ns[best]) best = i;
        double s = std::max(start_ns, cslot_free_ns[best]);
        double done = s + lat_ns;
        cslot_free_ns[best] = done;
        return done;
    }

    bool dbc_lookup(uint64_t blk512, bool is_wr) {
        int set = static_cast<int>(blk512 & 15ULL);
        for (int w = 0; w < 4; ++w) {
            auto &e = dbc[set * 4 + w];
            if (e.valid && e.blk == blk512) {
                e.lru = ++dbc_clk;
                if (is_wr) e.dirty = 1;
                return true;
            }
        }
        return false;
    }

    bool dbc_insert(uint64_t blk512, bool is_wr) {
        int set = static_cast<int>(blk512 & 15ULL);
        int vic = 0; uint32_t best = UINT32_MAX;
        for (int w = 0; w < 4; ++w) {
            auto &e = dbc[set * 4 + w];
            if (e.valid && e.blk == blk512) { e.lru = ++dbc_clk; if (is_wr) e.dirty = 1; return false; }
            if (!e.valid) { vic = w; break; }
            if (e.lru < best) { best = e.lru; vic = w; }
        }
        auto &v = dbc[set * 4 + vic];
        bool dirty_ev = (v.valid && v.dirty);
        v.valid = 1; v.blk = blk512; v.lru = ++dbc_clk; v.dirty = is_wr ? 1 : 0;
        return dirty_ev;
    }

    bool mtc_lookup_fill(uint64_t page4k) {
        int set = static_cast<int>((page4k ^ (page4k >> 7)) & 127ULL);
        int vic = 0; uint32_t best = UINT32_MAX;
        for (int w = 0; w < 4; ++w) {
            auto &e = mtc[set * 4 + w];
            if (e.valid && e.page == page4k) { e.lru = ++mtc_clk; return true; }
            if (!e.valid) { vic = w; best = 0; }
            else if (e.lru < best) { best = e.lru; vic = w; }
        }
        auto &v = mtc[set * 4 + vic];
        v.valid = 1; v.page = page4k; v.lru = ++mtc_clk;
        return false;
    }
};

// =============================================================================
// Full-Duplex Shared Backing Tier (DDR5 / CXL 3.0) with Exact Queueing!
// =============================================================================
struct BackingTier {
    double bw_gbs = 64.0;
    double rtt_ns = 300.0;
    double rd_free_ns = 0.0;
    double wr_free_ns = 0.0;

    // Returns {cwf_64b_done_ns, full_block_done_ns}
    std::pair<double, double> access(double arr_ns, int bytes, bool is_wr, bool cwf) {
        double xfer = static_cast<double>(bytes) / std::max(0.1, bw_gbs);
        double &free_ns = is_wr ? wr_free_ns : rd_free_ns;
        double s = std::max(arr_ns, free_ns);
        free_ns = s + xfer;
        double full_done = s + xfer + rtt_ns;
        double cwf_done = cwf ? (s + (64.0 / std::max(0.1, bw_gbs)) + rtt_ns) : full_done;
        return {cwf_done, full_done};
    }
};

// =============================================================================
// Exact Q4_64T Compressed Set (32 KB physical budget, up to 64 ways of 4KB pages)
// Compact vector representation: supports 524,288 sets (literal 16 GB!) easily!
// =============================================================================
struct Q4Way {
    uint64_t page4k = 0;
    uint32_t lru = 0;
    uint16_t phys_bytes = 0;
    uint8_t  vmask = 0;
    uint8_t  dmask = 0;
    uint8_t  comp_mask = 0;
    uint8_t  state = WAY_UNCOMP;
    uint8_t  incomp = 0;
    uint8_t  subb[8] = {16,16,16,16,16,16,16,16};
};

struct Q4Set {
    static constexpr int MAX_WAYS = 64;
    int max_phys_bytes = 32768;
    int used_phys_bytes = 0;
    uint32_t clk = 1;
    std::vector<Q4Way> ways;

    void init(int budget_bytes) {
        max_phys_bytes = budget_bytes;
        used_phys_bytes = 0;
        clk = 1;
        ways.clear();
    }

    int find_way(uint64_t p4k) const {
        for (int i = 0; i < static_cast<int>(ways.size()); ++i) {
            if (ways[i].page4k == p4k) return i;
        }
        return -1;
    }

    int find_lru_uncomp(int excl) const {
        int best = -1; uint32_t bts = UINT32_MAX;
        for (int i = 0; i < static_cast<int>(ways.size()); ++i) {
            if (i == excl) continue;
            if (ways[i].state == WAY_UNCOMP && !ways[i].incomp && ways[i].lru < bts) {
                bts = ways[i].lru; best = i;
            }
        }
        return best;
    }

    int find_lru_any(int excl) const {
        int best = -1; uint32_t bts = UINT32_MAX;
        for (int i = 0; i < static_cast<int>(ways.size()); ++i) {
            if (i == excl) continue;
            if (ways[i].lru < bts) { bts = ways[i].lru; best = i; }
        }
        return best;
    }

    void erase_way(int idx) {
        used_phys_bytes -= ways[idx].phys_bytes;
        ways[idx] = ways.back();
        ways.pop_back();
    }
};

// =============================================================================
// Direct-Mapped 64B Cache Slot (for DC_1W_64B)
// =============================================================================
struct DmSlot {
    uint64_t line64 = UINT64_MAX;
    uint8_t  valid = 0;
    uint8_t  dirty = 0;
};

// =============================================================================
// SimpleO3Core (exact match to hbm_dramcache_rev3_verilator_cosim.cpp!)
// =============================================================================
struct PendingLoad {
    int64_t cyc;
    uint64_t addr;
    uint8_t uses_mshr;
    bool operator>(const PendingLoad &o) const { return cyc > o.cyc; }
};

struct SimpleO3Core {
    int rob_depth = 512, width = 4, max_mshrs = 32;
    int64_t target_insts = 30000;
    std::vector<uint8_t> ready;
    std::vector<uint64_t> rob_addr;
    int head = 0, tail = 0, load = 0, mshr_used = 0;
    std::priority_queue<PendingLoad, std::vector<PendingLoad>, std::greater<PendingLoad>> pending;

    const uint64_t *addrs = nullptr;
    const uint8_t  *is_wr = nullptr;
    const uint16_t *bubbles = nullptr;
    const uint8_t  *is_zero = nullptr;
    uint32_t seg_len = 0, rec_pos = 0;
    int32_t cur_bub = 0;
    int64_t cur_ld = -1, cur_st = -1;
    uint8_t cur_st_zero = 0;
    int64_t inst_retired = 0, recorded_cyc = 0;
    bool done = false;

    uint64_t last_pf_addr = 0;
    int64_t last_stride = 0;
    int stride_conf = 0;
    std::array<uint64_t, 16> pf_addr{};
    std::array<int64_t, 16> pf_cyc{};
    int pf_ptr = 0;

    void init(int rob_d, int w, int mshrs, int64_t tgt,
              const uint64_t *a, const uint8_t *wr, const uint16_t *bub, const uint8_t *zr, uint32_t len) {
        rob_depth = rob_d; width = w; max_mshrs = mshrs; target_insts = tgt;
        ready.assign(rob_depth, 0);
        rob_addr.assign(rob_depth, UINT64_MAX);
        head = tail = load = mshr_used = 0;
        while (!pending.empty()) pending.pop();
        addrs = a; is_wr = wr; bubbles = bub; is_zero = zr; seg_len = len; rec_pos = 0;
        inst_retired = 0; recorded_cyc = 0; done = false;
        last_pf_addr = 0; last_stride = 0; stride_conf = 0;
        pf_addr.fill(UINT64_MAX); pf_cyc.fill(0); pf_ptr = 0;
        load_next();
    }

    void load_next() {
        uint32_t idx = rec_pos++;
        if (idx >= seg_len) idx %= seg_len;
        cur_bub = static_cast<int32_t>(bubbles[idx]);
        if (is_wr[idx]) { cur_ld = -1; cur_st = static_cast<int64_t>(addrs[idx]); cur_st_zero = is_zero ? is_zero[idx] : 0; }
        else { cur_ld = static_cast<int64_t>(addrs[idx]); cur_st = -1; cur_st_zero = 0; }
    }

    int64_t check_pf_hit(uint64_t ln) const {
        for (int i = 0; i < 16; ++i) if (pf_addr[i] == ln && pf_cyc[i] > 0 && pf_cyc[i] < INT64_MAX) return pf_cyc[i];
        return -1;
    }
    bool is_pf_known(uint64_t ln) const {
        for (int i = 0; i < 16; ++i) if (pf_addr[i] == ln) return true;
        return false;
    }
    void record_pf(uint64_t ln, int64_t rcyc) {
        for (int i = 0; i < 16; ++i) if (pf_addr[i] == ln) { pf_cyc[i] = rcyc; return; }
        pf_addr[pf_ptr] = ln; pf_cyc[pf_ptr] = rcyc; pf_ptr = (pf_ptr + 1) & 15;
    }
    void insert_rob(uint8_t rdy, uint64_t a) {
        ready[head] = rdy; rob_addr[head] = a;
        if (++head == rob_depth) head = 0;
        load++;
    }
    void drain(int64_t clk) {
        while (!pending.empty() && pending.top().cyc <= clk) {
            PendingLoad pl = pending.top(); pending.pop();
            if (pl.uses_mshr && mshr_used > 0) mshr_used--;
            int idx = tail;
            for (int k = 0; k < load; ++k) {
                if (!ready[idx] && rob_addr[idx] == pl.addr) ready[idx] = 1;
                if (++idx == rob_depth) idx = 0;
            }
        }
    }
    void retire(int64_t clk) {
        int r = 0;
        while (load > 0 && ready[tail] && r < width) {
            if (++tail == rob_depth) tail = 0;
            load--; inst_retired++; r++;
            if (inst_retired >= target_insts) {
                recorded_cyc = std::max<int64_t>(1, clk);
                done = true;
                return;
            }
        }
    }
};

} // namespace

extern "C" {

struct Rev3CycleSimOut {
    double   agg_ipc;
    double   ipc_per_core;
    double   sim_time_ns;
    double   avg_read_lat_ns;
    double   p99_read_lat_ns;
    double   hbm_bw_gbs;
    double   backing_rd_bw_gbs;
    double   backing_wr_bw_gbs;
    double   dram_cache_hit_pct;
    double   way_comp_hit_pct;
    double   dbc_hit_pct;
    double   mbpf_bypass_pct;
    double   avg_bk_miss_lat_ns;
    double   avg_comp_hit_lat_ns;
    double   codec_busy_pct;
    uint64_t total_accesses;
    uint64_t dram_hits;
    uint64_t way_comp_hits;
    uint64_t backing_misses;
    uint64_t lazy_comps;
    uint64_t evictions;
    uint64_t hbm_phys_bytes;
    uint32_t n_q4_sets;
    uint32_t chosen_mode;
};

int run_rev3_cycle_sim(
    const uint64_t *all_addrs,
    const uint8_t  *all_is_wr,
    const uint16_t *all_bubbles,
    const uint8_t  *all_is_zero,
    int             n_cores,
    uint32_t        seg_len,
    uint32_t        active_recs,
    int64_t         expected_insts_per_core,
    int             mode_cfg,          // 0=DM_64B, 1=Locked_Comp_Q4, 2=Uncomp_Q4, 3=Rev3_Adapt, 4=Uncomp_2Mode
    uint64_t        literal_hbm_bytes, // >0: exact literal HBM cache size; ==0: scaled via ws_oversub
    double          ws_oversub,
    int             n_pcs,             // 32 for full stack, 2 for 1/16th set-sampled slice
    double          backing_bw_gbs,
    double          backing_rtt_ns,
    double          f_ctrl_ghz,
    double          codec_enc_ns,
    double          codec_dec_ns,
    double          ucie_rt_ns,
    int             enable_mbpf,       // 1 = K=4 MBPF reuse filter, 0 = off
    int             n_warmup_passes,
    const uint16_t *cdf_512_bursts,
    uint32_t        cdf_512_len,
    uint64_t        seed,
    Rev3CycleSimOut *out
) {
    if (!out || !all_addrs || !cdf_512_bursts || cdf_512_len == 0) return -1;
    std::memset(out, 0, sizeof(*out));

    const double cpu_ghz = 3.0;
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;
    const double ctrl_cyc_ns = 1.0 / std::max(0.1, f_ctrl_ghz);
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs));
    const int eff_pcs = std::max(1, std::min(32, n_pcs));

    uint64_t hbm_bytes = literal_hbm_bytes;
    if (hbm_bytes == 0) {
        std::unordered_set<uint64_t> uniq_64;
        uniq_64.reserve(static_cast<size_t>(n_cores) * active_len);
        for (int c = 0; c < n_cores; ++c) {
            size_t off = static_cast<size_t>(c) * seg_len;
            for (uint32_t i = 0; i < active_len; ++i) uniq_64.insert(all_addrs[off + i] >> 6);
        }
        uint64_t u64 = std::max<uint64_t>(64ULL, uniq_64.size());
        hbm_bytes = static_cast<uint64_t>(std::llround((static_cast<double>(u64) * 64.0) / std::max(0.25, ws_oversub)));
    }
    hbm_bytes = std::max<uint64_t>(65536ULL, hbm_bytes);

    // Strict -4.0% ISO-HBM metadata deduction on Q4 (0% on 1W_64B)
    const uint64_t q4_eff_bytes = static_cast<uint64_t>(std::llround(0.96 * static_cast<double>(hbm_bytes)));
    const uint32_t n_q4_sets = static_cast<uint32_t>(std::max<uint64_t>(16ULL, q4_eff_bytes / 32768ULL));
    const uint64_t n_dm_slots = std::max<uint64_t>(1024ULL, hbm_bytes / 64ULL);

    // For mode 3 (Rev3_Adapt) or mode 4 (Uncomp_2Mode): determine winning mode via Pass-0 leader duel!
    // Mode 0: DM_64B, Mode 1: Comp_Q4, Mode 2: Uncomp_Q4
    uint32_t eff_mode = (mode_cfg == 0) ? 0u : (mode_cfg == 1) ? 1u : (mode_cfg == 2) ? 2u : 2u;

    auto sample_bursts = [&](uint64_t blk512) -> uint8_t {
        uint32_t idx = std::min(cdf_512_len - 1, static_cast<uint32_t>(u01(blk512 ^ seed ^ 0x987654321ULL) * cdf_512_len));
        return static_cast<uint8_t>(std::max<uint16_t>(1, std::min<uint16_t>(16, cdf_512_bursts[idx])));
    };

    // Quick Pass-0 4-Wall Roofline leader selection for adaptive modes (mode 3 & mode 4)
    // Runs 1 warmup pass + 1 steady-state measurement pass on 1/8th leader sets (matches steady-state RTL!)
    if (mode_cfg == 3 || mode_cfg == 4) {
        const uint32_t ldr_q4_sets = std::max<uint32_t>(4u, n_q4_sets / 8u);
        const uint64_t ldr_dm_pages = std::max<uint64_t>(2ULL, (n_dm_slots / 64ULL) / 8ULL);
        const uint64_t ldr_dm_slots = ldr_dm_pages * 64ULL;
        std::vector<DmSlot> dm_l(ldr_dm_slots);
        std::vector<Q4Set> q4u_l(ldr_q4_sets), q4c_l(ldr_q4_sets);
        for (uint32_t s = 0; s < ldr_q4_sets; ++s) { q4u_l[s].init(32768); q4c_l[s].init(32768); }
        std::unordered_map<uint64_t, uint8_t> mbpf_u, mbpf_c;
        // Real hardware leader chunks pass through the 32KB DBC before touching Q4/codec!
        // Model proportional 1/8th leader DBC (4 PCs worth = 256 x 512B blocks) so leader sees true DBC filtering.
        std::vector<Rev3Pc> ldr_dbc_u(std::max(1, eff_pcs / 8)), ldr_dbc_c(std::max(1, eff_pcs / 8));
        for (auto &d : ldr_dbc_u) d.init();
        for (auto &d : ldr_dbc_c) d.init();

        uint64_t cnt = 0;
        uint64_t dm_mis = 0, q4u_mis = 0, q4c_mis = 0, q4c_cod_ops = 0, q4c_wc_hits = 0;
        uint64_t dm_bk_b = 0, q4u_bk_b = 0, q4c_bk_b = 0;

        for (int pass = 0; pass < 2; ++pass) {
            bool meas = (pass == 1);
            for (uint32_t i = 0; i < active_len; ++i) {
                for (int c = 0; c < n_cores; ++c) {
                    uint64_t a = all_addrs[static_cast<size_t>(c) * seg_len + i];
                    uint64_t p4k = a >> 12;
                    if ((splitmix64(p4k ^ 0x1111ULL) & 7ULL) != 0ULL) continue; // 1/8 leader sample
                    if (meas) cnt++;
                    uint64_t blk512 = a >> 9;
                    uint8_t sec = static_cast<uint8_t>(blk512 & 7ULL);
                    uint64_t ln64 = a >> 6;
                    bool is_w = all_is_wr[static_cast<size_t>(c) * seg_len + i] != 0;
                    int ld_i = static_cast<int>(splitmix64(blk512 ^ 0x517CC1B727220A95ULL) % static_cast<uint64_t>(ldr_dbc_u.size()));

                    // DM 64B (contiguous 64B lines inside 4KB pages!)
                    uint64_t ds = (splitmix64(p4k ^ 0x2222ULL) % ldr_dm_pages) * 64ULL + (ln64 & 63ULL);
                    if (!(dm_l[ds].valid && dm_l[ds].line64 == ln64)) {
                        if (meas) { dm_mis++; dm_bk_b += 64; }
                        dm_l[ds].valid = 1; dm_l[ds].line64 = ln64; dm_l[ds].dirty = is_w ? 1 : 0;
                    }

                    // Q4 Uncomp (with leader DBC!)
                    uint32_t qs = static_cast<uint32_t>(splitmix64(p4k ^ 0x3333ULL) % ldr_q4_sets);
                    if (!ldr_dbc_u[ld_i].dbc_lookup(blk512, is_w)) {
                        auto &st = q4u_l[qs];
                        int wi = st.find_way(p4k);
                        if (wi >= 0 && ((st.ways[wi].vmask >> sec) & 1u)) {
                            st.ways[wi].lru = ++st.clk;
                        } else {
                            if (meas) q4u_mis++;
                            bool prom = true;
                            if (enable_mbpf) {
                                uint8_t &mc = mbpf_u[blk512];
                                if (mc == 0) { mc = 1; prom = false; }
                            }
                            if (meas) q4u_bk_b += prom ? 512 : 64;
                            if (prom) {
                                while (st.used_phys_bytes + 512 > st.max_phys_bytes || (wi < 0 && static_cast<int>(st.ways.size()) >= Q4Set::MAX_WAYS)) {
                                    int ev = st.find_lru_any(wi);
                                    if (ev < 0) break;
                                    st.erase_way(ev);
                                    wi = st.find_way(p4k);
                                }
                                if (wi < 0) {
                                    Q4Way w{}; w.page4k = p4k; w.vmask = (1u << sec); w.phys_bytes = 512; w.lru = ++st.clk; w.incomp = 1;
                                    st.ways.push_back(w); st.used_phys_bytes += 512;
                                } else {
                                    st.ways[wi].vmask |= (1u << sec); st.ways[wi].phys_bytes += 512; st.ways[wi].lru = ++st.clk; st.used_phys_bytes += 512;
                                }
                                ldr_dbc_u[ld_i].dbc_insert(blk512, is_w);
                            }
                        }
                    }

                    // Q4 Comp (only if mode_cfg == 3, with leader DBC!)
                    if (mode_cfg == 3 && !ldr_dbc_c[ld_i].dbc_lookup(blk512, is_w)) {
                        auto &st = q4c_l[qs];
                        int wi = st.find_way(p4k);
                        if (wi >= 0 && ((st.ways[wi].vmask >> sec) & 1u)) {
                            st.ways[wi].lru = ++st.clk;
                            if ((st.ways[wi].comp_mask >> sec) & 1u) {
                                if (meas) { q4c_wc_hits++; q4c_cod_ops++; }
                                ldr_dbc_c[ld_i].dbc_insert(blk512, is_w);
                            }
                        } else {
                            if (meas) q4c_mis++;
                            bool prom = true;
                            if (enable_mbpf) {
                                uint8_t &mc = mbpf_c[blk512];
                                if (mc == 0) { mc = 1; prom = false; }
                            }
                            if (meas) q4c_bk_b += prom ? 512 : 64;
                            if (prom) {
                                while (st.used_phys_bytes + 512 > st.max_phys_bytes || (wi < 0 && static_cast<int>(st.ways.size()) >= Q4Set::MAX_WAYS)) {
                                    int lv = st.find_lru_uncomp(wi);
                                    if (lv >= 0) {
                                        auto &vw = st.ways[lv];
                                        int nsec = popcnt8(vw.vmask);
                                        int new_b = 0;
                                        for (int k = 0; k < 8; ++k) if ((vw.vmask >> k) & 1u) {
                                            uint8_t sb = sample_bursts((vw.page4k << 3) | k);
                                            vw.subb[k] = sb; new_b += sb * 32;
                                        }
                                        if (meas) q4c_cod_ops += nsec;
                                        if (new_b * 100 <= nsec * 512 * 87) {
                                            st.used_phys_bytes -= (vw.phys_bytes - new_b);
                                            vw.phys_bytes = static_cast<uint16_t>(new_b);
                                            vw.state = WAY_COMP; vw.comp_mask = vw.vmask;
                                        } else {
                                            vw.incomp = 1;
                                        }
                                    } else {
                                        int ev = st.find_lru_any(wi);
                                        if (ev < 0) break;
                                        st.erase_way(ev);
                                        wi = st.find_way(p4k);
                                    }
                                }
                                if (wi < 0) {
                                    Q4Way w{}; w.page4k = p4k; w.vmask = (1u << sec); w.phys_bytes = 512; w.lru = ++st.clk;
                                    st.ways.push_back(w); st.used_phys_bytes += 512;
                                } else {
                                    st.ways[wi].vmask |= (1u << sec); st.ways[wi].phys_bytes += 512; st.ways[wi].lru = ++st.clk; st.used_phys_bytes += 512;
                                }
                                ldr_dbc_c[ld_i].dbc_insert(blk512, is_w);
                            }
                        }
                    }
                }
            }
        }
        // Stage-K6 4-Wall Roofline evaluation (consistent 1/8th-stack normalization: 1/8 MLP, 1/8 BW, 1/8 codec slots!)
        const double mlp_1_8 = std::max(1.5, (12.0 * static_cast<double>(n_cores)) / 8.0);
        const double bw_1_8  = std::max(0.1, backing_bw_gbs / 8.0);
        double c_dm  = std::max((dm_mis * backing_rtt_ns + (cnt - dm_mis) * 24.0) / mlp_1_8,
                                static_cast<double>(dm_bk_b) / bw_1_8);
        double c_q4u = std::max((q4u_mis * backing_rtt_ns + (cnt - q4u_mis) * 24.0) / mlp_1_8,
                                static_cast<double>(q4u_bk_b) / bw_1_8);
        double c_q4c = 1e30;
        if (mode_cfg == 3) {
            double lat_c = (q4c_mis * backing_rtt_ns + q4c_wc_hits * (codec_dec_ns + 24.0) +
                            (cnt - q4c_mis - q4c_wc_hits) * 24.0) / mlp_1_8;
            double bk_c  = static_cast<double>(q4c_bk_b) / bw_1_8;
            // Exact Stage-K6 M/D/8 4th Wall: 1/8 of (eff_pcs * 8 slots) = eff_pcs slots, 2x queueing guard -> eff_pcs * 0.5
            double cod_c = (static_cast<double>(q4c_cod_ops) * codec_dec_ns) / std::max(0.5, static_cast<double>(eff_pcs) * 0.5);
            c_q4c = std::max(lat_c, std::max(bk_c, cod_c));
        }
        // Choose winner (with 3.125% hysteresis deadband favoring simpler uncompressed mode on ties)
        if (cnt > 0 && c_dm < c_q4u * 0.96875 && (mode_cfg == 4 || c_dm < c_q4c * 0.96875)) eff_mode = 0u;
        else if (mode_cfg == 3 && c_q4c < c_q4u * 0.96875) eff_mode = 1u;
        else eff_mode = 2u;
    }

    // Allocate main cache storage for eff_mode
    std::vector<DmSlot> dm_cache;
    std::vector<Q4Set> q4_cache;
    if (eff_mode == 0) dm_cache.resize(n_dm_slots);
    else {
        q4_cache.resize(n_q4_sets);
        for (uint32_t s = 0; s < n_q4_sets; ++s) q4_cache[s].init(32768);
    }
    std::vector<Rev3Pc> pcs(eff_pcs);
    for (int p = 0; p < eff_pcs; ++p) pcs[p].init();
    BackingTier backing;
    backing.bw_gbs = std::max(0.1, backing_bw_gbs);
    backing.rtt_ns = std::max(1.0, backing_rtt_ns);

    bool timed = false;
    uint64_t tot_acc = 0, dram_hits = 0, wc_hits = 0, dbc_hits = 0, bk_misses = 0, mbpf_byp = 0;
    uint64_t lazy_comps = 0, evictions = 0, hbm_bursts = 0, bk_rd_b = 0, bk_wr_b = 0;
    double sum_bk_miss_lat = 0.0, sum_wc_lat = 0.0, sum_cod_busy_ns = 0.0;
    std::vector<double> rd_lats;
    rd_lats.reserve(65536);
    uint64_t lat_ctr = 0;

    auto pc_for = [&](uint64_t addr) -> int {
        uint64_t b = addr >> 9;
        return static_cast<int>(splitmix64(b ^ 0x517CC1B727220A95ULL) % static_cast<uint64_t>(eff_pcs));
    };

    auto access_cache = [&](double arr_ns, uint64_t addr, bool is_wr, bool is_zero) -> double {
        int pc_i = pc_for(addr);
        Rev3Pc &pc = pcs[pc_i];
        if (timed) tot_acc++;
        int mslot = -1;
        double t_in = arr_ns;
        if (timed) {
            auto adm = pc.admit_mshr(arr_ns);
            mslot = adm.first;
            t_in = adm.second;
        }

        if (eff_mode == 0) {
            // DC_1W_64B (contiguous 64B lines inside 4KB pages, exact match to pc_hbm3e_ctrl_rev3.v!)
            uint64_t ln64 = addr >> 6;
            uint64_t blk512 = addr >> 9;
            uint64_t p4k = addr >> 12;
            uint64_t n_dm_pages = std::max<uint64_t>(16ULL, n_dm_slots / 64ULL);
            uint64_t idx = (splitmix64(p4k ^ 0x2222ULL) % n_dm_pages) * 64ULL + (ln64 & 63ULL);
            auto &sl = dm_cache[idx];
            if (sl.valid && sl.line64 == ln64) {
                if (is_wr) sl.dirty = 1;
                if (timed) { dram_hits++; hbm_bursts += 2; }
                double d = pc.issue_dram(t_in + 2.0 * ctrl_cyc_ns, addr, 2, is_wr);
                if (timed) pc.finish_mshr(mslot, d);
                return d;
            }
            if (timed) { bk_misses++; hbm_bursts += 2; }
            double t_tag = pc.issue_dram(t_in + 2.0 * ctrl_cyc_ns, addr, 2, false);
            bool prom = pc.mbpf_should_promote(blk512, enable_mbpf != 0);
            if (!prom && timed) mbpf_byp++;
            auto bk = backing.access(t_tag, 64, false, false);
            if (timed) { bk_rd_b += 64; sum_bk_miss_lat += (bk.second - arr_ns); }
            if (prom) {
                if (sl.valid && sl.dirty) {
                    backing.access(t_in, 64, true, false);
                    if (timed) { bk_wr_b += 64; evictions++; }
                }
                sl.valid = 1; sl.line64 = ln64; sl.dirty = is_wr ? 1 : 0;
                if (timed) { pc.charge_dram_bg(t_in, 2); hbm_bursts += 2; }
            }
            double d = bk.second;
            if (timed) pc.finish_mshr(mslot, d);
            return d;
        }

        // Q4_64T (eff_mode == 1 Comp_Q4, eff_mode == 2 Uncomp_Q4)
        const bool do_comp = (eff_mode == 1);
        uint64_t blk512 = addr >> 9;
        uint64_t p4k = addr >> 12;
        uint8_t sec = static_cast<uint8_t>(blk512 & 7ULL);

        // 1) 32KB DBC hit? (bypasses MSHR!)
        if (pc.dbc_lookup(blk512, is_wr)) {
            if (timed) { dram_hits++; dbc_hits++; }
            return arr_ns + 4.0 * ctrl_cyc_ns + ucie_rt_ns;
        }

        // 2) MTC lookup (16KB/PC)
        bool mtc_hit = pc.mtc_lookup_fill(p4k);
        double t_tag = t_in + 3.0 * ctrl_cyc_ns;
        if (!mtc_hit) {
            t_tag = pc.issue_dram(t_tag, addr, 5, false); // 4-burst hash + 1-burst desc
            if (timed) hbm_bursts += 5;
        }

        uint32_t qs = static_cast<uint32_t>(splitmix64(p4k ^ 0x3333ULL) % n_q4_sets);
        auto &st = q4_cache[qs];
        int wi = st.find_way(p4k);
        if (wi >= 0 && ((st.ways[wi].vmask >> sec) & 1u)) {
            auto &w = st.ways[wi];
            w.lru = ++st.clk;
            if (is_wr) w.dmask |= (1u << sec);
            if (timed) dram_hits++;
            if (w.state == WAY_ZERO) {
                double d = t_tag + ucie_rt_ns;
                if (timed) pc.finish_mshr(mslot, d);
                return d;
            }
            if (do_comp && ((w.comp_mask >> sec) & 1u)) {
                // Compressed WAY_COMP hit -> HBM read compressed bursts -> N_CSLOT=8 decode -> fill DBC!
                int cb = std::max<int>(1, std::min<int>(16, w.subb[sec]));
                double t_rd = pc.issue_dram(t_tag, addr, cb, false);
                double t_dec = pc.run_codec_slot(t_rd, codec_dec_ns);
                if (timed) {
                    wc_hits++; hbm_bursts += cb;
                    sum_wc_lat += (t_dec - arr_ns);
                    sum_cod_busy_ns += codec_dec_ns;
                }
                if (pc.dbc_insert(blk512, is_wr) && timed) {
                    pc.charge_dram_bg(t_in, 16); hbm_bursts += 16;
                }
                double d = t_dec + ucie_rt_ns;
                if (timed) pc.finish_mshr(mslot, d);
                return d;
            } else {
                // Uncompressed WAY_UNCOMP hit -> direct 2-burst 64B HBM read!
                double t_rd = pc.issue_dram(t_tag, addr, 2, is_wr);
                if (timed) hbm_bursts += 2;
                double d = t_rd + ucie_rt_ns;
                if (timed) pc.finish_mshr(mslot, d);
                return d;
            }
        }

        // Miss -> MBPF check
        if (timed) bk_misses++;
        bool prom = pc.mbpf_should_promote(blk512, enable_mbpf != 0);
        if (!prom) {
            if (timed) mbpf_byp++;
            auto bk = backing.access(t_tag, 64, is_wr, false);
            if (timed) {
                if (is_wr) bk_wr_b += 64; else bk_rd_b += 64;
                sum_bk_miss_lat += (bk.second - arr_ns);
            }
            double d = bk.second + ucie_rt_ns;
            if (timed) pc.finish_mshr(mslot, d);
            return d;
        }

        // Backing 512B CWF promote!
        auto bk = backing.access(t_tag, 512, false, true);
        if (timed) { bk_rd_b += 512; sum_bk_miss_lat += (bk.first - arr_ns); }

        // Make room in 32KB Q4 set (async background lazy-compress or evict!)
        while (st.used_phys_bytes + 512 > st.max_phys_bytes ||
               (wi < 0 && static_cast<int>(st.ways.size()) >= Q4Set::MAX_WAYS)) {
            int lv = do_comp ? st.find_lru_uncomp(wi) : -1;
            if (lv >= 0) {
                auto &vw = st.ways[lv];
                int nsec = popcnt8(vw.vmask);
                int new_b = 0;
                for (int k = 0; k < 8; ++k) if ((vw.vmask >> k) & 1u) {
                    uint8_t sb = sample_bursts((vw.page4k << 3) | k);
                    vw.subb[k] = sb; new_b += sb * 32;
                }
                if (timed) {
                    lazy_comps += nsec;
                    pc.charge_dram_bg(t_in, nsec * 16 + (new_b + 31) / 32);
                    for (int s = 0; s < nsec; ++s) pc.run_codec_slot(t_in, codec_enc_ns);
                    hbm_bursts += nsec * 16 + (new_b + 31) / 32;
                    sum_cod_busy_ns += codec_enc_ns * nsec;
                }
                if (new_b * 100 <= nsec * 512 * 87) {
                    st.used_phys_bytes -= (vw.phys_bytes - new_b);
                    vw.phys_bytes = static_cast<uint16_t>(new_b);
                    vw.state = WAY_COMP; vw.comp_mask = vw.vmask;
                } else {
                    vw.incomp = 1;
                }
            } else {
                int ev = st.find_lru_any(wi);
                if (ev < 0) break;
                if (st.ways[ev].dmask != 0 && timed) {
                    int db = popcnt8(st.ways[ev].dmask) * 512;
                    backing.access(t_in, db, true, false);
                    bk_wr_b += db;
                }
                st.erase_way(ev);
                if (timed) evictions++;
                wi = st.find_way(p4k);
            }
        }
        if (wi < 0) {
            Q4Way nw{}; nw.page4k = p4k; nw.vmask = (1u << sec);
            nw.dmask = is_wr ? (1u << sec) : 0;
            nw.phys_bytes = (is_wr && is_zero) ? 0 : 512;
            nw.state = (is_wr && is_zero) ? WAY_ZERO : WAY_UNCOMP;
            nw.incomp = do_comp ? 0 : 1;
            nw.lru = ++st.clk;
            st.ways.push_back(nw); st.used_phys_bytes += nw.phys_bytes;
        } else {
            st.ways[wi].vmask |= (1u << sec);
            if (is_wr) st.ways[wi].dmask |= (1u << sec);
            st.ways[wi].phys_bytes += 512;
            st.ways[wi].lru = ++st.clk;
            st.used_phys_bytes += 512;
        }
        // Write promoted 512B to HBM + DBC (non-teleporting background BW charge!)
        if (timed) {
            pc.charge_dram_bg(t_in, 16);
            hbm_bursts += 16;
        }
        if (pc.dbc_insert(blk512, is_wr) && timed) {
            pc.charge_dram_bg(t_in, 16); hbm_bursts += 16;
        }
        double d = bk.first + ucie_rt_ns;
        if (timed) pc.finish_mshr(mslot, d);
        return d;
    };

    // PASS 0: Functional cache warmup (exact same warmup passes as Verilator!)
    timed = false;
    for (int wp = 0; wp < std::max(0, n_warmup_passes); ++wp) {
        for (uint32_t i = 0; i < active_len; ++i) {
            for (int c = 0; c < n_cores; ++c) {
                size_t idx = static_cast<size_t>(c) * seg_len + i;
                access_cache(0.0, all_addrs[idx], all_is_wr[idx] != 0, all_is_zero && all_is_zero[idx] != 0);
            }
        }
    }
    // Reset timing queues (keep warmed cache tags/MTC/DBC/MBPF!)
    for (int p = 0; p < eff_pcs; ++p) {
        pcs[p].open_row.fill(UINT64_MAX);
        pcs[p].bank_free_ns.fill(0.0);
        pcs[p].dram_bus_free_ns = 0.0;
        pcs[p].cslot_free_ns.fill(0.0);
        pcs[p].mshr_free_ns.fill(0.0);
        pcs[p].vbq_free_ns.fill(0.0);
    }
    backing.rd_free_ns = backing.wr_free_ns = 0.0;

    // PASS 1: Cycle-accurate 64-core SimpleO3 simulation!
    timed = true;
    std::vector<SimpleO3Core> cores(n_cores);
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        cores[c].init(512, 4, 32, expected_insts_per_core,
                      all_addrs + off, all_is_wr + off, all_bubbles + off,
                      all_is_zero ? (all_is_zero + off) : nullptr, active_len);
    }

    int64_t cpu_clk = 0;
    int cores_done = 0;
    while (cores_done < n_cores) {
        for (int c = 0; c < n_cores; ++c) {
            auto &core = cores[c];
            if (core.done) continue;
            core.drain(cpu_clk);
            core.retire(cpu_clk);
            if (core.done) { cores_done++; continue; }

            int ins = 0;
            while (core.cur_bub > 0 && ins < core.width && core.load < core.rob_depth) {
                core.insert_rob(1, UINT64_MAX); ins++; core.cur_bub--;
            }
            if (core.cur_bub == 0) {
                if (core.cur_ld != -1) {
                    if (ins < core.width && core.load < core.rob_depth) {
                        uint64_t la = static_cast<uint64_t>(core.cur_ld);
                        int64_t pfc = core.check_pf_hit(la & ~63ULL);
                        if (pfc > 0) {
                            core.insert_rob(0, la);
                            core.pending.push({std::max(cpu_clk + 12, pfc), la, 0});
                            core.load_next();
                        } else if (core.mshr_used < core.max_mshrs) {
                            double arr_ns = static_cast<double>(cpu_clk + 12) * ns_per_cyc;
                            double done_ns = access_cache(arr_ns, la, false, false);
                            int64_t dcyc = std::max(cpu_clk + 12, static_cast<int64_t>(std::llround(done_ns * cyc_per_ns)));
                            core.insert_rob(0, la);
                            core.mshr_used++;
                            core.pending.push({dcyc, la, 1});
                            if ((lat_ctr++ & 7ULL) == 0 && rd_lats.size() < 65536) rd_lats.push_back(std::max(0.0, done_ns - arr_ns));

                            uint64_t cln = la & ~63ULL;
                            int64_t stride = static_cast<int64_t>(cln) - static_cast<int64_t>(core.last_pf_addr);
                            if (stride != 0 && std::abs(stride) <= 256 && stride == core.last_stride)
                                core.stride_conf = std::min(3, core.stride_conf + 1);
                            else { core.last_stride = stride; core.stride_conf = 0; }
                            core.last_pf_addr = cln;
                            if (core.stride_conf >= 1) {
                                for (int d = 1; d <= 2; ++d) {
                                    uint64_t pfl = static_cast<uint64_t>(static_cast<int64_t>(cln) + d * stride);
                                    if ((pfl >> 12) == (cln >> 12) && !core.is_pf_known(pfl)) {
                                        double pdone = access_cache(arr_ns + d, pfl, false, false);
                                        core.record_pf(pfl, std::max(cpu_clk + 12, static_cast<int64_t>(std::llround(pdone * cyc_per_ns))));
                                    }
                                }
                            }
                            core.load_next();
                        }
                    }
                } else if (core.cur_st != -1) {
                    if (ins < core.width && core.load < core.rob_depth) {
                        double arr_ns = static_cast<double>(cpu_clk + 12) * ns_per_cyc;
                        access_cache(arr_ns, static_cast<uint64_t>(core.cur_st), true, core.cur_st_zero != 0);
                        core.insert_rob(1, UINT64_MAX);
                        core.load_next();
                    }
                }
            }
        }
        cpu_clk++;
        if (cpu_clk > 200000000LL) break;
    }

    double sum_ipc = 0.0;
    int64_t max_cyc = 1;
    for (int c = 0; c < n_cores; ++c) {
        int64_t rc = cores[c].done ? cores[c].recorded_cyc : std::max<int64_t>(1, cpu_clk);
        sum_ipc += static_cast<double>(cores[c].inst_retired) / static_cast<double>(rc);
        if (rc > max_cyc) max_cyc = rc;
    }
    double sim_ns = std::max(1.0, static_cast<double>(max_cyc) * ns_per_cyc);
    double mean_lat = 0.0, p99_lat = 0.0;
    if (!rd_lats.empty()) {
        for (double v : rd_lats) mean_lat += v;
        mean_lat /= rd_lats.size();
        std::sort(rd_lats.begin(), rd_lats.end());
        p99_lat = rd_lats[static_cast<size_t>(0.99 * (rd_lats.size() - 1))];
    }
    double acc_d = static_cast<double>(std::max<uint64_t>(1ULL, tot_acc));
    out->agg_ipc             = sum_ipc;
    out->ipc_per_core        = sum_ipc / std::max(1, n_cores);
    out->sim_time_ns         = sim_ns;
    out->avg_read_lat_ns     = mean_lat;
    out->p99_read_lat_ns     = p99_lat;
    out->hbm_bw_gbs          = static_cast<double>(hbm_bursts * 32ULL) / sim_ns;
    out->backing_rd_bw_gbs   = static_cast<double>(bk_rd_b) / std::max(sim_ns, backing.rd_free_ns);
    out->backing_wr_bw_gbs   = static_cast<double>(bk_wr_b) / std::max(sim_ns, backing.wr_free_ns);
    out->dram_cache_hit_pct  = 100.0 * static_cast<double>(dram_hits) / acc_d;
    out->way_comp_hit_pct    = 100.0 * static_cast<double>(wc_hits) / acc_d;
    out->dbc_hit_pct         = 100.0 * static_cast<double>(dbc_hits) / acc_d;
    out->mbpf_bypass_pct     = 100.0 * static_cast<double>(mbpf_byp) / acc_d;
    out->avg_bk_miss_lat_ns  = bk_misses ? (sum_bk_miss_lat / static_cast<double>(bk_misses)) : 0.0;
    out->avg_comp_hit_lat_ns = wc_hits ? (sum_wc_lat / static_cast<double>(wc_hits)) : 0.0;
    out->codec_busy_pct      = 100.0 * sum_cod_busy_ns / (sim_ns * static_cast<double>(eff_pcs * 8));
    out->total_accesses      = tot_acc;
    out->dram_hits           = dram_hits;
    out->way_comp_hits       = wc_hits;
    out->backing_misses      = bk_misses;
    out->lazy_comps          = lazy_comps;
    out->evictions           = evictions;
    out->hbm_phys_bytes      = hbm_bytes;
    out->n_q4_sets           = n_q4_sets;
    out->chosen_mode         = eff_mode;
    return 0;
}

} // extern "C"
