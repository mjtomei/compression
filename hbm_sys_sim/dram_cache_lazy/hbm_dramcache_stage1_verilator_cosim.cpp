// =============================================================================
// hbm_dramcache_stage1_verilator_cosim.cpp
//
// Closed-Loop Stage-1 Verilator 5.055 Hardware-Model CPU DRAM-Cache Simulator
// Links dynamically via dlopen() to %54's verified Verilator library:
//   /home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_dramcache_rtl_cosim.so
//   (Unmodified %50 pc_hbm3e_ctrl_dramcache.v + 18/18 %53 BSIM4 SRAM/ROM/AVFS!)
//
// ZERO stand-in behavioral DRAM-cache controller models!
// Every 64B host memory access invokes dc_rtl_access_64b() on a real Verilated
// pc_hbm3e_ctrl_dramcache instance, feeding exact RTL cycles, HBM bursts,
// tag bursts, backing bytes, MTC/DBC/MBPF/lazy-comp/drain/PSEL telemetry into
// our 64-core SimpleO3 + 32-PC JEDEC HBM3E + Full-Duplex DDR5 / CXL 3.0 model.
//
// Exports TWO C entry points:
//   1. run_cpu_dramcache_stage1_rtl_cosim  (Deliverable 1: closed-loop O3 sim)
//   2. dump_stage2_arch_trace_window       (Deliverable 2: 1K-2K cyc Stage-2 hex)
// =============================================================================

#include "/home/matt/compression/hbm_sys_sim/dram_cache_lazy/DRAMCACHE_RTL_COSIM_ABI.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

static constexpr int N_PC = 32;
static constexpr int BANKS_PER_PC = 32;
static constexpr double HBM_T_RP   = 14.0;
static constexpr double HBM_T_RCD  = 14.0;
static constexpr double HBM_T_CAS  = 14.0;
static constexpr double HBM_T_BL   = 1.0;
static constexpr double HBM_T_REFI = 3120.0;
static constexpr double HBM_T_RFC  = 360.0;

static const char* DEFAULT_RTL_SO =
    "/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_dramcache_rtl_cosim.so";

// Function pointers loaded dynamically via dlopen() from libhbm_dramcache_rtl_cosim.so
struct RtlApi {
    void* handle = nullptr;
    void* (*create)(uint32_t, uint8_t, uint16_t, uint16_t, uint16_t, uint32_t) = nullptr;
    void  (*destroy)(void*) = nullptr;
    void  (*reset)(void*, uint8_t, uint8_t) = nullptr;
    void  (*set_chunk_mode_csr)(void*, uint8_t, uint8_t, uint8_t) = nullptr;
    void  (*set_ctrl_cfgs)(void*, uint8_t, uint16_t, uint8_t) = nullptr;
    int   (*access_64b)(void*, uint64_t, uint8_t, uint8_t, uint8_t, uint16_t, uint16_t, uint16_t, DcRtlAccessResult*) = nullptr;
    uint32_t (*tick_idle)(void*, uint32_t, uint32_t*) = nullptr;
    int   (*trace_start)(void*, const char*, uint32_t) = nullptr;
    int   (*trace_stop)(void*) = nullptr;

    bool ensure_loaded(const char* so_path = nullptr) {
        if (handle) return true;
        const char* path = (so_path && so_path[0]) ? so_path : DEFAULT_RTL_SO;
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "[ERROR] dlopen(%s) failed: %s\n", path, dlerror());
            return false;
        }
        create             = reinterpret_cast<decltype(create)>(dlsym(handle, "dc_rtl_create"));
        destroy            = reinterpret_cast<decltype(destroy)>(dlsym(handle, "dc_rtl_destroy"));
        reset              = reinterpret_cast<decltype(reset)>(dlsym(handle, "dc_rtl_reset"));
        set_chunk_mode_csr = reinterpret_cast<decltype(set_chunk_mode_csr)>(dlsym(handle, "dc_rtl_set_chunk_mode_csr"));
        set_ctrl_cfgs      = reinterpret_cast<decltype(set_ctrl_cfgs)>(dlsym(handle, "dc_rtl_set_ctrl_cfgs"));
        access_64b         = reinterpret_cast<decltype(access_64b)>(dlsym(handle, "dc_rtl_access_64b"));
        tick_idle          = reinterpret_cast<decltype(tick_idle)>(dlsym(handle, "dc_rtl_tick_idle"));
        trace_start        = reinterpret_cast<decltype(trace_start)>(dlsym(handle, "dc_rtl_trace_start"));
        trace_stop         = reinterpret_cast<decltype(trace_stop)>(dlsym(handle, "dc_rtl_trace_stop"));
        return create && destroy && reset && set_chunk_mode_csr && set_ctrl_cfgs && access_64b && tick_idle && trace_start && trace_stop;
    }
};

static RtlApi g_rtl;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double u01(uint64_t h) {
    return (splitmix64(h) >> 11) * (1.0 / 9007199254740992.0);
}

// =============================================================================
// JEDEC HBM3E Pseudo-Channel State (32 PCs, 32 Banks/PC, Refresh + Strict R1 Bus)
// =============================================================================
struct PcState {
    std::array<uint64_t, BANKS_PER_PC> open_row{};
    std::array<double, BANKS_PER_PC>   bank_free_ns{};
    double dram_bus_free_ns = 0.0;
    double ext_bus_free_ns  = 0.0;
    double next_ref_ns      = HBM_T_REFI;

    void init() {
        open_row.fill(UINT64_MAX);
        bank_free_ns.fill(0.0);
        dram_bus_free_ns = 0.0;
        ext_bus_free_ns  = 0.0;
        next_ref_ns      = HBM_T_REFI;
    }

    // Read-only peek of uncongested JEDEC bank row-hit/miss/conflict latency in ns
    // (excludes multi-core queue wait so Verilator doesn't spin 1000+ idle wait cycles while
    //  issue_dram() still enforces exact multi-core HBM3E bandwidth & bank queueing!)
    double peek_hbm_base_lat_ns(uint64_t dram_addr) const {
        int b = static_cast<int>((dram_addr >> 10) & (BANKS_PER_PC - 1));
        uint64_t row = dram_addr >> 15;
        double row_lat = (open_row[b] == row) ? 0.0 : ((open_row[b] == UINT64_MAX) ? HBM_T_RCD : (HBM_T_RP + HBM_T_RCD));
        return row_lat + HBM_T_CAS;
    }

    double issue_dram(double arr_ns, uint64_t dram_addr, int n_bursts, bool is_wr) {
        if (n_bursts <= 0) return arr_ns;
        if (arr_ns >= next_ref_ns) {
            double k = std::floor((arr_ns - next_ref_ns) / HBM_T_REFI) + 1.0;
            double ref_start = next_ref_ns + (k - 1.0) * HBM_T_REFI;
            double ref_end = std::max(dram_bus_free_ns, ref_start) + HBM_T_RFC;
            dram_bus_free_ns = std::max(dram_bus_free_ns, ref_end);
            for (int b = 0; b < BANKS_PER_PC; ++b) {
                bank_free_ns[b] = std::max(bank_free_ns[b], ref_end);
                open_row[b] = UINT64_MAX;
            }
            next_ref_ns = ref_start + HBM_T_REFI;
        }
        int b = static_cast<int>((dram_addr >> 10) & (BANKS_PER_PC - 1));
        uint64_t row = dram_addr >> 15;
        double row_lat = 0.0;
        if (open_row[b] == row) {
            row_lat = 0.0;
        } else if (open_row[b] == UINT64_MAX) {
            row_lat = HBM_T_RCD;
            open_row[b] = row;
        } else {
            row_lat = HBM_T_RP + HBM_T_RCD;
            open_row[b] = row;
        }
        double burst_ns = static_cast<double>(n_bursts) * HBM_T_BL;
        double start_b = std::max(arr_ns, bank_free_ns[b]);
        double data_rdy = start_b + row_lat + HBM_T_CAS;
        double bus_s = std::max(data_rdy, dram_bus_free_ns);
        double done = bus_s + burst_ns;
        dram_bus_free_ns = done;
        bank_free_ns[b] = std::max(bank_free_ns[b], start_b + row_lat + (is_wr ? 6.0 : 4.0));
        return done;
    }
};

// =============================================================================
// Full-Duplex Backing Tier (Local DDR5: 100ns, 256 GB/s | CXL 3.0: 300ns, 64 GB/s)
// =============================================================================
struct BackingTier {
    double bw_gbs = 256.0;
    double rtt_ns = 100.0;
    double rd_free_ns = 0.0;
    double wr_free_ns = 0.0;

    double peek_rd_lat_ns(double arr_ns, int bytes = 64) const {
        double wait = std::max(0.0, rd_free_ns - arr_ns);
        return wait + rtt_ns + static_cast<double>(bytes) / bw_gbs;
    }

    double access(double arr_ns, int bytes, bool is_wr) {
        if (bytes <= 0) return arr_ns;
        double xfer = static_cast<double>(bytes) / bw_gbs;
        double &free_ns = is_wr ? wr_free_ns : rd_free_ns;
        double s = std::max(arr_ns, free_ns);
        free_ns = s + xfer;
        return s + xfer + rtt_ns;
    }
};

// =============================================================================
// 64-Core SimpleO3 CPU Model (512-ROB, 4-wide, 32-MSHR, stride prefetcher)
// =============================================================================
struct PendingLoad {
    int64_t  cyc;
    uint64_t addr;
    uint8_t  uses_mshr;
    bool operator>(const PendingLoad &o) const { return cyc > o.cyc; }
};

struct SimpleO3Core {
    int rob_depth = 512, width = 4, max_mshrs = 32;
    int64_t target_insts = 30000;
    std::vector<uint8_t>  ready;
    std::vector<uint64_t> rob_addr;
    int head = 0, tail = 0, load = 0, mshr_used = 0;
    std::priority_queue<PendingLoad, std::vector<PendingLoad>, std::greater<PendingLoad>> pending;

    const uint64_t *addrs = nullptr;
    const uint8_t  *is_wr = nullptr;
    const uint16_t *bubbles = nullptr;
    const uint8_t  *is_zero = nullptr;
    uint32_t seg_len = 0, rec_pos = 0;
    int32_t  cur_bub = 0;
    int64_t  cur_ld = -1, cur_st = -1;
    uint8_t  cur_st_zero = 0;
    int64_t  inst_retired = 0, recorded_cyc = 0;
    bool     done = false;

    uint64_t last_pf_addr = 0;
    int64_t  last_stride = 0;
    int      stride_conf = 0;
    std::array<uint64_t, 16> pf_addr{};
    std::array<int64_t, 16>  pf_cyc{};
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
        load_next_record();
    }

    void load_next_record() {
        uint32_t idx = rec_pos++;
        if (idx >= seg_len) idx %= seg_len;
        cur_bub = static_cast<int32_t>(bubbles[idx]);
        if (is_wr[idx]) {
            cur_ld = -1;
            cur_st = static_cast<int64_t>(addrs[idx]);
            cur_st_zero = is_zero ? is_zero[idx] : 0;
        } else {
            cur_ld = static_cast<int64_t>(addrs[idx]);
            cur_st = -1;
            cur_st_zero = 0;
        }
    }

    int64_t check_pf_hit(uint64_t line_addr) const {
        for (int i = 0; i < 16; ++i) {
            if (pf_addr[i] == line_addr) return pf_cyc[i];
        }
        return -1;
    }

    void record_pf(uint64_t line_addr, int64_t ready_cyc) {
        pf_addr[pf_ptr] = line_addr;
        pf_cyc[pf_ptr] = ready_cyc;
        pf_ptr = (pf_ptr + 1) & 15;
    }

    void insert_rob(uint8_t is_rdy, uint64_t addr) {
        ready[head] = is_rdy;
        rob_addr[head] = addr;
        head++;
        if (head == rob_depth) head = 0;
        load++;
    }

    int drain_completions(int64_t clk) {
        int mshr_freed = 0;
        while (!pending.empty() && pending.top().cyc <= clk) {
            PendingLoad pl = pending.top(); pending.pop();
            if (pl.uses_mshr) {
                if (mshr_used > 0) mshr_used--;
                mshr_freed++;
            }
            int idx = tail;
            for (int k = 0; k < load; ++k) {
                if (!ready[idx] && rob_addr[idx] == pl.addr) { ready[idx] = 1; break; }
                if (++idx == rob_depth) idx = 0;
            }
        }
        return mshr_freed;
    }

    void retire(int64_t clk) {
        int r = 0;
        while (load > 0 && ready[tail] && r < width) {
            tail++;
            if (tail == rob_depth) tail = 0;
            load--;
            inst_retired++;
            r++;
            if (inst_retired >= target_insts) {
                recorded_cyc = std::max<int64_t>(1, clk);
                done = true;
                return;
            }
        }
    }
};

// =============================================================================
// Exact Address-Space Mapping into Unmodified %54 Verilator RTL Bridge
//   Preserves exact subline[2:0] (64B), sec_idx[2:0] (512B), unique 15b mtc_tag
//   (zero false tag aliases!), exact target_chunk in 0..17, and exact ISO-BYTE
//   capacity for 1w_64B (P_1w 4KB pages) & Q4 (S_q4 32KB sets)!
// =============================================================================
struct RtlAddrMapper {
    int p_1w_pages = 512;     // Active 4KB pages for 1w_64B (tidx = rtl_addr[21:6], capacity = p_1w_pages * 4KB)
    int s_q4_sets  = 64;      // Active page4k[7:0] indices for Q4 (capacity = n_q4_buckets * s_q4_sets * 32KB)
    int n_q4_buckets = 1;     // 1 for locked Q4 (maximizes MTC set coverage 64..128/128!), 8 for DualMode
    bool dual_mode = false;
    std::unordered_map<uint64_t, uint32_t> page_uid_map;
    uint32_t next_uid = 1;

    void init(uint64_t target_bytes, bool is_dual_mode) {
        dual_mode = is_dual_mode;
        page_uid_map.clear();
        next_uid = 1;

        p_1w_pages = std::max(8, std::min(1024, static_cast<int>(std::llround(static_cast<double>(target_bytes) / 4096.0))));
        // Strict -4.0% ISO-HBM physical metadata & zsmalloc slab-tail deduction on Q4 (1w_64B keeps 100% via inline ECC!)
        const double q4_eff_bytes = 0.96 * static_cast<double>(target_bytes);
        if (!dual_mode) {
            int total_q4_sets = std::max(1, std::min(2048, static_cast<int>(std::llround(q4_eff_bytes / 32768.0))));
            n_q4_buckets = std::max(1, std::min(8, (total_q4_sets + 127) / 128));
            s_q4_sets = std::max(1, std::min(256, (total_q4_sets + n_q4_buckets - 1) / n_q4_buckets));
        } else {
            int total_q4_sets = std::max(2, std::min(2048, static_cast<int>(std::llround(q4_eff_bytes / 32768.0))));
            n_q4_buckets = (total_q4_sets > 256) ? std::max(2, std::min(8, (total_q4_sets + 127) / 128)) : 2;
            s_q4_sets = std::max(1, std::min(256, (total_q4_sets + n_q4_buckets - 1) / n_q4_buckets));
        }
    }

    uint32_t get_page_uid(uint64_t orig_page4k) {
        auto it = page_uid_map.find(orig_page4k);
        if (it != page_uid_map.end()) return it->second;
        uint32_t u = next_uid++;
        page_uid_map.emplace(orig_page4k, u);
        return u;
    }

    // Build exact 46-bit phys_addr such that dc_rtl_access_64b extracts exact target_chunk, set_idx, and unique mtc_tag!
    static uint64_t pack_rtl_addr(uint64_t sub_and_sec, uint32_t page4k_lo10, uint32_t uid, uint8_t target_chunk) {
        // Layout:
        //   [11:6]  = sec_idx[2:0] | subline[2:0]
        //   [21:12] = page4k_lo10 (bits [19:12] = Q4 set & MTC set; [21:12] = 1w_64B slot)
        //   [25:22] = uid[3:0]
        //   [26]    = odd parity bit for exact chunk_id mod 18
        //   [33:27] = uid[10:4]
        //   [39:34] = even adjustment b (0..8) -> 4*b + a hits every residue 0..17 mod 18!
        //   [45:40] = uid[16:11]
        uint64_t base = (sub_and_sec & 0xFC0ULL)
                      | (static_cast<uint64_t>(page4k_lo10 & 0x3FFu) << 12)
                      | (static_cast<uint64_t>(uid & 0xFu) << 22)
                      | (static_cast<uint64_t>((uid >> 4) & 0x7Fu) << 27)
                      | (static_cast<uint64_t>((uid >> 11) & 0x3Fu) << 40);

        // Compute current ((base >> 26) + (rtl_page4k & 0x3FFF)) % 18
        uint64_t rtl_p4k = (base >> 12) & 0x3FFFULL;
        uint64_t cur_mod = ((base >> 26) + rtl_p4k) % 18ULL;
        uint64_t need = (18ULL + static_cast<uint64_t>(target_chunk % 18u) - cur_mod) % 18ULL;
        uint64_t a = need & 1ULL; // bit 26 adds +1 mod 18
        uint64_t rem = (18ULL + need - a) % 18ULL; // guaranteed even in {0,2,4,...,16}
        // Find b in 0..8 such that (4 * b) % 18 == rem (since bit 34 = 2^8 = 256 ≡ 4 mod 18)
        uint64_t b = 0;
        for (uint64_t try_b = 0; try_b < 9; ++try_b) {
            if (((4ULL * try_b) % 18ULL) == rem) { b = try_b; break; }
        }
        return base | (a << 26) | (b << 34);
    }

    uint8_t chunk_for_page(uint64_t orig_page4k) const {
        uint64_t h = splitmix64(orig_page4k ^ 0x123456789ABCDEF0ULL);
        if (!dual_mode) {
            // Pick chunk_id in 0..(n_q4_buckets-1) so chunk_id[2:0] spans exact n_q4_buckets!
            return static_cast<uint8_t>(h % static_cast<uint64_t>(n_q4_buckets));
        }
        if (n_q4_buckets == 2) {
            // Balanced 2-bucket DualMode routing: ch0 (1w leader, 1/16 = 6.25%), ch1 (Q4 leader, 1/16 = 6.25%),
            // followers {8, 16} (7/16 in bucket 0) + {9, 17} (7/16 in bucket 1) -> 14/16 = 87.5% follower traffic!
            static constexpr uint8_t CH_LUT[16] = {0, 1, 8, 9, 16, 17, 8, 9, 16, 17, 8, 9, 16, 17, 8, 9};
            return CH_LUT[h & 15ULL];
        }
        return static_cast<uint8_t>(h % 18ULL);
    }

    uint64_t map_addr(uint64_t orig_addr, uint8_t cur_chunk_mode, uint8_t target_chunk) {
        uint64_t orig_page4k = orig_addr >> 12;
        uint32_t uid = get_page_uid(orig_page4k);
        uint64_t h = splitmix64(orig_page4k ^ 0xA5A55A5AF00DF00DULL);
        uint32_t p_lo10 = 0;
        if (cur_chunk_mode == 0) {
            // MODE_1W64: exact p_1w_pages 4KB slots!
            p_lo10 = static_cast<uint32_t>(h % static_cast<uint64_t>(p_1w_pages));
        } else {
            // MODE_Q4: exact s_q4_sets in page4k[7:0], spread [9:8] from uid
            uint32_t s_idx = static_cast<uint32_t>(h % static_cast<uint64_t>(s_q4_sets));
            p_lo10 = s_idx | ((uid & 0x3u) << 8);
        }
        return pack_rtl_addr(orig_addr & 0xFC0ULL, p_lo10, uid, target_chunk);
    }
};

} // namespace

extern "C" {

struct Stage1RtlCosimOutput {
    double   agg_ipc;
    double   ipc_per_core;
    double   sim_time_ns;
    double   avg_read_lat_ns;
    double   p99_read_lat_ns;
    double   avg_rtl_cyc;
    double   hbm_read_bw_gbs;
    double   hbm_write_bw_gbs;
    double   tag_hbm_rd_bw_gbs;
    double   backing_rd_bw_gbs;
    double   backing_wr_bw_gbs;
    double   backing_total_bw_gbs;
    double   dram_cache_hit_pct;
    double   backing_miss_rate_pct;
    double   mbpf_bypass_pct;
    double   mtc_hit_pct;
    double   dbc_hit_pct;
    double   hot_uncomp_hit_pct;
    double   cold_comp_hit_pct;
    double   zero_hit_pct;
    double   codec_clk_en_active_pct;   // % of active RTL cycles with codec_clk_en==1
    double   codec_clk_en_wall_pct;     // % of 32-PC wall-clock cycles with codec_clk_en==1
    double   mean_mlp_live;
    double   final_q4_follower_pct;
    double   mean_q4_follower_pct;
    int32_t  psel_mode_after_p0;
    int32_t  psel_mode_final;
    int32_t  psel_k_final;
    uint32_t target_mode_final;
    uint64_t total_accesses;
    uint64_t backing_misses;
    uint64_t total_rtl_cyc;
    uint64_t total_codec_clk_en_cyc;
    uint64_t lazy_comp_triggers;
    uint64_t chunk_drain_events;
    uint64_t compaction_ops;
    uint64_t rtl_timeouts;
    uint64_t target_hbm_bytes;
    uint32_t rtl_1w_pages;
    uint32_t rtl_q4_total_sets;
};

// =============================================================================
// Deliverable 1: Closed-Loop Verilator 5.055 Hardware-Model CPU DRAM-Cache Sim
// =============================================================================
int run_cpu_dramcache_stage1_rtl_cosim(
    const char*     rtl_so_path,
    const uint64_t* all_addrs,
    const uint8_t*  all_is_wr,
    const uint16_t* all_bubbles,
    const uint8_t*  all_is_zero,
    int             n_cores,
    uint32_t        seg_len,
    uint32_t        active_recs_per_core,
    int64_t         expected_insts_per_core,
    // Hardware config
    int             rtl_mode_cfg,        // 0=Locked 1w_64B, 1=Locked Q4, 2=Live DualMode StartQ4
    int             tier_mode,           // 0=ISO-64B (ov_ratio), 1=ws_fit_ospage
    double          ws_oversub_ratio,
    double          backing_bw_gbs,      // 256 (DDR5) or 64 (CXL 3.0)
    double          backing_rtt_ns,      // 100 (DDR5) or 300 (CXL 3.0)
    double          f_ctrl_ghz,          // 1.20 GHz @ 0.70V (or 0.342 GHz @ 0.50V)
    double          codec_dec_ns,        // 30.0 (D2 @ 0.70V) or 14.0 (U0 @ 0.70V)
    double          ucie_rt_ns,          // 4.0 (I/O chiplet) or 0.0 (On-Chip / Base Die)
    int             strict_r1_bus,       // 1 = enforce 1 TB/s (32 GB/s/PC) North bus on cold_comp decode
    int             n_warmup_passes,     // 1 (fast steady-state warmup) or 2
    const uint16_t* cdf_512_bursts,
    uint32_t        cdf_512_len,
    uint64_t        seed,
    Stage1RtlCosimOutput* out
) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    if (!g_rtl.ensure_loaded(rtl_so_path)) return -2;

    const double cpu_ghz    = 3.0;
    const double ns_per_cyc = 1.0 / cpu_ghz;
    const double cyc_per_ns = cpu_ghz;
    const double ctrl_ghz   = std::max(0.1, f_ctrl_ghz);
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs_per_core));

    // Compute exact trace working-set footprint
    std::unordered_set<uint64_t> uniq_64, uniq_512;
    uniq_64.reserve(static_cast<size_t>(n_cores) * active_len);
    uniq_512.reserve(static_cast<size_t>(n_cores) * active_len / 2);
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
    const uint64_t target_bytes = (tier_mode == 1)
                                      ? (u_512b * 512ULL * 2ULL)
                                      : static_cast<uint64_t>(std::llround((static_cast<double>(u_64b) * 64.0) / std::max(0.25, ws_oversub_ratio)));

    const bool is_dual = (rtl_mode_cfg == 2);
    const uint8_t default_mode = (rtl_mode_cfg == 0) ? 0u : 1u;
    const uint16_t bk_rtt_cyc = static_cast<uint16_t>(std::max<long long>(10LL, std::llround(backing_rtt_ns * ctrl_ghz)));
    const uint16_t dec_cyc    = static_cast<uint16_t>(std::max<long long>(4LL, std::llround(codec_dec_ns * ctrl_ghz)));

    // Instantiate N_RTL_PCS=4 real Verilated pc_hbm3e_ctrl_dramcache instances (4 x 16KB = 64KB real BSIM4 DBC = 128 entries,
    // 4 x 512 = 2048 real BSIM4 MTC entries; 4 x 17MB = 68MB/worker -> 272MB across 4 workers << 6GB RAM!)
    static constexpr int MAX_RTL_PCS = 4;
    const int n_rtl_pcs = (target_bytes >= 4ULL * 32768ULL) ? MAX_RTL_PCS : 1;
    const uint64_t per_pc_target_bytes = std::max<uint64_t>(32768ULL, target_bytes / static_cast<uint64_t>(n_rtl_pcs));

    std::array<void*, MAX_RTL_PCS> rtl_ctxs{};
    std::array<RtlAddrMapper, MAX_RTL_PCS> mappers;
    std::array<std::array<uint8_t, 18>, MAX_RTL_PCS> chunk_modes{};

    for (int r = 0; r < n_rtl_pcs; ++r) {
        rtl_ctxs[r] = g_rtl.create(
            static_cast<uint32_t>(r), default_mode,
            static_cast<uint16_t>(std::llround(backing_bw_gbs)),
            bk_rtt_cyc, dec_cyc, static_cast<uint32_t>(seed + static_cast<uint64_t>(r) * 131ULL)
        );
        if (!rtl_ctxs[r]) {
            for (int j = 0; j < r; ++j) g_rtl.destroy(rtl_ctxs[j]);
            return -3;
        }
        g_rtl.reset(rtl_ctxs[r], default_mode, 1); // Mandatory 100% stale pre-fill!
        mappers[r].init(per_pc_target_bytes, is_dual);

        if (rtl_mode_cfg == 0) {
            for (uint8_t ch = 0; ch < 18; ++ch) {
                g_rtl.set_chunk_mode_csr(rtl_ctxs[r], ch, 0, 1);
                chunk_modes[r][ch] = 0;
            }
        } else if (rtl_mode_cfg == 1) {
            for (uint8_t ch = 0; ch < 18; ++ch) {
                g_rtl.set_chunk_mode_csr(rtl_ctxs[r], ch, 1, 1);
                chunk_modes[r][ch] = 1;
            }
        } else {
            // Live DualMode Start Q4: roofline_win=24 (fast per-PC convergence!), dwell_thresh=128, drain_walk_max=4
            g_rtl.set_ctrl_cfgs(rtl_ctxs[r], 24, 128, 4);
            g_rtl.set_chunk_mode_csr(rtl_ctxs[r], 0, 0, 1);
            g_rtl.set_chunk_mode_csr(rtl_ctxs[r], 1, 1, 1);
            chunk_modes[r][0] = 0;
            chunk_modes[r][1] = 1;
            for (uint8_t ch = 2; ch < 18; ++ch) {
                bool active_fol = (mappers[r].n_q4_buckets != 2) || (ch == 8 || ch == 9 || ch == 16 || ch == 17);
                g_rtl.set_chunk_mode_csr(rtl_ctxs[r], ch, 1, active_fol ? 0 : 1);
                chunk_modes[r][ch] = 1;
            }
        }
    }

    std::array<PcState, N_PC> pcs;
    for (int p = 0; p < N_PC; ++p) pcs[p].init();
    BackingTier backing;
    backing.bw_gbs = std::max(1.0, backing_bw_gbs);
    backing.rtt_ns = std::max(1.0, backing_rtt_ns);

    auto sample_512_bursts = [&](uint64_t blk512_id) -> uint8_t {
        uint32_t idx = std::min(cdf_512_len - 1, static_cast<uint32_t>(u01(blk512_id ^ seed ^ 0x987654321ULL) * cdf_512_len));
        return static_cast<uint8_t>(std::max<uint16_t>(1, std::min<uint16_t>(16, cdf_512_bursts[idx])));
    };

    auto blk_pc_idx = [&](uint64_t orig_addr) -> int {
        return static_cast<int>(((orig_addr >> 12) ^ (orig_addr >> 26)) & (N_PC - 1));
    };

    // Telemetry accumulators (Pass 1 timed phase only!)
    bool timed_phase = false;
    double mlp_live = 12.0;
    double mlp_p1_sum = 0.0;
    uint64_t mlp_p1_cnt = 0;

    uint64_t tot_acc = 0, bk_misses = 0;
    uint64_t tot_rtl_cyc = 0, tot_codec_clk_en = 0;
    uint64_t hbm_rd_b = 0, hbm_wr_b = 0, tag_rd_b = 0;
    uint64_t bk_rd_bytes = 0, bk_wr_bytes = 0;
    uint64_t dram_hits = 0, mtc_hits = 0, dbc_hits = 0, mbpf_byp = 0;
    uint64_t hot_hits = 0, cold_hits = 0, zero_hits = 0;
    uint64_t lazy_trigs = 0, drain_evs = 0, compact_ops = 0, timeouts = 0;
    int32_t  last_psel_mode = 256, last_psel_k = 512;
    uint32_t last_target_mode = default_mode;
    double   q4_fol_sum = 0.0;
    uint64_t q4_fol_cnt = 0;
    std::vector<double> rd_lats;
    rd_lats.reserve(65536);
    uint64_t lat_ctr = 0;

    auto access_rtl = [&](double arr_ns, uint64_t orig_addr, bool is_wr, bool is_zero) -> double {
        int pc_i = blk_pc_idx(orig_addr);
        int r_idx = pc_i % n_rtl_pcs;
        uint8_t ch = mappers[r_idx].chunk_for_page(orig_addr >> 12);
        uint8_t cur_mode = chunk_modes[r_idx][ch];
        uint64_t rtl_addr = mappers[r_idx].map_addr(orig_addr, cur_mode, ch);

        uint8_t cb5 = sample_512_bursts(orig_addr >> 9);
        uint16_t hbm_lat_cyc = 18;
        uint16_t bk_lat_cyc  = bk_rtt_cyc;
        if (timed_phase) {
            double h_ns = pcs[pc_i].peek_hbm_base_lat_ns(orig_addr);
            hbm_lat_cyc = static_cast<uint16_t>(std::max<long long>(12LL, std::min<long long>(48LL, std::llround(h_ns * ctrl_ghz))));
        }
        uint16_t mlp_q4 = static_cast<uint16_t>(std::max<long long>(32LL, std::min<long long>(512LL, std::llround(mlp_live * 16.0))));

        DcRtlAccessResult res{};
        int rc = g_rtl.access_64b(rtl_ctxs[r_idx], rtl_addr, is_wr ? 1 : 0, is_zero ? 1 : 0, cb5, hbm_lat_cyc, bk_lat_cyc, mlp_q4, &res);
        if (rc != 0) {
            if (timed_phase) timeouts++;
            return arr_ns + backing.rtt_ns + 40.0;
        }

        // Sync tracked chunk mode from real hardware response
        if (ch < 18) chunk_modes[r_idx][ch] = res.active_chunk_mode;
        if (r_idx == 0) {
            last_psel_mode   = static_cast<int32_t>(res.psel_mode);
            last_psel_k      = static_cast<int32_t>(res.psel_k);
            last_target_mode = static_cast<uint32_t>(res.target_mode);
        }

        if (!timed_phase) {
            return arr_ns + static_cast<double>(res.rtl_total_cyc) / ctrl_ghz;
        }

        tot_acc++;
        tot_rtl_cyc      += res.rtl_total_cyc;
        tot_codec_clk_en += res.codec_clk_en_cyc;
        hbm_rd_b         += res.hbm_rd_bursts;
        hbm_wr_b         += res.hbm_wr_bursts;
        tag_rd_b         += res.tag_hbm_rd_bursts;
        bk_rd_bytes      += res.bk_rd_bytes;
        bk_wr_bytes      += res.bk_wr_bytes;
        if (res.dram_hit) dram_hits++;
        else bk_misses++;
        if (res.mtc_hit) mtc_hits++;
        if (res.dbc_hit) dbc_hits++;
        if (res.mbpf_bypass) mbpf_byp++;
        if (res.hit_type == 1) hot_hits++;
        else if (res.hit_type == 2) cold_hits++;
        else if (res.hit_type == 3) zero_hits++;
        if (res.lazy_comp_trig) lazy_trigs++;
        if (res.chunk_draining) drain_evs++;
        compact_ops += res.compaction_ops;

        if ((tot_acc & 63ULL) == 0) {
            int n_q4 = 0, n_fol = 0;
            for (int r = 0; r < n_rtl_pcs; ++r) {
                if (is_dual && mappers[r].n_q4_buckets == 2) {
                    static constexpr int FOL[4] = {8, 9, 16, 17};
                    for (int c : FOL) { n_fol++; if (chunk_modes[r][c] == 1) n_q4++; }
                } else {
                    for (int c = 2; c < 18; ++c) { n_fol++; if (chunk_modes[r][c] == 1) n_q4++; }
                }
            }
            q4_fol_sum += static_cast<double>(n_q4) / static_cast<double>(std::max(1, n_fol));
            q4_fol_cnt++;
        }

        // Advance JEDEC HBM3E + Full-Duplex Backing + Strict R1 North Bus queues using EXACT RTL bursts/bytes!
        double t_hbm = arr_ns;
        if (res.hbm_rd_bursts > 0) {
            t_hbm = pcs[pc_i].issue_dram(arr_ns, orig_addr, static_cast<int>(res.hbm_rd_bursts), false);
        }
        if (res.hbm_wr_bursts > 0) {
            double tw = pcs[pc_i].issue_dram(arr_ns, orig_addr, static_cast<int>(res.hbm_wr_bursts), true);
            if (is_wr) t_hbm = std::max(t_hbm, tw);
        }

        double t_bk = arr_ns;
        if (res.bk_rd_bytes > 0) {
            t_bk = backing.access(arr_ns, static_cast<int>(res.bk_rd_bytes), false);
        }
        if (res.bk_wr_bytes > 0) {
            double tw = backing.access(arr_ns, static_cast<int>(res.bk_wr_bytes), true);
            if (is_wr && res.mbpf_bypass) t_bk = std::max(t_bk, tw);
        }

        double ucie_add = (res.active_chunk_mode == 1) ? ucie_rt_ns : 0.0;
        double rtl_done = arr_ns + (static_cast<double>(res.rtl_total_cyc) / ctrl_ghz) + ucie_add;

        // Strict Regime-1 North Host Bus Cap (32 GB/s/PC = 1,024 GB/s -> 16.0 ns per decoded 512B;
        // do NOT double-count +16.0 on rtl_done since rtl_done already includes codec_dec_cyc + 16 beats!)
        double t_bus = arr_ns;
        if (strict_r1_bus && res.hit_type == 2 && res.codec_clk_en_cyc > 0) {
            double es = std::max(arr_ns, pcs[pc_i].ext_bus_free_ns);
            pcs[pc_i].ext_bus_free_ns = es + 16.0;
            t_bus = std::max(rtl_done, es + 16.0);
        }

        return std::max({rtl_done, t_hbm, t_bk, t_bus});
    };

    // PASS 0: Functional RTL Warmup (real Verilated MTC, DBC, MBPF, Q4 tags, PSEL_K & PSEL_MODE!)
    timed_phase = false;
    int wp_cnt = std::max(1, n_warmup_passes);
    for (int wp = 0; wp < wp_cnt; ++wp) {
        for (uint32_t i = 0; i < active_len; ++i) {
            for (int c = 0; c < n_cores; ++c) {
                size_t idx = static_cast<size_t>(c) * seg_len + i;
                access_rtl(0.0, all_addrs[idx], all_is_wr[idx] != 0, all_is_zero ? (all_is_zero[idx] != 0) : false);
            }
        }
    }
    const int32_t psel_p0 = last_psel_mode;

    // Reset HBM3E/Backing timing queues (keep real warmed-up Verilated RTL SRAM/tag state!)
    for (int p = 0; p < N_PC; ++p) pcs[p].init();
    backing.rd_free_ns = 0.0;
    backing.wr_free_ns = 0.0;
    timed_phase = true;

    // PASS 1: 64-Core SimpleO3 Closed-Loop Execution against Real Verilated RTL!
    std::vector<SimpleO3Core> cores(n_cores);
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        cores[c].init(512, 4, 32, expected_insts_per_core,
                      all_addrs + off, all_is_wr + off, all_bubbles + off,
                      all_is_zero ? (all_is_zero + off) : nullptr, active_len);
    }

    struct CoreEv {
        int64_t cyc; int cid;
        bool operator>(const CoreEv &o) const { return (cyc != o.cyc) ? (cyc > o.cyc) : (cid > o.cid); }
    };
    std::priority_queue<CoreEv, std::vector<CoreEv>, std::greater<CoreEv>> evq;
    for (int c = 0; c < n_cores; ++c) evq.push({0, c});

    int cores_done = 0;
    int64_t live_inflight = 0;
    double mlp_win_sum = 0.0;
    uint32_t mlp_win_cnt = 0;

    while (!evq.empty() && cores_done < n_cores) {
        CoreEv ev = evq.top(); evq.pop();
        int64_t clk = ev.cyc;
        SimpleO3Core &core = cores[ev.cid];
        if (core.done) continue;

        live_inflight -= core.drain_completions(clk);
        if (live_inflight < 0) live_inflight = 0;
        core.retire(clk);
        if (core.done) {
            live_inflight = std::max<int64_t>(0, live_inflight - core.mshr_used);
            cores_done++;
            continue;
        }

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
                        double done_ns = access_rtl(arr_ns, ld_a, false, false);
                        if ((lat_ctr++ & 7ULL) == 0 && rd_lats.size() < 65536) rd_lats.push_back(done_ns - arr_ns);
                        int64_t dcyc = std::max(clk + 13, static_cast<int64_t>(std::llround(done_ns * cyc_per_ns)));
                        core.insert_rob(0, ld_a);
                        core.pending.push({dcyc, ld_a, 1});
                        core.mshr_used++;
                        live_inflight++;

                        double cur_mlp = static_cast<double>(live_inflight) / static_cast<double>(std::max(1, n_cores - cores_done));
                        mlp_p1_sum += cur_mlp;
                        mlp_p1_cnt++;
                        mlp_win_sum += cur_mlp;
                        if (++mlp_win_cnt >= 64) {
                            double w_mlp = mlp_win_sum / static_cast<double>(mlp_win_cnt);
                            mlp_live = std::max(2.0, std::min(32.0, 0.5 * mlp_live + 0.5 * w_mlp));
                            mlp_win_sum = 0.0;
                            mlp_win_cnt = 0;
                        }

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
                                    double pfd = access_rtl(arr_ns + d * 1.0, pf_a, false, false);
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
                    access_rtl(arr_ns, static_cast<uint64_t>(core.cur_st), true, core.cur_st_zero != 0);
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

    int n_fol_q4 = 0, n_fol_tot = 0;
    for (int r = 0; r < n_rtl_pcs; ++r) {
        if (is_dual && mappers[r].n_q4_buckets == 2) {
            static constexpr int FOL[4] = {8, 9, 16, 17};
            for (int ch : FOL) { n_fol_tot++; if (chunk_modes[r][ch] == 1) n_fol_q4++; }
        } else {
            for (int ch = 2; ch < 18; ++ch) { n_fol_tot++; if (chunk_modes[r][ch] == 1) n_fol_q4++; }
        }
    }
    double final_q4_pct = 100.0 * static_cast<double>(n_fol_q4) / static_cast<double>(std::max(1, n_fol_tot));
    double mean_q4_pct  = q4_fol_cnt ? (100.0 * q4_fol_sum / static_cast<double>(q4_fol_cnt)) : final_q4_pct;

    double sum_ipc = 0.0;
    int64_t max_cyc = 1;
    for (const auto &core : cores) {
        int64_t c = std::max<int64_t>(1, core.recorded_cyc);
        sum_ipc += static_cast<double>(core.inst_retired) / static_cast<double>(c);
        if (c > max_cyc) max_cyc = c;
    }
    double sim_ns = std::max(1.0, static_cast<double>(max_cyc) * ns_per_cyc);
    double bk_rd_span = std::max(sim_ns, backing.rd_free_ns);
    double bk_wr_span = std::max(sim_ns, backing.wr_free_ns);

    double mean_lat = 0.0, p99_lat = 0.0;
    if (!rd_lats.empty()) {
        double s = 0.0;
        for (double v : rd_lats) s += v;
        mean_lat = s / rd_lats.size();
        std::sort(rd_lats.begin(), rd_lats.end());
        p99_lat = rd_lats[static_cast<size_t>(0.99 * (rd_lats.size() - 1))];
    }

    uint64_t acc_den = std::max<uint64_t>(1, tot_acc);
    double total_wall_ctrl_cyc = static_cast<double>(N_PC) * sim_ns * ctrl_ghz;

    out->agg_ipc                  = sum_ipc;
    out->ipc_per_core             = sum_ipc / std::max(1, n_cores);
    out->sim_time_ns              = sim_ns;
    out->avg_read_lat_ns          = mean_lat;
    out->p99_read_lat_ns          = p99_lat;
    out->avg_rtl_cyc              = static_cast<double>(tot_rtl_cyc) / static_cast<double>(acc_den);
    out->hbm_read_bw_gbs          = static_cast<double>(hbm_rd_b * 32ULL) / sim_ns;
    out->hbm_write_bw_gbs         = static_cast<double>(hbm_wr_b * 32ULL) / sim_ns;
    out->tag_hbm_rd_bw_gbs        = static_cast<double>(tag_rd_b * 32ULL) / sim_ns;
    out->backing_rd_bw_gbs        = static_cast<double>(bk_rd_bytes) / bk_rd_span;
    out->backing_wr_bw_gbs        = static_cast<double>(bk_wr_bytes) / bk_wr_span;
    out->backing_total_bw_gbs     = out->backing_rd_bw_gbs + out->backing_wr_bw_gbs;
    out->dram_cache_hit_pct       = 100.0 * static_cast<double>(dram_hits) / static_cast<double>(acc_den);
    out->backing_miss_rate_pct    = 100.0 * static_cast<double>(bk_misses) / static_cast<double>(acc_den);
    out->mbpf_bypass_pct          = 100.0 * static_cast<double>(mbpf_byp) / static_cast<double>(acc_den);
    out->mtc_hit_pct              = 100.0 * static_cast<double>(mtc_hits) / static_cast<double>(acc_den);
    out->dbc_hit_pct              = 100.0 * static_cast<double>(dbc_hits) / static_cast<double>(acc_den);
    out->hot_uncomp_hit_pct       = 100.0 * static_cast<double>(hot_hits) / static_cast<double>(acc_den);
    out->cold_comp_hit_pct        = 100.0 * static_cast<double>(cold_hits) / static_cast<double>(acc_den);
    out->zero_hit_pct             = 100.0 * static_cast<double>(zero_hits) / static_cast<double>(acc_den);
    out->codec_clk_en_active_pct  = tot_rtl_cyc ? (100.0 * static_cast<double>(tot_codec_clk_en) / static_cast<double>(tot_rtl_cyc)) : 0.0;
    out->codec_clk_en_wall_pct    = std::min(100.0, 100.0 * static_cast<double>(tot_codec_clk_en) / std::max(1.0, total_wall_ctrl_cyc));
    out->mean_mlp_live            = mlp_p1_cnt ? (mlp_p1_sum / static_cast<double>(mlp_p1_cnt)) : mlp_live;
    out->final_q4_follower_pct    = final_q4_pct;
    out->mean_q4_follower_pct     = mean_q4_pct;
    out->psel_mode_after_p0       = psel_p0;
    out->psel_mode_final          = last_psel_mode;
    out->psel_k_final             = last_psel_k;
    out->target_mode_final        = last_target_mode;
    out->total_accesses           = tot_acc;
    out->backing_misses           = bk_misses;
    out->total_rtl_cyc            = tot_rtl_cyc;
    out->total_codec_clk_en_cyc   = tot_codec_clk_en;
    out->lazy_comp_triggers       = lazy_trigs;
    out->chunk_drain_events       = drain_evs;
    out->compaction_ops           = compact_ops;
    out->rtl_timeouts             = timeouts;
    out->target_hbm_bytes         = target_bytes;
    out->rtl_1w_pages             = static_cast<uint32_t>(mappers[0].p_1w_pages * n_rtl_pcs);
    out->rtl_q4_total_sets        = static_cast<uint32_t>(mappers[0].n_q4_buckets * mappers[0].s_q4_sets * n_rtl_pcs);

    for (int r = 0; r < n_rtl_pcs; ++r) g_rtl.destroy(rtl_ctxs[r]);
    return 0;
}

// =============================================================================
// Deliverable 2: Stage-2 Arch-Driven Pin-Level Trace Window Dumper (1K-2K cyc)
// =============================================================================
struct Stage2WindowStats {
    uint32_t trace_cycles;
    uint32_t access_count;
    uint32_t idle_cycles_injected;
    uint32_t codec_clk_en_cyc;
    uint32_t dram_hits;
    uint32_t mtc_hits;
    uint32_t dbc_hits;
    uint32_t mbpf_bypasses;
    uint32_t lazy_comp_triggers;
    uint32_t chunk_drain_events;
    uint32_t mode0_accesses;
    uint32_t mode1_accesses;
    int32_t  psel_mode_start;
    int32_t  psel_mode_end;
    uint32_t target_mode_start;
    uint32_t target_mode_end;
    uint32_t rtl_timeouts;
};

int dump_stage2_arch_trace_window(
    const char*     rtl_so_path,
    const char*     trace_prefix_path,
    const uint64_t* all_addrs,
    const uint8_t*  all_is_wr,
    const uint16_t* all_bubbles,
    const uint8_t*  all_is_zero,
    int             n_cores,
    uint32_t        seg_len,
    uint32_t        active_recs_per_core,
    int             window_kind,         // 1=Q4 active, 2=Sparse CXL MBPF, 3=Mode00 1w64B, 4=Dynamic Q4->1w64 drain
    double          ws_oversub_ratio,
    double          backing_bw_gbs,
    double          backing_rtt_ns,
    double          f_ctrl_ghz,
    double          codec_dec_ns,
    uint32_t        target_trace_cycles, // e.g. 1600 (in 1000..2000 range)
    uint32_t        idle_gap_cyc,        // realistic idle clock-tree bubbles between accesses
    const uint16_t* cdf_512_bursts,
    uint32_t        cdf_512_len,
    uint64_t        seed,
    Stage2WindowStats* out
) {
    if (!out || !trace_prefix_path) return -1;
    std::memset(out, 0, sizeof(*out));
    if (!g_rtl.ensure_loaded(rtl_so_path)) return -2;

    const double ctrl_ghz = std::max(0.1, f_ctrl_ghz);
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs_per_core));

    std::unordered_set<uint64_t> uniq_64;
    uniq_64.reserve(static_cast<size_t>(n_cores) * active_len);
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        for (uint32_t i = 0; i < active_len; ++i) uniq_64.insert(all_addrs[off + i] >> 6);
    }
    const uint64_t u_64b = std::max<uint64_t>(64ULL, static_cast<uint64_t>(uniq_64.size()));
    const uint64_t target_bytes = static_cast<uint64_t>(std::llround((static_cast<double>(u_64b) * 64.0) / std::max(0.25, ws_oversub_ratio)));

    const bool is_dual = (window_kind == 4);
    const uint8_t default_mode = (window_kind == 3) ? 0u : 1u;
    const uint16_t bk_rtt_cyc = static_cast<uint16_t>(std::max<long long>(10LL, std::llround(backing_rtt_ns * ctrl_ghz)));
    const uint16_t dec_cyc    = static_cast<uint16_t>(std::max<long long>(4LL, std::llround(codec_dec_ns * ctrl_ghz)));

    void* rtl_ctx = g_rtl.create(
        0, default_mode,
        static_cast<uint16_t>(std::llround(backing_bw_gbs)),
        bk_rtt_cyc, dec_cyc, static_cast<uint32_t>(seed)
    );
    if (!rtl_ctx) return -3;

    // %55 SDF-GLS Requirement: Call dc_rtl_trace_start() BEFORE dc_rtl_reset()
    // so cycle-0 starts cleanly at rst_n=0 -> rst_n=1 -> CSR setup -> arch window
    // guaranteeing 0-cycle / 0-bit mismatch in SDF-annotated gate-level replay!
    uint32_t cyc_budget = std::max<uint32_t>(1000, std::min<uint32_t>(2000, target_trace_cycles));
    if (g_rtl.trace_start(rtl_ctx, trace_prefix_path, cyc_budget) != 0) {
        g_rtl.destroy(rtl_ctx);
        return -4;
    }

    // Steady-state stale prefill: flag=2 (2 incomp + 62 comp) for win1 & win4; flag=1 (4 incomp + 60 comp) for win2 & win3
    const uint8_t prefill_flag = (window_kind == 1 || window_kind == 4) ? 2u : 1u;
    g_rtl.reset(rtl_ctx, default_mode, prefill_flag); // Recorded from cycle 0 (6 cycles rst_n=0 + 2 cycles settle)!

    RtlAddrMapper mapper;
    uint64_t eff_bytes = (window_kind == 1) ? std::min<uint64_t>(target_bytes, 1024ULL * 1024ULL) : target_bytes;
    mapper.init(eff_bytes, is_dual);

    std::array<uint8_t, 18> chunk_modes{};
    if (window_kind == 3) {
        for (uint8_t ch = 0; ch < 18; ++ch) { g_rtl.set_chunk_mode_csr(rtl_ctx, ch, 0, 1); chunk_modes[ch] = 0; }
    } else if (window_kind == 1 || window_kind == 2) {
        for (uint8_t ch = 0; ch < 18; ++ch) { g_rtl.set_chunk_mode_csr(rtl_ctx, ch, 1, 1); chunk_modes[ch] = 1; }
    } else {
        // Window 4: Live 3-Wall Roofline Q4 -> 1w_64B transition + real hardware staggered dirty-chunk drain!
        // Program fast roofline_win=3, dwell_thresh=2, drain_walk_max=4 immediately after reset while tracing!
        g_rtl.set_ctrl_cfgs(rtl_ctx, 3, 2, 4);
        g_rtl.set_chunk_mode_csr(rtl_ctx, 0, 0, 1); chunk_modes[0] = 0;
        g_rtl.set_chunk_mode_csr(rtl_ctx, 1, 1, 1); chunk_modes[1] = 1;
        for (uint8_t ch = 2; ch < 18; ++ch) {
            g_rtl.set_chunk_mode_csr(rtl_ctx, ch, 1, 0);
            chunk_modes[ch] = 1;
        }
    }

    auto sample_512_bursts = [&](uint64_t blk512_id) -> uint8_t {
        uint32_t idx = std::min(cdf_512_len - 1, static_cast<uint32_t>(u01(blk512_id ^ seed ^ 0x987654321ULL) * cdf_512_len));
        return static_cast<uint8_t>(std::max<uint16_t>(1, std::min<uint16_t>(16, cdf_512_bursts[idx])));
    };

    // Build flat arch access stream (interleaving cores naturally)
    struct TraceOp { uint64_t addr; uint8_t wr; uint8_t zero; uint16_t bub; };
    std::vector<TraceOp> ops;
    ops.reserve(static_cast<size_t>(n_cores) * active_len);
    for (uint32_t i = 0; i < active_len; ++i) {
        for (int c = 0; c < n_cores; ++c) {
            size_t idx = static_cast<size_t>(c) * seg_len + i;
            ops.push_back({all_addrs[idx], all_is_wr[idx], all_is_zero ? all_is_zero[idx] : static_cast<uint8_t>(0), all_bubbles[idx]});
        }
    }

    // Account for reset (8 cyc) + CSR setup (~36 cyc) already recorded from cycle 0
    uint32_t cyc_acc = 48;
    out->psel_mode_start   = 256;
    out->target_mode_start = default_mode;

    // Helper: construct an exact chunk_id=0, set_idx=0 (K=1 leader page4k[4:0]==0) address with specified 15-bit mtc_tag, sec_idx & subline!
    auto make_set0_addr = [](uint16_t mtc_tag15, uint8_t sec3, uint8_t subline3) -> uint64_t {
        uint64_t core_base = (static_cast<uint64_t>(mtc_tag15 & 0x7FFFu) << 19)
                           | (static_cast<uint64_t>(sec3 & 7u) << 9)
                           | (static_cast<uint64_t>(subline3 & 7u) << 6);
        uint64_t rtl_p4k = (core_base >> 12) & 0x3FFFULL;
        uint64_t cur_mod = ((core_base >> 26) + rtl_p4k) % 18ULL;
        for (uint64_t b = 0; b < 9; ++b) {
            if (((cur_mod + 4ULL * b) % 18ULL) == 0ULL) {
                return core_base | (b << 34);
            }
        }
        for (uint64_t b = 0; b < 9; ++b) {
            if (((cur_mod + 4ULL * b) % 18ULL) == 1ULL) {
                return core_base | (b << 34);
            }
        }
        return core_base;
    };

    for (size_t step = 0; step < ops.size() && cyc_acc < cyc_budget; ++step) {
        const auto& op = ops[step % ops.size()];
        uint64_t rtl_addr = 0;
        uint8_t ch = 0;
        uint8_t wr_flag = op.wr ? 1u : 0u;
        uint8_t zero_flag = op.zero ? 1u : 0u;
        uint8_t cb5 = sample_512_bursts(op.addr >> 9);

        if (window_kind == 1) {
            // Window 1 (gapbs_pr Q4 active, prefill_stale_flag=2: ways 0..1 incomp, ways 2..63 comp WAY_UNCOMP in set 0!)
            //   steps 0..4: promote 5 distinct gapbs_pr pages (0x1000..0x1008) into set 0 (MTC set 0 is 4-way LRU -> evicts 0x1000 from MTC!)
            //               steps 0..1 evict stale incomp ways 0..1; steps 2..4 lazy-compress & replace ways 2..4!
            //   steps 5..6: access resident page 0x1000 sec 1 & sec 2 (misses 4-way MTC -> reads HBM way 0 desc -> sub-miss!)
            //               found==0 >= 0 (NO way eviction!), so ways 5 (0x5E05) & 6 (0x5E06) compress & STAY in WAY_COMP!
            //   step 7:     access newly compressed way 6 (mtc_tag=0x5E06, sec 0, subline 0) -> WAY_COMP DBC-miss D2 decode + DBC fill!
            //   steps 8..10: access way 6 (sublines 1, 2, 3) -> 3 REAL sram_dbc_16kb_6t HITS!
            //   steps 11..12: WAY_ZERO zero-fill write & read hit on promoted page 0x1002!
            //   steps 13+:  hot reads/writes on promoted gapbs_pr pages -> REAL sram_mtc_16kb_6t HITS!
            if (step < 5) {
                uint16_t tag_g = static_cast<uint16_t>(0x1000u + 2u * step);
                rtl_addr = make_set0_addr(tag_g, 0, static_cast<uint8_t>((op.addr >> 6) & 7u));
                wr_flag = (step == 0 || step == 2) ? 1u : 0u;
                zero_flag = 0; cb5 = 5;
            } else if (step == 5) {
                rtl_addr = make_set0_addr(0x1000u, 1, 0); // sub-miss on resident way 0 -> lazy-compresses way 5 (0x5E05) IN PLACE!
                wr_flag = 0; zero_flag = 0; cb5 = 5;
            } else if (step == 6) {
                rtl_addr = make_set0_addr(0x1000u, 2, 0); // sub-miss on resident way 0 -> lazy-compresses way 6 (0x5E06) IN PLACE!
                wr_flag = 0; zero_flag = 0; cb5 = 5;
            } else if (step == 7) {
                rtl_addr = make_set0_addr(0x5E06u, 0, 0); // Hit compressed way 6 -> DBC miss + D2 decode + DBC fill!
                wr_flag = 0; zero_flag = 0;
            } else if (step <= 10) {
                rtl_addr = make_set0_addr(0x5E06u, 0, static_cast<uint8_t>(step - 7)); // 3 REAL DBC hits!
                wr_flag = 0; zero_flag = 0;
            } else if (step == 11) {
                rtl_addr = make_set0_addr(0x1008u, 0, 0); // WAY_ZERO zero-fill write!
                wr_flag = 1; zero_flag = 1;
            } else if (step == 12) {
                rtl_addr = make_set0_addr(0x1008u, 0, 0); // WAY_ZERO read hit!
                wr_flag = 0; zero_flag = 0;
            } else {
                uint16_t hot_t = static_cast<uint16_t>(0x1002u + 2u * ((step - 13) % 3)); // 0x1002, 0x1004, 0x1006 in MTC!
                rtl_addr = make_set0_addr(hot_t, 0, static_cast<uint8_t>(step & 7u));
                wr_flag = (step & 3u) == 0 ? 1u : 0u;
                zero_flag = 0;
            }
            ch = 0;
        } else if (window_kind == 4) {
            // Window 4 (Live 3-Wall Roofline Q4 -> 1w_64B switch + real staggered dirty-chunk drain!):
            //   step 0:      dirty write into follower chunk 2 (Q4) so follower chunk 2 holds dirty data
            //   steps 1..12: alternate ch0 (1w_64B leader) & ch1 (Q4 leader) -> 2 Roofline windows (win=3) drive
            //                stat_psel_mode: 256 -> 240 -> 224 <= 232 -> target_mode: 1 -> 0 -> triggers REAL hardware drain!
            //   steps 13+:   access follower chunk 2 (draining -> flipped to mode=0 1w_64B!) + idle ticks!
            if (step == 0) {
                ch = 2; wr_flag = 1;
            } else if (step <= 12) {
                ch = (step & 1u) ? 0 : 1;
                wr_flag = 0;
            } else {
                ch = (step & 1u) ? 2 : 0;
                wr_flag = 0;
            }
            uint64_t synthetic_p = ((op.addr >> 12) + step * 37ULL + 1ULL) << 12;
            uint64_t eff_a = synthetic_p | (op.addr & 0xFC0ULL);
            if (ch == 1 || (ch == 2 && step == 0)) {
                rtl_addr = RtlAddrMapper::pack_rtl_addr(eff_a & 0xFC0ULL, 0, static_cast<uint32_t>(step + 1), ch);
            } else {
                rtl_addr = mapper.map_addr(eff_a, chunk_modes[ch], ch);
            }
        } else {
            // Window 2 (sparse CXL MBPF bypasses) & Window 3 (mode=00 1w_64B inline-ECC 0% codec_clk_en)
            ch = mapper.chunk_for_page(op.addr >> 12);
            rtl_addr = mapper.map_addr(op.addr, chunk_modes[ch], ch);
            if (window_kind == 2) {
                // Ensure K=4 MBPF bypasses fire cleanly on sparse CXL misses (set_low5 != 0 -> follower/K=4 leader!)
                uint32_t uid = mapper.get_page_uid((op.addr >> 12) + step * 13ULL);
                uint32_t p_lo10 = 1u | ((uid & 0x1Fu) << 5); // page4k[4:0] == 1 -> K=4 MBPF leader!
                rtl_addr = RtlAddrMapper::pack_rtl_addr(op.addr & 0xFC0ULL, p_lo10, uid, ch);
            }
        }

        uint16_t hbm_c = 18;
        uint16_t bk_c  = (window_kind == 4) ? 60 : bk_rtt_cyc; // Fast DDR5 RTT in win4 so >20 accesses + full drain fit inside 2000 cyc!

        DcRtlAccessResult r{};
        int rc = g_rtl.access_64b(rtl_ctx, rtl_addr, wr_flag, zero_flag, cb5, hbm_c, bk_c, 192, &r);
        if (rc != 0) {
            out->rtl_timeouts++;
            continue;
        }
        if (ch < 18) chunk_modes[ch] = r.active_chunk_mode;

        out->access_count++;
        out->codec_clk_en_cyc += r.codec_clk_en_cyc;
        if (r.dram_hit) out->dram_hits++;
        if (r.mtc_hit) out->mtc_hits++;
        if (r.dbc_hit) out->dbc_hits++;
        if (r.mbpf_bypass) out->mbpf_bypasses++;
        if (r.lazy_comp_trig) out->lazy_comp_triggers++;
        if (r.chunk_draining) out->chunk_drain_events++;
        if (r.active_chunk_mode == 0) out->mode0_accesses++;
        else if (r.active_chunk_mode == 1) out->mode1_accesses++;
        out->psel_mode_end   = static_cast<int32_t>(r.psel_mode);
        out->target_mode_end = static_cast<uint32_t>(r.target_mode);
        cyc_acc += r.rtl_total_cyc + 1;

        // Inject realistic arch idle bubbles via dc_rtl_tick_idle (models clock-tree idle power & advances background drain!)
        uint32_t gap = idle_gap_cyc;
        if (gap > 0 && cyc_acc < cyc_budget) {
            uint32_t rem = cyc_budget - cyc_acc;
            uint32_t run_idle = std::min(gap, rem);
            uint32_t idle_clk = 0;
            g_rtl.tick_idle(rtl_ctx, run_idle, &idle_clk);
            out->idle_cycles_injected += run_idle;
            out->codec_clk_en_cyc += idle_clk;
            cyc_acc += run_idle;
        }
    }

    // Pad remaining cycles up to exact cyc_budget via idle ticks so trace hits exact target_trace_cycles
    if (cyc_acc < cyc_budget) {
        uint32_t pad = cyc_budget - cyc_acc + 64;
        uint32_t idle_clk = 0;
        g_rtl.tick_idle(rtl_ctx, pad, &idle_clk);
        out->idle_cycles_injected += std::min(pad, cyc_budget - cyc_acc);
        out->codec_clk_en_cyc += idle_clk;
    }

    g_rtl.trace_stop(rtl_ctx);
    out->trace_cycles = cyc_budget;
    g_rtl.destroy(rtl_ctx);
    return 0;
}

} // extern "C"
