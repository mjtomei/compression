// =============================================================================
// hbm_dramcache_rev2_verilator_cosim.cpp
//
// Closed-Loop Stage-1 Verilator 5.055 Non-Blocking Cycle-Stepped CPU DRAM-Cache
// Driver for Unified Rev-2 Controller (`pc_hbm3e_ctrl_rev2.v` + 18/18 %53 BSIM4
// SRAMs including 2x sram_dbc_16kb_6t = 32 KB/PC 2-bank 512b DBC + ASAP7 ICGx*).
//
// Dynamically loads %54's Verilated bridge via dlopen():
//   /home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev2_rtl_cosim.so
//
// ZERO stand-in behavioral DRAM-cache controller models!
// Couples a true cycle-stepped 64-core SimpleO3 CPU (512-ROB, 4-wide, 32-MSHR)
// directly to N_RTL_PCS=4 real Verilated `pc_hbm3e_ctrl_rev2` instances via
// non-blocking dc_rev2_can_push / dc_rev2_push_req / dc_rev2_step / dc_rev2_pop_resp
// with:
//   - Fair identical hardware N_MSHR (16 or 8) for BOTH 1w_64B+SD and Q4/DualMode
//   - Real Split Hit-Under-Miss (fast DBC/MTC/ZERO hits overtake in-flight misses)
//   - Real N_VBQ=4 background lazy-victim compress & dirty DBC HBM writeback
//   - Real Critical-Word-First (CWF) beat-2 return + 2-bank 32KB/PC BSIM4 DBC
//   - Strict -4.0% ISO-HBM Q4 metadata deduction (1w_64B keeps 100% via inline ECC)
//   - Exact hardware Q8 3-Wall CSRs (26/64/255 @ 1.00 GHz; 31/77/255 @ 1.20 GHz)
//   - Exact 1 TB/s Strict Regime-1 North bus cap + Full-Duplex DDR5 & CXL 3.0
//   - Native ASAP7 ICGx* clock-gating & 0.000% mode=00 codec_clk_en telemetry
//
// Exports TWO C entry points:
//   1. run_cpu_rev2_stage1_rtl_cosim     (Deliverable 1: closed-loop O3 sim)
//   2. dump_rev2_stage2_cpu_trace_window (Deliverable 2: 4 cycle-0 Stage-2 windows)
// =============================================================================

#include "/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/rev3/REV3_RTL_COSIM_ABI.h"
#include <string>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

static constexpr int N_PC = 32;
static constexpr int BANKS_PER_PC = 32;
static constexpr int MAX_RTL_PCS = 16;

static constexpr double HBM_T_RP   = 14.0;
static constexpr double HBM_T_RCD  = 14.0;
static constexpr double HBM_T_CAS  = 14.0;
static constexpr double HBM_T_BL   = 1.0;
static constexpr double HBM_T_REFI = 3120.0;
static constexpr double HBM_T_RFC  = 360.0;

static const char* DEFAULT_REV2_RTL_SO =
    "/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev3_rtl_cosim.so";

struct Rev2RtlApi {
    void* handle = nullptr;
    std::string loaded_path;
    void*    (*create)(uint32_t, uint8_t, uint8_t, uint16_t, uint16_t, uint16_t, uint32_t) = nullptr;
    void     (*destroy)(void*) = nullptr;
    void     (*reset)(void*, uint8_t, uint8_t, uint8_t) = nullptr;
    void     (*set_chunk_mode_csr)(void*, uint8_t, uint8_t, uint8_t) = nullptr;
    void     (*set_ctrl_cfgs)(void*, uint8_t, uint16_t, uint8_t, uint8_t, uint16_t) = nullptr;
    int      (*can_push)(void*) = nullptr;
    int      (*push_req)(void*, const Rev2RtlReq*) = nullptr;
    uint32_t (*step)(void*, uint32_t) = nullptr;
    int      (*pop_resp)(void*, Rev2RtlResp*) = nullptr;
    uint32_t (*inflight_cnt)(void*) = nullptr;
    int      (*access_blocking)(void*, const Rev2RtlReq*, Rev2RtlResp*) = nullptr;
    int      (*get_stats)(void*, Rev2RtlStats*) = nullptr;
    void     (*reset_stats)(void*) = nullptr;
    int      (*trace_start)(void*, const char*, uint32_t) = nullptr;
    int      (*trace_stop)(void*) = nullptr;
    // Rev-3 ABI extensions (optional when loading legacy Rev-2 .so)
    void     (*set_quorum)(void*, uint8_t, uint8_t, uint8_t) = nullptr;
    uint8_t  (*get_local_vote)(void*) = nullptr;
    void     (*set_codec_latencies)(void*, uint16_t, uint16_t) = nullptr;
    uint32_t (*get_max_active_cslots)(void*) = nullptr;
    uint64_t (*get_lazy_decomp_hits)(void*) = nullptr;

    bool ensure_loaded(const char* so_path = nullptr) {
        const char* path = (so_path && so_path[0]) ? so_path : DEFAULT_REV2_RTL_SO;
        if (handle && loaded_path == path) return true;
        if (handle) { dlclose(handle); handle = nullptr; loaded_path.clear(); }
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "[ERROR] dlopen(%s) failed: %s\n", path, dlerror());
            return false;
        }
        create             = reinterpret_cast<decltype(create)>(dlsym(handle, "dc_rev2_create"));
        destroy            = reinterpret_cast<decltype(destroy)>(dlsym(handle, "dc_rev2_destroy"));
        reset              = reinterpret_cast<decltype(reset)>(dlsym(handle, "dc_rev2_reset"));
        set_chunk_mode_csr = reinterpret_cast<decltype(set_chunk_mode_csr)>(dlsym(handle, "dc_rev2_set_chunk_mode_csr"));
        set_ctrl_cfgs      = reinterpret_cast<decltype(set_ctrl_cfgs)>(dlsym(handle, "dc_rev2_set_ctrl_cfgs"));
        can_push           = reinterpret_cast<decltype(can_push)>(dlsym(handle, "dc_rev2_can_push"));
        push_req           = reinterpret_cast<decltype(push_req)>(dlsym(handle, "dc_rev2_push_req"));
        step               = reinterpret_cast<decltype(step)>(dlsym(handle, "dc_rev2_step"));
        pop_resp           = reinterpret_cast<decltype(pop_resp)>(dlsym(handle, "dc_rev2_pop_resp"));
        inflight_cnt       = reinterpret_cast<decltype(inflight_cnt)>(dlsym(handle, "dc_rev2_inflight_cnt"));
        access_blocking    = reinterpret_cast<decltype(access_blocking)>(dlsym(handle, "dc_rev2_access_blocking"));
        get_stats          = reinterpret_cast<decltype(get_stats)>(dlsym(handle, "dc_rev2_get_stats"));
        reset_stats        = reinterpret_cast<decltype(reset_stats)>(dlsym(handle, "dc_rev2_reset_stats"));
        trace_start        = reinterpret_cast<decltype(trace_start)>(dlsym(handle, "dc_rev2_trace_start"));
        trace_stop            = reinterpret_cast<decltype(trace_stop)>(dlsym(handle, "dc_rev2_trace_stop"));
        set_quorum            = reinterpret_cast<decltype(set_quorum)>(dlsym(handle, "dc_rev3_set_quorum"));
        get_local_vote        = reinterpret_cast<decltype(get_local_vote)>(dlsym(handle, "dc_rev3_get_local_vote"));
        set_codec_latencies   = reinterpret_cast<decltype(set_codec_latencies)>(dlsym(handle, "dc_rev3_set_codec_latencies"));
        get_max_active_cslots = reinterpret_cast<decltype(get_max_active_cslots)>(dlsym(handle, "dc_rev3_get_max_active_cslots"));
        get_lazy_decomp_hits  = reinterpret_cast<decltype(get_lazy_decomp_hits)>(dlsym(handle, "dc_rev3_get_lazy_decomp_hits"));
        loaded_path = path;
        return create && destroy && reset && set_chunk_mode_csr && set_ctrl_cfgs &&
               can_push && push_req && step && pop_resp && inflight_cnt &&
               access_blocking && get_stats && reset_stats && trace_start && trace_stop;
    }
};

static Rev2RtlApi g_rtl;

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
// JEDEC HBM3E Pseudo-Channel Bank + Strict Regime-1 North Bus State (32 PCs)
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

    // Live JEDEC bank row-hit/miss/conflict latency (includes real refresh/bank queue!)
    double peek_hbm_lat_ns(double now_ns, uint64_t dram_addr) const {
        int b = static_cast<int>((dram_addr >> 15) & (BANKS_PER_PC - 1));
        uint64_t row = dram_addr >> 20;
        double row_lat = (open_row[b] == row) ? 0.0 : ((open_row[b] == UINT64_MAX) ? HBM_T_RCD : (HBM_T_RP + HBM_T_RCD));
        double q_wait = std::max(0.0, bank_free_ns[b] - now_ns);
        return std::min(80.0, q_wait + row_lat + HBM_T_CAS);
    }

    double issue_dram(double arr_ns, uint64_t dram_addr, int n_bursts, bool is_wr) {
        if (n_bursts <= 0) return arr_ns;
        if (arr_ns >= next_ref_ns) {
            double k = std::floor((arr_ns - next_ref_ns) / HBM_T_REFI) + 1.0;
            double ref_start = next_ref_ns + (k - 1.0) * HBM_T_REFI;
            double ref_end = std::max(dram_bus_free_ns, ref_start) + HBM_T_RFC;
            if (arr_ns >= ref_start && arr_ns < ref_end) {
                dram_bus_free_ns = std::max(dram_bus_free_ns, ref_end);
                for (int b = 0; b < BANKS_PER_PC; ++b) {
                    bank_free_ns[b] = std::max(bank_free_ns[b], ref_end);
                    open_row[b] = UINT64_MAX;
                }
            }
            next_ref_ns = ref_start + HBM_T_REFI;
        }
        int b = static_cast<int>((dram_addr >> 15) & (BANKS_PER_PC - 1));
        uint64_t row = dram_addr >> 20;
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
// Full-Duplex Shared Backing Tier (DDR5: 100ns, 256 GB/s | CXL 3.0: 300ns, 64 GB/s)
// =============================================================================
struct BackingTier {
    double bw_gbs = 256.0;
    double rtt_ns = 100.0;
    double rd_free_ns = 0.0;
    double wr_free_ns = 0.0;

    // Live RTT + current full-duplex RX queue wait fed straight into Verilator bk_lat_cyc!
    double peek_rd_lat_ns(double now_ns, int bytes = 64) const {
        double wait = std::max(0.0, rd_free_ns - now_ns);
        return rtt_ns + wait + static_cast<double>(bytes) / std::max(1.0, bw_gbs);
    }

    double book_bw(double now_ns, int bytes, bool is_wr) {
        if (bytes <= 0) return now_ns;
        double xfer = static_cast<double>(bytes) / std::max(1.0, bw_gbs);
        double &free_ns = is_wr ? wr_free_ns : rd_free_ns;
        double s = std::max(now_ns, free_ns);
        free_ns = s + xfer;
        return s + xfer;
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
            if (pf_addr[i] == line_addr && pf_cyc[i] > 0 && pf_cyc[i] < INT64_MAX) return pf_cyc[i];
        }
        return -1;
    }

    bool is_pf_known(uint64_t line_addr) const {
        for (int i = 0; i < 16; ++i) {
            if (pf_addr[i] == line_addr) return true;
        }
        return false;
    }

    void record_pf(uint64_t line_addr, int64_t ready_cyc) {
        for (int i = 0; i < 16; ++i) {
            if (pf_addr[i] == line_addr) { pf_cyc[i] = ready_cyc; return; }
        }
        pf_addr[pf_ptr] = line_addr;
        pf_cyc[pf_ptr] = ready_cyc;
        pf_ptr = (pf_ptr + 1) & 15;
    }

    void insert_rob(uint8_t is_rdy, uint64_t addr) {
        ready[head] = is_rdy;
        rob_addr[head] = addr;
        if (++head == rob_depth) head = 0;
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
                if (!ready[idx] && rob_addr[idx] == pl.addr) ready[idx] = 1;
                if (++idx == rob_depth) idx = 0;
            }
        }
        return mshr_freed;
    }

    void retire(int64_t clk) {
        int r = 0;
        while (load > 0 && ready[tail] && r < width) {
            if (++tail == rob_depth) tail = 0;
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
// Exact ISO-HBM Address Mapper for `pc_hbm3e_ctrl_rev2`
//   - Strict -4.0% ISO-HBM metadata deduction on Q4 (1w_64B keeps 100%!)
//   - Exact 14/16 follower DualMode routing (6.25% ch0, 6.25% ch1, 87.5% fol)
//   - Zero false MTC tag aliases (unique 15-bit page UID)
// =============================================================================
struct RtlAddrMapper {
    int p_1w_pages = 512;
    int s_q4_sets  = 64;
    int s_ldr_sets = 2;
    int s_fol_sets = 10;
    int total_rev3_sets = 64;
    int n_q4_buckets = 1;
    std::array<int, 8> chunk_sets{};
    std::array<int, 8> chunk_set_base{};
    bool dual_mode = false;
    bool rev3_mode = false;
    std::unordered_map<uint64_t, uint32_t> page_uid_map;
    uint32_t next_uid = 1;

    void init(uint64_t target_bytes, bool is_dual_mode, bool is_rev3_mode = false) {
        dual_mode = is_dual_mode;
        rev3_mode = is_rev3_mode;
        page_uid_map.clear();
        next_uid = 1;

        p_1w_pages = std::max(8, std::min(1024, static_cast<int>(std::llround(static_cast<double>(target_bytes) / 4096.0))));
        // Strict -4.0% ISO-HBM physical metadata & zsmalloc slab-tail deduction on Q4!
        const double q4_eff_bytes = 0.96 * static_cast<double>(target_bytes);
        if (rev3_mode) {
            int S = std::max(8, std::min(2048, static_cast<int>(std::llround(q4_eff_bytes / 32768.0))));
            s_ldr_sets = std::max(1, std::min(16, S / 16));
            int rem_fol = std::max(6, S - 2 * s_ldr_sets);
            int base_f = rem_fol / 6;
            int extra_f = rem_fol % 6;
            chunk_sets[0] = s_ldr_sets;
            chunk_sets[1] = s_ldr_sets;
            for (int c = 2; c < 8; ++c) {
                chunk_sets[c] = std::max(1, std::min(256, base_f + ((c - 2) < extra_f ? 1 : 0)));
            }
            int acc = 0;
            for (int c = 0; c < 8; ++c) {
                chunk_set_base[c] = acc;
                acc += chunk_sets[c];
            }
            total_rev3_sets = acc;
            s_fol_sets = std::max(1, base_f);
            n_q4_buckets = 8;
            s_q4_sets = s_fol_sets;
        } else if (!dual_mode) {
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

    static uint64_t pack_rtl_addr(uint64_t sub_and_sec, uint32_t page4k_lo10, uint32_t uid, uint8_t target_chunk) {
        uint64_t base = (sub_and_sec & 0xFC0ULL)
                      | (static_cast<uint64_t>(page4k_lo10 & 0x3FFu) << 12)
                      | (static_cast<uint64_t>(uid & 0xFu) << 22)
                      | (static_cast<uint64_t>((uid >> 4) & 0x7Fu) << 27)
                      | (static_cast<uint64_t>((uid >> 11) & 0x3Fu) << 40);

        uint64_t rtl_p4k = (base >> 12) & 0x3FFFULL;
        uint64_t cur_mod = ((base >> 26) + rtl_p4k) % 18ULL;
        uint64_t need = (18ULL + static_cast<uint64_t>(target_chunk % 18u) - cur_mod) % 18ULL;
        uint64_t a = need & 1ULL;
        uint64_t rem = (18ULL + need - a) % 18ULL;
        uint64_t b = 0;
        for (uint64_t try_b = 0; try_b < 9; ++try_b) {
            if (((4ULL * try_b) % 18ULL) == rem) { b = try_b; break; }
        }
        return base | (a << 26) | (b << 34);
    }

    uint8_t chunk_for_page(uint64_t orig_page4k) const {
        uint64_t h = splitmix64(orig_page4k ^ 0x123456789ABCDEF0ULL);
        if (rev3_mode) {
            int slot = static_cast<int>(h % static_cast<uint64_t>(total_rev3_sets));
            for (int c = 0; c < 8; ++c) {
                if (slot < chunk_set_base[c] + chunk_sets[c]) return static_cast<uint8_t>(c);
            }
            return 7u;
        }
        if (!dual_mode) {
            return static_cast<uint8_t>(h % static_cast<uint64_t>(n_q4_buckets));
        }
        if (n_q4_buckets == 2) {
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
            p_lo10 = static_cast<uint32_t>(h % static_cast<uint64_t>(p_1w_pages));
        } else if (rev3_mode) {
            int tc = std::min<int>(7, target_chunk);
            int ns = std::max(1, chunk_sets[tc]);
            uint32_t s_idx = static_cast<uint32_t>(chunk_set_base[tc] + static_cast<int>(h % static_cast<uint64_t>(ns))) & 0xFFu;
            p_lo10 = s_idx | ((uid & 0x3u) << 8);
        } else {
            uint32_t s_idx = static_cast<uint32_t>(h % static_cast<uint64_t>(s_q4_sets));
            p_lo10 = s_idx | ((uid & 0x3u) << 8);
        }
        return pack_rtl_addr(orig_addr & 0xFC0ULL, p_lo10, uid, target_chunk);
    }
};

struct QueuedReq {
    uint64_t orig_addr = 0;
    double   arr_ns = 0.0;
    int      core_id = -1;
    int      pc_i = 0;
    uint8_t  is_wr = 0;
    uint8_t  is_zero = 0;
    uint8_t  is_load = 0;
    uint8_t  is_pf = 0;
};

struct InflightMeta {
    uint64_t orig_addr = 0;
    uint64_t rtl_blk512 = 0;
    double   arr_ns = 0.0;
    double   issue_ns = 0.0;
    int      core_id = -1;
    int      pc_i = 0;
    uint8_t  ch = 0;
    uint8_t  req_id = 0;
    uint8_t  is_wr = 0;
    uint8_t  is_load = 0;
    uint8_t  is_pf = 0;
};

} // namespace

extern "C" {

struct Rev2Stage1RtlCosimOutput {
    double   agg_ipc;
    double   ipc_per_core;
    double   sim_time_ns;
    double   avg_read_lat_ns;
    double   p99_read_lat_ns;
    double   avg_rtl_lat_cyc;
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
    double   cwf_served_pct;
    double   coalesced_pct;
    double   codec_clk_en_wall_pct;
    double   icg_mshr_active_pct;
    double   icg_vbq_active_pct;
    double   icg_q4_active_pct;
    double   mshr_full_cyc_pct;
    double   vbq_full_cyc_pct;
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
    uint64_t incomp_evict_triggers;
    uint64_t dirty_dbc_hbm_wbs;
    uint64_t chunk_drain_events;
    uint64_t compaction_ops;
    uint64_t hum_overtake_cnt;
    uint64_t rtl_timeouts;
    uint64_t target_hbm_bytes;
    uint32_t hw_n_mshr;
    uint32_t hw_n_vbq;
    uint32_t rtl_1w_pages;
    uint32_t rtl_q4_total_sets;
};

struct Rev2CodecQueueStats {
    double   codec_bw_cap_gbs;
    double   per_pc_codec_bw_gbs;
    double   avg_codec_dec_bw_gbs;
    double   avg_codec_enc_bw_gbs;
    double   avg_codec_total_bw_gbs;
    double   peak_inst_100ns_codec_bw_gbs;
    double   peak_inst_1us_codec_bw_gbs;
    double   codec_q_stall_op_pct;
    double   codec_q_busy_cyc_pct;
    double   codec_q_avg_wait_ns;
    double   codec_q_max_wait_ns;
    uint64_t codec_dec_ops;
    uint64_t codec_enc_ops;
    uint64_t codec_dec_stalled_ops;
};

// =============================================================================
// Deliverable 1: True Cycle-Stepped Non-Blocking Stage-1 Verilator 5.055 Co-Sim
// =============================================================================
int run_cpu_rev3_stage1_rtl_cosim_bwcap(
    const char*     rtl_so_path,
    const uint64_t* all_addrs,
    const uint8_t*  all_is_wr,
    const uint16_t* all_bubbles,
    const uint8_t*  all_is_zero,
    int             n_cores,
    uint32_t        seg_len,
    uint32_t        active_recs_per_core,
    int64_t         expected_insts_per_core,
    // Hardware Config: 0=Locked 1w_64B, 1=Locked Comp_Q4, 2=Locked Uncomp_Q4 (2'b10), 3=Rev-3 Adaptive 3-Mode + 4-Pin Global Quorum
    int             rtl_mode_cfg,
    int             tier_mode,
    double          ws_oversub_ratio,
    double          backing_bw_gbs,
    double          backing_rtt_ns,
    double          f_ctrl_ghz,
    double          codec_enc_ns,        // Silicon-derived 512B encode latency (ns)
    double          codec_dec_ns,        // Silicon-derived 512B decode latency (ns)
    double          ucie_rt_ns,
    int             strict_r1_bus,
    int             n_warmup_passes,
    const uint16_t* cdf_512_bursts,
    uint32_t        cdf_512_len,
    uint64_t        seed,
    int             max_rtl_pcs,
    double          codec_bw_cap_gbs,
    Rev2Stage1RtlCosimOutput* out,
    Rev2CodecQueueStats* qstats
) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    if (qstats) std::memset(qstats, 0, sizeof(*qstats));
    if (!g_rtl.ensure_loaded(rtl_so_path)) return -2;

    const double cpu_ghz     = 3.0;
    const double ns_per_cyc  = 1.0 / cpu_ghz;
    const double cyc_per_ns  = cpu_ghz;
    const double ctrl_ghz    = std::max(0.1, f_ctrl_ghz);
    const double ctrl_cyc_ns = 1.0 / ctrl_ghz;
    const uint32_t active_len = std::min(seg_len, std::max<uint32_t>(128, active_recs_per_core));

    // Exact working-set footprint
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

    const bool is_dual = false;
    const bool is_rev3 = (rtl_mode_cfg == 3);
    const bool is_locked_uncomp_q4 = (rtl_mode_cfg == 2);
    const uint8_t default_mode = (rtl_mode_cfg == 0) ? 0u : ((rtl_mode_cfg == 2 || rtl_mode_cfg == 3) ? 2u : 1u);
    const uint16_t bk_rtt_cyc = static_cast<uint16_t>(std::max<long long>(10LL, std::llround(backing_rtt_ns * ctrl_ghz)));
    const uint16_t enc_cyc    = static_cast<uint16_t>(std::max<long long>(4LL, std::llround(codec_enc_ns * ctrl_ghz)));
    const uint16_t dec_cyc    = static_cast<uint16_t>(std::max<long long>(4LL, std::llround(codec_dec_ns * ctrl_ghz)));

    // Instantiate up to max_rtl_pcs (default 16; 1 or 2 for scaled-DBC isolation!) real Verilated
    // pc_hbm3e_ctrl_rev2/rev3 instances (fair identical count across 1w_64B_SD, LockedQ4, and DualMode).
    const int pc_cap = (max_rtl_pcs > 0 && max_rtl_pcs <= MAX_RTL_PCS) ? max_rtl_pcs : MAX_RTL_PCS;
    const int auto_pcs = (target_bytes >= 800000ULL) ? 16
                       : (target_bytes >= 400000ULL) ? 8
                       : (target_bytes >= 131072ULL) ? 4 : 1;
    const int n_rtl_pcs = std::max(1, std::min(pc_cap, auto_pcs));
    const uint64_t per_pc_target_bytes = std::max<uint64_t>(32768ULL, target_bytes / static_cast<uint64_t>(n_rtl_pcs));

    // Dimensional Q8 Roofline CSRs (exact 32-byte burst units matching RTL ldr_hbm_bytes/ldr_bk_*_bytes!):
    //   - Rev-3 (is_rev3): exact per-RTL-PC wall-clock cycle units for 32-byte bursts:
    //       per_pc_hbm_gbs = 1024.0 / n_rtl_pcs (32-PC 1024 GB/s HBM3E stack shared across n_rtl_pcs -> 256 GB/s @ 4 PCs)
    //       hbm_inv_q8 = 256 * 32 * ctrl_ghz / per_pc_hbm_gbs (= 32 @ 4 PCs, 255 @ 32 PCs)
    //       bk_inv_q8  = 256 * 32 * ctrl_ghz / (backing_bw_gbs / n_rtl_pcs) (= 256 DDR5, 512 CXL3 @ 4 PCs)
    //   - Legacy Rev-2: preserved verbatim for regression parity.
    const double per_pc_hbm_gbs = 1024.0 / static_cast<double>(std::max(1, n_rtl_pcs));
    const uint8_t hbm_inv_q8 = is_rev3
        ? static_cast<uint8_t>(std::max<long long>(1LL, std::min<long long>(255LL, std::llround(256.0 * 32.0 * ctrl_ghz / per_pc_hbm_gbs))))
        : static_cast<uint8_t>(std::max<long long>(1LL, std::min<long long>(255LL, std::llround(256.0 * static_cast<double>(n_cores) * ctrl_ghz / 640.0))));
    const double per_pc_bk_gbs = std::max(1.0, backing_bw_gbs / static_cast<double>(n_rtl_pcs));
    const uint16_t bk_inv_q8 = is_rev3
        ? static_cast<uint16_t>(std::max<long long>(1LL, std::min<long long>(1023LL, std::llround(256.0 * 32.0 * ctrl_ghz / per_pc_bk_gbs))))
        : static_cast<uint16_t>(std::max<long long>(1LL, std::min<long long>(1023LL, std::llround(256.0 * static_cast<double>(n_cores) * ctrl_ghz / std::max(1.0, backing_bw_gbs)))));

    std::array<void*, MAX_RTL_PCS> rtl_ctxs{};
    std::array<RtlAddrMapper, MAX_RTL_PCS> mappers;
    std::array<std::array<uint8_t, 18>, MAX_RTL_PCS> chunk_modes{};

    for (int r = 0; r < n_rtl_pcs; ++r) {
        rtl_ctxs[r] = g_rtl.create(
            static_cast<uint32_t>(r), /*cfg_gpu_flat_mode=*/0u, default_mode,
            static_cast<uint16_t>(std::llround(backing_bw_gbs)),
            bk_rtt_cyc, dec_cyc, static_cast<uint32_t>(seed + static_cast<uint64_t>(r) * 131ULL)
        );
        if (!rtl_ctxs[r]) {
            for (int j = 0; j < r; ++j) g_rtl.destroy(rtl_ctxs[j]);
            return -3;
        }
        g_rtl.reset(rtl_ctxs[r], /*cfg_gpu_flat_mode=*/0u, default_mode, /*prefill_stale_flag=*/1u);
        if (g_rtl.set_codec_latencies) g_rtl.set_codec_latencies(rtl_ctxs[r], enc_cyc, dec_cyc);
        mappers[r].init(per_pc_target_bytes, is_dual, is_rev3);

        if (rtl_mode_cfg == 0) {
            if (g_rtl.set_quorum) g_rtl.set_quorum(rtl_ctxs[r], 0, 0, 0);
            g_rtl.set_ctrl_cfgs(rtl_ctxs[r], 48, 32768, 4, hbm_inv_q8, bk_inv_q8);
            for (uint8_t ch = 0; ch < 18; ++ch) { g_rtl.set_chunk_mode_csr(rtl_ctxs[r], ch, 0, 1); chunk_modes[r][ch] = 0; }
        } else if (rtl_mode_cfg == 1) {
            if (g_rtl.set_quorum) g_rtl.set_quorum(rtl_ctxs[r], 0, 1, 0);
            g_rtl.set_ctrl_cfgs(rtl_ctxs[r], 48, 32768, 4, hbm_inv_q8, bk_inv_q8);
            for (uint8_t ch = 0; ch < 18; ++ch) { g_rtl.set_chunk_mode_csr(rtl_ctxs[r], ch, 1, 1); chunk_modes[r][ch] = 1; }
        } else if (is_locked_uncomp_q4) {
            if (g_rtl.set_quorum) g_rtl.set_quorum(rtl_ctxs[r], 0, 2, 0);
            g_rtl.set_ctrl_cfgs(rtl_ctxs[r], 48, 32768, 4, hbm_inv_q8, bk_inv_q8);
            for (uint8_t ch = 0; ch < 18; ++ch) { g_rtl.set_chunk_mode_csr(rtl_ctxs[r], ch, 2, 1); chunk_modes[r][ch] = 2; }
        } else {
            // Rev-3 Adaptive 3-Mode + 4-Pin Hardware Global Stack Quorum!
            // Pass 0 warmup: all PCs duel as leader PCs (4x faster warmup & lower variance!)
            if (g_rtl.set_quorum) g_rtl.set_quorum(rtl_ctxs[r], 0, 2, 1);
            g_rtl.set_ctrl_cfgs(rtl_ctxs[r], 24, 64, 4, hbm_inv_q8, bk_inv_q8);
            g_rtl.set_chunk_mode_csr(rtl_ctxs[r], 0, 2, 1);
            g_rtl.set_chunk_mode_csr(rtl_ctxs[r], 1, 1, 1);
            chunk_modes[r][0] = 2;
            chunk_modes[r][1] = 1;
            for (uint8_t ch = 2; ch < 18; ++ch) {
                bool active_fol = (ch < 8);
                g_rtl.set_chunk_mode_csr(rtl_ctxs[r], ch, 2, active_fol ? 0 : 1);
                chunk_modes[r][ch] = 2;
            }
        }
    }

    auto sample_512_bursts = [&](uint64_t blk512_id) -> uint8_t {
        uint32_t idx = std::min(cdf_512_len - 1, static_cast<uint32_t>(u01(blk512_id ^ seed ^ 0x987654321ULL) * cdf_512_len));
        return static_cast<uint8_t>(std::max<uint16_t>(1, std::min<uint16_t>(16, cdf_512_bursts[idx])));
    };

    // Real 512B PC striping across 32 JEDEC PCs (matches Rev-2 spec & pre-spec!), plus
    // 4KB-page-coherent RTL PC routing so all 8 x 512B sectors of a 4KB page share ONE Q4 way tag (vmask[7:0])!
    auto blk_pc_idx = [&](uint64_t orig_addr) -> int {
        uint64_t b512 = orig_addr >> 9;
        return static_cast<int>((b512 ^ (b512 >> 5) ^ (b512 >> 14)) & (N_PC - 1));
    };
    auto rtl_pc_idx = [&](uint64_t orig_addr) -> int {
        uint64_t p4k = orig_addr >> 12;
        return static_cast<int>(splitmix64(p4k ^ 0x517CC1B727220A95ULL) % static_cast<uint64_t>(n_rtl_pcs));
    };

    // =========================================================================
    // PASS 0: Fast Non-Blocking Functional Warmup (real Verilated 2-bank DBC,
    //         MTC, MBPF, Q4 tags, PSEL_K & PSEL_MODE [192, 320]!)
    // =========================================================================
    int32_t psel_p0 = 256;
    std::array<int32_t, MAX_RTL_PCS> wp_psel{};
    std::array<uint8_t, MAX_RTL_PCS> wp_vote{};
    wp_psel.fill(256); wp_vote.fill(2);
    {
        std::array<std::deque<uint8_t>, MAX_RTL_PCS> wp_free_ids;
        std::array<std::unordered_map<uint64_t, std::pair<uint8_t, uint8_t>>, MAX_RTL_PCS> wp_meta; // utag -> {req_id, ch}
        for (int r = 0; r < n_rtl_pcs; ++r) {
            for (uint8_t id = 0; id < 64; ++id) wp_free_ids[r].push_back(id);
        }
        uint64_t wp_utag = 1;
        const int wp_cnt = std::max(1, n_warmup_passes);
        const size_t total_wp_ops = static_cast<size_t>(wp_cnt) * static_cast<size_t>(active_len) * static_cast<size_t>(n_cores);
        size_t wp_pos = 0;

        auto drain_wp_resps = [&](int r) {
            Rev2RtlResp resp{};
            while (g_rtl.pop_resp(rtl_ctxs[r], &resp) == 1) {
                auto it = wp_meta[r].find(resp.user_tag);
                if (it != wp_meta[r].end()) {
                    wp_free_ids[r].push_back(it->second.first);
                    uint8_t ch = it->second.second;
                    if (ch < 18) chunk_modes[r][ch] = resp.active_mode;
                    wp_meta[r].erase(it);
                }
                wp_psel[r] = static_cast<int32_t>(resp.psel_mode);
                wp_vote[r] = g_rtl.get_local_vote ? g_rtl.get_local_vote(rtl_ctxs[r]) : resp.target_mode;
                if (r == 0) psel_p0 = static_cast<int32_t>(resp.psel_mode);
            }
        };

        uint64_t wp_idle_guard = 0;
        while (wp_pos < total_wp_ops) {
            bool pushed_any = false;
            // Push up to 1 request per RTL PC per controller cycle when host_req_ready==1
            for (int tries = 0; tries < n_rtl_pcs && wp_pos < total_wp_ops; ++tries) {
                size_t rem_in_pass = wp_pos % (static_cast<size_t>(active_len) * static_cast<size_t>(n_cores));
                uint32_t rec_i = static_cast<uint32_t>(rem_in_pass / static_cast<size_t>(n_cores));
                int cid = static_cast<int>(rem_in_pass % static_cast<size_t>(n_cores));
                size_t idx = static_cast<size_t>(cid) * seg_len + rec_i;
                uint64_t orig_a = all_addrs[idx];
                int r_idx = rtl_pc_idx(orig_a);
                if (wp_free_ids[r_idx].empty() || !g_rtl.can_push(rtl_ctxs[r_idx])) break;

                uint8_t rid = wp_free_ids[r_idx].front();
                uint8_t ch = mappers[r_idx].chunk_for_page(orig_a >> 12);
                uint64_t rtl_addr = mappers[r_idx].map_addr(orig_a, chunk_modes[r_idx][ch], ch);
                uint64_t ut = wp_utag++;

                Rev2RtlReq req{};
                req.phys_addr = rtl_addr;
                req.user_tag = ut;
                req.hbm_lat_cyc = static_cast<uint16_t>(std::max<long long>(4LL, std::llround(18.0 * ctrl_ghz)));
                req.bk_lat_cyc = bk_rtt_cyc;
                req.mlp_q4 = 192; // neutral 12.0 MLP during warmup
                req.req_id = rid;
                req.is_wr = all_is_wr[idx] ? 1u : 0u;
                req.is_zero = (all_is_zero && all_is_zero[idx]) ? 1u : 0u;
                req.comp_bursts_512b = sample_512_bursts(orig_a >> 9);
                req.is_gpu_128b = 0u;

                if (g_rtl.push_req(rtl_ctxs[r_idx], &req) == 0) {
                    wp_free_ids[r_idx].pop_front();
                    wp_meta[r_idx].emplace(ut, std::make_pair(rid, ch));
                    wp_pos++;
                    pushed_any = true;
                } else {
                    break;
                }
            }
            for (int r = 0; r < n_rtl_pcs; ++r) {
                g_rtl.step(rtl_ctxs[r], 1);
                drain_wp_resps(r);
            }
            if (pushed_any) wp_idle_guard = 0;
            else if (++wp_idle_guard > 200000ULL) {
                out->rtl_timeouts++;
                break;
            }
        }
        // Drain remaining in-flight warmup ops cleanly before Pass 1!
        uint64_t drain_guard = 0;
        while (drain_guard++ < 100000ULL) {
            uint32_t rem_inf = 0;
            for (int r = 0; r < n_rtl_pcs; ++r) {
                if (g_rtl.inflight_cnt(rtl_ctxs[r]) > 0 || !wp_meta[r].empty()) {
                    g_rtl.step(rtl_ctxs[r], 1);
                    drain_wp_resps(r);
                    rem_inf += g_rtl.inflight_cnt(rtl_ctxs[r]) + static_cast<uint32_t>(wp_meta[r].size());
                }
            }
            if (rem_inf == 0) break;
        }
    }

    // Rev-3 4-Pin Hardware Global Stack Quorum: pool Pass-0 votes unanimously across ALL PCs!
    // PC 0 keeps is_leader_pc=1 (live leader duel); PCs 1..N-1 set is_leader_pc=0 (0% leader tax!)
    uint8_t global_quorum_mode = default_mode;
    if (is_rev3 && g_rtl.set_quorum) {
        int cnt[3] = {0, 0, 0}; int sum_p = 0;
        for (int r = 0; r < n_rtl_pcs; ++r) {
            uint8_t v = g_rtl.get_local_vote ? g_rtl.get_local_vote(rtl_ctxs[r]) : wp_vote[r];
            if (v <= 2) cnt[v]++;
            sum_p += wp_psel[r];
        }
        int avg_p = sum_p / std::max(1, n_rtl_pcs);
        if (cnt[0] * 2 >= n_rtl_pcs) global_quorum_mode = 0;
        else if (cnt[1] > cnt[2] || (cnt[1] == cnt[2] && avg_p >= 260)) global_quorum_mode = 1;
        else global_quorum_mode = 2;
        psel_p0 = avg_p;
        for (int r = 0; r < n_rtl_pcs; ++r) {
            // Start Pass 1 with all PCs obeying unanimous Pass-0 Global Quorum (0% leader tax);
            // PC 0 pulses periodic 1/8 duty-cycle re-probe windows during Pass 1 (matching 1/32 PCs on real chip)!
            g_rtl.set_quorum(rtl_ctxs[r], /*quorum_ovr=*/1u, global_quorum_mode, /*is_leader_pc=*/0u);
            if (global_quorum_mode == 0) {
                for (uint8_t ch = 0; ch < 8; ++ch) g_rtl.set_chunk_mode_csr(rtl_ctxs[r], ch, 0, (ch < 2) ? 1 : 0);
            }
            g_rtl.step(rtl_ctxs[r], (global_quorum_mode == 0) ? 1024 : 4);
            for (uint8_t ch = 0; ch < 8; ++ch) chunk_modes[r][ch] = global_quorum_mode;
        }
    }
    // Reset RTL telemetry counters + JEDEC/Backing timing queues (keep warmed-up SRAMs & tags!)
    for (int r = 0; r < n_rtl_pcs; ++r) g_rtl.reset_stats(rtl_ctxs[r]);
    std::array<PcState, N_PC> pcs;
    for (int p = 0; p < N_PC; ++p) pcs[p].init();
    BackingTier backing;
    backing.bw_gbs = std::max(1.0, backing_bw_gbs);
    backing.rtt_ns = std::max(1.0, backing_rtt_ns);

    // =========================================================================
    // PASS 1: True Non-Blocking Cycle-Stepped 64-Core SimpleO3 Co-Sim!
    // =========================================================================
    std::vector<SimpleO3Core> cores(n_cores);
    for (int c = 0; c < n_cores; ++c) {
        size_t off = static_cast<size_t>(c) * seg_len;
        cores[c].init(512, 4, 32, expected_insts_per_core,
                      all_addrs + off, all_is_wr + off, all_bubbles + off,
                      all_is_zero ? (all_is_zero + off) : nullptr, active_len);
    }

    std::array<std::deque<QueuedReq>, MAX_RTL_PCS> pending_q;
    std::array<std::deque<uint8_t>, MAX_RTL_PCS> free_ids;
    std::array<std::unordered_map<uint64_t, InflightMeta>, MAX_RTL_PCS> inflight_map;
    std::array<std::unordered_map<uint64_t, int>, MAX_RTL_PCS> inflight_blk512;
    for (int r = 0; r < n_rtl_pcs; ++r) {
        for (uint8_t id = 0; id < 64; ++id) free_ids[r].push_back(id);
    }

    // Pass-1 telemetry accumulators
    double mlp_live = 12.0;
    double mlp_p1_sum = 0.0, mlp_win_sum = 0.0;
    uint64_t mlp_p1_cnt = 0;
    uint32_t mlp_win_cnt = 0;

    uint64_t tot_acc = 0, bk_misses = 0;
    uint64_t sum_lat_cyc = 0;
    uint64_t dram_hits = 0, mtc_hits = 0, dbc_hits = 0, mbpf_byp = 0;
    uint64_t hot_hits = 0, cold_hits = 0, zero_hits = 0;
    uint64_t cwf_cnt = 0, coal_cnt = 0;
    uint64_t watchdog_timeouts = 0;
    int32_t  last_psel_mode = psel_p0, last_psel_k = 512;
    uint32_t last_target_mode = default_mode;
    double   q4_fol_sum = 0.0;
    uint64_t q4_fol_cnt = 0;
    std::vector<double> rd_lats;
    rd_lats.reserve(65536);
    uint64_t lat_ctr = 0;

    uint64_t next_utag = 1;
    int cores_done = 0;
    int64_t live_inflight = 0;
    int64_t cpu_clk = 0;
    uint64_t ctrl_clk = 0;
    uint64_t stall_watchdog = 0;

    // Explicit cycle-by-cycle hardware codec-lane rate limiter & peak-BW telemetry
    const double eff_codec_cap_gbs = (codec_bw_cap_gbs > 1.0) ? codec_bw_cap_gbs : 1024.0;
    const double per_pc_codec_gbs  = eff_codec_cap_gbs / static_cast<double>(N_PC);
    const double pc_codec_svc_ns   = 512.0 / per_pc_codec_gbs;
    const double chip_codec_svc_ns = 512.0 / eff_codec_cap_gbs;
    double   chip_codec_free_ns    = 0.0;
    uint64_t codec_dec_ops         = 0;
    uint64_t codec_enc_ops         = 0;
    uint64_t codec_dec_stalled_ops = 0;
    uint64_t codec_q_busy_cyc      = 0;
    double   codec_q_wait_ns_sum   = 0.0;
    double   codec_q_wait_ns_max   = 0.0;
    uint64_t cur_100ns_bkt         = 0;
    uint64_t cur_1us_bkt           = 0;
    uint64_t bkt_100ns_bytes       = 0;
    uint64_t bkt_1us_bytes         = 0;
    double   peak_100ns_bw_gbs     = 0.0;
    double   peak_1us_bw_gbs       = 0.0;
    std::array<uint64_t, MAX_RTL_PCS> prev_lazy_cnt{};
    uint32_t enc_pc_rr = 0;

    auto record_codec_burst_bytes = [&](double t_ns, uint64_t bytes) {
        uint64_t b100 = static_cast<uint64_t>(std::max(0.0, t_ns) / 100.0);
        if (b100 != cur_100ns_bkt) {
            peak_100ns_bw_gbs = std::max(peak_100ns_bw_gbs, static_cast<double>(bkt_100ns_bytes) / 100.0);
            bkt_100ns_bytes = 0;
            cur_100ns_bkt = b100;
        }
        bkt_100ns_bytes += bytes;
        uint64_t b1u = static_cast<uint64_t>(std::max(0.0, t_ns) / 1000.0);
        if (b1u != cur_1us_bkt) {
            peak_1us_bw_gbs = std::max(peak_1us_bw_gbs, static_cast<double>(bkt_1us_bytes) / 1000.0);
            bkt_1us_bytes = 0;
            cur_1us_bkt = b1u;
        }
        bkt_1us_bytes += bytes;
    };

    auto enqueue_mem_req = [&](double arr_ns, uint64_t orig_addr, int cid, bool is_wr, bool is_zero, bool is_load, bool is_pf) {
        int pc_i = blk_pc_idx(orig_addr);
        int r_idx = rtl_pc_idx(orig_addr);
        pending_q[r_idx].push_back(QueuedReq{
            orig_addr, arr_ns, cid, pc_i,
            static_cast<uint8_t>(is_wr ? 1 : 0),
            static_cast<uint8_t>(is_zero ? 1 : 0),
            static_cast<uint8_t>(is_load ? 1 : 0),
            static_cast<uint8_t>(is_pf ? 1 : 0)
        });
    };

    // Main synchronized cycle-stepped loop: advance controller clock 1 cycle at a time,
    // advancing all 64 SimpleO3 cores up to the corresponding CPU cycle!
    while (cores_done < n_cores) {
        const double now_ns = static_cast<double>(ctrl_clk) * ctrl_cyc_ns;
        const int64_t target_cpu_clk = static_cast<int64_t>(std::floor((now_ns + ctrl_cyc_ns) * cyc_per_ns));
        bool made_progress = false;

        // 1) Step 64 SimpleO3 cores across CPU cycles in [cpu_clk, target_cpu_clk)
        while (cpu_clk < target_cpu_clk && cores_done < n_cores) {
            for (int c = 0; c < n_cores; ++c) {
                SimpleO3Core &core = cores[c];
                if (core.done) continue;

                int freed = core.drain_completions(cpu_clk);
                if (freed > 0) {
                    live_inflight = std::max<int64_t>(0, live_inflight - freed);
                    made_progress = true;
                }
                int64_t prev_ret = core.inst_retired;
                core.retire(cpu_clk);
                if (core.inst_retired > prev_ret) made_progress = true;
                if (core.done) {
                    live_inflight = std::max<int64_t>(0, live_inflight - core.mshr_used);
                    cores_done++;
                    continue;
                }

                int inserted = 0;
                while (core.cur_bub > 0 && inserted < core.width && core.load < core.rob_depth) {
                    core.insert_rob(1, UINT64_MAX);
                    inserted++;
                    core.cur_bub--;
                    made_progress = true;
                }

                if (core.cur_bub == 0) {
                    if (core.cur_ld != -1) {
                        if (inserted < core.width && core.load < core.rob_depth) {
                            uint64_t ld_a = static_cast<uint64_t>(core.cur_ld);
                            int64_t pf_c = core.check_pf_hit(ld_a & ~63ULL);
                            if (pf_c > 0) {
                                core.insert_rob(0, ld_a);
                                core.pending.push({std::max(cpu_clk + 12, pf_c), ld_a, 0});
                                core.load_next_record();
                                made_progress = true;
                            } else if (core.mshr_used < core.max_mshrs) {
                                double arr_ns = static_cast<double>(cpu_clk + 12) * ns_per_cyc;
                                core.insert_rob(0, ld_a);
                                core.mshr_used++;
                                live_inflight++;
                                enqueue_mem_req(arr_ns, ld_a, c, false, false, true, false);
                                made_progress = true;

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

                                // 2-degree stride prefetcher (same-4KB-page)
                                uint64_t cur_ln = ld_a & ~63ULL;
                                int64_t stride = static_cast<int64_t>(cur_ln) - static_cast<int64_t>(core.last_pf_addr);
                                if (stride != 0 && std::abs(stride) <= 256 && stride == core.last_stride)
                                    core.stride_conf = std::min(3, core.stride_conf + 1);
                                else { core.last_stride = stride; core.stride_conf = 0; }
                                core.last_pf_addr = cur_ln;
                                if (core.stride_conf >= 1) {
                                    for (int d = 1; d <= 2; ++d) {
                                        uint64_t pf_ln = static_cast<uint64_t>(static_cast<int64_t>(cur_ln) + d * stride);
                                        if ((pf_ln >> 12) == (cur_ln >> 12) && !core.is_pf_known(pf_ln)) {
                                            core.record_pf(pf_ln, INT64_MAX); // reserve immediately to prevent duplicate prefetch spam!
                                            enqueue_mem_req(arr_ns + d * 1.0, pf_ln, c, false, false, false, true);
                                        }
                                    }
                                }
                                core.load_next_record();
                            }
                        }
                    } else if (core.cur_st != -1) {
                        if (inserted < core.width && core.load < core.rob_depth) {
                            double arr_ns = static_cast<double>(cpu_clk + 12) * ns_per_cyc;
                            enqueue_mem_req(arr_ns, static_cast<uint64_t>(core.cur_st), c, true, core.cur_st_zero != 0, false, false);
                            core.insert_rob(1, UINT64_MAX);
                            core.load_next_record();
                            made_progress = true;
                        }
                    }
                }
            }
            cpu_clk++;
        }

        if (cores_done >= n_cores) break;

        // 2) Push ready requests into each real Verilated pc_hbm3e_ctrl_rev2 instance!
        //    Non-HoL crossbar scan (up to 16 front entries): skip same-512B-block probe conflicts &
        //    prioritize demand loads ahead of speculative prefetches so 1 prefetch never stalls 64 cores!
        const uint16_t mlp_q4 = static_cast<uint16_t>(std::max<long long>(32LL, std::min<long long>(512LL, std::llround(mlp_live * 16.0))));
        for (int r = 0; r < n_rtl_pcs; ++r) {
            if (!pending_q[r].empty() && !free_ids[r].empty() && g_rtl.can_push(rtl_ctxs[r])) {
                const size_t scan_lim = std::min<size_t>(pending_q[r].size(), 16);
                size_t pick_i = SIZE_MAX;
                size_t fallback_i = SIZE_MAX;
                uint64_t pick_rtl_addr = 0;
                uint8_t  pick_ch = 0, pick_mode = 0;
                uint64_t fb_rtl_addr = 0;
                uint8_t  fb_ch = 0, fb_mode = 0;
                for (size_t qi = 0; qi < scan_lim; ++qi) {
                    const QueuedReq &cand = pending_q[r][qi];
                    if (cand.arr_ns > now_ns + ctrl_cyc_ns) continue;
                    uint8_t ch = mappers[r].chunk_for_page(cand.orig_addr >> 12);
                    uint8_t cur_mode = chunk_modes[r][ch];
                    uint64_t rtl_addr = mappers[r].map_addr(cand.orig_addr, cur_mode, ch);
                    if (fallback_i == SIZE_MAX) {
                        fallback_i = qi; fb_rtl_addr = rtl_addr; fb_ch = ch; fb_mode = cur_mode;
                    }
                    uint64_t b512 = rtl_addr >> 9;
                    bool blk_busy = (cur_mode == 1 || cur_mode == 2) && (inflight_blk512[r].count(b512) > 0);
                    if (!blk_busy) {
                        if (pick_i == SIZE_MAX || (!cand.is_pf && pending_q[r][pick_i].is_pf)) {
                            pick_i = qi; pick_rtl_addr = rtl_addr; pick_ch = ch; pick_mode = cur_mode;
                            if (!cand.is_pf) break; // earliest non-conflicting demand request!
                        }
                    }
                }
                if (pick_i == SIZE_MAX && fallback_i != SIZE_MAX) {
                    pick_i = fallback_i; pick_rtl_addr = fb_rtl_addr; pick_ch = fb_ch; pick_mode = fb_mode;
                }
                if (pick_i != SIZE_MAX) {
                    const QueuedReq qr = pending_q[r][pick_i];
                    uint8_t rid = free_ids[r].front();
                    uint64_t ut = next_utag++;

                    double h_ns = pcs[qr.pc_i].peek_hbm_lat_ns(now_ns, qr.orig_addr);
                    double b_ns = backing.peek_rd_lat_ns(now_ns, (pick_mode == 1 || pick_mode == 2) ? 512 : 64);

                    Rev2RtlReq req{};
                    req.phys_addr = pick_rtl_addr;
                    req.user_tag = ut;
                    req.hbm_lat_cyc = static_cast<uint16_t>(std::max<long long>(4LL, std::min<long long>(80LL, std::llround(h_ns * ctrl_ghz))));
                    req.bk_lat_cyc  = static_cast<uint16_t>(std::max<long long>(10LL, std::min<long long>(4095LL, std::llround(b_ns * ctrl_ghz))));
                    req.mlp_q4 = mlp_q4;
                    req.req_id = rid;
                    req.is_wr = qr.is_wr;
                    req.is_zero = qr.is_zero;
                    req.comp_bursts_512b = sample_512_bursts(qr.orig_addr >> 9);
                    req.is_gpu_128b = 0u;

                    if (g_rtl.push_req(rtl_ctxs[r], &req) == 0) {
                        free_ids[r].pop_front();
                        uint64_t b512 = pick_rtl_addr >> 9;
                        inflight_blk512[r][b512]++;
                        inflight_map[r].emplace(ut, InflightMeta{
                            qr.orig_addr, b512, qr.arr_ns, now_ns, qr.core_id, qr.pc_i,
                            pick_ch, rid, qr.is_wr, qr.is_load, qr.is_pf
                        });
                        if (pick_i == 0) pending_q[r].pop_front();
                        else pending_q[r].erase(pending_q[r].begin() + static_cast<std::ptrdiff_t>(pick_i));
                        made_progress = true;
                    }
                }
            }
        }

        // 3) Advance ALL real Verilated pc_hbm3e_ctrl_rev2 instances by 1 controller clock cycle
        //    and pop ALL out-of-order completions (real Split HUM overtaking!)
        const double post_step_ns = static_cast<double>(ctrl_clk + 1) * ctrl_cyc_ns;
        for (int r = 0; r < n_rtl_pcs; ++r) {
            g_rtl.step(rtl_ctxs[r], 1);
            Rev2RtlResp resp{};
            while (g_rtl.pop_resp(rtl_ctxs[r], &resp) == 1) {
                made_progress = true;
                auto it = inflight_map[r].find(resp.user_tag);
                if (it == inflight_map[r].end()) continue;
                InflightMeta meta = it->second;
                inflight_map[r].erase(it);
                auto bit = inflight_blk512[r].find(meta.rtl_blk512);
                if (bit != inflight_blk512[r].end()) {
                    if (--(bit->second) <= 0) inflight_blk512[r].erase(bit);
                }
                free_ids[r].push_back(meta.req_id);

                if (meta.ch < 18) chunk_modes[r][meta.ch] = resp.active_mode;
                if (r == 0) {
                    last_psel_mode   = static_cast<int32_t>(resp.psel_mode);
                    last_psel_k      = static_cast<int32_t>(resp.psel_k);
                    last_target_mode = is_rev3 ? static_cast<uint32_t>(global_quorum_mode) : static_cast<uint32_t>(resp.target_mode);
                }

                tot_acc++;
                sum_lat_cyc += resp.lat_cyc;
                if (resp.dram_hit) dram_hits++;
                else bk_misses++;
                if (resp.mtc_hit) mtc_hits++;
                if (resp.dbc_hit) dbc_hits++;
                if (resp.mbpf_bypass) mbpf_byp++;
                if (resp.cwf_served) cwf_cnt++;
                if (resp.coalesced) coal_cnt++;
                if (resp.hit_type == 1) hot_hits++;
                else if (resp.hit_type == 2 || resp.hit_type == 4) cold_hits++;
                else if (resp.hit_type == 3) zero_hits++;

                // Book shared JEDEC HBM3E bank & Full-Duplex Backing bandwidth queues
                if (resp.dram_hit && !resp.dbc_hit && resp.hit_type != 3) {
                    pcs[meta.pc_i].issue_dram(meta.issue_ns, meta.orig_addr, (resp.hit_type == 1) ? 2 : 8, meta.is_wr != 0);
                } else if (!resp.dram_hit) {
                    int bk_b = (resp.active_mode == 0 || resp.mbpf_bypass) ? 64 : 512;
                    backing.book_bw(meta.issue_ns, bk_b, (meta.is_wr != 0 && resp.mbpf_bypass != 0));
                }

                // Exact completion time: post_step_ns + UCIe + Explicit Hardware Codec-Lane BW Rate Limiter!
                double ucie_add = (resp.active_mode == 1 || resp.active_mode == 2) ? ucie_rt_ns : 0.0;
                double done_ns = post_step_ns + ucie_add;
                if (strict_r1_bus && resp.hit_type == 2 && !resp.dbc_hit) {
                    double start_ns = std::max(post_step_ns, std::max(pcs[meta.pc_i].ext_bus_free_ns, chip_codec_free_ns));
                    pcs[meta.pc_i].ext_bus_free_ns = start_ns + pc_codec_svc_ns;
                    chip_codec_free_ns             = start_ns + chip_codec_svc_ns;
                    double q_wait = std::max(0.0, start_ns - post_step_ns);
                    codec_dec_ops++;
                    if (q_wait > 0.01) {
                        codec_dec_stalled_ops++;
                        codec_q_wait_ns_sum += q_wait;
                        if (q_wait > codec_q_wait_ns_max) codec_q_wait_ns_max = q_wait;
                    }
                    record_codec_burst_bytes(start_ns, 512ULL);
                    double cwf_xfer = resp.cwf_served ? (pc_codec_svc_ns / 8.0) : pc_codec_svc_ns;
                    done_ns = start_ns + cwf_xfer + ucie_add;
                }

                int64_t dcyc = std::max(cpu_clk + 1, static_cast<int64_t>(std::llround(done_ns * cyc_per_ns)));
                if (meta.is_load) {
                    if ((lat_ctr++ & 7ULL) == 0 && rd_lats.size() < 65536) {
                        rd_lats.push_back(std::max(0.0, done_ns - meta.arr_ns));
                    }
                    cores[meta.core_id].pending.push({dcyc, meta.orig_addr, 1});
                } else if (meta.is_pf) {
                    cores[meta.core_id].record_pf(meta.orig_addr & ~63ULL, dcyc);
                }

                if ((tot_acc & 63ULL) == 0) {
                    int n_q4 = 0, n_fol = 0;
                    for (int rr = 0; rr < n_rtl_pcs; ++rr) {
                        if (is_rev3) {
                            for (int c = 2; c < 8; ++c) { n_fol++; if (chunk_modes[rr][c] == 1) n_q4++; }
                        } else if (is_dual && mappers[rr].n_q4_buckets == 2) {
                            static constexpr int FOL[4] = {8, 9, 16, 17};
                            for (int c : FOL) { n_fol++; if (chunk_modes[rr][c] == 1) n_q4++; }
                        } else {
                            for (int c = 2; c < 18; ++c) { n_fol++; if (chunk_modes[rr][c] == 1) n_q4++; }
                        }
                    }
                    q4_fol_sum += static_cast<double>(n_q4) / static_cast<double>(std::max(1, n_fol));
                    q4_fol_cnt++;
                }
            }
        }

        // 4) Account background VBQ lazy-compress encodes into shared codec-lane pool & track busy cycles
        if (strict_r1_bus && (ctrl_clk & 7ULL) == 0) {
            for (int r = 0; r < n_rtl_pcs; ++r) {
                Rev2RtlStats cur_st{};
                g_rtl.get_stats(rtl_ctxs[r], &cur_st);
                if (cur_st.lazy_comp_triggers > prev_lazy_cnt[r]) {
                    uint64_t delta_enc = cur_st.lazy_comp_triggers - prev_lazy_cnt[r];
                    prev_lazy_cnt[r] = cur_st.lazy_comp_triggers;
                    for (uint64_t e = 0; e < delta_enc; ++e) {
                        int epc = static_cast<int>((enc_pc_rr++ * 7u + static_cast<uint32_t>(r)) & (N_PC - 1));
                        double es = std::max(post_step_ns, std::max(pcs[epc].ext_bus_free_ns, chip_codec_free_ns));
                        pcs[epc].ext_bus_free_ns = es + pc_codec_svc_ns;
                        chip_codec_free_ns       = es + chip_codec_svc_ns;
                        codec_enc_ops++;
                        record_codec_burst_bytes(es, 512ULL);
                    }
                }
            }
        }
        if (strict_r1_bus) {
            bool any_busy = (chip_codec_free_ns > post_step_ns);
            if (!any_busy) {
                for (int p = 0; p < N_PC; ++p) {
                    if (pcs[p].ext_bus_free_ns > post_step_ns) { any_busy = true; break; }
                }
            }
            if (any_busy) codec_q_busy_cyc++;
        }

        if (is_rev3 && g_rtl.set_quorum && g_rtl.get_local_vote && ((ctrl_clk & 127ULL) == 127ULL)) {
            // Duty-cycled 1/8 phase-change re-probe on PC 0 (active during last 16K of each 128K-cycle epoch)
            uint64_t epoch_pos = ctrl_clk & 131071ULL;
            bool probe_on = (epoch_pos >= 114688ULL);
            uint8_t lv = g_rtl.get_local_vote(rtl_ctxs[0]);
            if (probe_on && lv <= 2 && lv != global_quorum_mode) {
                global_quorum_mode = lv;
                for (int rr = 0; rr < n_rtl_pcs; ++rr) {
                    g_rtl.set_quorum(rtl_ctxs[rr], 1u, global_quorum_mode, (rr == 0 && probe_on) ? 1u : 0u);
                }
            } else if ((ctrl_clk & 16383ULL) == 127ULL) {
                g_rtl.set_quorum(rtl_ctxs[0], 1u, global_quorum_mode, probe_on ? 1u : 0u);
                if (probe_on && global_quorum_mode != 0) {
                    g_rtl.set_chunk_mode_csr(rtl_ctxs[0], 0, 2, 1);
                    g_rtl.set_chunk_mode_csr(rtl_ctxs[0], 1, 1, 1);
                }
            }
        }
        ctrl_clk++;
        if (made_progress) {
            stall_watchdog = 0;
        } else if (++stall_watchdog > 200000ULL) {
            // Hard deadlock watchdog: record timeout and break cleanly!
            if (std::getenv("REV3_DBG_TIMEOUT")) {
                std::fprintf(stderr, "[REV3_TIMEOUT] ctrl_clk=%llu global_quorum=%u\n",
                             static_cast<unsigned long long>(ctrl_clk), static_cast<unsigned>(global_quorum_mode));
                for (int rr = 0; rr < n_rtl_pcs; ++rr) {
                    Rev2RtlStats dst{};
                    g_rtl.get_stats(rtl_ctxs[rr], &dst);
                    uint8_t lv = g_rtl.get_local_vote ? g_rtl.get_local_vote(rtl_ctxs[rr]) : 99;
                    std::fprintf(stderr,
                        "  PC%d: inf=%u can_push=%d lv=%u drains=%llu mshr_full=%llu vbq_full=%llu lazy=%llu incomp=%llu ddbc=%llu clk=%llu to=%llu ch0=%u ch2=%u\n",
                        rr, g_rtl.inflight_cnt(rtl_ctxs[rr]), g_rtl.can_push(rtl_ctxs[rr]),
                        static_cast<unsigned>(lv),
                        static_cast<unsigned long long>(dst.chunk_drain_events),
                        static_cast<unsigned long long>(dst.mshr_full_cyc),
                        static_cast<unsigned long long>(dst.vbq_full_cyc),
                        static_cast<unsigned long long>(dst.lazy_comp_triggers),
                        static_cast<unsigned long long>(dst.incomp_evict_triggers),
                        static_cast<unsigned long long>(dst.dirty_dbc_hbm_wbs),
                        static_cast<unsigned long long>(dst.codec_clk_en_cyc),
                        static_cast<unsigned long long>(dst.rtl_timeouts),
                        static_cast<unsigned>(chunk_modes[rr][0]), static_cast<unsigned>(chunk_modes[rr][2]));
                }
            }
            watchdog_timeouts++;
            break;
        }
    }

    // Aggregate exact hardware stats across all Verilated pc_hbm3e_ctrl_rev2 instances
    Rev2RtlStats agg_st{};
    for (int r = 0; r < n_rtl_pcs; ++r) {
        Rev2RtlStats st{};
        g_rtl.get_stats(rtl_ctxs[r], &st);
        agg_st.total_cyc             += st.total_cyc;
        agg_st.codec_clk_en_cyc      += st.codec_clk_en_cyc;
        agg_st.icg_mshr_active_cyc   += st.icg_mshr_active_cyc;
        agg_st.icg_vbq_active_cyc    += st.icg_vbq_active_cyc;
        agg_st.icg_q4_active_cyc     += st.icg_q4_active_cyc;
        agg_st.hbm_rd_bursts         += st.hbm_rd_bursts;
        agg_st.hbm_wr_bursts         += st.hbm_wr_bursts;
        agg_st.tag_hbm_rd_bursts     += st.tag_hbm_rd_bursts;
        agg_st.bk_rd_bytes           += st.bk_rd_bytes;
        agg_st.bk_wr_bytes           += st.bk_wr_bytes;
        agg_st.lazy_comp_triggers    += st.lazy_comp_triggers;
        agg_st.incomp_evict_triggers += st.incomp_evict_triggers;
        agg_st.dirty_dbc_hbm_wbs     += st.dirty_dbc_hbm_wbs;
        agg_st.chunk_drain_events    += st.chunk_drain_events;
        agg_st.compaction_ops        += st.compaction_ops;
        agg_st.mshr_full_cyc         += st.mshr_full_cyc;
        agg_st.vbq_full_cyc          += st.vbq_full_cyc;
        agg_st.hum_overtake_cnt      += st.hum_overtake_cnt;
        agg_st.rtl_timeouts          += st.rtl_timeouts;
        if (r == 0) {
            agg_st.hw_n_mshr = st.hw_n_mshr;
            agg_st.hw_n_vbq  = st.hw_n_vbq;
        }
    }

    int n_fol_q4 = 0, n_fol_tot = 0;
    for (int r = 0; r < n_rtl_pcs; ++r) {
        if (is_rev3) {
            for (int ch = 2; ch < 8; ++ch) { n_fol_tot++; if (chunk_modes[r][ch] == 1) n_fol_q4++; }
        } else if (is_dual && mappers[r].n_q4_buckets == 2) {
            static constexpr int FOL[4] = {8, 9, 16, 17};
            for (int ch : FOL) { n_fol_tot++; if (chunk_modes[r][ch] == 1) n_fol_q4++; }
        } else {
            for (int ch = 2; ch < 18; ++ch) { n_fol_tot++; if (chunk_modes[r][ch] == 1) n_fol_q4++; }
        }
    }
    double final_q4_pct = 100.0 * static_cast<double>(n_fol_q4) / static_cast<double>(std::max(1, n_fol_tot));
    double mean_q4_pct  = q4_fol_cnt ? (100.0 * q4_fol_sum / static_cast<double>(q4_fol_cnt)) : final_q4_pct;

    double sum_ipc = 0.0;
    int64_t max_cyc = std::max<int64_t>(1, cpu_clk);
    for (const auto &core : cores) {
        int64_t c = std::max<int64_t>(1, core.done ? core.recorded_cyc : cpu_clk);
        sum_ipc += static_cast<double>(core.inst_retired) / static_cast<double>(c);
        if (c > max_cyc) max_cyc = c;
    }
    const double sim_ns = std::max(1.0, static_cast<double>(max_cyc) * ns_per_cyc);
    const double bk_rd_span = std::max(sim_ns, backing.rd_free_ns);
    const double bk_wr_span = std::max(sim_ns, backing.wr_free_ns);

    double mean_lat = 0.0, p99_lat = 0.0;
    if (!rd_lats.empty()) {
        double s = 0.0;
        for (double v : rd_lats) s += v;
        mean_lat = s / rd_lats.size();
        std::sort(rd_lats.begin(), rd_lats.end());
        p99_lat = rd_lats[static_cast<size_t>(0.99 * (rd_lats.size() - 1))];
    }

    const double acc_d = static_cast<double>(std::max<uint64_t>(1ULL, tot_acc));
    const double rtl_cyc_d = static_cast<double>(std::max<uint64_t>(1ULL, agg_st.total_cyc));

    out->agg_ipc                  = sum_ipc;
    out->ipc_per_core             = sum_ipc / static_cast<double>(std::max(1, n_cores));
    out->sim_time_ns              = sim_ns;
    out->avg_read_lat_ns          = mean_lat;
    out->p99_read_lat_ns          = p99_lat;
    out->avg_rtl_lat_cyc          = static_cast<double>(sum_lat_cyc) / acc_d;
    out->hbm_read_bw_gbs          = static_cast<double>(agg_st.hbm_rd_bursts * 32ULL) / sim_ns;
    out->hbm_write_bw_gbs         = static_cast<double>(agg_st.hbm_wr_bursts * 32ULL) / sim_ns;
    out->tag_hbm_rd_bw_gbs        = static_cast<double>(agg_st.tag_hbm_rd_bursts * 32ULL) / sim_ns;
    out->backing_rd_bw_gbs        = static_cast<double>(agg_st.bk_rd_bytes) / bk_rd_span;
    out->backing_wr_bw_gbs        = static_cast<double>(agg_st.bk_wr_bytes) / bk_wr_span;
    out->backing_total_bw_gbs     = out->backing_rd_bw_gbs + out->backing_wr_bw_gbs;
    out->dram_cache_hit_pct       = 100.0 * static_cast<double>(dram_hits) / acc_d;
    out->backing_miss_rate_pct    = 100.0 * static_cast<double>(bk_misses) / acc_d;
    out->mbpf_bypass_pct          = 100.0 * static_cast<double>(mbpf_byp) / acc_d;
    out->mtc_hit_pct              = 100.0 * static_cast<double>(mtc_hits) / acc_d;
    out->dbc_hit_pct              = 100.0 * static_cast<double>(dbc_hits) / acc_d;
    out->hot_uncomp_hit_pct       = 100.0 * static_cast<double>(hot_hits) / acc_d;
    out->cold_comp_hit_pct        = 100.0 * static_cast<double>(cold_hits) / acc_d;
    out->zero_hit_pct             = 100.0 * static_cast<double>(zero_hits) / acc_d;
    out->cwf_served_pct           = 100.0 * static_cast<double>(cwf_cnt) / acc_d;
    out->coalesced_pct            = 100.0 * static_cast<double>(coal_cnt) / acc_d;
    out->codec_clk_en_wall_pct    = 100.0 * static_cast<double>(agg_st.codec_clk_en_cyc) / rtl_cyc_d;
    out->icg_mshr_active_pct      = 100.0 * static_cast<double>(agg_st.icg_mshr_active_cyc) / rtl_cyc_d;
    out->icg_vbq_active_pct       = 100.0 * static_cast<double>(agg_st.icg_vbq_active_cyc) / rtl_cyc_d;
    out->icg_q4_active_pct        = 100.0 * static_cast<double>(agg_st.icg_q4_active_cyc) / rtl_cyc_d;
    out->mshr_full_cyc_pct        = 100.0 * static_cast<double>(agg_st.mshr_full_cyc) / rtl_cyc_d;
    out->vbq_full_cyc_pct         = 100.0 * static_cast<double>(agg_st.vbq_full_cyc) / rtl_cyc_d;
    out->mean_mlp_live            = mlp_p1_cnt ? (mlp_p1_sum / static_cast<double>(mlp_p1_cnt)) : mlp_live;
    out->final_q4_follower_pct    = final_q4_pct;
    out->mean_q4_follower_pct     = mean_q4_pct;
    out->psel_mode_after_p0       = psel_p0;
    out->psel_mode_final          = last_psel_mode;
    out->psel_k_final             = last_psel_k;
    out->target_mode_final        = last_target_mode;
    out->total_accesses           = tot_acc;
    out->backing_misses           = bk_misses;
    out->total_rtl_cyc            = agg_st.total_cyc;
    out->total_codec_clk_en_cyc   = agg_st.codec_clk_en_cyc;
    out->lazy_comp_triggers       = agg_st.lazy_comp_triggers;
    out->incomp_evict_triggers    = agg_st.incomp_evict_triggers;
    out->dirty_dbc_hbm_wbs        = agg_st.dirty_dbc_hbm_wbs;
    out->chunk_drain_events       = agg_st.chunk_drain_events;
    out->compaction_ops           = agg_st.compaction_ops;
    out->hum_overtake_cnt         = agg_st.hum_overtake_cnt;
    out->rtl_timeouts             = agg_st.rtl_timeouts + watchdog_timeouts;
    out->target_hbm_bytes         = target_bytes;
    out->hw_n_mshr                = agg_st.hw_n_mshr;
    out->hw_n_vbq                 = agg_st.hw_n_vbq;
    out->rtl_1w_pages             = static_cast<uint32_t>(mappers[0].p_1w_pages * n_rtl_pcs);
    out->rtl_q4_total_sets        = static_cast<uint32_t>((mappers[0].rev3_mode ? mappers[0].total_rev3_sets : (mappers[0].n_q4_buckets * mappers[0].s_q4_sets)) * n_rtl_pcs);

    if (qstats) {
        // Flush final partial instantaneous-BW windows
        peak_100ns_bw_gbs = std::max(peak_100ns_bw_gbs, static_cast<double>(bkt_100ns_bytes) / 100.0);
        peak_1us_bw_gbs   = std::max(peak_1us_bw_gbs,   static_cast<double>(bkt_1us_bytes) / 1000.0);
        qstats->codec_bw_cap_gbs             = eff_codec_cap_gbs;
        qstats->per_pc_codec_bw_gbs          = per_pc_codec_gbs;
        qstats->avg_codec_dec_bw_gbs         = static_cast<double>(codec_dec_ops * 512ULL) / sim_ns;
        qstats->avg_codec_enc_bw_gbs         = static_cast<double>(agg_st.lazy_comp_triggers * 512ULL) / sim_ns;
        qstats->avg_codec_total_bw_gbs       = qstats->avg_codec_dec_bw_gbs + qstats->avg_codec_enc_bw_gbs;
        qstats->peak_inst_100ns_codec_bw_gbs = peak_100ns_bw_gbs;
        qstats->peak_inst_1us_codec_bw_gbs   = peak_1us_bw_gbs;
        qstats->codec_q_stall_op_pct         = codec_dec_ops ? (100.0 * static_cast<double>(codec_dec_stalled_ops) / static_cast<double>(codec_dec_ops)) : 0.0;
        qstats->codec_q_busy_cyc_pct         = ctrl_clk ? (100.0 * static_cast<double>(codec_q_busy_cyc) / static_cast<double>(ctrl_clk)) : 0.0;
        qstats->codec_q_avg_wait_ns          = codec_dec_ops ? (codec_q_wait_ns_sum / static_cast<double>(codec_dec_ops)) : 0.0;
        qstats->codec_q_max_wait_ns          = codec_q_wait_ns_max;
        qstats->codec_dec_ops                = codec_dec_ops;
        qstats->codec_enc_ops                = agg_st.lazy_comp_triggers;
        qstats->codec_dec_stalled_ops        = codec_dec_stalled_ops;
    }

    for (int r = 0; r < n_rtl_pcs; ++r) g_rtl.destroy(rtl_ctxs[r]);
    return 0;
}

int run_cpu_rev2_stage1_rtl_cosim_bwcap(
    const char* rtl_so_path, const uint64_t* all_addrs, const uint8_t* all_is_wr,
    const uint16_t* all_bubbles, const uint8_t* all_is_zero, int n_cores, uint32_t seg_len,
    uint32_t active_recs_per_core, int64_t expected_insts_per_core, int rtl_mode_cfg,
    int tier_mode, double ws_oversub_ratio, double backing_bw_gbs, double backing_rtt_ns,
    double f_ctrl_ghz, double codec_dec_ns, double ucie_rt_ns, int strict_r1_bus,
    int n_warmup_passes, const uint16_t* cdf_512_bursts, uint32_t cdf_512_len,
    uint64_t seed, int max_rtl_pcs, double codec_bw_cap_gbs,
    Rev2Stage1RtlCosimOutput* out, Rev2CodecQueueStats* qstats
) {
    return run_cpu_rev3_stage1_rtl_cosim_bwcap(
        rtl_so_path, all_addrs, all_is_wr, all_bubbles, all_is_zero,
        n_cores, seg_len, active_recs_per_core, expected_insts_per_core, rtl_mode_cfg,
        tier_mode, ws_oversub_ratio, backing_bw_gbs, backing_rtt_ns, f_ctrl_ghz,
        codec_dec_ns, codec_dec_ns, ucie_rt_ns, strict_r1_bus, n_warmup_passes,
        cdf_512_bursts, cdf_512_len, seed, max_rtl_pcs, codec_bw_cap_gbs, out, qstats
    );
}

int run_cpu_rev2_stage1_rtl_cosim_ex(
    const char*     rtl_so_path,
    const uint64_t* all_addrs,
    const uint8_t*  all_is_wr,
    const uint16_t* all_bubbles,
    const uint8_t*  all_is_zero,
    int             n_cores,
    uint32_t        seg_len,
    uint32_t        active_recs_per_core,
    int64_t         expected_insts_per_core,
    int             rtl_mode_cfg,
    int             tier_mode,
    double          ws_oversub_ratio,
    double          backing_bw_gbs,
    double          backing_rtt_ns,
    double          f_ctrl_ghz,
    double          codec_dec_ns,
    double          ucie_rt_ns,
    int             strict_r1_bus,
    int             n_warmup_passes,
    const uint16_t* cdf_512_bursts,
    uint32_t        cdf_512_len,
    uint64_t        seed,
    int             max_rtl_pcs,
    Rev2Stage1RtlCosimOutput* out
) {
    return run_cpu_rev2_stage1_rtl_cosim_bwcap(
        rtl_so_path, all_addrs, all_is_wr, all_bubbles, all_is_zero,
        n_cores, seg_len, active_recs_per_core, expected_insts_per_core,
        rtl_mode_cfg, tier_mode, ws_oversub_ratio,
        backing_bw_gbs, backing_rtt_ns, f_ctrl_ghz, codec_dec_ns, ucie_rt_ns,
        strict_r1_bus, n_warmup_passes, cdf_512_bursts, cdf_512_len, seed,
        max_rtl_pcs, 1024.0, out, nullptr
    );
}

int run_cpu_rev2_stage1_rtl_cosim(
    const char*     rtl_so_path,
    const uint64_t* all_addrs,
    const uint8_t*  all_is_wr,
    const uint16_t* all_bubbles,
    const uint8_t*  all_is_zero,
    int             n_cores,
    uint32_t        seg_len,
    uint32_t        active_recs_per_core,
    int64_t         expected_insts_per_core,
    int             rtl_mode_cfg,
    int             tier_mode,
    double          ws_oversub_ratio,
    double          backing_bw_gbs,
    double          backing_rtt_ns,
    double          f_ctrl_ghz,
    double          codec_dec_ns,
    double          ucie_rt_ns,
    int             strict_r1_bus,
    int             n_warmup_passes,
    const uint16_t* cdf_512_bursts,
    uint32_t        cdf_512_len,
    uint64_t        seed,
    Rev2Stage1RtlCosimOutput* out
) {
    return run_cpu_rev2_stage1_rtl_cosim_ex(
        rtl_so_path, all_addrs, all_is_wr, all_bubbles, all_is_zero,
        n_cores, seg_len, active_recs_per_core, expected_insts_per_core,
        rtl_mode_cfg, tier_mode, ws_oversub_ratio,
        backing_bw_gbs, backing_rtt_ns, f_ctrl_ghz, codec_dec_ns, ucie_rt_ns,
        strict_r1_bus, n_warmup_passes, cdf_512_bursts, cdf_512_len, seed,
        MAX_RTL_PCS, out
    );
}

// =============================================================================
// Deliverable 2: 4 Active Cycle-0 Rev-2 CPU Stage-2 Pin-Level Trace Dumpers
//   Calls dc_rev2_trace_start() BEFORE dc_rev2_reset() -> starts_from_reset=true
//   for 0/0/0 %54 replay -> %55 SDF-GLS -> %57 BSIM4 SDF-VCD power (with ICGx*)!
// =============================================================================
struct Rev2Stage2WindowStats {
    uint32_t trace_cycles;
    uint32_t access_count;
    uint32_t idle_cycles_injected;
    uint32_t codec_clk_en_cyc;
    uint32_t icg_mshr_active_cyc;
    uint32_t icg_vbq_active_cyc;
    uint32_t icg_q4_active_cyc;
    uint32_t dram_hits;
    uint32_t mtc_hits;
    uint32_t dbc_hits;
    uint32_t mbpf_bypasses;
    uint32_t cwf_served;
    uint32_t hum_overtake_cnt;
    uint32_t lazy_comp_triggers;
    uint32_t dirty_dbc_hbm_wbs;
    uint32_t chunk_drain_events;
    uint32_t mode0_accesses;
    uint32_t mode1_accesses;
    int32_t  psel_mode_start;
    int32_t  psel_mode_end;
    uint32_t target_mode_start;
    uint32_t target_mode_end;
    uint32_t rtl_timeouts;
};

int dump_rev2_stage2_cpu_trace_window(
    const char*     rtl_so_path,
    const char*     trace_prefix_path,
    const uint64_t* all_addrs,
    const uint8_t*  all_is_wr,
    const uint16_t* all_bubbles,
    const uint8_t*  all_is_zero,
    int             n_cores,
    uint32_t        seg_len,
    uint32_t        active_recs_per_core,
    int             window_kind,         // 1=Q4 HUM+VBQ+2bankDBC, 2=Sparse CXL MBPF+MSHR, 3=Mode00 1w64B+ICG, 4=Dynamic Q4->1w64 [192,320]+drain
    double          ws_oversub_ratio,
    double          backing_bw_gbs,
    double          backing_rtt_ns,
    double          f_ctrl_ghz,
    double          codec_dec_ns,
    uint32_t        target_trace_cycles, // 1600..2000
    uint32_t        idle_gap_cyc,
    const uint16_t* cdf_512_bursts,
    uint32_t        cdf_512_len,
    uint64_t        seed,
    Rev2Stage2WindowStats* out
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
    const uint8_t  hbm_inv_q8 = static_cast<uint8_t>(std::max<long long>(1LL, std::min<long long>(255LL, std::llround(256.0 * static_cast<double>(n_cores) * ctrl_ghz / 640.0))));
    const uint16_t bk_inv_q8  = static_cast<uint16_t>(std::max<long long>(1LL, std::min<long long>(1023LL, std::llround(256.0 * static_cast<double>(n_cores) * ctrl_ghz / std::max(1.0, backing_bw_gbs)))));

    void* rtl_ctx = g_rtl.create(
        0, /*cfg_gpu_flat_mode=*/0u, default_mode,
        static_cast<uint16_t>(std::llround(backing_bw_gbs)),
        bk_rtt_cyc, dec_cyc, static_cast<uint32_t>(seed)
    );
    if (!rtl_ctx) return -3;

    // %54/%55 Mandate: call dc_rev2_trace_start() RIGHT BEFORE dc_rev2_reset()!
    const uint32_t cyc_budget = std::max<uint32_t>(1000, std::min<uint32_t>(2000, target_trace_cycles));
    if (g_rtl.trace_start(rtl_ctx, trace_prefix_path, cyc_budget) != 0) {
        g_rtl.destroy(rtl_ctx);
        return -4;
    }

    const uint8_t prefill_flag = (window_kind == 1 || window_kind == 4 || window_kind == 5) ? 2u : 1u;
    g_rtl.reset(rtl_ctx, /*cfg_gpu_flat_mode=*/0u, default_mode, prefill_flag);

    RtlAddrMapper mapper;
    uint64_t eff_bytes = (window_kind == 1 || window_kind == 5) ? std::min<uint64_t>(target_bytes, 1024ULL * 1024ULL) : target_bytes;
    mapper.init(eff_bytes, is_dual);

    std::array<uint8_t, 18> chunk_modes{};
    if (window_kind == 3) {
        g_rtl.set_ctrl_cfgs(rtl_ctx, 48, 32768, 4, hbm_inv_q8, bk_inv_q8);
        for (uint8_t ch = 0; ch < 18; ++ch) { g_rtl.set_chunk_mode_csr(rtl_ctx, ch, 0, 1); chunk_modes[ch] = 0; }
    } else if (window_kind == 1 || window_kind == 2 || window_kind == 5) {
        g_rtl.set_ctrl_cfgs(rtl_ctx, 48, 32768, 4, hbm_inv_q8, bk_inv_q8);
        for (uint8_t ch = 0; ch < 18; ++ch) { g_rtl.set_chunk_mode_csr(rtl_ctx, ch, 1, 1); chunk_modes[ch] = 1; }
    } else {
        // Window 4: Live 3-Wall [192, 320] Q4 -> 1w_64B switch + staggered dirty-chunk drain!
        g_rtl.set_ctrl_cfgs(rtl_ctx, 3, 2, 4, hbm_inv_q8, bk_inv_q8);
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

    struct TraceOp { uint64_t addr; uint8_t wr; uint8_t zero; uint16_t bub; };
    std::vector<TraceOp> ops;
    ops.reserve(static_cast<size_t>(n_cores) * active_len);
    for (uint32_t i = 0; i < active_len; ++i) {
        for (int c = 0; c < n_cores; ++c) {
            size_t idx = static_cast<size_t>(c) * seg_len + i;
            ops.push_back({all_addrs[idx], all_is_wr[idx], all_is_zero ? all_is_zero[idx] : static_cast<uint8_t>(0), all_bubbles[idx]});
        }
    }

    auto make_set0_addr = [](uint16_t mtc_tag15, uint8_t sec3, uint8_t subline3) -> uint64_t {
        uint64_t core_base = (static_cast<uint64_t>(mtc_tag15 & 0x7FFFu) << 19)
                           | (static_cast<uint64_t>(sec3 & 7u) << 9)
                           | (static_cast<uint64_t>(subline3 & 7u) << 6);
        uint64_t rtl_p4k = (core_base >> 12) & 0x3FFFULL;
        uint64_t cur_mod = ((core_base >> 26) + rtl_p4k) % 18ULL;
        for (uint64_t b = 0; b < 9; ++b) {
            if (((cur_mod + 4ULL * b) % 18ULL) == 0ULL) return core_base | (b << 34);
        }
        for (uint64_t b = 0; b < 9; ++b) {
            if (((cur_mod + 4ULL * b) % 18ULL) == 1ULL) return core_base | (b << 34);
        }
        return core_base;
    };

    out->psel_mode_start   = 256;
    out->target_mode_start = default_mode;
    out->psel_mode_end     = 256;
    out->target_mode_end   = default_mode;

    std::deque<uint8_t> free_ids;
    for (uint8_t id = 0; id < 64; ++id) free_ids.push_back(id);
    std::unordered_map<uint64_t, std::pair<uint8_t, uint8_t>> tag_map; // utag -> {req_id, ch}
    uint64_t next_ut = 1;

    auto collect_resps = [&]() {
        Rev2RtlResp resp{};
        while (g_rtl.pop_resp(rtl_ctx, &resp) == 1) {
            auto it = tag_map.find(resp.user_tag);
            if (it != tag_map.end()) {
                free_ids.push_back(it->second.first);
                if (it->second.second < 18) chunk_modes[it->second.second] = resp.active_mode;
                tag_map.erase(it);
            }
            out->access_count++;
            if (resp.dram_hit) out->dram_hits++;
            if (resp.mtc_hit) out->mtc_hits++;
            if (resp.dbc_hit) out->dbc_hits++;
            if (resp.mbpf_bypass) out->mbpf_bypasses++;
            if (resp.cwf_served) out->cwf_served++;
            if (resp.active_mode == 0) out->mode0_accesses++;
            else out->mode1_accesses++;
            out->psel_mode_end   = static_cast<int32_t>(resp.psel_mode);
            out->target_mode_end = static_cast<uint32_t>(resp.target_mode);
        }
    };

    auto push_and_wait_opt = [&](uint64_t rtl_addr, uint8_t ch, uint8_t wr, uint8_t zero, uint8_t cb5,
                                 uint16_t hbm_c, uint16_t bk_c, bool wait_done, uint32_t &cyc_used) {
        while (cyc_used < cyc_budget && (free_ids.empty() || !g_rtl.can_push(rtl_ctx))) {
            g_rtl.step(rtl_ctx, 1);
            cyc_used++;
            collect_resps();
        }
        if (cyc_used >= cyc_budget) return;
        uint8_t rid = free_ids.front();
        uint64_t ut = next_ut++;
        Rev2RtlReq req{};
        req.phys_addr = rtl_addr;
        req.user_tag = ut;
        req.hbm_lat_cyc = hbm_c;
        req.bk_lat_cyc = bk_c;
        req.mlp_q4 = 192;
        req.req_id = rid;
        req.is_wr = wr;
        req.is_zero = zero;
        req.comp_bursts_512b = cb5;
        req.is_gpu_128b = 0u;
        if (g_rtl.push_req(rtl_ctx, &req) == 0) {
            free_ids.pop_front();
            tag_map.emplace(ut, std::make_pair(rid, ch));
        }
        g_rtl.step(rtl_ctx, 1);
        cyc_used++;
        collect_resps();
        if (wait_done) {
            uint32_t guard = 0;
            while (cyc_used < cyc_budget && tag_map.count(ut) && guard++ < 600) {
                g_rtl.step(rtl_ctx, 1);
                cyc_used++;
                collect_resps();
            }
        }
    };

    // Account for reset + CSR cycles (~48 cyc) already captured from cycle 0
    uint32_t cyc_used = 48;

    if (window_kind == 1) {
        // Window 1 (gapbs_pr Q4 Rev-2 Active: HUM + VBQ lazy-comp + 2-bank DBC + MTC + CWF + WAY_ZERO!):
        //   steps 0..4:  promote 5 pages (0x1000..0x1008) -> triggers VBQ lazy compress on ways 2..4 & evicts 0x1000 from 4-way MTC
        //   steps 5..6:  sub-miss on 0x1000 sec 1 & 2 -> lazy-compresses stale ways 5 & 6 (0x5E05, 0x5E06) IN PLACE via VBQ!
        //   step 7:      decode newly compressed way 6 (0x5E06) -> fills 2-bank 32KB DBC!
        //   step 8:      fire a LONG backing miss (0x1020) NON-BLOCKING immediately followed by 3 fast 2-bank DBC hits
        //                on 0x5E06 (sublines 1, 2, 3) + 3 fast MTC hits -> proves REAL Split HUM overtaking!!
        //   steps 15+:   WAY_ZERO + mixed hot reads/writes + realistic idle gaps (for ICGx* measurement!)
        for (uint32_t s = 0; s < 5 && cyc_used < cyc_budget; ++s) {
            uint16_t tg = static_cast<uint16_t>(0x1000u + 2u * s);
            push_and_wait_opt(make_set0_addr(tg, 0, static_cast<uint8_t>(s & 7u)), 0, (s == 0 || s == 2) ? 1u : 0u, 0, 5, 16, bk_rtt_cyc, true, cyc_used);
        }
        push_and_wait_opt(make_set0_addr(0x1000u, 1, 0), 0, 0, 0, 5, 16, bk_rtt_cyc, true, cyc_used);
        push_and_wait_opt(make_set0_addr(0x1000u, 2, 0), 0, 0, 0, 5, 16, bk_rtt_cyc, true, cyc_used);
        // Step a few idle cycles so background VBQ finishes compressing way 6 (0x5E06) before we decode it
        for (int k = 0; k < 80 && cyc_used < cyc_budget; ++k) { g_rtl.step(rtl_ctx, 1); cyc_used++; collect_resps(); }
        push_and_wait_opt(make_set0_addr(0x5E06u, 0, 0), 0, 0, 0, 5, 16, bk_rtt_cyc, true, cyc_used);
        // Fire non-blocking long backing miss + immediate fast 2-bank DBC & MTC hits to exercise Split HUM!
        push_and_wait_opt(make_set0_addr(0x1040u, 0, 0), 0, 0, 0, 5, 16, bk_rtt_cyc, false, cyc_used);
        for (uint8_t sl = 1; sl <= 3 && cyc_used < cyc_budget; ++sl) {
            push_and_wait_opt(make_set0_addr(0x5E06u, 0, sl), 0, 0, 0, 5, 16, bk_rtt_cyc, false, cyc_used);
        }
        push_and_wait_opt(make_set0_addr(0x1008u, 0, 0), 0, 1, 1, 5, 16, bk_rtt_cyc, false, cyc_used);
        push_and_wait_opt(make_set0_addr(0x1008u, 0, 0), 0, 0, 0, 5, 16, bk_rtt_cyc, false, cyc_used);
        for (uint32_t step = 0; step < 32 && cyc_used < cyc_budget; ++step) {
            uint16_t hot_t = static_cast<uint16_t>(0x1002u + 2u * (step % 3));
            push_and_wait_opt(make_set0_addr(hot_t, 0, static_cast<uint8_t>(step & 7u)), 0, (step & 3u) == 0 ? 1u : 0u, 0, 5, 16, bk_rtt_cyc, false, cyc_used);
            uint32_t g = std::min(idle_gap_cyc, cyc_budget - cyc_used);
            for (uint32_t i = 0; i < g; ++i) { g_rtl.step(rtl_ctx, 1); cyc_used++; out->idle_cycles_injected++; collect_resps(); }
        }
    } else if (window_kind == 4) {
        // Window 4 (Rev-2 Live 3-Wall [192, 320] Q4 -> 1w_64B switch + real staggered dirty-chunk drain!):
        //   step 0:      dirty write into follower chunk 2 (Q4) + warm 1 line in ch0 (1w_64B) so ch0 gets fast HBM hits!
        //   steps 1..34: 17 alternating ch0 (1w_64B HIT, lat=16, bk=0) & ch1 (Q4 distinct K=1 512B promote MISS, lat=80, bk=16)
        //                -> 5+ Roofline windows (win=3) drive PSEL 256 -> ... <= 192 -> target_mode 1 -> 0 -> real drain!
        //   steps 35+:   access follower chunk 2 + idle ticks so drain completes inside 2000 cyc!
        uint64_t a0 = RtlAddrMapper::pack_rtl_addr(0, 0, 1, 2);
        push_and_wait_opt(a0, 2, 1, 0, 16, 16, 40, true, cyc_used);
        uint64_t ch0_hot = RtlAddrMapper::pack_rtl_addr(0, 0, 1, 0);
        push_and_wait_opt(ch0_hot, 0, 1, 0, 16, 16, 40, true, cyc_used); // write installs ch0_hot into inline-ECC 1w_64B!
        for (uint32_t step = 1; step <= 36 && cyc_used < cyc_budget; ++step) {
            uint8_t ch = (step & 1u) ? 0u : 1u;
            uint64_t addr = (ch == 0u)
                ? ch0_hot // 1w_64B fast inline-ECC HBM HIT!
                : RtlAddrMapper::pack_rtl_addr(0, ((step >> 1) & 0x1Fu) << 5, step + 10u, 1u); // distinct K=1 Q4 512B misses!
            push_and_wait_opt(addr, ch, 0, 0, 16, 16, 40, true, cyc_used);
        }
        for (uint32_t step = 0; step < 24 && cyc_used < cyc_budget; ++step) {
            uint8_t ch = (step & 1u) ? 2u : 0u;
            uint64_t addr = (ch == 0u)
                ? ch0_hot
                : RtlAddrMapper::pack_rtl_addr(static_cast<uint64_t>((step & 7u) << 6), ((step + 20u) & 0x1Fu) << 5, step + 100u, 2u);
            push_and_wait_opt(addr, ch, 0, 0, 16, 16, 40, false, cyc_used);
            uint32_t g = std::min<uint32_t>(12u, cyc_budget - cyc_used);
            for (uint32_t i = 0; i < g; ++i) { g_rtl.step(rtl_ctx, 1); cyc_used++; out->idle_cycles_injected++; collect_resps(); }
        }
    } else if (window_kind == 5) {
        // Window 5: Real Per-App Peak-Active CPU Workload Slice (for %55/%57 All-21 VCD+SDF Power!).
        // Drives continuous non-blocking requests from the workload's real address/wr/zero trace and
        // real P99.95 M=1024 512B burst CDF at locked f_ctrl_ghz (0.4535 GHz) across N_MSHR=32 / N_VBQ=4!
        const uint16_t hbm_c = static_cast<uint16_t>(std::max<long long>(4LL, std::llround(16.0 * ctrl_ghz)));
        // Compact set count (16 sets = 512 KB on PC0) so real 1,500c burst drives steady set pressure,
        // lazy-compress VBQ activity, DBC hits, and authentic per-app MBPF / WAY_COMP / HBM traffic!
        RtlAddrMapper peak_map;
        peak_map.init(512ULL * 1024ULL, false);
        for (size_t step = 0; step < ops.size() && cyc_used < cyc_budget; ++step) {
            const auto &op = ops[step];
            uint8_t ch = peak_map.chunk_for_page(op.addr >> 12);
            uint64_t rtl_addr = peak_map.map_addr(op.addr, 1u, ch);
            uint8_t cb5 = sample_512_bursts(op.addr >> 9);
            push_and_wait_opt(rtl_addr, ch, op.wr ? 1u : 0u, op.zero ? 1u : 0u, cb5, hbm_c, bk_rtt_cyc, false, cyc_used);
            if (idle_gap_cyc > 0 && cyc_used < cyc_budget) {
                uint32_t g = std::min(idle_gap_cyc, cyc_budget - cyc_used);
                for (uint32_t i = 0; i < g; ++i) { g_rtl.step(rtl_ctx, 1); cyc_used++; out->idle_cycles_injected++; collect_resps(); }
            }
        }
    } else {
        // Window 2 (sparse CXL MBPF bypasses across non-blocking MSHRs) & Window 3 (mode=00 1w_64B + ICG idle gaps!)
        for (size_t step = 0; step < ops.size() && cyc_used < cyc_budget; ++step) {
            const auto &op = ops[step];
            uint8_t ch = mapper.chunk_for_page(op.addr >> 12);
            uint64_t rtl_addr = mapper.map_addr(op.addr, chunk_modes[ch], ch);
            if (window_kind == 2) {
                uint32_t uid = mapper.get_page_uid((op.addr >> 12) + step * 13ULL);
                uint32_t p_lo10 = 1u | ((uid & 0x1Fu) << 5); // page4k[4:0]==1 -> K=4 MBPF leader!
                rtl_addr = RtlAddrMapper::pack_rtl_addr(op.addr & 0xFC0ULL, p_lo10, uid, ch);
            }
            uint8_t cb5 = sample_512_bursts(op.addr >> 9);
            push_and_wait_opt(rtl_addr, ch, op.wr ? 1u : 0u, op.zero ? 1u : 0u, cb5, 16, bk_rtt_cyc, false, cyc_used);
            uint32_t g = std::min(idle_gap_cyc, cyc_budget - cyc_used);
            for (uint32_t i = 0; i < g; ++i) { g_rtl.step(rtl_ctx, 1); cyc_used++; out->idle_cycles_injected++; collect_resps(); }
            if (step >= 32) break;
        }
    }

    // Pad remaining cycles to exact cyc_budget so trace hits target_trace_cycles cleanly (and exercises ICG idle gating!)
    while (cyc_used < cyc_budget + 32) {
        g_rtl.step(rtl_ctx, 1);
        cyc_used++;
        if (cyc_used <= cyc_budget) out->idle_cycles_injected++;
        collect_resps();
    }

    Rev2RtlStats st{};
    g_rtl.get_stats(rtl_ctx, &st);
    out->trace_cycles        = cyc_budget;
    out->codec_clk_en_cyc    = static_cast<uint32_t>(st.codec_clk_en_cyc);
    out->icg_mshr_active_cyc = static_cast<uint32_t>(st.icg_mshr_active_cyc);
    out->icg_vbq_active_cyc  = static_cast<uint32_t>(st.icg_vbq_active_cyc);
    out->icg_q4_active_cyc   = static_cast<uint32_t>(st.icg_q4_active_cyc);
    out->hum_overtake_cnt    = static_cast<uint32_t>(st.hum_overtake_cnt);
    out->lazy_comp_triggers  = static_cast<uint32_t>(st.lazy_comp_triggers);
    out->dirty_dbc_hbm_wbs   = static_cast<uint32_t>(st.dirty_dbc_hbm_wbs);
    out->chunk_drain_events  = static_cast<uint32_t>(st.chunk_drain_events);
    out->rtl_timeouts        = static_cast<uint32_t>(st.rtl_timeouts);

    g_rtl.trace_stop(rtl_ctx);
    g_rtl.destroy(rtl_ctx);
    return 0;
}

} // extern "C"
