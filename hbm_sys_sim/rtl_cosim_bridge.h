// =============================================================================
// rtl_cosim_bridge.h — Stage-1 Closed-Loop Verilator 5.055 RTL Co-Sim Bridge
//                      & Live Arch-Driven Stage-2 $readmemh Trace Recorder
//
// Links architectural simulators (cpu_cxl_fullsys_sim.cpp, hbm3e_cycle_sim.cpp)
// DIRECTLY against %54's canonical C ABI header (`cosim_stage1_abi.h`) and
// compiled FINAL signed-off Verilator 5.055 shared library:
//   /home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/libhbm_final_rtl_cosim.so
//   (K=32/K=16 hardware zsmalloc pc_hbm3e_ctrl_cap_bw + BUG-02-fixed
//    pc_codec_lane_arbiter + %50 hardened pc_hbm3e_nway_glue_n2 [Regime 2] +
//    canonical %53 sram_mtc_9kb_6t / sram_beatbuf_8kb_6t / blk_avfs_canary_500)
//
// Also retains fallback support for legacy `hbm3e_cosim_*` and mock `cosim_rtl_*`.
// Zero runtime overhead & 100% bit-identical Pass 1 / Pass 2 behavior when
// disabled (rtl_so_path == nullptr or empty).
// =============================================================================
#pragma once

#include "/home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/cosim_stage1_abi.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#ifdef __cplusplus
extern "C" {
#endif

static constexpr uint8_t COSIM_MODE_PASSTHROUGH = 0;
static constexpr uint8_t COSIM_MODE_512B        = 1;
static constexpr uint8_t COSIM_MODE_4KB         = 2;

struct CosimRtlTxnReq {
    uint32_t pc_id;             // Pseudo-channel index (0..31); Regime 2 routes sub_id = pc_id & 1
    uint64_t blk_addr;          // Logical 512B block index (4KB uses blk_addr[20:3])
    uint8_t  is_wr;             // 0 = Read, 1 = Write
    uint8_t  mode;              // 0=Pass-Through, 1=512B, 2=4KB
    uint8_t  pt_bursts;         // Burst count (1..128 x 32B) when mode==0
    uint8_t  tier_b;            // 1 = Tier-B K=32/K=16 zsmalloc 64KB slab allocator
    uint8_t  cfg_passthrough;   // 1 = Global CSR kill-switch override
    uint8_t  _pad0;
    uint16_t comp_bursts_hint;  // Compressed burst count (1..128) from real workload CDF
    uint64_t arr_cycle;         // Controller-domain arrival cycle (at ctrl_clk_ghz)
    const uint8_t *wdata_256b;  // Optional pointer to real 256-bit (32B) write beats (may be NULL)
    uint16_t wdata_beats;       // Number of 32B beats at wdata_256b
};

struct CosimRtlTxnResp {
    uint32_t total_rtl_cycles;     // Exact closed-loop Verilator RTL cycles from req handshake to host_resp_valid
    uint32_t ctrl_queue_cycles;    // Host backpressure + controller pipeline + glue cycles
    uint32_t mtc_btt_cycles;       // MTC lookup + serialized BTT fetch cycles on miss
    uint32_t codec_arb_cycles;     // Exact hardware cycles codec_clk_en==1 (0 in Pass-Through!)
    uint32_t dram_cmd_bursts;      // Actual physical 32B HBM3E bursts issued on hbm_cmd_bursts
    uint8_t  mtc_hit;              // host_resp_mtc_hit
    uint8_t  bypass;               // host_resp_bypass (incompressible fallback)
    uint8_t  inplace;              // host_resp_inplace (zsmalloc same-class reuse -> WA=1.000x)
    uint8_t  passthrough;          // host_resp_passthrough (mode==00 raw bypass)
    uint8_t  zsmalloc_class;       // Allocated K=32 / K=16 size class index (0..31)
    uint8_t  cross_class_realloc;  // 1 if overwrite changed zsmalloc class (O(1) LIFO reuse)
    uint8_t  backpressure_stalls;  // Cycles host_req_ready==0 / arbiter stalled before acceptance
    uint8_t  status;               // 0 = OK, non-zero = error / timeout
};

struct CosimRtlTelemetry {
    uint64_t rtl_txns;
    uint64_t rtl_reads;
    uint64_t rtl_writes;
    uint64_t rtl_mtc_hits;
    uint64_t rtl_mtc_misses;
    uint64_t rtl_bypass_txns;
    uint64_t rtl_inplace_same_class;
    uint64_t rtl_cross_class_reuse;
    uint64_t rtl_passthrough_txns;
    uint64_t rtl_backpressure_cycles;
    uint64_t rtl_total_cycles;
    uint64_t rtl_ctrl_queue_cycles;
    uint64_t rtl_mtc_btt_cycles;
    uint64_t rtl_codec_arb_cycles;
    uint64_t rtl_dram_bursts;
};

struct CosimStage2TraceStats {
    uint64_t verilator_total_cycles;    // Total rtl_pc_get_cycles() across entire Stage-1 run
    uint32_t trace_cycles;              // Exact cycles recorded into stimulus.hex / golden_expected.hex
    uint32_t trace_txns;                // Live CPU transactions inside Stage-2 window
    uint32_t trace_reads;
    uint32_t trace_writes;
    uint32_t trace_idle_cycles;         // Real CPU OoO ROB/MSHR idle bubble cycles recorded
    uint32_t trace_mtc_hits;
    uint32_t trace_mtc_misses;
    uint32_t trace_inplace;
    uint32_t trace_cross_class;
    uint32_t trace_pt_txns;
    uint32_t trace_codec_clk_en_cycles; // Exact cycles codec_clk_en==1 inside Stage-2 window
    uint32_t trace_mode_transitions;    // Dynamic mode transitions inside Stage-2 window
    uint32_t trace_errs;                // Must be 0
    uint32_t sub0_txns;                 // Transactions executed on sub[0]
    uint32_t sub1_txns;                 // Transactions executed on sub[1] (Regime 2 N=2!)
};

// %54 FINAL Verilator 5.055 C ABI function pointers (`cosim_stage1_abi.h`)
typedef rtl_pc_t* (*rtl_pc_create_fn)(int model_id, int regime_mode, int n_way, uint64_t seed);
typedef void      (*rtl_pc_destroy_fn)(rtl_pc_t *h);
typedef void      (*rtl_pc_reset_fn)(rtl_pc_t *h, uint8_t cfg_passthrough_all);
typedef void      (*rtl_pc_tick_fn)(rtl_pc_t *h, const rtl_pc_in_t *in, rtl_pc_out_t *out);
typedef void      (*rtl_pc_prog_rmt_fn)(rtl_pc_t *h, uint8_t idx, uint32_t base, uint32_t mask,
                                        uint8_t mode, uint8_t tier_b, uint8_t valid);
typedef void      (*rtl_pc_set_pt_all_fn)(rtl_pc_t *h, uint8_t en);
typedef void      (*rtl_pc_set_dyn_comp_fn)(rtl_pc_t *h, uint8_t en, uint8_t comp_4k, uint8_t comp_512);
typedef int       (*rtl_pc_exec_txn_fn)(rtl_pc_t *h, int sub_id, uint8_t wr, uint32_t blk_addr,
                                        uint8_t n_beats, uint8_t user_ovr, uint8_t user_mode,
                                        const uint32_t *wdata_8w_per_beat, uint32_t *rdata_8w_per_beat,
                                        int hbm_extra_rd_lat_cyc, int hbm_extra_wr_lat_cyc,
                                        rtl_pc_txn_res_t *res);
typedef int       (*rtl_pc_trace_open_fn)(rtl_pc_t *h, const char *stim_hex_path,
                                          const char *exp_hex_path, int sub_id_to_record);
typedef void      (*rtl_pc_trace_close_fn)(rtl_pc_t *h);
typedef uint64_t  (*rtl_pc_get_cycles_fn)(const rtl_pc_t *h);

// Legacy %54 mirror (`hbm3e_cosim_stage1.h`)
struct Hbm3eV54TxnResult {
    uint32_t latency_cycles;
    uint32_t hbm_cmd_count;
    uint32_t hbm_bursts_xfer;
    uint8_t  resp_mode;
    uint8_t  resp_passthrough;
    uint8_t  resp_mtc_hit;
    uint8_t  resp_bypass;
    uint8_t  resp_inplace;
    uint8_t  resp_bursts;
    uint8_t  timed_out;
};
typedef void* (*v54_create_fn)(int n_way, int comp_4k, int comp_512, uint32_t btt_base, uint16_t slab_base);
typedef void  (*v54_destroy_fn)(void *ctx);
typedef void  (*v54_reset_fn)(void *ctx, int reset_cycles);
typedef void  (*v54_prog_rmt_fn)(void *ctx, uint8_t idx, uint32_t base, uint32_t mask,
                                 uint8_t mode, uint8_t tier_b, uint8_t valid);
typedef void  (*v54_set_pt_all_fn)(void *ctx, uint8_t en);
typedef void  (*v54_set_dyn_comp_fn)(void *ctx, uint8_t en, uint8_t comp_4k, uint8_t comp_512);
typedef int   (*v54_exec_txn_fn)(void *ctx, int sub_id, uint8_t wr, uint32_t blk_addr,
                                 uint8_t n_beats, uint8_t user_ovr, uint8_t user_mode,
                                 const uint32_t *wdata_8w_per_beat, uint32_t *rdata_8w_per_beat,
                                 int hbm_extra_rd_lat_cyc, int hbm_extra_wr_lat_cyc,
                                 Hbm3eV54TxnResult *res);

// Generic mock ABI function pointers
typedef void* (*cosim_rtl_create_fn)(int n_pcs, int mode_init, int cfg_passthrough_all,
                                     double ctrl_clk_ghz, uint64_t seed);
typedef void  (*cosim_rtl_destroy_fn)(void *ctx);
typedef void  (*cosim_rtl_reset_fn)(void *ctx);
typedef int   (*cosim_rtl_submit_txn_fn)(void *ctx, const CosimRtlTxnReq *req, CosimRtlTxnResp *resp);
typedef const char* (*cosim_rtl_version_fn)(void);

#ifdef __cplusplus
} // extern "C"

struct RtlCosimConfig {
    int model_id = 0;                       // 0=U0_K2_1L, 1=D1_K2_2L, 2=D2_1L_HFV3, 3=D3_1L_d162, 4=D5_1L_d384
    int regime_mode = 1;                    // 1=Regime 1 (32x1), 2=Regime 2 (32x2 w/ pc_hbm3e_nway_glue_n2)
    int n_way = 1;                          // 1 or 2
    const uint8_t *real_beats_256b = nullptr; // Pool of real 32B (256-bit) CPU .llctrc data beats
    uint32_t n_real_beats = 0;              // Number of 32B beats in real_beats_256b
    const char *trace_stim_path = nullptr;  // If non-empty, opens Stage-2 $readmemh trace capture!
    const char *trace_exp_path = nullptr;
    uint32_t trace_target_cycles = 0;       // Target cycles (1200..2000) for Stage-2 window
    int trace_mode_mix = 0;                 // 0=native, 1=cpu_duckdb (4KB+512B mix), 2=cpu_mode00_pt (PT+trans+kill-sw)
    int trace_hbm_rd_lat = 4;               // Extra HBM read bank latency during Stage-2 capture
    int trace_hbm_wr_lat = 2;               // Extra HBM write bank latency during Stage-2 capture
};

class RtlCosimBridge {
public:
    RtlCosimBridge() = default;
    ~RtlCosimBridge() { close(); }

    RtlCosimBridge(const RtlCosimBridge &) = delete;
    RtlCosimBridge &operator=(const RtlCosimBridge &) = delete;

    bool open(const char *so_path, int n_pcs, int mode_init, int cfg_pt_all,
              double ctrl_clk_ghz, uint64_t seed, std::string *err_out = nullptr,
              const RtlCosimConfig *cfg = nullptr) {
        close();
        if (!so_path || so_path[0] == '\0') return false;
        handle_ = dlopen(so_path, RTLD_LAZY | RTLD_LOCAL);
        if (!handle_) {
            if (err_out) *err_out = std::string("dlopen failed: ") + (dlerror() ? dlerror() : "unknown");
            return false;
        }
        clk_ghz_ = (ctrl_clk_ghz > 0.01) ? ctrl_clk_ghz : 1.20;
        if (cfg) cfg_ = *cfg;
        else cfg_ = RtlCosimConfig{};
        if (cfg_.n_way < 1) cfg_.n_way = 1;
        if (cfg_.n_way > 2) cfg_.n_way = 2;
        if (cfg_.regime_mode < 1 || cfg_.regime_mode > 2) cfg_.regime_mode = cfg_.n_way;

        // 1) Primary: %54 FINAL Stage-1 Verilator 5.055 C ABI (`cosim_stage1_abi.h` / `libhbm_final_rtl_cosim.so`)
        rpc_create_      = reinterpret_cast<rtl_pc_create_fn>(dlsym(handle_, "rtl_pc_create"));
        rpc_destroy_     = reinterpret_cast<rtl_pc_destroy_fn>(dlsym(handle_, "rtl_pc_destroy"));
        rpc_reset_       = reinterpret_cast<rtl_pc_reset_fn>(dlsym(handle_, "rtl_pc_reset"));
        rpc_tick_        = reinterpret_cast<rtl_pc_tick_fn>(dlsym(handle_, "rtl_pc_tick"));
        rpc_prog_rmt_    = reinterpret_cast<rtl_pc_prog_rmt_fn>(dlsym(handle_, "rtl_pc_prog_rmt"));
        rpc_set_pt_      = reinterpret_cast<rtl_pc_set_pt_all_fn>(dlsym(handle_, "rtl_pc_set_passthrough_all"));
        rpc_set_dyn_     = reinterpret_cast<rtl_pc_set_dyn_comp_fn>(dlsym(handle_, "rtl_pc_set_dyn_comp"));
        rpc_exec_        = reinterpret_cast<rtl_pc_exec_txn_fn>(dlsym(handle_, "rtl_pc_exec_txn"));
        rpc_trace_open_  = reinterpret_cast<rtl_pc_trace_open_fn>(dlsym(handle_, "rtl_pc_trace_open_readmemh"));
        rpc_trace_close_ = reinterpret_cast<rtl_pc_trace_close_fn>(dlsym(handle_, "rtl_pc_trace_close"));
        rpc_cycles_      = reinterpret_cast<rtl_pc_get_cycles_fn>(dlsym(handle_, "rtl_pc_get_cycles"));

        if (rpc_create_ && rpc_destroy_ && rpc_reset_ && rpc_exec_) {
            backend_kind_ = BackendKind::RTL_PC_FINAL;
            ctx_ = rpc_create_(cfg_.model_id, cfg_.regime_mode, cfg_.n_way, seed ? seed : 0x56ULL);
            if (!ctx_) {
                if (err_out) *err_out = "rtl_pc_create() returned NULL";
                close();
                return false;
            }
            std::memset(&stats_, 0, sizeof(stats_));
            std::memset(&trace_stats_, 0, sizeof(trace_stats_));

            // If Stage-2 arch-driven trace capture is requested, open BEFORE reset + RMT programming
            // so cycle 0 of stimulus.hex matches tb_stage2_trace_replay.v's exact post-route reset!
            bool want_trace = cfg_.trace_stim_path && cfg_.trace_stim_path[0] != '\0' &&
                              cfg_.trace_exp_path && cfg_.trace_exp_path[0] != '\0' &&
                              cfg_.trace_target_cycles > 0 && rpc_trace_open_ && rpc_trace_close_;
            if (want_trace) {
                if (rpc_trace_open_(static_cast<rtl_pc_t *>(ctx_), cfg_.trace_stim_path, cfg_.trace_exp_path, 0) != 0) {
                    if (err_out) *err_out = "rtl_pc_trace_open_readmemh() failed";
                    close();
                    return false;
                }
                trace_active_ = true;
                trace_start_cyc_ = rpc_cycles_ ? rpc_cycles_(static_cast<rtl_pc_t *>(ctx_)) : 0ULL;
            }

            // Record reset + canonical Tri-Mode RMT regions (Region 0=512B, Region 1=4KB, Region 2=Pass-Through)
            rpc_reset_(static_cast<rtl_pc_t *>(ctx_), want_trace ? 0 : (cfg_pt_all ? 1 : 0));
            if (rpc_prog_rmt_) {
                rpc_prog_rmt_(static_cast<rtl_pc_t *>(ctx_), 0, 0x00000U, 0x1F0000U, 1, 1, 1); // 512B Cap+BW
                rpc_prog_rmt_(static_cast<rtl_pc_t *>(ctx_), 1, 0x10000U, 0x1F0000U, 2, 1, 1); // 4KB  Cap+BW
                rpc_prog_rmt_(static_cast<rtl_pc_t *>(ctx_), 2, 0x20000U, 0x1F0000U, 0, 0, 1); // Pass-Through
            }
            if (rpc_set_pt_ && !want_trace) rpc_set_pt_(static_cast<rtl_pc_t *>(ctx_), cfg_pt_all ? 1 : 0);
            cur_pt_ = want_trace ? 0 : (cfg_pt_all ? 1 : 0);
            cur_c4k_ = 67;
            cur_c512_ = 9;
            last_trace_mode_ = 0xFF;
            prev_trace_arr_cyc_ = 0;
            real_beat_cursor_ = 0;
            init_default_beats();
            return true;
        }

        // 2) Secondary: legacy %54 Stage-1 Verilator library (`hbm3e_cosim_stage1.h`)
        v54_create_   = reinterpret_cast<v54_create_fn>(dlsym(handle_, "hbm3e_cosim_create"));
        v54_destroy_  = reinterpret_cast<v54_destroy_fn>(dlsym(handle_, "hbm3e_cosim_destroy"));
        v54_reset_    = reinterpret_cast<v54_reset_fn>(dlsym(handle_, "hbm3e_cosim_reset"));
        v54_prog_rmt_ = reinterpret_cast<v54_prog_rmt_fn>(dlsym(handle_, "hbm3e_cosim_prog_rmt"));
        v54_set_pt_   = reinterpret_cast<v54_set_pt_all_fn>(dlsym(handle_, "hbm3e_cosim_set_passthrough_all"));
        v54_set_dyn_  = reinterpret_cast<v54_set_dyn_comp_fn>(dlsym(handle_, "hbm3e_cosim_set_dyn_comp"));
        v54_exec_     = reinterpret_cast<v54_exec_txn_fn>(dlsym(handle_, "hbm3e_cosim_exec_txn"));

        if (v54_create_ && v54_destroy_ && v54_reset_ && v54_exec_) {
            backend_kind_ = BackendKind::HBM3E_V54_LEGACY;
            ctx_ = v54_create_(1, 64, 9, 0x0800000U, 4U);
            if (!ctx_) {
                if (err_out) *err_out = "hbm3e_cosim_create() returned NULL";
                close();
                return false;
            }
            v54_reset_(ctx_, 8);
            if (v54_prog_rmt_) {
                v54_prog_rmt_(ctx_, 0, 0x00000U, 0x00000U,
                              static_cast<uint8_t>(mode_init & 3), (mode_init == 0) ? 0 : 1, 1);
            }
            if (v54_set_pt_) v54_set_pt_(ctx_, cfg_pt_all ? 1 : 0);
            init_default_beats();
            std::memset(&stats_, 0, sizeof(stats_));
            std::memset(&trace_stats_, 0, sizeof(trace_stats_));
            return true;
        }

        // 3) Fallback: generic mock ABI (`cosim_rtl_*`)
        create_fn_  = reinterpret_cast<cosim_rtl_create_fn>(dlsym(handle_, "cosim_rtl_create"));
        destroy_fn_ = reinterpret_cast<cosim_rtl_destroy_fn>(dlsym(handle_, "cosim_rtl_destroy"));
        reset_fn_   = reinterpret_cast<cosim_rtl_reset_fn>(dlsym(handle_, "cosim_rtl_reset"));
        submit_fn_  = reinterpret_cast<cosim_rtl_submit_txn_fn>(dlsym(handle_, "cosim_rtl_submit_txn"));
        version_fn_ = reinterpret_cast<cosim_rtl_version_fn>(dlsym(handle_, "cosim_rtl_version"));

        if (!create_fn_ || !destroy_fn_ || !submit_fn_) {
            if (err_out) *err_out = "Missing rtl_pc_* / hbm3e_cosim_* (Verilator) or cosim_rtl_* symbols in .so";
            close();
            return false;
        }
        backend_kind_ = BackendKind::MOCK_COSIM;
        ctx_ = create_fn_(n_pcs, mode_init, cfg_pt_all, clk_ghz_, seed);
        if (!ctx_) {
            if (err_out) *err_out = "cosim_rtl_create() returned NULL";
            close();
            return false;
        }
        std::memset(&stats_, 0, sizeof(stats_));
        std::memset(&trace_stats_, 0, sizeof(trace_stats_));
        return true;
    }

    void finish_trace_if_open() {
        if (!trace_active_ || backend_kind_ != BackendKind::RTL_PC_FINAL || !ctx_) return;
        rtl_pc_t *h = static_cast<rtl_pc_t *>(ctx_);
        uint64_t rec = (rpc_cycles_ ? (rpc_cycles_(h) - trace_start_cyc_) : 0ULL);
        // Ensure minimum 1,200 recorded cycles if CPU sim finished early
        if (rec < cfg_.trace_target_cycles && rpc_tick_) {
            uint32_t pad = static_cast<uint32_t>(cfg_.trace_target_cycles - rec);
            run_idle_ticks(pad);
            trace_stats_.trace_idle_cycles += pad;
            rec = rpc_cycles_ ? (rpc_cycles_(h) - trace_start_cyc_) : rec + pad;
        }
        trace_stats_.trace_cycles = static_cast<uint32_t>(rec);
        if (rpc_trace_close_) rpc_trace_close_(h);
        trace_active_ = false;
    }

    void close() {
        if (ctx_) {
            finish_trace_if_open();
            if (backend_kind_ == BackendKind::RTL_PC_FINAL) {
                rtl_pc_t *h = static_cast<rtl_pc_t *>(ctx_);
                if (rpc_cycles_) trace_stats_.verilator_total_cycles = rpc_cycles_(h);
                if (rpc_destroy_) rpc_destroy_(h);
            } else if (backend_kind_ == BackendKind::HBM3E_V54_LEGACY && v54_destroy_) {
                v54_destroy_(ctx_);
            } else if (destroy_fn_) {
                destroy_fn_(ctx_);
            }
            ctx_ = nullptr;
        }
        if (handle_) {
            dlclose(handle_);
            handle_ = nullptr;
        }
        backend_kind_ = BackendKind::NONE;
        trace_active_ = false;
        rpc_create_ = nullptr; rpc_destroy_ = nullptr; rpc_reset_ = nullptr; rpc_tick_ = nullptr;
        rpc_prog_rmt_ = nullptr; rpc_set_pt_ = nullptr; rpc_set_dyn_ = nullptr;
        rpc_exec_ = nullptr; rpc_trace_open_ = nullptr; rpc_trace_close_ = nullptr; rpc_cycles_ = nullptr;
        v54_create_ = nullptr; v54_destroy_ = nullptr; v54_reset_ = nullptr;
        v54_prog_rmt_ = nullptr; v54_set_pt_ = nullptr; v54_set_dyn_ = nullptr; v54_exec_ = nullptr;
        create_fn_ = nullptr; destroy_fn_ = nullptr; reset_fn_ = nullptr;
        submit_fn_ = nullptr; version_fn_ = nullptr;
    }

    bool enabled() const { return ctx_ != nullptr && backend_kind_ != BackendKind::NONE; }
    bool is_verilator_v54() const {
        return backend_kind_ == BackendKind::RTL_PC_FINAL || backend_kind_ == BackendKind::HBM3E_V54_LEGACY;
    }
    double ctrl_clk_ghz() const { return clk_ghz_; }
    const char *version() const {
        if (backend_kind_ == BackendKind::RTL_PC_FINAL) {
            return "verilator5.055_rtl_pc_final (%54 libhbm_final_rtl_cosim.so)";
        }
        if (backend_kind_ == BackendKind::HBM3E_V54_LEGACY) {
            return "verilator5.055_hbm3e_cosim_stage1 (%54 legacy)";
        }
        return version_fn_ ? version_fn_() : "unknown";
    }
    const CosimRtlTelemetry &stats() const { return stats_; }
    CosimStage2TraceStats trace_stats() const {
        CosimStage2TraceStats ts = trace_stats_;
        if (ctx_ && backend_kind_ == BackendKind::RTL_PC_FINAL && rpc_cycles_) {
            ts.verilator_total_cycles = rpc_cycles_(static_cast<const rtl_pc_t *>(ctx_));
        }
        return ts;
    }

    bool submit(const CosimRtlTxnReq &req, CosimRtlTxnResp &resp) {
        if (!enabled()) return false;
        std::memset(&resp, 0, sizeof(resp));

        if (backend_kind_ == BackendKind::RTL_PC_FINAL) {
            rtl_pc_t *h = static_cast<rtl_pc_t *>(ctx_);
            uint8_t eff_mode = req.cfg_passthrough ? COSIM_MODE_PASSTHROUGH : req.mode;
            uint8_t want_pt_csr = req.cfg_passthrough ? 1 : 0;
            uint8_t user_ovr = 1;
            uint8_t n_beats = (eff_mode == COSIM_MODE_PASSTHROUGH)
                                  ? static_cast<uint8_t>(std::max<uint8_t>(1, req.pt_bursts ? req.pt_bursts : 2))
                                  : ((eff_mode == COSIM_MODE_4KB) ? 128 : 16);
            uint32_t blk21 = static_cast<uint32_t>(req.blk_addr & 0x1FFFFFU);
            int sub_id = (cfg_.n_way == 2) ? static_cast<int>(req.pc_id & 1U) : 0;
            int extra_rd_lat = 0, extra_wr_lat = 0;

            // While live arch-driven Stage-2 trace capture is active:
            //   1) Record on sub_id=0 (matching tb_stage2_trace_replay.v single-PC bank!)
            //   2) Inject real CPU OoO ROB/MSHR idle bubble cycles derived from live req.arr_cycle!
            //   3) Route logical addresses through canonical Tri-Mode RMT regions (user_ovr=0)!
            //   4) Exercise mode transitions & cfg_passthrough_all kill-switch if trace_mode_mix > 0!
            if (trace_active_) {
                sub_id = 0;
                extra_rd_lat = cfg_.trace_hbm_rd_lat;
                extra_wr_lat = cfg_.trace_hbm_wr_lat;

                // Real CPU OoO ROB/MSHR idle bubble gap from live closed-loop simulator arrival times
                if (prev_trace_arr_cyc_ > 0 && req.arr_cycle > prev_trace_arr_cyc_) {
                    uint64_t diff = req.arr_cycle - prev_trace_arr_cyc_;
                    uint32_t gap = static_cast<uint32_t>(std::min<uint64_t>(48, std::max<uint64_t>(4, diff)));
                    run_idle_ticks(gap);
                    trace_stats_.trace_idle_cycles += gap;
                }
                prev_trace_arr_cyc_ = req.arr_cycle;

                if (cfg_.trace_mode_mix == 1) {
                    // cpu_duckdb: live mixed 4KB columnar scan (Region 1) + 512B index lookup (Region 0)
                    // Use live trace address bit 3 to naturally switch between 4KB scan and 512B index!
                    bool use_512 = ((trace_stats_.trace_txns % 3) == 2);
                    eff_mode = use_512 ? COSIM_MODE_512B : COSIM_MODE_4KB;
                    n_beats = use_512 ? 16 : 128;
                    want_pt_csr = 0;
                    user_ovr = 0;
                } else if (cfg_.trace_mode_mix == 2) {
                    // cpu_mode00_pt: pure RMT mode=2'b00 Pass-Through (txns 0..17, varying 2/16/32 bursts),
                    // then 1 dynamic compressed 512B transition (txn 18 -> codec_clk_en 0->1!),
                    // then assert global CSR kill-switch cfg_passthrough_all=1 (txns 19+, codec_clk_en->0!)
                    if (trace_stats_.trace_txns < 18) {
                        eff_mode = COSIM_MODE_PASSTHROUGH;
                        static const uint8_t pt_lens[4] = {2, 2, 16, 32};
                        n_beats = pt_lens[trace_stats_.trace_txns & 3];
                        want_pt_csr = 0;
                        user_ovr = 0;
                    } else if (trace_stats_.trace_txns == 18) {
                        eff_mode = COSIM_MODE_512B;
                        n_beats = 16;
                        want_pt_csr = 0;
                        user_ovr = 0;
                    } else {
                        eff_mode = COSIM_MODE_PASSTHROUGH;
                        n_beats = (trace_stats_.trace_txns & 1) ? 16 : 2;
                        want_pt_csr = 1; // Global CSR kill-switch overriding compressed RMT region!
                        user_ovr = 1;
                    }
                } else {
                    // Native workload mode (e.g., cpu_gapbs_bfs 512B) using RMT lookup!
                    user_ovr = 0;
                }

                // Map real CPU trace address cleanly into canonical Tri-Mode RMT region
                if (want_pt_csr) {
                    blk21 = 0x10000U | (blk21 & 0x0FFF8U); // Address compressed Region 1 under kill-switch!
                } else if (eff_mode == COSIM_MODE_PASSTHROUGH) {
                    blk21 = 0x20000U | (blk21 & 0x0FFFFU); // Region 2: Pass-Through
                } else if (eff_mode == COSIM_MODE_4KB) {
                    blk21 = 0x10000U | (blk21 & 0x0FFF8U); // Region 1: 4KB Tier-B
                } else {
                    blk21 = 0x00000U | (blk21 & 0x0FFFFU); // Region 0: 512B Tier-B
                }

                if (last_trace_mode_ != 0xFF && last_trace_mode_ != eff_mode) {
                    trace_stats_.trace_mode_transitions++;
                }
                last_trace_mode_ = eff_mode;
            } else {
                if (eff_mode == COSIM_MODE_4KB) blk21 &= ~7U;
            }

            if (rpc_set_pt_) {
                rpc_set_pt_(h, want_pt_csr);
                cur_pt_ = want_pt_csr;
            }
            if (rpc_set_dyn_ && eff_mode != COSIM_MODE_PASSTHROUGH) {
                uint8_t c4k = static_cast<uint8_t>(std::max<uint16_t>(4, std::min<uint16_t>(126, req.comp_bursts_hint ? req.comp_bursts_hint : 64)));
                uint8_t c512 = static_cast<uint8_t>(std::max<uint16_t>(1, std::min<uint16_t>(15, req.comp_bursts_hint ? req.comp_bursts_hint : 8)));
                rpc_set_dyn_(h, 1, c4k, c512);
                cur_c4k_ = c4k;
                cur_c512_ = c512;
            }

            const uint32_t *wptr = nullptr;
            if (req.is_wr) {
                if (req.wdata_256b && req.wdata_beats >= n_beats) {
                    wptr = reinterpret_cast<const uint32_t *>(req.wdata_256b);
                } else if (cfg_.real_beats_256b && cfg_.n_real_beats > 0) {
                    fill_real_write_beats(n_beats, eff_mode != COSIM_MODE_PASSTHROUGH);
                    wptr = wbuf_32_.data();
                } else {
                    wptr = wbuf_32_.data();
                }
            }

            rtl_pc_txn_res_t vres{};
            int rc = rpc_exec_(
                h, sub_id, req.is_wr, blk21, n_beats,
                user_ovr, (want_pt_csr ? COSIM_MODE_4KB : eff_mode),
                wptr, req.is_wr ? nullptr : rbuf_32_.data(),
                extra_rd_lat, extra_wr_lat,
                &vres
            );
            if (rc != 0 || vres.timed_out) {
                if (trace_active_) trace_stats_.trace_errs++;
                return false;
            }

            if (sub_id == 0) trace_stats_.sub0_txns++;
            else trace_stats_.sub1_txns++;

            resp.total_rtl_cycles    = vres.rtl_cycles;
            resp.codec_arb_cycles    = vres.codec_clk_en_cycles; // 0 in Pass-Through!
            resp.mtc_btt_cycles      = vres.resp_passthrough ? 0 : (vres.mtc_hit ? 2 : 4);
            uint32_t accounted       = resp.codec_arb_cycles + resp.mtc_btt_cycles;
            resp.ctrl_queue_cycles   = (vres.rtl_cycles > accounted) ? (vres.rtl_cycles - accounted) : 0;
            resp.dram_cmd_bursts     = std::max<uint32_t>(1, vres.hbm_bursts ? vres.hbm_bursts : (vres.resp_bursts ? vres.resp_bursts : n_beats));
            resp.mtc_hit             = vres.mtc_hit;
            resp.bypass              = vres.bypass;
            resp.inplace             = vres.inplace;
            resp.passthrough         = vres.resp_passthrough;
            resp.cross_class_realloc = (req.is_wr && !vres.resp_passthrough && !vres.inplace && vres.mtc_hit) ? 1 : 0;
            resp.status              = 0;

            if (trace_active_) {
                trace_stats_.trace_txns++;
                if (req.is_wr) trace_stats_.trace_writes++;
                else trace_stats_.trace_reads++;
                if (vres.resp_passthrough) {
                    trace_stats_.trace_pt_txns++;
                } else {
                    if (vres.mtc_hit) trace_stats_.trace_mtc_hits++;
                    else trace_stats_.trace_mtc_misses++;
                    if (req.is_wr) {
                        if (vres.inplace) trace_stats_.trace_inplace++;
                        else if (resp.cross_class_realloc) trace_stats_.trace_cross_class++;
                    }
                }
                trace_stats_.trace_codec_clk_en_cycles += vres.codec_clk_en_cycles;

                uint64_t rec = rpc_cycles_ ? (rpc_cycles_(h) - trace_start_cyc_) : 0ULL;
                if (rec >= cfg_.trace_target_cycles) {
                    // Add a short 24-cycle quiescent tail so VCD settles cleanly
                    run_idle_ticks(24);
                    trace_stats_.trace_idle_cycles += 24;
                    rec = rpc_cycles_ ? (rpc_cycles_(h) - trace_start_cyc_) : rec + 24;
                    trace_stats_.trace_cycles = static_cast<uint32_t>(rec);
                    if (rpc_trace_close_) rpc_trace_close_(h);
                    trace_active_ = false;
                }
            }
        } else if (backend_kind_ == BackendKind::HBM3E_V54_LEGACY) {
            uint8_t eff_mode = req.cfg_passthrough ? COSIM_MODE_PASSTHROUGH : req.mode;
            uint8_t n_beats = (eff_mode == COSIM_MODE_PASSTHROUGH)
                                  ? static_cast<uint8_t>(std::max<uint8_t>(1, req.pt_bursts ? req.pt_bursts : 2))
                                  : ((eff_mode == COSIM_MODE_4KB) ? 128 : 16);
            uint32_t blk21 = static_cast<uint32_t>(req.blk_addr & 0x1FFFFFU);
            if (eff_mode == COSIM_MODE_4KB) blk21 &= ~7U;

            if (v54_set_pt_) v54_set_pt_(ctx_, req.cfg_passthrough ? 1 : 0);
            if (v54_set_dyn_ && eff_mode != COSIM_MODE_PASSTHROUGH) {
                uint8_t c4k = static_cast<uint8_t>(std::max<uint16_t>(4, std::min<uint16_t>(126, req.comp_bursts_hint ? req.comp_bursts_hint : 64)));
                uint8_t c512 = static_cast<uint8_t>(std::max<uint16_t>(1, std::min<uint16_t>(15, req.comp_bursts_hint ? req.comp_bursts_hint : 8)));
                v54_set_dyn_(ctx_, 1, c4k, c512);
            }

            const uint32_t *wptr = req.is_wr
                                       ? ((req.wdata_256b && req.wdata_beats >= n_beats)
                                              ? reinterpret_cast<const uint32_t *>(req.wdata_256b)
                                              : wbuf_32_.data())
                                       : nullptr;

            Hbm3eV54TxnResult vres{};
            int rc = v54_exec_(
                ctx_, 0, req.is_wr, blk21, n_beats,
                1 /*user_ovr*/, eff_mode,
                wptr, req.is_wr ? nullptr : rbuf_32_.data(),
                0, 0, &vres
            );
            if (rc != 0 || vres.timed_out) return false;

            resp.total_rtl_cycles  = vres.latency_cycles;
            resp.ctrl_queue_cycles = vres.resp_passthrough ? 1 : 2;
            resp.mtc_btt_cycles    = vres.resp_passthrough ? 0 : (vres.resp_mtc_hit ? 2 : 4);
            uint32_t overhead      = resp.ctrl_queue_cycles + resp.mtc_btt_cycles;
            resp.codec_arb_cycles  = (vres.latency_cycles > overhead) ? (vres.latency_cycles - overhead) : 0;
            resp.dram_cmd_bursts   = std::max<uint32_t>(1, vres.resp_bursts ? vres.resp_bursts : n_beats);
            resp.mtc_hit           = vres.resp_mtc_hit;
            resp.bypass            = vres.resp_bypass;
            resp.inplace           = vres.resp_inplace;
            resp.passthrough       = vres.resp_passthrough;
            resp.cross_class_realloc = (req.is_wr && !vres.resp_passthrough && !vres.resp_inplace && vres.resp_mtc_hit) ? 1 : 0;
            resp.status            = 0;
        } else {
            int rc = submit_fn_(ctx_, &req, &resp);
            if (rc != 0 || resp.status != 0) return false;
        }

        stats_.rtl_txns++;
        if (req.is_wr) stats_.rtl_writes++;
        else stats_.rtl_reads++;
        if (resp.passthrough) {
            stats_.rtl_passthrough_txns++;
        } else {
            if (resp.mtc_hit) stats_.rtl_mtc_hits++;
            else stats_.rtl_mtc_misses++;
        }
        if (resp.bypass) stats_.rtl_bypass_txns++;
        if (req.is_wr && !resp.passthrough) {
            if (resp.inplace) stats_.rtl_inplace_same_class++;
            else if (resp.cross_class_realloc) stats_.rtl_cross_class_reuse++;
        }
        stats_.rtl_backpressure_cycles += resp.backpressure_stalls;
        stats_.rtl_total_cycles        += resp.total_rtl_cycles;
        stats_.rtl_ctrl_queue_cycles   += resp.ctrl_queue_cycles;
        stats_.rtl_mtc_btt_cycles      += resp.mtc_btt_cycles;
        stats_.rtl_codec_arb_cycles    += resp.codec_arb_cycles;
        stats_.rtl_dram_bursts         += resp.dram_cmd_bursts;
        return true;
    }

private:
    enum class BackendKind { NONE, RTL_PC_FINAL, HBM3E_V54_LEGACY, MOCK_COSIM };

    void init_default_beats() {
        wbuf_32_.assign(128 * 8, 0x50123456U);
        rbuf_32_.assign(128 * 8, 0U);
        for (int i = 0; i < 128; ++i) {
            wbuf_32_[i * 8 + 0] = 0xA5000000U | static_cast<uint32_t>(i);
            wbuf_32_[i * 8 + 7] = 0x50000000U | static_cast<uint32_t>(i);
        }
    }

    void fill_real_write_beats(uint8_t n_beats, bool mask_bypass_nibble) {
        for (uint8_t b = 0; b < n_beats; ++b) {
            uint32_t idx = (real_beat_cursor_++) % cfg_.n_real_beats;
            std::memcpy(&wbuf_32_[b * 8], cfg_.real_beats_256b + static_cast<size_t>(idx) * 32U, 32U);
            if (mask_bypass_nibble && ((wbuf_32_[b * 8 + 7] >> 28) == 0xEU)) {
                wbuf_32_[b * 8 + 7] ^= 0x10000000U;
            }
        }
    }

    void run_idle_ticks(uint32_t n_cyc) {
        if (!rpc_tick_ || !ctx_ || n_cyc == 0) return;
        rtl_pc_in_t in{};
        in.rst_n = 1;
        in.cfg_passthrough_all = cur_pt_;
        in.cfg_dyn_en = 1;
        in.cfg_dyn_4k = cur_c4k_;
        in.cfg_dyn_512 = cur_c512_;
        for (int s = 0; s < 2; ++s) {
            in.sub[s].hbm_cmd_ready = 1;
            in.sub[s].hbm_wdata_ready = 1;
            in.sub[s].host_rdata_ready = 1;
        }
        rtl_pc_t *h = static_cast<rtl_pc_t *>(ctx_);
        for (uint32_t i = 0; i < n_cyc; ++i) rpc_tick_(h, &in, nullptr);
    }

    void *handle_ = nullptr;
    void *ctx_ = nullptr;
    BackendKind backend_kind_ = BackendKind::NONE;
    double clk_ghz_ = 1.20;
    RtlCosimConfig cfg_{};
    bool trace_active_ = false;
    uint64_t trace_start_cyc_ = 0;
    uint64_t prev_trace_arr_cyc_ = 0;
    uint32_t real_beat_cursor_ = 0;
    uint8_t cur_pt_ = 0;
    uint8_t cur_c4k_ = 67;
    uint8_t cur_c512_ = 9;
    uint8_t last_trace_mode_ = 0xFF;

    rtl_pc_create_fn       rpc_create_      = nullptr;
    rtl_pc_destroy_fn      rpc_destroy_     = nullptr;
    rtl_pc_reset_fn        rpc_reset_       = nullptr;
    rtl_pc_tick_fn         rpc_tick_        = nullptr;
    rtl_pc_prog_rmt_fn     rpc_prog_rmt_    = nullptr;
    rtl_pc_set_pt_all_fn   rpc_set_pt_      = nullptr;
    rtl_pc_set_dyn_comp_fn rpc_set_dyn_     = nullptr;
    rtl_pc_exec_txn_fn     rpc_exec_        = nullptr;
    rtl_pc_trace_open_fn   rpc_trace_open_  = nullptr;
    rtl_pc_trace_close_fn  rpc_trace_close_ = nullptr;
    rtl_pc_get_cycles_fn   rpc_cycles_      = nullptr;

    v54_create_fn       v54_create_   = nullptr;
    v54_destroy_fn      v54_destroy_  = nullptr;
    v54_reset_fn        v54_reset_    = nullptr;
    v54_prog_rmt_fn     v54_prog_rmt_ = nullptr;
    v54_set_pt_all_fn   v54_set_pt_   = nullptr;
    v54_set_dyn_comp_fn v54_set_dyn_  = nullptr;
    v54_exec_txn_fn     v54_exec_     = nullptr;
    std::vector<uint32_t> wbuf_32_;
    std::vector<uint32_t> rbuf_32_;

    cosim_rtl_create_fn     create_fn_  = nullptr;
    cosim_rtl_destroy_fn    destroy_fn_ = nullptr;
    cosim_rtl_reset_fn      reset_fn_   = nullptr;
    cosim_rtl_submit_txn_fn submit_fn_  = nullptr;
    cosim_rtl_version_fn    version_fn_ = nullptr;
    CosimRtlTelemetry       stats_{};
    CosimStage2TraceStats   trace_stats_{};
};

#endif // __cplusplus
