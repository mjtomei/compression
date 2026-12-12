#ifndef COSIM_STAGE1_ABI_H
#define COSIM_STAGE1_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Final Stage-1 Closed-Loop Verilator C ABI (`libhbm_final_rtl_cosim.so`)
//
// Coordinated between %54 (test), %39 (arch-sim-lead), %42 (Accel-Sim),
// %56 (cpu_cxl_fullsys_sim / hbm3e_cycle_sim), and %55 (FINAL SDF-GLS).
//
// Links 100% FINAL signed-off RTL:
//   - %50: K=32 (4KB) / K=16 (512B) hardware zsmalloc `pc_hbm3e_ctrl_cap_bw.v`
//   - %49: Sync-reset BUG-02-fixed `pc_codec_lane_arbiter`
//   - %50: Hardened `pc_hbm3e_nway_glue_n2` (active when regime_mode==2 / n_way==2)
//   - %53: Canonical BUG-07-fixed `sram_mtc_9kb_6t.v`, `sram_beatbuf_8kb_6t.v`,
//          and nominal-bounded `blk_avfs_canary_500.v`
//
// Model IDs (`model_id`):
//   0 = #1 U0_K2_1L    (comp_4k=67, comp_512=9)
//   1 = #5a D1_K2_2L   (comp_4k=63, comp_512=8)
//   2 = #5c D2_1L_HFV3 (comp_4k=57, comp_512=8)
//   3 = #6a D3_1L_d162 (comp_4k=50, comp_512=7)
//   4 = #7  D5_1L_d384 (comp_4k=47, comp_512=7)
//
// Regime Modes (`regime_mode`):
//   1 = Regime 1 (32x1 CPU / HBM4 Base Die, sub0 active)
//   2 = GPU Regime 2 (32x2 w/ %50 hardened `pc_hbm3e_nway_glue_n2`, sub0+sub1)
// =============================================================================

typedef struct rtl_pc_handle rtl_pc_t;

typedef struct {
    uint8_t  host_req_valid;
    uint8_t  host_req_wr;
    uint32_t host_req_blk_addr;     // 21-bit logical 512B block address
    uint8_t  host_req_user_ovr;
    uint8_t  host_req_user_mode;    // 0=PT, 1=512B, 2=4KB
    uint8_t  host_req_pt_bursts;    // 1..128 (32B..4KB)
    uint8_t  host_wdata_valid;
    uint32_t host_wdata[8];         // 256-bit write beat (little-endian 8x32b)
    uint8_t  host_rdata_ready;
    // HBM3E PHY 256-bit BL8 pins (driven by Accel-Sim / Ramulator 2.0)
    uint8_t  hbm_cmd_ready;
    uint8_t  hbm_wdata_ready;
    uint8_t  hbm_rdata_valid;
    uint32_t hbm_rdata[8];          // 256-bit read beat from HBM
} rtl_sub_in_t;

typedef struct {
    uint8_t  host_req_ready;
    uint8_t  host_wdata_ready;
    uint8_t  host_rdata_valid;
    uint8_t  host_rdata_last;
    uint32_t host_rdata[8];
    uint8_t  host_resp_valid;
    uint8_t  host_resp_wr;
    uint8_t  host_resp_mode;
    uint8_t  host_resp_mode4k;
    uint8_t  host_resp_passthrough;
    uint8_t  host_resp_tier_b;
    uint8_t  host_resp_mtc_hit;
    uint8_t  host_resp_bypass;
    uint8_t  host_resp_inplace;
    uint8_t  host_resp_bursts;
    // HBM3E PHY Command & Write Beat outputs
    uint8_t  hbm_cmd_valid;
    uint8_t  hbm_cmd_wr;
    uint32_t hbm_cmd_addr;          // 25-bit 32B burst address
    uint8_t  hbm_cmd_bursts;
    uint8_t  hbm_wdata_valid;
    uint8_t  hbm_wdata_last;
    uint32_t hbm_wdata[8];
    uint8_t  hbm_rdata_ready;
    // Activity / Power / Telemetry pins
    uint8_t  codec_clk_en;
    uint8_t  avfs_alert;
    uint8_t  compact_req;
    uint16_t compact_slab_id;
    uint16_t stat_active_slab;
    uint16_t stat_active_offset;
    uint16_t stat_dead_bursts;
    uint16_t stat_mtc_hits;
    uint16_t stat_mtc_misses;
    uint16_t stat_pt_ops;
    uint8_t  mtc_sram_ce;
    uint8_t  buf_sram_ce;
} rtl_sub_out_t;

typedef struct {
    uint8_t  rst_n;
    uint8_t  csr_we;
    uint8_t  csr_idx;
    uint32_t csr_base;
    uint32_t csr_mask;
    uint8_t  csr_mode;
    uint8_t  csr_tier_b;
    uint8_t  csr_valid;
    uint8_t  cfg_passthrough_all;
    uint8_t  cfg_dyn_en;            // 1 = per-block dynamic comp bursts from GPU .npz CDF
    uint8_t  cfg_dyn_4k;
    uint8_t  cfg_dyn_512;
    rtl_sub_in_t sub[2];            // Regime 1 uses sub[0]; GPU Regime 2 uses sub[0..1]
} rtl_pc_in_t;

typedef struct {
    uint64_t cycle;
    uint8_t  avfs_alert_any;
    uint8_t  compact_req_any;
    uint8_t  codec_clk_en_any;
    uint8_t  glue_routed_sub;
    uint8_t  glue_resp_valid;
    uint8_t  glue_resp_sub_id;
    uint8_t  glue_hbm_arb_valid;
    uint8_t  glue_hbm_arb_sub_id;
    uint8_t  glue_hbm_cmd_grant;
    rtl_sub_out_t sub[2];
} rtl_pc_out_t;

typedef struct {
    uint32_t rtl_cycles;            // Exact hardware cycles from req handshake to host_resp_valid
    uint32_t codec_clk_en_cycles;   // Exact cycles codec_clk_en==1 during this txn (0 in Pass-Through!)
    uint32_t hbm_cmds;              // HBM commands issued (BTT miss/dirty-evict + data burst)
    uint32_t hbm_bursts;            // Total 32B BL8 bursts transferred on HBM3E pins
    uint8_t  resp_mode;             // 0=PT, 1=512B, 2=4KB
    uint8_t  resp_passthrough;
    uint8_t  mtc_hit;
    uint8_t  bypass;
    uint8_t  inplace;               // 1 = hardware zsmalloc same-class in-place overwrite!
    uint8_t  resp_bursts;
    uint8_t  timed_out;
} rtl_pc_txn_res_t;

// -----------------------------------------------------------------------------
// Core C ABI requested by %39 (dlopen / ctypes / Accel-Sim / Ramulator 2.0)
// -----------------------------------------------------------------------------
rtl_pc_t* rtl_pc_create(int model_id, int regime_mode, int n_way, uint64_t seed);
void      rtl_pc_destroy(rtl_pc_t* h);
void      rtl_pc_reset(rtl_pc_t* h, uint8_t cfg_passthrough_all);
void      rtl_pc_tick(rtl_pc_t* h, const rtl_pc_in_t* in, rtl_pc_out_t* out);

// CSR & Dynamic Compression Control Helpers
void      rtl_pc_prog_rmt(rtl_pc_t* h, uint8_t idx, uint32_t base, uint32_t mask,
                          uint8_t mode, uint8_t tier_b, uint8_t valid);
void      rtl_pc_set_passthrough_all(rtl_pc_t* h, uint8_t en);
void      rtl_pc_set_dyn_comp(rtl_pc_t* h, uint8_t en, uint8_t comp_4k, uint8_t comp_512);

// Convenience Blocking Transaction Helper (steps Verilator clock until host_resp_valid!)
// Uses internal HBM backing store w/ optional extra DRAM latency (e.g., tRCD/tCL stalls).
int       rtl_pc_exec_txn(rtl_pc_t* h, int sub_id, uint8_t wr, uint32_t blk_addr,
                          uint8_t n_beats, uint8_t user_ovr, uint8_t user_mode,
                          const uint32_t* wdata_8w_per_beat, uint32_t* rdata_8w_per_beat,
                          int hbm_extra_rd_lat_cyc, int hbm_extra_wr_lat_cyc,
                          rtl_pc_txn_res_t* res);

// Built-in Stage-2 $readmemh Trace Recorder (writes stimulus.hex + golden_expected.hex!)
int       rtl_pc_trace_open_readmemh(rtl_pc_t* h, const char* stim_hex_path,
                                     const char* exp_hex_path, int sub_id_to_record);
void      rtl_pc_trace_close(rtl_pc_t* h);
uint64_t  rtl_pc_get_cycles(const rtl_pc_t* h);

#ifdef __cplusplus
}
#endif

#endif // COSIM_STAGE1_ABI_H
