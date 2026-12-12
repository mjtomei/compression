#ifndef HBM3E_COSIM_STAGE1_H
#define HBM3E_COSIM_STAGE1_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Stage-1 Closed-Loop Co-Simulation C API (`libhbm3e_cosim_stage1.so`)
//
// Links 100% FINAL signed-off RTL via Verilator 5.055:
//   - %50: K=32 (4KB) / K=16 (512B) hardware zsmalloc `pc_hbm3e_ctrl_cap_bw`
//   - %49: Sync-reset BUG-02-fixed `pc_codec_lane_arbiter`
//   - %50: Hardened `pc_hbm3e_nway_glue_n2` (active when n_way == 2)
//   - %53: Compiled `sram_mtc_9kb_6t` (BUG-07 addr[7:2] fixed),
//          `sram_beatbuf_8kb_6t`, and `blk_avfs_canary_500`
// =============================================================================

typedef struct hbm3e_cosim_ctx hbm3e_cosim_t;

// Per-sub-controller pin-level inputs for ONE clock cycle
typedef struct {
    // Host AXI4 256-bit Request & Data
    uint8_t  host_req_valid;
    uint8_t  host_req_wr;
    uint32_t host_req_blk_addr;     // 21-bit logical 512B block addr
    uint8_t  host_req_user_ovr;
    uint8_t  host_req_user_mode;    // 0=PT, 1=512B, 2=4KB
    uint8_t  host_req_pt_bursts;    // 1..128 (32B..4KB)
    uint8_t  host_wdata_valid;
    uint32_t host_wdata[8];         // 256-bit beat (little-endian 8x32b)
    uint8_t  host_rdata_ready;
    // HBM3E PHY 256-bit BL8 Backpressure & Read Return (driven by Ramulator 2.0 / Accel-Sim!)
    uint8_t  hbm_cmd_ready;
    uint8_t  hbm_wdata_ready;
    uint8_t  hbm_rdata_valid;
    uint32_t hbm_rdata[8];          // 256-bit HBM read beat
} hbm3e_sub_in_t;

// Per-sub-controller pin-level outputs sampled AFTER posedge clk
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
    // HBM3E PHY Commands & Write Beats (consumed by Ramulator 2.0 / Accel-Sim!)
    uint8_t  hbm_cmd_valid;
    uint8_t  hbm_cmd_wr;
    uint32_t hbm_cmd_addr;          // 25-bit 32B burst address
    uint8_t  hbm_cmd_bursts;
    uint8_t  hbm_wdata_valid;
    uint8_t  hbm_wdata_last;
    uint32_t hbm_wdata[8];
    uint8_t  hbm_rdata_ready;
    // Power / Activity / Telemetry Signals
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
} hbm3e_sub_out_t;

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
    uint8_t  cfg_dyn_en;            // 1 = override arbiter burst count per-block from real GPU .npz CDF!
    uint8_t  cfg_dyn_4k;
    uint8_t  cfg_dyn_512;
    hbm3e_sub_in_t sub[2];          // Regime 1 uses sub[0]; GPU Regime 2 uses sub[0..1]
} hbm3e_pin_in_t;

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
    hbm3e_sub_out_t sub[2];
} hbm3e_pin_out_t;

typedef struct {
    uint32_t latency_cycles;        // Exact hardware cycle count from req handshake to host_resp_valid!
    uint32_t hbm_cmd_count;         // Total HBM commands issued (BTT miss/evict + data burst)
    uint32_t hbm_bursts_xfer;       // Total 32B HBM bursts transferred
    uint8_t  resp_mode;
    uint8_t  resp_passthrough;
    uint8_t  resp_mtc_hit;
    uint8_t  resp_bypass;
    uint8_t  resp_inplace;
    uint8_t  resp_bursts;
    uint8_t  timed_out;
} hbm3e_txn_result_t;

// Create/Destroy/Reset
hbm3e_cosim_t* hbm3e_cosim_create(int n_way, int comp_4k, int comp_512, uint32_t btt_base, uint16_t slab_base);
void           hbm3e_cosim_destroy(hbm3e_cosim_t* ctx);
void           hbm3e_cosim_reset(hbm3e_cosim_t* ctx, int reset_cycles);

// CSR helpers
void           hbm3e_cosim_prog_rmt(hbm3e_cosim_t* ctx, uint8_t idx, uint32_t base, uint32_t mask,
                                    uint8_t mode, uint8_t tier_b, uint8_t valid);
void           hbm3e_cosim_set_passthrough_all(hbm3e_cosim_t* ctx, uint8_t en);
void           hbm3e_cosim_set_dyn_comp(hbm3e_cosim_t* ctx, uint8_t en, uint8_t comp_4k, uint8_t comp_512);

// Exact cycle-by-cycle pin-level step (for Ramulator 2.0 / Accel-Sim closed-loop coupling!)
void           hbm3e_cosim_step(hbm3e_cosim_t* ctx, const hbm3e_pin_in_t* in, hbm3e_pin_out_t* out);

// Convenience blocking single-transaction execution using built-in HBM backing store
// (optional hbm_rd_stall_pct & hbm_wr_stall_pct emulate JEDEC DRAM bank-conflict stalls!)
int            hbm3e_cosim_exec_txn(hbm3e_cosim_t* ctx, int sub_id, uint8_t wr, uint32_t blk_addr,
                                    uint8_t n_beats, uint8_t user_ovr, uint8_t user_mode,
                                    const uint32_t* wdata_8w_per_beat, uint32_t* rdata_8w_per_beat,
                                    int hbm_extra_rd_lat_cyc, int hbm_extra_wr_lat_cyc,
                                    hbm3e_txn_result_t* res);

// Built-in Stage-2 Pin-Level Event-Trace Recorder (writes exact schema for %55 SDF-GLS & %57 VCD power!)
int            hbm3e_cosim_trace_open(hbm3e_cosim_t* ctx, const char* path, const char* workload_name,
                                      const char* design_id, int sub_id_to_record);
void           hbm3e_cosim_trace_close(hbm3e_cosim_t* ctx);
uint64_t       hbm3e_cosim_get_cycles(const hbm3e_cosim_t* ctx);

#ifdef __cplusplus
}
#endif

#endif // HBM3E_COSIM_STAGE1_H
