// =============================================================================
// REV2_RTL_COSIM_ABI.h
//
// Locked C ABI for Stage-1 Verilator 5.055 Unified Rev-2 Controller Bridge
//   Library: /home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev2_rtl_cosim.so
//   DUT:     UNMODIFIED %50 pc_hbm3e_ctrl_rev2.v (512B-only Unified CPU+GPU,
//            N_MSHR=16 [or 8], Split HUM, N_VBQ=4, CWF, 2-bank 512b 32KB/PC DBC,
//            3-Wall [192,320] + GPU Idle-Tag PT, registered 256b I/O, ASAP7 ICGx*)
//   SRAMs:   ALL 18/18 canonical %53 BSIM4 SRAM/ROM/AVFS models (ZERO black boxes!),
//            instantiating 1x sram_mtc_16kb_6t + 2x sram_dbc_16kb_6t (b0/b1) +
//            1x sram_mbpf_512b_6t + 1x sram_beatbuf_8kb_6t + 1x blk_avfs_canary_500.
//
// Consumers:
//   - %56 CPU 64-core SimpleO3 (DDR5 + CXL 3.0) + 4 Cycle-0 CPU Stage-2 windows
//   - %42 GPU 16-WL & live Accel-Sim (SM90_H200) + 2 Cycle-0 GPU Stage-2 windows
// =============================================================================

#ifndef REV2_RTL_COSIM_ABI_H
#define REV2_RTL_COSIM_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Non-blocking request descriptor pushed into real Verilated pc_hbm3e_ctrl_rev2
typedef struct {
    uint64_t phys_addr;        // 46-bit physical address (bits [11:6]=sec/subline, etc.)
    uint64_t user_tag;         // Opaque 64-bit caller cookie echoed back in Rev2RtlResp
    uint16_t hbm_lat_cyc;      // Live JEDEC HBM3E bank latency in controller cycles
    uint16_t bk_lat_cyc;       // Live DDR5/CXL3 backing RTT in controller cycles (CPU mode)
    uint16_t mlp_q4;           // Live CPU MLP in Q4 fixed-point (e.g. 12.0 -> 192)
    uint8_t  req_id;           // 5-bit hardware host_req_id (0..31)
    uint8_t  is_wr;            // 0 = read, 1 = write
    uint8_t  is_zero;          // 1 = all-zero payload (WAY_ZERO reclaim)
    uint8_t  comp_bursts_512b; // True compressed 32B bursts for this 512B block (1..16)
    uint8_t  is_gpu_128b;      // 0 = CPU 64B (2 beats), 1 = GPU 128B (4 beats)
    uint8_t  reserved[2];
} Rev2RtlReq;

// Out-of-order completion response popped from real Verilated pc_hbm3e_ctrl_rev2
typedef struct {
    uint64_t user_tag;         // Exact opaque caller cookie from Rev2RtlReq
    uint64_t issue_cyc;        // Controller cycle when host_req_valid && host_req_ready
    uint64_t complete_cyc;     // Controller cycle when critical data / host_resp_valid returned
    uint32_t lat_cyc;          // Exact end-to-end RTL latency (complete_cyc - issue_cyc)
    uint32_t chunk_draining;   // 18-bit stat_chunk_draining mask at completion
    uint16_t psel_mode;        // 9-bit stat_psel_mode (0..511)
    uint16_t psel_k;           // 10-bit stat_psel_k (0..1023)
    uint8_t  req_id;           // 5-bit hardware host_resp_id
    uint8_t  active_mode;      // 0=1w_64B/GPU_PT, 1=Q4_512B/GPU_512B
    uint8_t  target_mode;      // 2-bit stat_target_mode
    uint8_t  dram_hit;         // 1 = hit in HBM/DBC/ZERO, 0 = backing miss
    uint8_t  hit_type;         // 0=miss, 1=hot_uncomp, 2=cold_comp, 3=zero, 4=dbc_hit, 5=gpu_pt
    uint8_t  mtc_hit;          // 1 = real sram_mtc_16kb_6t hit
    uint8_t  dbc_hit;          // 1 = real 2-bank sram_dbc_16kb_6t hit
    uint8_t  mbpf_bypass;      // 1 = K=4 64B bypass (CPU)
    uint8_t  cwf_served;       // 1 = served via Critical-Word-First early return
    uint8_t  coalesced;        // 1 = merged onto existing in-flight MSHR
    uint8_t  gpu_pt_active;    // 1 = GPU Idle-Tag 3-Wall currently in Pass-Through
    uint8_t  mshr_used;        // Live active MSHR count (0..N_MSHR)
    uint8_t  vbq_occ;          // Live background VBQ occupancy (0..4)
    uint8_t  reserved[3];
} Rev2RtlResp;

// Cumulative cycle-accurate hardware telemetry counters (resettable between warmup & timed pass)
typedef struct {
    uint64_t total_cyc;              // Total controller cycles stepped
    uint64_t codec_clk_en_cyc;       // Cycles with codec_clk_en == 1 (MUST be 0 in mode=00!)
    uint64_t icg_mshr_active_cyc;    // Cycles with ICG MSHR bank clock enabled
    uint64_t icg_vbq_active_cyc;     // Cycles with ICG VBQ/drain clock enabled
    uint64_t icg_q4_active_cyc;      // Cycles with ICG Q4/Roofline clock enabled
    uint64_t hbm_rd_bursts;          // Total 32B HBM read bursts (data + tag + VBQ + drain)
    uint64_t hbm_wr_bursts;          // Total 32B HBM write bursts (fills + VBQ + dirty DBC WB)
    uint64_t tag_hbm_rd_bursts;      // Total 32B HBM tag/hash/desc/BTT read bursts
    uint64_t bk_rd_bytes;            // Total DDR5/CXL backing read bytes
    uint64_t bk_wr_bytes;            // Total DDR5/CXL backing write bytes
    uint64_t lazy_comp_triggers;     // Background VBQ lazy-victim compressions completed
    uint64_t incomp_evict_triggers;  // Direct stale/incomp LRU evictions (0 codec)
    uint64_t dirty_dbc_hbm_wbs;      // Dirty 512B DBC victims written back to HBM3E (BUG-12 clean!)
    uint64_t chunk_drain_events;     // Staggered 64MB chunk dirty-drain completions
    uint64_t compaction_ops;         // K=16 zsmalloc 4B back-pointer compactions
    uint64_t mshr_full_cyc;          // Cycles with mshr_used == N_MSHR (backpressure)
    uint64_t vbq_full_cyc;           // Cycles with vbq_occ == N_VBQ (background stall)
    uint64_t hum_overtake_cnt;       // Fast hits completed while >=1 MSHR miss in flight
    uint64_t gpu_pt_reqs;            // GPU requests served in Pass-Through (0 codec)
    uint64_t gpu_comp_reqs;          // GPU requests served in 512B Compressed mode
    uint64_t gpu_idletag_promotes;   // GPU PT -> Comp 512B transitions
    uint64_t gpu_idletag_demotes;    // GPU Comp 512B -> PT transitions
    uint64_t rtl_timeouts;           // Watchdog timeouts (MUST be 0!)
    uint32_t hw_n_mshr;              // Compiled RTL N_MSHR parameter (16 or 8)
    uint32_t hw_n_vbq;               // Compiled RTL N_VBQ parameter (4)
} Rev2RtlStats;

// Lifecycle & Configuration
void* dc_rev2_create(
    uint32_t pc_id,
    uint8_t  cfg_gpu_flat_mode, // 0 = CPU DRAM-Cache, 1 = GPU 512B Flat
    uint8_t  default_mode,      // 0 = 1w_64B/GPU_PT, 1 = Q4_512B/GPU_512B
    uint16_t backing_bw_gbs,    // 256 (DDR5) or 64 (CXL 3.0)
    uint16_t backing_rtt_cyc,   // e.g. 100 @ 1.00 GHz (DDR5) or 300 (CXL3)
    uint16_t codec_dec_cyc,     // e.g. 30 @ 1.00 GHz (D2) or 14 (U0)
    uint32_t seed
);

void dc_rev2_destroy(void* ctx);

// Reset DUT + SRAMs. For Stage-2 dumps, call dc_rev2_trace_start() RIGHT BEFORE dc_rev2_reset()!
// prefill_stale_flag: 0=empty, 1=steady-state stale (4 incomp + 60 comp), 2=Stage-2 active (2 incomp + 62 comp)
void dc_rev2_reset(
    void*   ctx,
    uint8_t cfg_gpu_flat_mode,
    uint8_t default_mode,
    uint8_t prefill_stale_flag
);

// Static OS/VM chunk mode CSR write (chunks 0..17, CPU mode)
void dc_rev2_set_chunk_mode_csr(void* ctx, uint8_t chunk_id, uint8_t mode, uint8_t pin);

// Runtime controller CSR tuning (pass 0 to leave a field at its hardware default)
void dc_rev2_set_ctrl_cfgs(
    void*    ctx,
    uint8_t  roofline_win,   // default 48 (CPU)
    uint16_t dwell_thresh,   // default 32768 (hw) or 256 (co-sim) or 4 (Stage-2 win4)
    uint8_t  drain_walk_max, // default 4
    uint8_t  hbm_bw_inv_q8,  // default 26 @ 1.00 GHz (31 @ 1.20 GHz)
    uint16_t bk_bw_inv_q8    // 10-bit: default 64 DDR5 / 256 CXL @ 1.00 GHz (77/307 @ 1.20 GHz)
);

// Runtime GPU Idle-Tag Roofline CSR tuning (pass 0 to keep current/default; persists across dc_rev2_reset!)
void dc_rev2_set_gpu_cfgs(
    void*    ctx,
    uint16_t gpu_win,          // 10-bit: default 384 (e.g. 64/96 for per-PC matched sweeps)
    uint8_t  gpu_warmup_fills  // 7-bit:  default 64  (e.g. 16 for per-PC matched sweeps)
);

// Runtime GPU stack-quorum PT override (drives cfg_passthrough_all = pt_override ? 1 : 0; 0 RTL change!)
void dc_rev2_set_gpu_pt_override(void* ctx, uint8_t pt_override);

// Non-Blocking Cycle-Stepped Execution Core (CPU O3 + GPU Accel-Sim!)
int      dc_rev2_can_push(void* ctx);                           // 1 if host_req_ready==1, else 0
int      dc_rev2_push_req(void* ctx, const Rev2RtlReq* req);    // 0 if accepted, 1 if busy, <0 err
uint32_t dc_rev2_step(void* ctx, uint32_t n_cycles);            // returns count of responses ready
int      dc_rev2_pop_resp(void* ctx, Rev2RtlResp* out);         // 1 if popped, 0 if empty
uint32_t dc_rev2_inflight_cnt(void* ctx);                       // live MSHR + frontend count

// Optional single-txn blocking helper for smoke tests / simple harnesses
int dc_rev2_access_blocking(void* ctx, const Rev2RtlReq* req, Rev2RtlResp* out);

// Cumulative Hardware Telemetry
int  dc_rev2_get_stats(void* ctx, Rev2RtlStats* out);
void dc_rev2_reset_stats(void* ctx);

// Stage-2 Pin-Level Trace Dumper (Full-width stimulus/golden .hex + _meta.json, starts_from_reset=true!)
int dc_rev2_trace_start(void* ctx, const char* base_path, uint32_t max_cycles);
int dc_rev2_trace_stop(void* ctx);

#ifdef __cplusplus
}
#endif

#endif // REV2_RTL_COSIM_ABI_H
