#ifndef DRAMCACHE_RTL_COSIM_ABI_H
#define DRAMCACHE_RTL_COSIM_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Canonical Stage-1 Verilator 5.055 <-> CPU Arch Sim ABI
// Library: libhbm_dramcache_rtl_cosim.so (%54 -> %39 / %56)
// Wraps:   pc_hbm3e_ctrl_dramcache.v (%50) + 18/18 real BSIM4 SRAM/ROMs (%53)
//          (incl. sram_mtc_16kb_6t, sram_dbc_16kb_6t, sram_mbpf_512b_6t)
// =============================================================================

typedef struct {
    uint32_t rtl_total_cyc;      // Exact Verilator cycles: host_req_valid -> host_resp_valid
    uint32_t codec_clk_en_cyc;   // Exact RTL cycles with codec_clk_en == 1
    uint32_t hbm_rd_bursts;      // Total 32B HBM read bursts issued by RTL (data + tags + lazy + drain)
    uint32_t hbm_wr_bursts;      // Total 32B HBM write bursts issued by RTL
    uint32_t tag_hbm_rd_bursts;  // Subset of hbm_rd_bursts from HBM tag array probes (4B+1B)
    uint32_t bk_rd_bytes;        // Backing-tier (DDR5/CXL) read bytes issued by RTL (0, 64, 512)
    uint32_t bk_wr_bytes;        // Backing-tier writeback bytes issued by RTL (0, 64, 512, drain)
    uint16_t psel_k;             // Live 10-bit inner Miss-Bypass Filter PSEL_K (0..1023)
    uint16_t psel_mode;          // Live 9-bit outer 3-Wall Roofline PSEL_MODE (0..511)
    uint8_t  dram_hit;           // 1 = DRAM-cache hit, 0 = miss/bypass
    uint8_t  hit_type;           // 0=miss, 1=hot_uncomp, 2=cold_comp, 3=zero_hit, 4=dbc_hit
    uint8_t  mtc_hit;            // 1 = hit in real sram_mtc_16kb_6t
    uint8_t  dbc_hit;            // 1 = hit in real sram_dbc_16kb_6t
    uint8_t  mbpf_bypass;        // 1 = bypassed at 64B via real sram_mbpf_512b_6t
    uint8_t  lazy_comp_trig;     // 1 = lazy-victim compression triggered during this access
    uint8_t  active_chunk_mode;  // 0=1w_64B, 1=Q4_512B, 2=GPU_4KB, 3=PassThrough
    uint8_t  target_mode;        // 0=1w_64B, 1=Q4_512B (from 3-Wall Roofline PSEL_MODE)
    uint8_t  chunk_draining;     // 1 = chunk currently in staggered dirty-drain FSM
    uint8_t  compaction_ops;     // Number of zsmalloc 2-to-1 slab compaction moves triggered
    uint8_t  _pad[2];
} DcRtlAccessResult;

// Lifecycle & configuration
void* dc_rtl_create(
    uint32_t pc_id,
    uint8_t  default_mode,       // 0=1w_64B, 1=Q4_512B (default), 2=GPU_4KB, 3=PT
    uint16_t backing_bw_gbs,     // 256 (DDR5) or 64 (CXL 3.0)
    uint16_t backing_rtt_cyc,    // Backing RTT in controller clock cycles
    uint16_t codec_dec_cyc,      // 512B decode latency in controller clock cycles
    uint32_t seed
);

void dc_rtl_destroy(void* ctx);

void dc_rtl_reset(
    void*   ctx,
    uint8_t default_mode,
    uint8_t prefill_stale_flag   // 1 = prefill HBM tag backing store 100% stale (0xDEAD...)
);

void dc_rtl_set_chunk_mode_csr(
    void*   ctx,
    uint8_t chunk_id,            // 0..17 per PC
    uint8_t mode,                // 0..3
    uint8_t lock_static          // 1 = permanent leader/static zone (ignores outer PSEL)
);

// Optional non-breaking config override (0 = keep current default) for fast Stage-2 drain/roofline windows
void dc_rtl_set_ctrl_cfgs(
    void*    ctx,
    uint8_t  roofline_win,       // 0 = keep default (48), else 1..63
    uint16_t dwell_thresh,       // 0 = keep default (32768), else custom cycles/accesses
    uint8_t  drain_walk_max      // 0 = keep default (4), else 1..255
);

// Execute one 64B host transaction through the real Verilated RTL + BSIM4 SRAMs
int dc_rtl_access_64b(
    void*              ctx,
    uint64_t           phys_addr,
    uint8_t            is_wr,
    uint8_t            is_zero,
    uint8_t            comp_bursts_512b,  // 1..16 (32B bursts sampled from real workload CDF)
    uint16_t           hbm_lat_cyc,       // Cycle-accurate JEDEC HBM3E bank latency from Ramulator/Sim
    uint16_t           bk_lat_cyc,        // Cycle-accurate DDR5/CXL backing latency from Sim
    uint16_t           mlp_live_q4,       // Live O3 MSHR MLP in Q4.4 fixed point (e.g., 12.0 -> 192)
    DcRtlAccessResult* out
);

// Idle tick (for advancing background chunk drain / compaction & measuring idle clock-tree power!)
uint32_t dc_rtl_tick_idle(void* ctx, uint32_t idle_cycles, uint32_t* codec_clk_en_cyc_out);

// Stage-2 Pin-Level Event Trace Dumper (direct feed for %55 final SDF-GLS -> %57 SDF-VCD!)
int dc_rtl_trace_start(void* ctx, const char* trace_out_path, uint32_t max_cycles);
int dc_rtl_trace_stop(void* ctx);

#ifdef __cplusplus
}
#endif

#endif // DRAMCACHE_RTL_COSIM_ABI_H
