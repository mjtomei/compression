/* =============================================================================
 * hbm_cosim_abi.h — Stage-1 Closed-Loop Architectural <-> Verilator RTL C ABI
 *
 * Designed for dlopen() loading inside Accel-Sim (GPGPU-Sim 4.2) and
 * Ramulator 2.0 / C++ HBM3E simulators with ZERO build-time coupling to
 * Verilator headers.
 *
 * When HBM_COSIM_SO is unset, Accel-Sim never calls dlopen() and executes
 * Step 1 / Step 2 baseline models with 100% identical behavior.
 *
 * Target Hardware (POST_SIGNOFF_COSIM_SPEC.md):
 *   - pc_hbm3e_ctrl_cap_bw (K=32 zsmalloc + 4-way PLRU MTC + mode=00 PT)
 *   - pc_codec_lane_arbiter
 *   - pc_hbm3e_nway_glue_n{2,3,4,6}
 *   - Compiled transistor-level SRAMs (sram_mtc_9kb_6t, sram_beatbuf_8kb_6t)
 *   - Final GPU-weight-baked codec pipeline (U0/D1/D2/D3/D5)
 * ============================================================================= */
#ifndef HBM_COSIM_ABI_H
#define HBM_COSIM_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HBM_COSIM_ABI_VERSION 1u

/* Codec identifiers matching HBM_PHY_7NM_GPU_PARETO_REPORT.md */
#define HBM_COSIM_CODEC_U0 0u
#define HBM_COSIM_CODEC_D1 1u
#define HBM_COSIM_CODEC_D2 2u
#define HBM_COSIM_CODEC_D3 3u
#define HBM_COSIM_CODEC_D5 4u

/* Controller modes matching pc_hbm3e_ctrl_cap_bw.v mode[1:0] */
#define HBM_COSIM_MODE_PASSTHROUGH 0u /* 2'b00: bypass codec + MTC, codec_clk_en=0 */
#define HBM_COSIM_MODE_512B        1u /* 2'b01: 512B K=16 exact classes */
#define HBM_COSIM_MODE_4KB         2u /* 2'b10: 4KB  K=32 uniform 4-burst classes */

typedef struct hbm_cosim_init_s {
  uint32_t abi_version;         /* Must be HBM_COSIM_ABI_VERSION */
  uint32_t n_channels;          /* Number of HBM3E pseudo-channels (e.g. 32 or 48) */
  uint32_t n_way_interleave;    /* Bank-interleaving glue N = 1, 2, 3, 4, 6 */
  uint32_t mode_default;        /* HBM_COSIM_MODE_{PASSTHROUGH,512B,4KB} */
  uint32_t tier_b_en;           /* 0 = Direct-Mapped, 1 = Tier-B 64KB zsmalloc slab */
  uint32_t cfg_passthrough_all; /* Global CSR kill-switch */
  uint32_t codec_id;            /* HBM_COSIM_CODEC_{U0,D1,D2,D3,D5} */
  double   f_ctrl_ghz;          /* Controller clock frequency in GHz (e.g. 1.20, 0.55, 0.342) */
  uint64_t seed;                /* Reproducible seed (if needed by stimulus/arbiter init) */
  const char *vcd_path;         /* Optional VCD output path (NULL or "" to disable) */
  const char *weights_path;     /* Optional baked-weights metadata path (NULL if embedded) */
} hbm_cosim_init_t;

typedef struct hbm_cosim_req_s {
  uint32_t channel_id;          /* Pseudo-channel index [0 .. n_channels-1] */
  uint32_t nbytes;              /* Logical transfer size in bytes (32..4096) */
  uint64_t host_cycle;          /* Architectural simulator cycle timestamp */
  uint64_t byte_addr;           /* Logical byte address */
  uint8_t  is_write;            /* 0 = Read, 1 = Write */
  uint8_t  user_ovr;            /* AXI ARUSER/AWUSER mode override enable */
  uint8_t  user_mode;           /* 2'b00=PT, 2'b01=512B, 2'b10=4KB */
  uint8_t  pt_bursts;           /* 32B bursts (1..128) in Pass-Through mode */
  uint8_t  has_data_beat;       /* 1 if data_256b contains real trace bytes */
  uint8_t  reserved[3];
  uint8_t  data_256b[32];       /* Optional 256-bit (32B) real data beat */
} hbm_cosim_req_t;

typedef struct hbm_cosim_resp_s {
  uint32_t ctrl_delay_cycles;   /* Exact RTL controller+MTC+codec delay in ctrl cycles */
  uint32_t stall_cycles;        /* Backpressure (host_req_ready==0) + arbiter queue cycles */
  uint32_t phys_bursts;         /* Physical 32B HBM bursts issued (0=slab-coalesced, 1..128) */
  uint32_t hbm_cmd_addr;        /* Physical 25-bit 32B burst addr emitted by controller */
  uint8_t  mtc_hit;             /* host_resp_mtc_hit (1=hit, 0=miss) */
  uint8_t  inplace;             /* host_resp_inplace (1=zsmalloc same-class overwrite) */
  uint8_t  bypass;              /* host_resp_bypass (1=incompressible raw fallback) */
  uint8_t  passthrough;         /* host_resp_passthrough (1=mode 2'b00 active) */
  uint8_t  codec_clk_en;        /* codec_clk_en observed during txn (0 in Pass-Through) */
  uint8_t  compact_req;         /* zsmalloc slab reclaim/compaction pulse */
  uint8_t  routed_sub;          /* pc_hbm3e_nway_glue routed sub-controller [0..N-1] */
  uint8_t  status;              /* 0 = OK, non-zero = RTL error/watchdog timeout */
} hbm_cosim_resp_t;

typedef struct hbm_cosim_stats_s {
  uint64_t total_txns;
  uint64_t read_txns;
  uint64_t write_txns;
  uint64_t mtc_hits;
  uint64_t mtc_misses;
  uint64_t inplace_reuses;
  uint64_t cross_class_reallocs;
  uint64_t bypass_txns;
  uint64_t passthrough_txns;
  uint64_t compact_reqs;
  uint64_t total_ctrl_cycles;
  uint64_t total_stall_cycles;
  uint64_t total_logical_bursts;
  uint64_t total_phys_bursts;
  uint64_t rtl_sim_cycles;
} hbm_cosim_stats_t;

/* Exported C function pointer signatures for dlopen() / dlsym() */
typedef void *(*hbm_cosim_create_fn)(const hbm_cosim_init_t *init);
typedef void  (*hbm_cosim_destroy_fn)(void *handle);
typedef int   (*hbm_cosim_query_txn_fn)(void *handle,
                                        const hbm_cosim_req_t *req,
                                        hbm_cosim_resp_t *resp);
typedef void  (*hbm_cosim_get_stats_fn)(void *handle, hbm_cosim_stats_t *stats);
typedef void  (*hbm_cosim_reset_fn)(void *handle);

/* Canonical symbol names */
#define HBM_COSIM_SYM_CREATE    "hbm_cosim_create"
#define HBM_COSIM_SYM_DESTROY   "hbm_cosim_destroy"
#define HBM_COSIM_SYM_QUERY_TXN "hbm_cosim_query_txn"
#define HBM_COSIM_SYM_GET_STATS "hbm_cosim_get_stats"
#define HBM_COSIM_SYM_RESET     "hbm_cosim_reset"

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* HBM_COSIM_ABI_H */
