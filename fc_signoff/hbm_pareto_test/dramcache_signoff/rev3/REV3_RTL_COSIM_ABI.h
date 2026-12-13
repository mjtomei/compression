// =============================================================================
// REV3_RTL_COSIM_ABI.h
//
// C ABI for Stage-1 Verilator 5.055 Unified Rev-3 Controller Bridge
//   Library: /home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev3_rtl_cosim.so
//   DUT:     %50 pc_hbm3e_ctrl_rev3.v (1.00 GHz @ 4.8s Sync IS, N_MSHR=32, N_VBQ=4
//            w/ 1-slot dirty-DBC reserve, N_CSLOT=8 tagged codec dispatcher,
//            DC_Q4_UNCOMP=2'b10 + lazy decompress on hit, 4-pin Global Quorum,
//            ZERO AVFS, Compact-v2 *_8t SRAMs ONLY!)
//
// 100% binary-compatible superset of REV2_RTL_COSIM_ABI.h:
//   - Exports ALL dc_rev2_* symbols unchanged so existing CPU/GPU drivers run drop-in.
//   - Adds dc_rev3_* extensions for 4-pin Global Quorum & independent silicon-derived
//     encode/decode compute latencies.
// =============================================================================

#ifndef REV3_RTL_COSIM_ABI_H
#define REV3_RTL_COSIM_ABI_H

#include "/home/matt/compression/hbm_sys_sim/dram_cache_lazy/REV2_RTL_COSIM_ABI.h"

#ifdef __cplusplus
extern "C" {
#endif

// Program the 4-pin hardware Global Stack Quorum interface on pc_hbm3e_ctrl_rev3:
//   quorum_ovr   : 1 = followers obey quorum_mode instead of local stat_target_mode
//   quorum_mode  : 0=DC_1W_64B, 1=DC_Q4_512B, 2=DC_Q4_UNCOMP
//   is_leader_pc : 1 = chunks 0&1 pinned as dueling leaders; 0 = 0% leader tax (followers)
void dc_rev3_set_quorum(void* ctx, uint8_t quorum_ovr, uint8_t quorum_mode, uint8_t is_leader_pc);

// Sample the 2-bit local leader PC roofline vote (stat_local_vote[1:0])
uint8_t dc_rev3_get_local_vote(void* ctx);

// Set independent honest silicon-derived codec compute latencies (controller cycles):
//   enc_cyc : encode latency for 512B block (charged on GPU wr + VBQ lazy-comp encodes!)
//   dec_cyc : autoregressive decode latency for 512B block (charged on WAY_COMP / GPU reads!)
// Defaults in dc_rev2_create(): enc_cyc = dec_cyc = codec_dec_cyc.
void dc_rev3_set_codec_latencies(void* ctx, uint16_t enc_cyc, uint16_t dec_cyc);

// Query live N_CSLOT=8 peak concurrent active codec lanes observed since reset_stats()
uint32_t dc_rev3_get_max_active_cslots(void* ctx);

// Query total lazy-decompress promotions (WAY_COMP -> WAY_UNCOMP on DC_Q4_UNCOMP hit)
uint64_t dc_rev3_get_lazy_decomp_hits(void* ctx);

#ifdef __cplusplus
}
#endif

#endif // REV3_RTL_COSIM_ABI_H
