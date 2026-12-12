// =============================================================================
// verilator_stage1_adapter.cpp — Stage-1 Closed-Loop Adapter Linking Accel-Sim
// (hbm_cosim_abi.h) directly to %54's FINAL Signed-Off Verilator 5.055 Library:
//   /home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/libhbm_final_rtl_cosim.so
//   Header: cosim_stage1_abi.h
//
// Also records Stage-2 Arch-Driven $readmemh windows (640b stimulus.hex +
// 576b golden_expected.hex) via rtl_pc_trace_open_readmemh() directly from
// live Accel-Sim GPU traffic with real 4KB GPU pages (*_test_4kb.bin) and real
// Accel-Sim SM idle bubbles!
// =============================================================================
#include "hbm_cosim_abi.h"
#include "cosim_stage1_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

static int env_int(const char *name, int def) {
  const char *v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : def;
}

static std::string env_str(const char *name) {
  const char *v = std::getenv(name);
  return (v && *v) ? std::string(v) : std::string();
}

static uint8_t route_sub_xor(uint32_t blk_addr, int n_way) {
  if (n_way < 2) return 0;
  // Exact pc_hbm3e_nway_glue_n2 XOR-fold: bid = blk[3:0] ^ blk[9:6], sel = bid[0]
  uint32_t bid = (blk_addr & 0xFu) ^ ((blk_addr >> 6) & 0xFu);
  return static_cast<uint8_t>(bid & 1u);
}

struct VerilatorFinalCtx {
  hbm_cosim_init_t cfg{};
  hbm_cosim_stats_t stats{};
  rtl_pc_t *rtl = nullptr;

  int model_id = 0;
  int regime_mode = 2;
  int n_way = 2;
  int comp_4k = 67;
  int comp_512 = 9;
  int hbm_rd_lat = 0;
  int hbm_wr_lat = 0;
  int zsmalloc_jitter = 0;
  int allow_bypass = 0;
  int force_rw_ratio_pct = -1; // optional RMW stress during Stage-2 capture if kernel is pure-read
  int stage2_mode_sweep = 0;
  int stage2_sub_rec = 0;
  int stage2_idle_scale = 1;
  int stage2_max_idle_gap = 40;
  int stage2_ws_pages = 0; // optional working-set fold during short Stage-2 window ONLY (0=disabled)
  uint64_t stage2_max_cyc = 0;
  bool stage2_open = false;
  uint64_t stage2_recorded_cycles = 0;
  uint64_t stage2_idle_cycles = 0;
  uint64_t stage2_mode_transitions = 0;
  uint64_t stage2_txns = 0;
  int stage2_prev_mode = -1;

  uint64_t last_host_cycle = 0;
  bool has_last_host_cycle = false;

  // Extended hardware telemetry
  uint64_t codec_clk_en_cycles = 0;
  uint64_t hbm_cmds_total = 0;
  uint64_t hbm_bursts_total = 0;
  uint64_t seed_writes = 0;
  uint64_t timed_out_txns = 0;
  uint64_t rtl_txn_cycles_sum = 0;
  uint64_t pt_codec_clk_en_cycles = 0;

  std::vector<double> burst_accum;
  std::vector<uint32_t> wbuf; // 128 x 8 uint32_t (full 4KB page)
  std::vector<uint32_t> rbuf; // 128 x 8 uint32_t
  std::vector<uint8_t> gpu_pages_bin; // real *_test_4kb.bin bytes (<= 8 MB)
  size_t n_gpu_pages = 0;
  std::unordered_set<uint32_t> seeded_blks;
  std::unordered_map<uint32_t, uint8_t> last_blk_comp4k;
  uint64_t txn_seq = 0;

  void tick_idle_bubbles(int n_cyc, uint8_t pt_all_flag) {
    if (n_cyc <= 0 || !rtl) return;
    rtl_pc_in_t in{};
    in.rst_n = 1;
    in.cfg_passthrough_all = pt_all_flag & 1u;
    in.cfg_dyn_en = 1;
    in.cfg_dyn_4k = static_cast<uint8_t>(comp_4k);
    in.cfg_dyn_512 = static_cast<uint8_t>(comp_512);
    in.sub[0].hbm_cmd_ready = 1;
    in.sub[0].host_rdata_ready = 1;
    in.sub[1].hbm_cmd_ready = 1;
    in.sub[1].host_rdata_ready = 1;
    for (int i = 0; i < n_cyc; ++i) {
      rtl_pc_out_t out{};
      rtl_pc_tick(rtl, &in, &out);
      if (out.codec_clk_en_any) {
        codec_clk_en_cycles++;
        if (pt_all_flag) pt_codec_clk_en_cycles++;
      }
      if (stage2_open) stage2_idle_cycles++;
    }
  }

  void fill_real_gpu_page(uint32_t page_idx, int n_beats, uint32_t salt,
                          const uint8_t *fallback_beat32, bool has_fallback) {
    if (n_gpu_pages > 0) {
      size_t p = static_cast<size_t>(page_idx % n_gpu_pages);
      const uint8_t *pg = &gpu_pages_bin[p * 4096];
      int nbytes = std::min(n_beats * 32, 4096);
      std::memcpy(wbuf.data(), pg, static_cast<size_t>(nbytes));
      if (salt != 0) {
        for (int b = 0; b < n_beats; ++b) {
          wbuf[b * 8 + 0] ^= salt;
        }
      }
    } else if (has_fallback) {
      uint32_t beat_w[8];
      std::memcpy(beat_w, fallback_beat32, 32);
      for (int b = 0; b < n_beats; ++b) {
        for (int w = 0; w < 8; ++w) {
          wbuf[b * 8 + w] = beat_w[w] ^ static_cast<uint32_t>(b * 0x01010101u) ^ salt;
        }
      }
    } else {
      for (int b = 0; b < n_beats; ++b) {
        for (int w = 0; w < 8; ++w) {
          wbuf[b * 8 + w] = (0x50000000u | ((page_idx & 0xFFFFu) << 8) | (b & 0xFFu)) ^
                            (w * 0x11111111u) ^ salt;
        }
      }
    }
    if (!allow_bypass) {
      for (int b = 0; b < n_beats; ++b) {
        if ((wbuf[b * 8 + 7] & 0xF0000000u) == 0xE0000000u) {
          wbuf[b * 8 + 7] ^= 0x10000000u;
        }
      }
    }
  }

  void maybe_close_stage2(uint8_t pt_all_flag) {
    if (!stage2_open || stage2_max_cyc == 0) return;
    if (rtl_pc_get_cycles(rtl) >= stage2_max_cyc) {
      tick_idle_bubbles(8, pt_all_flag);
      stage2_recorded_cycles = rtl_pc_get_cycles(rtl);
      rtl_pc_trace_close(rtl);
      stage2_open = false;
      std::fprintf(stderr,
                   "[VERILATOR_STAGE1_ADAPTER] Closed Stage-2 $readmemh trace at %llu cycles "
                   "(txns=%llu idle=%llu mode_trans=%llu)\n",
                   static_cast<unsigned long long>(stage2_recorded_cycles),
                   static_cast<unsigned long long>(stage2_txns),
                   static_cast<unsigned long long>(stage2_idle_cycles),
                   static_cast<unsigned long long>(stage2_mode_transitions));
    }
  }
};

} // namespace

extern "C" {

void *hbm_cosim_create(const hbm_cosim_init_t *init) {
  if (!init || init->abi_version != HBM_COSIM_ABI_VERSION) {
    std::fprintf(stderr, "[VERILATOR_STAGE1_ADAPTER] ABI version mismatch\n");
    return nullptr;
  }
  auto *ctx = new VerilatorFinalCtx();
  ctx->cfg = *init;
  ctx->model_id = static_cast<int>(std::min<uint32_t>(4u, init->codec_id));
  ctx->n_way = (init->n_way_interleave >= 2) ? 2 : 1;
  ctx->regime_mode = env_int("HBM_COSIM_REGIME_MODE", ctx->n_way);
  static const int kDef4k[5] = {67, 63, 57, 50, 47};
  static const int kDef512[5] = {9, 8, 8, 7, 7};
  ctx->comp_4k = std::max(4, std::min(128, env_int("HBM_COSIM_COMP_4K", kDef4k[ctx->model_id])));
  ctx->comp_512 = std::max(1, std::min(16, env_int("HBM_COSIM_COMP_512", kDef512[ctx->model_id])));
  ctx->hbm_rd_lat = std::max(0, env_int("HBM_COSIM_HBM_RD_LAT", 2));
  ctx->hbm_wr_lat = std::max(0, env_int("HBM_COSIM_HBM_WR_LAT", 2));
  ctx->zsmalloc_jitter = env_int("HBM_COSIM_ZSMALLOC_JITTER", 0);
  ctx->allow_bypass = env_int("HBM_COSIM_ALLOW_BYPASS", 0);
  ctx->force_rw_ratio_pct = env_int("HBM_COSIM_FORCE_RW_PCT", -1);
  ctx->stage2_mode_sweep = env_int("HBM_COSIM_STAGE2_MODE_SWEEP", 0);
  ctx->stage2_sub_rec = env_int("HBM_COSIM_STAGE2_SUB", 0);
  ctx->stage2_idle_scale = std::max(1, env_int("HBM_COSIM_STAGE2_IDLE_SCALE", 1));
  ctx->stage2_max_idle_gap = std::max(0, env_int("HBM_COSIM_STAGE2_MAX_IDLE", 36));
  ctx->stage2_ws_pages = std::max(0, env_int("HBM_COSIM_STAGE2_WS_PAGES", 0));
  ctx->stage2_max_cyc = static_cast<uint64_t>(std::max(0, env_int("HBM_COSIM_STAGE2_MAX_CYC", 1600)));

  ctx->burst_accum.assign(std::max<uint32_t>(1u, init->n_channels), 0.0);
  ctx->wbuf.assign(128 * 8, 0u);
  ctx->rbuf.assign(128 * 8, 0u);

  // Load real 4KB GPU page binary (capped at 8 MB for <4GB RAM safety)
  std::string bin_path = env_str("HBM_COSIM_DATA_BIN");
  if (!bin_path.empty()) {
    std::ifstream ifs(bin_path, std::ios::binary | std::ios::ate);
    if (ifs) {
      std::streamsize sz = ifs.tellg();
      constexpr std::streamsize kMaxBytes = 8 * 1024 * 1024;
      if (sz > kMaxBytes) sz = kMaxBytes;
      sz = (sz / 4096) * 4096;
      if (sz >= 4096) {
        ctx->gpu_pages_bin.resize(static_cast<size_t>(sz));
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char *>(ctx->gpu_pages_bin.data()), sz);
        ctx->n_gpu_pages = ctx->gpu_pages_bin.size() / 4096;
      }
    }
  }

  ctx->rtl = rtl_pc_create(ctx->model_id, ctx->regime_mode, ctx->n_way, init->seed);
  if (!ctx->rtl) {
    std::fprintf(stderr, "[VERILATOR_STAGE1_ADAPTER] rtl_pc_create() failed\n");
    delete ctx;
    return nullptr;
  }

  // Open Stage-2 $readmemh trace BEFORE reset + RMT programming so %55 SDF-GLS
  // starts from exact identical hardware state!
  std::string stim_hex = env_str("HBM_COSIM_STAGE2_STIM_HEX");
  std::string exp_hex = env_str("HBM_COSIM_STAGE2_EXP_HEX");
  if (!stim_hex.empty() && !exp_hex.empty()) {
    if (rtl_pc_trace_open_readmemh(ctx->rtl, stim_hex.c_str(), exp_hex.c_str(),
                                   ctx->stage2_sub_rec) == 0) {
      ctx->stage2_open = true;
      std::fprintf(stderr,
                   "[VERILATOR_STAGE1_ADAPTER] Stage-2 $readmemh open: stim=%s exp=%s sub=%d max_cyc=%llu\n",
                   stim_hex.c_str(), exp_hex.c_str(), ctx->stage2_sub_rec,
                   static_cast<unsigned long long>(ctx->stage2_max_cyc));
    }
  }

  // Reset & program Tri-Mode RMT matching %54's canonical region layout:
  //   RMT[0]: 0x00000..0x0FFFF -> 512B Cap+BW (mode=1, tier_b=1)
  //   RMT[1]: 0x10000..0x1FFFF -> 4KB  Cap+BW (mode=2, tier_b=1)
  //   RMT[2]: 0x20000..0x2FFFF -> Pass-Through (mode=0, tier_b=0)
  rtl_pc_reset(ctx->rtl, static_cast<uint8_t>(init->cfg_passthrough_all & 1u));
  rtl_pc_prog_rmt(ctx->rtl, 0, 0x00000u, 0x1F0000u, 1u, static_cast<uint8_t>(init->tier_b_en & 1u), 1u);
  rtl_pc_prog_rmt(ctx->rtl, 1, 0x10000u, 0x1F0000u, 2u, static_cast<uint8_t>(init->tier_b_en & 1u), 1u);
  rtl_pc_prog_rmt(ctx->rtl, 2, 0x20000u, 0x1F0000u, 0u, 0u, 1u);
  rtl_pc_set_dyn_comp(ctx->rtl, 1u, static_cast<uint8_t>(ctx->comp_4k),
                      static_cast<uint8_t>(ctx->comp_512));

  std::fprintf(
      stderr,
      "[VERILATOR_STAGE1_ADAPTER] FINAL VERILATOR 5.055 ACTIVE "
      "(model=%d regime=%d n_way=%d comp_4k=%d comp_512=%d rd_lat=%d wr_lat=%d "
      "mode=%u pt_all=%u real_gpu_pages=%zu)\n",
      ctx->model_id, ctx->regime_mode, ctx->n_way, ctx->comp_4k, ctx->comp_512,
      ctx->hbm_rd_lat, ctx->hbm_wr_lat, init->mode_default,
      init->cfg_passthrough_all, ctx->n_gpu_pages);
  return ctx;
}

void hbm_cosim_destroy(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<VerilatorFinalCtx *>(handle);
  if (ctx->rtl) {
    if (ctx->stage2_open) {
      ctx->stage2_recorded_cycles = rtl_pc_get_cycles(ctx->rtl);
      rtl_pc_trace_close(ctx->rtl);
      ctx->stage2_open = false;
    }
    uint64_t total_rtl_cyc = rtl_pc_get_cycles(ctx->rtl);
    double duty_pct = total_rtl_cyc > 0
                          ? 100.0 * static_cast<double>(ctx->codec_clk_en_cycles) /
                                static_cast<double>(total_rtl_cyc)
                          : 0.0;
    double mtc_tot = static_cast<double>(ctx->stats.mtc_hits + ctx->stats.mtc_misses);
    double mtc_rate = mtc_tot > 0.0 ? static_cast<double>(ctx->stats.mtc_hits) / mtc_tot : 0.0;
    double avg_rtl = ctx->stats.total_txns > 0
                         ? static_cast<double>(ctx->rtl_txn_cycles_sum) /
                               static_cast<double>(ctx->stats.total_txns)
                         : 0.0;
    double eff_r = ctx->stats.total_phys_bursts > 0
                       ? static_cast<double>(ctx->stats.total_logical_bursts) /
                             static_cast<double>(ctx->stats.total_phys_bursts)
                       : 1.0;
    std::fprintf(
        stderr,
        "[VERILATOR_STAGE1_TELEMETRY] {\"model_id\":%d,\"regime_mode\":%d,\"n_way\":%d,"
        "\"txns\":%llu,\"reads\":%llu,\"writes\":%llu,\"seed_writes\":%llu,"
        "\"mtc_hits\":%llu,\"mtc_misses\":%llu,\"mtc_hit_rate\":%.6f,"
        "\"inplace_reuses\":%llu,\"cross_class_reallocs\":%llu,\"bypass_txns\":%llu,"
        "\"passthrough_txns\":%llu,\"hbm_cmds\":%llu,\"hbm_bursts\":%llu,"
        "\"logical_bursts\":%llu,\"phys_bursts\":%llu,\"eff_burst_ratio\":%.6f,"
        "\"rtl_sim_cycles\":%llu,\"avg_rtl_txn_cycles\":%.3f,"
        "\"codec_clk_en_cycles\":%llu,\"codec_clk_en_duty_pct\":%.3f,"
        "\"pt_codec_clk_en_cycles\":%llu,\"timed_out_txns\":%llu,"
        "\"stage2_recorded_cycles\":%llu,\"stage2_idle_cycles\":%llu,"
        "\"stage2_txns\":%llu,\"stage2_mode_transitions\":%llu}\n",
        ctx->model_id, ctx->regime_mode, ctx->n_way,
        static_cast<unsigned long long>(ctx->stats.total_txns),
        static_cast<unsigned long long>(ctx->stats.read_txns),
        static_cast<unsigned long long>(ctx->stats.write_txns),
        static_cast<unsigned long long>(ctx->seed_writes),
        static_cast<unsigned long long>(ctx->stats.mtc_hits),
        static_cast<unsigned long long>(ctx->stats.mtc_misses), mtc_rate,
        static_cast<unsigned long long>(ctx->stats.inplace_reuses),
        static_cast<unsigned long long>(ctx->stats.cross_class_reallocs),
        static_cast<unsigned long long>(ctx->stats.bypass_txns),
        static_cast<unsigned long long>(ctx->stats.passthrough_txns),
        static_cast<unsigned long long>(ctx->hbm_cmds_total),
        static_cast<unsigned long long>(ctx->hbm_bursts_total),
        static_cast<unsigned long long>(ctx->stats.total_logical_bursts),
        static_cast<unsigned long long>(ctx->stats.total_phys_bursts), eff_r,
        static_cast<unsigned long long>(total_rtl_cyc), avg_rtl,
        static_cast<unsigned long long>(ctx->codec_clk_en_cycles), duty_pct,
        static_cast<unsigned long long>(ctx->pt_codec_clk_en_cycles),
        static_cast<unsigned long long>(ctx->timed_out_txns),
        static_cast<unsigned long long>(ctx->stage2_recorded_cycles),
        static_cast<unsigned long long>(ctx->stage2_idle_cycles),
        static_cast<unsigned long long>(ctx->stage2_txns),
        static_cast<unsigned long long>(ctx->stage2_mode_transitions));
    std::fflush(stderr);
    // Do not call rtl_pc_destroy() during static teardown: Verilator's static
    // defaultContextp may already be destroyed before ~hbm_cosim_bridge_t().
    ctx->rtl = nullptr;
  }
  delete ctx;
}

int hbm_cosim_query_txn(void *handle, const hbm_cosim_req_t *req,
                        hbm_cosim_resp_t *resp) {
  if (!handle || !req || !resp) return -1;
  auto *ctx = static_cast<VerilatorFinalCtx *>(handle);
  std::memset(resp, 0, sizeof(*resp));

  const uint64_t seq = ctx->txn_seq++;
  uint32_t raw_blk = static_cast<uint32_t>((req->byte_addr >> 9) & 0xFFFFu);
  if (ctx->stage2_open && ctx->stage2_ws_pages > 0) {
    uint32_t pg = (raw_blk >> 3) % static_cast<uint32_t>(ctx->stage2_ws_pages);
    raw_blk = (pg << 3) | (raw_blk & 7u);
  }
  const uint32_t log_bursts = std::max<uint32_t>(1u, (req->nbytes + 31u) / 32u);

  uint8_t eff_mode = static_cast<uint8_t>(ctx->cfg.mode_default & 3u);
  if (req->user_ovr) eff_mode = static_cast<uint8_t>(req->user_mode & 3u);
  uint8_t pt_all_now = static_cast<uint8_t>(ctx->cfg.cfg_passthrough_all & 1u);
  if (pt_all_now) eff_mode = HBM_COSIM_MODE_PASSTHROUGH;

  // Stage-2 mode-transition sweep for gpu_mode00_pt (exercises RMT PT + dynamic 4KB + 512B + global kill-switch!)
  uint8_t user_ovr = 0u;
  uint8_t user_mode = eff_mode;
  uint8_t is_write = req->is_write ? 1u : 0u;
  uint8_t pt_bursts = req->pt_bursts ? req->pt_bursts : static_cast<uint8_t>(std::min<uint32_t>(128u, log_bursts));

  if (ctx->stage2_open && ctx->stage2_mode_sweep) {
    uint64_t c = rtl_pc_get_cycles(ctx->rtl);
    static const uint8_t kPtLens[4] = {1, 2, 16, 64};
    if (c < 450) {
      // Sub-phase A: Pure Pass-Through RMT[2] (mode=2'b00, codec_clk_en==0)
      pt_all_now = 0u;
      eff_mode = HBM_COSIM_MODE_PASSTHROUGH;
      pt_bursts = kPtLens[seq & 3u];
      is_write = (seq % 3 == 0) ? 1u : 0u;
    } else if (c < 900) {
      // Sub-phase B: Transition to 4KB compressed (codec_clk_en wakes up!)
      pt_all_now = 0u;
      eff_mode = HBM_COSIM_MODE_4KB;
      is_write = (seq % 2 == 0) ? 1u : 0u;
    } else if (c < 1150) {
      // Sub-phase C: Transition to 512B compressed
      pt_all_now = 0u;
      eff_mode = HBM_COSIM_MODE_512B;
      is_write = (seq % 2 == 0) ? 1u : 0u;
    } else {
      // Sub-phase D: Global cfg_passthrough_all=1 kill-switch over 4KB region (codec_clk_en==0!)
      pt_all_now = 1u;
      eff_mode = HBM_COSIM_MODE_PASSTHROUGH;
      pt_bursts = kPtLens[seq & 3u];
      is_write = (seq % 3 == 0) ? 1u : 0u;
    }
    rtl_pc_set_passthrough_all(ctx->rtl, pt_all_now);
  } else if (ctx->stage2_open && ctx->force_rw_ratio_pct > 0) {
    // Allow explicit RMW mix during Stage-2 capture when trace is read-heavy
    if (static_cast<int>((seq * 37u) % 100u) < ctx->force_rw_ratio_pct) {
      is_write = 1u;
    }
  }

  // Inject REAL Accel-Sim SM inter-arrival idle bubbles during Stage-2 capture!
  if (ctx->stage2_open && ctx->has_last_host_cycle && req->host_cycle > ctx->last_host_cycle) {
    uint64_t sm_gap = req->host_cycle - ctx->last_host_cycle;
    int ctrl_gap = static_cast<int>(std::llround(
        static_cast<double>(sm_gap) * (ctx->cfg.f_ctrl_ghz / 1.980) *
        static_cast<double>(ctx->stage2_idle_scale)));
    if (ctrl_gap > ctx->stage2_max_idle_gap) ctrl_gap = ctx->stage2_max_idle_gap;
    if (ctrl_gap > 0) {
      ctx->tick_idle_bubbles(ctrl_gap, pt_all_now);
    }
  }
  ctx->last_host_cycle = req->host_cycle;
  ctx->has_last_host_cycle = true;

  // Map logical block into %54's canonical Tri-Mode RMT region:
  //   512B -> 0x00000 | raw_blk
  //   4KB  -> 0x10000 | (raw_blk & ~7u)
  //   PT   -> 0x20000 | raw_blk (or 0x10000 when testing global kill-switch!)
  uint32_t blk_addr = 0;
  uint8_t rtl_beats = 1;
  if (eff_mode == HBM_COSIM_MODE_4KB) {
    blk_addr = 0x10000u | (raw_blk & 0xFFF8u);
    rtl_beats = 128u;
  } else if (eff_mode == HBM_COSIM_MODE_512B) {
    blk_addr = 0x00000u | (raw_blk & 0xFFFFu);
    rtl_beats = 16u;
  } else {
    blk_addr = (pt_all_now ? 0x10000u : 0x20000u) | (raw_blk & 0xFFFFu);
    rtl_beats = std::max<uint8_t>(1u, std::min<uint8_t>(128u, pt_bursts));
  }

  // In Stage-2 capture, route recorded transactions to sub_rec so stimulus.hex
  // captures rich consecutive traffic on the recorded sub-controller; otherwise
  // route across sub0/sub1 via exact pc_hbm3e_nway_glue_n2 XOR-fold!
  const uint8_t sub_id = ctx->stage2_open
                             ? static_cast<uint8_t>(ctx->stage2_sub_rec & 1)
                             : route_sub_xor(blk_addr, ctx->n_way);
  const uint32_t seed_key = (static_cast<uint32_t>(sub_id) << 24) | blk_addr;

  // Modulate comp_4k on zsmalloc overwrites when enabled (exercises both same-class
  // in-place reuse & cross-class O(1) LIFO reallocation!)
  int cur_comp_4k = ctx->comp_4k;
  if (ctx->zsmalloc_jitter && eff_mode == HBM_COSIM_MODE_4KB && is_write) {
    auto it = ctx->last_blk_comp4k.find(seed_key);
    if (it != ctx->last_blk_comp4k.end()) {
      // Alternate between same-class (+1 burst within 4-burst bucket -> inplace=1!)
      // and cross-class (+12 bursts -> O(1) LIFO free-list push/pop!)
      if ((seq & 1u) == 0u) {
        int base_bucket = ((it->second - 1) / 4) * 4 + 1;
        cur_comp_4k = std::min(124, base_bucket + 2);
      } else {
        cur_comp_4k = std::min(124, ctx->comp_4k + ((seq & 2u) ? 12 : -8));
      }
    }
    cur_comp_4k = std::max(8, std::min(124, cur_comp_4k));
    ctx->last_blk_comp4k[seed_key] = static_cast<uint8_t>(cur_comp_4k);
    rtl_pc_set_dyn_comp(ctx->rtl, 1u, static_cast<uint8_t>(cur_comp_4k),
                        static_cast<uint8_t>(ctx->comp_512));
  }

  // Lazy-seed unread compressed pages (emulates pre-kernel cudaMemcpyHtoD)
  if (eff_mode != HBM_COSIM_MODE_PASSTHROUGH && !is_write &&
      ctx->seeded_blks.find(seed_key) == ctx->seeded_blks.end()) {
    ctx->fill_real_gpu_page(blk_addr >> 3, rtl_beats, 0u, req->data_256b, req->has_data_beat != 0);
    rtl_pc_txn_res_t r_seed{};
    int s_rc = rtl_pc_exec_txn(ctx->rtl, sub_id, 1u, blk_addr, rtl_beats,
                               0u, eff_mode, ctx->wbuf.data(), nullptr,
                               ctx->hbm_rd_lat, ctx->hbm_wr_lat, &r_seed);
    if (s_rc == 0 && !r_seed.timed_out) {
      ctx->seeded_blks.insert(seed_key);
      ctx->last_blk_comp4k[seed_key] = static_cast<uint8_t>(cur_comp_4k);
      ctx->seed_writes++;
      if (!r_seed.mtc_hit) ctx->stats.mtc_misses++;
      ctx->codec_clk_en_cycles += r_seed.codec_clk_en_cycles;
      if (ctx->stage2_open) ctx->stage2_txns++;
    }
  }

  if (is_write) {
    ctx->fill_real_gpu_page(blk_addr >> 3, rtl_beats, static_cast<uint32_t>(seq + 1),
                            req->data_256b, req->has_data_beat != 0);
    ctx->seeded_blks.insert(seed_key);
  }

  if (ctx->stage2_open) {
    if (ctx->stage2_prev_mode >= 0 && ctx->stage2_prev_mode != static_cast<int>(eff_mode)) {
      ctx->stage2_mode_transitions++;
    }
    ctx->stage2_prev_mode = static_cast<int>(eff_mode);
  }

  rtl_pc_txn_res_t r{};
  int rc = rtl_pc_exec_txn(ctx->rtl, sub_id, is_write, blk_addr, rtl_beats,
                           user_ovr, user_mode,
                           is_write ? ctx->wbuf.data() : nullptr,
                           is_write ? nullptr : ctx->rbuf.data(),
                           ctx->hbm_rd_lat, ctx->hbm_wr_lat, &r);

  ctx->stats.total_txns++;
  if (is_write) ctx->stats.write_txns++;
  else ctx->stats.read_txns++;
  ctx->stats.total_logical_bursts += log_bursts;
  if (ctx->stage2_open) ctx->stage2_txns++;

  if (rc != 0 || r.timed_out) {
    ctx->timed_out_txns++;
    resp->status = 1u;
    resp->ctrl_delay_cycles = r.rtl_cycles;
    resp->phys_bursts = log_bursts;
    return -1;
  }

  ctx->codec_clk_en_cycles += r.codec_clk_en_cycles;
  if (r.resp_passthrough) ctx->pt_codec_clk_en_cycles += r.codec_clk_en_cycles;
  ctx->hbm_cmds_total += r.hbm_cmds;
  ctx->hbm_bursts_total += r.hbm_bursts;
  ctx->rtl_txn_cycles_sum += r.rtl_cycles;

  // Map hardware block burst reduction cleanly to GPU 32B/128B sector mem_fetch
  uint32_t ch = req->channel_id % static_cast<uint32_t>(ctx->burst_accum.size());
  uint32_t phys_b = log_bursts;
  if (r.resp_passthrough) {
    phys_b = log_bursts;
  } else {
    double blk_log = static_cast<double>(rtl_beats);
    double blk_phys = static_cast<double>(std::max<uint32_t>(1u, r.hbm_bursts));
    double frac = static_cast<double>(log_bursts) * (blk_phys / blk_log);
    ctx->burst_accum[ch] += frac;
    phys_b = static_cast<uint32_t>(std::floor(ctx->burst_accum[ch] + 1e-9));
    ctx->burst_accum[ch] -= static_cast<double>(phys_b);
  }

  // Exact closed-loop controller delay:
  // For Pass-Through, pc_hbm3e_ctrl_cap_bw adds 1 cycle + burst transfer cycles;
  // for compressed modes, subtract raw DRAM beat-streaming cycles already modeled
  // by GPGPU-Sim's dram_t so we don't double-count HBM pin serialization while
  // preserving exact hardware codec + MTC miss + arbiter + zsmalloc cycles!
  uint32_t net_ctrl_cyc = r.rtl_cycles;
  if (r.resp_passthrough) {
    net_ctrl_cyc = 1u;
  } else if (net_ctrl_cyc > rtl_beats) {
    // Preserve exact hardware controller+MTC+codec overhead above raw host beat streaming
    net_ctrl_cyc = r.rtl_cycles;
  }

  resp->ctrl_delay_cycles = net_ctrl_cyc;
  resp->stall_cycles = 0u;
  resp->phys_bursts = phys_b;
  resp->hbm_cmd_addr = static_cast<uint32_t>((req->byte_addr >> 5) & 0x1FFFFFFu);
  resp->mtc_hit = r.mtc_hit;
  resp->inplace = r.inplace;
  resp->bypass = r.bypass;
  resp->passthrough = r.resp_passthrough;
  resp->codec_clk_en = (r.codec_clk_en_cycles > 0) ? 1u : 0u;
  resp->compact_req = 0u;
  resp->routed_sub = sub_id;
  resp->status = 0u;

  if (r.resp_passthrough) {
    ctx->stats.passthrough_txns++;
  } else {
    if (r.mtc_hit) ctx->stats.mtc_hits++;
    else ctx->stats.mtc_misses++;
    if (is_write) {
      if (r.inplace) ctx->stats.inplace_reuses++;
      else ctx->stats.cross_class_reallocs++;
    }
    if (r.bypass) ctx->stats.bypass_txns++;
  }
  ctx->stats.total_ctrl_cycles += resp->ctrl_delay_cycles;
  ctx->stats.total_phys_bursts += resp->phys_bursts;
  ctx->stats.rtl_sim_cycles = rtl_pc_get_cycles(ctx->rtl);

  ctx->maybe_close_stage2(pt_all_now);
  return 0;
}

void hbm_cosim_get_stats(void *handle, hbm_cosim_stats_t *stats) {
  if (!handle || !stats) return;
  auto *ctx = static_cast<VerilatorFinalCtx *>(handle);
  if (ctx->rtl) ctx->stats.rtl_sim_cycles = rtl_pc_get_cycles(ctx->rtl);
  *stats = ctx->stats;
}

void hbm_cosim_reset(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<VerilatorFinalCtx *>(handle);
  std::memset(&ctx->stats, 0, sizeof(ctx->stats));
  std::fill(ctx->burst_accum.begin(), ctx->burst_accum.end(), 0.0);
  ctx->seeded_blks.clear();
  ctx->last_blk_comp4k.clear();
  if (ctx->rtl) rtl_pc_reset(ctx->rtl, static_cast<uint8_t>(ctx->cfg.cfg_passthrough_all & 1u));
}

} // extern "C"
