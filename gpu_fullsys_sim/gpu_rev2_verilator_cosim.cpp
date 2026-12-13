// =============================================================================
// gpu_rev2_verilator_cosim.cpp — Stage-1 Verilator 5.055 Non-Blocking GPU Driver
// & Live Accel-Sim (SM90_H200) Co-Sim Shim for Unified Rev-2 RTL
// (`pc_hbm3e_ctrl_rev2.v` via dlopen() of `libhbm_rev2_rtl_cosim.so`)
//
// Build targets (ZERO build-time coupling to Verilator headers):
//   1. Standalone Cycle-Stepped Non-Blocking GPU Trace Replay + Stage-2 Dumper:
//        g++ -O3 -std=c++17 -I/home/matt/compression/hbm_sys_sim/dram_cache_lazy
//            gpu_rev2_verilator_cosim.cpp -ldl -o gpu_rev2_verilator_cosim
//   2. Live Accel-Sim (hbm_cosim_abi.h) Shared Library Shim:
//        g++ -O3 -shared -fPIC -std=c++17 -DGPU_REV2_ACCELSIM_SHIM
//            -I/home/matt/compression/gpu_fullsys_sim
//            -I/home/matt/compression/hbm_sys_sim/dram_cache_lazy
//            gpu_rev2_verilator_cosim.cpp -ldl -o libgpu_rev2_verilator_accelsim.so
//
// Features:
//   - Exact REV2_RTL_COSIM_ABI.h dlopen() loader (dc_rev2_create/reset/can_push/
//     push_req/step/pop_resp/inflight_cnt/get_stats/reset_stats/trace_start/stop)
//   - cfg_gpu_flat_mode = 1 (512B-only flat + 2-bank 32KB DBC + 16KB MTC +
//     N_MSHR=16/8 non-blocking HUM + Idle-Tag 3-Wall Adaptive PT)
//   - Exact 512B block-aligned XOR PC hash: (blk512 ^ (blk512>>4) ^ (blk512>>8)) % n_pcs
//   - Strict Regime 1 (<=1024 GB/s stack codec BW) + Regime 2 (2.5 TB/s ref)
//   - Cycle-0 GPU Stage-2 Pin-Level Trace Dumpers (starts_from_reset=true!):
//       * win5_gpu_gemv_512b_active    (active 512B comp + 2-bank DBC + HUM)
//       * win6_gpu_sparse_idletag_pt   (HARD-ASSERTS 0.000% codec_clk_en!)
// =============================================================================
#include "REV2_RTL_COSIM_ABI.h"

#ifdef GPU_REV2_ACCELSIM_SHIM
#include "cosim/hbm_cosim_abi.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static constexpr const char *kDefaultRtlSo =
    "/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev2_rtl_cosim.so";

// Function pointer table loaded via dlopen()/dlsym() from libhbm_rev2_rtl_cosim.so
struct Rev2RtlApi {
  void *dl = nullptr;

  void *(*create)(uint32_t, uint8_t, uint8_t, uint16_t, uint16_t, uint16_t, uint32_t) = nullptr;
  void (*destroy)(void *) = nullptr;
  void (*reset)(void *, uint8_t, uint8_t, uint8_t) = nullptr;
  void (*set_chunk_mode_csr)(void *, uint8_t, uint8_t, uint8_t) = nullptr;
  void (*set_ctrl_cfgs)(void *, uint8_t, uint16_t, uint8_t, uint8_t, uint16_t) = nullptr;
  void (*set_gpu_cfgs)(void *, uint16_t, uint8_t) = nullptr;
  void (*set_gpu_pt_override)(void *, uint8_t) = nullptr;
  int (*can_push)(void *) = nullptr;
  int (*push_req)(void *, const Rev2RtlReq *) = nullptr;
  uint32_t (*step)(void *, uint32_t) = nullptr;
  int (*pop_resp)(void *, Rev2RtlResp *) = nullptr;
  uint32_t (*inflight_cnt)(void *) = nullptr;
  int (*access_blocking)(void *, const Rev2RtlReq *, Rev2RtlResp *) = nullptr;
  int (*get_stats)(void *, Rev2RtlStats *) = nullptr;
  void (*reset_stats)(void *) = nullptr;
  int (*trace_start)(void *, const char *, uint32_t) = nullptr;
  int (*trace_stop)(void *) = nullptr;
  // Optional Rev-3 ABI extensions (REV3_RTL_COSIM_ABI.h, 100% backwards-compatible with Rev-2 .so!)
  void (*rev3_set_codec_latencies)(void *, uint16_t, uint16_t) = nullptr;
  uint32_t (*rev3_get_max_active_cslots)(void *) = nullptr;

  template <typename Fn>
  bool load_sym(const char *name, Fn &out, bool required = true) {
    dlerror();
    void *sym = dlsym(dl, name);
    const char *err = dlerror();
    if (err || !sym) {
      if (required) {
        std::fprintf(stderr, "[GPU_REV2_COSIM] FATAL: dlsym(%s) failed: %s\n",
                     name, err ? err : "NULL");
      }
      return false;
    }
    out = reinterpret_cast<Fn>(sym);
    return true;
  }

  bool open(const std::string &so_path) {
    dl = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
      std::fprintf(stderr, "[GPU_REV2_COSIM] FATAL: dlopen(%s) failed: %s\n",
                   so_path.c_str(), dlerror());
      return false;
    }
    bool ok = true;
    ok &= load_sym("dc_rev2_create", create);
    ok &= load_sym("dc_rev2_destroy", destroy);
    ok &= load_sym("dc_rev2_reset", reset);
    ok &= load_sym("dc_rev2_set_chunk_mode_csr", set_chunk_mode_csr, false);
    ok &= load_sym("dc_rev2_set_ctrl_cfgs", set_ctrl_cfgs);
    load_sym("dc_rev2_set_gpu_cfgs", set_gpu_cfgs, false);
    load_sym("dc_rev2_set_gpu_pt_override", set_gpu_pt_override, false);
    ok &= load_sym("dc_rev2_can_push", can_push);
    ok &= load_sym("dc_rev2_push_req", push_req);
    ok &= load_sym("dc_rev2_step", step);
    ok &= load_sym("dc_rev2_pop_resp", pop_resp);
    ok &= load_sym("dc_rev2_inflight_cnt", inflight_cnt);
    load_sym("dc_rev2_access_blocking", access_blocking, false);
    ok &= load_sym("dc_rev2_get_stats", get_stats);
    ok &= load_sym("dc_rev2_reset_stats", reset_stats);
    ok &= load_sym("dc_rev2_trace_start", trace_start);
    ok &= load_sym("dc_rev2_trace_stop", trace_stop);
    load_sym("dc_rev3_set_codec_latencies", rev3_set_codec_latencies, false);
    load_sym("dc_rev3_get_max_active_cslots", rev3_get_max_active_cslots, false);
    return ok;
  }

  void close() {
    if (dl) {
      dlclose(dl);
      dl = nullptr;
    }
  }
};

static inline uint32_t xor_pc_hash_512b(uint64_t byte_addr, uint32_t n_pcs) {
  if (n_pcs <= 1u) return 0u;
  const uint64_t blk512 = byte_addr >> 9;
  const uint64_t xh = blk512 ^ (blk512 >> 4) ^ (blk512 >> 8);
  return static_cast<uint32_t>(xh % static_cast<uint64_t>(n_pcs));
}

// Hardware pc_hbm3e_nway_glue PC-local address translation: strip log2(n_pcs) PC-select bits
// and XOR-fold DBC set bits [3:0] with upper bits [10:7] so DBC sets never alias with pc_id!
static inline uint64_t pc_local_phys_addr(uint64_t byte_addr, uint32_t n_pcs) {
  if (n_pcs <= 1u) return byte_addr & ((1ULL << 46) - 1ULL);
  uint32_t pc_shift = 0u;
  while ((1u << pc_shift) < n_pcs && pc_shift < 5u) pc_shift++;
  const uint64_t blk_loc = (byte_addr >> (9u + pc_shift)) ^ ((byte_addr >> (16u + pc_shift)) & 0xFULL);
  return ((blk_loc << 9) | (byte_addr & 0x1FFULL)) & ((1ULL << 46) - 1ULL);
}

static inline uint8_t comp_bursts_for_cr(double cr) {
  cr = std::max(1.0, cr);
  uint32_t cb = static_cast<uint32_t>(std::ceil(16.0 / cr));
  return static_cast<uint8_t>(std::max<uint32_t>(1u, std::min<uint32_t>(16u, cb)));
}

// 6-bit req_id allocator (0..63) per PC for N_MSHR=32 non-blocking concurrency (zero ID collisions!)
struct ReqIdPool {
  uint64_t used_mask = 0ULL;
  uint8_t rr = 0u;

  bool has_free() const { return used_mask != ~0ULL; }

  int alloc() {
    for (uint32_t i = 0; i < 64u; ++i) {
      uint8_t id = static_cast<uint8_t>((rr + i) & 63u);
      if ((used_mask & (1ULL << id)) == 0ULL) {
        used_mask |= (1ULL << id);
        rr = static_cast<uint8_t>((id + 1u) & 63u);
        return static_cast<int>(id);
      }
    }
    return -1;
  }

  void release(uint8_t id) { used_mask &= ~(1ULL << (id & 63u)); }
};

struct Coalesce128Slot {
  bool valid = false;
  uint64_t line_128b = 0;
  uint64_t first_sm_cyc = 0;
  uint8_t is_write = 0;
  uint8_t sector_mask = 0;
  uint32_t cached_lat_cyc = 2;
  uint8_t cached_mtc_hit = 1;
  uint8_t cached_pt = 0;
  size_t q_pos = 0;
};

} // namespace

// =============================================================================
// PART A: LIVE ACCEL-SIM (hbm_cosim_abi.h) NON-BLOCKING VERILATOR SHIM
// =============================================================================
#ifdef GPU_REV2_ACCELSIM_SHIM

namespace {

static int env_int(const char *name, int def) {
  const char *v = std::getenv(name);
  return (v && *v) ? std::atoi(v) : def;
}

static double env_double(const char *name, double def) {
  const char *v = std::getenv(name);
  return (v && *v) ? std::atof(v) : def;
}

static std::string env_str(const char *name, const char *def) {
  const char *v = std::getenv(name);
  return (v && *v) ? std::string(v) : std::string(def);
}

struct AccelSimPc {
  void *rtl = nullptr;
  ReqIdPool id_pool{};
  uint64_t cur_ctrl_cyc = 0;
  uint64_t next_tag = 1;

  static constexpr size_t kCoalEntries = 256;
  std::array<Coalesce128Slot, kCoalEntries> coal{};
  size_t coal_rr = 0;

  // Map user_tag -> (req_id, issue_ctrl_cyc, is_write)
  struct InflightRec {
    uint8_t req_id = 0;
    uint64_t issue_cyc = 0;
    uint8_t is_wr = 0;
  };
  std::unordered_map<uint64_t, InflightRec> inflight;
};

struct AccelSimRev2Ctx {
  Rev2RtlApi api{};
  hbm_cosim_init_t cfg{};
  hbm_cosim_stats_t stats{};
  std::vector<AccelSimPc> pcs;

  std::string rtl_so = kDefaultRtlSo;
  uint8_t default_mode = 0; // 0 = GPU_PT (Idle-Tag 3-Wall starts safe PT), 1 = GPU_512B
  int regime = 1;           // 1 = Strict 1 TB/s, 2 = 2.5 TB/s ref
  uint32_t stack_quorum = 0; // 0 = disabled; >=1 = hold PT until >=stack_quorum PCs vote Comp
  bool quorum_released = false;
  std::vector<uint8_t> pc_votes_comp;
  double cr_512b = 1.4802;
  uint16_t codec_dec_cyc = 30;
  uint16_t codec_enc_cyc = 0; // 0 => equal to codec_dec_cyc; >0 => independent Rev-3 silicon-derived enc_cyc!
  uint16_t hbm_lat_cyc = 28;
  double ucie_ns = 4.0;
  double f_ctrl_ghz = 1.00;
  uint32_t n_sub = 1; // Address-interleaved sub-controllers/PC (e.g. N_sub=3 @ 0.4535 GHz = 1.3605 G-beats/s/PC)
  double codec_bw_cap_gbs = 0.0; // 0 = uncapped (exact prior behavior); >0 = explicit cycle-by-cycle per-PC 512B token-bucket cap!
  double core_ghz = 1.980;
  double total_slice_gbs = 99.392; // Exact h200_1stack_w64 2ch x 49.696 GB/s

  // Aggregate counters
  uint64_t l2_128b_reqs = 0;
  uint64_t log_bursts = 0;
  uint64_t coal_pt_bursts = 0;
  uint64_t dbc_hits = 0;
  uint64_t mtc_hits = 0;
  uint64_t resp_cnt = 0;
  uint64_t lat_cyc_sum = 0;
  uint64_t first_sm_cyc = UINT64_MAX;
  uint64_t last_sm_cyc = 0;

  void update_quorum(size_t pc_idx, uint8_t gpu_pt_active) {
    if (stack_quorum == 0 || !api.set_gpu_pt_override || default_mode != 0) return;
    if (pc_idx < pc_votes_comp.size()) pc_votes_comp[pc_idx] = (gpu_pt_active == 0u) ? 1u : 0u;
    uint32_t sum = 0;
    for (uint8_t v : pc_votes_comp) sum += v;
    if (!quorum_released && sum >= stack_quorum) {
      quorum_released = true;
      for (auto &p : pcs) api.set_gpu_pt_override(p.rtl, 0u);
    } else if (quorum_released && sum < stack_quorum) {
      quorum_released = false;
      for (auto &p : pcs) api.set_gpu_pt_override(p.rtl, 1u);
    }
  }

  void drain_ready(AccelSimPc &pc, size_t pc_idx) {
    Rev2RtlResp r{};
    while (api.pop_resp(pc.rtl, &r) > 0) {
      auto it = pc.inflight.find(r.user_tag);
      if (it != pc.inflight.end()) {
        pc.id_pool.release(it->second.req_id);
        pc.inflight.erase(it);
      } else {
        pc.id_pool.release(r.req_id);
      }
      resp_cnt++;
      lat_cyc_sum += r.lat_cyc;
      if (r.dbc_hit) dbc_hits++;
      if (r.mtc_hit) mtc_hits++;
      update_quorum(pc_idx, r.gpu_pt_active);
    }
  }
};

} // namespace

extern "C" {

void *hbm_cosim_create(const hbm_cosim_init_t *init) {
  if (!init || init->abi_version != HBM_COSIM_ABI_VERSION) return nullptr;
  auto *ctx = new AccelSimRev2Ctx();
  ctx->cfg = *init;
  ctx->rtl_so = env_str("HBM_REV2_RTL_SO", kDefaultRtlSo);
  if (!ctx->api.open(ctx->rtl_so)) {
    delete ctx;
    return nullptr;
  }

  ctx->default_mode = static_cast<uint8_t>(env_int("HBM_REV2_DEFAULT_MODE", 0));
  ctx->regime = env_int("HBM_REV2_REGIME", 1);
  ctx->cr_512b = env_double("HBM_REV2_CR_512B", 1.4802);
  ctx->codec_dec_cyc = static_cast<uint16_t>(std::max(1, env_int("HBM_REV2_DEC_CYC", 30)));
  ctx->hbm_lat_cyc = static_cast<uint16_t>(std::max(1, env_int("HBM_REV2_HBM_LAT_CYC", 28)));
  ctx->ucie_ns = env_double("HBM_REV2_UCIE_NS", 4.0);
  ctx->f_ctrl_ghz = std::max(0.1, init->f_ctrl_ghz);
  ctx->core_ghz = env_double("HBM_COMP_CORE_GHZ", 1.980);

  const uint32_t n_pcs = static_cast<uint32_t>(std::max(1, std::min(32, env_int("HBM_REV2_N_PCS", 8))));
  ctx->pcs.resize(n_pcs);
  ctx->pc_votes_comp.assign(n_pcs, 0u);
  ctx->stack_quorum = static_cast<uint32_t>(std::max(0, env_int("HBM_REV2_STACK_QUORUM", 0)));
  const uint8_t hbm_bw_inv = static_cast<uint8_t>(env_int("HBM_REV2_HBM_BW_INV_Q8", 26));
  const uint16_t bk_bw_inv = static_cast<uint16_t>(env_int("HBM_REV2_BK_BW_INV_Q8", 64));
  const uint16_t gpu_win = static_cast<uint16_t>(env_int("HBM_REV2_GPU_WIN", 0));
  const uint8_t gpu_warmup = static_cast<uint8_t>(env_int("HBM_REV2_GPU_WARMUP", 0));
  for (uint32_t i = 0; i < n_pcs; ++i) {
    // cfg_gpu_flat_mode = 1 (GPU 512B Flat + Idle-Tag 3-Wall)
    ctx->pcs[i].rtl = ctx->api.create(
        i, /*cfg_gpu_flat_mode=*/1u, ctx->default_mode,
        /*backing_bw_gbs=*/256u, /*backing_rtt_cyc=*/100u,
        ctx->codec_dec_cyc, static_cast<uint32_t>(init->seed + i * 131u));
    if (!ctx->pcs[i].rtl) {
      std::fprintf(stderr, "[GPU_REV2_COSIM] FATAL: dc_rev2_create(pc=%u) returned NULL\n", i);
      delete ctx;
      return nullptr;
    }
    if (ctx->api.set_gpu_cfgs && (gpu_win != 0 || gpu_warmup != 0)) {
      ctx->api.set_gpu_cfgs(ctx->pcs[i].rtl, gpu_win, gpu_warmup);
    }
    ctx->api.reset(ctx->pcs[i].rtl, /*cfg_gpu_flat_mode=*/1u, ctx->default_mode, /*prefill=*/0u);
    ctx->api.set_ctrl_cfgs(ctx->pcs[i].rtl, 0u, 0u, 0u, hbm_bw_inv, bk_bw_inv);
    if (ctx->stack_quorum > 0 && ctx->default_mode == 0 && ctx->api.set_gpu_pt_override) {
      ctx->api.set_gpu_pt_override(ctx->pcs[i].rtl, 1u);
    }
    ctx->api.reset_stats(ctx->pcs[i].rtl);
  }
  return ctx;
}

void hbm_cosim_destroy(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<AccelSimRev2Ctx *>(handle);

  // Drain any remaining in-flight responses cleanly before collecting final hardware stats
  Rev2RtlStats agg{};
  uint32_t hw_n_mshr = 0, hw_n_vbq = 0;
  for (auto &pc : ctx->pcs) {
    uint32_t guard = 0;
    while (ctx->api.inflight_cnt(pc.rtl) > 0 && guard < 4096u) {
      ctx->api.step(pc.rtl, 1u);
      pc.cur_ctrl_cyc++;
      ctx->drain_ready(pc, 0u);
      guard++;
    }
    Rev2RtlStats st{};
    ctx->api.get_stats(pc.rtl, &st);
    agg.total_cyc += st.total_cyc;
    agg.codec_clk_en_cyc += st.codec_clk_en_cyc;
    agg.icg_mshr_active_cyc += st.icg_mshr_active_cyc;
    agg.icg_vbq_active_cyc += st.icg_vbq_active_cyc;
    agg.icg_q4_active_cyc += st.icg_q4_active_cyc;
    agg.hbm_rd_bursts += st.hbm_rd_bursts;
    agg.hbm_wr_bursts += st.hbm_wr_bursts;
    agg.tag_hbm_rd_bursts += st.tag_hbm_rd_bursts;
    agg.dirty_dbc_hbm_wbs += st.dirty_dbc_hbm_wbs;
    agg.mshr_full_cyc += st.mshr_full_cyc;
    agg.vbq_full_cyc += st.vbq_full_cyc;
    agg.hum_overtake_cnt += st.hum_overtake_cnt;
    agg.gpu_pt_reqs += st.gpu_pt_reqs;
    agg.gpu_comp_reqs += st.gpu_comp_reqs;
    agg.gpu_idletag_promotes += st.gpu_idletag_promotes;
    agg.gpu_idletag_demotes += st.gpu_idletag_demotes;
    agg.rtl_timeouts += st.rtl_timeouts;
    hw_n_mshr = st.hw_n_mshr;
    hw_n_vbq = st.hw_n_vbq;
    ctx->api.destroy(pc.rtl);
  }
  ctx->api.close();

  const double tot_cyc = std::max(1.0, static_cast<double>(agg.total_cyc));
  const double codec_clk_en_pct = 100.0 * static_cast<double>(agg.codec_clk_en_cyc) / tot_cyc;
  const double icg_mshr_pct = 100.0 * static_cast<double>(agg.icg_mshr_active_cyc) / tot_cyc;
  const double icg_vbq_pct = 100.0 * static_cast<double>(agg.icg_vbq_active_cyc) / tot_cyc;
  const double icg_q4_pct = 100.0 * static_cast<double>(agg.icg_q4_active_cyc) / tot_cyc;
  const uint64_t phys_bursts = agg.hbm_rd_bursts + agg.hbm_wr_bursts + ctx->coal_pt_bursts;
  const double eff_amp = ctx->log_bursts > 0
                             ? static_cast<double>(phys_bursts) / static_cast<double>(ctx->log_bursts)
                             : 1.0;
  const double pt_tot = static_cast<double>(agg.gpu_pt_reqs + agg.gpu_comp_reqs);
  const double pt_pct = pt_tot > 0.0 ? (100.0 * static_cast<double>(agg.gpu_pt_reqs) / pt_tot) : 0.0;
  const double dbc_hit_pct = ctx->resp_cnt > 0
                                 ? (100.0 * static_cast<double>(ctx->dbc_hits) / static_cast<double>(ctx->resp_cnt))
                                 : 0.0;
  const double mtc_hit_pct = ctx->resp_cnt > 0
                                 ? (100.0 * static_cast<double>(ctx->mtc_hits) / static_cast<double>(ctx->resp_cnt))
                                 : 0.0;
  const double kernel_ns = (ctx->last_sm_cyc > ctx->first_sm_cyc)
                               ? static_cast<double>(ctx->last_sm_cyc - ctx->first_sm_cyc) / ctx->core_ghz
                               : 1.0;
  // Stack-equivalent codec BW scaled from active codec_clk_en duty (32 GB/s/PC * 32 PCs = 1024 GB/s R1)
  const double regime_mult = (ctx->regime == 2) ? 2.5 : 1.0;
  const double stack_codec_bw_gbs = std::min(1024.0 * regime_mult,
                                             (codec_clk_en_pct / 100.0) * 1024.0 * regime_mult);
  const double avg_lat_cyc = ctx->resp_cnt > 0
                                 ? static_cast<double>(ctx->lat_cyc_sum) / static_cast<double>(ctx->resp_cnt)
                                 : 0.0;

  std::fprintf(
      stderr,
      "[GPU_REV2_VERILATOR_ACCELSIM_TELEMETRY] {\"hw_n_mshr\":%u,\"hw_n_vbq\":%u,"
      "\"n_pcs\":%zu,\"regime\":%d,\"l2_128b_reqs\":%llu,\"resp_cnt\":%llu,"
      "\"total_ctrl_cyc\":%llu,\"codec_clk_en_cyc\":%llu,\"codec_clk_en_pct\":%.4f,"
      "\"icg_mshr_pct\":%.2f,\"icg_vbq_pct\":%.2f,\"icg_q4_pct\":%.2f,"
      "\"hbm_rd_bursts\":%llu,\"hbm_wr_bursts\":%llu,\"tag_hbm_rd_bursts\":%llu,"
      "\"eff_hbm_amp\":%.4f,\"dbc_hit_pct\":%.2f,\"mtc_hit_pct\":%.2f,"
      "\"pt_pct\":%.2f,\"gpu_pt_reqs\":%llu,\"gpu_comp_reqs\":%llu,"
      "\"gpu_idletag_promotes\":%llu,\"gpu_idletag_demotes\":%llu,"
      "\"dirty_dbc_hbm_wbs\":%llu,\"hum_overtake_cnt\":%llu,\"mshr_full_cyc\":%llu,"
      "\"vbq_full_cyc\":%llu,\"avg_rtl_lat_cyc\":%.2f,\"stack_codec_bw_gbs\":%.2f,"
      "\"kernel_ns\":%.1f,\"rtl_timeouts\":%llu}\n",
      hw_n_mshr, hw_n_vbq, ctx->pcs.size(), ctx->regime,
      static_cast<unsigned long long>(ctx->l2_128b_reqs),
      static_cast<unsigned long long>(ctx->resp_cnt),
      static_cast<unsigned long long>(agg.total_cyc),
      static_cast<unsigned long long>(agg.codec_clk_en_cyc), codec_clk_en_pct,
      icg_mshr_pct, icg_vbq_pct, icg_q4_pct,
      static_cast<unsigned long long>(agg.hbm_rd_bursts),
      static_cast<unsigned long long>(agg.hbm_wr_bursts),
      static_cast<unsigned long long>(agg.tag_hbm_rd_bursts),
      eff_amp, dbc_hit_pct, mtc_hit_pct, pt_pct,
      static_cast<unsigned long long>(agg.gpu_pt_reqs),
      static_cast<unsigned long long>(agg.gpu_comp_reqs),
      static_cast<unsigned long long>(agg.gpu_idletag_promotes),
      static_cast<unsigned long long>(agg.gpu_idletag_demotes),
      static_cast<unsigned long long>(agg.dirty_dbc_hbm_wbs),
      static_cast<unsigned long long>(agg.hum_overtake_cnt),
      static_cast<unsigned long long>(agg.mshr_full_cyc),
      static_cast<unsigned long long>(agg.vbq_full_cyc),
      avg_lat_cyc, stack_codec_bw_gbs, kernel_ns,
      static_cast<unsigned long long>(agg.rtl_timeouts));
  delete ctx;
}

void hbm_cosim_reset(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<AccelSimRev2Ctx *>(handle);
  ctx->stats = {};
  for (auto &pc : ctx->pcs) {
    ctx->api.reset(pc.rtl, 1u, ctx->default_mode, 0u);
    ctx->api.reset_stats(pc.rtl);
    pc.id_pool = {};
    pc.inflight.clear();
    pc.cur_ctrl_cyc = 0;
  }
}

void hbm_cosim_get_stats(void *handle, hbm_cosim_stats_t *stats) {
  if (!handle || !stats) return;
  *stats = static_cast<AccelSimRev2Ctx *>(handle)->stats;
}

int hbm_cosim_query_txn(void *handle, const hbm_cosim_req_t *req, hbm_cosim_resp_t *resp) {
  if (!handle || !req || !resp) return -1;
  auto *ctx = static_cast<AccelSimRev2Ctx *>(handle);
  std::memset(resp, 0, sizeof(*resp));

  const uint32_t ch = xor_pc_hash_512b(req->byte_addr, static_cast<uint32_t>(ctx->pcs.size()));
  AccelSimPc &pc = ctx->pcs[ch];

  if (req->host_cycle < ctx->first_sm_cyc) ctx->first_sm_cyc = req->host_cycle;
  if (req->host_cycle > ctx->last_sm_cyc) ctx->last_sm_cyc = req->host_cycle;

  const uint32_t log_b = std::max<uint32_t>(1u, (req->nbytes + 31u) / 32u);
  ctx->stats.total_txns++;
  if (req->is_write) ctx->stats.write_txns++;
  else ctx->stats.read_txns++;
  ctx->stats.total_logical_bursts += log_b;
  ctx->log_bursts += log_b;

  // Coalesce sibling 32B sectors of the same in-flight 128B GPU L2 line miss
  const uint64_t line_128b = req->byte_addr >> 7;
  const uint8_t sec_bit = static_cast<uint8_t>(1u << ((req->byte_addr >> 5) & 3u));
  for (auto &ce : pc.coal) {
    if (ce.valid && ce.line_128b == line_128b && ce.is_write == req->is_write &&
        req->host_cycle >= ce.first_sm_cyc && (req->host_cycle - ce.first_sm_cyc) <= 256 &&
        (ce.sector_mask & sec_bit) == 0) {
      ce.sector_mask |= sec_bit;
      resp->ctrl_delay_cycles = ce.cached_lat_cyc;
      resp->stall_cycles = 0u;
      resp->mtc_hit = ce.cached_mtc_hit;
      resp->passthrough = ce.cached_pt;
      resp->codec_clk_en = ce.cached_pt ? 0u : 1u;
      resp->phys_bursts = ce.cached_pt ? log_b : 0u;
      if (ce.cached_pt) ctx->coal_pt_bursts += log_b;
      return 0;
    }
  }

  ctx->l2_128b_reqs++;

  // Advance this PC's Verilated RTL clock to match host_cycle
  const uint64_t target_ctrl_cyc = static_cast<uint64_t>(
      std::llround(static_cast<double>(req->host_cycle) * (ctx->f_ctrl_ghz / ctx->core_ghz)));
  if (target_ctrl_cyc > pc.cur_ctrl_cyc) {
    uint64_t delta = std::min<uint64_t>(target_ctrl_cyc - pc.cur_ctrl_cyc, 2048u);
    ctx->api.step(pc.rtl, static_cast<uint32_t>(delta));
    pc.cur_ctrl_cyc += delta;
    ctx->drain_ready(pc, ch);
  }

  // Wait for non-blocking MSHR / host_req_ready if saturated (true RTL backpressure!)
  uint32_t bp_stall = 0;
  while ((!ctx->api.can_push(pc.rtl) || !pc.id_pool.has_free()) && bp_stall < 4096u) {
    ctx->api.step(pc.rtl, 1u);
    pc.cur_ctrl_cyc++;
    ctx->drain_ready(pc, ch);
    bp_stall++;
  }
  int rid = pc.id_pool.alloc();
  if (rid < 0) {
    resp->status = 1u;
    return -1;
  }

  const uint8_t comp_b = comp_bursts_for_cr(ctx->cr_512b);
  const uint64_t tag = pc.next_tag++;
  Rev2RtlReq rreq{};
  rreq.phys_addr = pc_local_phys_addr(req->byte_addr, static_cast<uint32_t>(ctx->pcs.size()));
  rreq.user_tag = tag;
  rreq.hbm_lat_cyc = ctx->hbm_lat_cyc;
  rreq.bk_lat_cyc = 0u;
  rreq.mlp_q4 = 192u; // 12.0 in Q4
  rreq.req_id = static_cast<uint8_t>(rid);
  rreq.is_wr = req->is_write ? 1u : 0u;
  rreq.is_zero = 0u;
  rreq.comp_bursts_512b = comp_b;
  rreq.is_gpu_128b = 1u;
  rreq.reserved[0] = static_cast<uint8_t>(std::max<uint32_t>(1u, std::min<uint32_t>(4u, log_b)));

  // Snapshot HBM bursts before push so we capture exact physical burst delta
  Rev2RtlStats st_before{};
  ctx->api.get_stats(pc.rtl, &st_before);

  int prc = ctx->api.push_req(pc.rtl, &rreq);
  if (prc != 0) {
    pc.id_pool.release(static_cast<uint8_t>(rid));
    resp->status = 2u;
    return -1;
  }
  pc.inflight[tag] = {static_cast<uint8_t>(rid), pc.cur_ctrl_cyc, rreq.is_wr};

  // Step 1 cycle to latch into frontend; check immediate fast-path completion (HUM/DBC/PT!)
  ctx->api.step(pc.rtl, 1u);
  pc.cur_ctrl_cyc++;
  bool found_this = false;
  Rev2RtlResp rresp{};
  Rev2RtlResp tmp{};
  while (ctx->api.pop_resp(pc.rtl, &tmp) > 0) {
    auto it = pc.inflight.find(tmp.user_tag);
    if (it != pc.inflight.end()) {
      pc.id_pool.release(it->second.req_id);
      pc.inflight.erase(it);
    } else {
      pc.id_pool.release(tmp.req_id);
    }
    ctx->resp_cnt++;
    ctx->lat_cyc_sum += tmp.lat_cyc;
    if (tmp.dbc_hit) ctx->dbc_hits++;
    if (tmp.mtc_hit) ctx->mtc_hits++;
    ctx->update_quorum(ch, tmp.gpu_pt_active);
    if (tmp.user_tag == tag) {
      rresp = tmp;
      found_this = true;
    }
  }

  // If this txn did not immediately return, step just until THIS tag returns (or short lookahead)
  // while keeping all sibling MSHRs concurrently active in flight!
  uint32_t wait_cyc = 0;
  while (!found_this && wait_cyc < 512u) {
    ctx->api.step(pc.rtl, 1u);
    pc.cur_ctrl_cyc++;
    wait_cyc++;
    while (ctx->api.pop_resp(pc.rtl, &tmp) > 0) {
      auto it = pc.inflight.find(tmp.user_tag);
      if (it != pc.inflight.end()) {
        pc.id_pool.release(it->second.req_id);
        pc.inflight.erase(it);
      } else {
        pc.id_pool.release(tmp.req_id);
      }
      ctx->resp_cnt++;
      ctx->lat_cyc_sum += tmp.lat_cyc;
      if (tmp.dbc_hit) ctx->dbc_hits++;
      if (tmp.mtc_hit) ctx->mtc_hits++;
      if (tmp.user_tag == tag) {
        rresp = tmp;
        found_this = true;
      }
    }
  }

  Rev2RtlStats st_after{};
  ctx->api.get_stats(pc.rtl, &st_after);
  const uint64_t delta_bursts =
      (st_after.hbm_rd_bursts + st_after.hbm_wr_bursts) -
      (st_before.hbm_rd_bursts + st_before.hbm_wr_bursts);
  const bool is_pt = found_this ? (rresp.gpu_pt_active != 0 || rresp.hit_type == 5u) : false;
  const uint32_t rtl_lat = found_this ? std::max<uint32_t>(1u, rresp.lat_cyc) : (ctx->codec_dec_cyc + 8u);
  const uint32_t ucie_cyc = (!is_pt && ctx->ucie_ns > 0.0)
                                ? static_cast<uint32_t>(std::llround(ctx->ucie_ns * ctx->f_ctrl_ghz))
                                : 0u;
  // Accel-Sim (dramid@9) already adds its own JEDEC HBM3E bank latency, so ctrl_delay_cycles
  // is strictly controller-side overhead (subtracting mock hbm_lat_cyc when HBM was accessed).
  const uint32_t ctrl_delta = is_pt
                                  ? 1u
                                  : ((found_this && rresp.dbc_hit)
                                         ? std::max<uint32_t>(1u, rtl_lat)
                                         : ((rtl_lat > ctx->hbm_lat_cyc) ? (rtl_lat - ctx->hbm_lat_cyc) : 2u));

  resp->ctrl_delay_cycles = ctrl_delta + bp_stall + ucie_cyc;
  resp->stall_cycles = 0u; // Non-blocking Rev-2: never HoL-freeze sibling PCs!
  resp->phys_bursts = is_pt ? log_b
                            : (found_this && rresp.dbc_hit ? 0u
                                                           : static_cast<uint32_t>(std::min<uint64_t>(64u, delta_bursts > 0 ? delta_bursts : comp_b)));
  resp->mtc_hit = found_this ? rresp.mtc_hit : 0u;
  resp->passthrough = is_pt ? 1u : 0u;
  resp->codec_clk_en = (st_after.codec_clk_en_cyc > st_before.codec_clk_en_cyc) ? 1u : 0u;
  resp->status = (st_after.rtl_timeouts > 0) ? 3u : 0u;

  auto &cslot = pc.coal[pc.coal_rr];
  pc.coal_rr = (pc.coal_rr + 1) % AccelSimPc::kCoalEntries;
  cslot = {true, line_128b, req->host_cycle, req->is_write, sec_bit,
           resp->ctrl_delay_cycles, resp->mtc_hit, resp->passthrough, 0u};
  return 0;
}

} // extern "C"

#else
// =============================================================================
// PART B: STANDALONE CYCLE-STEPPED NON-BLOCKING GPU VERILATOR DRIVER +
//         CYCLE-0 STAGE-2 PIN-LEVEL TRACE DUMPER (win5 & win6)
// =============================================================================

struct __attribute__((packed)) GpuL2MissRec {
  uint64_t byte_addr;
  uint32_t sm_cyc;
  uint16_t nbytes;
  uint8_t pc;
  uint8_t is_write;
};
static_assert(sizeof(GpuL2MissRec) == 16, "GpuL2MissRec must be 16 bytes");

struct DriverOpts {
  std::string rtl_so = kDefaultRtlSo;
  std::string trace_path;
  std::string stage2_dump_base; // non-empty => cycle-0 Stage-2 trace dump mode!
  std::string stage2_win_name;  // win5_gpu_gemv_512b_active | win6_gpu_sparse_idletag_pt
  uint32_t stage2_max_cyc = 2000;
  bool assert_zero_codec_clk = false;
  bool stage2_force_pt = false;
  bool stage2_pad_idle = false;
  uint32_t trace_start_req = 0;
  uint32_t n_pcs = 8;
  uint8_t default_mode = 0; // 0 = GPU_PT (Idle-Tag 3-Wall starts PT), 1 = GPU_512B (active comp)
  int regime = 1;           // 1 = Strict 1 TB/s, 2 = R2 (default 2.5 TB/s ref or --regime2-mult 1.50)
  double regime2_mult = 2.5;
  double cr_512b = 1.4802;
  uint16_t codec_dec_cyc = 30;
  uint16_t codec_enc_cyc = 0; // 0 => equal to codec_dec_cyc; >0 => independent Rev-3 silicon-derived enc_cyc!
  uint16_t hbm_lat_cyc = 28;
  double ucie_ns = 4.0;
  double f_ctrl_ghz = 1.00;
  uint32_t n_sub = 1; // Address-interleaved sub-controllers/PC (e.g. N_sub=3 @ 0.4535 GHz = 1.3605 G-beats/s/PC)
  double codec_bw_cap_gbs = 0.0; // 0 = uncapped (exact prior behavior); >0 = explicit cycle-by-cycle per-PC 512B token-bucket cap!
  double core_ghz = 1.980;
  double uncomp_cycles = 27547.0;
  double uncomp_bw_util = 0.80;
  uint32_t max_reqs = 0; // 0 = full trace
  uint8_t gpu_warmup = 0;    // 0 = RTL default (64); 48 for locked Pre-RTL parity
  uint16_t gpu_win = 0;      // 0 = RTL default (384); 160 for locked Pre-RTL parity
  uint32_t stack_quorum = 0; // 0 = disabled; 7 = hold cfg_passthrough_all until >=7/8 PCs vote Comp
  uint8_t hbm_bw_inv_q8 = 26;
  uint8_t bk_bw_inv_q8 = 64;
  uint32_t seed = 42;
};

struct PcDriver {
  void *rtl = nullptr;
  ReqIdPool id_pool{};
  std::vector<GpuL2MissRec> queue;
  std::vector<uint8_t> queue_sec_b;
  size_t q_idx = 0;
  uint64_t next_tag = 1;
  uint64_t log_bursts = 0;
  uint64_t base_bursts = 0;
  uint64_t coalesced_reqs = 0;
  uint64_t pushed_reqs = 0;
  uint64_t completed_reqs = 0;
  uint64_t dbc_hits = 0;
  uint64_t mtc_hits = 0;
  uint64_t cwf_served = 0;
  uint64_t comp_wr_ops = 0;
  uint64_t coalesced_mshr = 0;
  uint64_t lat_cyc_sum = 0;
  uint64_t push_bp_cyc = 0;

  // Cycle-by-cycle per-PC 512B codec-lane token-bucket rate limiter state
  int64_t codec_tb_last_cyc = 0;
  double codec_tb_tokens_bytes = 512.0; // Single 512B block pipeline register (zero multi-block smoothing!)
  double codec_q_stall_ns_sum = 0.0;
  double codec_q_stall_ns_max = 0.0;
  uint64_t codec_q_stall_ops = 0;
  uint64_t codec_tb_ops = 0;
  double last_codec_arr_ns = 0.0;
  double last_codec_done_ns = 0.0;
  uint64_t prev_dirty_wbs = 0;

  static constexpr size_t kCoalEntries = 256;
  std::array<Coalesce128Slot, kCoalEntries> coal{};
  size_t coal_rr = 0;

  std::unordered_map<uint64_t, uint8_t> tag_to_rid;
  std::unordered_map<uint64_t, double> tag_to_arr_ns;
  std::vector<double> pc_codec_arr_ns;
};

static void print_usage(const char *argv0) {
  std::fprintf(stderr,
               "Usage: %s --trace <file.bin> [options]\n"
               "  --rtl-so <path>               Path to libhbm_rev2_rtl_cosim.so\n"
               "  --n-pcs <N>                   HBM3E pseudo-channels (default 8; 1 for Stage-2 dump)\n"
               "  --default-mode <0|1>          0=GPU_PT (Idle-Tag 3-Wall), 1=GPU_512B active\n"
               "  --regime <1|2>                1=Strict 1 TB/s, 2=2.5 TB/s ref\n"
               "  --cr-512b <float>             True 512B compression ratio (default 1.4802)\n"
               "  --codec-dec-cyc <int>         512B decode cycles @ f_ctrl (U0=14, D2=30)\n"
               "  --hbm-lat-cyc <int>           HBM3E bank latency in ctrl cycles (default 28)\n"
               "  --ucie-ns <float>             UCIe chiplet RT latency ns (U0=0, D2=4)\n"
               "  --f-ctrl-ghz <float>          Controller clock GHz (default 1.00)\n"
               "  --uncomp-cycles <float>       Uncompressed SM90 baseline cycles\n"
               "  --uncomp-bw-util <float>      Uncompressed HBM BW utilization\n"
               "  --max-reqs <N>                Optional max 128B requests (0=all)\n"
               "  --stage2-dump-base <path>     Enable cycle-0 Stage-2 pin dump (starts_from_reset=true!)\n"
               "  --stage2-win-name <name>      win5_gpu_gemv_512b_active | win6_gpu_sparse_idletag_pt\n"
               "  --stage2-max-cyc <N>          Stage-2 dump cycle cap (default 2000)\n"
               "  --assert-zero-codec-clk       Hard-assert codec_clk_en_cyc == 0 (for win6!)\n",
               argv0);
}

int main(int argc, char **argv) {
  DriverOpts opt;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--help" || k == "-h") {
      print_usage(argv[0]);
      return 0;
    } else if (k == "--assert-zero-codec-clk") {
      opt.assert_zero_codec_clk = true;
    } else if (k == "--stage2-force-pt") {
      opt.stage2_force_pt = true;
    } else if (k == "--stage2-pad-idle") {
      opt.stage2_pad_idle = true;
    } else if (i + 1 < argc) {
      std::string v = argv[++i];
      if (k == "--rtl-so") opt.rtl_so = v;
      else if (k == "--trace") opt.trace_path = v;
      else if (k == "--stage2-dump-base") opt.stage2_dump_base = v;
      else if (k == "--stage2-win-name") opt.stage2_win_name = v;
      else if (k == "--stage2-max-cyc") opt.stage2_max_cyc = static_cast<uint32_t>(std::atoi(v.c_str()));
      else if (k == "--trace-start-req") opt.trace_start_req = static_cast<uint32_t>(std::max(0, std::atoi(v.c_str())));
      else if (k == "--n-pcs") opt.n_pcs = static_cast<uint32_t>(std::max(1, std::atoi(v.c_str())));
      else if (k == "--default-mode") opt.default_mode = static_cast<uint8_t>(std::atoi(v.c_str()));
      else if (k == "--regime") opt.regime = std::atoi(v.c_str());
      else if (k == "--regime2-mult") opt.regime2_mult = std::max(1.0, std::atof(v.c_str()));
      else if (k == "--cr-512b") opt.cr_512b = std::atof(v.c_str());
      else if (k == "--codec-dec-cyc") opt.codec_dec_cyc = static_cast<uint16_t>(std::max(1, std::atoi(v.c_str())));
      else if (k == "--codec-enc-cyc") opt.codec_enc_cyc = static_cast<uint16_t>(std::max(0, std::atoi(v.c_str())));
      else if (k == "--hbm-lat-cyc") opt.hbm_lat_cyc = static_cast<uint16_t>(std::max(1, std::atoi(v.c_str())));
      else if (k == "--ucie-ns") opt.ucie_ns = std::atof(v.c_str());
      else if (k == "--f-ctrl-ghz") opt.f_ctrl_ghz = std::max(0.05, std::atof(v.c_str()));
      else if (k == "--n-sub") opt.n_sub = static_cast<uint32_t>(std::max(1, std::atoi(v.c_str())));
      else if (k == "--codec-bw-cap-gbs") opt.codec_bw_cap_gbs = std::max(0.0, std::atof(v.c_str()));
      else if (k == "--uncomp-cycles") opt.uncomp_cycles = std::atof(v.c_str());
      else if (k == "--uncomp-bw-util") opt.uncomp_bw_util = std::atof(v.c_str());
      else if (k == "--max-reqs") opt.max_reqs = static_cast<uint32_t>(std::atoi(v.c_str()));
      else if (k == "--gpu-warmup") opt.gpu_warmup = static_cast<uint8_t>(std::atoi(v.c_str()));
      else if (k == "--gpu-win") opt.gpu_win = static_cast<uint16_t>(std::atoi(v.c_str()));
      else if (k == "--stack-quorum") opt.stack_quorum = static_cast<uint32_t>(std::max(0, std::atoi(v.c_str())));
      else if (k == "--hbm-bw-inv-q8") opt.hbm_bw_inv_q8 = static_cast<uint8_t>(std::atoi(v.c_str()));
      else if (k == "--bk-bw-inv-q8") opt.bk_bw_inv_q8 = static_cast<uint8_t>(std::atoi(v.c_str()));
      else if (k == "--seed") opt.seed = static_cast<uint32_t>(std::atoi(v.c_str()));
    }
  }

  if (opt.trace_path.empty()) {
    print_usage(argv[0]);
    return 1;
  }

  // Load real binary GPU L2-miss trace
  std::ifstream ifs(opt.trace_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::fprintf(stderr, "[GPU_REV2_COSIM] FATAL: failed to open trace %s\n", opt.trace_path.c_str());
    return 1;
  }
  const size_t n_recs = static_cast<size_t>(ifs.tellg()) / sizeof(GpuL2MissRec);
  std::vector<GpuL2MissRec> recs(n_recs);
  ifs.seekg(0, std::ios::beg);
  if (n_recs > 0) {
    ifs.read(reinterpret_cast<char *>(recs.data()),
             static_cast<std::streamsize>(n_recs * sizeof(GpuL2MissRec)));
  }

  // Dynamically load libhbm_rev2_rtl_cosim.so via dlopen()
  Rev2RtlApi api;
  if (!api.open(opt.rtl_so)) {
    return 2;
  }

  const bool is_stage2_dump = !opt.stage2_dump_base.empty();
  const uint32_t n_pcs = is_stage2_dump ? 1u : opt.n_pcs;
  std::vector<PcDriver> pcs(n_pcs);

  // Distribute trace records across n_pcs using exact 512B block-aligned XOR PC hash
  // + 128B L2-miss sector coalescing
  const size_t start_idx = std::min<size_t>(opt.trace_start_req, recs.size());
  uint64_t total_log_bursts = 0;
  uint32_t kept_128b = 0;
  for (size_t ridx = start_idx; ridx < recs.size(); ++ridx) {
    const auto &r = recs[ridx];
    const uint32_t ch = is_stage2_dump ? 0u : xor_pc_hash_512b(r.byte_addr, n_pcs);
    auto &pc = pcs[ch];
    const uint32_t lb = std::max<uint32_t>(1u, (static_cast<uint32_t>(r.nbytes) + 31u) / 32u);
    total_log_bursts += lb;
    pc.log_bursts += lb;
    pc.base_bursts += lb;

    const uint64_t line_128b = r.byte_addr >> 7;
    const uint8_t sec_bit = static_cast<uint8_t>(1u << ((r.byte_addr >> 5) & 3u));
    bool coalesced = false;
    for (auto &ce : pc.coal) {
      if (ce.valid && ce.line_128b == line_128b && ce.is_write == r.is_write &&
          r.sm_cyc >= ce.first_sm_cyc && (r.sm_cyc - ce.first_sm_cyc) <= 256 &&
          (ce.sector_mask & sec_bit) == 0) {
        ce.sector_mask |= sec_bit;
        if (ce.q_pos < pc.queue_sec_b.size()) {
          pc.queue_sec_b[ce.q_pos] = static_cast<uint8_t>(
              std::min<uint32_t>(4u, static_cast<uint32_t>(pc.queue_sec_b[ce.q_pos]) + lb));
        }
        pc.coalesced_reqs++;
        coalesced = true;
        break;
      }
    }
    if (coalesced) continue;

    const size_t q_pos = pc.queue.size();
    auto &cslot = pc.coal[pc.coal_rr];
    pc.coal_rr = (pc.coal_rr + 1) % PcDriver::kCoalEntries;
    cslot = {true, line_128b, r.sm_cyc, r.is_write, sec_bit, 2u, 1u, 0u, q_pos};

    pc.queue.push_back(r);
    pc.queue_sec_b.push_back(static_cast<uint8_t>(std::max<uint32_t>(1u, std::min<uint32_t>(4u, lb))));
    kept_128b++;
    if (opt.max_reqs > 0 && kept_128b >= opt.max_reqs) break;
  }

  // Create & reset real Verilated pc_hbm3e_ctrl_rev2 instances (cfg_gpu_flat_mode = 1!)
  for (uint32_t i = 0; i < n_pcs; ++i) {
    pcs[i].rtl = api.create(
        i, /*cfg_gpu_flat_mode=*/1u, opt.default_mode,
        /*backing_bw_gbs=*/256u, /*backing_rtt_cyc=*/100u,
        opt.codec_dec_cyc, opt.seed + i * 131u);
    if (!pcs[i].rtl) {
      std::fprintf(stderr, "[GPU_REV2_COSIM] FATAL: dc_rev2_create(pc=%u) failed\n", i);
      return 3;
    }
    if (is_stage2_dump && i == 0) {
      // EXACT REV2_RTL_COSIM_ABI.h contract: call dc_rev2_trace_start() RIGHT BEFORE dc_rev2_reset()!
      int trc = api.trace_start(pcs[i].rtl, opt.stage2_dump_base.c_str(), opt.stage2_max_cyc);
      if (trc != 0) {
        std::fprintf(stderr, "[GPU_REV2_COSIM] FATAL: dc_rev2_trace_start(%s) failed rc=%d\n",
                     opt.stage2_dump_base.c_str(), trc);
        return 4;
      }
    }
    if (api.set_gpu_cfgs && (opt.gpu_win != 0 || opt.gpu_warmup != 0)) {
      api.set_gpu_cfgs(pcs[i].rtl, opt.gpu_win, opt.gpu_warmup);
    }
    api.reset(pcs[i].rtl, /*cfg_gpu_flat_mode=*/1u, opt.default_mode, /*prefill=*/0u);
    api.set_ctrl_cfgs(pcs[i].rtl, 0u, 0u, 0u, opt.hbm_bw_inv_q8, opt.bk_bw_inv_q8);
    if (api.rev3_set_codec_latencies) {
      const uint16_t eff_enc_cyc = (opt.codec_enc_cyc > 0) ? opt.codec_enc_cyc : opt.codec_dec_cyc;
      api.rev3_set_codec_latencies(pcs[i].rtl, eff_enc_cyc, opt.codec_dec_cyc);
    }
    if (is_stage2_dump && opt.stage2_force_pt && api.set_gpu_pt_override) {
      api.set_gpu_pt_override(pcs[i].rtl, 1u);
    } else if (!is_stage2_dump && opt.stack_quorum > 0 && opt.default_mode == 0 && api.set_gpu_pt_override) {
      api.set_gpu_pt_override(pcs[i].rtl, 1u);
    }
    api.reset_stats(pcs[i].rtl);
  }
  std::vector<uint8_t> pc_votes_comp(n_pcs, 0u);
  bool quorum_released = false;

  // Non-blocking cycle-stepped replay across all PCs in true RTL clock cycles!
  const uint8_t comp_b = comp_bursts_for_cr(opt.cr_512b);
  const double sm_to_ctrl = opt.f_ctrl_ghz / opt.core_ghz;
  const uint64_t base_sm_cyc = (start_idx < recs.size()) ? recs[start_idx].sm_cyc : 0u;
  uint64_t sim_ctrl_cyc = 0;
  const uint64_t max_guard_cyc = is_stage2_dump ? opt.stage2_max_cyc : 20000000ULL;

  // Cycle-by-cycle per-PC 512B codec-lane token-bucket rate limiter (active when --codec-bw-cap-gbs > 0)
  const double tb_total_slice_hbm_gbs = 99.392;
  const double tb_per_pc_hbm_gbs = tb_total_slice_hbm_gbs / static_cast<double>(n_pcs);
  const double tb_cap_mult = (opt.codec_bw_cap_gbs > 0.0) ? (opt.codec_bw_cap_gbs / 1000.0) : 0.0;
  const double tb_per_pc_codec_gbs = tb_per_pc_hbm_gbs * tb_cap_mult;
  const double tb_bytes_per_ctrl_cyc_pc = (opt.codec_bw_cap_gbs > 0.0) ? (tb_per_pc_codec_gbs / opt.f_ctrl_ghz) : 0.0;
  std::vector<double> codec_demand_ts;
  std::vector<double> codec_grant_ts;
  codec_demand_ts.reserve(recs.size() / 4 + 64);
  codec_grant_ts.reserve(recs.size() / 4 + 64);

  // Record real H200 GPU nanosecond arrival timestamp per 512B codec op (eliminates 1-sub-ctrl Verilator time dilation!)
  auto record_codec_op_ns = [&](PcDriver &pcr, uint64_t user_tag, uint32_t resp_lat_cyc) {
    double base_arr_ns = 0.0;
    auto it_t = pcr.tag_to_arr_ns.find(user_tag);
    if (it_t != pcr.tag_to_arr_ns.end()) {
      base_arr_ns = it_t->second;
    } else {
      base_arr_ns = static_cast<double>(sim_ctrl_cyc) / opt.f_ctrl_ghz;
    }
    const double t_real_ns = base_arr_ns + static_cast<double>(resp_lat_cyc) / opt.f_ctrl_ghz;
    pcr.pc_codec_arr_ns.push_back(t_real_ns);
  };

  auto run_pc_token_bucket = [&](PcDriver &pcr) {
    if (pcr.pc_codec_arr_ns.empty()) return;
    std::sort(pcr.pc_codec_arr_ns.begin(), pcr.pc_codec_arr_ns.end());
    for (double arr_ns : pcr.pc_codec_arr_ns) {
      pcr.codec_tb_ops++;
      codec_demand_ts.push_back(arr_ns);
      if (opt.codec_bw_cap_gbs <= 0.0) {
        codec_grant_ts.push_back(arr_ns);
        pcr.last_codec_arr_ns = std::max(pcr.last_codec_arr_ns, arr_ns);
        pcr.last_codec_done_ns = std::max(pcr.last_codec_done_ns, arr_ns);
        continue;
      }
      const int64_t ac = static_cast<int64_t>(std::floor(arr_ns * opt.f_ctrl_ghz));
      if (ac > pcr.codec_tb_last_cyc) {
        const double refill = static_cast<double>(ac - pcr.codec_tb_last_cyc) * tb_bytes_per_ctrl_cyc_pc;
        pcr.codec_tb_tokens_bytes = std::min(512.0, pcr.codec_tb_tokens_bytes + refill);
        pcr.codec_tb_last_cyc = ac;
      }
      int64_t wait_cyc = 0;
      if (pcr.codec_tb_tokens_bytes < 512.0) {
        const double deficit = 512.0 - pcr.codec_tb_tokens_bytes;
        wait_cyc = static_cast<int64_t>(std::ceil(deficit / std::max(1e-9, tb_bytes_per_ctrl_cyc_pc)));
        pcr.codec_tb_last_cyc += wait_cyc;
        pcr.codec_tb_tokens_bytes = std::min(
            512.0, pcr.codec_tb_tokens_bytes + static_cast<double>(wait_cyc) * tb_bytes_per_ctrl_cyc_pc);
      }
      pcr.codec_tb_tokens_bytes -= 512.0;
      const double grant_ns = static_cast<double>(pcr.codec_tb_last_cyc) / opt.f_ctrl_ghz;
      const double q_stall_ns = std::max(0.0, grant_ns - arr_ns);
      if (q_stall_ns > 1e-6) {
        pcr.codec_q_stall_ops++;
        pcr.codec_q_stall_ns_sum += q_stall_ns;
        pcr.codec_q_stall_ns_max = std::max(pcr.codec_q_stall_ns_max, q_stall_ns);
      }
      codec_grant_ts.push_back(grant_ns);
      pcr.last_codec_arr_ns = std::max(pcr.last_codec_arr_ns, arr_ns);
      pcr.last_codec_done_ns = std::max(pcr.last_codec_done_ns, grant_ns + 512.0 / std::max(1e-9, tb_per_pc_codec_gbs));
    }
  };

  auto all_done = [&]() -> bool {
    if (is_stage2_dump && opt.stage2_pad_idle) return false;
    for (uint32_t i = 0; i < n_pcs; ++i) {
      if (pcs[i].q_idx < pcs[i].queue.size()) return false;
      if (api.inflight_cnt(pcs[i].rtl) > 0) return false;
    }
    return true;
  };

  while (!all_done() && sim_ctrl_cyc < max_guard_cyc) {
    for (uint32_t i = 0; i < n_pcs; ++i) {
      auto &pc = pcs[i];
      // Pop any ready out-of-order responses first (frees req_id & MSHR slots immediately!)
      Rev2RtlResp resp{};
      while (api.pop_resp(pc.rtl, &resp) > 0) {
        auto it = pc.tag_to_rid.find(resp.user_tag);
        if (it != pc.tag_to_rid.end()) {
          pc.id_pool.release(it->second);
          pc.tag_to_rid.erase(it);
        } else {
          pc.id_pool.release(resp.req_id);
        }
        pc.completed_reqs++;
        pc.lat_cyc_sum += resp.lat_cyc;
        if (resp.dbc_hit) pc.dbc_hits++;
        if (resp.mtc_hit) pc.mtc_hits++;
        if (resp.cwf_served) {
          pc.cwf_served++;
          record_codec_op_ns(pc, resp.user_tag, resp.lat_cyc);
        } else if (resp.active_mode == 1u && !resp.dbc_hit && !resp.coalesced && !resp.gpu_pt_active) {
          pc.comp_wr_ops++;
          record_codec_op_ns(pc, resp.user_tag, resp.lat_cyc);
        }
        pc.tag_to_arr_ns.erase(resp.user_tag);
        if (resp.coalesced) pc.coalesced_mshr++;
        pc_votes_comp[i] = (resp.gpu_pt_active == 0u) ? 1u : 0u;
      }

      if (!is_stage2_dump && opt.stack_quorum > 0 && opt.default_mode == 0 && api.set_gpu_pt_override) {
        uint32_t vsum = 0;
        for (uint8_t v : pc_votes_comp) vsum += v;
        if (!quorum_released && vsum >= opt.stack_quorum) {
          quorum_released = true;
          for (uint32_t j = 0; j < n_pcs; ++j) api.set_gpu_pt_override(pcs[j].rtl, 0u);
        } else if (quorum_released && vsum < opt.stack_quorum) {
          quorum_released = false;
          for (uint32_t j = 0; j < n_pcs; ++j) api.set_gpu_pt_override(pcs[j].rtl, 1u);
        }
      }

      // Push ready GPU request if arrival cycle reached AND RTL host_req_ready==1!
      if (pc.q_idx < pc.queue.size()) {
        const auto &rec = pc.queue[pc.q_idx];
        uint64_t arr_ctrl = static_cast<uint64_t>(
            std::llround(static_cast<double>(rec.sm_cyc >= base_sm_cyc ? (rec.sm_cyc - base_sm_cyc) : 0u) * sm_to_ctrl));
        // For Stage-2 dumps, pace requests briskly (with real trace gaps clamped <= 4 cyc) so
        // 2,000-cycle windows capture rich back-to-back activity + idle bubbles!
        if (is_stage2_dump && arr_ctrl > sim_ctrl_cyc + 4u) {
          arr_ctrl = sim_ctrl_cyc;
        }
        if (sim_ctrl_cyc >= arr_ctrl) {
          if (api.can_push(pc.rtl) && pc.id_pool.has_free()) {
            int rid = pc.id_pool.alloc();
            uint64_t tag = pc.next_tag++;
            Rev2RtlReq rreq{};
            rreq.phys_addr = pc_local_phys_addr(rec.byte_addr, n_pcs);
            rreq.user_tag = tag;
            rreq.hbm_lat_cyc = opt.hbm_lat_cyc;
            rreq.bk_lat_cyc = 0u;
            rreq.mlp_q4 = 192u; // 12.0 in Q4
            rreq.req_id = static_cast<uint8_t>(rid);
            rreq.is_wr = rec.is_write ? 1u : 0u;
            rreq.is_zero = 0u;
            rreq.comp_bursts_512b = comp_b;
            rreq.is_gpu_128b = 1u;
            rreq.reserved[0] = (pc.q_idx < pc.queue_sec_b.size()) ? pc.queue_sec_b[pc.q_idx] : 4u;
            if (api.push_req(pc.rtl, &rreq) == 0) {
              pc.tag_to_rid[tag] = static_cast<uint8_t>(rid);
              pc.tag_to_arr_ns[tag] = static_cast<double>(rec.sm_cyc >= base_sm_cyc ? (rec.sm_cyc - base_sm_cyc) : 0u) / opt.core_ghz;
              pc.pushed_reqs++;
              pc.q_idx++;
            } else {
              pc.id_pool.release(static_cast<uint8_t>(rid));
              pc.push_bp_cyc++;
            }
          } else {
            pc.push_bp_cyc++;
          }
        }
      }

      // Step Verilated pc_hbm3e_ctrl_rev2 by 1 exact hardware cycle!
      api.step(pc.rtl, 1u);
    }
    sim_ctrl_cyc++;
  }

  // Final pop drain: ensure any response emitted on the exact final step cycle is counted!
  for (uint32_t i = 0; i < n_pcs; ++i) {
    auto &pc = pcs[i];
    Rev2RtlResp resp{};
    while (api.pop_resp(pc.rtl, &resp) > 0) {
      auto it = pc.tag_to_rid.find(resp.user_tag);
      if (it != pc.tag_to_rid.end()) {
        pc.id_pool.release(it->second);
        pc.tag_to_rid.erase(it);
      } else {
        pc.id_pool.release(resp.req_id);
      }
      pc.completed_reqs++;
      pc.lat_cyc_sum += resp.lat_cyc;
      if (resp.dbc_hit) pc.dbc_hits++;
      if (resp.mtc_hit) pc.mtc_hits++;
      if (resp.cwf_served) {
        pc.cwf_served++;
        record_codec_op_ns(pc, resp.user_tag, resp.lat_cyc);
      } else if (resp.active_mode == 1u && !resp.dbc_hit && !resp.coalesced && !resp.gpu_pt_active) {
        pc.comp_wr_ops++;
        record_codec_op_ns(pc, resp.user_tag, resp.lat_cyc);
      }
      pc.tag_to_arr_ns.erase(resp.user_tag);
      if (resp.coalesced) pc.coalesced_mshr++;
    }
  }

  // Stop Stage-2 trace dumper before collecting final stats
  if (is_stage2_dump) {
    api.trace_stop(pcs[0].rtl);
  }

  // Aggregate exact Verilator hardware counters across all PCs
  Rev2RtlStats agg{};
  uint64_t max_base_b = 0, max_phys_b = 0, max_log_b = 0, max_pc_codec_ops = 0;
  uint64_t total_pushed = 0, total_completed = 0, total_dbc_hits = 0, total_mtc_hits = 0;
  uint64_t total_cwf = 0, total_codec_ops = 0, total_mshr_coal = 0, total_lat_cyc = 0, total_bp_cyc = 0;
  uint64_t total_codec_q_stall_ops = 0;
  double sum_codec_q_stall_ns = 0.0, max_codec_q_stall_ns = 0.0, max_codec_tail_ns = 0.0;
  uint32_t hw_n_mshr = 0, hw_n_vbq = 0, rev3_max_active_cslots = 0;

  for (uint32_t i = 0; i < n_pcs; ++i) {
    Rev2RtlStats st{};
    api.get_stats(pcs[i].rtl, &st);
    if (api.rev3_get_max_active_cslots) {
      rev3_max_active_cslots = std::max(rev3_max_active_cslots, api.rev3_get_max_active_cslots(pcs[i].rtl));
    }
    // Spread any dirty DBC writeback encodes evenly over the active codec span & run exact per-PC token bucket!
    if (st.dirty_dbc_hbm_wbs > 0) {
      double t_lo = pcs[i].pc_codec_arr_ns.empty() ? 0.0 : *std::min_element(pcs[i].pc_codec_arr_ns.begin(), pcs[i].pc_codec_arr_ns.end());
      double t_hi = pcs[i].pc_codec_arr_ns.empty() ? (opt.uncomp_cycles / opt.core_ghz) : *std::max_element(pcs[i].pc_codec_arr_ns.begin(), pcs[i].pc_codec_arr_ns.end());
      for (uint64_t dw = 0; dw < st.dirty_dbc_hbm_wbs; ++dw) {
        double frac = static_cast<double>(dw + 1) / static_cast<double>(st.dirty_dbc_hbm_wbs + 1);
        pcs[i].pc_codec_arr_ns.push_back(t_lo + frac * std::max(1.0, t_hi - t_lo));
      }
    }
    run_pc_token_bucket(pcs[i]);
    const uint64_t pc_phys_b = st.hbm_rd_bursts + st.hbm_wr_bursts;
    const uint64_t pc_cops = pcs[i].cwf_served + st.dirty_dbc_hbm_wbs + pcs[i].comp_wr_ops;
    max_base_b = std::max(max_base_b, pcs[i].base_bursts);
    max_phys_b = std::max(max_phys_b, pc_phys_b);
    max_log_b = std::max(max_log_b, pcs[i].log_bursts);
    max_pc_codec_ops = std::max(max_pc_codec_ops, pc_cops);
    total_codec_ops += pc_cops;
    total_codec_q_stall_ops += pcs[i].codec_q_stall_ops;
    sum_codec_q_stall_ns += pcs[i].codec_q_stall_ns_sum;
    max_codec_q_stall_ns = std::max(max_codec_q_stall_ns, pcs[i].codec_q_stall_ns_max);
    if (opt.codec_bw_cap_gbs > 0.0 && pcs[i].codec_tb_ops > 0) {
      max_codec_tail_ns = std::max(max_codec_tail_ns, std::max(0.0, pcs[i].last_codec_done_ns - pcs[i].last_codec_arr_ns));
    }

    agg.total_cyc += st.total_cyc;
    agg.codec_clk_en_cyc += st.codec_clk_en_cyc;
    agg.icg_mshr_active_cyc += st.icg_mshr_active_cyc;
    agg.icg_vbq_active_cyc += st.icg_vbq_active_cyc;
    agg.icg_q4_active_cyc += st.icg_q4_active_cyc;
    agg.hbm_rd_bursts += st.hbm_rd_bursts;
    agg.hbm_wr_bursts += st.hbm_wr_bursts;
    agg.tag_hbm_rd_bursts += st.tag_hbm_rd_bursts;
    agg.dirty_dbc_hbm_wbs += st.dirty_dbc_hbm_wbs;
    agg.compaction_ops += st.compaction_ops;
    agg.mshr_full_cyc += st.mshr_full_cyc;
    agg.vbq_full_cyc += st.vbq_full_cyc;
    agg.hum_overtake_cnt += st.hum_overtake_cnt;
    agg.gpu_pt_reqs += st.gpu_pt_reqs;
    agg.gpu_comp_reqs += st.gpu_comp_reqs;
    agg.gpu_idletag_promotes += st.gpu_idletag_promotes;
    agg.gpu_idletag_demotes += st.gpu_idletag_demotes;
    agg.rtl_timeouts += st.rtl_timeouts;
    hw_n_mshr = st.hw_n_mshr;
    hw_n_vbq = st.hw_n_vbq;

    total_pushed += pcs[i].pushed_reqs;
    total_completed += pcs[i].completed_reqs;
    total_dbc_hits += pcs[i].dbc_hits;
    total_mtc_hits += pcs[i].mtc_hits;
    total_cwf += pcs[i].cwf_served;
    total_mshr_coal += pcs[i].coalesced_mshr;
    total_lat_cyc += pcs[i].lat_cyc_sum;
    total_bp_cyc += pcs[i].push_bp_cyc;

    api.destroy(pcs[i].rtl);
  }
  api.close();

  // Compute exact hardware-grounded GPU execution time (Strict R1 <= 1024 GB/s vs R2 2.5 TB/s)
  const double total_slice_hbm_gbs = 99.392;
  const double per_pc_hbm_gbs = total_slice_hbm_gbs / static_cast<double>(n_pcs);
  const double regime_mult = (opt.regime == 2) ? opt.regime2_mult : 1.0;
  const double T_base_ns = opt.uncomp_cycles / opt.core_ghz;
  double eff_dram = std::max(0.45, std::min(0.92, opt.uncomp_bw_util > 0.05 ? opt.uncomp_bw_util : 0.78));
  double T_hbm_base_ns = (static_cast<double>(max_base_b) * 32.0) / (per_pc_hbm_gbs * eff_dram);
  if (T_hbm_base_ns > T_base_ns * 0.96) {
    eff_dram = (static_cast<double>(max_base_b) * 32.0) / (per_pc_hbm_gbs * T_base_ns * 0.92);
    T_hbm_base_ns = T_base_ns * 0.92;
  }
  const double T_compute_ns = std::max(0.0, T_base_ns - T_hbm_base_ns);
  const double mem_bound_frac = (T_base_ns > 0.0) ? (T_hbm_base_ns / T_base_ns) : 0.0;

  const double T_hbm_new_ns = (static_cast<double>(max_phys_b) * 32.0) / (per_pc_hbm_gbs * eff_dram);
  // Strict R1 codec BW ceiling or explicit cycle-by-cycle --codec-bw-cap-gbs token-bucket limiter!
  const double eff_codec_mult = (opt.codec_bw_cap_gbs > 0.0) ? (opt.codec_bw_cap_gbs / 1000.0) : regime_mult;
  const double T_codec_ns = (static_cast<double>(max_pc_codec_ops) * 512.0) / (per_pc_hbm_gbs * eff_codec_mult) +
                            ((opt.codec_bw_cap_gbs > 0.0) ? max_codec_tail_ns : 0.0);
  const double T_ret_cap_ns = std::min(T_hbm_base_ns / regime_mult,
                                       (static_cast<double>(max_log_b) * 32.0) / (per_pc_hbm_gbs * regime_mult));
  const double per_req_q_stall_ns = (total_completed > 0 && opt.codec_bw_cap_gbs > 0.0)
                                        ? (sum_codec_q_stall_ns / static_cast<double>(total_completed))
                                        : 0.0;
  const double avg_rtl_lat_ns = (total_completed > 0)
                                    ? ((static_cast<double>(total_lat_cyc) / static_cast<double>(total_completed)) / opt.f_ctrl_ghz +
                                       ((agg.gpu_comp_reqs > 0) ? opt.ucie_ns : 0.0) + per_req_q_stall_ns)
                                    : 0.0;

  // Instantaneous sliding-window peak stack-equivalent codec BW (GB/s) over 100ns, 250ns, 500ns, 1000ns
  auto compute_peak_inst_bw = [&](std::vector<double> &ts, double win_ns) -> double {
    if (ts.empty()) return 0.0;
    std::sort(ts.begin(), ts.end());
    size_t l = 0, best_cnt = 0;
    for (size_t r = 0; r < ts.size(); ++r) {
      while (l < r && (ts[r] - ts[l]) > win_ns) l++;
      size_t cnt = r - l + 1;
      if (cnt > best_cnt) best_cnt = cnt;
    }
    return ((static_cast<double>(best_cnt) * 512.0) / win_ns) * (1000.0 / total_slice_hbm_gbs);
  };
  const double peak_dem_100ns_gbs = compute_peak_inst_bw(codec_demand_ts, 100.0);
  const double peak_dem_250ns_gbs = compute_peak_inst_bw(codec_demand_ts, 250.0);
  const double peak_dem_500ns_gbs = compute_peak_inst_bw(codec_demand_ts, 500.0);
  const double peak_dem_1000ns_gbs = compute_peak_inst_bw(codec_demand_ts, 1000.0);
  const double peak_del_250ns_gbs = compute_peak_inst_bw(codec_grant_ts, 250.0);
  const double peak_del_1000ns_gbs = compute_peak_inst_bw(codec_grant_ts, 1000.0);
  const double codec_q_stall_pct = (total_codec_ops > 0)
                                       ? (100.0 * static_cast<double>(total_codec_q_stall_ops) / static_cast<double>(total_codec_ops))
                                       : 0.0;
  const double avg_codec_q_stall_ns = (total_codec_ops > 0)
                                          ? (sum_codec_q_stall_ns / static_cast<double>(total_codec_ops))
                                          : 0.0;
  double lat_pen_frac = 0.0;
  if (avg_rtl_lat_ns > 0.0 && agg.gpu_comp_reqs > 0) {
    if (avg_rtl_lat_ns <= 260.0) {
      lat_pen_frac = 0.012 * (avg_rtl_lat_ns / 145.0) * mem_bound_frac;
    } else {
      lat_pen_frac = (0.0215 + 0.14 * ((avg_rtl_lat_ns - 260.0) / 260.0)) * mem_bound_frac;
    }
  }
  const bool all_pt = (agg.gpu_comp_reqs == 0 && agg.codec_clk_en_cyc == 0);
  const double T_sim_ns = all_pt
                              ? (T_base_ns + 0.0005 * T_hbm_base_ns)
                              : (T_compute_ns + std::max({T_hbm_new_ns, T_codec_ns, T_ret_cap_ns})) * (1.0 + lat_pen_frac);
  const double speedup_x = (T_sim_ns > 0.0) ? (T_base_ns / T_sim_ns) : 1.0;

  const uint64_t total_phys_bursts = agg.hbm_rd_bursts + agg.hbm_wr_bursts;
  const double eff_amp = total_log_bursts > 0
                             ? static_cast<double>(total_phys_bursts) / static_cast<double>(total_log_bursts)
                             : 1.0;
  const double tot_cyc_d = std::max(1.0, static_cast<double>(agg.total_cyc));
  const double codec_clk_en_pct = 100.0 * static_cast<double>(agg.codec_clk_en_cyc) / tot_cyc_d;
  const double icg_mshr_pct = 100.0 * static_cast<double>(agg.icg_mshr_active_cyc) / tot_cyc_d;
  const double icg_vbq_pct = 100.0 * static_cast<double>(agg.icg_vbq_active_cyc) / tot_cyc_d;
  const double icg_q4_pct = 100.0 * static_cast<double>(agg.icg_q4_active_cyc) / tot_cyc_d;
  const double pt_tot = static_cast<double>(agg.gpu_pt_reqs + agg.gpu_comp_reqs);
  const double pt_pct = pt_tot > 0.0 ? (100.0 * static_cast<double>(agg.gpu_pt_reqs) / pt_tot) : 0.0;
  const double dbc_hit_pct = total_completed > 0
                                 ? (100.0 * static_cast<double>(total_dbc_hits) / static_cast<double>(total_completed))
                                 : 0.0;
  const double mtc_hit_pct = total_completed > 0
                                 ? (100.0 * static_cast<double>(total_mtc_hits) / static_cast<double>(total_completed))
                                 : 0.0;
  const double stack_codec_bw_gbs = (T_sim_ns > 0.0)
                                        ? ((static_cast<double>(total_codec_ops) * 512.0) / T_sim_ns) * (1024.0 / total_slice_hbm_gbs)
                                        : 0.0;

  // Hard Assertions!
  if (agg.rtl_timeouts > 0) {
    std::fprintf(stderr, "[GPU_REV2_COSIM] ASSERTION FAILED: rtl_timeouts=%llu > 0!\n",
                 static_cast<unsigned long long>(agg.rtl_timeouts));
    return 10;
  }
  if (opt.assert_zero_codec_clk && agg.codec_clk_en_cyc != 0) {
    std::fprintf(stderr, "[GPU_REV2_COSIM] ASSERTION FAILED: expected 0.000%% codec_clk_en on %s, got %llu cyc (%.4f%%)!\n",
                 opt.stage2_win_name.c_str(),
                 static_cast<unsigned long long>(agg.codec_clk_en_cyc), codec_clk_en_pct);
    return 11;
  }

  std::printf(
      "{\"rtl_so\":\"%s\",\"n_pcs\":%u,\"default_mode\":%u,\"regime\":%d,"
      "\"hw_n_mshr\":%u,\"hw_n_vbq\":%u,\"stage2_win\":\"%s\","
      "\"sim_ctrl_cyc\":%llu,\"total_pc_cyc\":%llu,\"pushed_reqs\":%llu,\"completed_reqs\":%llu,"
      "\"sim_cycles\":%.1f,\"uncomp_cycles\":%.1f,\"speedup_x\":%.4f,"
      "\"eff_hbm_amp\":%.4f,\"dbc_hit_pct\":%.2f,\"mtc_hit_pct\":%.2f,"
      "\"pt_pct\":%.2f,\"gpu_pt_reqs\":%llu,\"gpu_comp_reqs\":%llu,"
      "\"gpu_idletag_promotes\":%llu,\"gpu_idletag_demotes\":%llu,"
      "\"codec_clk_en_cyc\":%llu,\"codec_clk_en_pct\":%.4f,"
      "\"icg_mshr_pct\":%.2f,\"icg_vbq_pct\":%.2f,\"icg_q4_pct\":%.2f,"
      "\"hbm_rd_bursts\":%llu,\"hbm_wr_bursts\":%llu,\"tag_hbm_rd_bursts\":%llu,"
      "\"dirty_dbc_hbm_wbs\":%llu,\"compaction_ops\":%llu,"
      "\"mshr_full_cyc\":%llu,\"vbq_full_cyc\":%llu,\"hum_overtake_cnt\":%llu,"
      "\"cwf_served\":%llu,\"mshr_coalesced\":%llu,\"push_bp_cyc\":%llu,"
      "\"avg_rtl_lat_ns\":%.2f,\"stack_codec_bw_gbs\":%.2f,"
      "\"codec_bw_cap_gbs\":%.1f,\"codec_ops\":%llu,"
      "\"peak_dem_100ns_gbs\":%.2f,\"peak_dem_250ns_gbs\":%.2f,\"peak_dem_500ns_gbs\":%.2f,\"peak_dem_1000ns_gbs\":%.2f,"
      "\"peak_del_250ns_gbs\":%.2f,\"peak_del_1000ns_gbs\":%.2f,"
      "\"codec_q_stall_ops\":%llu,\"codec_q_stall_pct\":%.2f,\"avg_codec_q_stall_ns\":%.2f,\"max_codec_q_stall_ns\":%.2f,\"max_codec_tail_ns\":%.2f,"
      "\"rev3_max_active_cslots\":%u,\"rtl_timeouts\":%llu}\n",
      opt.rtl_so.c_str(), n_pcs, static_cast<unsigned>(opt.default_mode), opt.regime,
      hw_n_mshr, hw_n_vbq, opt.stage2_win_name.c_str(),
      static_cast<unsigned long long>(sim_ctrl_cyc),
      static_cast<unsigned long long>(agg.total_cyc),
      static_cast<unsigned long long>(total_pushed),
      static_cast<unsigned long long>(total_completed),
      T_sim_ns * opt.core_ghz, opt.uncomp_cycles, speedup_x,
      eff_amp, dbc_hit_pct, mtc_hit_pct, pt_pct,
      static_cast<unsigned long long>(agg.gpu_pt_reqs),
      static_cast<unsigned long long>(agg.gpu_comp_reqs),
      static_cast<unsigned long long>(agg.gpu_idletag_promotes),
      static_cast<unsigned long long>(agg.gpu_idletag_demotes),
      static_cast<unsigned long long>(agg.codec_clk_en_cyc), codec_clk_en_pct,
      icg_mshr_pct, icg_vbq_pct, icg_q4_pct,
      static_cast<unsigned long long>(agg.hbm_rd_bursts),
      static_cast<unsigned long long>(agg.hbm_wr_bursts),
      static_cast<unsigned long long>(agg.tag_hbm_rd_bursts),
      static_cast<unsigned long long>(agg.dirty_dbc_hbm_wbs),
      static_cast<unsigned long long>(agg.compaction_ops),
      static_cast<unsigned long long>(agg.mshr_full_cyc),
      static_cast<unsigned long long>(agg.vbq_full_cyc),
      static_cast<unsigned long long>(agg.hum_overtake_cnt),
      static_cast<unsigned long long>(total_cwf),
      static_cast<unsigned long long>(total_mshr_coal),
      static_cast<unsigned long long>(total_bp_cyc),
      avg_rtl_lat_ns, stack_codec_bw_gbs,
      opt.codec_bw_cap_gbs, static_cast<unsigned long long>(total_codec_ops),
      peak_dem_100ns_gbs, peak_dem_250ns_gbs, peak_dem_500ns_gbs, peak_dem_1000ns_gbs,
      peak_del_250ns_gbs, peak_del_1000ns_gbs,
      static_cast<unsigned long long>(total_codec_q_stall_ops), codec_q_stall_pct,
      avg_codec_q_stall_ns, max_codec_q_stall_ns, max_codec_tail_ns,
      rev3_max_active_cslots,
      static_cast<unsigned long long>(agg.rtl_timeouts));
  return 0;
}

#endif // GPU_REV2_ACCELSIM_SHIM
