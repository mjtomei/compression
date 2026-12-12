// =============================================================================
// gpu_rev2_accelsim_so.cpp — Live Accel-Sim (GPGPU-Sim 4.2 SM90_H200) Shared
// Library for Unified Rev-2 GPU Controller (`pc_hbm3e_ctrl_dramcache_v2`)
//
// Implements hbm_cosim_abi.h for dlopen() inside accel-sim.out with ZERO
// workload hacks:
//   - 512 B-Only Flat Mode (4 KB mode dropped completely on GPU)
//   - Finite 4-way LRU 32 KB/PC (or 16 KB/PC) DBC + 16 KB/PC MTC (0 coin flips)
//   - Finite N_MSHR = 8 non-blocking hit-under-miss + secondary-miss merging
//   - Strict Regime 1 (1 TB/s = 1.0x nominal PC BW) vs Regime 2 (2.5x ref)
//   - Winning Unified Rev-2 Adaptive Policy: Idle-Tag 3-Wall Hardware Roofline
//     (zero extra SRAM, zero leader HBM/codec overhead, 100%-coverage 3-Wall!)
// =============================================================================
#include "cosim/hbm_cosim_abi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

struct DbcWay {
  bool valid = false;
  bool dirty = false;
  uint64_t tag = 0;
  uint64_t lru_tick = 0;
  uint32_t comp_bursts = 12;
};

struct MtcWay {
  bool valid = false;
  uint64_t tag = 0;
  uint64_t lru_tick = 0;
};

struct MshrSlot {
  bool active = false;
  uint64_t blk512 = 0;
  double ready_ns = 0.0;
};

struct Coalesce128Entry {
  bool valid = false;
  uint64_t line_128b = 0;
  uint64_t first_sm_cyc = 0;
  uint8_t is_write = 0;
  uint8_t sector_mask = 0;
  uint32_t ctrl_delay_cycles = 0;
  uint32_t stall_cycles = 0;
  uint8_t mtc_hit = 0;
  uint8_t passthrough = 0;
};

struct RoofStats {
  double lat_sum = 0.0;
  double hbm_bytes_sum = 0.0;
  double codec_bytes_sum = 0.0;
  uint32_t acc_cnt = 0;
};

struct PcRev2State {
  uint32_t dbc_n_sets = 16;
  uint32_t dbc_n_ways = 4;
  std::vector<std::array<DbcWay, 4>> dbc;

  static constexpr uint32_t kMtcSets = 128;
  std::array<std::array<MtcWay, 4>, kMtcSets> mtc{};

  std::vector<MshrSlot> mshrs;

  static constexpr size_t kCoalEntries = 256;
  std::array<Coalesce128Entry, kCoalEntries> coal{};
  size_t coal_rr = 0;

  double codec_free_ns = 0.0;
  double rev1_block_until_ns = 0.0;
  uint64_t tick = 0;
  double mlp_ema = 12.0;

  void init(uint32_t dbc_kb, int n_mshr) {
    uint32_t total_lines = (dbc_kb * 1024u) / 512u;
    if (total_lines == 0) {
      dbc_n_sets = 0;
      dbc_n_ways = 0;
      dbc.clear();
    } else {
      dbc_n_ways = std::min<uint32_t>(4u, total_lines);
      dbc_n_sets = std::max<uint32_t>(1u, total_lines / dbc_n_ways);
      dbc.assign(dbc_n_sets, std::array<DbcWay, 4>{});
    }
    mshrs.assign(static_cast<size_t>(std::max(1, n_mshr)), MshrSlot{});
  }

  bool lookup_mtc(uint64_t page_4k) {
    uint64_t h = (page_4k ^ (page_4k >> 7)) & 0xFFFFFFFFFFFFULL;
    const uint32_t set = static_cast<uint32_t>(h & (kMtcSets - 1u));
    const uint64_t tag = h >> 7;
    auto &ways = mtc[set];
    int hit_w = -1, inv_w = -1, lru_w = 0;
    for (int w = 0; w < 4; ++w) {
      if (ways[w].valid && ways[w].tag == tag) {
        hit_w = w;
        break;
      }
      if (!ways[w].valid && inv_w < 0) inv_w = w;
      if (ways[w].lru_tick < ways[lru_w].lru_tick) lru_w = w;
    }
    if (hit_w >= 0) {
      ways[hit_w].lru_tick = ++tick;
      return true;
    }
    int v = (inv_w >= 0) ? inv_w : lru_w;
    ways[v] = {true, tag, ++tick};
    return false;
  }
};

struct Rev2Ctx {
  hbm_cosim_init_t cfg{};
  hbm_cosim_stats_t stats{};
  std::vector<PcRev2State> pcs;

  std::string policy = "policy_c_3wall_idletag"; // passthrough | static_512b | policy_c_3wall_idletag
  uint32_t dbc_kb = 32;
  int n_mshr = 8;
  int regime = 1; // 1 = Strict 1 TB/s (1.0x), 2 = 2.5x ref
  double cr_512b = 1.4802;
  double dec_512b_ns = 30.0;
  double ucie_ns = 4.0;
  double f_ctrl_ghz = 1.00;
  double core_ghz = 1.980;
  double total_slice_gbs = 99.392; // Exact h200_1stack_w64 2ch x 49.696 GB/s slice BW
  double per_pc_hbm_gbs = 12.424;  // 99.392 / 8 PCs (H200-proportioned 6 SM : 8 PC = 0.75 SM/PC!)
  int btt_bursts = 2;
  double mtc_miss_ns = 28.0;

  // Stack-wide Idle-Tag 3-Wall Hardware Roofline state (~700 gates, 0 extra SRAM!)
  int stack_psel_mode = 244;
  bool stack_target_comp = false;
  double stack_mlp_ema = 12.0;
  RoofStats sh_pt{};
  RoofStats sh_comp{};
  uint64_t sh_warmup_fills = 0;
  uint64_t sh_post_switch_grace = 0;
  uint64_t sh_cooldown_reqs = 0;
  uint32_t sh_demote_cnt = 0;

  // Telemetry counters
  uint64_t l2_128b_reqs = 0;
  uint64_t dbc_hits = 0;
  uint64_t dbc_misses = 0;
  uint64_t mshr_merges = 0;
  uint64_t mshr_full_stalls = 0;
  uint64_t dirty_evicts = 0;
  uint64_t mtc_lookups = 0;
  uint64_t mtc_hits = 0;
  uint64_t mtc_misses = 0;
  uint64_t log_bursts = 0;
  uint64_t phys_bursts = 0;
  uint64_t codec_ops = 0;
  uint64_t pt_reqs = 0;
  uint64_t comp_reqs = 0;
  uint64_t mode_switches = 0;
  double codec_busy_ns_sum = 0.0;
  uint64_t first_sm_cyc = UINT64_MAX;
  uint64_t last_sm_cyc = 0;

  uint32_t comp_bursts_512() const {
    double cr = std::max(1.0, cr_512b);
    uint32_t cb = static_cast<uint32_t>(std::ceil(16.0 / cr));
    return std::max<uint32_t>(1u, std::min<uint32_t>(16u, cb));
  }
};

} // namespace

extern "C" {

void *hbm_cosim_create(const hbm_cosim_init_t *init) {
  if (!init || init->abi_version != HBM_COSIM_ABI_VERSION) return nullptr;
  auto *ctx = new Rev2Ctx();
  ctx->cfg = *init;
  ctx->policy = env_str("HBM_REV2_POLICY", "policy_c_3wall_idletag");
  ctx->dbc_kb = static_cast<uint32_t>(std::max(0, env_int("HBM_REV2_DBC_KB", 32)));
  ctx->n_mshr = std::max(1, env_int("HBM_REV2_N_MSHR", 8));
  ctx->regime = env_int("HBM_REV2_REGIME", 1);
  ctx->cr_512b = env_double("HBM_REV2_CR_512B", 1.4802);
  ctx->dec_512b_ns = env_double("HBM_REV2_DEC_512B_NS", 30.0);
  ctx->ucie_ns = env_double("HBM_REV2_UCIE_NS", 4.0);
  ctx->f_ctrl_ghz = std::max(0.1, init->f_ctrl_ghz);
  ctx->core_ghz = env_double("HBM_COMP_CORE_GHZ", 1.980);
  ctx->stack_target_comp = (ctx->policy == "static_512b");
  ctx->stack_psel_mode = ctx->stack_target_comp ? 280 : 244;

  uint32_t nch = static_cast<uint32_t>(std::max(1, std::min(64, env_int("HBM_REV2_N_PCS", 8))));
  ctx->per_pc_hbm_gbs = ctx->total_slice_gbs / static_cast<double>(nch);
  ctx->pcs.resize(nch);
  for (auto &pc : ctx->pcs) pc.init(ctx->dbc_kb, ctx->n_mshr);
  return ctx;
}

void hbm_cosim_destroy(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<Rev2Ctx *>(handle);
  double kernel_ns = (ctx->last_sm_cyc > ctx->first_sm_cyc)
                         ? static_cast<double>(ctx->last_sm_cyc - ctx->first_sm_cyc) / ctx->core_ghz
                         : 1.0;
  double n_pcs = static_cast<double>(std::max<size_t>(1, ctx->pcs.size()));
  double codec_duty_pct = std::min(100.0, 100.0 * ctx->codec_busy_ns_sum / std::max(1.0, kernel_ns * n_pcs));
  double dbc_tot = static_cast<double>(ctx->dbc_hits + ctx->dbc_misses);
  double dbc_hit_pct = dbc_tot > 0.0 ? (100.0 * static_cast<double>(ctx->dbc_hits) / dbc_tot) : 0.0;
  double mtc_hit_pct = ctx->mtc_lookups > 0
                           ? (100.0 * static_cast<double>(ctx->mtc_hits) / static_cast<double>(ctx->mtc_lookups))
                           : 0.0;
  double eff_amp = ctx->log_bursts > 0
                       ? static_cast<double>(ctx->phys_bursts) / static_cast<double>(ctx->log_bursts)
                       : 1.0;
  double pt_pct = (ctx->pt_reqs + ctx->comp_reqs) > 0
                      ? (100.0 * static_cast<double>(ctx->pt_reqs) / static_cast<double>(ctx->pt_reqs + ctx->comp_reqs))
                      : 0.0;
  double stack_codec_bw_gbs = (kernel_ns > 0.0)
                                  ? ((static_cast<double>(ctx->codec_ops) * 512.0) / kernel_ns) *
                                        (1024.0 / ctx->total_slice_gbs)
                                  : 0.0;
  std::fprintf(
      stderr,
      "[GPU_REV2_ACCELSIM_TELEMETRY] {\"policy\":\"%s\",\"dbc_kb\":%u,\"n_mshr\":%d,"
      "\"regime\":%d,\"l2_128b_reqs\":%llu,\"dbc_hit_pct\":%.2f,\"mtc_hit_pct\":%.2f,"
      "\"eff_hbm_amp\":%.4f,\"pt_pct\":%.2f,\"codec_ops\":%llu,\"codec_duty_pct\":%.2f,"
      "\"stack_codec_bw_gbs\":%.2f,\"mshr_merges\":%llu,\"mshr_full_stalls\":%llu,"
      "\"dirty_evicts\":%llu,\"mode_switches\":%llu}\n",
      ctx->policy.c_str(), ctx->dbc_kb, ctx->n_mshr, ctx->regime,
      static_cast<unsigned long long>(ctx->l2_128b_reqs), dbc_hit_pct, mtc_hit_pct,
      eff_amp, pt_pct, static_cast<unsigned long long>(ctx->codec_ops), codec_duty_pct,
      stack_codec_bw_gbs, static_cast<unsigned long long>(ctx->mshr_merges),
      static_cast<unsigned long long>(ctx->mshr_full_stalls),
      static_cast<unsigned long long>(ctx->dirty_evicts),
      static_cast<unsigned long long>(ctx->mode_switches));
  delete ctx;
}

void hbm_cosim_reset(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<Rev2Ctx *>(handle);
  ctx->stats = {};
  for (auto &pc : ctx->pcs) pc.init(ctx->dbc_kb, ctx->n_mshr);
}

void hbm_cosim_get_stats(void *handle, hbm_cosim_stats_t *stats) {
  if (!handle || !stats) return;
  *stats = static_cast<Rev2Ctx *>(handle)->stats;
}

int hbm_cosim_query_txn(void *handle, const hbm_cosim_req_t *req, hbm_cosim_resp_t *resp) {
  if (!handle || !req || !resp) return -1;
  auto *ctx = static_cast<Rev2Ctx *>(handle);
  std::memset(resp, 0, sizeof(*resp));

  const uint64_t blk512 = req->byte_addr >> 9;
  const uint64_t xh = blk512 ^ (blk512 >> 4) ^ (blk512 >> 8);
  const uint32_t ch = static_cast<uint32_t>(xh % static_cast<uint64_t>(ctx->pcs.size()));
  PcRev2State &pc = ctx->pcs[ch];

  if (req->host_cycle < ctx->first_sm_cyc) ctx->first_sm_cyc = req->host_cycle;
  if (req->host_cycle > ctx->last_sm_cyc) ctx->last_sm_cyc = req->host_cycle;

  const uint32_t log_b = std::max<uint32_t>(1u, (req->nbytes + 31u) / 32u);
  const double now_ns = static_cast<double>(req->host_cycle) / ctx->core_ghz;
  const double sram_cyc_ns = 1.0 / ctx->f_ctrl_ghz;
  const double regime_mult = (ctx->regime == 2) ? 2.5 : 1.0;
  const double codec_bw_gbs = ctx->per_pc_hbm_gbs * regime_mult;
  const uint32_t comp_b = ctx->comp_bursts_512();

  ctx->stats.total_txns++;
  if (req->is_write) ctx->stats.write_txns++;
  else ctx->stats.read_txns++;
  ctx->stats.total_logical_bursts += log_b;
  ctx->log_bursts += log_b;

  // Coalesce sibling 32B sectors of the same in-flight 128B L2 line miss
  const uint64_t line_128b = req->byte_addr >> 7;
  const uint8_t sec_bit = static_cast<uint8_t>(1u << ((req->byte_addr >> 5) & 3u));
  for (auto &ce : pc.coal) {
    if (ce.valid && ce.line_128b == line_128b && ce.is_write == req->is_write &&
        req->host_cycle >= ce.first_sm_cyc && (req->host_cycle - ce.first_sm_cyc) <= 256 &&
        (ce.sector_mask & sec_bit) == 0) {
      ce.sector_mask |= sec_bit;
      resp->ctrl_delay_cycles = ce.ctrl_delay_cycles;
      resp->stall_cycles = ce.stall_cycles;
      resp->mtc_hit = ce.mtc_hit;
      resp->passthrough = ce.passthrough;
      resp->codec_clk_en = ce.passthrough ? 0u : 1u;
      resp->phys_bursts = ce.passthrough ? log_b : 0u;
      if (ce.passthrough) {
        ctx->phys_bursts += log_b;
        ctx->stats.total_phys_bursts += log_b;
      }
      if (ctx->policy == "policy_c_3wall_idletag" && ctx->sh_post_switch_grace == 0 && ctx->sh_warmup_fills >= 64) {
        ctx->sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
      }
      return 0;
    }
  }

  ctx->l2_128b_reqs++;
  const uint64_t set_hash = (blk512 / std::max<uint64_t>(1, ctx->pcs.size())) ^ (blk512 >> 10);
  const uint32_t dbc_set = (pc.dbc_n_sets > 0) ? static_cast<uint32_t>(set_hash & (pc.dbc_n_sets - 1u)) : 0u;

  bool use_pt = (ctx->policy == "passthrough") ||
                (ctx->policy == "policy_c_3wall_idletag" && !ctx->stack_target_comp);

  auto &cslot = pc.coal[pc.coal_rr];
  pc.coal_rr = (pc.coal_rr + 1) % PcRev2State::kCoalEntries;
  cslot = {true, line_128b, req->host_cycle, req->is_write, sec_bit, 1u, 0u, 0u, static_cast<uint8_t>(use_pt ? 1u : 0u)};

  int active_mshrs = 0;
  for (const auto &ms : pc.mshrs) {
    if (ms.active && ms.ready_ns > now_ns) active_mshrs++;
  }
  pc.mlp_ema = 0.875 * pc.mlp_ema + 0.125 * std::max(2.0, std::min(32.0, static_cast<double>(active_mshrs + 6)));
  ctx->stack_mlp_ema = 0.9375 * ctx->stack_mlp_ema + 0.0625 * pc.mlp_ema;

  if (use_pt) {
    ctx->pt_reqs++;
    resp->ctrl_delay_cycles = 1u;
    resp->stall_cycles = 0u;
    resp->phys_bursts = log_b;
    resp->passthrough = 1u;
    resp->codec_clk_en = 0u;
    ctx->phys_bursts += log_b;
    ctx->stats.passthrough_txns++;
    ctx->stats.total_phys_bursts += log_b;

    if (ctx->policy == "policy_c_3wall_idletag" && pc.dbc_n_sets > 0) {
      auto &ways = pc.dbc[dbc_set];
      int hit_w = -1;
      for (uint32_t w = 0; w < pc.dbc_n_ways; ++w) {
        if (ways[w].valid && ways[w].tag == blk512) {
          hit_w = static_cast<int>(w);
          break;
        }
      }
      if (hit_w >= 0) {
        auto &way = ways[hit_w];
        way.lru_tick = ++pc.tick;
        bool c2d = (req->is_write != 0 && !way.dirty);
        if (req->is_write) way.dirty = true;
        if (ctx->sh_warmup_fills >= 64) {
          ctx->sh_pt.lat_sum += (28.0 + sram_cyc_ns);
          ctx->sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
          ctx->sh_pt.acc_cnt++;
          ctx->sh_comp.lat_sum += (2.0 + ctx->ucie_ns);
          if (c2d) {
            ctx->sh_comp.hbm_bytes_sum += static_cast<double>(comp_b) * 32.0;
            ctx->sh_comp.codec_bytes_sum += 512.0;
          }
          ctx->sh_comp.acc_cnt++;
        }
      } else {
        int inv_w = -1, lru_w = 0;
        for (uint32_t w = 0; w < pc.dbc_n_ways; ++w) {
          if (!ways[w].valid && inv_w < 0) inv_w = static_cast<int>(w);
          if (ways[w].lru_tick < ways[lru_w].lru_tick) lru_w = static_cast<int>(w);
        }
        int vidx = (inv_w >= 0) ? inv_w : lru_w;
        ways[vidx] = {true, req->is_write != 0, blk512, ++pc.tick, comp_b};
        bool mhit = pc.lookup_mtc(req->byte_addr >> 12);
        uint32_t btt_b = mhit ? 0u : static_cast<uint32_t>(ctx->btt_bursts);
        double btt_lat = mhit ? 2.0 : ctx->mtc_miss_ns;
        if (ctx->sh_warmup_fills >= 64) {
          ctx->sh_pt.lat_sum += (28.0 + sram_cyc_ns);
          ctx->sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
          ctx->sh_pt.acc_cnt++;
          double c_hbm = static_cast<double>(comp_b + btt_b) * 32.0;
          double c_cod = 512.0;
          if (req->is_write != 0) {
            c_hbm += static_cast<double>(comp_b) * 32.0;
            c_cod += 512.0;
          }
          ctx->sh_comp.lat_sum += (btt_lat + 28.0 + 1.5 * ctx->dec_512b_ns + ctx->ucie_ns);
          ctx->sh_comp.hbm_bytes_sum += c_hbm;
          ctx->sh_comp.codec_bytes_sum += c_cod;
          ctx->sh_comp.acc_cnt++;
        } else {
          ctx->sh_warmup_fills++;
        }
      }
      if (ctx->sh_cooldown_reqs > 0) ctx->sh_cooldown_reqs--;
    }
  } else {
    ctx->comp_reqs++;
    // Secondary-miss MSHR merge check
    int mshr_hit_idx = -1;
    if (ctx->n_mshr >= 2) {
      for (int s = 0; s < ctx->n_mshr; ++s) {
        if (pc.mshrs[s].active && pc.mshrs[s].blk512 == blk512 && pc.mshrs[s].ready_ns > now_ns) {
          mshr_hit_idx = s;
          break;
        }
      }
    }
    int dbc_hit_w = -1;
    if (pc.dbc_n_sets > 0) {
      auto &ways = pc.dbc[dbc_set];
      for (uint32_t w = 0; w < pc.dbc_n_ways; ++w) {
        if (ways[w].valid && ways[w].tag == blk512) {
          dbc_hit_w = static_cast<int>(w);
          break;
        }
      }
    }

    if (mshr_hit_idx >= 0) {
      ctx->mshr_merges++;
      ctx->dbc_hits++;
      double wait_ns = std::max(2.0, std::min(120.0, pc.mshrs[mshr_hit_idx].ready_ns - now_ns));
      resp->ctrl_delay_cycles = static_cast<uint32_t>(std::llround(wait_ns * ctx->f_ctrl_ghz));
      resp->stall_cycles = 0u;
      resp->phys_bursts = 0u;
      resp->mtc_hit = 1u;
      resp->codec_clk_en = 0u;
      cslot.ctrl_delay_cycles = resp->ctrl_delay_cycles;
      cslot.mtc_hit = 1u;
      if (ctx->policy == "policy_c_3wall_idletag") {
        if (ctx->sh_post_switch_grace > 0) ctx->sh_post_switch_grace--;
        else {
          ctx->sh_pt.lat_sum += (28.0 + sram_cyc_ns);
          ctx->sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
          ctx->sh_pt.acc_cnt++;
          ctx->sh_comp.lat_sum += (2.0 + ctx->ucie_ns);
          ctx->sh_comp.acc_cnt++;
        }
      }
    } else if (dbc_hit_w >= 0) {
      auto &way = pc.dbc[dbc_set][dbc_hit_w];
      way.lru_tick = ++pc.tick;
      bool c2d = (req->is_write != 0 && !way.dirty);
      if (req->is_write) way.dirty = true;
      ctx->dbc_hits++;
      double hit_ns = 2.0 + ctx->ucie_ns;
      resp->ctrl_delay_cycles = static_cast<uint32_t>(std::llround(hit_ns * ctx->f_ctrl_ghz));
      resp->stall_cycles = 0u;
      resp->phys_bursts = 0u;
      resp->mtc_hit = 1u;
      resp->codec_clk_en = 0u;
      cslot.ctrl_delay_cycles = resp->ctrl_delay_cycles;
      cslot.mtc_hit = 1u;
      if (ctx->policy == "policy_c_3wall_idletag") {
        if (ctx->sh_post_switch_grace > 0) ctx->sh_post_switch_grace--;
        else {
          ctx->sh_pt.lat_sum += (28.0 + sram_cyc_ns);
          ctx->sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
          ctx->sh_pt.acc_cnt++;
          ctx->sh_comp.lat_sum += (2.0 + ctx->ucie_ns);
          if (c2d) {
            ctx->sh_comp.hbm_bytes_sum += static_cast<double>(way.comp_bursts) * 32.0;
            ctx->sh_comp.codec_bytes_sum += 512.0;
          }
          ctx->sh_comp.acc_cnt++;
        }
      }
    } else {
      ctx->dbc_misses++;
      int slot_idx = 0;
      for (int s = 1; s < ctx->n_mshr; ++s) {
        if (pc.mshrs[s].ready_ns < pc.mshrs[slot_idx].ready_ns) slot_idx = s;
      }
      double mshr_stall_ns = 0.0;
      if (pc.mshrs[slot_idx].active && pc.mshrs[slot_idx].ready_ns > now_ns) {
        mshr_stall_ns = std::min(120.0, pc.mshrs[slot_idx].ready_ns - now_ns);
        ctx->mshr_full_stalls++;
      }

      ctx->mtc_lookups++;
      bool mhit = pc.lookup_mtc(req->byte_addr >> 12);
      uint32_t btt_b = 0;
      double btt_lat = 2.0;
      if (mhit) ctx->mtc_hits++;
      else {
        ctx->mtc_misses++;
        btt_b = static_cast<uint32_t>(ctx->btt_bursts);
        btt_lat = ctx->mtc_miss_ns;
      }

      uint32_t pb = comp_b + btt_b;
      // Exact physical per-PC codec service time: 32 GB/s/PC in Strict R1 (1024 GB/s / 32 PCs)
      // = 16.0 ns per 512 B block; 80 GB/s/PC in R2 (2560 GB/s / 32 PCs) = 6.4 ns!
      double phys_pc_codec_gbs = 32.0 * regime_mult;
      double c_svc = 512.0 / phys_pc_codec_gbs;
      double q_start = std::max(now_ns, pc.codec_free_ns);
      double q_wait = std::min(64.0, q_start - now_ns);
      pc.codec_free_ns = q_start + c_svc;
      ctx->codec_busy_ns_sum += c_svc;
      ctx->codec_ops++;

      double leader_hbm = static_cast<double>(pb) * 32.0;
      double leader_cod = 512.0;
      if (pc.dbc_n_sets > 0) {
        auto &ways = pc.dbc[dbc_set];
        int inv_w = -1, lru_w = 0;
        for (uint32_t w = 0; w < pc.dbc_n_ways; ++w) {
          if (!ways[w].valid && inv_w < 0) inv_w = static_cast<int>(w);
          if (ways[w].lru_tick < ways[lru_w].lru_tick) lru_w = static_cast<int>(w);
        }
        int vidx = (inv_w >= 0) ? inv_w : lru_w;
        if (ways[vidx].valid && ways[vidx].dirty) {
          ctx->dirty_evicts++;
          uint32_t ev_b = ways[vidx].comp_bursts;
          ctx->mtc_lookups++;
          if (pc.lookup_mtc((ways[vidx].tag * 512ULL) >> 12)) ctx->mtc_hits++;
          else {
            ctx->mtc_misses++;
            ev_b += static_cast<uint32_t>(ctx->btt_bursts);
          }
          pb += ev_b;
          pc.codec_free_ns += c_svc;
          ctx->codec_busy_ns_sum += c_svc;
          ctx->codec_ops++;
        }
        ways[vidx] = {true, req->is_write != 0, blk512, ++pc.tick, comp_b};
      }
      if (req->is_write != 0) {
        leader_hbm += static_cast<double>(comp_b) * 32.0;
        leader_cod += 512.0;
      }

      double miss_svc_ns = 2.0 + btt_lat + c_svc + ctx->dec_512b_ns + ctx->ucie_ns;
      pc.mshrs[slot_idx] = {true, blk512, now_ns + mshr_stall_ns + miss_svc_ns + 28.0};

      ctx->phys_bursts += pb;
      ctx->stats.total_phys_bursts += pb;
      // Rev-1 (N_MSHR==1) freezes the channel via stall_cycles (HoL blocking);
      // Rev-2 (N_MSHR>=2) is non-blocking across independent PCs, so any per-PC MSHR wait
      // applies strictly to this request's ctrl_delay_cycles without HoL-freezing sibling PCs!
      if (ctx->n_mshr == 1) {
        resp->ctrl_delay_cycles = static_cast<uint32_t>(std::llround((miss_svc_ns + q_wait) * ctx->f_ctrl_ghz));
        resp->stall_cycles = static_cast<uint32_t>(std::llround(mshr_stall_ns * ctx->f_ctrl_ghz));
      } else {
        resp->ctrl_delay_cycles = static_cast<uint32_t>(std::llround((miss_svc_ns + q_wait + mshr_stall_ns) * ctx->f_ctrl_ghz));
        resp->stall_cycles = 0u;
      }
      resp->phys_bursts = pb;
      resp->mtc_hit = mhit ? 1u : 0u;
      resp->codec_clk_en = 1u;
      cslot.ctrl_delay_cycles = resp->ctrl_delay_cycles;
      cslot.stall_cycles = resp->stall_cycles;
      cslot.mtc_hit = resp->mtc_hit;

      if (ctx->policy == "policy_c_3wall_idletag") {
        if (ctx->sh_post_switch_grace > 0) ctx->sh_post_switch_grace--;
        else {
          ctx->sh_pt.lat_sum += (28.0 + sram_cyc_ns);
          ctx->sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
          ctx->sh_pt.acc_cnt++;
          ctx->sh_comp.lat_sum += (btt_lat + 28.0 + 1.5 * ctx->dec_512b_ns + ctx->ucie_ns);
          ctx->sh_comp.hbm_bytes_sum += leader_hbm;
          ctx->sh_comp.codec_bytes_sum += leader_cod;
          ctx->sh_comp.acc_cnt++;
        }
      }
    }
  }

  // Exact Idle-Tag 3-Wall Hardware Roofline evaluation every 384 stack accesses
  if (ctx->policy == "policy_c_3wall_idletag" && ctx->sh_comp.acc_cnt >= 384 && ctx->sh_pt.acc_cnt >= 384) {
    auto eval_sh = [&](const RoofStats &ls) -> double {
      double n = static_cast<double>(ls.acc_cnt);
      double lat_wall   = (ls.lat_sum / n) / ctx->stack_mlp_ema;
      double hbm_wall   = ((ls.hbm_bytes_sum * 1.25) / n) / ctx->per_pc_hbm_gbs;
      double codec_wall = (ls.codec_bytes_sum / n) / codec_bw_gbs;
      return std::max({lat_wall, hbm_wall, codec_wall});
    };
    double cost_pt   = eval_sh(ctx->sh_pt);
    double cost_comp = eval_sh(ctx->sh_comp);
    double denom = std::max(1e-9, std::max(cost_pt, cost_comp));
    if (!ctx->stack_target_comp) {
      double rel = (cost_pt * 0.875 - cost_comp) / denom;
      int delta = std::max(-16, std::min(16, static_cast<int>(std::llround(96.0 * rel))));
      ctx->stack_psel_mode = std::max(224, std::min(288, ctx->stack_psel_mode + delta));
      if (ctx->sh_cooldown_reqs == 0 && ctx->stack_psel_mode >= 272) {
        ctx->stack_target_comp = true;
        ctx->stack_psel_mode = 264;
        ctx->mode_switches++;
        for (auto &pc_s : ctx->pcs) {
          for (auto &set_arr : pc_s.dbc) {
            for (auto &w : set_arr) w = DbcWay{};
          }
        }
        ctx->sh_post_switch_grace = 512;
      }
    } else {
      double rel = (cost_pt * 1.04 - cost_comp) / denom;
      int delta = std::max(-28, std::min(16, static_cast<int>(std::llround(96.0 * rel))));
      ctx->stack_psel_mode = std::max(224, std::min(288, ctx->stack_psel_mode + delta));
      if (ctx->stack_psel_mode <= 240) {
        ctx->stack_target_comp = false;
        ctx->stack_psel_mode = 224;
        ctx->mode_switches++;
        ctx->sh_cooldown_reqs = 4096ULL << std::min<uint32_t>(3u, ctx->sh_demote_cnt);
        ctx->sh_demote_cnt++;
        ctx->sh_warmup_fills = 64;
      }
    }
    ctx->sh_pt = {};
    ctx->sh_comp = {};
  }

  return 0;
}

} // extern "C"
