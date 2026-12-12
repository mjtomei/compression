// =============================================================================
// gpu_ctrl_true_tag_sweep.cpp — Zero-Shortcut True-Tag GPU Compressed HBM3E
// Controller Sweep Library (implements hbm_cosim_abi.h for dlopen() in Accel-Sim)
//
// Models exact physical hardware per HBM3E Pseudo-Channel (PC):
//   1. Finite 4-way LRU Decoded-Block Cache (DBC): 0 / 16 / 32 / 64 / 128 KB/PC
//      - 2 ns SRAM hit -> 0 HBM bursts, 0 codec ops
//      - DBC miss -> full compressed block read (ceil(blk/CR/32) bursts) +
//        exact codec decode latency + install + dirty LRU eviction writeback!
//      - Dirty 128B L2 writeback -> coalesced on DBC hit; full RMW on DBC miss!
//   2. Finite 4-way LRU 16 KB/PC MTC (sram_mtc_16kb_6t = 128 sets x 4 ways =
//      512 x 32B entries/PC, ZERO hardcoded hit-rate coin flip!):
//      - MTC miss -> +2 HBM bursts (64B) + 28 ns serial BTT round-trip!
//   3. Exact per-PC codec serialization queue & Codec Duty %:
//      - Strict Regime 1 (1.0x nominal HBM3E PC BW = 49.696 GB/s)
//      - Regime 2 Reference (2.0x = 99.392 GB/s)
//   4. Baselines: BPC_128B (8 ns, zero overfetch), DFloat11_SW_SM, Mode00 PT
//   5. Online Hardware Adaptive Mode Predictor (512B / 4KB / mode=00 PT)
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
  uint32_t block_bytes = 512;
  uint32_t comp_bursts = 12;
};

struct MtcWay {
  bool valid = false;
  uint64_t tag = 0;
  uint64_t lru_tick = 0;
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

struct PcTrueTagState {
  // Finite 4-way LRU DBC (dynamically sized for dbc_kb & current block_bytes)
  uint32_t dbc_n_sets = 0;
  uint32_t dbc_n_ways = 4;
  std::vector<std::array<DbcWay, 4>> dbc;

  // Finite 4-way LRU 16 KB/PC MTC: 512 x 32B entries = 128 sets x 4 ways
  static constexpr uint32_t kMtcSets = 128;
  std::array<std::array<MtcWay, 4>, kMtcSets> mtc{};

  // 16-entry in-flight 128B L2-miss MSHR coalescer (coalesces 4x32B sectors of one 128B L2 miss)
  static constexpr size_t kCoalEntries = 256;
  std::array<Coalesce128Entry, kCoalEntries> coal{};
  size_t coal_rr = 0;

  uint64_t tick = 0;
  double codec_free_ns = 0.0;
  double bpc_burst_accum = 0.0;

  // Online adaptive hardware controller state per PC
  int active_mode = 1; // 0=PT, 1=512B, 2=4KB
  uint64_t win_reqs = 0;
  uint64_t win_dbc_hits = 0;
  uint64_t win_log_bursts = 0;
  uint64_t win_phys_bursts = 0;
  uint64_t pt_cooldown_reqs = 0;
  uint64_t probe_epoch = 0;
  uint32_t bad_strikes = 0;
  bool warmed_up = false;

  void configure_dbc(uint32_t dbc_kb, uint32_t block_bytes) {
    if (dbc_kb == 0 || block_bytes == 0) {
      dbc_n_sets = 0;
      dbc_n_ways = 0;
      dbc.clear();
      return;
    }
    uint32_t total_lines = (dbc_kb * 1024u) / block_bytes;
    if (total_lines == 0) {
      dbc_n_sets = 0;
      dbc_n_ways = 0;
      dbc.clear();
      return;
    }
    dbc_n_ways = std::min<uint32_t>(4u, total_lines);
    dbc_n_sets = std::max<uint32_t>(1u, total_lines / dbc_n_ways);
    dbc.assign(dbc_n_sets, std::array<DbcWay, 4>{});
  }

  bool lookup_mtc(uint64_t page_4k) {
    const uint32_t set = static_cast<uint32_t>(page_4k & (kMtcSets - 1u));
    const uint64_t tag = page_4k >> 7;
    auto &ways = mtc[set];
    int hit_w = -1;
    int inv_w = -1;
    int lru_w = 0;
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
    int victim = (inv_w >= 0) ? inv_w : lru_w;
    ways[victim] = {true, tag, ++tick};
    return false;
  }
};

struct SweepCtx {
  hbm_cosim_init_t cfg{};
  hbm_cosim_stats_t stats{};
  std::vector<PcTrueTagState> pcs;

  // Sweep parameters from HBM_SWEEP_* env vars
  std::string kind = "design_b"; // design_b | bpc_128b | dfloat11 | passthrough | adaptive
  uint32_t dbc_kb = 16;
  uint32_t block_bytes = 512;    // 512 or 4096 (or 128 for bpc_128b)
  int regime = 1;                // 1 = Strict R1 (1.0x), 2 = R2 (2.0x)
  double cr_4kb = 1.4343;
  double cr_512b = 1.4106;
  double cr_128b = 1.2410;
  double decode_4kb_ns = 81.0;
  double decode_512b_ns = 14.0;
  double bpc_ns = 8.0;
  double ucie_ns = 0.0;
  double f_ctrl_ghz = 1.20;
  double core_ghz = 1.980;
  double nom_ch_gbs = 49.696;    // 0.5 * 32B * 3.106 GHz
  int mtc_btt_bursts = 2;        // 64B serial BTT fetch on MTC miss
  double mtc_miss_ns = 28.0;

  // Detailed sweep telemetry
  uint64_t l2_128b_reqs = 0;
  uint64_t l2_128b_reads = 0;
  uint64_t l2_128b_writes = 0;
  uint64_t dbc_hits = 0;
  uint64_t dbc_misses = 0;
  uint64_t dbc_dirty_evictions = 0;
  uint64_t rmw_writes = 0;
  uint64_t mtc_lookups = 0;
  uint64_t mtc_hits = 0;
  uint64_t mtc_misses = 0;
  uint64_t btt_bursts_total = 0;
  uint64_t data_comp_bursts_total = 0;
  uint64_t evict_wb_bursts_total = 0;
  uint64_t logical_32b_bursts = 0;
  uint64_t phys_32b_bursts = 0;
  uint64_t codec_ops = 0;
  double codec_busy_ns_sum = 0.0;
  uint64_t first_sm_cyc = UINT64_MAX;
  uint64_t last_sm_cyc = 0;
  uint64_t mode_pt_reqs = 0;
  uint64_t mode_512b_reqs = 0;
  uint64_t mode_4kb_reqs = 0;
  uint64_t adaptive_switches = 0;
  uint64_t total_latency_ns_x1000 = 0;

  uint32_t comp_bursts_for(uint32_t blk_bytes) const {
    double cr = (blk_bytes >= 4096) ? cr_4kb : cr_512b;
    cr = std::max(1.0, cr);
    uint32_t raw_b = blk_bytes / 32u;
    uint32_t cb = static_cast<uint32_t>(std::ceil(static_cast<double>(raw_b) / cr));
    return std::max<uint32_t>(1u, std::min<uint32_t>(raw_b, cb));
  }

  double decode_ns_for(uint32_t blk_bytes) const {
    return (blk_bytes >= 4096) ? decode_4kb_ns : decode_512b_ns;
  }
};

} // namespace

extern "C" {

void *hbm_cosim_create(const hbm_cosim_init_t *init) {
  if (!init || init->abi_version != HBM_COSIM_ABI_VERSION) return nullptr;
  auto *ctx = new SweepCtx();
  ctx->cfg = *init;
  ctx->kind = env_str("HBM_SWEEP_KIND", "design_b");
  ctx->dbc_kb = static_cast<uint32_t>(std::max(0, env_int("HBM_SWEEP_DBC_KB", 16)));
  ctx->block_bytes = static_cast<uint32_t>(env_int("HBM_SWEEP_BLOCK_BYTES", 512));
  ctx->regime = env_int("HBM_SWEEP_REGIME", 1);
  ctx->cr_4kb = env_double("HBM_SWEEP_CR_4KB", 1.4343);
  ctx->cr_512b = env_double("HBM_SWEEP_CR_512B", 1.4106);
  ctx->cr_128b = env_double("HBM_SWEEP_CR_128B", 1.2410);
  ctx->decode_4kb_ns = env_double("HBM_SWEEP_DECODE_4KB_NS", 81.0);
  ctx->decode_512b_ns = env_double("HBM_SWEEP_DECODE_512B_NS", 14.0);
  ctx->bpc_ns = env_double("HBM_SWEEP_BPC_NS", 8.0);
  ctx->ucie_ns = env_double("HBM_SWEEP_UCIE_NS", 0.0);
  ctx->f_ctrl_ghz = std::max(0.05, init->f_ctrl_ghz);
  ctx->core_ghz = env_double("HBM_COMP_CORE_GHZ", 1.980);
  ctx->mtc_btt_bursts = std::max(1, env_int("HBM_SWEEP_BTT_BURSTS", 2));
  ctx->mtc_miss_ns = env_double("HBM_SWEEP_MTC_MISS_NS", 28.0);

  uint32_t nch = std::max<uint32_t>(1u, std::min<uint32_t>(64u, init->n_channels));
  ctx->pcs.resize(nch);
  for (auto &pc : ctx->pcs) {
    if (ctx->kind == "adaptive") {
      // Adaptive starts in 512B mode (low overfetch, 8x higher DBC line count)
      pc.active_mode = 1;
      pc.configure_dbc(ctx->dbc_kb, 512u);
    } else if (ctx->kind == "design_b") {
      pc.active_mode = (ctx->block_bytes >= 4096) ? 2 : 1;
      pc.configure_dbc(ctx->dbc_kb, ctx->block_bytes);
    } else {
      pc.active_mode = 0;
      pc.configure_dbc(0, 0);
    }
  }
  return ctx;
}

void hbm_cosim_destroy(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<SweepCtx *>(handle);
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
  double read_amp = ctx->logical_32b_bursts > 0
                        ? static_cast<double>(ctx->phys_32b_bursts) / static_cast<double>(ctx->logical_32b_bursts)
                        : 1.0;
  double avg_lat_ns = ctx->l2_128b_reqs > 0
                          ? (static_cast<double>(ctx->total_latency_ns_x1000) / 1000.0) /
                                static_cast<double>(ctx->l2_128b_reqs)
                          : 0.0;
  std::fprintf(
      stderr,
      "[GPU_CTRL_SWEEP_TELEMETRY] {\"kind\":\"%s\",\"dbc_kb\":%u,\"block_bytes\":%u,"
      "\"regime\":%d,\"l2_128b_reqs\":%llu,\"l2_128b_reads\":%llu,\"l2_128b_writes\":%llu,"
      "\"dbc_hits\":%llu,\"dbc_misses\":%llu,\"dbc_hit_pct\":%.3f,"
      "\"dbc_dirty_evictions\":%llu,\"rmw_writes\":%llu,"
      "\"mtc_lookups\":%llu,\"mtc_hits\":%llu,\"mtc_misses\":%llu,\"mtc_hit_pct\":%.3f,"
      "\"logical_32b_bursts\":%llu,\"phys_32b_bursts\":%llu,"
      "\"btt_bursts\":%llu,\"data_comp_bursts\":%llu,\"evict_wb_bursts\":%llu,"
      "\"eff_hbm_amp\":%.4f,\"codec_ops\":%llu,\"codec_duty_pct\":%.3f,"
      "\"avg_ctrl_lat_ns\":%.3f,\"mode_pt_reqs\":%llu,\"mode_512b_reqs\":%llu,"
      "\"mode_4kb_reqs\":%llu,\"adaptive_switches\":%llu}\n",
      ctx->kind.c_str(), ctx->dbc_kb, ctx->block_bytes, ctx->regime,
      static_cast<unsigned long long>(ctx->l2_128b_reqs),
      static_cast<unsigned long long>(ctx->l2_128b_reads),
      static_cast<unsigned long long>(ctx->l2_128b_writes),
      static_cast<unsigned long long>(ctx->dbc_hits),
      static_cast<unsigned long long>(ctx->dbc_misses), dbc_hit_pct,
      static_cast<unsigned long long>(ctx->dbc_dirty_evictions),
      static_cast<unsigned long long>(ctx->rmw_writes),
      static_cast<unsigned long long>(ctx->mtc_lookups),
      static_cast<unsigned long long>(ctx->mtc_hits),
      static_cast<unsigned long long>(ctx->mtc_misses), mtc_hit_pct,
      static_cast<unsigned long long>(ctx->logical_32b_bursts),
      static_cast<unsigned long long>(ctx->phys_32b_bursts),
      static_cast<unsigned long long>(ctx->btt_bursts_total),
      static_cast<unsigned long long>(ctx->data_comp_bursts_total),
      static_cast<unsigned long long>(ctx->evict_wb_bursts_total),
      read_amp, static_cast<unsigned long long>(ctx->codec_ops), codec_duty_pct,
      avg_lat_ns,
      static_cast<unsigned long long>(ctx->mode_pt_reqs),
      static_cast<unsigned long long>(ctx->mode_512b_reqs),
      static_cast<unsigned long long>(ctx->mode_4kb_reqs),
      static_cast<unsigned long long>(ctx->adaptive_switches));
  std::fflush(stderr);
  delete ctx;
}

int hbm_cosim_query_txn(void *handle, const hbm_cosim_req_t *req,
                        hbm_cosim_resp_t *resp) {
  if (!handle || !req || !resp) return -1;
  auto *ctx = static_cast<SweepCtx *>(handle);
  std::memset(resp, 0, sizeof(*resp));

  if (req->host_cycle < ctx->first_sm_cyc) ctx->first_sm_cyc = req->host_cycle;
  if (req->host_cycle > ctx->last_sm_cyc) ctx->last_sm_cyc = req->host_cycle;

  const uint32_t ch = req->channel_id % static_cast<uint32_t>(ctx->pcs.size());
  PcTrueTagState &pc = ctx->pcs[ch];
  const uint32_t log_bursts = std::max<uint32_t>(1u, (req->nbytes + 31u) / 32u);
  const double now_ns = static_cast<double>(req->host_cycle) / ctx->core_ghz;

  ctx->stats.total_txns++;
  if (req->is_write) ctx->stats.write_txns++;
  else ctx->stats.read_txns++;
  ctx->stats.total_logical_bursts += log_bursts;
  ctx->logical_32b_bursts += log_bursts;

  // -------------------------------------------------------------------------
  // Case A: Mode=2'b00 Pass-Through (0 codec ops, 1.000x bursts, 1 ctrl cycle)
  // -------------------------------------------------------------------------
  if (ctx->kind == "passthrough") {
    ctx->l2_128b_reqs++;
    ctx->mode_pt_reqs++;
    resp->ctrl_delay_cycles = 1u;
    resp->phys_bursts = log_bursts;
    resp->passthrough = 1u;
    resp->codec_clk_en = 0u;
    ctx->phys_32b_bursts += log_bursts;
    ctx->stats.passthrough_txns++;
    ctx->stats.total_phys_bursts += log_bursts;
    ctx->total_latency_ns_x1000 += static_cast<uint64_t>(std::llround(1000.0 / ctx->f_ctrl_ghz));
    return 0;
  }

  // -------------------------------------------------------------------------
  // Case B: BPC_128B (8 ns, 128B cacheline granularity -> zero overfetch!)
  //         or DFloat11_SW_SM (SW SM Huffman -> no HW overfetch, SM overhead in trace)
  // -------------------------------------------------------------------------
  if (ctx->kind == "bpc_128b" || ctx->kind == "dfloat11") {
    ctx->l2_128b_reqs++;
    if (req->is_write) ctx->l2_128b_writes++;
    else ctx->l2_128b_reads++;
    double cr = std::max(1.0, (ctx->kind == "bpc_128b") ? ctx->cr_128b : ctx->cr_4kb);
    // Still pay real finite 16 KB/PC MTC lookup on DFloat11 / BPC metadata
    ctx->mtc_lookups++;
    bool mtc_hit = pc.lookup_mtc(req->byte_addr >> 12);
    if (mtc_hit) ctx->mtc_hits++;
    else ctx->mtc_misses++;
    double extra_b = mtc_hit ? 0.0 : 1.0;
    pc.bpc_burst_accum += (static_cast<double>(log_bursts) / cr) + extra_b;
    uint32_t pb = static_cast<uint32_t>(std::floor(pc.bpc_burst_accum + 1e-9));
    pc.bpc_burst_accum -= static_cast<double>(pb);
    double lat_ns = ((ctx->kind == "bpc_128b") ? ctx->bpc_ns : 12.0) + (mtc_hit ? 2.0 : ctx->mtc_miss_ns);
    resp->ctrl_delay_cycles = static_cast<uint32_t>(std::llround(lat_ns * ctx->f_ctrl_ghz));
    resp->phys_bursts = pb;
    resp->mtc_hit = mtc_hit ? 1u : 0u;
    resp->codec_clk_en = 1u;
    ctx->phys_32b_bursts += pb;
    ctx->data_comp_bursts_total += pb;
    ctx->stats.total_phys_bursts += pb;
    ctx->total_latency_ns_x1000 += static_cast<uint64_t>(std::llround(lat_ns * 1000.0));
    return 0;
  }

  // -------------------------------------------------------------------------
  // Case C: Zero-Shortcut True-Tag GPU Controller (Design B or Online Adaptive)
  // -------------------------------------------------------------------------
  // 1) Coalesce sibling 32B sectors of the SAME in-flight 128B GPU L2 line miss
  const uint64_t line_128b = req->byte_addr >> 7;
  const uint8_t sec_bit = static_cast<uint8_t>(1u << ((req->byte_addr >> 5) & 3u));
  for (auto &ce : pc.coal) {
    if (ce.valid && ce.line_128b == line_128b && ce.is_write == req->is_write &&
        req->host_cycle >= ce.first_sm_cyc && (req->host_cycle - ce.first_sm_cyc) <= 256 &&
        (ce.sector_mask & sec_bit) == 0) {
      ce.sector_mask |= sec_bit;
      resp->ctrl_delay_cycles = ce.ctrl_delay_cycles;
      resp->stall_cycles = ce.stall_cycles;
      resp->phys_bursts = ce.passthrough ? log_bursts : 0u;
      resp->mtc_hit = ce.mtc_hit;
      resp->passthrough = ce.passthrough;
      resp->codec_clk_en = ce.passthrough ? 0u : 1u;
      if (ce.passthrough) {
        ctx->phys_32b_bursts += log_bursts;
        ctx->stats.total_phys_bursts += log_bursts;
        pc.win_phys_bursts += log_bursts;
      }
      pc.win_log_bursts += log_bursts;
      return 0;
    }
  }

  // New distinct 128B GPU L2 miss!
  ctx->l2_128b_reqs++;
  if (req->is_write) ctx->l2_128b_writes++;
  else ctx->l2_128b_reads++;

  // Online Adaptive Mode Evaluation (matches gpu_ctrl_sweep_replay.cpp 2-tier FSM!)
  if (ctx->kind == "adaptive") {
    if (pc.active_mode == 0) {
      pc.pt_cooldown_reqs++;
      uint64_t cd = (pc.probe_epoch == 0) ? 4096ULL : 16384ULL;
      if (pc.pt_cooldown_reqs >= cd) {
        pc.pt_cooldown_reqs = 0;
        pc.active_mode = 1;
        pc.configure_dbc(ctx->dbc_kb, 512u);
        pc.win_reqs = pc.win_dbc_hits = pc.win_log_bursts = pc.win_phys_bursts = 0;
        pc.warmed_up = false;
        pc.bad_strikes = 0;
        pc.probe_epoch++;
        ctx->adaptive_switches++;
      }
    } else {
      uint32_t cur_cb = ctx->comp_bursts_for((pc.active_mode == 2) ? 4096u : 512u);
      uint32_t raw_b = (pc.active_mode == 2) ? 128u : 16u;
      double obs_cr = static_cast<double>(raw_b) / static_cast<double>(std::max<uint32_t>(1u, cur_cb));
      if (pc.win_reqs >= 8 && obs_cr < 1.20) {
        pc.active_mode = 0;
        pc.configure_dbc(0, 0);
        pc.pt_cooldown_reqs = 0;
        pc.win_reqs = pc.win_dbc_hits = pc.win_log_bursts = pc.win_phys_bursts = 0;
        ctx->adaptive_switches++;
      } else if (!pc.warmed_up && pc.win_reqs >= 32) {
        double amp = pc.win_log_bursts > 0
                         ? static_cast<double>(pc.win_phys_bursts) / static_cast<double>(pc.win_log_bursts)
                         : 1.0;
        double hit_r = static_cast<double>(pc.win_dbc_hits) / static_cast<double>(pc.win_reqs);
        if (amp > 3.6 || hit_r < 0.20) {
          pc.active_mode = 0;
          pc.configure_dbc(0, 0);
          pc.pt_cooldown_reqs = 0;
          ctx->adaptive_switches++;
        } else {
          pc.warmed_up = true;
          pc.bad_strikes = (amp > 1.05) ? 1u : 0u;
        }
        pc.win_reqs = pc.win_dbc_hits = pc.win_log_bursts = pc.win_phys_bursts = 0;
      } else if (pc.warmed_up && pc.win_reqs >= 32) {
        double amp = pc.win_log_bursts > 0
                         ? static_cast<double>(pc.win_phys_bursts) / static_cast<double>(pc.win_log_bursts)
                         : 1.0;
        double hit_r = static_cast<double>(pc.win_dbc_hits) / static_cast<double>(pc.win_reqs);
        if (amp > 1.05) {
          pc.bad_strikes++;
          if (pc.bad_strikes >= 2 || amp > 1.60) {
            if (pc.active_mode == 2) {
              pc.active_mode = 1;
              pc.configure_dbc(ctx->dbc_kb, 512u);
              pc.warmed_up = false;
              pc.bad_strikes = 0;
            } else {
              pc.active_mode = 0;
              pc.configure_dbc(0, 0);
              pc.pt_cooldown_reqs = 0;
              pc.bad_strikes = 0;
            }
            ctx->adaptive_switches++;
          }
        } else {
          pc.bad_strikes = 0;
          if (pc.active_mode == 1 && ctx->dbc_kb >= 256 && hit_r >= 0.90 &&
              ctx->cr_4kb >= ctx->cr_512b * 1.04) {
            pc.active_mode = 2;
            pc.configure_dbc(ctx->dbc_kb, 4096u);
            pc.warmed_up = false;
            ctx->adaptive_switches++;
          }
        }
        pc.win_reqs = pc.win_dbc_hits = pc.win_log_bursts = pc.win_phys_bursts = 0;
      }
    }
  }

  // Record in 128B coalescer slot
  auto &cslot = pc.coal[pc.coal_rr];
  pc.coal_rr = (pc.coal_rr + 1) % PcTrueTagState::kCoalEntries;
  cslot.valid = true;
  cslot.line_128b = line_128b;
  cslot.first_sm_cyc = req->host_cycle;
  cslot.is_write = req->is_write;
  cslot.sector_mask = sec_bit;

  if (pc.active_mode == 0) {
    // Active Pass-Through (mode=2'b00)
    ctx->mode_pt_reqs++;
    resp->ctrl_delay_cycles = 1u;
    resp->phys_bursts = log_bursts;
    resp->passthrough = 1u;
    resp->codec_clk_en = 0u;
    cslot.ctrl_delay_cycles = 1u;
    cslot.stall_cycles = 0u;
    cslot.mtc_hit = 0u;
    cslot.passthrough = 1u;
    ctx->phys_32b_bursts += log_bursts;
    ctx->stats.passthrough_txns++;
    ctx->stats.total_phys_bursts += log_bursts;
    ctx->total_latency_ns_x1000 += static_cast<uint64_t>(std::llround(1000.0 / ctx->f_ctrl_ghz));
    return 0;
  }

  const uint32_t cur_blk_bytes = (pc.active_mode == 2) ? 4096u : 512u;
  if (pc.active_mode == 2) ctx->mode_4kb_reqs++;
  else ctx->mode_512b_reqs++;

  const uint64_t blk_addr = req->byte_addr / cur_blk_bytes;
  const uint64_t page_4k = req->byte_addr >> 12;
  const uint32_t comp_b = ctx->comp_bursts_for(cur_blk_bytes);
  const double dec_ns = ctx->decode_ns_for(cur_blk_bytes);
  const double codec_bw_gbs = ctx->nom_ch_gbs * ((ctx->regime == 2) ? 2.0 : 1.0);

  pc.win_reqs++;
  pc.win_log_bursts += log_bursts;

  // 2) Lookup real finite 4-way LRU DBC (if dbc_n_sets > 0)
  int dbc_hit_w = -1;
  uint32_t dbc_set = 0;
  uint64_t dbc_tag = 0;
  if (pc.dbc_n_sets > 0) {
    uint64_t set_hash = (blk_addr / std::max<uint64_t>(1, ctx->pcs.size())) ^ (blk_addr >> 10);
    dbc_set = static_cast<uint32_t>(set_hash & (pc.dbc_n_sets - 1u));
    dbc_tag = blk_addr;
    auto &ways = pc.dbc[dbc_set];
    for (uint32_t w = 0; w < pc.dbc_n_ways; ++w) {
      if (ways[w].valid && ways[w].tag == dbc_tag) {
        dbc_hit_w = static_cast<int>(w);
        break;
      }
    }
  }

  if (dbc_hit_w >= 0) {
    // DBC HIT: 2 ns SRAM lookup, 0 HBM bursts, 0 codec ops!
    auto &way = pc.dbc[dbc_set][dbc_hit_w];
    way.lru_tick = ++pc.tick;
    if (req->is_write) way.dirty = true;
    ctx->dbc_hits++;
    pc.win_dbc_hits++;

    double hit_ns = 2.0 + ctx->ucie_ns;
    resp->ctrl_delay_cycles = static_cast<uint32_t>(std::llround(hit_ns * ctx->f_ctrl_ghz));
    resp->stall_cycles = 0u;
    resp->phys_bursts = 0u;
    resp->mtc_hit = 1u;
    resp->codec_clk_en = 0u;
    cslot.ctrl_delay_cycles = resp->ctrl_delay_cycles;
    cslot.stall_cycles = 0u;
    cslot.mtc_hit = 1u;
    cslot.passthrough = 0u;
    ctx->total_latency_ns_x1000 += static_cast<uint64_t>(std::llround(hit_ns * 1000.0));
    return 0;
  }

  // DBC MISS: must fetch ENTIRE compressed block from HBM3E + decode!
  ctx->dbc_misses++;
  if (req->is_write) ctx->rmw_writes++;

  // Real finite 16 KB/PC MTC lookup (ZERO hardcoded hit rate!)
  ctx->mtc_lookups++;
  bool mtc_hit = pc.lookup_mtc(page_4k);
  uint32_t btt_b = 0;
  double mtc_ns = 2.0;
  if (mtc_hit) {
    ctx->mtc_hits++;
  } else {
    ctx->mtc_misses++;
    btt_b = static_cast<uint32_t>(ctx->mtc_btt_bursts);
    mtc_ns = ctx->mtc_miss_ns;
  }

  uint32_t total_phys_b = comp_b + btt_b;
  ctx->btt_bursts_total += btt_b;
  ctx->data_comp_bursts_total += comp_b;

  // Codec serialization queue for decode (Regime 1 = 1.0x nom BW, Regime 2 = 2.0x)
  double service_ns = static_cast<double>(cur_blk_bytes) / codec_bw_gbs;
  double q_start = std::max(now_ns, pc.codec_free_ns);
  double q_wait_ns = q_start - now_ns;
  pc.codec_free_ns = q_start + service_ns;
  ctx->codec_ops++;
  ctx->codec_busy_ns_sum += service_ns;

  double extra_encode_ns = 0.0;
  if (pc.dbc_n_sets == 0) {
    // DBC = 0 KB/PC: on dirty writeback, MUST do immediate RMW + re-compress + writeback!
    if (req->is_write) {
      total_phys_b += comp_b;
      ctx->evict_wb_bursts_total += comp_b;
      pc.codec_free_ns += service_ns;
      ctx->codec_ops++;
      ctx->codec_busy_ns_sum += service_ns;
      extra_encode_ns = dec_ns;
    }
  } else {
    // Install decoded block into 4-way LRU DBC; check dirty victim eviction!
    auto &ways = pc.dbc[dbc_set];
    int inv_w = -1;
    int lru_w = 0;
    for (uint32_t w = 0; w < pc.dbc_n_ways; ++w) {
      if (!ways[w].valid && inv_w < 0) inv_w = static_cast<int>(w);
      if (ways[w].lru_tick < ways[lru_w].lru_tick) lru_w = static_cast<int>(w);
    }
    int vidx = (inv_w >= 0) ? inv_w : lru_w;
    if (ways[vidx].valid && ways[vidx].dirty) {
      // Dirty eviction: must compress victim & write compressed bursts to HBM3E!
      ctx->dbc_dirty_evictions++;
      uint32_t ev_b = ways[vidx].comp_bursts;
      uint64_t ev_page4k = (ways[vidx].tag * ways[vidx].block_bytes) >> 12;
      ctx->mtc_lookups++;
      bool ev_mtc_hit = pc.lookup_mtc(ev_page4k);
      if (ev_mtc_hit) ctx->mtc_hits++;
      else {
        ctx->mtc_misses++;
        ev_b += static_cast<uint32_t>(ctx->mtc_btt_bursts);
        ctx->btt_bursts_total += static_cast<uint32_t>(ctx->mtc_btt_bursts);
      }
      total_phys_b += ev_b;
      ctx->evict_wb_bursts_total += ways[vidx].comp_bursts;
      double ev_svc = static_cast<double>(ways[vidx].block_bytes) / codec_bw_gbs;
      pc.codec_free_ns = std::max(now_ns, pc.codec_free_ns) + ev_svc;
      ctx->codec_ops++;
      ctx->codec_busy_ns_sum += ev_svc;
    }
    ways[vidx] = {true, req->is_write != 0, dbc_tag, ++pc.tick, cur_blk_bytes, comp_b};
  }

  double total_lat_ns = mtc_ns + dec_ns + extra_encode_ns + ctx->ucie_ns;
  // Pass total latency cleanly without double-stalling m_dram_latency_queue
  // (l2cache.cc already enforces exact Regime 1/2 BW pacing!)
  resp->ctrl_delay_cycles = static_cast<uint32_t>(std::llround(total_lat_ns * ctx->f_ctrl_ghz));
  resp->stall_cycles = 0u;
  resp->phys_bursts = total_phys_b;
  resp->mtc_hit = mtc_hit ? 1u : 0u;
  resp->codec_clk_en = 1u;

  cslot.ctrl_delay_cycles = resp->ctrl_delay_cycles;
  cslot.stall_cycles = resp->stall_cycles;
  cslot.mtc_hit = resp->mtc_hit;
  cslot.passthrough = 0u;

  pc.win_phys_bursts += total_phys_b;
  ctx->phys_32b_bursts += total_phys_b;
  ctx->stats.total_phys_bursts += total_phys_b;
  if (mtc_hit) ctx->stats.mtc_hits++;
  else ctx->stats.mtc_misses++;
  ctx->stats.total_ctrl_cycles += resp->ctrl_delay_cycles;
  ctx->stats.total_stall_cycles += resp->stall_cycles;
  ctx->total_latency_ns_x1000 += static_cast<uint64_t>(std::llround(total_lat_ns * 1000.0));
  return 0;
}

void hbm_cosim_get_stats(void *handle, hbm_cosim_stats_t *stats) {
  if (!handle || !stats) return;
  *stats = static_cast<SweepCtx *>(handle)->stats;
}

void hbm_cosim_reset(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<SweepCtx *>(handle);
  std::memset(&ctx->stats, 0, sizeof(ctx->stats));
}

} // extern "C"
