// =============================================================================
// mock_rtl_plumbing_test.cpp — PLUMBING UNIT-TEST ONLY (NOT FOR SIGNOFF!)
//
// Lightweight deterministic mock shared library implementing hbm_cosim_abi.h
// to verify dlopen() loading, closed-loop backpressure, MTC hit/miss, K=32
// zsmalloc same-class reuse, N-way XOR-fold bank routing, and mode=2'b00
// Pass-Through inside accel-sim.out BEFORE %54's final Verilator 5.055 .so
// arrives. NEVER use for final signoff results (POST_SIGNOFF_COSIM_SPEC.md).
// =============================================================================
#include "hbm_cosim_abi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

struct MtcWay {
  bool valid = false;
  uint32_t tag = 0;
  uint8_t size_class = 16; // 1..32 (4-burst units in 4KB mode)
};

struct PcMockState {
  // 64 sets x 4 ways PLRU MTC (matches pc_hbm3e_ctrl_cap_bw.v sram_mtc_9kb_6t)
  std::array<std::array<MtcWay, 4>, 64> mtc{};
  std::array<uint8_t, 64> plru{};
  // Per-sub-controller 8-lane codec pipeline busy-until controller cycle
  std::array<std::array<uint64_t, 8>, 6> lane_free_cyc{};
  // Fractional burst accumulator for sub-burst slab packing
  double burst_accum = 0.0;
  uint64_t ctrl_cyc = 0;
  // Zsmalloc slab occupancy telemetry
  std::array<uint32_t, 32> class_allocs{};
  std::unordered_map<uint32_t, uint8_t> btt_class;
};

struct MockCosimCtx {
  hbm_cosim_init_t cfg{};
  hbm_cosim_stats_t stats{};
  std::vector<PcMockState> pcs;
};

static uint8_t route_nway_xor(uint32_t blk_addr, uint32_t n_way) {
  // Exact match to pc_hbm3e_nway_glue.v lines 56-79
  uint32_t bid = (blk_addr & 0xFu) ^ ((blk_addr >> 6) & 0xFu);
  if (n_way <= 1) return 0;
  if (n_way == 2) return static_cast<uint8_t>(bid & 1u);
  if (n_way == 3) return static_cast<uint8_t>(bid % 3u);
  if (n_way == 4) return static_cast<uint8_t>(bid & 3u);
  return static_cast<uint8_t>(bid % 6u);
}

static uint8_t estimate_size_class_4kb(const hbm_cosim_req_t *req) {
  // Deterministic content-sensitive K=32 class estimator (1..32 => 4..128 bursts)
  if (req->has_data_beat) {
    uint32_t zeros = 0;
    for (int i = 0; i < 32; ++i) {
      if (req->data_256b[i] == 0) zeros++;
    }
    // Real BF16/FP32 pages cluster around ~1.35x-1.65x -> classes 19..24
    uint32_t cls = 24u - std::min<uint32_t>(10u, zeros / 2u);
    return static_cast<uint8_t>(std::max<uint32_t>(4u, std::min<uint32_t>(32u, cls)));
  }
  uint32_t h = static_cast<uint32_t>((req->byte_addr >> 12) * 2654435761u);
  return static_cast<uint8_t>(18u + (h & 7u)); // 18..25 (~1.45x avg)
}

static uint32_t codec_base_cycles(uint32_t codec_id) {
  // Approximate parallel latency in ctrl cycles for plumbing test only
  switch (codec_id) {
    case HBM_COSIM_CODEC_U0: return 170;
    case HBM_COSIM_CODEC_D1: return 195;
    case HBM_COSIM_CODEC_D2: return 320;
    case HBM_COSIM_CODEC_D3: return 325;
    case HBM_COSIM_CODEC_D5: return 360;
    default: return 170;
  }
}

} // namespace

extern "C" {

void *hbm_cosim_create(const hbm_cosim_init_t *init) {
  if (!init || init->abi_version != HBM_COSIM_ABI_VERSION) return nullptr;
  auto *ctx = new MockCosimCtx();
  ctx->cfg = *init;
  uint32_t nch = std::max<uint32_t>(1u, std::min<uint32_t>(128u, init->n_channels));
  ctx->pcs.resize(nch);
  std::fprintf(stderr,
               "[HBM_COSIM_MOCK_TESTONLY] Created mock RTL (n_ch=%u n_way=%u "
               "mode=%u pt_all=%u codec=%u) — PLUMBING TEST ONLY\n",
               nch, init->n_way_interleave, init->mode_default,
               init->cfg_passthrough_all, init->codec_id);
  return ctx;
}

void hbm_cosim_destroy(void *handle) {
  delete static_cast<MockCosimCtx *>(handle);
}

int hbm_cosim_query_txn(void *handle, const hbm_cosim_req_t *req,
                        hbm_cosim_resp_t *resp) {
  if (!handle || !req || !resp) return -1;
  auto *ctx = static_cast<MockCosimCtx *>(handle);
  std::memset(resp, 0, sizeof(*resp));

  const uint32_t ch = req->channel_id % static_cast<uint32_t>(ctx->pcs.size());
  PcMockState &pc = ctx->pcs[ch];

  // Convert architectural host cycle to controller cycle (approx 1.20/1.98 ratio)
  uint64_t arrival_ctrl = static_cast<uint64_t>(
      std::llround(static_cast<double>(req->host_cycle) * (ctx->cfg.f_ctrl_ghz / 1.980)));
  if (arrival_ctrl > pc.ctrl_cyc) pc.ctrl_cyc = arrival_ctrl;

  const uint32_t blk_addr = static_cast<uint32_t>((req->byte_addr >> 9) & 0x1FFFFFu);
  const uint8_t sub = route_nway_xor(blk_addr, ctx->cfg.n_way_interleave);
  resp->routed_sub = sub;

  const uint32_t log_bursts = std::max<uint32_t>(1u, (req->nbytes + 31u) / 32u);
  ctx->stats.total_txns++;
  if (req->is_write) ctx->stats.write_txns++;
  else ctx->stats.read_txns++;
  ctx->stats.total_logical_bursts += log_bursts;

  // Resolve effective mode (global kill-switch -> AXI USER -> default CSR)
  uint32_t eff_mode = ctx->cfg.mode_default;
  if (req->user_ovr) eff_mode = req->user_mode;
  if (ctx->cfg.cfg_passthrough_all) eff_mode = HBM_COSIM_MODE_PASSTHROUGH;

  if (eff_mode == HBM_COSIM_MODE_PASSTHROUGH) {
    resp->passthrough = 1;
    resp->codec_clk_en = 0; // ICG clock gated!
    resp->mtc_hit = 0;
    resp->ctrl_delay_cycles = 1;
    resp->stall_cycles = 0;
    resp->phys_bursts = req->pt_bursts ? req->pt_bursts : log_bursts;
    resp->hbm_cmd_addr = static_cast<uint32_t>((req->byte_addr >> 5) & 0x1FFFFFFu);
    ctx->stats.passthrough_txns++;
    ctx->stats.total_ctrl_cycles += resp->ctrl_delay_cycles;
    ctx->stats.total_phys_bursts += resp->phys_bursts;
    ctx->stats.rtl_sim_cycles += 1;
    return 0;
  }

  // Compressed Tier-B K=32 zsmalloc path
  resp->codec_clk_en = 1;
  const uint32_t page_id = static_cast<uint32_t>((req->byte_addr >> 12) & 0x3FFFFu);
  const uint32_t set_idx = page_id & 63u;
  const uint32_t tag = page_id >> 6;

  // 4-way MTC lookup
  int hit_way = -1;
  for (int w = 0; w < 4; ++w) {
    if (pc.mtc[set_idx][w].valid && pc.mtc[set_idx][w].tag == tag) {
      hit_way = w;
      break;
    }
  }
  uint8_t size_cls = estimate_size_class_4kb(req);
  if (hit_way >= 0) {
    resp->mtc_hit = 1;
    ctx->stats.mtc_hits++;
    if (req->is_write) {
      if (pc.mtc[set_idx][hit_way].size_class == size_cls) {
        resp->inplace = 1;
        ctx->stats.inplace_reuses++;
      } else {
        pc.mtc[set_idx][hit_way].size_class = size_cls;
        ctx->stats.cross_class_reallocs++;
        if (((++pc.class_allocs[size_cls & 31u]) & 15u) == 0u) {
          resp->compact_req = 1;
          ctx->stats.compact_reqs++;
        }
      }
    } else {
      size_cls = pc.mtc[set_idx][hit_way].size_class;
    }
  } else {
    resp->mtc_hit = 0;
    ctx->stats.mtc_misses++;
    int victim = pc.plru[set_idx] & 3u;
    pc.plru[set_idx] = static_cast<uint8_t>((victim + 1) & 3u);
    auto it = pc.btt_class.find(page_id);
    if (it != pc.btt_class.end() && !req->is_write) {
      size_cls = it->second;
    } else {
      if (req->is_write && it != pc.btt_class.end() && it->second == size_cls) {
        resp->inplace = 1;
        ctx->stats.inplace_reuses++;
      } else if (req->is_write && it != pc.btt_class.end()) {
        ctx->stats.cross_class_reallocs++;
      }
      pc.btt_class[page_id] = size_cls;
    }
    pc.mtc[set_idx][victim] = {true, tag, size_cls};
  }

  // 8-lane codec arbiter queuing on routed sub-controller
  auto &lanes = pc.lane_free_cyc[sub % 6u];
  size_t best_lane = 0;
  for (size_t l = 1; l < 8; ++l) {
    if (lanes[l] < lanes[best_lane]) best_lane = l;
  }
  uint32_t stall_cyc = 0;
  if (lanes[best_lane] > pc.ctrl_cyc) {
    stall_cyc = static_cast<uint32_t>(std::min<uint64_t>(64u, lanes[best_lane] - pc.ctrl_cyc));
  }
  uint32_t issue_cyc = 4u; // 4-cycle lane dispatch occupancy per 32B/128B beat chunk
  lanes[best_lane] = std::max(pc.ctrl_cyc, lanes[best_lane]) + issue_cyc;

  // Physical burst reduction from K=32 size class (32 = 1.0x uncompressed)
  double ratio = 32.0 / static_cast<double>(std::max<uint8_t>(4u, size_cls));
  double phys_f = (static_cast<double>(log_bursts) / ratio) + (resp->mtc_hit ? 0.0 : 1.0);
  pc.burst_accum += phys_f;
  uint32_t phys_b = static_cast<uint32_t>(std::floor(pc.burst_accum + 1e-9));
  pc.burst_accum -= static_cast<double>(phys_b);

  uint32_t mtc_cyc = resp->mtc_hit ? 2u : 34u; // 2 cyc SRAM hit vs ~28ns BTT miss fetch
  resp->ctrl_delay_cycles = mtc_cyc + codec_base_cycles(ctx->cfg.codec_id);
  resp->stall_cycles = stall_cyc;
  resp->phys_bursts = phys_b;
  resp->bypass = (size_cls >= 32u) ? 1u : 0u;
  resp->hbm_cmd_addr = static_cast<uint32_t>(((page_id * 32u + size_cls) & 0x1FFFFFFu));

  if (resp->bypass) ctx->stats.bypass_txns++;
  ctx->stats.total_ctrl_cycles += resp->ctrl_delay_cycles;
  ctx->stats.total_stall_cycles += resp->stall_cycles;
  ctx->stats.total_phys_bursts += resp->phys_bursts;
  ctx->stats.rtl_sim_cycles += (resp->ctrl_delay_cycles + resp->stall_cycles);
  return 0;
}

void hbm_cosim_get_stats(void *handle, hbm_cosim_stats_t *stats) {
  if (!handle || !stats) return;
  *stats = static_cast<MockCosimCtx *>(handle)->stats;
}

void hbm_cosim_reset(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<MockCosimCtx *>(handle);
  std::memset(&ctx->stats, 0, sizeof(ctx->stats));
  for (auto &pc : ctx->pcs) pc = PcMockState{};
}

} // extern "C"
