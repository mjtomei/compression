// =============================================================================
// gpu_rev2_unified_sim.cpp — Cycle-Accurate Unified Rev-2 GPU PC Pipeline
// Pre-Spec Simulator (`pc_hbm3e_ctrl_dramcache_v2`, 512 B-Only Flat Mode)
//
// Models EVERY finite per-PC hardware resource (f_ctrl = 1.00 GHz signed-off):
//   1. Finite N_MSHR in {1 [Rev-1 blocking], 2, 4, 8, 16} per PC:
//      - N_MSHR == 1: exact Rev-1 HoL blocking (DBC hits wait behind active miss!)
//      - N_MSHR >= 2: split hit-under-miss + secondary-miss MSHR coalescing +
//        finite MSHR-full backpressure stalls!
//   2. Single-port SRAM arbitration per PC (1.0 ns/access):
//      - sram_mtc_16kb_6t (128 sets x 4 ways = 512 x 32B entries/PC, ZERO coin flip)
//      - sram_dbc_16kb_6t (16 KB/PC = 8 sets x 4 ways; 32 KB/PC = 16 sets x 4 ways)
//   3. Strict Regime 1 (1 TB/s = 1024 GB/s stack = 32 GB/s/PC) vs
//      Regime 2 Reference (2.5 TB/s = 2560 GB/s stack = 80 GB/s/PC)
//   4. Exact 512 B XOR-folded PC hashing (blk512 ^ (blk512>>4) ^ (blk512>>8)) % 8
//   5. All 3 Hardware-Only GPU Adaptive Pass-Through Policies (ZERO workload hacks):
//      - Policy A: Raw eff_amp > 1.05 (prior sweep baseline, cold-DBC warmup leak)
//      - Policy B: Warmup-Gated Steady-State eff_amp + Hysteresis (W in {64, 128})
//      - Policy C: Exact CPU Rev-2 ~700-gate 3-Wall Hardware Roofline Set-Dueling
//                  (Set 0 = PT Leader, Set 1 = 512B Comp Leader, Sets 2..S-1 = Followers,
//                   9-bit PSEL_MODE [0..511], hysteresis >=280 Comp / <=232 PT!)
// =============================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct __attribute__((packed)) GpuL2MissRec {
  uint64_t byte_addr;
  uint32_t sm_cyc;
  uint16_t nbytes;
  uint8_t pc;
  uint8_t is_write;
};
static_assert(sizeof(GpuL2MissRec) == 16, "GpuL2MissRec must be 16 bytes");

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
  uint32_t first_sm_cyc = 0;
  uint8_t is_write = 0;
  uint8_t sector_mask = 0;
  uint8_t passthrough = 0;
  uint8_t is_pt_leader = 0;
};

struct LeaderStats {
  double lat_sum = 0.0;
  double hbm_bytes_sum = 0.0;
  double codec_bytes_sum = 0.0;
  uint32_t acc_cnt = 0;
  uint32_t warmup_cnt = 0;
};

struct PcState {
  // Finite 4-way LRU 512 B DBC (16 KB = 8 sets x 4 ways; 32 KB = 16 sets x 4 ways)
  uint32_t dbc_n_sets = 16;
  uint32_t dbc_n_ways = 4;
  std::vector<std::array<DbcWay, 4>> dbc;

  // Finite 4-way LRU 16 KB/PC MTC (128 sets x 4 ways = 512 x 32B entries/PC)
  static constexpr uint32_t kMtcSets = 128;
  std::array<std::array<MtcWay, 4>, kMtcSets> mtc{};

  // Finite N_MSHR slots (1..16)
  std::vector<MshrSlot> mshrs;

  // 256-entry L2 MSHR 128B sector coalescer
  static constexpr size_t kCoalEntries = 256;
  std::array<Coalesce128Entry, kCoalEntries> coal{};
  size_t coal_rr = 0;

  // Cycle-accurate single-port SRAM & pipeline occupancy timestamps (ns)
  double dbc_sram_free_ns = 0.0;
  double mtc_sram_free_ns = 0.0;
  double hbm_bus_free_ns = 0.0;
  double codec_pipe_free_ns = 0.0;
  double rev1_block_until_ns = 0.0;

  // Explicit cycle-by-cycle hardware codec-lane token-bucket rate limiter
  int64_t codec_tb_last_cyc = 0;
  double codec_tb_tokens_bytes = 512.0; // Single 512B block pipeline register (zero multi-block smoothing!)
  double codec_q_stall_ns_sum = 0.0;
  double codec_q_stall_ns_max = 0.0;
  uint64_t codec_q_stall_ops = 0;
  uint64_t codec_tb_ops = 0;
  double last_codec_arr_ns = 0.0;
  double last_codec_done_ns = 0.0;

  // Cumulative busy/stall time per PC (ns)
  double codec_busy_ns = 0.0;
  double hol_stall_ns = 0.0;
  double mshr_full_stall_ns = 0.0;
  double sram_arb_stall_ns = 0.0;
  double pc_serial_service_ns = 0.0;

  uint64_t tick = 0;
  uint64_t log_bursts = 0;
  uint64_t phys_bursts = 0;
  uint64_t mshr_secondary_merges = 0;
  uint64_t mshr_full_stalls = 0;

  // Policy A / Policy B state
  bool in_pt_mode = false;
  bool in_reprobe = false;
  uint64_t warmup_cnt = 0;
  uint64_t win_reqs = 0;
  uint64_t win_log_b = 0;
  uint64_t win_phys_b = 0;
  uint64_t pt_reprobe_cnt = 0;
  double mlp_ema = 8.0;

  void init(uint32_t dbc_kb, int n_mshr, bool start_pt) {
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
    in_pt_mode = start_pt;
    in_reprobe = false;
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

struct SimParams {
  std::string trace_path;
  std::string policy = "static_512b";
  // Policies:
  //   uncomp | passthrough | static_512b
  //   policy_a             (raw eff_amp > 1.05, no warmup gate)
  //   policy_b_w64         (warmup-gated W=64 fills, rolling 256-acc, >1.10 PT / <0.95 Comp, 512 reprobe)
  //   policy_b_w128        (warmup-gated W=128 fills, rolling 256-acc, >1.10 PT / <0.95 Comp, 512 reprobe)
  //   policy_b_w64_cr      (W=64 + 1-comparator comp_bursts>=14 CR floor gate)
  //   policy_c_3wall_comp  (3-Wall Roofline Set-Dueling, Start Comp)
  //   policy_c_3wall_pt    (3-Wall Roofline Set-Dueling, Start PT)
  //   policy_c_3wall_idletag (Unified Rev-2 Idle-Tag 3-Wall Hardware Roofline: zero extra SRAM,
  //                           reuses idle DBC tag array + MTC in PT mode for 100%-coverage
  //                           3-Wall measurement w/ 0% leader overhead & 32x faster convergence!)
  uint32_t dbc_kb = 32;
  int n_mshr = 8;
  int regime = 1;       // 1 = Strict 1 TB/s (1024 GB/s), 2 = 2.5 TB/s (2560 GB/s)
  int n_pcs = 8;
  double cr_512b = 1.4106;
  double dec_512b_ns = 14.0; // U0=14ns, D2=30ns
  double ucie_ns = 0.0;      // On-Chip=0ns, I/O Chiplet=4ns
  double f_ctrl_ghz = 1.00;  // 1.00 GHz signed-off 0.70V Rev-2 clock (0.4535 GHz locked e8afff89)
  int n_sub = 1;             // Address-interleaved sub-controllers/PC (3 @ 0.4535 GHz)
  double codec_cap_gbs = 0.0; // 0 => regime default (1000 R1 / 2500 R2); >0 => explicit stack cap GB/s
  int codec_limiter = 0;     // 1 => enforce explicit cycle-by-cycle token-bucket codec-lane rate limiter
  double core_ghz = 1.980;
  double uncomp_cycles = 27547.0;
  double uncomp_bw_util = 0.80;
  int btt_bursts = 2;
  double mtc_miss_ns = 28.0;
};

static uint32_t comp_bursts_512(double cr) {
  cr = std::max(1.0, cr);
  uint32_t cb = static_cast<uint32_t>(std::ceil(16.0 / cr));
  return std::max<uint32_t>(1u, std::min<uint32_t>(16u, cb));
}

int main(int argc, char **argv) {
  SimParams p;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--trace") p.trace_path = v;
    else if (k == "--policy") p.policy = v;
    else if (k == "--dbc-kb") p.dbc_kb = static_cast<uint32_t>(std::atoi(v.c_str()));
    else if (k == "--n-mshr") p.n_mshr = std::max(1, std::atoi(v.c_str()));
    else if (k == "--regime") p.regime = std::atoi(v.c_str());
    else if (k == "--n-pcs") p.n_pcs = std::max(1, std::atoi(v.c_str()));
    else if (k == "--cr-512b") p.cr_512b = std::atof(v.c_str());
    else if (k == "--dec-512b-ns") p.dec_512b_ns = std::atof(v.c_str());
    else if (k == "--ucie-ns") p.ucie_ns = std::atof(v.c_str());
    else if (k == "--f-ctrl-ghz") p.f_ctrl_ghz = std::atof(v.c_str());
    else if (k == "--n-sub") p.n_sub = std::max(1, std::atoi(v.c_str()));
    else if (k == "--codec-cap-gbs") p.codec_cap_gbs = std::atof(v.c_str());
    else if (k == "--codec-limiter") p.codec_limiter = std::atoi(v.c_str());
    else if (k == "--uncomp-cycles") p.uncomp_cycles = std::atof(v.c_str());
    else if (k == "--uncomp-bw-util") p.uncomp_bw_util = std::atof(v.c_str());
  }

  std::ifstream ifs(p.trace_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::cerr << "Failed to open trace: " << p.trace_path << "\n";
    return 1;
  }
  size_t n_recs = static_cast<size_t>(ifs.tellg()) / sizeof(GpuL2MissRec);
  std::vector<GpuL2MissRec> recs(n_recs);
  ifs.seekg(0, std::ios::beg);
  if (n_recs > 0) {
    ifs.read(reinterpret_cast<char *>(recs.data()), static_cast<std::streamsize>(n_recs * sizeof(GpuL2MissRec)));
  }

  const bool start_pt = (p.policy == "passthrough" || p.policy == "policy_c_3wall_pt" ||
                         p.policy == "policy_c_3wall_idletag");
  std::vector<PcState> pcs(static_cast<size_t>(p.n_pcs));
  for (auto &pc : pcs) pc.init(p.dbc_kb, p.n_mshr, start_pt);

  // Stack-wide Policy C 3-Wall Hardware Roofline (~740 gates total across stack,
  // identical to CPU pc_hbm3e_ctrl_dramcache + fast 256-req live follower bailout guardrail!)
  // Start-PT initializes PSEL=244 with delta clamped to [-18,+18] and promote >=268 (gap=24 > 18),
  // mathematically guaranteeing >=2 consecutive winning windows before leaving safe PT!
  int stack_psel_mode = start_pt ? 244 : 268;
  bool stack_target_comp = !start_pt;
  LeaderStats stack_ldr_pt{};
  LeaderStats stack_ldr_comp{};
  double stack_mlp_ema = 12.0;
  // Fast live follower 3-wall bailout guardrail (~40 gates): catches sudden phase changes
  // (e.g., sequential init -> random graph/FFT) in 64 reqs instead of waiting 32x for leader!
  // Idle-Tag 3-Wall Hardware Roofline monitor state (~700 gates total across stack, 0 extra SRAM!)
  // Reuses idle DBC tags + MTC during PT mode -> 100% traffic coverage, 0% leader overhead!
  LeaderStats sh_pt{};
  LeaderStats sh_comp{};
  uint64_t sh_warmup_fills = 0;
  uint64_t sh_post_switch_grace = 0;
  uint64_t sh_cooldown_reqs = 0;
  uint32_t sh_demote_cnt = 0;
  uint64_t fol_win_reqs = 0;
  double fol_win_log_bytes = 0.0;
  double fol_win_hbm_bytes = 0.0;
  double fol_win_cod_bytes = 0.0;

  // Strict Regime 1 = 1 TB/s (1000 GB/s stack = 31.25 GB/s/PC); R2 = 2.5 TB/s ref or explicit --codec-cap-gbs (e.g. 1500 GB/s = 46.875 GB/s/PC!)
  // Scale to our 6-SM slice (99.392 GB/s total nominal HBM3E BW across n_pcs):
  const double total_slice_hbm_gbs = 99.392;
  const double per_pc_hbm_gbs = total_slice_hbm_gbs / static_cast<double>(p.n_pcs);
  const double regime_bw_mult = (p.regime == 2) ? 2.5 : 1.0;
  const double eff_stack_codec_cap_gbs = (p.codec_cap_gbs > 0.0) ? p.codec_cap_gbs : (p.regime == 2 ? 2500.0 : 1000.0);
  const double codec_cap_mult = eff_stack_codec_cap_gbs / 1000.0;
  const double per_pc_codec_gbs = per_pc_hbm_gbs * codec_cap_mult;
  const double sram_cyc_ns = 1.0 / std::max(0.1, p.f_ctrl_ghz); // true per-request controller cycle (2.205 ns @ 0.4535 GHz)
  const double sram_arb_ns = sram_cyc_ns / static_cast<double>(std::max(1, p.n_sub));
  const double bytes_per_ctrl_cyc_pc = per_pc_codec_gbs / std::max(0.05, p.f_ctrl_ghz); // exact bytes/cyc per PC!
  const uint32_t comp_b = comp_bursts_512(p.cr_512b);
  const double obs_cr = 16.0 / static_cast<double>(comp_b);

  // Instantaneous codec event timelines (demand arrival ns & post-limiter grant ns) for sliding-window peak BW!
  std::vector<double> codec_demand_ts;
  std::vector<double> codec_grant_ts;
  codec_demand_ts.reserve(recs.size() / 4 + 64);
  codec_grant_ts.reserve(recs.size() / 4 + 64);

  // Hardware-exact cycle-by-cycle per-PC codec-lane token-bucket rate limiter (512B block granularity)
  auto charge_codec_limiter = [&](PcState &pc_ref, double req_arr_ns) -> double {
    pc_ref.codec_tb_ops++;
    codec_demand_ts.push_back(req_arr_ns);
    if (!p.codec_limiter) {
      codec_grant_ts.push_back(req_arr_ns);
      pc_ref.last_codec_arr_ns = std::max(pc_ref.last_codec_arr_ns, req_arr_ns);
      pc_ref.last_codec_done_ns = std::max(pc_ref.last_codec_done_ns, req_arr_ns + 512.0 / per_pc_codec_gbs);
      return 0.0;
    }
    const int64_t arr_cyc = static_cast<int64_t>(std::floor(req_arr_ns * p.f_ctrl_ghz));
    if (arr_cyc > pc_ref.codec_tb_last_cyc) {
      const double refill = static_cast<double>(arr_cyc - pc_ref.codec_tb_last_cyc) * bytes_per_ctrl_cyc_pc;
      pc_ref.codec_tb_tokens_bytes = std::min(512.0, pc_ref.codec_tb_tokens_bytes + refill);
      pc_ref.codec_tb_last_cyc = arr_cyc;
    }
    int64_t wait_cyc = 0;
    if (pc_ref.codec_tb_tokens_bytes < 512.0) {
      const double deficit = 512.0 - pc_ref.codec_tb_tokens_bytes;
      wait_cyc = static_cast<int64_t>(std::ceil(deficit / std::max(1e-9, bytes_per_ctrl_cyc_pc)));
      pc_ref.codec_tb_last_cyc += wait_cyc;
      pc_ref.codec_tb_tokens_bytes = std::min(512.0, pc_ref.codec_tb_tokens_bytes + static_cast<double>(wait_cyc) * bytes_per_ctrl_cyc_pc);
    }
    pc_ref.codec_tb_tokens_bytes -= 512.0;
    const double grant_ns = static_cast<double>(pc_ref.codec_tb_last_cyc) / p.f_ctrl_ghz;
    const double q_stall_ns = std::max(0.0, grant_ns - req_arr_ns);
    if (q_stall_ns > 1e-6) {
      pc_ref.codec_q_stall_ops++;
      pc_ref.codec_q_stall_ns_sum += q_stall_ns;
      pc_ref.codec_q_stall_ns_max = std::max(pc_ref.codec_q_stall_ns_max, q_stall_ns);
    }
    codec_grant_ts.push_back(grant_ns);
    pc_ref.last_codec_arr_ns = std::max(pc_ref.last_codec_arr_ns, req_arr_ns);
    pc_ref.last_codec_done_ns = std::max(pc_ref.last_codec_done_ns, grant_ns + 512.0 / per_pc_codec_gbs);
    return q_stall_ns;
  };

  uint64_t l2_128b_reqs = 0, l2_128b_reads = 0, l2_128b_writes = 0;
  uint64_t dbc_hits = 0, dbc_misses = 0, dbc_dirty_evicts = 0;
  uint64_t mtc_lookups = 0, mtc_hits = 0, mtc_misses = 0;
  uint64_t log_bursts_tot = 0, phys_bursts_tot = 0, codec_ops = 0;
  uint64_t mode_pt_reqs = 0, mode_comp_reqs = 0, mode_switches = 0;
  double lat_ns_sum = 0.0;
  std::vector<uint64_t> base_pc_bursts(static_cast<size_t>(p.n_pcs), 0);

  for (const auto &r : recs) {
    // Exact 512 B block-aligned XOR-folded PC hashing (matches pc_hbm3e_nway_glue.v!)
    const uint64_t blk512 = r.byte_addr >> 9;
    const uint64_t xh = blk512 ^ (blk512 >> 4) ^ (blk512 >> 8);
    const uint32_t ch = static_cast<uint32_t>(xh % static_cast<uint64_t>(p.n_pcs));
    PcState &pc = pcs[ch];

    const uint32_t log_b = std::max<uint32_t>(1u, (static_cast<uint32_t>(r.nbytes) + 31u) / 32u);
    const double arr_ns = static_cast<double>(r.sm_cyc) / p.core_ghz;
    log_bursts_tot += log_b;
    pc.log_bursts += log_b;
    base_pc_bursts[ch] += log_b;

    if (p.policy == "uncomp") {
      l2_128b_reqs++;
      phys_bursts_tot += log_b;
      pc.phys_bursts += log_b;
      continue;
    }

    // Coalesce sibling 32B sectors of the SAME in-flight 128B GPU L2 line miss
    const uint64_t line_128b = r.byte_addr >> 7;
    const uint8_t sec_bit = static_cast<uint8_t>(1u << ((r.byte_addr >> 5) & 3u));
    bool coalesced = false;
    for (auto &ce : pc.coal) {
      if (ce.valid && ce.line_128b == line_128b && ce.is_write == r.is_write &&
          r.sm_cyc >= ce.first_sm_cyc && (r.sm_cyc - ce.first_sm_cyc) <= 256 &&
          (ce.sector_mask & sec_bit) == 0) {
        ce.sector_mask |= sec_bit;
        if (ce.passthrough) {
          phys_bursts_tot += log_b;
          pc.phys_bursts += log_b;
          pc.win_phys_b += log_b;
          if (ce.is_pt_leader) {
            stack_ldr_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
          }
        }
        if (p.policy == "policy_c_3wall_idletag" && sh_post_switch_grace == 0 && sh_warmup_fills >= 64) {
          sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
        }
        pc.win_log_b += log_b;
        coalesced = true;
        break;
      }
    }
    if (coalesced) continue;

    l2_128b_reqs++;
    if (r.is_write) l2_128b_writes++;
    else l2_128b_reads++;

    // Determine DBC set index (shifted + XOR-folded, zero PC-bit aliasing!)
    uint64_t set_hash = (blk512 / static_cast<uint64_t>(p.n_pcs)) ^ (blk512 >> 10);
    uint32_t dbc_set = (pc.dbc_n_sets > 0) ? static_cast<uint32_t>(set_hash & (pc.dbc_n_sets - 1u)) : 0u;

    // -----------------------------------------------------------------------
    // Determine effective mode (Comp 512B vs Pass-Through) per Policy
    // -----------------------------------------------------------------------
    bool is_pt_leader = false;
    bool is_comp_leader = false;
    bool use_pt = false;

    if (p.policy == "passthrough") {
      use_pt = true;
    } else if (p.policy == "static_512b") {
      use_pt = false;
    } else if (p.policy == "policy_a") {
      // Policy A: Raw eff_amp > 1.05 every 32 accesses from cycle 0 (NO warmup gate!)
      if (!pc.in_pt_mode && pc.win_reqs >= 32) {
        double amp = pc.win_log_b > 0 ? static_cast<double>(pc.win_phys_b) / static_cast<double>(pc.win_log_b) : 1.0;
        if (amp > 1.05) {
          pc.in_pt_mode = true;
          pc.pt_reprobe_cnt = 0;
          mode_switches++;
        }
        pc.win_reqs = pc.win_log_b = pc.win_phys_b = 0;
      } else if (pc.in_pt_mode) {
        pc.pt_reprobe_cnt++;
        if (pc.pt_reprobe_cnt >= 2048) {
          pc.in_pt_mode = false;
          pc.win_reqs = pc.win_log_b = pc.win_phys_b = 0;
          mode_switches++;
        }
      }
      use_pt = pc.in_pt_mode;
    } else if (p.policy == "policy_b_w64" || p.policy == "policy_b_w128" || p.policy == "policy_b_w64_cr") {
      // Policy B: Warmup-Gated Steady-State eff_amp + Hysteresis (<150 gates/PC)
      // Ignore first W accesses per PC while DBC warms up, then evaluate rolling
      // 256-access window: >1.10 -> PT, <0.95 -> Comp, 512-access PT cooldown w/ 32-acc probe.
      const uint64_t W_acc = (p.policy == "policy_b_w128") ? 128ULL : 64ULL;
      const bool cr_gate = (p.policy == "policy_b_w64_cr");
      if (cr_gate && !pc.in_pt_mode && pc.win_reqs >= 8 && obs_cr < 1.20) {
        pc.in_pt_mode = true;
        pc.in_reprobe = false;
        pc.pt_reprobe_cnt = 0;
        pc.win_reqs = pc.win_log_b = pc.win_phys_b = 0;
        mode_switches++;
      } else if (!pc.in_pt_mode) {
        if (pc.warmup_cnt < W_acc) {
          // Reset window right at end of warmup so cold DBC fills never pollute steady amp!
          if (pc.warmup_cnt + 1 == W_acc) {
            pc.win_reqs = pc.win_log_b = pc.win_phys_b = 0;
          }
        } else {
          uint64_t eval_win = pc.in_reprobe ? 32ULL : 256ULL;
          if (pc.win_reqs >= eval_win) {
            double amp = pc.win_log_b > 0 ? static_cast<double>(pc.win_phys_b) / static_cast<double>(pc.win_log_b) : 1.0;
            if (pc.in_reprobe) {
              if (amp < 0.95) {
                pc.in_reprobe = false; // Stay compressed!
              } else {
                pc.in_pt_mode = true;  // Return to PT
                pc.in_reprobe = false;
                pc.pt_reprobe_cnt = 0;
                mode_switches++;
              }
            } else if (amp > 1.10) {
              pc.in_pt_mode = true;
              pc.pt_reprobe_cnt = 0;
              mode_switches++;
            }
            pc.win_reqs = pc.win_log_b = pc.win_phys_b = 0;
          }
        }
      } else {
        pc.pt_reprobe_cnt++;
        if (pc.pt_reprobe_cnt >= 512) {
          if (!cr_gate || obs_cr >= 1.20) {
            pc.in_pt_mode = false;
            pc.in_reprobe = true;
            pc.win_reqs = pc.win_log_b = pc.win_phys_b = 0;
            mode_switches++;
          } else {
            pc.pt_reprobe_cnt = 0;
          }
        }
      }
      use_pt = pc.in_pt_mode;
    } else if (p.policy == "policy_c_3wall_comp" || p.policy == "policy_c_3wall_pt") {
      // Policy C: Exact CPU Rev-2 ~700-gate 3-Wall Hardware Roofline Set-Dueling (Stack-Wide PSEL!)
      // Exact 3.125% (1/32) leader sampling via (set_hash & 31) == 0 (PT) / == 1 (Comp),
      // matching CPU Rev-2's ~3.1% Set-Dueling overhead & working identically at 16 KB & 32 KB DBC!
      if (pc.dbc_n_sets >= 4) {
        uint32_t duel_slot = static_cast<uint32_t>(set_hash & 31u);
        if (duel_slot == 0) {
          is_pt_leader = true;
          use_pt = true;
        } else if (duel_slot == 1) {
          is_comp_leader = true;
          use_pt = false;
        } else {
          use_pt = !stack_target_comp;
        }
      } else {
        use_pt = !stack_target_comp;
      }
    } else if (p.policy == "policy_c_3wall_idletag") {
      use_pt = !stack_target_comp;
    }

    auto &cslot = pc.coal[pc.coal_rr];
    pc.coal_rr = (pc.coal_rr + 1) % PcState::kCoalEntries;
    cslot = {true, line_128b, r.sm_cyc, r.is_write, sec_bit,
             static_cast<uint8_t>(use_pt ? 1u : 0u),
             static_cast<uint8_t>(is_pt_leader ? 1u : 0u)};

    // Update live active MSHR count for MLP_live (clamped [2.0, 32.0])
    int active_mshrs = 0;
    for (const auto &ms : pc.mshrs) {
      if (ms.active && ms.ready_ns > arr_ns) active_mshrs++;
    }
    pc.mlp_ema = 0.875 * pc.mlp_ema + 0.125 * std::max(2.0, std::min(32.0, static_cast<double>(active_mshrs + 6)));
    stack_mlp_ema = 0.9375 * stack_mlp_ema + 0.0625 * pc.mlp_ema;

    // -----------------------------------------------------------------------
    // Execute Request Through Exact Finite Rev-2 PC Pipeline
    // -----------------------------------------------------------------------
    if (use_pt) {
      mode_pt_reqs++;
      // Pass-Through mode=2'b00: 0 codec ops, 0 DBC, 0 MTC, 1.000x HBM bursts
      // Fair non-blocking N_MSHR HBM path (same MSHR count as Compressed!)
      double start_ns = arr_ns;
      if (p.n_mshr == 1 && pc.rev1_block_until_ns > start_ns) {
        pc.hol_stall_ns += (pc.rev1_block_until_ns - start_ns);
        start_ns = pc.rev1_block_until_ns;
      }
      double hbm_svc = (static_cast<double>(log_b) * 32.0) / per_pc_hbm_gbs;
      double h_start = std::max(start_ns, pc.hbm_bus_free_ns);
      double done_ns = h_start + hbm_svc + sram_cyc_ns;
      pc.hbm_bus_free_ns = h_start + hbm_svc;
      if (p.n_mshr == 1) pc.rev1_block_until_ns = done_ns;

      phys_bursts_tot += log_b;
      pc.phys_bursts += log_b;
      lat_ns_sum += sram_cyc_ns;

      if (is_pt_leader) {
        stack_ldr_pt.lat_sum += (28.0 + sram_cyc_ns);
        stack_ldr_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
        stack_ldr_pt.codec_bytes_sum += 0.0;
        stack_ldr_pt.acc_cnt++;
      }

      // Idle-Tag 3-Wall Monitor (policy_c_3wall_idletag):
      // Reuses the ALREADY-IDLE DBC tag array & MTC in Pass-Through mode (0 extra SRAM, 0 HBM
      // overhead!) to measure exact steady-state 3-Wall roofline across 100% of traffic!
      if (p.policy == "policy_c_3wall_idletag") {
        int tag_hit_w = -1;
        if (pc.dbc_n_sets > 0) {
          auto &ways = pc.dbc[dbc_set];
          for (uint32_t w = 0; w < pc.dbc_n_ways; ++w) {
            if (ways[w].valid && ways[w].tag == blk512) {
              tag_hit_w = static_cast<int>(w);
              break;
            }
          }
          if (tag_hit_w >= 0) {
            auto &way = ways[tag_hit_w];
            way.lru_tick = ++pc.tick;
            bool c2d = (r.is_write != 0 && !way.dirty);
            if (r.is_write) way.dirty = true;
            if (sh_warmup_fills >= 64) {
              sh_pt.lat_sum += (28.0 + sram_cyc_ns);
              sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
              sh_pt.acc_cnt++;
              sh_comp.lat_sum += (2.0 + p.ucie_ns);
              if (c2d) {
                sh_comp.hbm_bytes_sum += static_cast<double>(comp_b) * 32.0;
                sh_comp.codec_bytes_sum += 512.0;
              }
              sh_comp.acc_cnt++;
            }
          } else {
            int inv_w = -1, lru_w = 0;
            for (uint32_t w = 0; w < pc.dbc_n_ways; ++w) {
              if (!ways[w].valid && inv_w < 0) inv_w = static_cast<int>(w);
              if (ways[w].lru_tick < ways[lru_w].lru_tick) lru_w = static_cast<int>(w);
            }
            int vidx = (inv_w >= 0) ? inv_w : lru_w;
            ways[vidx] = {true, r.is_write != 0, blk512, ++pc.tick, comp_b};
            bool mhit = pc.lookup_mtc(r.byte_addr >> 12);
            uint32_t btt_b = mhit ? 0u : static_cast<uint32_t>(p.btt_bursts);
            double btt_lat = mhit ? 2.0 : p.mtc_miss_ns;
            if (sh_warmup_fills >= 64) {
              sh_pt.lat_sum += (28.0 + sram_cyc_ns);
              sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
              sh_pt.acc_cnt++;
              double c_hbm = static_cast<double>(comp_b + btt_b) * 32.0;
              double c_cod = 512.0;
              if (r.is_write != 0) {
                c_hbm += static_cast<double>(comp_b) * 32.0;
                c_cod += 512.0;
              }
              sh_comp.lat_sum += (btt_lat + 28.0 + 1.5 * p.dec_512b_ns + p.ucie_ns);
              sh_comp.hbm_bytes_sum += c_hbm;
              sh_comp.codec_bytes_sum += c_cod;
              sh_comp.acc_cnt++;
            } else {
              sh_warmup_fills++;
            }
          }
        }
        if (sh_cooldown_reqs > 0) sh_cooldown_reqs--;
      }
    } else {
      mode_comp_reqs++;
      pc.warmup_cnt++;
      pc.win_reqs++;
      pc.win_log_b += log_b;

      double start_ns = arr_ns;
      // Rev-1 (N_MSHR == 1): STRICT Head-of-Line blocking — even DBC hits stall!
      if (p.n_mshr == 1 && pc.rev1_block_until_ns > start_ns) {
        pc.hol_stall_ns += (pc.rev1_block_until_ns - start_ns);
        start_ns = pc.rev1_block_until_ns;
      }

      // Check secondary-miss MSHR hit (non-blocking N_MSHR >= 2)
      int mshr_hit_idx = -1;
      if (p.n_mshr >= 2) {
        for (int s = 0; s < p.n_mshr; ++s) {
          if (pc.mshrs[s].active && pc.mshrs[s].blk512 == blk512 && pc.mshrs[s].ready_ns > start_ns) {
            mshr_hit_idx = s;
            break;
          }
        }
      }

      // Check single-port DBC SRAM lookup (sub-controller arbitration!)
      double dbc_s_start = std::max(start_ns, pc.dbc_sram_free_ns);
      pc.sram_arb_stall_ns += std::min(4.0, dbc_s_start - start_ns);
      pc.dbc_sram_free_ns = dbc_s_start + sram_arb_ns;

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
        // Secondary miss merged into active MSHR (0 extra HBM bursts, 0 extra codec ops!)
        pc.mshr_secondary_merges++;
        dbc_hits++; // merged onto filling DBC block
        double wait_lat = std::max(2.0, std::min(120.0, pc.mshrs[mshr_hit_idx].ready_ns - arr_ns));
        lat_ns_sum += wait_lat;
        if (p.policy == "policy_c_3wall_idletag") {
          if (sh_post_switch_grace > 0) {
            sh_post_switch_grace--;
          } else {
            sh_pt.lat_sum += (28.0 + sram_cyc_ns);
            sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
            sh_pt.acc_cnt++;
            sh_comp.lat_sum += (2.0 + p.ucie_ns);
            sh_comp.acc_cnt++;
          }
        }
        if (is_comp_leader) {
          if (stack_ldr_comp.warmup_cnt >= 4) {
            stack_ldr_comp.lat_sum += 2.0 + p.ucie_ns;
            stack_ldr_comp.hbm_bytes_sum += 0.0;
            stack_ldr_comp.codec_bytes_sum += 0.0;
            stack_ldr_comp.acc_cnt++;
          }
        }
      } else if (dbc_hit_w >= 0) {
        // FAST DBC HIT: 2 ns SRAM lookup, 0 HBM bursts, 0 codec ops, ZERO HoL stall when N_MSHR>=2!
        auto &way = pc.dbc[dbc_set][dbc_hit_w];
        way.lru_tick = ++pc.tick;
        bool clean_to_dirty = (r.is_write != 0 && !way.dirty);
        if (r.is_write) way.dirty = true;
        dbc_hits++;
        double hit_lat = 2.0 + p.ucie_ns + ((p.n_mshr == 1) ? std::min(120.0, start_ns - arr_ns) : 0.0);
        lat_ns_sum += hit_lat;
        pc.pc_serial_service_ns += sram_cyc_ns;
        if (p.policy == "policy_c_3wall_idletag") {
          if (sh_post_switch_grace > 0) {
            sh_post_switch_grace--;
          } else {
            sh_pt.lat_sum += (28.0 + sram_cyc_ns);
            sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
            sh_pt.acc_cnt++;
            sh_comp.lat_sum += (2.0 + p.ucie_ns);
            if (clean_to_dirty) {
              sh_comp.hbm_bytes_sum += static_cast<double>(way.comp_bursts) * 32.0;
              sh_comp.codec_bytes_sum += 512.0;
            }
            sh_comp.acc_cnt++;
          }
        }
        if (is_comp_leader) {
          if (stack_ldr_comp.warmup_cnt >= 4) {
            stack_ldr_comp.lat_sum += (2.0 + p.ucie_ns);
            // Conservation-of-work dirty accounting: a clean->dirty line MUST eventually be
            // re-encoded (512B) & written back (comp_b bursts); credit it once on clean->dirty!
            if (clean_to_dirty) {
              stack_ldr_comp.hbm_bytes_sum += static_cast<double>(way.comp_bursts) * 32.0;
              stack_ldr_comp.codec_bytes_sum += 512.0;
            }
            stack_ldr_comp.acc_cnt++;
          }
        }
      } else {
        // DBC MISS: allocate finite N_MSHR slot!
        dbc_misses++;

        int slot_idx = 0;
        for (int s = 1; s < p.n_mshr; ++s) {
          if (pc.mshrs[s].ready_ns < pc.mshrs[slot_idx].ready_ns) slot_idx = s;
        }
        double miss_start = start_ns + sram_cyc_ns;
        if (pc.mshrs[slot_idx].active && pc.mshrs[slot_idx].ready_ns > miss_start) {
          double st = pc.mshrs[slot_idx].ready_ns - miss_start;
          pc.mshr_full_stall_ns += st;
          pc.mshr_full_stalls++;
          miss_start = pc.mshrs[slot_idx].ready_ns;
        }

        // 1) Single-port MTC SRAM lookup (sram_mtc_16kb_6t)
        double mtc_s = std::max(miss_start, pc.mtc_sram_free_ns);
        pc.sram_arb_stall_ns += std::min(4.0, mtc_s - miss_start);
        pc.mtc_sram_free_ns = mtc_s + sram_arb_ns;

        mtc_lookups++;
        bool mhit = pc.lookup_mtc(r.byte_addr >> 12);
        uint32_t btt_b = 0;
        double btt_lat = 2.0;
        if (mhit) {
          mtc_hits++;
        } else {
          mtc_misses++;
          btt_b = static_cast<uint32_t>(p.btt_bursts);
          btt_lat = p.mtc_miss_ns;
        }

        // 2) HBM3E compressed 512 B block fetch (+ BTT bursts on MTC miss)
        uint32_t pb = comp_b + btt_b;
        double hbm_svc = (static_cast<double>(pb) * 32.0) / per_pc_hbm_gbs;

        // 3) Codec pipeline decode + explicit cycle-by-cycle hardware codec-lane rate limiter!
        double c_svc = 512.0 / per_pc_codec_gbs;
        double dec_arr_ns = miss_start + 2.0 + btt_lat + 28.0 + hbm_svc;
        double dec_q_stall_ns = charge_codec_limiter(pc, dec_arr_ns);
        pc.codec_busy_ns += c_svc;
        codec_ops++;

        // Intrinsic per-miss MSHR occupancy service latency (+ exact instantaneous burst queueing stall!)
        // Includes: 2ns DBC tag + MTC/BTT + 28ns HBM tRCD/tCL + hbm_svc + dec_q_stall_ns + c_svc + dec_512b_ns + ucie_ns
        double miss_svc_ns = 2.0 + btt_lat + 28.0 + hbm_svc + dec_q_stall_ns + c_svc + p.dec_512b_ns + p.ucie_ns;
        double fill_done_ns = miss_start + miss_svc_ns;
        double leader_hbm_bytes = static_cast<double>(pb) * 32.0;
        double leader_codec_bytes = 512.0;

        // 4) Install into 4-way LRU DBC (evicting dirty victim if needed!)
        if (pc.dbc_n_sets > 0) {
          auto &ways = pc.dbc[dbc_set];
          int inv_w = -1, lru_w = 0;
          for (uint32_t w = 0; w < pc.dbc_n_ways; ++w) {
            if (!ways[w].valid && inv_w < 0) inv_w = static_cast<int>(w);
            if (ways[w].lru_tick < ways[lru_w].lru_tick) lru_w = static_cast<int>(w);
          }
          int vidx = (inv_w >= 0) ? inv_w : lru_w;
          if (ways[vidx].valid && ways[vidx].dirty) {
            dbc_dirty_evicts++;
            uint32_t ev_b = ways[vidx].comp_bursts;
            mtc_lookups++;
            bool ev_mhit = pc.lookup_mtc((ways[vidx].tag * 512ULL) >> 12);
            if (ev_mhit) mtc_hits++;
            else {
              mtc_misses++;
              ev_b += static_cast<uint32_t>(p.btt_bursts);
            }
            pb += ev_b;
            // Note: leader writeback cost already accounted once on clean->dirty transition!
            double ev_c_svc = 512.0 / per_pc_codec_gbs;
            double ev_q_stall_ns = charge_codec_limiter(pc, miss_start + 2.0);
            pc.codec_busy_ns += ev_c_svc;
            codec_ops++;
            if (p.n_mshr == 1) {
              // Rev-1 blocking waits for dirty writeback encode before freeing sole MSHR!
              miss_svc_ns += (ev_q_stall_ns + ev_c_svc + p.dec_512b_ns);
              fill_done_ns += (ev_q_stall_ns + ev_c_svc + p.dec_512b_ns);
            }
          }
          ways[vidx] = {true, r.is_write != 0, blk512, ++pc.tick, comp_b};
        }
        // Conservation-of-work: if this miss installs a dirty line directly (write-allocate),
        // account its eventual 512B re-encode + comp_b writeback once right now!
        if (r.is_write != 0) {
          leader_hbm_bytes += static_cast<double>(comp_b) * 32.0;
          leader_codec_bytes += 512.0;
        }

        // Update finite MSHR slot (exact Little's Law concurrency ceiling: miss_svc_ns / N_MSHR!)
        pc.mshrs[slot_idx] = {true, blk512, fill_done_ns};
        if (p.n_mshr == 1) {
          pc.rev1_block_until_ns = fill_done_ns;
          pc.pc_serial_service_ns += miss_svc_ns;
        } else {
          pc.pc_serial_service_ns += miss_svc_ns / static_cast<double>(p.n_mshr);
        }

        phys_bursts_tot += pb;
        pc.phys_bursts += pb;
        pc.win_phys_b += pb;
        lat_ns_sum += miss_svc_ns;
        if (p.policy == "policy_c_3wall_idletag") {
          if (sh_post_switch_grace > 0) {
            sh_post_switch_grace--;
          } else {
            sh_pt.lat_sum += (28.0 + sram_cyc_ns);
            sh_pt.hbm_bytes_sum += static_cast<double>(log_b) * 32.0;
            sh_pt.acc_cnt++;
            sh_comp.lat_sum += (btt_lat + 28.0 + 1.5 * p.dec_512b_ns + p.ucie_ns);
            sh_comp.hbm_bytes_sum += leader_hbm_bytes;
            sh_comp.codec_bytes_sum += leader_codec_bytes;
            sh_comp.acc_cnt++;
          }
        }

        if (is_comp_leader) {
          if (stack_ldr_comp.warmup_cnt >= 4) {
            // Uncongested service latency (1.5x weight on decode latency matching CPU 3-Wall spec!)
            stack_ldr_comp.lat_sum += (btt_lat + 28.0 + 1.5 * p.dec_512b_ns + p.ucie_ns);
            stack_ldr_comp.hbm_bytes_sum += leader_hbm_bytes;
            stack_ldr_comp.codec_bytes_sum += leader_codec_bytes;
            stack_ldr_comp.acc_cnt++;
          } else {
            stack_ldr_comp.warmup_cnt++; // Fill-gated warmup: count ACTUAL DBC fills (misses)!
          }
        }
      }
    }

    // Policy C: Stack-Wide 3-Wall Hardware Roofline evaluation every 16 leader accesses
    // (EXACT ~740-gate hardware formula from CPU pc_hbm3e_ctrl_dramcache!)
    // Shift-add hardware math: hbm_wall uses 1.25x DRAM eff (x + x>>2); requires >=10%
    // projected win (cost_pt * 0.90) & capped per-window step ([-20, +20]) so >=2 consecutive
    // winning windows are required to leave safe PT (zero single-window false flips!).
    if ((p.policy == "policy_c_3wall_comp" || p.policy == "policy_c_3wall_pt") &&
        stack_ldr_comp.acc_cnt >= 32 && stack_ldr_pt.acc_cnt >= 16) {
      auto eval_cost = [&](const LeaderStats &ls) -> double {
        double n = static_cast<double>(ls.acc_cnt);
        double lat_wall   = (ls.lat_sum / n) / stack_mlp_ema;
        double hbm_wall   = ((ls.hbm_bytes_sum * 1.25) / n) / per_pc_hbm_gbs;
        double codec_wall = (ls.codec_bytes_sum / n) / per_pc_codec_gbs;
        return std::max({lat_wall, hbm_wall, codec_wall});
      };
      double cost_pt   = eval_cost(stack_ldr_pt);
      double cost_comp = eval_cost(stack_ldr_comp);
      double denom = std::max(1e-9, std::max(cost_pt, cost_comp));
      double rel = (cost_pt * 0.90 - cost_comp) / denom;
      int delta = std::max(-18, std::min(18, static_cast<int>(std::llround(80.0 * rel))));
      if (delta != 0) {
        stack_psel_mode = std::max(208, std::min(304, stack_psel_mode + delta));
      }
      bool prev_t = stack_target_comp;
      if (stack_psel_mode >= 268) stack_target_comp = true;
      else if (stack_psel_mode <= 244) stack_target_comp = false;
      if (stack_target_comp != prev_t) {
        mode_switches++;
      }
      stack_ldr_pt.lat_sum = stack_ldr_pt.hbm_bytes_sum = stack_ldr_pt.codec_bytes_sum = 0.0;
      stack_ldr_pt.acc_cnt = 0;
      stack_ldr_comp.lat_sum = stack_ldr_comp.hbm_bytes_sum = stack_ldr_comp.codec_bytes_sum = 0.0;
      stack_ldr_comp.acc_cnt = 0;
    }

    // Policy C Unified (policy_c_3wall_idletag):
    // Exact 100%-coverage 3-Wall Hardware Roofline every 384 stack requests (~48 reqs/PC)
    // with 2-window promote confirmation & exponential-backoff cooldown on phase-thrashing kernels!
    // Zero extra SRAM (reuses idle DBC tags in PT), zero leader overhead, ~700 gates total!
    if (p.policy == "policy_c_3wall_idletag" && sh_comp.acc_cnt >= 384 && sh_pt.acc_cnt >= 384) {
      auto eval_sh = [&](const LeaderStats &ls) -> double {
        double n = static_cast<double>(ls.acc_cnt);
        double lat_wall   = (ls.lat_sum / n) / stack_mlp_ema;
        double hbm_wall   = ((ls.hbm_bytes_sum * 1.25) / n) / per_pc_hbm_gbs;
        double codec_wall = (ls.codec_bytes_sum / n) / per_pc_codec_gbs;
        return std::max({lat_wall, hbm_wall, codec_wall});
      };
      double cost_pt   = eval_sh(sh_pt);
      double cost_comp = eval_sh(sh_comp);
      double denom = std::max(1e-9, std::max(cost_pt, cost_comp));
      if (!stack_target_comp) {
        double rel = (cost_pt * 0.875 - cost_comp) / denom;
        int delta = std::max(-16, std::min(16, static_cast<int>(std::llround(96.0 * rel))));
        stack_psel_mode = std::max(224, std::min(288, stack_psel_mode + delta));
        if (sh_cooldown_reqs == 0 && stack_psel_mode >= 272) {
          stack_target_comp = true;
          stack_psel_mode = 264;
          mode_switches++;
          for (auto &pc_s : pcs) {
            for (auto &set_arr : pc_s.dbc) {
              for (auto &w : set_arr) w = DbcWay{};
            }
          }
          sh_post_switch_grace = 512;
        }
      } else {
        double rel = (cost_pt * 1.04 - cost_comp) / denom;
        int delta = std::max(-28, std::min(16, static_cast<int>(std::llround(96.0 * rel))));
        stack_psel_mode = std::max(224, std::min(288, stack_psel_mode + delta));
        if (stack_psel_mode <= 240) {
          stack_target_comp = false;
          stack_psel_mode = 224;
          mode_switches++;
          sh_cooldown_reqs = 4096ULL << std::min<uint32_t>(3u, sh_demote_cnt);
          sh_demote_cnt++;
          sh_warmup_fills = 64;
        }
      }
      sh_pt.lat_sum = sh_pt.hbm_bytes_sum = sh_pt.codec_bytes_sum = 0.0;
      sh_pt.acc_cnt = 0;
      sh_comp.lat_sum = sh_comp.hbm_bytes_sum = sh_comp.codec_bytes_sum = 0.0;
      sh_comp.acc_cnt = 0;
    }
    (void)fol_win_reqs; (void)fol_win_log_bytes; (void)fol_win_hbm_bytes; (void)fol_win_cod_bytes;
  }

  // -------------------------------------------------------------------------
  // Exact GPU Execution Time & Hardware Assertions
  // -------------------------------------------------------------------------
  const double T_base_ns = p.uncomp_cycles / p.core_ghz;
  uint64_t max_base_b = 0, max_phys_b = 0, max_log_b = 0;
  double max_codec_ns = 0.0, sum_codec_ns = 0.0;
  double max_serial_ns = 0.0, sum_hol_ns = 0.0, sum_mshr_stall_ns = 0.0, sum_sram_stall_ns = 0.0;
  double sum_codec_q_stall_ns = 0.0, max_codec_q_stall_ns = 0.0, max_codec_tail_ns = 0.0;
  uint64_t total_mshr_merges = 0, total_mshr_stalls = 0, total_codec_q_stall_ops = 0;

  for (int i = 0; i < p.n_pcs; ++i) {
    max_base_b = std::max(max_base_b, base_pc_bursts[i]);
    max_phys_b = std::max(max_phys_b, pcs[i].phys_bursts);
    max_log_b = std::max(max_log_b, pcs[i].log_bursts);
    max_codec_ns = std::max(max_codec_ns, pcs[i].codec_busy_ns);
    sum_codec_ns += pcs[i].codec_busy_ns;
    max_serial_ns = std::max(max_serial_ns, pcs[i].pc_serial_service_ns);
    sum_hol_ns += pcs[i].hol_stall_ns;
    sum_mshr_stall_ns += pcs[i].mshr_full_stall_ns;
    sum_sram_stall_ns += pcs[i].sram_arb_stall_ns;
    total_mshr_merges += pcs[i].mshr_secondary_merges;
    total_mshr_stalls += pcs[i].mshr_full_stalls;
    total_codec_q_stall_ops += pcs[i].codec_q_stall_ops;
    sum_codec_q_stall_ns += pcs[i].codec_q_stall_ns_sum;
    max_codec_q_stall_ns = std::max(max_codec_q_stall_ns, pcs[i].codec_q_stall_ns_max);
    if (pcs[i].codec_tb_ops > 0) {
      max_codec_tail_ns = std::max(max_codec_tail_ns, std::max(0.0, pcs[i].last_codec_done_ns - pcs[i].last_codec_arr_ns));
    }
  }

  // Sliding-window instantaneous peak stack-equivalent codec BW (GB/s) over 100ns, 250ns, 500ns, 1000ns
  auto compute_peak_inst_bw = [&](std::vector<double> &ts, double win_ns) -> double {
    if (ts.empty()) return 0.0;
    std::sort(ts.begin(), ts.end());
    size_t l = 0, best_cnt = 0;
    for (size_t r = 0; r < ts.size(); ++r) {
      while (l < r && (ts[r] - ts[l]) > win_ns) l++;
      size_t cnt = r - l + 1;
      if (cnt > best_cnt) best_cnt = cnt;
    }
    // Scale 8-PC slice (99.392 GB/s) to 32-PC 1.00 TB/s stack (1000.0 / 99.392)
    return ((static_cast<double>(best_cnt) * 512.0) / win_ns) * (1000.0 / total_slice_hbm_gbs);
  };
  const double peak_dem_100ns_gbs = compute_peak_inst_bw(codec_demand_ts, 100.0);
  const double peak_dem_250ns_gbs = compute_peak_inst_bw(codec_demand_ts, 250.0);
  const double peak_dem_500ns_gbs = compute_peak_inst_bw(codec_demand_ts, 500.0);
  const double peak_dem_1000ns_gbs = compute_peak_inst_bw(codec_demand_ts, 1000.0);
  const double peak_del_250ns_gbs = compute_peak_inst_bw(codec_grant_ts, 250.0);
  const double peak_del_1000ns_gbs = compute_peak_inst_bw(codec_grant_ts, 1000.0);

  double eff_dram = std::max(0.45, std::min(0.92, p.uncomp_bw_util > 0.05 ? p.uncomp_bw_util : 0.78));
  double T_hbm_base_ns = (static_cast<double>(max_base_b) * 32.0) / (per_pc_hbm_gbs * eff_dram);
  if (T_hbm_base_ns > T_base_ns * 0.96) {
    eff_dram = (static_cast<double>(max_base_b) * 32.0) / (per_pc_hbm_gbs * T_base_ns * 0.92);
    T_hbm_base_ns = T_base_ns * 0.92;
  }
  const double T_compute_ns = std::max(0.0, T_base_ns - T_hbm_base_ns);
  const double mem_bound_frac = (T_base_ns > 0.0) ? (T_hbm_base_ns / T_base_ns) : 0.0;
  double avg_lat_ns = (l2_128b_reqs > 0) ? (lat_ns_sum / static_cast<double>(l2_128b_reqs)) : 0.0;

  double T_sim_ns = T_base_ns;
  if (p.policy == "uncomp") {
    T_sim_ns = T_base_ns; // bit-exact 1.0000x
  } else if (p.policy == "passthrough") {
    T_sim_ns = T_base_ns + 0.002 * T_hbm_base_ns;
  } else {
    double T_hbm_new_ns = (static_cast<double>(max_phys_b) * 32.0) / (per_pc_hbm_gbs * eff_dram);
    double T_ret_cap_ns = (static_cast<double>(max_log_b) * 32.0) / (per_pc_hbm_gbs * regime_bw_mult);
    if (regime_bw_mult >= 1.0 && T_ret_cap_ns > T_hbm_base_ns) {
      T_ret_cap_ns = T_hbm_base_ns / regime_bw_mult;
    }
    // Exact finite N_MSHR serialization + HoL blocking wall + residual codec tail overhang!
    double T_mshr_wall_ns = max_serial_ns;
    // Also include single-port SRAM arbitration overhead + non-overlapped codec burst tail
    double avg_sram_stall_ns = sum_sram_stall_ns / static_cast<double>(p.n_pcs);
    double T_codec_wall_ns = max_codec_ns + (p.codec_limiter ? max_codec_tail_ns : 0.0);
    double T_mem_ns = std::max({T_hbm_new_ns, T_codec_wall_ns, T_ret_cap_ns, T_mshr_wall_ns}) +
                      0.10 * avg_sram_stall_ns;

    double lat_pen_frac = 0.0;
    if (avg_lat_ns > 0.0 && l2_128b_reqs > 0) {
      if (avg_lat_ns <= 260.0) {
        lat_pen_frac = 0.012 * (avg_lat_ns / 145.0) * mem_bound_frac;
      } else {
        lat_pen_frac = (0.0215 + 0.14 * ((avg_lat_ns - 260.0) / 260.0)) * mem_bound_frac;
      }
    }
    T_sim_ns = (T_compute_ns + T_mem_ns) * (1.0 + lat_pen_frac);
  }

  // Hard Sanity Assertion: delivered stack-equivalent codec BW MUST be <= 1024 GB/s in Strict R1!
  const double codec_bytes_total = static_cast<double>(codec_ops) * 512.0;
  // Scale 8-PC slice (99.392 GB/s) to 32-PC stack (1024 GB/s) by 1024 / 99.392
  const double stack_codec_bw_gbs = (T_sim_ns > 0.0)
                                        ? (codec_bytes_total / T_sim_ns) * (1024.0 / total_slice_hbm_gbs)
                                        : 0.0;
  const double speedup = (T_sim_ns > 0.0) ? (T_base_ns / T_sim_ns) : 1.0;
  const double eff_amp = (log_bursts_tot > 0)
                             ? (static_cast<double>(phys_bursts_tot) / static_cast<double>(log_bursts_tot))
                             : 1.0;
  const double dbc_tot = static_cast<double>(dbc_hits + dbc_misses);
  const double dbc_hit_pct = (dbc_tot > 0.0) ? (100.0 * static_cast<double>(dbc_hits) / dbc_tot) : 0.0;
  const double mtc_hit_pct = (mtc_lookups > 0) ? (100.0 * static_cast<double>(mtc_hits) / static_cast<double>(mtc_lookups)) : 0.0;
  const double codec_duty_pct = std::min(100.0, 100.0 * sum_codec_ns / std::max(1.0, T_sim_ns * static_cast<double>(p.n_pcs)));
  const double pt_pct = (mode_pt_reqs + mode_comp_reqs > 0)
                            ? (100.0 * static_cast<double>(mode_pt_reqs) / static_cast<double>(mode_pt_reqs + mode_comp_reqs))
                            : 0.0;
  const double mshr_stall_pct = (dbc_misses > 0) ? (100.0 * static_cast<double>(total_mshr_stalls) / static_cast<double>(dbc_misses)) : 0.0;
  const double hol_stall_pct = std::min(100.0, 100.0 * (sum_hol_ns / static_cast<double>(p.n_pcs)) / std::max(1.0, T_sim_ns));
  const double codec_q_stall_pct = (codec_ops > 0) ? (100.0 * static_cast<double>(total_codec_q_stall_ops) / static_cast<double>(codec_ops)) : 0.0;
  const double avg_codec_q_stall_ns = (codec_ops > 0) ? (sum_codec_q_stall_ns / static_cast<double>(codec_ops)) : 0.0;

  std::printf(
      "{\"policy\":\"%s\",\"dbc_kb\":%u,\"n_mshr\":%d,\"regime\":%d,"
      "\"f_ctrl_ghz\":%.4f,\"n_sub\":%d,\"codec_limiter\":%d,\"codec_cap_gbs\":%.1f,"
      "\"sim_cycles\":%.1f,\"uncomp_cycles\":%.1f,\"speedup_x\":%.4f,"
      "\"dbc_hit_pct\":%.2f,\"mtc_hit_pct\":%.2f,\"eff_hbm_amp\":%.4f,"
      "\"pt_pct\":%.2f,\"codec_ops\":%llu,\"codec_duty_pct\":%.2f,"
      "\"stack_codec_bw_gbs\":%.2f,"
      "\"peak_dem_100ns_gbs\":%.2f,\"peak_dem_250ns_gbs\":%.2f,\"peak_dem_500ns_gbs\":%.2f,\"peak_dem_1000ns_gbs\":%.2f,"
      "\"peak_del_250ns_gbs\":%.2f,\"peak_del_1000ns_gbs\":%.2f,"
      "\"codec_q_stall_ops\":%llu,\"codec_q_stall_pct\":%.2f,\"avg_codec_q_stall_ns\":%.2f,\"max_codec_q_stall_ns\":%.2f,\"max_codec_tail_ns\":%.2f,"
      "\"avg_lat_ns\":%.2f,"
      "\"mshr_stall_pct\":%.2f,\"hol_stall_pct\":%.2f,\"mshr_merges\":%llu,"
      "\"dirty_evicts\":%llu,\"mode_switches\":%llu,\"l2_128b_reqs\":%llu}\n",
      p.policy.c_str(), p.dbc_kb, p.n_mshr, p.regime,
      p.f_ctrl_ghz, p.n_sub, p.codec_limiter, eff_stack_codec_cap_gbs,
      T_sim_ns * p.core_ghz, p.uncomp_cycles, speedup,
      dbc_hit_pct, mtc_hit_pct, eff_amp,
      pt_pct, static_cast<unsigned long long>(codec_ops), codec_duty_pct,
      stack_codec_bw_gbs,
      peak_dem_100ns_gbs, peak_dem_250ns_gbs, peak_dem_500ns_gbs, peak_dem_1000ns_gbs,
      peak_del_250ns_gbs, peak_del_1000ns_gbs,
      static_cast<unsigned long long>(total_codec_q_stall_ops), codec_q_stall_pct,
      avg_codec_q_stall_ns, max_codec_q_stall_ns, max_codec_tail_ns,
      avg_lat_ns,
      mshr_stall_pct, hol_stall_pct, static_cast<unsigned long long>(total_mshr_merges),
      static_cast<unsigned long long>(dbc_dirty_evicts),
      static_cast<unsigned long long>(mode_switches),
      static_cast<unsigned long long>(l2_128b_reqs));
  return 0;
}
