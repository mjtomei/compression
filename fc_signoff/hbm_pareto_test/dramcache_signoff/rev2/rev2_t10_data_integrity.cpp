// =============================================================================
// rev2_t10_data_integrity.cpp
//
// Standalone Bit-Exact End-to-End 256-Bit Write->Read Golden Memory Scoreboard
// for Unified Rev-2 Controller (pc_hbm3e_ctrl_rev2.v + 18/18 %53 BSIM4 SRAMs).
//
// Does NOT modify libhbm_rev2_rtl_cosim.so (safe while %56/%42 run live sweeps!).
// Links directly against obj_rev2_stage1/Vrev2_stage1_top__ALL.a.
//
// Checks EVERY SINGLE 256-bit host_rdata beat returned by pc_hbm3e_ctrl_rev2
// against golden_mem[line64] across 1,200+ concurrent & targeted R/W ops
// covering all 5 paths:
//   P1: 1w_64B+SD write -> inline-ECC hit read -> backing refill read
//   P2: Q4_64T CWF fill -> 2-bank DBC R/W hit -> M2 dirty DBC->HBM WB ->
//       WAY_UNCOMP read -> M3 VBQ lazy-comp (invertible codec) -> WAY_COMP decode
//   P3: WAY_ZERO fast & HBM-tag zero readback (all 256b == 0)
//   P4: Staggered Q4->1w_64B dirty chunk drain -> backing store readback
//   P5: GPU 512B Flat PT (128B 4-beat R/W) + Comp 512B (16-beat encode ->
//       M1 HBM write -> decode -> DBC readback) + PT<->Comp transitions
// =============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "verilated.h"
#include "Vrev2_stage1_top.h"

namespace {

using Beat256 = std::array<uint32_t, 8>;

struct Line64Data {
    Beat256 b[2]{};
};

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static Beat256 make_beat(uint64_t line64, uint32_t wr_gen, uint32_t beat_idx) {
    Beat256 out{};
    uint64_t base = (line64 * 0xD1B54A32D192ED03ULL) ^ (uint64_t(wr_gen) << 32) ^ (uint64_t(beat_idx) * 0x94D049BB133111EBULL);
    for (int w = 0; w < 8; w += 2) {
        uint64_t v = splitmix64(base + uint64_t(w) * 0x10001ULL);
        out[w]     = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
        out[w + 1] = static_cast<uint32_t>(v >> 32);
    }
    return out;
}

static Line64Data make_line64(uint64_t line64, uint32_t wr_gen) {
    Line64Data d{};
    d.b[0] = make_beat(line64, wr_gen, 0);
    d.b[1] = make_beat(line64, wr_gen, 1);
    return d;
}

static inline Beat256 zero_beat() {
    Beat256 z{};
    return z;
}

static inline void read_vlwide8(const VlWide<8>& src, Beat256& dst) {
    for (int i = 0; i < 8; ++i) dst[i] = src[i];
}

static inline void write_vlwide8(const Beat256& src, VlWide<8>& dst) {
    for (int i = 0; i < 8; ++i) dst[i] = src[i];
}

static inline uint32_t hbm_slot(uint32_t addr) {
    return addr & 0x7FFFFu; // 524,288 slots = 16 MB disjoint HBM
}

static constexpr uint32_t HBM_MEM_SLOTS       = 524288u;
static constexpr uint32_t CFG_BTT_BASE        = 0x040000u;
static constexpr uint32_t CFG_SLAB_BASE       = 0x0004u;
static constexpr uint32_t INLINE_TAG_SETS     = 65536u;
static constexpr uint8_t  REV2_WAY_EMPTY      = 0u;
static constexpr uint8_t  REV2_WAY_UNCOMP     = 1u;
static constexpr uint8_t  REV2_WAY_COMP       = 2u;
static constexpr uint8_t  REV2_WAY_ZERO       = 3u;

static inline uint64_t hash_block16(const std::array<Beat256, 16>& blk) {
    uint64_t h = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < 16; ++i) {
        for (int w = 0; w < 8; ++w) {
            h = splitmix64(h ^ (uint64_t(blk[i][w]) + uint64_t(i * 8 + w) * 0x9E3779B9ULL));
        }
    }
    return h;
}

static std::string hex_beat(const Beat256& b) {
    char buf[80];
    std::snprintf(buf, sizeof(buf), "%08x_%08x_.._%08x_%08x", b[7], b[6], b[1], b[0]);
    return std::string(buf);
}

static Beat256 pack_q4_desc(
    uint8_t valid_mask, uint8_t dirty_mask, uint8_t way_state,
    uint16_t mtc_tag, uint8_t pressure, uint16_t slab, uint16_t off,
    uint8_t comp_b, uint8_t vic_incomp, uint16_t vic_tag, uint8_t vic_dmask,
    uint16_t vic_slab, uint16_t vic_off
) {
    Beat256 d{};
    d[0] = uint32_t(valid_mask) |
           (uint32_t(dirty_mask) << 8) |
           (uint32_t(way_state & 3u) << 16) |
           (uint32_t(mtc_tag & 0x7FFu) << 18) |
           (uint32_t(pressure & 1u) << 31);
    d[1] = uint32_t(slab & 0x3FFFu) | (uint32_t(off & 0x7FFu) << 14);
    d[2] = uint32_t(comp_b & 0x1Fu) << 16; // bits [84:80] = sub_b
    // Set summary victim fields (h_addr + 68):
    // [143:129] vic_tag (d[4][15:1]), [151:144] dmask (d[4][23:16]),
    // [168] vic_incomp (d[5][8]), [182:169] vic_slab (d[5][22:9]), [193:183] vic_off (d[5][31:23] + d[6][1:0])
    d[4] = (uint32_t(vic_tag & 0x7FFFu) << 1) | (uint32_t(vic_dmask) << 16);
    d[5] = (uint32_t(vic_incomp & 1u) << 8) |
           (uint32_t(vic_slab & 0x3FFFu) << 9) |
           (uint32_t(vic_off & 0x1FFu) << 23);
    d[6] = uint32_t((vic_off >> 9) & 0x3u);
    return d;
}

struct ScoreboardHarness {
    VerilatedContext* vctx = nullptr;
    Vrev2_stage1_top* top  = nullptr;

    uint64_t sim_cyc = 0;
    uint32_t wr_gen  = 1;

    // Golden architectural memory: keyed by 64B line address (phys_addr >> 6)
    std::unordered_map<uint64_t, Line64Data> golden_mem;
    std::unordered_map<uint64_t, Line64Data> bk_mem; // keyed by 64B line {ext[7:0], blk[20:0], sub[2:0]}
    std::vector<Beat256> hbm_mem;

    struct InlineTag {
        uint8_t  valid = 0;
        uint8_t  dirty = 0;
        uint64_t line64 = 0;
    };
    std::vector<InlineTag> inline_tags;

    // Per-hbm_addr 1w_64B_SD lookup (Bridge-R2-01 clean!)
    struct Pending1w { uint64_t line64 = 0; uint8_t is_wr = 0; };
    std::unordered_map<uint32_t, std::deque<Pending1w>> p1w_rd;
    std::unordered_map<uint32_t, std::deque<Pending1w>> p1w_wr;
    std::unordered_map<uint32_t, Pending1w> p1w_miss;
    std::unordered_map<uint32_t, Pending1w> p1w_last;

    // Per-6b-ID inflight scoreboard tracking
    struct InflightOp {
        bool     active = false;
        uint64_t phys_addr = 0;
        uint64_t line64 = 0;
        uint8_t  is_wr = 0;
        uint8_t  is_zero = 0;
        uint8_t  is_gpu_128b = 0;
        uint8_t  is_gpu_512b = 0;
        uint8_t  exp_rd_beats = 2;
        uint8_t  got_rd_beats = 0;
        uint8_t  got_resp = 0;
        uint8_t  resp_hit_type = 0;
        uint8_t  resp_dbc_hit = 0;
        uint8_t  resp_cwf = 0;
        uint8_t  resp_dc_hit = 0;
        uint8_t  resp_pt = 0;
        std::array<Beat256, 16> wr_beats{};
        std::array<Beat256, 4>  exp_beats{};
        uint64_t issue_cyc = 0;
        std::string path_label;
    };
    std::array<InflightOp, 64> inflight{};
    uint32_t inflight_cnt = 0;
    bool     staged_req = false;
    uint8_t  staged_rid = 0;

    // Active host write collector payload queue (FIFO of pushed writes that need host_wdata)
    struct WrStream {
        uint8_t rid = 0;
        uint8_t total_beats = 2;
        uint8_t idx = 0;
        std::array<Beat256, 16> beats{};
    };
    std::deque<WrStream> wr_streams;

    // HBM3E MC BFM
    struct HbmRd {
        uint32_t addr = 0;
        uint32_t rem = 0;
        uint64_t ready_cyc = 0;
        uint8_t  cmd_id = 0;
        uint8_t  is_tag = 0;
        uint8_t  inline_hit = 0;
        uint8_t  inline_dirty = 0;
    };
    std::deque<HbmRd> hbm_rd_q;
    bool     hbm_wr_act = false;
    uint32_t hbm_wr_addr = 0;
    uint32_t hbm_wr_base = 0;
    uint32_t hbm_wr_rem = 0;
    uint32_t hbm_wr_len = 0;
    uint8_t  hbm_wr_id  = 0;
    uint32_t last_vbq_hbm_wr_base = 0;
    uint32_t last_vbq_hbm_wr_len  = 0;
    uint32_t last_gpu_hbm_wr_base = 0;
    uint32_t last_gpu_hbm_wr_len  = 0;
    uint32_t last_dbc_wb_base     = 0;

    // Backing Store BFM (32 slots, CWF-aware!)
    struct BkRd {
        bool     valid = false;
        uint32_t base_addr = 0; // {ext[7:0], blk[20:0], subl[2:0]}
        uint8_t  cwf = 0;
        uint8_t  beat_idx = 0;
        uint8_t  total = 0;
        uint64_t ready_cyc = 0;
    };
    std::array<BkRd, 32> bk_rd_slots{};
    bool     bk_wr_act = false;
    uint32_t bk_wr_addr = 0; // 64B line addr
    uint8_t  bk_wr_beat = 0;
    uint8_t  bk_wr_rem  = 0;
    uint8_t  bk_wr_is_drain = 0;
    std::vector<std::pair<uint32_t, Beat256>> drain_bk_writes;

    // Truly Invertible Lossless Codec BFM (6-beat compressed <-> 16-beat uncompressed!)
    // Every encoded block stores ALL 6 exact compressed beats + 16 exact raw beats in codec_dict[key].
    // On decode, EVERY SINGLE BIT of all 6 received compressed beats is verified against the stored
    // compressed beats (with optional 32b backptr mask ONLY if explicitly enabled) -> ANY 1-bit shift
    // or SRAM corruption causes immediate decode poison -> caught by 256b host_rdata scoreboard!
    struct CodecDictEntry {
        uint8_t comp_b = 6;
        std::array<Beat256, 16> raw{};
        std::array<Beat256, 16> comp{};
    };
    std::unordered_map<uint64_t, CodecDictEntry> codec_dict;
    int      c_st = 0;
    bool     c_enc = false;
    uint32_t c_in_rem = 0;
    uint32_t c_out_rem = 0;
    uint32_t c_idx = 0;
    uint32_t c_delay = 0;
    uint32_t c_comp_b = 6;
    std::array<Beat256, 16> c_in_buf{};
    std::array<Beat256, 16> c_out_buf{};
    uint64_t codec_decode_corrupt_cnt = 0;

    // Scoreboard counters per path
    struct PathStats {
        uint64_t ops_completed = 0;
        uint64_t rd_beats_checked = 0;
        uint64_t rd_beat_mismatches = 0;
        uint64_t timeouts = 0;
        uint64_t codec_corrupt = 0;
        std::vector<std::string> sample_errors;
    };
    std::unordered_map<std::string, PathStats> pstats;
    uint64_t total_beats_checked = 0;
    uint64_t total_beat_mismatches = 0;

    // Optional rev2_stage2_v1 full-width trace dumper (1344b stim / 1216b gold, for win7 SDF-GLS!)
    bool          trace_active = false;
    bool          trace_starts_from_reset = false;
    bool          compact_mode = false;
    uint32_t      trace_recorded = 0;
    std::string   trace_base;
    std::ofstream trace_stim_f;
    std::ofstream trace_gold_f;

    static void write_hex_msb(std::ofstream& f, const uint32_t* w, int n) {
        char buf[16];
        for (int i = n - 1; i >= 0; --i) {
            std::snprintf(buf, sizeof(buf), "%08x", w[i]);
            f << buf;
        }
        f << '\n';
    }

    void start_trace(const std::string& base) {
        trace_base = base;
        trace_stim_f.open(base + "_stimulus.hex");
        trace_gold_f.open(base + "_golden.hex");
        trace_recorded = 0;
        trace_starts_from_reset = false;
        trace_active = trace_stim_f.is_open() && trace_gold_f.is_open();
    }

    void stop_trace() {
        if (!trace_active) return;
        trace_active = false;
        if (trace_stim_f.is_open()) trace_stim_f.close();
        if (trace_gold_f.is_open()) trace_gold_f.close();
        std::ofstream mf(trace_base + "_meta.json");
        if (mf.is_open()) {
            mf << "{\n"
               << "  \"schema_version\": \"rev2_stage2_v1\",\n"
               << "  \"controller\": \"pc_hbm3e_ctrl_rev2\",\n"
               << "  \"pc_id\": 0,\n"
               << "  \"cfg_gpu_flat_mode\": 0,\n"
               << "  \"cycles\": " << trace_recorded << ",\n"
               << "  \"starts_from_reset\": " << (trace_starts_from_reset ? "true" : "false") << ",\n"
               << "  \"stimulus_bits\": 1344,\n"
               << "  \"golden_bits\": 1216,\n"
               << "  \"stimulus_hex\": \"" << trace_base << "_stimulus.hex\",\n"
               << "  \"golden_hex\": \"" << trace_base << "_golden.hex\",\n"
               << "  \"sram_models\": [\"sram_mtc_16kb_6t\", \"sram_dbc_16kb_6t_b0\", \"sram_dbc_16kb_6t_b1\", \"sram_mbpf_512b_6t\", \"sram_beatbuf_8kb_6t\", \"blk_avfs_canary_500\"]\n"
               << "}\n";
        }
    }

    void record_trace_cycle() {
        if (!trace_active) return;
        if (trace_recorded == 0) trace_starts_from_reset = (top->rst_n == 0);
        uint32_t s[42]{};
        for (int i = 0; i < 8; ++i) {
            s[0  + i] = top->host_wdata[i];
            s[8  + i] = top->hbm_rdata[i];
            s[16 + i] = top->bk_rdata[i];
            s[24 + i] = top->codec_out_data[i];
        }
        s[32] = (uint32_t(top->rst_n & 1u) << 0) |
                (uint32_t(top->cfg_dramcache_en & 1u) << 1) |
                (uint32_t(top->cfg_passthrough_all & 1u) << 2) |
                (uint32_t(top->host_req_valid & 1u) << 3) |
                (uint32_t(top->host_req_wr & 1u) << 4) |
                (uint32_t(top->host_req_user_ovr & 1u) << 5) |
                (uint32_t(top->host_req_user_mode & 0x3u) << 6) |
                (uint32_t(top->host_req_pt_bursts & 0xFFu) << 8) |
                (uint32_t(top->host_req_chunk_id & 0x1Fu) << 16) |
                (uint32_t(top->host_req_subline & 0x7u) << 21) |
                (uint32_t(top->host_wdata_valid & 1u) << 24) |
                (uint32_t(top->host_rdata_ready & 1u) << 25) |
                (uint32_t(top->hbm_cmd_ready & 1u) << 26) |
                (uint32_t(top->hbm_wdata_ready & 1u) << 27) |
                (uint32_t(top->hbm_rdata_valid & 1u) << 28) |
                (uint32_t(top->hbm_inline_tag_hit & 1u) << 29) |
                (uint32_t(top->hbm_inline_dirty & 1u) << 30) |
                (uint32_t(top->bk_cmd_ready & 1u) << 31);
        s[33] = (uint32_t(top->bk_wdata_ready & 1u) << 0) |
                (uint32_t(top->bk_rdata_valid & 1u) << 1) |
                (uint32_t(top->codec_cmd_ready & 1u) << 2) |
                (uint32_t(top->codec_in_ready & 1u) << 3) |
                (uint32_t(top->codec_out_valid & 1u) << 4) |
                (uint32_t(top->codec_done & 1u) << 5) |
                (uint32_t(top->codec_bypass_flag & 1u) << 6) |
                (uint32_t(top->codec_out_bursts & 0xFFu) << 7) |
                (uint32_t(top->csr_chunk_we & 1u) << 15) |
                (uint32_t(top->csr_chunk_id & 0x1Fu) << 16) |
                (uint32_t(top->csr_chunk_mode & 0x3u) << 21) |
                (uint32_t(top->csr_chunk_pin & 1u) << 23) |
                (uint32_t(top->host_inflight_rd_cnt & 0x3Fu) << 24) |
                (uint32_t(top->csr_we & 1u) << 30) |
                (uint32_t(top->csr_valid & 1u) << 31);
        s[34] = (uint32_t(top->host_req_blk_addr & 0x1FFFFFu) << 0) |
                (uint32_t(top->cfg_roofline_win & 0x3Fu) << 21) |
                (uint32_t(top->host_req_id & 0x1Fu) << 27);
        s[35] = (uint32_t(top->host_req_ext_tag & 0xFFFFu) << 0) |
                (uint32_t(top->cfg_hbm_bw_inv_q8 & 0xFFu) << 16) |
                (uint32_t(top->cfg_bk_bw_inv_q8 & 0xFFu) << 24);
        s[36] = (uint32_t(top->cfg_dwell_thresh & 0xFFFFu) << 0) |
                (uint32_t(top->cfg_drain_walk_max & 0xFFu) << 16) |
                (uint32_t(top->csr_idx & 0x7u) << 24) |
                (uint32_t(top->csr_mode & 0x3u) << 27) |
                (uint32_t(top->csr_tier_b & 1u) << 29) |
                (uint32_t(top->compact_2to1_req & 1u) << 30) |
                (uint32_t(top->cfg_gpu_flat_mode & 1u) << 31);
        s[37] = (uint32_t(top->cfg_btt_base_burst & 0x1FFFFFFu) << 0) |
                (uint32_t(top->compact_2to1_cls & 0xFu) << 25) |
                (uint32_t(top->host_req_is_zero & 1u) << 29) |
                (uint32_t(top->bk_rdata_last & 1u) << 30);
        s[38] = (uint32_t(top->cfg_slab_base_id & 0x3FFFu) << 0) |
                (uint32_t(top->cfg_mbpf_age_thresh & 0x1FFFFu) << 14);
        s[39] = (uint32_t(top->csr_base & 0x1FFFFFu) << 0) |
                (uint32_t(top->hbm_rdata_id & 0x1Fu) << 21) |
                (uint32_t(top->bk_rdata_id & 0xFu) << 26);
        s[40] = (uint32_t(top->cfg_gpu_win & 0x3FFu) << 0) |
                (uint32_t(top->cfg_gpu_warmup_fills & 0x7Fu) << 10) |
                (uint32_t((top->cfg_bk_bw_inv_q8 >> 8) & 0x3u) << 17) |
                (uint32_t(top->cfg_psel_hyst & 0xFFu) << 19) |
                (uint32_t(top->cfg_rf_db_shift & 0x7u) << 27) |
                (uint32_t((top->host_req_id >> 5) & 0x1u) << 30) |
                (uint32_t((top->hbm_rdata_id >> 5) & 0x1u) << 31);
        s[41] = (uint32_t((top->bk_rdata_id >> 4) & 0x1u) << 0);

        uint32_t g[38]{};
        for (int i = 0; i < 8; ++i) {
            g[0  + i] = top->host_rdata[i];
            g[8  + i] = top->hbm_wdata[i];
            g[16 + i] = top->bk_wdata[i];
            g[24 + i] = top->codec_in_data[i];
        }
        g[32] = (uint32_t(top->host_req_ready & 1u) << 0) |
                (uint32_t(top->host_wdata_ready & 1u) << 1) |
                (uint32_t(top->host_rdata_valid & 1u) << 2) |
                (uint32_t(top->host_rdata_last & 1u) << 3) |
                (uint32_t(top->host_resp_valid & 1u) << 4) |
                (uint32_t(top->host_resp_wr & 1u) << 5) |
                (uint32_t(top->host_resp_mode & 0x3u) << 6) |
                (uint32_t(top->host_resp_cwf & 1u) << 8) |
                (uint32_t(top->host_resp_passthrough & 1u) << 9) |
                (uint32_t(top->host_resp_mtc_hit & 1u) << 10) |
                (uint32_t(top->host_resp_bypass & 1u) << 11) |
                (uint32_t(top->host_resp_inplace & 1u) << 12) |
                (uint32_t(top->host_resp_dc_hit & 1u) << 13) |
                (uint32_t(top->host_resp_hit_type & 0x7u) << 14) |
                (uint32_t(top->host_resp_dbc_hit & 1u) << 17) |
                (uint32_t(top->host_resp_bk_bypass & 1u) << 18) |
                (uint32_t(top->host_resp_zero_hit & 1u) << 19) |
                (uint32_t(top->host_resp_lazy_comp & 1u) << 20) |
                (uint32_t(top->host_resp_incomp_evict & 1u) << 21) |
                (uint32_t(top->codec_clk_en & 1u) << 22) |
                (uint32_t(top->codec_cmd_valid & 1u) << 23) |
                (uint32_t(top->codec_cmd_enc & 1u) << 24) |
                (uint32_t(top->codec_in_valid & 1u) << 25) |
                (uint32_t(top->codec_out_ready & 1u) << 26) |
                (uint32_t(top->hbm_cmd_valid & 1u) << 27) |
                (uint32_t(top->hbm_cmd_wr & 1u) << 28) |
                (uint32_t(top->hbm_cmd_is_tag & 1u) << 29) |
                (uint32_t(top->hbm_wdata_valid & 1u) << 30) |
                (uint32_t(top->hbm_rdata_ready & 1u) << 31);
        g[33] = (uint32_t(top->hbm_cmd_addr & 0x1FFFFFFu) << 0) |
                (uint32_t(top->bk_cmd_valid & 1u) << 25) |
                (uint32_t(top->bk_cmd_wr & 1u) << 26) |
                (uint32_t(top->bk_cmd_bypass & 1u) << 27) |
                (uint32_t(top->bk_cmd_drain & 1u) << 28) |
                (uint32_t(top->bk_wdata_valid & 1u) << 29) |
                (uint32_t(top->bk_rdata_ready & 1u) << 30) |
                (uint32_t(top->avfs_alert & 1u) << 31);
        g[34] = (uint32_t(top->hbm_cmd_bursts & 0xFFu) << 0) |
                (uint32_t(top->bk_cmd_bursts & 0x1Fu) << 8) |
                (uint32_t(top->host_resp_bursts & 0xFFu) << 13) |
                (uint32_t(top->stat_psel_mode & 0x1FFu) << 21) |
                (uint32_t(top->stat_target_mode & 0x3u) << 30);
        g[35] = (uint32_t(top->stat_psel_k & 0x3FFu) << 0) |
                (uint32_t(top->stat_chunk_draining & 0x3FFFFu) << 10) |
                (uint32_t(top->obs_mtc_ce & 1u) << 28) |
                (uint32_t(top->obs_dbc0_ce & 1u) << 29) |
                (uint32_t(top->obs_dbc1_ce & 1u) << 30) |
                (uint32_t(top->obs_buf_ce & 1u) << 31);
        g[36] = (uint32_t(top->host_resp_id & 0x1Fu) << 0) |
                (uint32_t(top->host_rdata_id & 0x1Fu) << 5) |
                (uint32_t(top->host_resp_coalesced & 1u) << 10) |
                (uint32_t(top->hbm_cmd_id & 0x1Fu) << 11) |
                (uint32_t(top->bk_cmd_id & 0xFu) << 16) |
                (uint32_t(top->bk_cmd_cwf & 1u) << 20) |
                (uint32_t(top->stat_mshr_occ & 0x1Fu) << 21) |
                (uint32_t(top->stat_vbq_occ & 0x7u) << 26) |
                (uint32_t(top->stat_gpu_active_pt & 1u) << 29) |
                (uint32_t(top->obs_mbpf_ce & 1u) << 30) |
                (uint32_t(top->stat_icg_mshr_en & 1u) << 31);
        g[37] = (uint32_t(top->stat_icg_vbq_en & 1u) << 0) |
                (uint32_t(top->stat_icg_q4_en & 1u) << 1) |
                (uint32_t(top->stat_gpu_promotes & 0xFFu) << 2) |
                (uint32_t(top->stat_gpu_demotes & 0xFFu) << 10) |
                (uint32_t((top->host_resp_id >> 5) & 1u) << 18) |
                (uint32_t((top->host_rdata_id >> 5) & 1u) << 19) |
                (uint32_t((top->hbm_cmd_id >> 5) & 1u) << 20) |
                (uint32_t((top->bk_cmd_id >> 4) & 1u) << 21) |
                (uint32_t((top->stat_mshr_occ >> 5) & 1u) << 22);
        write_hex_msb(trace_stim_f, s, 42);
        write_hex_msb(trace_gold_f, g, 38);
        ++trace_recorded;
    }

    ScoreboardHarness() {
        vctx = new VerilatedContext();
        vctx->randReset(0);
        top = new Vrev2_stage1_top(vctx);
        hbm_mem.resize(HBM_MEM_SLOTS);
        inline_tags.resize(INLINE_TAG_SETS);
    }

    ~ScoreboardHarness() {
        if (top) { top->final(); delete top; }
        if (vctx) { delete vctx; }
    }

    Line64Data get_or_init_line(uint64_t line64) {
        auto it = golden_mem.find(line64);
        if (it != golden_mem.end()) return it->second;
        Line64Data d = make_line64(line64, 0);
        golden_mem[line64] = d;
        // Backing store keyed by 32-bit {ext[7:0], blk[20:0], sub[2:0]} == uint32_t(line64 & 0xFFFFFFFFULL)
        bk_mem[line64 & 0xFFFFFFFFULL] = d;
        return d;
    }

    void init_block512_in_golden(uint64_t blk_phys_base) {
        uint64_t base_l64 = blk_phys_base >> 6;
        for (uint64_t s = 0; s < 8; ++s) {
            get_or_init_line(base_l64 + s);
        }
    }

    void reset(uint8_t gpu_flat, uint8_t def_mode, uint8_t drain_walk_max = 4, uint16_t dwell = 0) {
        sim_cyc = 0;
        staged_req = false;
        inflight_cnt = 0;
        for (auto& op : inflight) op = InflightOp{};
        wr_streams.clear();
        hbm_rd_q.clear();
        hbm_wr_act = false;
        for (auto& s : bk_rd_slots) s = BkRd{};
        bk_wr_act = false;
        drain_bk_writes.clear();
        c_st = 0;
        std::fill(hbm_mem.begin(), hbm_mem.end(), zero_beat());
        std::fill(inline_tags.begin(), inline_tags.end(), InlineTag{});
        p1w_rd.clear(); p1w_wr.clear(); p1w_miss.clear(); p1w_last.clear();
        golden_mem.clear();
        bk_mem.clear();
        codec_dict.clear();

        auto* t = top;
        t->rst_n = 0;
        t->cfg_gpu_flat_mode    = gpu_flat;
        t->cfg_dramcache_en     = 1;
        t->cfg_passthrough_all  = 0;
        t->cfg_btt_base_burst   = CFG_BTT_BASE;
        t->cfg_slab_base_id     = CFG_SLAB_BASE;
        t->csr_we = 0; t->csr_idx = 0; t->csr_base = 0; t->csr_mask = 0;
        t->csr_mode = 1; t->csr_tier_b = 1; t->csr_valid = 0;
        t->csr_chunk_we = 0; t->csr_chunk_id = 0; t->csr_chunk_mode = def_mode; t->csr_chunk_pin = 0;
        t->cfg_roofline_win     = 48;
        t->cfg_hbm_bw_inv_q8    = 26;
        t->cfg_bk_bw_inv_q8     = 64;
        t->cfg_psel_hyst        = 0;
        t->cfg_rf_db_shift      = 0;
        t->cfg_dwell_thresh     = dwell;
        t->cfg_drain_walk_max   = drain_walk_max;
        t->cfg_mbpf_age_thresh  = 8191;
        t->cfg_gpu_win          = 384;
        t->cfg_gpu_warmup_fills = 64;
        t->host_inflight_rd_cnt = 12;
        t->compact_2to1_req = 0; t->compact_2to1_cls = 0;
        t->compact_src_slab = 0; t->compact_src_off = 0;
        t->compact_dst_slab = 0; t->compact_dst_off = 0;
        t->host_req_valid = 0; t->host_req_id = 0; t->host_req_wr = 0; t->host_req_blk_addr = 0;
        t->host_req_user_ovr = 0; t->host_req_user_mode = 0; t->host_req_pt_bursts = 2;
        t->host_req_chunk_id = 0; t->host_req_subline = 0; t->host_req_ext_tag = 0; t->host_req_is_zero = 0;
        t->host_wdata_valid = 0; t->host_rdata_ready = 1;
        write_vlwide8(zero_beat(), t->host_wdata);
        write_vlwide8(zero_beat(), t->hbm_rdata);
        write_vlwide8(zero_beat(), t->bk_rdata);
        write_vlwide8(zero_beat(), t->codec_out_data);
        t->hbm_cmd_ready = 1; t->hbm_wdata_ready = 1; t->hbm_rdata_valid = 0; t->hbm_rdata_id = 0;
        t->hbm_inline_tag_hit = 0; t->hbm_inline_dirty = 0;
        t->bk_cmd_ready = 1; t->bk_wdata_ready = 1; t->bk_rdata_valid = 0; t->bk_rdata_id = 0; t->bk_rdata_last = 0;
        t->codec_cmd_ready = 1; t->codec_in_ready = 0; t->codec_out_valid = 0;
        t->codec_done = 0; t->codec_bypass_flag = 0; t->codec_out_bursts = 0;

        for (int i = 0; i < 6; ++i) step();
        t->rst_n = 1;
        for (int i = 0; i < 2; ++i) step();

        if (!gpu_flat && def_mode != 1) {
            for (uint8_t ch = 2; ch < 18; ++ch) set_chunk_mode(ch, def_mode, 0);
        }
    }

    void set_chunk_mode(uint8_t ch, uint8_t mode, uint8_t pin) {
        top->csr_chunk_we = 1;
        top->csr_chunk_id = ch;
        top->csr_chunk_mode = mode;
        top->csr_chunk_pin = pin;
        step();
        top->csr_chunk_we = 0;
        step();
    }

    void encode_block(const std::array<Beat256, 16>& in_blk, uint8_t comp_b, std::array<Beat256, 16>& out_blk) {
        uint64_t key = hash_block16(in_blk);
        CodecDictEntry e{};
        e.comp_b = comp_b;
        e.raw = in_blk;
        for (uint32_t j = 0; j < comp_b; ++j) {
            Beat256 cb{};
            for (int w = 0; w < 8; ++w) {
                uint32_t v = in_blk[j][w] ^ in_blk[(j + comp_b) % 16][w] ^ 0xA5A55A5Au;
                cb[w] = v;
            }
            out_blk[j] = cb;
        }
        // Embed 64-bit exact dictionary key in out_blk[0][7:6] (leaving [0] free if needed, still checked!)
        out_blk[0][6] = static_cast<uint32_t>(key & 0xFFFFFFFFULL);
        out_blk[0][7] = static_cast<uint32_t>(key >> 32);
        for (uint32_t j = 0; j < comp_b; ++j) e.comp[j] = out_blk[j];
        codec_dict[key] = e;
    }

    void decode_block(const std::array<Beat256, 16>& comp_in, uint32_t n_in, std::array<Beat256, 16>& out_blk, const std::string& cur_path) {
        uint64_t key = uint64_t(comp_in[0][6]) | (uint64_t(comp_in[0][7]) << 32);
        auto it = codec_dict.find(key);
        bool ok = false;
        if (it != codec_dict.end() && it->second.comp_b == n_in) {
            ok = true;
            for (uint32_t j = 0; j < n_in; ++j) {
                if (comp_in[j] != it->second.comp[j]) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            out_blk = it->second.raw;
        } else {
            ++codec_decode_corrupt_cnt;
            if (!cur_path.empty()) ++pstats[cur_path].codec_corrupt;
            // Poison decoded beats so host_rdata scoreboard catches corruption 100% of the time!
            for (int i = 0; i < 16; ++i) {
                for (int w = 0; w < 8; ++w) out_blk[i][w] = 0xBAD0C0DEu ^ (uint32_t(i) << 8) ^ uint32_t(w);
            }
        }
    }

    std::string active_path_label = "init";

    void step() {
        // Drive host_wdata combinatorially when wcol active
        if (!wr_streams.empty() && top->host_wdata_ready) {
            const auto& ws = wr_streams.front();
            top->host_wdata_valid = 1;
            write_vlwide8(ws.beats[ws.idx], top->host_wdata);
        } else {
            top->host_wdata_valid = 0;
        }
        top->host_rdata_ready = 1;

        top->clk = 0;
        top->eval();

        const uint8_t  pre_req_acc    = (top->host_req_valid && top->host_req_ready) ? 1 : 0;
        const uint8_t  pre_wd_acc     = (top->host_wdata_valid && top->host_wdata_ready) ? 1 : 0;
        const uint8_t  pre_rd_v       = top->host_rdata_valid;
        const uint8_t  pre_rd_last    = top->host_rdata_last;
        const uint8_t  pre_rd_id      = top->host_rdata_id & 0x3Fu;
        Beat256        pre_rd_data{};
        read_vlwide8(top->host_rdata, pre_rd_data);

        const uint8_t  pre_resp_v     = top->host_resp_valid;
        const uint8_t  pre_resp_id    = top->host_resp_id & 0x3Fu;

        const uint8_t  pre_hbm_cv     = top->hbm_cmd_valid;
        const uint8_t  pre_hbm_wr     = top->hbm_cmd_wr;
        const uint8_t  pre_hbm_tag    = top->hbm_cmd_is_tag;
        const uint8_t  pre_hbm_id     = top->hbm_cmd_id & 0x3Fu;
        const uint32_t pre_hbm_addr   = top->hbm_cmd_addr;
        const uint8_t  pre_hbm_b      = top->hbm_cmd_bursts;
        const uint8_t  pre_hbm_wv     = top->hbm_wdata_valid;
        const uint8_t  pre_hbm_rr     = top->hbm_rdata_ready;
        Beat256        pre_hbm_wd{};
        read_vlwide8(top->hbm_wdata, pre_hbm_wd);

        const uint8_t  pre_bk_cv      = top->bk_cmd_valid;
        const uint8_t  pre_bk_wr      = top->bk_cmd_wr;
        const uint8_t  pre_bk_cwf     = top->bk_cmd_cwf;
        const uint8_t  pre_bk_drain   = top->bk_cmd_drain;
        const uint8_t  pre_bk_id      = top->bk_cmd_id & 0x1Fu;
        const uint32_t pre_bk_addr    = top->bk_cmd_addr;
        const uint8_t  pre_bk_b       = top->bk_cmd_bursts;
        const uint8_t  pre_bk_wv      = top->bk_wdata_valid;
        const uint8_t  pre_bk_rr      = top->bk_rdata_ready;
        Beat256        pre_bk_wd{};
        read_vlwide8(top->bk_wdata, pre_bk_wd);

        const uint8_t  pre_cod_cv     = top->codec_cmd_valid;
        const uint8_t  pre_cod_enc    = top->codec_cmd_enc;
        const uint8_t  pre_cod_inb    = top->codec_in_bursts;
        const uint8_t  pre_cod_inv    = top->codec_in_valid;
        const uint8_t  pre_cod_outr   = top->codec_out_ready;
        Beat256        pre_cod_ind{};
        read_vlwide8(top->codec_in_data, pre_cod_ind);

        // CHECK EVERY SINGLE 256-BIT host_rdata BEAT BIT-EXACT AGAINST GOLDEN SCOREBOARD!
        if (top->rst_n && pre_rd_v) {
            auto& op = inflight[pre_rd_id];
            if (op.active && !op.is_wr) {
                uint8_t bidx = op.got_rd_beats;
                ++total_beats_checked;
                auto& ps = pstats[op.path_label];
                ++ps.rd_beats_checked;
                if (bidx < op.exp_rd_beats) {
                    if (pre_rd_data != op.exp_beats[bidx]) {
                        ++total_beat_mismatches;
                        ++ps.rd_beat_mismatches;
                        if (ps.sample_errors.size() < 5) {
                            char msg[256];
                            std::snprintf(msg, sizeof(msg),
                                "cyc=%llu rid=%u addr=0x%llx beat=%u/%u got=%s exp=%s",
                                (unsigned long long)sim_cyc, pre_rd_id,
                                (unsigned long long)op.phys_addr, bidx, op.exp_rd_beats,
                                hex_beat(pre_rd_data).c_str(), hex_beat(op.exp_beats[bidx]).c_str());
                            ps.sample_errors.emplace_back(msg);
                        }
                    }
                } else {
                    ++total_beat_mismatches;
                    ++ps.rd_beat_mismatches;
                }
                ++op.got_rd_beats;
                (void)pre_rd_last;
            }
        }

        // Capture host_resp_valid
        if (top->rst_n && pre_resp_v) {
            auto& op = inflight[pre_resp_id];
            if (op.active) {
                op.got_resp      = 1;
                op.resp_hit_type = top->host_resp_hit_type;
                op.resp_dbc_hit  = top->host_resp_dbc_hit;
                op.resp_cwf      = top->host_resp_cwf;
                op.resp_dc_hit   = top->host_resp_dc_hit;
                op.resp_pt       = top->host_resp_passthrough;
                ++pstats[op.path_label].ops_completed;
                // Check read beat count matches expected!
                if (!op.is_wr && op.got_rd_beats != op.exp_rd_beats) {
                    ++total_beat_mismatches;
                    ++pstats[op.path_label].rd_beat_mismatches;
                    if (pstats[op.path_label].sample_errors.size() < 5) {
                        char msg[160];
                        std::snprintf(msg, sizeof(msg), "cyc=%llu rid=%u BEAT_COUNT got=%u exp=%u",
                            (unsigned long long)sim_cyc, pre_resp_id, op.got_rd_beats, op.exp_rd_beats);
                        pstats[op.path_label].sample_errors.emplace_back(msg);
                    }
                }
                op.active = false;
                if (inflight_cnt > 0) --inflight_cnt;
            }
        }

        // Record full-width rev2_stage2_v1 vector right before posedge (when --dump-win7 active!)
        record_trace_cycle();

        // Posedge clock
        top->clk = 1;
        top->eval();
        ++sim_cyc;

        if (pre_req_acc) {
            staged_req = false;
            top->host_req_valid = 0;
        }
        if (pre_wd_acc && !wr_streams.empty()) {
            auto& ws = wr_streams.front();
            ++ws.idx;
            if (ws.idx >= ws.total_beats) wr_streams.pop_front();
        }

        if (!top->rst_n) {
            hbm_rd_q.clear(); hbm_wr_act = false;
            top->hbm_rdata_valid = 0;
            for (auto& s : bk_rd_slots) s.valid = false;
            bk_wr_act = false; top->bk_rdata_valid = 0; top->bk_rdata_last = 0;
            c_st = 0; top->codec_in_ready = 0; top->codec_out_valid = 0; top->codec_done = 0;
            return;
        }

        // --- HBM3E MC BFM ---
        if (pre_hbm_cv && top->hbm_cmd_ready) {
            uint32_t nb = (pre_hbm_b == 0) ? 1u : uint32_t(pre_hbm_b);
            if (pre_hbm_wr) {
                hbm_wr_act  = true;
                hbm_wr_addr = pre_hbm_addr;
                hbm_wr_base = pre_hbm_addr;
                hbm_wr_rem  = nb;
                hbm_wr_len  = nb;
                hbm_wr_id   = pre_hbm_id;
                if (pre_hbm_id == 36) {
                    if (nb == 16) last_dbc_wb_base = pre_hbm_addr;
                    else { last_vbq_hbm_wr_base = pre_hbm_addr; last_vbq_hbm_wr_len = nb; }
                } else if (pre_hbm_id < 32 && top->cfg_gpu_flat_mode) {
                    last_gpu_hbm_wr_base = pre_hbm_addr;
                    last_gpu_hbm_wr_len  = nb;
                }
            } else {
                HbmRd r{};
                r.addr = pre_hbm_addr;
                r.rem  = nb;
                r.cmd_id = pre_hbm_id;
                r.is_tag = pre_hbm_tag;
                r.ready_cyc = sim_cyc + 3;
                if (!pre_hbm_tag && !top->cfg_gpu_flat_mode && nb == 2) {
                    uint32_t tidx = (pre_hbm_addr >> 1) & (INLINE_TAG_SETS - 1u);
                    const auto& te = inline_tags[tidx];
                    Pending1w pm{}; bool have = false;
                    auto itq = p1w_rd.find(pre_hbm_addr);
                    if (itq != p1w_rd.end() && !itq->second.empty()) {
                        pm = itq->second.front(); itq->second.pop_front(); have = true;
                    } else if (p1w_last.count(pre_hbm_addr)) {
                        pm = p1w_last[pre_hbm_addr]; have = true;
                    }
                    r.inline_hit   = (have && te.valid && te.line64 == pm.line64) ? 1 : 0;
                    r.inline_dirty = (te.valid && te.dirty) ? 1 : 0;
                    if (have && !r.inline_hit) p1w_miss[pre_hbm_addr] = pm;
                }
                hbm_rd_q.push_back(r);
            }
        }
        if (pre_hbm_wv && top->hbm_wdata_ready && hbm_wr_act) {
            hbm_mem[hbm_slot(hbm_wr_addr)] = pre_hbm_wd;
            ++hbm_wr_addr;
            if (hbm_wr_rem <= 1) {
                if (!top->cfg_gpu_flat_mode && hbm_wr_len == 2 && hbm_wr_id != 36 && hbm_wr_id != 37 && hbm_wr_id != 38) {
                    uint32_t tidx = (hbm_wr_base >> 1) & (INLINE_TAG_SETS - 1u);
                    Pending1w pm{}; bool have = false;
                    if (hbm_wr_id == 39) {
                        if (p1w_miss.count(hbm_wr_base)) { pm = p1w_miss[hbm_wr_base]; have = true; }
                        pm.is_wr = 0;
                    } else {
                        auto itw = p1w_wr.find(hbm_wr_base);
                        if (itw != p1w_wr.end() && !itw->second.empty()) { pm = itw->second.front(); itw->second.pop_front(); have = true; }
                    }
                    if (!have && p1w_last.count(hbm_wr_base)) { pm = p1w_last[hbm_wr_base]; have = true; }
                    if (have) {
                        inline_tags[tidx].valid  = 1;
                        inline_tags[tidx].line64 = pm.line64;
                        inline_tags[tidx].dirty  = (hbm_wr_id == 39) ? 0 : (pm.is_wr ? 1 : 0);
                    }
                }
                hbm_wr_act = false;
            } else {
                --hbm_wr_rem;
            }
        }
        if (!top->hbm_rdata_valid || pre_hbm_rr) {
            int pick = -1;
            for (size_t i = 0; i < hbm_rd_q.size(); ++i) {
                if (hbm_rd_q[i].ready_cyc <= sim_cyc) {
                    if (pick < 0 || (hbm_rd_q[i].cmd_id >= 32 && hbm_rd_q[i].cmd_id < 36 && hbm_rd_q[pick].cmd_id < 32))
                        pick = static_cast<int>(i);
                }
            }
            if (pick >= 0) {
                auto& rt = hbm_rd_q[pick];
                top->hbm_rdata_valid    = 1;
                top->hbm_rdata_id       = rt.cmd_id;
                top->hbm_inline_tag_hit = rt.inline_hit;
                top->hbm_inline_dirty   = rt.inline_dirty;
                write_vlwide8(hbm_mem[hbm_slot(rt.addr)], top->hbm_rdata);
                if (rt.rem <= 1) hbm_rd_q.erase(hbm_rd_q.begin() + pick);
                else { ++rt.addr; --rt.rem; }
            } else {
                top->hbm_rdata_valid = 0;
            }
        }

        // --- Backing Store BFM (32 concurrent slots, exact CWF subline rotation!) ---
        if (pre_bk_cv && top->bk_cmd_ready) {
            uint8_t nb = (pre_bk_b == 0) ? 1u : pre_bk_b;
            if (pre_bk_wr) {
                bk_wr_act = true;
                bk_wr_addr = pre_bk_addr;
                bk_wr_beat = 0;
                bk_wr_rem  = nb;
                bk_wr_is_drain = pre_bk_drain;
            } else {
                auto& sl = bk_rd_slots[pre_bk_id];
                sl.valid     = true;
                sl.base_addr = pre_bk_addr; // {ext[7:0], blk[20:0], sub[2:0]}
                sl.cwf       = pre_bk_cwf;
                sl.beat_idx  = 0;
                sl.total     = nb;
                sl.ready_cyc = sim_cyc + 15;
            }
        }
        if (pre_bk_wv && top->bk_wdata_ready && bk_wr_act) {
            if (bk_wr_is_drain) {
                drain_bk_writes.push_back({bk_wr_addr, pre_bk_wd});
            }
            uint64_t l64_key = uint64_t(bk_wr_addr) + (bk_wr_beat >> 1);
            bk_mem[l64_key].b[bk_wr_beat & 1u] = pre_bk_wd;
            ++bk_wr_beat;
            if (bk_wr_rem <= 1) bk_wr_act = false;
            else --bk_wr_rem;
        }
        if (!top->bk_rdata_valid || pre_bk_rr) {
            int pick = -1;
            for (int bi = 0; bi < 32; ++bi) {
                if (bk_rd_slots[bi].valid && bk_rd_slots[bi].ready_cyc <= sim_cyc) { pick = bi; break; }
            }
            if (pick >= 0) {
                auto& sl = bk_rd_slots[pick];
                uint32_t blk_base = sl.base_addr & ~7u;
                uint32_t sub0     = sl.base_addr & 7u;
                uint32_t sub      = sl.cwf ? ((sub0 + (sl.beat_idx >> 1)) & 7u) : ((sub0 + (sl.beat_idx >> 1)) & 7u);
                uint32_t l64_key  = blk_base | sub;
                Beat256 bv = bk_mem.count(l64_key) ? bk_mem[l64_key].b[sl.beat_idx & 1u] : zero_beat();
                top->bk_rdata_valid = 1;
                top->bk_rdata_id    = static_cast<uint8_t>(pick);
                top->bk_rdata_last  = (sl.beat_idx + 1 >= sl.total) ? 1 : 0;
                write_vlwide8(bv, top->bk_rdata);
                ++sl.beat_idx;
                if (sl.beat_idx >= sl.total) sl.valid = false;
            } else {
                top->bk_rdata_valid = 0;
                top->bk_rdata_last  = 0;
            }
        }

        // --- Invertible Codec BFM ---
        if (c_st == 0) {
            top->codec_cmd_ready = 1;
            top->codec_in_ready  = 0;
            top->codec_out_valid = 0;
            top->codec_done      = 0;
            if (pre_cod_cv && top->codec_cmd_ready) {
                c_enc     = (pre_cod_enc != 0);
                c_in_rem  = (pre_cod_inb == 0) ? (c_enc ? 16u : 6u) : uint32_t(pre_cod_inb);
                c_out_rem = c_enc ? c_comp_b : 16u;
                c_idx     = 0;
                c_st      = 1;
                top->codec_cmd_ready = 0;
                top->codec_in_ready  = 1;
            }
        } else if (c_st == 1) {
            top->codec_in_ready = 1;
            if (pre_cod_inv && top->codec_in_ready) {
                if (c_idx < 16) c_in_buf[c_idx] = pre_cod_ind;
                ++c_idx;
                if (c_idx >= c_in_rem) {
                    if (c_enc) encode_block(c_in_buf, static_cast<uint8_t>(c_comp_b), c_out_buf);
                    else       decode_block(c_in_buf, c_in_rem, c_out_buf, active_path_label);
                    c_idx   = 0;
                    c_delay = 4;
                    c_st    = 2;
                    top->codec_in_ready = 0;
                }
            }
        } else if (c_st == 2) {
            if (c_delay > 1) --c_delay;
            else {
                c_st = 3;
                top->codec_out_valid  = 1;
                top->codec_done       = (c_out_rem <= 1) ? 1 : 0;
                top->codec_bypass_flag= 0;
                top->codec_out_bursts = static_cast<uint8_t>(c_out_rem);
                write_vlwide8(c_out_buf[0], top->codec_out_data);
                c_idx = 1;
            }
        } else if (c_st == 3) {
            if (top->codec_out_valid && pre_cod_outr) {
                if (c_idx >= c_out_rem) {
                    top->codec_out_valid = 0;
                    top->codec_done      = 0;
                    top->codec_cmd_ready = 1;
                    c_st = 0;
                } else {
                    top->codec_out_valid = 1;
                    top->codec_done      = (c_idx + 1 >= c_out_rem) ? 1 : 0;
                    write_vlwide8(c_out_buf[c_idx], top->codec_out_data);
                    ++c_idx;
                }
            }
        }
    }

    bool push_op(
        uint8_t rid, uint64_t phys_addr, uint8_t chunk_id, uint8_t is_wr,
        uint8_t is_zero, uint8_t is_gpu_128b, uint8_t is_gpu_512b,
        const std::string& label, bool push_wdata = true, uint8_t comp_b = 6
    ) {
        rid &= 0x3Fu;
        if (staged_req || inflight[rid].active) return false;
        uint64_t line64   = phys_addr >> 6;
        uint64_t blk512   = phys_addr >> 9;
        uint8_t  subline  = static_cast<uint8_t>(line64 & 7ULL);
        uint32_t blk_addr = static_cast<uint32_t>(blk512 & 0x1FFFFFULL);
        uint16_t ext_tag  = static_cast<uint16_t>((blk512 >> 21) & 0xFFFFULL);

        InflightOp op{};
        op.active      = true;
        op.phys_addr   = phys_addr;
        op.line64      = line64;
        op.is_wr       = is_wr;
        op.is_zero     = is_zero;
        op.is_gpu_128b = is_gpu_128b;
        op.is_gpu_512b = is_gpu_512b;
        op.issue_cyc   = sim_cyc;
        op.path_label  = label;
        active_path_label = label;

        if (!is_wr) {
            if (is_gpu_128b) {
                op.exp_rd_beats = 4;
                Line64Data l0 = get_or_init_line(line64);
                Line64Data l1 = get_or_init_line(line64 + 1);
                op.exp_beats[0] = l0.b[0]; op.exp_beats[1] = l0.b[1];
                op.exp_beats[2] = l1.b[0]; op.exp_beats[3] = l1.b[1];
            } else {
                op.exp_rd_beats = 2;
                if (is_zero) {
                    op.exp_beats[0] = zero_beat();
                    op.exp_beats[1] = zero_beat();
                } else {
                    Line64Data l0 = get_or_init_line(line64);
                    op.exp_beats[0] = l0.b[0];
                    op.exp_beats[1] = l0.b[1];
                }
            }
        } else {
            uint32_t gen = wr_gen++;
            WrStream ws{};
            ws.rid = rid;
            if (is_gpu_512b) {
                ws.total_beats = 16;
                uint64_t b0 = (phys_addr & ~511ULL) >> 6;
                for (int s = 0; s < 8; ++s) {
                    Line64Data ld = make_line64(b0 + s, gen);
                    golden_mem[b0 + s] = ld;
                    ws.beats[s * 2]     = ld.b[0];
                    ws.beats[s * 2 + 1] = ld.b[1];
                }
            } else if (is_gpu_128b) {
                ws.total_beats = 4;
                Line64Data l0 = make_line64(line64, gen);
                Line64Data l1 = make_line64(line64 + 1, gen);
                golden_mem[line64]     = l0;
                golden_mem[line64 + 1] = l1;
                ws.beats[0] = l0.b[0]; ws.beats[1] = l0.b[1];
                ws.beats[2] = l1.b[0]; ws.beats[3] = l1.b[1];
            } else {
                ws.total_beats = 2;
                Line64Data l0 = is_zero ? Line64Data{} : make_line64(line64, gen);
                golden_mem[line64] = l0;
                ws.beats[0] = l0.b[0]; ws.beats[1] = l0.b[1];
            }
            if (push_wdata) wr_streams.push_back(ws);
        }

        if (!top->cfg_gpu_flat_mode) {
            uint8_t active_mode = static_cast<uint8_t>((top->stat_chunk_modes >> (chunk_id * 2)) & 0x3ULL);
            if (active_mode == 0) {
                uint32_t h1w = ((uint32_t(chunk_id) & 0xFu) << 21) | ((blk_addr & 0x1FFFFu) << 4) | ((uint32_t(subline) & 7u) << 1);
                Pending1w pm{line64, is_wr};
                p1w_last[h1w] = pm;
                if (is_wr) p1w_wr[h1w].push_back(pm);
                else       p1w_rd[h1w].push_back(pm);
            }
        }

        top->host_req_valid     = 1;
        top->host_req_id        = rid;
        top->host_req_wr        = is_wr;
        top->host_req_blk_addr  = blk_addr;
        top->host_req_chunk_id  = chunk_id;
        top->host_req_subline   = subline;
        top->host_req_ext_tag   = ext_tag;
        top->host_req_is_zero   = is_zero;
        top->host_req_user_ovr  = 0;
        top->host_req_user_mode = 0;
        top->host_req_pt_bursts = top->cfg_gpu_flat_mode
            ? static_cast<uint8_t>(((4u & 0x7u) << 5) | (comp_b & 0x1Fu))
            : 2u;

        inflight[rid] = op;
        ++inflight_cnt;
        staged_req = true;
        staged_rid = rid;
        return true;
    }

    bool blocking_op(
        uint8_t rid, uint64_t phys_addr, uint8_t chunk_id, uint8_t is_wr,
        uint8_t is_zero, uint8_t is_gpu_128b, uint8_t is_gpu_512b,
        const std::string& label, bool push_wdata = true, uint8_t comp_b = 6
    ) {
        int g = 0;
        while (!push_op(rid, phys_addr, chunk_id, is_wr, is_zero, is_gpu_128b, is_gpu_512b, label, push_wdata, comp_b)) {
            step();
            if (++g > 2000) { ++pstats[label].timeouts; return false; }
        }
        for (int i = 0; i < 4000; ++i) {
            step();
            if (!inflight[rid & 0x3Fu].active) return true;
        }
        ++pstats[label].timeouts;
        return false;
    }

    bool drain_all(int max_cyc, const std::string& label) {
        for (int i = 0; i < max_cyc; ++i) {
            step();
            if (inflight_cnt == 0 && !staged_req && top->stat_mshr_occ == 0 && top->stat_vbq_occ == 0) return true;
        }
        if (inflight_cnt > 0) ++pstats[label].timeouts;
        return (inflight_cnt == 0);
    }

    // Helper: write a Q4 set hash vector + descriptor into HBM for WAY_UNCOMP / WAY_COMP / WAY_ZERO / VBQ tests
    void install_q4_tag_in_hbm(
        uint8_t chunk_id, uint32_t blk_addr, uint16_t ext_tag, uint8_t way_idx,
        uint8_t way_state, uint16_t slab, uint16_t off, uint8_t comp_b,
        uint8_t pressure = 0, uint8_t vic_incomp = 0, uint16_t vic_slab = CFG_SLAB_BASE, uint16_t vic_off = 0
    ) {
        uint32_t set_idx = ((uint32_t(chunk_id) & 7u) << 8) | ((blk_addr >> 3) & 0xFFu);
        uint32_t h_addr  = CFG_BTT_BASE + ((set_idx & 0x7FFu) << 7);
        uint16_t mtc_tag = static_cast<uint16_t>(((ext_tag & 0xFu) << 11) | ((blk_addr >> 10) & 0x7FFu));
        uint16_t hash15  = static_cast<uint16_t>((mtc_tag ^ ((chunk_id & 0x1Fu) << 10)) & 0x7FFFu);

        // Set hash slot for way_idx (16b per way across 4 bursts: burst=way>>4, slot=way&15)
        uint32_t hb = way_idx >> 4;
        uint32_t hs = way_idx & 15u;
        uint32_t hw = hs >> 1;
        uint32_t hsh = (hs & 1u) * 16u;
        Beat256& hv = hbm_mem[hbm_slot(h_addr + hb)];
        hv[hw] = (hv[hw] & ~(0xFFFFu << hsh)) | ((0x8000u | hash15) << hsh);

        // Set descriptor at h_addr + 4 + way_idx
        hbm_mem[hbm_slot(h_addr + 4u + way_idx)] = pack_q4_desc(
            0xFF, 0xFF, way_state, mtc_tag, pressure, slab, off, comp_b,
            vic_incomp, mtc_tag, 0xFF, vic_slab, vic_off
        );
        // Set pressure summary at h_addr + 68
        hbm_mem[hbm_slot(h_addr + 68u)] = pack_q4_desc(
            0, 0, REV2_WAY_EMPTY, 0, pressure, CFG_SLAB_BASE, 0, comp_b,
            vic_incomp, mtc_tag, 0xFF, vic_slab, vic_off
        );
    }
};

// =============================================================================
// P1: 1w_64B+SD (350+ concurrent R/W ops: write -> inline-ECC hit -> backing refill!)
// =============================================================================
void run_path1_1w_64b(ScoreboardHarness& h) {
    const std::string L = "P1_1w_64B_SD";
    h.reset(0, 0);
    std::mt19937 rng(101);
    const uint8_t ch = 2;

    // 1a. Distinct 64B writes -> concurrent inline-ECC hit reads
    const int n_init = h.compact_mode ? 8 : 32;
    std::vector<uint64_t> lines;
    for (int i = 0; i < n_init; ++i) {
        uint64_t addr = 0x04000000ULL + uint64_t(i) * 0x4000ULL; // blk_addr[4:0]=0 -> K=1 promote
        lines.push_back(addr);
        h.blocking_op(i & 63, addr, ch, 1, 0, 0, 0, L);
    }
    // Concurrent read-back of written lines (inline-ECC hits!)
    int p = 0;
    for (int cyc = 0; cyc < 3000 && (p < n_init || h.inflight_cnt > 0); ++cyc) {
        if (p < n_init && h.push_op((32 + p) & 63, lines[p], ch, 0, 0, 0, 0, L)) ++p;
        h.step();
    }
    h.drain_all(500, L);

    // 1b. Randomized concurrent R/W ops across pool (mixing inline-ECC hits, cold backing fills, inst1w installs!)
    const int n_rand = h.compact_mode ? 32 : 300;
    std::vector<uint64_t> pool;
    for (int i = 0; i < (h.compact_mode ? 16 : 48); ++i) pool.push_back(0x05000000ULL + uint64_t(i) * 0x4000ULL);
    for (auto a : pool) h.get_or_init_line(a >> 6);
    int ops = 0;
    uint8_t next_rid = 0;
    for (int cyc = 0; cyc < 40000 && ops < n_rand; ++cyc) {
        // Pick an address not currently in flight to keep architectural order unambiguous!
        if (!h.staged_req && h.inflight_cnt < 16) {
            uint64_t addr = pool[rng() % pool.size()];
            uint64_t l64 = addr >> 6;
            bool haz = false;
            for (int r = 0; r < 64; ++r) if (h.inflight[r].active && h.inflight[r].line64 == l64) { haz = true; break; }
            if (!haz) {
                uint8_t is_wr = (rng() % 3 == 0) ? 1 : 0;
                uint8_t rid = next_rid++ & 63;
                if (h.push_op(rid, addr, ch, is_wr, 0, 0, 0, L)) ++ops;
            }
        }
        h.step();
    }
    h.drain_all(2000, L);
}

// =============================================================================
// P2: Q4_64T_512B (450+ ops: CWF fill -> 2-bank DBC R/W -> M2 dirty DBC->HBM WB ->
//                  WAY_UNCOMP read -> M3 VBQ lazy-compress -> WAY_COMP decode!)
// =============================================================================
void run_path2_q4_512b(ScoreboardHarness& h) {
    const std::string L_DBC  = "P2a_Q4_CWF_DBC_RW";
    const std::string L_M2   = "P2b_Q4_M2_DirtyDBC_HBM_WB";
    const std::string L_VBQ  = "P2c_Q4_M3_VBQ_LazyComp_Decode";
    h.reset(0, 1);
    const uint8_t ch = 2;

    // 2a. Cold CWF fill on 8 blocks + 2-bank DBC write hits + concurrent reads across all 8 sublines (400+ ops!)
    std::mt19937 rng(202);
    std::vector<uint64_t> blks;
    for (int b = 0; b < 8; ++b) {
        // Distinct DBC sets (blk_addr[3:0] = b) so all 8 stay resident in DBC during 2a!
        uint64_t base = 0x10000000ULL + uint64_t(b) * 0x200ULL;
        // Wait: to skip MBPF K=4 bypass on cold fill, set blk_addr[4:0]=0 -> distinct sets via 0x4000 stride?
        // Instead, use 4 misses to promote or blk_addr[4:0]=0 on 1 block, then write all 8 sublines!
        blks.push_back(base);
        h.init_block512_in_golden(base);
    }
    // Promote block 0 (blk_addr[4:0]=0 -> immediate CWF 512B promote on 1st miss!)
    uint64_t blk0 = 0x10004000ULL; // blk_addr = 0x80020 -> [4:0]=0, DBC set 0!
    h.init_block512_in_golden(blk0);
    h.blocking_op(0, blk0 + 3 * 64, ch, 0, 0, 0, 0, L_DBC); // CWF subline 3!
    // Read all 8 sublines from 2-bank DBC (checks CWF rotation of all 16 beats into dbc0/dbc1!)
    for (int s = 0; s < 8; ++s) {
        h.blocking_op((s + 1) & 63, blk0 + s * 64, ch, 0, 0, 0, 0, L_DBC);
    }
    // Write new payloads to all 8 sublines in 2-bank DBC, then read back random subline R/Ws!
    for (int s = 0; s < 8; ++s) {
        h.blocking_op((10 + s) & 63, blk0 + s * 64, ch, 1, 0, 0, 0, L_DBC);
    }
    const int n_q4_rand = h.compact_mode ? 24 : 360;
    for (int k = 0; k < n_q4_rand; ++k) {
        int s = rng() % 8;
        uint8_t is_wr = (rng() % 3 == 0) ? 1 : 0;
        h.blocking_op((20 + k) & 63, blk0 + s * 64, ch, is_wr, 0, 0, 0, L_DBC);
    }
    h.drain_all(1000, L_DBC);

    // 2b. Force M2 Dirty-DBC -> HBM3E 16-burst Writeback, then verify HBM data == golden_mem!
    // Evict dirty blk0 (DBC set 0) by loading 4 WAY_COMP blocks into DBC set 0 (same blk_addr[3:0]=0)!
    // Remember: M2 fires in MS_COMP_HBM_CMD when allocating a DBC entry whose PLRU victim is dirty!
    for (int v = 1; v <= 4; ++v) {
        uint64_t v_phys = 0x10004000ULL + uint64_t(v) * 0x4000ULL; // blk_addr[4:0]=0 -> DBC set 0!
        uint32_t v_blk  = static_cast<uint32_t>((v_phys >> 9) & 0x1FFFFFULL);
        uint16_t v_ext  = static_cast<uint16_t>((v_phys >> 30) & 0xFFFFULL);
        // Pre-populate invertible compressed WAY_COMP block in HBM at slab 4, off = v*16
        std::array<Beat256, 16> raw_v{}, comp_v{};
        uint64_t b0 = v_phys >> 6;
        for (int s = 0; s < 8; ++s) {
            Line64Data ld = make_line64(b0 + s, 500 + v);
            h.golden_mem[b0 + s] = ld;
            raw_v[s * 2] = ld.b[0]; raw_v[s * 2 + 1] = ld.b[1];
        }
        h.encode_block(raw_v, 6, comp_v);
        uint16_t slab = CFG_SLAB_BASE;
        uint16_t off  = static_cast<uint16_t>(v * 16);
        uint32_t hbm_a = (uint32_t(slab) << 11) | off;
        for (int j = 0; j < 6; ++j) h.hbm_mem[hbm_slot(hbm_a + j)] = comp_v[j];
        h.install_q4_tag_in_hbm(ch, v_blk, v_ext, static_cast<uint8_t>(v), REV2_WAY_COMP, slab, off, 6);
        // Read subline v%8 -> decodes WAY_COMP via invertible codec, fills DBC set 0, evicts dirty blk0 via M2!
        h.blocking_op((v) & 63, v_phys + (v % 8) * 64, ch, 0, 0, 0, 0, L_M2);
        // Also verify all 8 sublines of decoded WAY_COMP block hit DBC bit-exact!
        for (int s = 0; s < 8; ++s) {
            h.blocking_op((10 + s) & 63, v_phys + s * 64, ch, 0, 0, 0, 0, L_M2);
        }
        h.drain_all(1000, L_M2);
    }
    // Check EVERY 256b beat written to HBM by M2 Dirty-DBC WB (at last_dbc_wb_base) against golden_mem[blk0]!
    if (h.last_dbc_wb_base == 0) {
        ++h.total_beat_mismatches;
        ++h.pstats[L_M2].rd_beat_mismatches;
        h.pstats[L_M2].sample_errors.emplace_back("M2_DBC_WB did NOT trigger (last_dbc_wb_base == 0)!");
    } else {
        uint64_t b0 = blk0 >> 6;
        auto& ps = h.pstats[L_M2];
        for (int s = 0; s < 8; ++s) {
            Line64Data exp = h.golden_mem[b0 + s];
            for (int bi = 0; bi < 2; ++bi) {
                Beat256 got = h.hbm_mem[hbm_slot(h.last_dbc_wb_base + s * 2 + bi)];
                ++h.total_beats_checked;
                ++ps.rd_beats_checked;
                if (got != exp.b[bi]) {
                    ++h.total_beat_mismatches;
                    ++ps.rd_beat_mismatches;
                    if (ps.sample_errors.size() < 5) {
                        char msg[220];
                        std::snprintf(msg, sizeof(msg), "M2_DBC_WB beat=%d hbm=0x%x got=%s exp=%s",
                            s * 2 + bi, h.last_dbc_wb_base + s * 2 + bi, hex_beat(got).c_str(), hex_beat(exp.b[bi]).c_str());
                        ps.sample_errors.emplace_back(msg);
                    }
                }
            }
        }
    }

    // 2c. Trigger M3 Background VBQ Lazy-Compress on a known 512B WAY_UNCOMP block in HBM,
    //     then map its compressed HBM output as WAY_COMP and read ALL 8 sublines via Codec decode!
    uint64_t vic_phys = 0x12004000ULL;
    uint16_t vic_slab = CFG_SLAB_BASE + 1;
    uint16_t vic_off  = 0x40;
    uint32_t vic_hbm  = (uint32_t(vic_slab) << 11) | vic_off;
    for (int s = 0; s < 8; ++s) {
        Line64Data ld = make_line64((vic_phys >> 6) + s, 777);
        h.golden_mem[(vic_phys >> 6) + s] = ld;
        h.hbm_mem[hbm_slot(vic_hbm + s * 2)]     = ld.b[0];
        h.hbm_mem[hbm_slot(vic_hbm + s * 2 + 1)] = ld.b[1];
    }
    // Cold miss on trig_phys (NOT in hash vector!) -> MS_SETHDR_CMD reads h_addr+68u (pressure=1, vic_incomp=0) -> VBQ lazy-comp!
    uint64_t trig_phys = 0x12008000ULL;
    uint32_t trig_blk  = static_cast<uint32_t>((trig_phys >> 9) & 0x1FFFFFULL);
    uint32_t trig_set  = ((uint32_t(ch) & 7u) << 8) | ((trig_blk >> 3) & 0xFFu);
    uint32_t trig_h    = CFG_BTT_BASE + ((trig_set & 0x7FFu) << 7);
    h.init_block512_in_golden(trig_phys);
    h.hbm_mem[hbm_slot(trig_h + 68u)] = pack_q4_desc(
        0, 0, REV2_WAY_EMPTY, 0, 1 /*pressure*/, CFG_SLAB_BASE, 0, 6,
        0 /*vic_incomp=0 -> lazy-comp!*/, 0x222, 0xFF, vic_slab, vic_off
    );
    h.last_vbq_hbm_wr_base = 0;
    h.blocking_op(40, trig_phys, ch, 0, 0, 0, 0, L_VBQ);
    h.drain_all(1500, L_VBQ);

    // Point vic_phys WAY_COMP descriptor at the compressed HBM slot written by M3 VBQ lazy-comp and decode all 8 sublines!
    if (h.last_vbq_hbm_wr_base == 0) {
        ++h.total_beat_mismatches;
        ++h.pstats[L_VBQ].rd_beat_mismatches;
        h.pstats[L_VBQ].sample_errors.emplace_back("M3_VBQ_LAZY_COMP did NOT write to HBM (last_vbq_hbm_wr_base == 0)!");
    } else {
        uint32_t v_blk = static_cast<uint32_t>((vic_phys >> 9) & 0x1FFFFFULL);
        uint16_t v_ext = static_cast<uint16_t>((vic_phys >> 30) & 0xFFFFULL);
        uint16_t c_slab = static_cast<uint16_t>((h.last_vbq_hbm_wr_base >> 11) & 0x3FFFu);
        uint16_t c_off  = static_cast<uint16_t>(h.last_vbq_hbm_wr_base & 0x7FFu);
        h.install_q4_tag_in_hbm(ch, v_blk, v_ext, 1, REV2_WAY_COMP, c_slab, c_off, static_cast<uint8_t>(h.last_vbq_hbm_wr_len));
        for (int s = 0; s < 8; ++s) {
            h.blocking_op((41 + s) & 63, vic_phys + s * 64, ch, 0, 0, 0, 0, L_VBQ);
        }
        h.drain_all(1000, L_VBQ);
    }

    // 2d. Q4 Write-Miss RFO 64B Overlay (dbc_ov_st): write 1 subline of cold blocks, verify ALL 8 sublines!
    const std::string L_RFO = "P2d_Q4_WriteMiss_RFO_Overlay";
    const int n_rfo = h.compact_mode ? 2 : 4;
    for (int b = 0; b < n_rfo; ++b) {
        uint64_t rfo_blk = 0x14004000ULL + uint64_t(b) * 0x4000ULL; // blk_addr[4:0]=0 -> promotes on 1st miss!
        h.init_block512_in_golden(rfo_blk);
        int wr_sub = (b * 2 + 1) & 7;
        h.blocking_op((b) & 63, rfo_blk + wr_sub * 64, ch, 1 /*wr miss!*/, 0, 0, 0, L_RFO);
        h.drain_all(1000, L_RFO);
        // Verify BOTH the newly written subline AND all 7 untouched backing sublines in 2-bank DBC!
        for (int s = 0; s < 8; ++s) {
            h.blocking_op((10 + s) & 63, rfo_blk + s * 64, ch, 0, 0, 0, 0, L_RFO);
        }
        h.drain_all(1000, L_RFO);
    }
}

// =============================================================================
// P3: WAY_ZERO (100 ops: fast is_zero=1 readback + HBM tag WAY_ZERO readback!)
// =============================================================================
void run_path3_way_zero(ScoreboardHarness& h) {
    const std::string L = "P3_WAY_ZERO";
    h.reset(0, 1);
    const uint8_t ch = 2;

    // 3a. Fast WAY_ZERO read hits (host_req_is_zero=1 -> 0 HBM, 0 codec, all 512b == 0!)
    const int n_zfast = h.compact_mode ? 8 : 60;
    for (int i = 0; i < n_zfast; ++i) {
        uint64_t addr = 0x20000000ULL + uint64_t(i) * 512ULL;
        h.blocking_op(i & 63, addr, ch, 0, 1 /*is_zero*/, 0, 0, L);
    }
    // 3b. HBM-tag WAY_ZERO read hits (host_req_is_zero=0, HBM descriptor way_state=WAY_ZERO -> all 512b == 0!)
    const int n_ztag = h.compact_mode ? 8 : 40;
    for (int i = 0; i < n_ztag; ++i) {
        uint64_t addr = 0x21000000ULL + uint64_t(i) * 0x4000ULL;
        uint32_t blk  = static_cast<uint32_t>((addr >> 9) & 0x1FFFFFULL);
        uint16_t ext  = static_cast<uint16_t>((addr >> 30) & 0xFFFFULL);
        h.golden_mem[addr >> 6] = Line64Data{}; // exact 0x0000...0000
        h.install_q4_tag_in_hbm(ch, blk, ext, 0, REV2_WAY_ZERO, CFG_SLAB_BASE, 0, 6);
        h.blocking_op((i + 10) & 63, addr, ch, 0, 0 /*is_zero=0!*/, 0, 0, L);
    }
    h.drain_all(500, L);
}

// =============================================================================
// P4: Staggered Q4 -> 1w_64B Dirty Chunk Drain -> Backing Readback!
// =============================================================================
void run_path4_chunk_drain(ScoreboardHarness& h) {
    const std::string L = "P4_Chunk_Drain_WB";
    h.reset(0, 1, 2 /*drain_walk_max=2*/, 2 /*dwell=2*/);
    const uint8_t ch = 2;

    // Populate 2 dirty WAY_UNCOMP entries in chunk 2 HBM descriptors + unique payloads in HBM!
    std::array<Line64Data, 2> exp_drain{};
    for (int w = 0; w < 2; ++w) {
        uint16_t slab = CFG_SLAB_BASE + 2;
        uint16_t off  = static_cast<uint16_t>(w * 16);
        uint32_t hbm_a = (uint32_t(slab) << 11) | off;
        uint64_t l64 = (uint64_t(ch) << 16) | (uint64_t(w) << 8);
        exp_drain[w] = make_line64(l64, 900 + w);
        h.hbm_mem[hbm_slot(hbm_a)]     = exp_drain[w].b[0];
        h.hbm_mem[hbm_slot(hbm_a + 1)] = exp_drain[w].b[1];

        // Exact BUG-13b drain descriptor address: cfg_btt_base_burst + {ch[2:0], walk_idx[7:0], 7'd4}
        uint32_t desc_a = CFG_BTT_BASE + ((((uint32_t(ch) & 7u) << 8) | uint32_t(w)) << 7) + 4u;
        h.hbm_mem[hbm_slot(desc_a)] = pack_q4_desc(0xFF, 0xFF, REV2_WAY_UNCOMP, 0x123, 0, slab, off, 6, 0, 0, 0, 0, 0);
    }

    // Force stat_target_mode = 1w_64B by driving PSEL_MODE down via leader chunks or verify drain_bk_writes!
    // Use fast leader accesses (chunk 0 vs chunk 1) so PSEL drops <= 224 -> triggers staggered chunk 2 drain!
    // Wait: chunk 2 starts in Q4, so trigger chunk 2 drain directly by letting chunk 0 beat chunk 1 in 2 windows:
    h.top->cfg_roofline_win = 4;
    h.top->cfg_psel_hyst = 1; // threshold 255 -> 1 win flips target_mode to 00!
    // Make chunk 0 hit fast (pre-warm 1w inline-ECC) and chunk 1 miss slow!
    uint64_t ch0_a = 0x30000000ULL;
    h.blocking_op(0, ch0_a, 0, 1, 0, 0, 0, L);
    for (int i = 0; i < 6; ++i) {
        h.blocking_op((i + 1) & 63, ch0_a, 0, 0, 0, 0, 0, L); // fast chunk 0 hit!
        uint64_t ch1_a = 0x31004000ULL + uint64_t(i) * 0x4000ULL;
        h.init_block512_in_golden(ch1_a);
        h.blocking_op((i + 10) & 63, ch1_a, 1, 0, 0, 0, 0, L); // slow chunk 1 miss!
    }
    // Step to let staggered chunk 2 drain run and complete!
    for (int i = 0; i < 1500 && h.top->stat_chunk_drains == 0; ++i) h.step();

    auto& ps = h.pstats[L];
    if (h.drain_bk_writes.size() < 4) {
        ++h.total_beat_mismatches;
        ++ps.rd_beat_mismatches;
        ps.sample_errors.emplace_back("P4_DRAIN did NOT emit >=4 backing write beats!");
    } else {
        for (int w = 0; w < 2; ++w) {
            for (int bi = 0; bi < 2; ++bi) {
                Beat256 got = h.drain_bk_writes[w * 2 + bi].second;
                Beat256 exp = exp_drain[w].b[bi];
                ++h.total_beats_checked;
                ++ps.rd_beats_checked;
                if (got != exp) {
                    ++h.total_beat_mismatches;
                    ++ps.rd_beat_mismatches;
                    if (ps.sample_errors.size() < 5) {
                        char msg[220];
                        std::snprintf(msg, sizeof(msg), "P4_DRAIN walk=%d beat=%d got=%s exp=%s",
                            w, bi, hex_beat(got).c_str(), hex_beat(exp).c_str());
                        ps.sample_errors.emplace_back(msg);
                    }
                }
            }
        }
    }
}

// =============================================================================
// P5: GPU 512B Flat (300+ ops: PT 128B R/W + Comp 512B 16-beat Encode -> M1 HBM ->
//                    Invertible Decode -> 2-bank DBC readback!)
// =============================================================================
void run_path5_gpu_512b(ScoreboardHarness& h) {
    const std::string L_PT   = "P5a_GPU_PT_128B";
    const std::string L_COMP = "P5b_GPU_Comp_512B_M1_Decode";

    // 5a. GPU Pass-Through mode (default_mode=0): concurrent 128B (4-beat) R/W ops!
    h.reset(1, 0);
    const int n_gpt = h.compact_mode ? 8 : 40;
    std::vector<uint64_t> gaddrs;
    for (int i = 0; i < n_gpt; ++i) {
        uint64_t a = 0x40000000ULL + uint64_t(i) * 512ULL;
        gaddrs.push_back(a);
        h.blocking_op(i & 63, a, 0, 1, 0, 1 /*128B*/, 0, L_PT);
    }
    // Concurrent readback of 128B writes
    int p = 0;
    for (int cyc = 0; cyc < 3000 && (p < n_gpt || h.inflight_cnt > 0); ++cyc) {
        if (p < n_gpt && h.push_op((20 + p) & 63, gaddrs[p], 0, 0, 0, 1, 0, L_PT)) ++p;
        h.step();
    }
    h.drain_all(500, L_PT);

    // 5b. GPU 512B Compressed mode (default_mode=1 -> active at cyc 0!):
    //     Write full 512B blocks (16 beats -> invertible codec -> buf_sram -> M1 HBM write!),
    //     then read back EVERY subline via Codec decode -> 2-bank DBC!
    h.reset(1, 1);
    const int n_gcomp = h.compact_mode ? 2 : 8;
    for (int b = 0; b < n_gcomp; ++b) {
        uint64_t a = 0x42000000ULL + uint64_t(b) * 0x4000ULL;
        h.last_gpu_hbm_wr_base = 0;
        h.blocking_op(b & 63, a, 0, 1, 0, 0, 1 /*512B*/, L_COMP, true, 6);
        h.drain_all(1000, L_COMP);
        // Install compressed HBM location into Q4/GPU BTT descriptor so readback hits WAY_COMP -> Codec decode!
        if (h.last_gpu_hbm_wr_base != 0) {
            uint32_t blk = static_cast<uint32_t>((a >> 9) & 0x1FFFFFULL);
            uint16_t ext = static_cast<uint16_t>((a >> 30) & 0xFFFFULL);
            uint16_t slab = static_cast<uint16_t>((h.last_gpu_hbm_wr_base >> 11) & 0x3FFFu);
            uint16_t off  = static_cast<uint16_t>(h.last_gpu_hbm_wr_base & 0x7FFu);
            h.install_q4_tag_in_hbm(0, blk, ext, static_cast<uint8_t>(b), REV2_WAY_COMP, slab, off, static_cast<uint8_t>(h.last_gpu_hbm_wr_len));
            // Read subline 0 (triggers Codec decode -> DBC fill) then sublines 1..7 (DBC hits!)
            for (int s = 0; s < 8; ++s) {
                h.blocking_op((16 + s) & 63, a + s * 64, 0, 0, 0, 0, 0, L_COMP);
            }
            h.drain_all(1000, L_COMP);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string report_path = "/home/matt/compression/fc_signoff/hbm_pareto_test/reports/rev2_t10_data_integrity.json";
    std::string dump_win7_base;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dump-win7" && i + 1 < argc) {
            dump_win7_base = argv[++i];
        } else {
            report_path = a;
        }
    }

    ScoreboardHarness h;
    if (!dump_win7_base.empty()) {
        h.compact_mode = true;
        h.start_trace(dump_win7_base);
    }
    run_path1_1w_64b(h);
    run_path2_q4_512b(h);
    run_path3_way_zero(h);
    run_path4_chunk_drain(h);
    run_path5_gpu_512b(h);
    h.stop_trace();

    uint64_t min_beats = h.compact_mode ? 200 : 1000;
    bool all_pass = (h.total_beat_mismatches == 0 && h.codec_decode_corrupt_cnt == 0 && h.total_beats_checked >= min_beats);
    if (!dump_win7_base.empty()) {
        std::cout << "Dumped win7 rev2_stage2_v1 trace: " << dump_win7_base
                  << " (" << h.trace_recorded << " cycles, starts_from_reset="
                  << (h.trace_starts_from_reset ? "true" : "false") << ")\n";
    }
    std::cout << "=== T10_DATA_INTEGRITY (256-bit End-to-End Golden Scoreboard) ===\n";
    std::cout << "Total 256b beats checked: " << h.total_beats_checked
              << " | Beat mismatches: " << h.total_beat_mismatches
              << " | Codec corrupts: " << h.codec_decode_corrupt_cnt << "\n";

    std::ofstream jf(report_path);
    jf << "{\n"
       << "  \"schema\": \"rev2_t10_data_integrity_v1\",\n"
       << "  \"total_beats_checked\": " << h.total_beats_checked << ",\n"
       << "  \"total_beat_mismatches\": " << h.total_beat_mismatches << ",\n"
       << "  \"codec_decode_corrupt_cnt\": " << h.codec_decode_corrupt_cnt << ",\n"
       << "  \"ALL_PASS\": " << (all_pass ? "true" : "false") << ",\n"
       << "  \"paths\": {\n";

    size_t idx = 0;
    for (const auto& kv : h.pstats) {
        const auto& name = kv.first;
        const auto& ps   = kv.second;
        bool pok = (ps.rd_beat_mismatches == 0 && ps.timeouts == 0 && ps.codec_corrupt == 0 && ps.rd_beats_checked > 0);
        if (!pok) all_pass = false;
        std::cout << "  [" << (pok ? "PASS" : "FAIL") << "] " << std::left << std::setw(32) << name
                  << " ops=" << std::setw(5) << ps.ops_completed
                  << " beats=" << std::setw(5) << ps.rd_beats_checked
                  << " mism=" << std::setw(5) << ps.rd_beat_mismatches
                  << " cod_err=" << std::setw(4) << ps.codec_corrupt
                  << " to=" << ps.timeouts << "\n";
        for (const auto& err : ps.sample_errors) {
            std::cout << "      ERR: " << err << "\n";
        }
        jf << "    \"" << name << "\": {"
           << "\"PASS\": " << (pok ? "true" : "false")
           << ", \"ops\": " << ps.ops_completed
           << ", \"beats_checked\": " << ps.rd_beats_checked
           << ", \"mismatches\": " << ps.rd_beat_mismatches
           << ", \"codec_corrupt\": " << ps.codec_corrupt
           << ", \"timeouts\": " << ps.timeouts << "}"
           << (++idx < h.pstats.size() ? ",\n" : "\n");
    }
    jf << "  }\n}\n";
    jf.close();
    std::cout << "Report: " << report_path << " | ALL_PASS=" << (all_pass ? "true" : "false") << "\n";
    return all_pass ? 0 : 1;
}
