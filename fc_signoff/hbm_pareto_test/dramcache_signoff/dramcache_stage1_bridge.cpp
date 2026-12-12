// =============================================================================
// dramcache_stage1_bridge.cpp
//
// Stage-1 Verilator 5.055 <-> CPU Arch Sim Bridge (ZERO Black Boxes!)
// Implements 100% of /home/matt/compression/hbm_sys_sim/dram_cache_lazy/DRAMCACHE_RTL_COSIM_ABI.h
//
// Wraps:
//   - UNMODIFIED %50 pc_hbm3e_ctrl_dramcache.v (100% sync-reset DFFHQN)
//   - REAL %53 BSIM4-compiled SRAM & AVFS models:
//       sram_mtc_16kb_6t, sram_dbc_16kb_6t, sram_mbpf_512b_6t,
//       sram_beatbuf_8kb_6t, blk_avfs_canary_500
// =============================================================================

#include "/home/matt/compression/hbm_sys_sim/dram_cache_lazy/DRAMCACHE_RTL_COSIM_ABI.h"
#include "Vdramcache_stage1_top.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static constexpr uint32_t CFG_BTT_BASE = 0x040000u; // Upper 256K bursts [0x040000..0x07FFFF] -> 100% disjoint from data slabs [0x002000..0x03FFFF]!
static constexpr uint32_t CFG_SLAB_BASE = 0x0004u;
static constexpr uint32_t HBM_MEM_SLOTS = 524288u;  // 524,288 x 32B = 16 MB (zero aliasing for 2048*128 tag bursts + data!)
static constexpr uint32_t Q4_SET_BUDGET_BYTES = 32768u;
static constexpr uint32_t Q4_MAX_WAYS = 64u;
static constexpr uint32_t INLINE_TAG_SETS = 65536u;

static inline uint32_t hbm_slot(uint32_t addr25) {
    return addr25 & 0x7FFFFu;
}

static inline uint8_t popcnt8(uint8_t x) {
    return static_cast<uint8_t>(__builtin_popcount(static_cast<unsigned>(x)));
}

using Beat256 = std::array<uint32_t, 8>;

static inline void read_vlwide8(const VlWide<8>& src, Beat256& dst) {
    for (int i = 0; i < 8; ++i) dst[i] = src[i];
}

static inline void write_vlwide8(const Beat256& src, VlWide<8>& dst) {
    for (int i = 0; i < 8; ++i) dst[i] = src[i];
}

static inline Beat256 make_host_beat(uint64_t phys_addr, uint32_t beat_idx, uint8_t is_zero) {
    Beat256 b{};
    if (is_zero) return b;
    uint32_t lo = static_cast<uint32_t>(phys_addr & 0xFFFFFFFFULL);
    uint32_t hi = static_cast<uint32_t>((phys_addr >> 32) & 0xFFFFFFFFULL);
    b[0] = 0xDCA50000u | (beat_idx & 0xFFFFu);
    b[1] = lo;
    b[2] = hi ^ 0x5A5A3C3Cu;
    b[3] = lo ^ (beat_idx * 0x9E3779B9u);
    b[4] = 0xC0510000u | (beat_idx & 0xFFFFu);
    b[5] = ~lo;
    b[6] = hi ^ 0xA5A5C3C3u;
    b[7] = 0xF00D0000u | ((lo >> 6) & 0xFFFFu);
    return b;
}

static inline Beat256 xor_codec_beat(const Beat256& in) {
    static constexpr uint32_t K[8] = {
        0x9ABCDEF0u, 0x12345678u, 0xCAFEBABEu, 0xA5A55A5Au,
        0x9ABCDEF0u, 0x12345678u, 0xCAFEBABEu, 0xA5A55A5Au
    };
    Beat256 out;
    for (int i = 0; i < 8; ++i) out[i] = in[i] ^ K[i];
    return out;
}

struct InlineTagEntry {
    uint64_t line64 = 0;
    uint8_t  valid  = 0;
    uint8_t  dirty  = 0;
};

struct Q4WayMeta {
    uint16_t hash15   = 0;
    uint16_t mtc_tag  = 0; // 15-bit {ext_tag[3:0], blk[20:10]}
    uint8_t  valid    = 0;
    uint8_t  vmask    = 0;
    uint8_t  dmask    = 0;
    uint8_t  wstate   = 0; // 0=WAY_UNCOMP, 1=WAY_COMP, 2=WAY_ZERO
    uint8_t  incomp   = 0;
    uint16_t slab     = 0;
    uint16_t off      = 0;
    uint8_t  subb[8]  = {6, 6, 6, 6, 6, 6, 6, 6};
    uint64_t lru_ts   = 0;
};

struct Q4SetMeta {
    std::array<Q4WayMeta, Q4_MAX_WAYS> ways{};
    uint32_t used_bytes = 0;
    uint32_t valid_ways = 0;
    int      last_comp_way = -1;
};

static inline uint32_t way_used_bytes(const Q4WayMeta& wm) {
    if (!wm.valid || wm.wstate == 2) return 0u;
    if (wm.wstate == 0) return static_cast<uint32_t>(popcnt8(wm.vmask)) * 512u;
    uint32_t b = 0u;
    for (int k = 0; k < 8; ++k) {
        if ((wm.vmask >> k) & 1u) b += static_cast<uint32_t>(wm.subb[k] ? wm.subb[k] : 6) * 32u;
    }
    return b;
}

static inline void recompute_q4_set_accounting(Q4SetMeta& s) {
    uint32_t bytes = 0u, ways = 0u;
    for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
        if (s.ways[w].valid) {
            ++ways;
            bytes += way_used_bytes(s.ways[w]);
        }
    }
    s.used_bytes = bytes;
    s.valid_ways = ways;
}

// Pack exact 256-bit Q4 way descriptor matching pc_hbm3e_ctrl_dramcache.v & pack_q4_desc
static Beat256 pack_q4_desc_word(
    uint8_t vmask, uint8_t dmask, uint8_t wstate, uint8_t incomp, uint8_t widx,
    uint8_t pressure, uint16_t slab, uint16_t off, const uint8_t subb[8],
    uint8_t has_incomp_lru, uint16_t vic_tag, uint8_t vic_dmask, uint8_t vic_vmask,
    uint8_t vic_widx, uint8_t vic_incomp, uint16_t vic_slab, uint16_t vic_off
) {
    Beat256 d{};
    auto set_bits = [&](int lo, int width, uint32_t val) {
        uint64_t mask = (width >= 32) ? 0xFFFFFFFFULL : ((1ULL << width) - 1ULL);
        uint64_t v = static_cast<uint64_t>(val) & mask;
        int w = lo / 32;
        int b = lo % 32;
        d[w] |= static_cast<uint32_t>(v << b);
        if (b + width > 32 && w + 1 < 8) {
            d[w + 1] |= static_cast<uint32_t>(v >> (32 - b));
        }
    };
    set_bits(0,   8, vmask);
    set_bits(8,   8, dmask);
    set_bits(16,  2, wstate);
    set_bits(18,  1, incomp);
    set_bits(19,  6, widx);
    set_bits(31,  1, pressure);
    set_bits(32, 14, slab);
    set_bits(46, 11, off);
    for (int s = 0; s < 8; ++s) {
        set_bits(80 + s * 5, 5, subb[s]);
    }
    set_bits(128,  1, has_incomp_lru);
    set_bits(129, 15, vic_tag);
    set_bits(144,  8, vic_dmask);
    set_bits(152,  8, vic_vmask);
    set_bits(160,  6, vic_widx);
    set_bits(168,  1, vic_incomp);
    set_bits(169, 14, vic_slab);
    set_bits(183, 11, vic_off);
    return d;
}

struct DramCacheRtlCtx {
    VerilatedContext* vctx = nullptr;
    Vdramcache_stage1_top* top = nullptr;

    uint32_t pc_id = 0;
    uint8_t  default_mode = 1;
    uint16_t backing_bw_gbs = 256;
    uint16_t backing_rtt_cyc = 80;
    uint16_t codec_dec_cyc = 18;
    uint32_t seed = 1;
    uint8_t  prefill_stale_flag = 0;
    uint64_t sim_cyc = 0;
    uint64_t lru_clock = 100;

    // Backing & HBM memory + tag arrays
    std::vector<Beat256> hbm_mem;
    std::vector<InlineTagEntry> inline_tags;
    std::unordered_map<uint32_t, Q4SetMeta> q4_sets;
    std::unordered_map<uint32_t, Beat256> bk_mem;

    // HBM MC BFM state
    bool     hbm_act = false;
    bool     hbm_wr_q = false;
    bool     hbm_is_tag_q = false;
    uint32_t hbm_addr_q = 0;
    uint32_t hbm_rem = 0;
    uint32_t hbm_lat_rem = 0;
    uint16_t cur_hbm_lat = 1;
    uint64_t cur_line64 = 0;
    uint8_t  cur_req_wr = 0;
    uint8_t  cur_active_mode = 1;
    uint32_t last_lazy_slab = 0;
    uint32_t last_lazy_off = 0;
    uint8_t  last_lazy_bursts = 0;

    // Backing-store (DDR5 / CXL 3.0) BFM state
    bool     bk_act = false;
    bool     bk_wr_q = false;
    uint32_t bk_addr_q = 0;
    uint32_t bk_rem = 0;
    uint32_t bk_lat_rem = 0;
    uint16_t cur_bk_lat = 1;

    // Codec BFM state
    int      c_st = 0; // 0=idle, 1=ingest, 2=delay, 3=emit
    bool     c_enc_q = false;
    bool     c_m4k_q = false;
    uint32_t c_in_rem = 0;
    uint32_t c_out_rem = 0;
    uint32_t c_idx = 0;
    uint32_t c_delay_rem = 0;
    uint8_t  cur_comp_bursts_512b = 6;
    std::array<Beat256, 128> c_buf{};

    // Per-access counters
    uint32_t acc_hbm_rd_bursts = 0;
    uint32_t acc_hbm_wr_bursts = 0;
    uint32_t acc_tag_hbm_rd_bursts = 0;
    uint32_t acc_bk_rd_bytes = 0;
    uint32_t acc_bk_wr_bytes = 0;
    uint32_t acc_codec_clk_en_cyc = 0;

    // Stage-2 Pin-Level Trace Dumper (Full-Width 1280b stimulus / 1152b golden for open-loop %55 SDF-GLS!)
    bool          trace_active = false;
    bool          trace_starts_from_reset = false;
    uint32_t      trace_max_cyc = 0;
    uint32_t      trace_recorded = 0;
    std::string   trace_base_path;
    std::ofstream trace_stim_f;
    std::ofstream trace_gold_f;

    DramCacheRtlCtx() {
        vctx = new VerilatedContext();
        vctx->randReset(0);
        top = new Vdramcache_stage1_top(vctx);
        hbm_mem.resize(HBM_MEM_SLOTS);
        inline_tags.resize(INLINE_TAG_SETS);
    }

    ~DramCacheRtlCtx() {
        stop_trace();
        if (top) { top->final(); delete top; top = nullptr; }
        if (vctx) { delete vctx; vctx = nullptr; }
    }

    void stop_trace() {
        if (!trace_active) return;
        trace_active = false;
        if (trace_stim_f.is_open()) trace_stim_f.close();
        if (trace_gold_f.is_open()) trace_gold_f.close();
        // Write companion meta.json
        std::ofstream mf(trace_base_path + "_meta.json");
        if (mf.is_open()) {
            mf << "{\n"
               << "  \"schema_version\": \"dramcache_stage2_v1\",\n"
               << "  \"controller\": \"pc_hbm3e_ctrl_dramcache\",\n"
               << "  \"pc_id\": " << pc_id << ",\n"
               << "  \"cycles\": " << trace_recorded << ",\n"
               << "  \"starts_from_reset\": " << (trace_starts_from_reset ? "true" : "false") << ",\n"
               << "  \"stimulus_bits\": 1280,\n"
               << "  \"golden_bits\": 1152,\n"
               << "  \"stimulus_hex\": \"" << trace_base_path << "_stimulus.hex\",\n"
               << "  \"golden_hex\": \"" << trace_base_path << "_golden.hex\",\n"
               << "  \"sram_models\": [\"sram_mtc_16kb_6t\", \"sram_dbc_16kb_6t\", \"sram_mbpf_512b_6t\", \"sram_beatbuf_8kb_6t\", \"blk_avfs_canary_500\"]\n"
               << "}\n";
            mf.close();
        }
    }

    static void write_hex_words_msb_first(std::ofstream& f, const uint32_t* w, int n_words) {
        char buf[16];
        for (int i = n_words - 1; i >= 0; --i) {
            std::snprintf(buf, sizeof(buf), "%08x", w[i]);
            f << buf;
        }
        f << '\n';
    }

    void record_trace_cycle() {
        if (!trace_active || trace_recorded >= trace_max_cyc) return;
        if (trace_recorded == 0) trace_starts_from_reset = (top->rst_n == 0);

        // Full-width 1280-bit (40 x 32b words) stimulus capturing EVERY cycle-varying primary input
        uint32_t s[40]{};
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
                (uint32_t(top->cfg_roofline_win & 0x3Fu) << 21);
        s[35] = (uint32_t(top->host_req_ext_tag & 0xFFFFu) << 0) |
                (uint32_t(top->cfg_hbm_bw_inv_q8 & 0xFFu) << 16) |
                (uint32_t(top->cfg_bk_bw_inv_q8 & 0xFFu) << 24);
        s[36] = (uint32_t(top->cfg_dwell_thresh & 0xFFFFu) << 0) |
                (uint32_t(top->cfg_drain_walk_max & 0xFFu) << 16) |
                (uint32_t(top->csr_idx & 0x7u) << 24) |
                (uint32_t(top->csr_mode & 0x3u) << 27) |
                (uint32_t(top->csr_tier_b & 1u) << 29) |
                (uint32_t(top->compact_2to1_req & 1u) << 30);
        s[37] = (uint32_t(top->cfg_btt_base_burst & 0x1FFFFFFu) << 0) |
                (uint32_t(top->compact_2to1_cls & 0xFu) << 25);
        s[38] = (uint32_t(top->cfg_slab_base_id & 0x3FFFu) << 0) |
                (uint32_t(top->cfg_mbpf_age_thresh & 0x1FFFFu) << 14);
        s[39] = (uint32_t(top->csr_base & 0x1FFFFFu) << 0);

        // Full-width 1152-bit (36 x 32b words) golden outputs sampled right before posedge
        uint32_t g[36]{};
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
                (uint32_t(top->host_resp_mode4k & 1u) << 8) |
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
                (uint32_t(top->obs_dbc_ce & 1u) << 29) |
                (uint32_t(top->obs_mbpf_ce & 1u) << 30) |
                (uint32_t(top->obs_buf_ce & 1u) << 31);

        write_hex_words_msb_first(trace_stim_f, s, 40);
        write_hex_words_msb_first(trace_gold_f, g, 36);
        ++trace_recorded;
    }

    // Sync a Q4 set's hash vector + descriptors into hbm_mem so RTL 4B+1B probes read real bits!
    void sync_q4_set_to_hbm(uint32_t set_idx) {
        auto it = q4_sets.find(set_idx);
        if (it == q4_sets.end()) return;
        const Q4SetMeta& s = it->second;
        uint32_t h_addr = CFG_BTT_BASE + ((set_idx & 0x7FFu) << 7); // BUG-11b/c: 128-burst stride per Q4 set!

        // Compute pressure & LRU victim (stale/incomp priority per BUG-04 + Bridge-R2-04a/04b!)
        uint32_t comp_uncomp_bytes = 0u;
        for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
            if (s.ways[w].valid && s.ways[w].wstate == 0 && !s.ways[w].incomp) {
                comp_uncomp_bytes += way_used_bytes(s.ways[w]);
            }
        }
        uint8_t pressure = ((s.used_bytes + 1024u > Q4_SET_BUDGET_BYTES) ||
                            (comp_uncomp_bytes > ((3u * Q4_SET_BUDGET_BYTES) / 8u)) ||
                            (s.valid_ways >= Q4_MAX_WAYS)) ? 1 : 0;
        int best_comp_vic = -1;
        uint64_t best_comp_ts = UINT64_MAX;
        int best_incomp_vic = -1;
        uint64_t best_incomp_ts = UINT64_MAX;
        int best_any_comp_way = -1;
        uint64_t best_any_comp_ts = UINT64_MAX;
        for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
            const auto& wm = s.ways[w];
            if (!wm.valid) continue;
            if (wm.wstate == 0) { // WAY_UNCOMP victims
                if (wm.incomp) {
                    if (wm.lru_ts < best_incomp_ts) { best_incomp_ts = wm.lru_ts; best_incomp_vic = w; }
                } else {
                    if (wm.lru_ts < best_comp_ts) { best_comp_ts = wm.lru_ts; best_comp_vic = w; }
                }
            } else if (wm.wstate == 1) { // WAY_COMP fallback cold evict if 0 WAY_UNCOMP left
                if (wm.lru_ts < best_any_comp_ts) { best_any_comp_ts = wm.lru_ts; best_any_comp_way = w; }
            }
        }
        uint8_t has_incomp_lru = 0;
        int vic_w = best_comp_vic;
        bool fallback_cold_comp_evict = false;
        if (best_incomp_vic >= 0 &&
            (best_comp_vic < 0 || (comp_uncomp_bytes <= ((3u * Q4_SET_BUDGET_BYTES) / 8u) && best_incomp_ts <= best_comp_ts))) {
            has_incomp_lru = 1;
            vic_w = best_incomp_vic;
        } else if (vic_w < 0 && best_any_comp_way >= 0) {
            // Full set has 0 WAY_UNCOMP ways left: cold-evict oldest WAY_COMP (0 codec, never re-compress way 0!)
            has_incomp_lru = 1;
            vic_w = best_any_comp_way;
            fallback_cold_comp_evict = true;
        }
        uint16_t vic_tag = 0, vic_slab = CFG_SLAB_BASE, vic_off = 0;
        uint8_t vic_dmask = 0, vic_vmask = 0xFF, vic_widx = 0, vic_incomp = 0;
        if (vic_w >= 0) {
            const auto& vm = s.ways[vic_w];
            vic_tag = vm.mtc_tag;
            vic_dmask = vm.dmask;
            vic_vmask = vm.vmask ? vm.vmask : 0x01;
            vic_widx = static_cast<uint8_t>(vic_w);
            vic_incomp = fallback_cold_comp_evict ? 1 : vm.incomp;
            vic_slab = vm.slab;
            vic_off = vm.off;
        }

        // Write 4-burst (64 x 16b) hash vector into hbm_mem
        for (int b = 0; b < 4; ++b) {
            Beat256 hv{};
            for (int lane = 0; lane < 16; ++lane) {
                int slot = b * 16 + lane;
                uint16_t entry = s.ways[slot].valid ? static_cast<uint16_t>(0x8000u | (s.ways[slot].hash15 & 0x7FFFu)) : 0u;
                int word = lane / 2;
                int shift = (lane & 1) ? 16 : 0;
                hv[word] |= (static_cast<uint32_t>(entry) << shift);
            }
            hbm_mem[hbm_slot(h_addr + b)] = hv;
        }
        // Write matched descriptors for valid ways
        for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
            if (!s.ways[w].valid) continue;
            const auto& wm = s.ways[w];
            hbm_mem[hbm_slot(h_addr + 4u + static_cast<uint32_t>(w))] = pack_q4_desc_word(
                wm.vmask, wm.dmask, wm.wstate, wm.incomp, static_cast<uint8_t>(w),
                pressure, wm.slab, wm.off, wm.subb,
                has_incomp_lru, vic_tag, vic_dmask, vic_vmask, vic_widx, vic_incomp, vic_slab, vic_off
            );
        }
        // Write set-pressure + victim summary word at h_addr + 68u (4 + 64) for page-miss promote probes!
        static constexpr uint8_t ZERO_SUBB[8] = {6, 6, 6, 6, 6, 6, 6, 6};
        hbm_mem[hbm_slot(h_addr + 68u)] = pack_q4_desc_word(
            0, 0, 0, 0, 0,
            pressure, CFG_SLAB_BASE, 0, ZERO_SUBB,
            has_incomp_lru, vic_tag, vic_dmask, vic_vmask, vic_widx, vic_incomp, vic_slab, vic_off
        );
    }

    // Lazily initialize a Q4 set (Bridge-R2-04b: realistic <=32KB steady-state prefill leaving >=48/64 free tags!)
    Q4SetMeta& get_or_init_q4_set(uint32_t set_idx, uint8_t init_cb = 6) {
        auto it = q4_sets.find(set_idx);
        if (it != q4_sets.end()) return it->second;
        Q4SetMeta& s = q4_sets[set_idx];
        if (prefill_stale_flag != 0) {
            const uint8_t cb_clamped = std::max<uint8_t>(1, std::min<uint8_t>(16, init_cb ? init_cb : 6));
            const bool all_incomp = (cb_clamped >= 14);
            if (all_incomp) {
                for (uint32_t w = 0; w < 8u; ++w) {
                    Q4WayMeta& wm = s.ways[w];
                    wm.valid   = 1;
                    wm.hash15  = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.mtc_tag = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.vmask   = 0xFFu;
                    wm.dmask   = 0x00u;
                    wm.wstate  = 0;
                    wm.incomp  = 1;
                    wm.slab    = CFG_SLAB_BASE;
                    wm.off     = static_cast<uint16_t>((w * 16u) & 0x7FFu);
                    for (int k = 0; k < 8; ++k) wm.subb[k] = cb_clamped;
                    wm.lru_ts  = 1u + w;
                }
            } else {
                uint32_t w = 0;
                uint32_t used = 0;
                for (; w < 5u; ++w) {
                    Q4WayMeta& wm = s.ways[w];
                    wm.valid   = 1;
                    wm.hash15  = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.mtc_tag = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.vmask   = (w < 2u) ? 0x01u : 0xFFu;
                    wm.dmask   = 0x00u;
                    wm.wstate  = 0;
                    wm.incomp  = (w < 2u) ? 1 : 0;
                    wm.slab    = CFG_SLAB_BASE;
                    wm.off     = static_cast<uint16_t>((w * 16u) & 0x7FFu);
                    for (int k = 0; k < 8; ++k) wm.subb[k] = cb_clamped;
                    wm.lru_ts  = 1u + w;
                    used      += (w < 2u) ? 512u : 4096u;
                }
                const uint32_t sec_b  = static_cast<uint32_t>(cb_clamped) * 32u;
                const uint32_t page_b = 8u * sec_b;
                while (w < 24u && (used + page_b) <= Q4_SET_BUDGET_BYTES) {
                    Q4WayMeta& wm = s.ways[w];
                    wm.valid   = 1;
                    wm.hash15  = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.mtc_tag = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.vmask   = 0xFFu;
                    wm.dmask   = 0x00u;
                    wm.wstate  = 1;
                    wm.incomp  = 0;
                    wm.slab    = CFG_SLAB_BASE;
                    wm.off     = static_cast<uint16_t>((w * 16u) & 0x7FFu);
                    for (int k = 0; k < 8; ++k) wm.subb[k] = cb_clamped;
                    wm.lru_ts  = 1u + w;
                    used      += page_b;
                    ++w;
                }
                if (w < 24u && (used + 1024u) <= Q4_SET_BUDGET_BYTES) {
                    const uint32_t rem_b = Q4_SET_BUDGET_BYTES - used;
                    const uint32_t nsec  = std::max<uint32_t>(1u, std::min<uint32_t>(8u, rem_b / std::max<uint32_t>(32u, sec_b)));
                    Q4WayMeta& wm = s.ways[w];
                    wm.valid   = 1;
                    wm.hash15  = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.mtc_tag = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.vmask   = static_cast<uint8_t>((1u << nsec) - 1u);
                    wm.dmask   = 0x00u;
                    wm.wstate  = 1;
                    wm.incomp  = 0;
                    wm.slab    = CFG_SLAB_BASE;
                    wm.off     = static_cast<uint16_t>((w * 16u) & 0x7FFu);
                    for (int k = 0; k < 8; ++k) wm.subb[k] = cb_clamped;
                    wm.lru_ts  = 1u + w;
                }
            }
            recompute_q4_set_accounting(s);
            sync_q4_set_to_hbm(set_idx);
        }
        return s;
    }

    void update_q4_set_after_access(
        uint8_t chunk_id, uint32_t blk_addr, uint16_t ext_tag, uint8_t is_wr,
        uint8_t is_zero, uint8_t comp_bursts, bool dram_hit, bool mbpf_bypass,
        bool lazy_comp_trig, bool incomp_evict_trig
    ) {
        if (mbpf_bypass) return;
        uint32_t set_idx = ((uint32_t(chunk_id) & 0x7u) << 8) | ((blk_addr >> 3) & 0xFFu);
        uint16_t mtc_tag = static_cast<uint16_t>(((ext_tag & 0xFu) << 11) | ((blk_addr >> 10) & 0x7FFu));
        uint16_t hash15  = static_cast<uint16_t>((mtc_tag ^ ((chunk_id & 0x1Fu) << 10)) & 0x7FFFu);
        uint8_t  sec_idx = static_cast<uint8_t>(blk_addr & 0x7u);

        Q4SetMeta& s = get_or_init_q4_set(set_idx, comp_bursts);
        ++lru_clock;

        int just_comp_vic = -1;
        // If hardware triggered lazy-victim compress or incomp/cold eviction, reflect that on LRU victim!
        if (lazy_comp_trig || incomp_evict_trig) {
            int vic = -1;
            uint64_t best_ts = UINT64_MAX;
            for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                if (s.ways[w].valid && s.ways[w].wstate == 0) {
                    if (incomp_evict_trig && !s.ways[w].incomp) continue;
                    if (s.ways[w].lru_ts < best_ts) { best_ts = s.ways[w].lru_ts; vic = w; }
                }
            }
            if (vic < 0 && incomp_evict_trig) {
                for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                    if (s.ways[w].valid && s.ways[w].wstate == 1 && s.ways[w].lru_ts < best_ts) {
                        best_ts = s.ways[w].lru_ts; vic = w;
                    }
                }
            }
            if (vic >= 0) {
                auto& vm = s.ways[vic];
                if (incomp_evict_trig) {
                    vm = Q4WayMeta{};
                } else {
                    vm.wstate = 1; // WAY_COMP
                    vm.incomp = 0;
                    uint8_t cb = std::max<uint8_t>(1, std::min<uint8_t>(14, comp_bursts));
                    for (int k = 0; k < 8; ++k) vm.subb[k] = cb;
                    if (last_lazy_slab) { vm.slab = static_cast<uint16_t>(last_lazy_slab); vm.off = static_cast<uint16_t>(last_lazy_off); }
                    just_comp_vic = vic;
                    s.last_comp_way = vic;
                }
                recompute_q4_set_accounting(s);
            }
        }

        // Find or allocate way for current page (Bridge-R2-04b: NEVER overwrite just_comp_vic / last_comp_way!)
        int found = -1, empty_w = -1, lru_w = -1;
        uint64_t min_ts = UINT64_MAX;
        for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
            if (s.ways[w].valid && s.ways[w].hash15 == hash15) { found = w; break; }
            if (!s.ways[w].valid && empty_w < 0) empty_w = w;
            if (s.ways[w].valid && w != just_comp_vic && w != s.last_comp_way && s.ways[w].lru_ts < min_ts) {
                min_ts = s.ways[w].lru_ts; lru_w = w;
            }
        }
        if (found < 0 && empty_w < 0 && lru_w < 0) lru_w = 0;
        if (found < 0) {
            found = (empty_w >= 0) ? empty_w : lru_w;
            Q4WayMeta& wm = s.ways[found];
            wm = Q4WayMeta{};
            wm.valid = 1;
            wm.hash15 = hash15;
            wm.mtc_tag = mtc_tag;
            wm.wstate = (is_wr && is_zero) ? 2 : 0;
            wm.incomp = (comp_bursts >= 14) ? 1 : 0;
            wm.slab = CFG_SLAB_BASE;
            wm.off = static_cast<uint16_t>(blk_addr & 0x7FFu);
            for (int k = 0; k < 8; ++k) wm.subb[k] = std::max<uint8_t>(1, std::min<uint8_t>(16, comp_bursts));
        }

        Q4WayMeta& wm = s.ways[found];
        wm.vmask |= static_cast<uint8_t>(1u << sec_idx);
        if (is_wr) wm.dmask |= static_cast<uint8_t>(1u << sec_idx);
        wm.subb[sec_idx] = std::max<uint8_t>(1, std::min<uint8_t>(16, comp_bursts));
        if (wm.wstate == 0) wm.incomp = (comp_bursts >= 14) ? 1 : 0;
        if (is_wr && is_zero) {
            wm.wstate = 2; // WAY_ZERO
            wm.incomp = 0;
        }
        wm.lru_ts = lru_clock;
        (void)dram_hit;
        recompute_q4_set_accounting(s);

        // Bridge-R2-04a: Strictly enforce s.used_bytes <= Q4_SET_BUDGET_BYTES (32,768 B, 0 B slack!)
        while (s.used_bytes > Q4_SET_BUDGET_BYTES) {
            int ev = -1;
            uint64_t ev_ts = UINT64_MAX;
            for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                if (w == found || !s.ways[w].valid) continue;
                if (s.ways[w].wstate == 0 && s.ways[w].incomp && s.ways[w].lru_ts < ev_ts) {
                    ev_ts = s.ways[w].lru_ts; ev = w;
                }
            }
            if (ev < 0) break;
            s.ways[ev] = Q4WayMeta{};
            recompute_q4_set_accounting(s);
        }
        while (s.used_bytes > Q4_SET_BUDGET_BYTES) {
            int ev = -1;
            uint64_t ev_ts = UINT64_MAX;
            for (int pass = 0; pass < 4 && ev < 0; ++pass) {
                for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                    if (w == found || !s.ways[w].valid) continue;
                    bool is_just_comp = (w == just_comp_vic || w == s.last_comp_way);
                    bool is_stale     = ((s.ways[w].hash15 & 0xFF00u) == 0x5E00u);
                    bool match = (pass == 0) ? (is_stale && !is_just_comp)
                               : (pass == 1) ? (s.ways[w].wstate == 1 && !is_just_comp)
                               : (pass == 2) ? (!is_just_comp)
                               : true;
                    if (match && s.ways[w].lru_ts < ev_ts) { ev_ts = s.ways[w].lru_ts; ev = w; }
                }
            }
            if (ev < 0) break;
            s.ways[ev] = Q4WayMeta{};
            if (ev == s.last_comp_way) s.last_comp_way = -1;
            recompute_q4_set_accounting(s);
        }
        sync_q4_set_to_hbm(set_idx);
    }

    // Advance exactly 1 controller clock cycle (pre-edge capture -> posedge -> BFM update)
    void step_cycle() {
        // 1. Evaluate combinational signals before posedge
        top->clk = 0;
        top->eval();

        // Capture pre-edge DUT outputs before clock edge
        const uint8_t  pre_hbm_cmd_v  = top->hbm_cmd_valid;
        const uint8_t  pre_hbm_cmd_wr = top->hbm_cmd_wr;
        const uint8_t  pre_hbm_is_tag = top->hbm_cmd_is_tag;
        const uint32_t pre_hbm_addr   = top->hbm_cmd_addr;
        const uint8_t  pre_hbm_bursts = top->hbm_cmd_bursts;
        const uint8_t  pre_hbm_wv     = top->hbm_wdata_valid;
        const uint8_t  pre_hbm_rr     = top->hbm_rdata_ready;
        Beat256        pre_hbm_wd{};
        read_vlwide8(top->hbm_wdata, pre_hbm_wd);

        const uint8_t  pre_bk_cmd_v   = top->bk_cmd_valid;
        const uint8_t  pre_bk_cmd_wr  = top->bk_cmd_wr;
        const uint32_t pre_bk_addr    = top->bk_cmd_addr;
        const uint8_t  pre_bk_bursts  = top->bk_cmd_bursts;
        const uint8_t  pre_bk_wv      = top->bk_wdata_valid;
        const uint8_t  pre_bk_rr      = top->bk_rdata_ready;
        Beat256        pre_bk_wd{};
        read_vlwide8(top->bk_wdata, pre_bk_wd);

        const uint8_t  pre_cod_cmd_v  = top->codec_cmd_valid;
        const uint8_t  pre_cod_enc    = top->codec_cmd_enc;
        const uint8_t  pre_cod_m4k    = top->codec_cmd_mode4k;
        const uint8_t  pre_cod_in_b   = top->codec_in_bursts;
        const uint8_t  pre_cod_inv    = top->codec_in_valid;
        const uint8_t  pre_cod_outr   = top->codec_out_ready;
        const uint8_t  pre_cod_clken  = top->codec_clk_en;
        Beat256        pre_cod_ind{};
        read_vlwide8(top->codec_in_data, pre_cod_ind);

        if (top->rst_n && pre_cod_clken) ++acc_codec_clk_en_cyc;

        // Record Stage-2 trace right before posedge
        record_trace_cycle();

        // 2. Posedge clock -> DUT + real %53 SRAMs sample pre-edge inputs
        top->clk = 1;
        top->eval();
        ++sim_cyc;

        // 3. Update external HBM3E MC / Backing / Codec BFMs (registered post-edge outputs)
        if (!top->rst_n) {
            hbm_act = false; hbm_lat_rem = 0;
            top->hbm_cmd_ready = 1; top->hbm_wdata_ready = 0; top->hbm_rdata_valid = 0;
            top->hbm_inline_tag_hit = 0; top->hbm_inline_dirty = 0;
            bk_act = false; bk_lat_rem = 0;
            top->bk_cmd_ready = 1; top->bk_wdata_ready = 0; top->bk_rdata_valid = 0;
            c_st = 0; c_delay_rem = 0;
            top->codec_cmd_ready = 1; top->codec_in_ready = 0; top->codec_out_valid = 0;
            top->codec_done = 0; top->codec_bypass_flag = 0; top->codec_out_bursts = 0;
        } else {
            // --- HBM3E MC BFM (with cycle-accurate hbm_lat_cyc!) ---
            if (!hbm_act) {
                if (pre_hbm_cmd_v && top->hbm_cmd_ready) {
                    hbm_act      = true;
                    hbm_wr_q     = (pre_hbm_cmd_wr != 0);
                    hbm_is_tag_q = (pre_hbm_is_tag != 0);
                    hbm_addr_q   = pre_hbm_addr;
                    hbm_rem      = (pre_hbm_bursts == 0) ? 1u : uint32_t(pre_hbm_bursts);
                    top->hbm_cmd_ready = 0;
                    if (hbm_wr_q) {
                        acc_hbm_wr_bursts += hbm_rem;
                        if (hbm_rem < 16 && !hbm_is_tag_q && cur_active_mode == 1) {
                            last_lazy_slab = (hbm_addr_q >> 11) & 0x3FFFu;
                            last_lazy_off  = hbm_addr_q & 0x7FFu;
                            last_lazy_bursts = static_cast<uint8_t>(hbm_rem);
                        }
                        top->hbm_wdata_ready = 1;
                    } else {
                        acc_hbm_rd_bursts += hbm_rem;
                        if (hbm_is_tag_q) acc_tag_hbm_rd_bursts += hbm_rem;
                        // Compute real inline-ECC tag match for 1w_64B mode
                        if (!hbm_is_tag_q && cur_active_mode == 0) {
                            uint32_t tidx = (hbm_addr_q >> 1) & (INLINE_TAG_SETS - 1u);
                            const auto& te = inline_tags[tidx];
                            top->hbm_inline_tag_hit = (te.valid && te.line64 == cur_line64) ? 1 : 0;
                            top->hbm_inline_dirty   = (te.valid && te.dirty) ? 1 : 0;
                        }
                        hbm_lat_rem = (cur_hbm_lat > 1) ? uint32_t(cur_hbm_lat - 1) : 0u;
                        if (hbm_lat_rem == 0) {
                            top->hbm_rdata_valid = 1;
                            write_vlwide8(hbm_mem[hbm_slot(hbm_addr_q)], top->hbm_rdata);
                        }
                    }
                }
            } else if (hbm_wr_q) {
                if (pre_hbm_wv && top->hbm_wdata_ready) {
                    hbm_mem[hbm_slot(hbm_addr_q)] = pre_hbm_wd;
                    if (hbm_rem == 1) {
                        // Update inline-ECC tag on 1w_64B install/hit write
                        if (!hbm_is_tag_q && cur_active_mode == 0) {
                            uint32_t base_addr = hbm_addr_q - 1u;
                            uint32_t tidx = (base_addr >> 1) & (INLINE_TAG_SETS - 1u);
                            inline_tags[tidx].valid  = 1;
                            inline_tags[tidx].line64 = cur_line64;
                            inline_tags[tidx].dirty  = cur_req_wr ? 1 : 0;
                        }
                        hbm_act = false;
                        top->hbm_wdata_ready = 0;
                        top->hbm_cmd_ready = 1;
                    } else {
                        ++hbm_addr_q;
                        --hbm_rem;
                    }
                }
            } else {
                if (hbm_lat_rem > 0) {
                    --hbm_lat_rem;
                    if (hbm_lat_rem == 0) {
                        top->hbm_rdata_valid = 1;
                        write_vlwide8(hbm_mem[hbm_slot(hbm_addr_q)], top->hbm_rdata);
                    }
                } else if (top->hbm_rdata_valid && pre_hbm_rr) {
                    if (hbm_rem == 1) {
                        hbm_act = false;
                        top->hbm_rdata_valid = 0;
                        top->hbm_cmd_ready = 1;
                    } else {
                        ++hbm_addr_q;
                        --hbm_rem;
                        write_vlwide8(hbm_mem[hbm_slot(hbm_addr_q)], top->hbm_rdata);
                    }
                }
            }

            // --- Backing-Store (DDR5 / CXL 3.0) BFM (with cycle-accurate bk_lat_cyc!) ---
            if (!bk_act) {
                if (pre_bk_cmd_v && top->bk_cmd_ready) {
                    bk_act    = true;
                    bk_wr_q   = (pre_bk_cmd_wr != 0);
                    bk_addr_q = pre_bk_addr;
                    bk_rem    = (pre_bk_bursts == 0) ? 1u : uint32_t(pre_bk_bursts);
                    top->bk_cmd_ready = 0;
                    if (bk_wr_q) {
                        acc_bk_wr_bytes += bk_rem * 32u;
                        top->bk_wdata_ready = 1;
                    } else {
                        acc_bk_rd_bytes += bk_rem * 32u;
                        bk_lat_rem = (cur_bk_lat > 1) ? uint32_t(cur_bk_lat - 1) : 0u;
                        if (bk_lat_rem == 0) {
                            top->bk_rdata_valid = 1;
                            auto it = bk_mem.find(bk_addr_q);
                            Beat256 bv = (it != bk_mem.end()) ? it->second : make_host_beat(uint64_t(bk_addr_q) << 5, 0, 0);
                            write_vlwide8(bv, top->bk_rdata);
                        }
                    }
                }
            } else if (bk_wr_q) {
                if (pre_bk_wv && top->bk_wdata_ready) {
                    bk_mem[bk_addr_q] = pre_bk_wd;
                    ++bk_addr_q;
                    if (bk_rem == 1) {
                        bk_act = false;
                        top->bk_wdata_ready = 0;
                        top->bk_cmd_ready = 1;
                    } else {
                        --bk_rem;
                    }
                }
            } else {
                if (bk_lat_rem > 0) {
                    --bk_lat_rem;
                    if (bk_lat_rem == 0) {
                        top->bk_rdata_valid = 1;
                        auto it = bk_mem.find(bk_addr_q);
                        Beat256 bv = (it != bk_mem.end()) ? it->second : make_host_beat(uint64_t(bk_addr_q) << 5, 0, 0);
                        write_vlwide8(bv, top->bk_rdata);
                    }
                } else if (top->bk_rdata_valid && pre_bk_rr) {
                    if (bk_rem == 1) {
                        bk_act = false;
                        top->bk_rdata_valid = 0;
                        top->bk_cmd_ready = 1;
                    } else {
                        ++bk_addr_q;
                        --bk_rem;
                        auto it = bk_mem.find(bk_addr_q);
                        Beat256 bv = (it != bk_mem.end()) ? it->second : make_host_beat(uint64_t(bk_addr_q) << 5, 0, 0);
                        write_vlwide8(bv, top->bk_rdata);
                    }
                }
            }

            // --- Reversible BitPar Codec BFM (with cycle-accurate codec_dec_cyc!) ---
            top->codec_done = 0;
            if (c_st == 0) {
                if (pre_cod_cmd_v && top->codec_cmd_ready) {
                    c_st = 1;
                    c_enc_q = (pre_cod_enc != 0);
                    c_m4k_q = (pre_cod_m4k != 0);
                    c_in_rem = (pre_cod_in_b == 0) ? 1u : uint32_t(pre_cod_in_b);
                    c_idx = 0;
                    top->codec_cmd_ready = 0;
                    top->codec_in_ready = 1;
                }
            } else if (c_st == 1) {
                if (pre_cod_inv && top->codec_in_ready) {
                    if (c_idx < 128) c_buf[c_idx] = xor_codec_beat(pre_cod_ind);
                    ++c_idx;
                    if (c_in_rem == 1) {
                        top->codec_in_ready = 0;
                        c_idx = 0;
                        uint8_t enc_b = c_m4k_q ? uint8_t(std::min<int>(128, cur_comp_bursts_512b * 8)) : cur_comp_bursts_512b;
                        c_out_rem = c_enc_q ? uint32_t(std::max<uint8_t>(1, enc_b)) : (c_m4k_q ? 128u : 16u);
                        c_delay_rem = (!c_enc_q && codec_dec_cyc > 1) ? uint32_t(codec_dec_cyc - 1) : 0u;
                        if (c_delay_rem > 0) {
                            c_st = 2;
                        } else {
                            c_st = 3;
                            top->codec_out_valid = 1;
                            write_vlwide8(c_buf[0], top->codec_out_data);
                        }
                    } else {
                        --c_in_rem;
                    }
                }
            } else if (c_st == 2) {
                if (c_delay_rem <= 1) {
                    c_delay_rem = 0;
                    c_st = 3;
                    top->codec_out_valid = 1;
                    write_vlwide8(c_buf[0], top->codec_out_data);
                } else {
                    --c_delay_rem;
                }
            } else if (c_st == 3) {
                if (top->codec_out_valid && pre_cod_outr) {
                    if (c_out_rem == 1) {
                        c_st = 0;
                        top->codec_out_valid = 0;
                        top->codec_cmd_ready = 1;
                        top->codec_done = 1;
                        uint8_t out_b = c_enc_q ? (c_m4k_q ? uint8_t(std::min<int>(128, cur_comp_bursts_512b * 8)) : cur_comp_bursts_512b)
                                                : (c_m4k_q ? 128u : 16u);
                        top->codec_bypass_flag = (c_enc_q && !c_m4k_q && cur_comp_bursts_512b >= 14) ? 1 : 0;
                        top->codec_out_bursts = std::max<uint8_t>(1, out_b);
                    } else {
                        ++c_idx;
                        --c_out_rem;
                        write_vlwide8(c_buf[c_idx < 128 ? c_idx : 0], top->codec_out_data);
                    }
                }
            }
        }

        // Fall clock edge so combinational outputs settle cleanly
        top->clk = 0;
        top->eval();
    }
};

} // namespace

// =============================================================================
// Exported C ABI (exact match to DRAMCACHE_RTL_COSIM_ABI.h)
// =============================================================================

extern "C" {

void* dc_rtl_create(
    uint32_t pc_id,
    uint8_t  default_mode,
    uint16_t backing_bw_gbs,
    uint16_t backing_rtt_cyc,
    uint16_t codec_dec_cyc,
    uint32_t seed
) {
    auto* c = new DramCacheRtlCtx();
    c->pc_id           = pc_id;
    c->default_mode    = default_mode & 0x3u;
    c->backing_bw_gbs  = (backing_bw_gbs == 0) ? 256u : backing_bw_gbs;
    c->backing_rtt_cyc = (backing_rtt_cyc == 0) ? 1u : backing_rtt_cyc;
    c->codec_dec_cyc   = codec_dec_cyc;
    c->seed            = seed;
    dc_rtl_reset(c, c->default_mode, 0);
    return static_cast<void*>(c);
}

void dc_rtl_destroy(void* ctx) {
    if (!ctx) return;
    delete static_cast<DramCacheRtlCtx*>(ctx);
}

void dc_rtl_reset(void* ctx, uint8_t default_mode, uint8_t prefill_stale_flag) {
    if (!ctx) return;
    auto* c = static_cast<DramCacheRtlCtx*>(ctx);
    auto* t = c->top;
    c->default_mode = default_mode & 0x3u;
    c->prefill_stale_flag = prefill_stale_flag;
    c->sim_cyc = 0;
    c->lru_clock = 100;

    // Clear or stale-prefill backing arrays
    std::fill(c->hbm_mem.begin(), c->hbm_mem.end(), Beat256{});
    c->bk_mem.clear();
    c->q4_sets.clear();
    for (uint32_t i = 0; i < INLINE_TAG_SETS; ++i) {
        if (prefill_stale_flag) {
            c->inline_tags[i].valid  = 1;
            c->inline_tags[i].dirty  = (i & 1u) ? 1 : 0;
            c->inline_tags[i].line64 = 0xDEAD000000000000ULL | i;
        } else {
            c->inline_tags[i] = InlineTagEntry{};
        }
    }
    if (prefill_stale_flag) {
        // Prefill Q4 HBM hash vectors with stale valid entries (0x5EAD) so cold sets have pressure!
        uint32_t stale_word = (0x8000u | 0x5EADu) | ((0x8000u | 0x5EADu) << 16);
        Beat256 stale_hv;
        stale_hv.fill(stale_word);
        for (uint32_t set_idx = 0; set_idx < 2048u; ++set_idx) {
            uint32_t h_addr = CFG_BTT_BASE + (set_idx << 7); // BUG-11b/c: 128-burst stride per Q4 set!
            for (uint32_t b = 0; b < 4; ++b) {
                c->hbm_mem[hbm_slot(h_addr + b)] = stale_hv;
            }
        }
    }

    // Drive clean reset defaults on every input pin
    t->rst_n = 0;
    t->csr_we = 0; t->csr_idx = 0; t->csr_base = 0; t->csr_mask = 0;
    t->csr_mode = 2; t->csr_tier_b = 1; t->csr_valid = 0;
    t->cfg_passthrough_all = (c->default_mode == 3) ? 1 : 0;
    t->cfg_btt_base_burst = CFG_BTT_BASE;
    t->cfg_slab_base_id   = CFG_SLAB_BASE;

    t->cfg_dramcache_en = 1;
    t->csr_chunk_we = 0; t->csr_chunk_id = 0; t->csr_chunk_mode = c->default_mode; t->csr_chunk_pin = 0;
    t->cfg_roofline_win = 48; // Canonical 48-access window
    // Exact Q8 match to inv_mlp_q8 = 256/mlp at 1.2 GHz:
    //   HBM 640 GB/s -> 31; DDR5 256 GB/s -> 77; CXL 3.0 64 GB/s -> 255
    t->cfg_hbm_bw_inv_q8 = 31;
    uint32_t bk_inv = (c->backing_bw_gbs == 256) ? 77u
                    : (c->backing_bw_gbs <= 64)  ? 255u
                    : static_cast<uint32_t>((31.0 * 640.0) / double(c->backing_bw_gbs));
    t->cfg_bk_bw_inv_q8  = static_cast<uint8_t>(std::max<uint32_t>(1, std::min<uint32_t>(255, bk_inv)));
    t->cfg_dwell_thresh  = 0;  // Hardware default 32768
    t->cfg_drain_walk_max = 4;
    t->cfg_mbpf_age_thresh = 0; // Hardware default 131072
    t->host_inflight_rd_cnt = 12;

    t->compact_2to1_req = 0; t->compact_2to1_cls = 0;
    t->compact_src_slab = 0; t->compact_src_off = 0;
    t->compact_dst_slab = 0; t->compact_dst_off = 0;

    t->host_req_valid = 0; t->host_req_wr = 0; t->host_req_blk_addr = 0;
    t->host_req_user_ovr = 0; t->host_req_user_mode = 0; t->host_req_pt_bursts = 2;
    t->host_req_chunk_id = 0; t->host_req_subline = 0; t->host_req_ext_tag = 0;
    t->host_wdata_valid = 0; t->host_rdata_ready = 1;
    Beat256 zero_b{};
    write_vlwide8(zero_b, t->host_wdata);
    write_vlwide8(zero_b, t->hbm_rdata);
    write_vlwide8(zero_b, t->bk_rdata);
    write_vlwide8(zero_b, t->codec_out_data);

    t->hbm_cmd_ready = 1; t->hbm_wdata_ready = 0; t->hbm_rdata_valid = 0;
    t->hbm_inline_tag_hit = 0; t->hbm_inline_dirty = 0;
    t->bk_cmd_ready = 1; t->bk_wdata_ready = 0; t->bk_rdata_valid = 0;
    t->codec_cmd_ready = 1; t->codec_in_ready = 0; t->codec_out_valid = 0;
    t->codec_done = 0; t->codec_bypass_flag = 0; t->codec_out_bursts = 0;

    for (int i = 0; i < 6; ++i) c->step_cycle();
    t->rst_n = 1;
    for (int i = 0; i < 2; ++i) c->step_cycle();

    // If caller requested a non-default follower mode (e.g., 0=1w_64B, 2=GPU_4KB, 3=PT),
    // program follower chunks 2..17 via the real CSR port!
    if (c->default_mode != 1) {
        for (uint8_t ch = 2; ch < 18; ++ch) {
            dc_rtl_set_chunk_mode_csr(ctx, ch, c->default_mode, 0);
        }
    }
}

void dc_rtl_set_chunk_mode_csr(void* ctx, uint8_t chunk_id, uint8_t mode, uint8_t lock_static) {
    if (!ctx || chunk_id >= 18) return;
    auto* c = static_cast<DramCacheRtlCtx*>(ctx);
    auto* t = c->top;
    t->csr_chunk_we   = 1;
    t->csr_chunk_id   = chunk_id;
    t->csr_chunk_mode = mode & 0x3u;
    t->csr_chunk_pin  = lock_static & 0x1u;
    c->step_cycle();
    t->csr_chunk_we = 0;
    c->step_cycle();
}

void dc_rtl_set_ctrl_cfgs(void* ctx, uint8_t roofline_win, uint16_t dwell_thresh, uint8_t drain_walk_max) {
    if (!ctx) return;
    auto* c = static_cast<DramCacheRtlCtx*>(ctx);
    auto* t = c->top;
    if (roofline_win != 0) t->cfg_roofline_win   = roofline_win & 0x3Fu;
    if (dwell_thresh != 0) t->cfg_dwell_thresh   = dwell_thresh;
    if (drain_walk_max != 0) t->cfg_drain_walk_max = drain_walk_max;
    t->eval();
}

int dc_rtl_access_64b(
    void*              ctx,
    uint64_t           phys_addr,
    uint8_t            is_wr,
    uint8_t            is_zero,
    uint8_t            comp_bursts_512b,
    uint16_t           hbm_lat_cyc,
    uint16_t           bk_lat_cyc,
    uint16_t           mlp_live_q4,
    DcRtlAccessResult* out
) {
    if (!ctx || !out) return -1;
    std::memset(out, 0, sizeof(*out));
    auto* c = static_cast<DramCacheRtlCtx*>(ctx);
    auto* t = c->top;

    // Decode 64B-aligned physical address into RTL fields (4KB pages stay within 1 chunk!)
    const uint64_t line64   = phys_addr >> 6;
    const uint64_t blk512   = phys_addr >> 9;
    const uint64_t page4k   = phys_addr >> 12;
    const uint8_t  subline  = static_cast<uint8_t>(line64 & 0x7ULL);
    const uint32_t blk_addr = static_cast<uint32_t>(blk512 & 0x1FFFFFULL);
    const uint16_t ext_tag  = static_cast<uint16_t>((blk512 >> 21) & 0xFFFFULL);
    const uint8_t  chunk_id = static_cast<uint8_t>(((phys_addr >> 26) + (page4k & 0x3FFFULL)) % 18ULL);

    // Live MLP in Q4.4 -> integer [2..32]
    uint32_t mlp_int = (mlp_live_q4 == 0) ? 12u : static_cast<uint32_t>((mlp_live_q4 + 8u) >> 4);
    mlp_int = std::max<uint32_t>(2, std::min<uint32_t>(32, mlp_int));
    t->host_inflight_rd_cnt = static_cast<uint8_t>(mlp_int);

    // Read live chunk mode from real hardware stat_chunk_modes[35:0]
    uint8_t active_mode = static_cast<uint8_t>((t->stat_chunk_modes >> (chunk_id * 2)) & 0x3ULL);
    if (t->cfg_passthrough_all) active_mode = 3;

    c->cur_hbm_lat          = (hbm_lat_cyc == 0) ? 1u : hbm_lat_cyc;
    c->cur_bk_lat           = (bk_lat_cyc == 0) ? 1u : bk_lat_cyc;
    c->cur_comp_bursts_512b = std::max<uint8_t>(1, std::min<uint8_t>(16, comp_bursts_512b ? comp_bursts_512b : 6));
    c->cur_line64           = line64;
    c->cur_req_wr           = is_wr ? 1 : 0;
    c->cur_active_mode      = active_mode;
    c->last_lazy_slab       = 0;
    c->last_lazy_off        = 0;
    c->last_lazy_bursts     = 0;

    // Ensure target Q4 set (incl. h_addr+68u pressure+victim summary) is synced into HBM before probe!
    if (active_mode == 1) {
        uint32_t set_idx = ((uint32_t(chunk_id) & 0x7u) << 8) | ((blk_addr >> 3) & 0xFFu);
        c->get_or_init_q4_set(set_idx, c->cur_comp_bursts_512b);
    }

    // Reset per-access counters
    c->acc_hbm_rd_bursts     = 0;
    c->acc_hbm_wr_bursts     = 0;
    c->acc_tag_hbm_rd_bursts = 0;
    c->acc_bk_rd_bytes       = 0;
    c->acc_bk_wr_bytes       = 0;
    c->acc_codec_clk_en_cyc  = 0;

    uint16_t comp_before = t->stat_compactions_done;

    // Wait for controller ready (e.g., if background drain is finishing a step)
    uint32_t guard = 0;
    while (!t->host_req_ready && guard < 4096) {
        c->step_cycle();
        ++guard;
    }
    if (!t->host_req_ready) return -2;

    const uint64_t cyc_start = c->sim_cyc;

    // Present request
    t->host_req_valid     = 1;
    t->host_req_wr        = is_wr ? 1 : 0;
    t->host_req_blk_addr  = blk_addr;
    t->host_req_chunk_id  = chunk_id;
    t->host_req_subline   = subline;
    t->host_req_ext_tag   = ext_tag;
    t->host_req_user_ovr  = 0;
    t->host_req_user_mode = active_mode;
    t->host_req_pt_bursts = 2; // 64B = 2 x 32B bursts

    uint32_t wbeat_idx = 0;
    bool req_accepted = false;
    bool resp_seen = false;

    const uint32_t max_cyc = 4096u + uint32_t(c->cur_hbm_lat) * 24u + uint32_t(c->cur_bk_lat) * 8u + uint32_t(c->codec_dec_cyc) * 4u;
    for (uint32_t step = 0; step < max_cyc; ++step) {
        // Drive host write data whenever is_wr=1 and controller is accepting beats
        if (is_wr && req_accepted) {
            t->host_wdata_valid = 1;
            write_vlwide8(make_host_beat(phys_addr, wbeat_idx, is_zero), t->host_wdata);
        } else {
            t->host_wdata_valid = 0;
        }
        t->host_rdata_ready = 1;

        const bool will_accept_req  = (t->host_req_valid && t->host_req_ready);
        const bool will_accept_wdat = (t->host_wdata_valid && t->host_wdata_ready);

        c->step_cycle();

        if (will_accept_req) {
            req_accepted = true;
            t->host_req_valid = 0;
        }
        if (will_accept_wdat) {
            ++wbeat_idx;
        }

        if (t->host_resp_valid) {
            resp_seen = true;
            out->rtl_total_cyc     = static_cast<uint32_t>(c->sim_cyc - cyc_start);
            out->codec_clk_en_cyc  = c->acc_codec_clk_en_cyc;
            out->hbm_rd_bursts     = c->acc_hbm_rd_bursts;
            out->hbm_wr_bursts     = c->acc_hbm_wr_bursts;
            out->tag_hbm_rd_bursts = c->acc_tag_hbm_rd_bursts;
            out->bk_rd_bytes       = c->acc_bk_rd_bytes;
            out->bk_wr_bytes       = c->acc_bk_wr_bytes;
            out->psel_k            = t->stat_psel_k;
            out->psel_mode         = t->stat_psel_mode;
            out->dram_hit          = t->host_resp_dc_hit;
            out->hit_type          = t->host_resp_hit_type;
            out->mtc_hit           = t->host_resp_mtc_hit;
            out->dbc_hit           = t->host_resp_dbc_hit;
            out->mbpf_bypass       = t->host_resp_bk_bypass;
            out->lazy_comp_trig    = t->host_resp_lazy_comp;
            out->active_chunk_mode = t->host_resp_mode;
            out->target_mode       = t->stat_target_mode;
            out->chunk_draining    = static_cast<uint8_t>((t->stat_chunk_draining >> chunk_id) & 1u);
            out->compaction_ops    = static_cast<uint8_t>(t->stat_compactions_done - comp_before);
            break;
        }
    }

    t->host_req_valid = 0;
    t->host_wdata_valid = 0;

    if (!resp_seen) return -3;

    // Keep HBM Q4 tag array coherent with RTL promotion / lazy-comp / eviction
    if (out->active_chunk_mode == 1) {
        c->update_q4_set_after_access(
            chunk_id, blk_addr, ext_tag, is_wr, is_zero, c->cur_comp_bursts_512b,
            out->dram_hit != 0, out->mbpf_bypass != 0,
            out->lazy_comp_trig != 0, t->host_resp_incomp_evict != 0
        );
    }

    // One settle cycle so host_resp_valid clears cleanly
    c->step_cycle();
    return 0;
}

uint32_t dc_rtl_tick_idle(void* ctx, uint32_t idle_cycles, uint32_t* codec_clk_en_cyc_out) {
    if (!ctx) return 0;
    auto* c = static_cast<DramCacheRtlCtx*>(ctx);
    auto* t = c->top;
    t->host_req_valid = 0;
    t->host_wdata_valid = 0;
    c->acc_codec_clk_en_cyc = 0;
    for (uint32_t i = 0; i < idle_cycles; ++i) {
        c->step_cycle();
    }
    if (codec_clk_en_cyc_out) *codec_clk_en_cyc_out = c->acc_codec_clk_en_cyc;
    return idle_cycles;
}

int dc_rtl_trace_start(void* ctx, const char* trace_out_path, uint32_t max_cycles) {
    if (!ctx || !trace_out_path || max_cycles == 0) return -1;
    auto* c = static_cast<DramCacheRtlCtx*>(ctx);
    c->stop_trace();
    c->trace_base_path = trace_out_path;
    c->trace_stim_f.open(c->trace_base_path + "_stimulus.hex");
    c->trace_gold_f.open(c->trace_base_path + "_golden.hex");
    if (!c->trace_stim_f.is_open() || !c->trace_gold_f.is_open()) {
        c->stop_trace();
        return -2;
    }
    c->trace_max_cyc  = max_cycles;
    c->trace_recorded = 0;
    c->trace_active   = true;
    return 0;
}

int dc_rtl_trace_stop(void* ctx) {
    if (!ctx) return -1;
    auto* c = static_cast<DramCacheRtlCtx*>(ctx);
    c->stop_trace();
    return 0;
}

} // extern "C"
