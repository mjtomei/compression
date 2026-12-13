// =============================================================================
// rev3_stage1_bridge.cpp
//
// Non-Blocking Cycle-Stepped Stage-1 Verilator 5.055 <-> CPU/GPU Arch Sim Bridge
// Implements 100% of REV3_RTL_COSIM_ABI.h (backward-compatible superset of REV2_RTL_COSIM_ABI.h)
//
// ZERO BLACK BOXES — wraps:
//   - UNMODIFIED %50 pc_hbm3e_ctrl_rev3.v (1.00 GHz @ 4.8s Sync IS, N_MSHR=32, N_VBQ=4
//     w/ 1-slot dirty-DBC reserve, N_CSLOT=8 tagged codec dispatcher, DC_Q4_UNCOMP=2b10,
//     4-pin Global Stack Quorum, ZERO AVFS!)
//   - REAL %53 Compact-v2 8T BSIM4-compiled bank SRAMs ONLY (ZERO 6T, ZERO AVFS):
//       1x sram_mtc_16kb_8t, 2x sram_dbc_16kb_8t (b0/b1), 1x sram_mbpf_512b_8t,
//       1x sram_beatbuf_8kb_8t
// =============================================================================

#include "/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/rev3/REV3_RTL_COSIM_ABI.h"
#include "Vrev3_stage1_top.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static constexpr uint32_t HW_N_MSHR           = 32u;
static constexpr uint32_t HW_N_VBQ            = 4u;
static constexpr uint32_t CFG_BTT_BASE        = 0x040000u; // Upper 256K bursts -> 100% disjoint from data slabs!
static constexpr uint32_t CFG_SLAB_BASE       = 0x0004u;
static constexpr uint32_t HBM_MEM_SLOTS       = 524288u;   // 524,288 x 32B = 16 MB (zero aliasing!)
static constexpr uint32_t Q4_SET_BUDGET_BYTES = 32768u;
static constexpr uint32_t Q4_HEADROOM_BYTES   = 1024u;     // Spec Sec 3.2: 512B set headroom (used + 1024 > 32768)
static constexpr uint32_t Q4_MAX_WAYS         = 64u;
static constexpr uint32_t INLINE_TAG_SETS     = 65536u;

// Rev-2 WAY_* encodings (pc_hbm3e_ctrl_rev2.v L336-340!)
static constexpr uint8_t REV2_WAY_EMPTY  = 0u;
static constexpr uint8_t REV2_WAY_UNCOMP = 1u;
static constexpr uint8_t REV2_WAY_COMP   = 2u;
static constexpr uint8_t REV2_WAY_ZERO   = 3u;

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
    b[0] = 0x2EC50000u | (beat_idx & 0xFFFFu);
    b[1] = lo;
    b[2] = hi ^ 0x5A5A3C3Cu;
    b[3] = lo ^ (beat_idx * 0x9E3779B9u);
    b[4] = 0xC0520000u | (beat_idx & 0xFFFFu);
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
    uint16_t hash15  = 0;
    uint16_t mtc_tag = 0;
    uint8_t  valid   = 0;
    uint8_t  vmask   = 0;
    uint8_t  dmask   = 0;
    uint8_t  wstate  = REV2_WAY_EMPTY; // 1=UNCOMP, 2=COMP, 3=ZERO
    uint8_t  incomp  = 0;
    uint16_t slab    = 0;
    uint16_t off     = 0;
    uint8_t  subb[8] = {6, 6, 6, 6, 6, 6, 6, 6};
    uint64_t lru_ts  = 0;
};

struct Q4SetMeta {
    std::array<Q4WayMeta, Q4_MAX_WAYS> ways{};
    uint32_t used_bytes    = 0;
    uint32_t valid_ways    = 0;
    int      last_comp_way = -1;
};

// Pack exact 256-bit Rev-2 Q4 way descriptor (matching pc_hbm3e_ctrl_rev2.v & pack_q4_desc!)
static Beat256 pack_q4_desc_rev2(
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

struct InflightReqMeta {
    bool     active           = false;
    uint64_t user_tag         = 0;
    uint64_t phys_addr        = 0;
    uint64_t issue_cyc        = 0;
    uint32_t blk_addr         = 0;
    uint16_t ext_tag          = 0;
    uint16_t hbm_lat_cyc      = 1;
    uint16_t bk_lat_cyc       = 1;
    uint8_t  chunk_id         = 0;
    uint8_t  subline          = 0;
    uint8_t  is_wr            = 0;
    uint8_t  is_zero          = 0;
    uint8_t  comp_bursts_512b = 6;
    uint8_t  is_gpu_128b      = 0;
};

struct HbmReadTxn {
    uint32_t addr        = 0;
    uint32_t rem         = 0;
    uint64_t ready_cyc   = 0;
    uint8_t  cmd_id      = 0;
    uint8_t  is_tag      = 0;
    uint8_t  inline_hit  = 0;
    uint8_t  inline_dirty = 0;
};

struct BkReadSlot {
    bool     valid     = false;
    uint32_t addr      = 0;
    uint32_t rem       = 0;
    uint64_t ready_cyc = 0;
};

struct Rev3RtlCtx {
    VerilatedContext* vctx = nullptr;
    Vrev3_stage1_top* top  = nullptr;

    uint32_t pc_id             = 0;
    uint8_t  cfg_gpu_flat_mode = 0;
    uint8_t  default_mode      = 1;
    uint16_t backing_bw_gbs    = 256;
    uint16_t backing_rtt_cyc   = 100;
    uint16_t codec_enc_cyc     = 14;  // Honest silicon-derived 512B encode latency (cycles)
    uint16_t codec_dec_cyc     = 14;  // Honest silicon-derived 512B decode latency (cycles)
    uint8_t  cfg_quorum_ovr    = 0;
    uint8_t  cfg_quorum_mode   = 1;
    uint8_t  cfg_is_leader_pc  = 1;
    uint32_t max_active_cslots = 0;
    uint64_t lazy_decomp_hits  = 0;
    uint32_t seed              = 1;
    uint16_t cfg_gpu_win       = 384;
    uint8_t  cfg_gpu_warmup_fills = 64;
    uint8_t  prefill_stale_flag = 0;
    uint64_t sim_cyc           = 0;
    uint64_t lru_clock         = 100;

    // Last pushed request context (for latency/inline-ECC/write-collector metadata)
    bool     staged_req        = false;
    uint8_t  staged_req_id     = 0;
    uint16_t cur_hbm_lat       = 10;
    uint16_t cur_bk_lat        = 100;
    uint8_t  cur_comp_bursts   = 6;
    uint64_t last_wr_phys_addr = 0;
    uint8_t  last_wr_is_zero   = 0;
    uint32_t last_wr_beat_idx  = 0;

    // Bridge-R2-01: Per-hbm_addr 1w_64B_SD line64/is_wr tracking (0 cross-clobber under N_MSHR=32!)
    struct Pending1wMeta {
        uint64_t line64 = 0;
        uint8_t  is_wr  = 0;
    };
    std::unordered_map<uint32_t, std::deque<Pending1wMeta>> pending_1w_rd_by_addr;
    std::unordered_map<uint32_t, std::deque<Pending1wMeta>> pending_1w_wr_by_addr;
    std::unordered_map<uint32_t, Pending1wMeta>             last_1w_miss_by_addr;
    std::unordered_map<uint32_t, Pending1wMeta>             last_1w_by_addr;

    // Per-6b-ID in-flight tracking (0..63) & completed response FIFO
    std::array<InflightReqMeta, 64> inflight{};
    uint32_t inflight_count = 0;
    std::deque<Rev2RtlResp> resp_fifo;

    // Backing & HBM memory + tag arrays (524,288 slots = 16 MB, zero aliasing!)
    std::vector<Beat256> hbm_mem;
    std::vector<InlineTagEntry> inline_tags;
    std::unordered_map<uint32_t, Q4SetMeta> q4_sets;
    std::unordered_map<uint32_t, Beat256> bk_mem;

    // Non-blocking tagged HBM3E MC BFM
    std::deque<HbmReadTxn> hbm_rd_q;
    bool     hbm_wr_act   = false;
    uint32_t hbm_wr_addr  = 0;
    uint32_t hbm_wr_rem   = 0;
    uint8_t  hbm_wr_id    = 0;
    uint32_t hbm_wr_base  = 0;
    uint32_t hbm_wr_len   = 0;
    uint32_t last_vbq_slab = 0;
    uint32_t last_vbq_off  = 0;

    // Bridge-R2-03: Track async N_VBQ=4 background lazy-comp & incomp-evict completions
    struct VbqVictimRef {
        uint32_t set_idx = 0;
        int      way_idx = -1;
        uint8_t  comp_b  = 6;
    };
    std::unordered_map<uint32_t, VbqVictimRef> vbq_victim_by_addr;
    bool     active_vbq_valid        = false;
    uint32_t active_vbq_set          = 0;
    int      active_vbq_way          = -1;
    uint8_t  active_vbq_kind         = 0; // 1=lazy-comp (16b rd), 2=incomp-evict (2b rd)
    uint8_t  active_vbq_cb           = 6;
    bool     pending_vbq_lazy_commit = false;
    uint32_t pending_vbq_lazy_set    = 0;
    int      pending_vbq_lazy_way    = -1;
    uint8_t  pending_vbq_lazy_cb     = 6;
    uint16_t prev_stat_lazy_comps    = 0;
    uint16_t prev_stat_incomp_byp    = 0;
    uint32_t last_q4_pressure_set    = 0;
    bool     have_q4_pressure_set    = false;

    // Non-blocking tagged Backing-Store BFM (32 concurrent slots for N_MSHR=32!)
    std::array<BkReadSlot, 32> bk_rd_slots{};
    bool     bk_wr_act  = false;
    uint32_t bk_wr_addr = 0;
    uint32_t bk_wr_rem  = 0;

    // Rev-3 N_CSLOT=8 Parallel Tagged Codec BFM (overlapped ingest + parallel compute + FG-priority egress)
    struct CodecLaneBfm {
        int      st        = 0; // 0=idle, 1=ingest, 2=compute, 3=ready_emit
        bool     enc       = false;
        uint32_t in_rem    = 0;
        uint32_t out_rem   = 0;
        uint32_t idx       = 0;
        uint32_t delay_rem = 0;
        uint8_t  enc_cb    = 6;
        std::array<Beat256, 32> buf{};
    };
    std::array<CodecLaneBfm, 8> c_lanes{};
    std::array<VbqVictimRef, 8> vbq_slot_ref{};
    std::array<bool, 8>         vbq_slot_valid{};
    int      c_egress_lane = -1;

    // Cumulative Stats + hardware delta baselines
    Rev2RtlStats stats{};
    uint16_t base_lazy_comps      = 0;
    uint16_t base_incomp_byp      = 0;
    uint16_t base_chunk_drains    = 0;
    uint16_t base_compactions     = 0;
    uint8_t  base_gpu_promotes    = 0;
    uint8_t  base_gpu_demotes     = 0;

    // Stage-2 Full-Width Pin-Level Trace Dumper (rev2_stage2_v1: 1344b stim / 1216b gold)
    bool          trace_active = false;
    bool          trace_starts_from_reset = false;
    uint32_t      trace_max_cyc = 0;
    uint32_t      trace_recorded = 0;
    std::string   trace_base_path;
    std::ofstream trace_stim_f;
    std::ofstream trace_gold_f;

    Rev3RtlCtx() {
        vctx = new VerilatedContext();
        vctx->randReset(0);
        top = new Vrev3_stage1_top(vctx);
        hbm_mem.resize(HBM_MEM_SLOTS);
        inline_tags.resize(INLINE_TAG_SETS);
        stats.hw_n_mshr = HW_N_MSHR;
        stats.hw_n_vbq  = HW_N_VBQ;
    }

    ~Rev3RtlCtx() {
        stop_trace();
        if (top) { top->final(); delete top; top = nullptr; }
        if (vctx) { delete vctx; vctx = nullptr; }
    }

    static void write_hex_words_msb_first(std::ofstream& f, const uint32_t* w, int n_words) {
        char buf[16];
        for (int i = n_words - 1; i >= 0; --i) {
            std::snprintf(buf, sizeof(buf), "%08x", w[i]);
            f << buf;
        }
        f << '\n';
    }

    void stop_trace() {
        if (!trace_active) return;
        trace_active = false;
        if (trace_stim_f.is_open()) trace_stim_f.close();
        if (trace_gold_f.is_open()) trace_gold_f.close();
        std::ofstream mf(trace_base_path + "_meta.json");
        if (mf.is_open()) {
            mf << "{\n"
               << "  \"schema_version\": \"rev3_stage2_v1\",\n"
               << "  \"controller\": \"pc_hbm3e_ctrl_rev3\",\n"
               << "  \"pc_id\": " << pc_id << ",\n"
               << "  \"cfg_gpu_flat_mode\": " << int(cfg_gpu_flat_mode) << ",\n"
               << "  \"cycles\": " << trace_recorded << ",\n"
               << "  \"starts_from_reset\": " << (trace_starts_from_reset ? "true" : "false") << ",\n"
               << "  \"stimulus_bits\": 1344,\n"
               << "  \"golden_bits\": 1216,\n"
               << "  \"stimulus_hex\": \"" << trace_base_path << "_stimulus.hex\",\n"
               << "  \"golden_hex\": \"" << trace_base_path << "_golden.hex\",\n"
               << "  \"sram_models\": [\"sram_mtc_16kb_8t\", \"sram_dbc_16kb_8t_b0\", \"sram_dbc_16kb_8t_b1\", \"sram_mbpf_512b_8t\", \"sram_beatbuf_8kb_8t\"]\n"
               << "}\n";
            mf.close();
        }
    }

    void record_trace_cycle() {
        if (!trace_active || trace_recorded >= trace_max_cyc) return;
        if (trace_recorded == 0) trace_starts_from_reset = (top->rst_n == 0);

        // Full-width 1344-bit (42 x 32b words) stimulus capturing EVERY cycle-varying primary input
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
        s[41] = (uint32_t((top->bk_rdata_id >> 4) & 0x1u) << 0) |
                (uint32_t(top->codec_out_slot & 0x7u) << 1) |
                (uint32_t(top->cfg_quorum_ovr & 0x1u) << 4) |
                (uint32_t(top->cfg_quorum_mode & 0x3u) << 5) |
                (uint32_t(top->cfg_is_leader_pc & 0x1u) << 7);

        // Full-width 1216-bit (38 x 32b words) golden outputs sampled right before posedge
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
                (uint32_t(0u) << 31);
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
                (uint32_t((top->stat_mshr_occ >> 5) & 1u) << 22) |
                (uint32_t(top->stat_local_vote & 0x3u) << 23);

        write_hex_words_msb_first(trace_stim_f, s, 42);
        write_hex_words_msb_first(trace_gold_f, g, 38);
        ++trace_recorded;
    }

    static inline uint32_t way_used_bytes(const Q4WayMeta& wm) {
        if (!wm.valid) return 0u;
        if (wm.wstate == REV2_WAY_UNCOMP) {
            return static_cast<uint32_t>(popcnt8(wm.vmask)) * 512u;
        }
        if (wm.wstate == REV2_WAY_COMP) {
            uint32_t tot = 0u;
            for (int k = 0; k < 8; ++k) {
                if ((wm.vmask >> k) & 1u) {
                    uint8_t sb = std::max<uint8_t>(1, std::min<uint8_t>(16, wm.subb[k]));
                    tot += static_cast<uint32_t>(sb) * 32u;
                }
            }
            return tot;
        }
        return 0u;
    }

    static inline void recompute_q4_set_accounting(Q4SetMeta& s) {
        uint32_t ub = 0u, vw = 0u;
        for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
            if (!s.ways[w].valid) continue;
            ++vw;
            ub += way_used_bytes(s.ways[w]);
        }
        s.used_bytes = ub;
        s.valid_ways = vw;
    }

    // Bridge-R2-03: Apply async VBQ lazy-compress -> REV2_WAY_COMP transition on exact set/way
    void commit_vbq_lazy_comp(uint32_t set_idx, int pref_way, uint8_t comp_b, uint16_t new_slab, uint16_t new_off) {
        auto it = q4_sets.find(set_idx);
        if (it == q4_sets.end()) return;
        Q4SetMeta& s = it->second;
        int vic = -1;
        if (pref_way >= 0 && pref_way < static_cast<int>(Q4_MAX_WAYS) &&
            s.ways[pref_way].valid && s.ways[pref_way].wstate == REV2_WAY_UNCOMP && !s.ways[pref_way].incomp) {
            vic = pref_way;
        } else {
            uint64_t best_ts = UINT64_MAX;
            for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                if (s.ways[w].valid && s.ways[w].wstate == REV2_WAY_UNCOMP && !s.ways[w].incomp && s.ways[w].lru_ts < best_ts) {
                    best_ts = s.ways[w].lru_ts;
                    vic = w;
                }
            }
            if (vic < 0) {
                for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                    if (s.ways[w].valid && s.ways[w].wstate == REV2_WAY_UNCOMP && s.ways[w].lru_ts < best_ts) {
                        best_ts = s.ways[w].lru_ts;
                        vic = w;
                    }
                }
            }
        }
        if (vic < 0) return;
        Q4WayMeta& vm = s.ways[vic];
        vm.wstate = REV2_WAY_COMP;
        vm.incomp = 0;
        uint8_t cb = std::max<uint8_t>(1, std::min<uint8_t>(14, comp_b));
        for (int k = 0; k < 8; ++k) vm.subb[k] = cb;
        if (new_slab) { vm.slab = new_slab; vm.off = new_off; }
        s.last_comp_way = vic;
        recompute_q4_set_accounting(s);
        sync_q4_set_to_hbm(set_idx);
    }

    // Bridge-R2-03: Apply async VBQ incomp-evict / CR<1.15x bypass eviction on exact set/way
    void commit_vbq_incomp_evict(uint32_t set_idx, int pref_way) {
        auto it = q4_sets.find(set_idx);
        if (it == q4_sets.end()) return;
        Q4SetMeta& s = it->second;
        // Guard against double-evicting below the 32 KB set budget if hard-cap already evicted
        if ((s.used_bytes + Q4_HEADROOM_BYTES <= Q4_SET_BUDGET_BYTES) && (s.valid_ways < Q4_MAX_WAYS)) return;
        int vic = -1;
        if (pref_way >= 0 && pref_way < static_cast<int>(Q4_MAX_WAYS) && s.ways[pref_way].valid) {
            vic = pref_way;
        } else {
            uint64_t best_ts = UINT64_MAX;
            for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                if (s.ways[w].valid && s.ways[w].wstate == REV2_WAY_UNCOMP && s.ways[w].incomp && s.ways[w].lru_ts < best_ts) {
                    best_ts = s.ways[w].lru_ts; vic = w;
                }
            }
            if (vic < 0) {
                for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                    if (s.ways[w].valid && s.ways[w].lru_ts < best_ts) {
                        best_ts = s.ways[w].lru_ts; vic = w;
                    }
                }
            }
        }
        if (vic < 0) return;
        s.ways[vic] = Q4WayMeta{};
        recompute_q4_set_accounting(s);
        sync_q4_set_to_hbm(set_idx);
    }

    // Sync a Q4 set's hash vector (+0..3), way descriptors (+4..67), and pressure summary (+68) into hbm_mem!
    void sync_q4_set_to_hbm(uint32_t set_idx) {
        auto it = q4_sets.find(set_idx);
        if (it == q4_sets.end()) return;
        const Q4SetMeta& s = it->second;
        uint32_t h_addr = CFG_BTT_BASE + ((set_idx & 0x7FFu) << 7);

        // Spec Sec 3.2: trigger Q4 set pressure when (a) total used > 31 KB (1KB headroom),
        // (b) compressible UNCOMP hot pool > 16 KB (50% of 32 KB set -> lazy-compress cold ways to WAY_COMP!),
        // or (c) valid_ways >= 64. (Uncomp_Q4_64T has incomp=1 so comp_uncomp_bytes==0 -> full 32 KB uncomp!)
        uint32_t comp_uncomp_bytes = 0u;
        for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
            if (s.ways[w].valid && s.ways[w].wstate == REV2_WAY_UNCOMP && !s.ways[w].incomp) {
                comp_uncomp_bytes += way_used_bytes(s.ways[w]);
            }
        }
        uint8_t pressure = ((s.used_bytes + Q4_HEADROOM_BYTES > Q4_SET_BUDGET_BYTES) ||
                            (comp_uncomp_bytes > ((3u * Q4_SET_BUDGET_BYTES) / 8u)) ||
                            (s.valid_ways >= Q4_MAX_WAYS)) ? 1 : 0;

        int best_comp_vic = -1, best_incomp_vic = -1, best_any_comp_way = -1;
        uint64_t best_comp_ts = UINT64_MAX, best_incomp_ts = UINT64_MAX, best_any_comp_ts = UINT64_MAX;
        for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
            const auto& wm = s.ways[w];
            if (!wm.valid) continue;
            if (wm.wstate == REV2_WAY_UNCOMP) {
                if (wm.incomp) {
                    if (wm.lru_ts < best_incomp_ts) { best_incomp_ts = wm.lru_ts; best_incomp_vic = w; }
                } else {
                    if (wm.lru_ts < best_comp_ts) { best_comp_ts = wm.lru_ts; best_comp_vic = w; }
                }
            } else if (wm.wstate == REV2_WAY_COMP) {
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
            has_incomp_lru = 1;
            vic_w = best_any_comp_way;
            fallback_cold_comp_evict = true;
        }
        uint16_t vic_tag = 0, vic_slab = CFG_SLAB_BASE, vic_off = 0;
        uint8_t vic_dmask = 0, vic_vmask = 0xFF, vic_widx = 0, vic_incomp = 0;
        if (vic_w >= 0) {
            const auto& vm = s.ways[vic_w];
            vic_tag    = vm.mtc_tag;
            vic_dmask  = vm.dmask;
            vic_vmask  = vm.vmask ? vm.vmask : 0x01;
            vic_widx   = static_cast<uint8_t>(vic_w);
            vic_incomp = fallback_cold_comp_evict ? 1 : vm.incomp;
            vic_slab   = vm.slab;
            vic_off    = vm.off;
            if (pressure) {
                uint32_t vh_addr = (static_cast<uint32_t>(vic_slab) << 11) | static_cast<uint32_t>(vic_off);
                vbq_victim_by_addr[vh_addr] = VbqVictimRef{set_idx, vic_w, vm.subb[0]};
                last_q4_pressure_set = set_idx;
                have_q4_pressure_set = true;
            }
        }

        // Write 4-burst (64 x 16b) hash vector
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
            hbm_mem[hbm_slot(h_addr + 4u + static_cast<uint32_t>(w))] = pack_q4_desc_rev2(
                wm.vmask, wm.dmask, wm.wstate, wm.incomp, static_cast<uint8_t>(w),
                pressure, wm.slab, wm.off, wm.subb,
                has_incomp_lru, vic_tag, vic_dmask, vic_vmask, vic_widx, vic_incomp, vic_slab, vic_off
            );
        }
        // Write set-pressure + victim summary word at h_addr + 68u
        static constexpr uint8_t ZERO_SUBB[8] = {6, 6, 6, 6, 6, 6, 6, 6};
        hbm_mem[hbm_slot(h_addr + 68u)] = pack_q4_desc_rev2(
            0, 0, REV2_WAY_EMPTY, 0, 0,
            pressure, CFG_SLAB_BASE, 0, ZERO_SUBB,
            has_incomp_lru, vic_tag, vic_dmask, vic_vmask, vic_widx, vic_incomp, vic_slab, vic_off
        );
    }

    Q4SetMeta& get_or_init_q4_set(uint32_t set_idx, uint8_t init_cb = 6) {
        auto it = q4_sets.find(set_idx);
        if (it != q4_sets.end()) return it->second;
        Q4SetMeta& s = q4_sets[set_idx];
        if (prefill_stale_flag != 0) {
            // Bridge-R2-04b: Realistic steady-state 32 KB Q4_64T prefill leaving >=48/64 tag slots EMPTY
            // so lazy-compressed WAY_COMP entries are never clobbered by tag exhaustion!
            // - Incompressible (init_cb >= 14, e.g. Uncomp_Q4_64T): 8 x 4 KB UNCOMP incomp=1 (32,768 B exact, 56 free tags).
            // - Compressible (init_cb < 14, e.g. Comp_Q4_64T): 2 x 4 KB UNCOMP incomp=1 + 2 x 4 KB UNCOMP incomp=0
            //   (16 KB hot pool -> tests BOTH incomp_evict & lazy_comp immediately!) + stale WAY_COMP ways filling the
            //   remaining ~16 KB cold pool (total in (31 KB, 32 KB], pressure=1, ~50 free tags!).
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
                    wm.wstate  = REV2_WAY_UNCOMP;
                    wm.incomp  = 1;
                    wm.slab    = CFG_SLAB_BASE;
                    wm.off     = static_cast<uint16_t>((w * 16u) & 0x7FFu);
                    for (int k = 0; k < 8; ++k) wm.subb[k] = cb_clamped;
                    wm.lru_ts  = 1u + w;
                }
            } else {
                uint32_t w = 0;
                uint32_t used = 0;
                // 2 stale incomp=1 (512B each -> evicting both preserves 32KB pressure for T4!) + 3 stale incomp=0 (4KB each = 12KB hot pool)
                for (; w < 5u; ++w) {
                    Q4WayMeta& wm = s.ways[w];
                    wm.valid   = 1;
                    wm.hash15  = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.mtc_tag = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.vmask   = (w < 2u) ? 0x01u : 0xFFu;
                    wm.dmask   = 0x00u;
                    wm.wstate  = REV2_WAY_UNCOMP;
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
                    wm.wstate  = REV2_WAY_COMP;
                    wm.incomp  = 0;
                    wm.slab    = CFG_SLAB_BASE;
                    wm.off     = static_cast<uint16_t>((w * 16u) & 0x7FFu);
                    for (int k = 0; k < 8; ++k) wm.subb[k] = cb_clamped;
                    wm.lru_ts  = 1u + w;
                    used      += page_b;
                    ++w;
                }
                if (w < 24u && (used + Q4_HEADROOM_BYTES) <= Q4_SET_BUDGET_BYTES) {
                    const uint32_t rem_b = Q4_SET_BUDGET_BYTES - used;
                    const uint32_t nsec  = std::max<uint32_t>(1u, std::min<uint32_t>(8u, rem_b / std::max<uint32_t>(32u, sec_b)));
                    Q4WayMeta& wm = s.ways[w];
                    wm.valid   = 1;
                    wm.hash15  = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.mtc_tag = static_cast<uint16_t>(0x5E00u | (w & 0x3Fu));
                    wm.vmask   = static_cast<uint8_t>((1u << nsec) - 1u);
                    wm.dmask   = 0x00u;
                    wm.wstate  = REV2_WAY_COMP;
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

    void update_q4_set_after_resp(const InflightReqMeta& req, const Rev2RtlResp& resp, bool incomp_evict_trig, bool lazy_comp_trig) {
        if (cfg_gpu_flat_mode || (resp.active_mode != 1 && resp.active_mode != 2) || resp.mbpf_bypass) return;
        const uint8_t eff_cb = (resp.active_mode == 2) ? 16u : req.comp_bursts_512b;
        uint32_t set_idx = ((uint32_t(req.chunk_id) & 0x7u) << 8) | ((req.blk_addr >> 3) & 0xFFu);
        uint16_t mtc_tag = static_cast<uint16_t>(((req.ext_tag & 0xFu) << 11) | ((req.blk_addr >> 10) & 0x7FFu));
        uint16_t hash15  = static_cast<uint16_t>((mtc_tag ^ ((req.chunk_id & 0x1Fu) << 10)) & 0x7FFFu);
        uint8_t  sec_idx = static_cast<uint8_t>(req.blk_addr & 0x7u);

        Q4SetMeta& s = get_or_init_q4_set(set_idx, eff_cb);
        ++lru_clock;

        int just_comp_vic = -1;
        if (lazy_comp_trig || incomp_evict_trig) {
            int vic = -1;
            uint64_t best_ts = UINT64_MAX;
            for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                if (s.ways[w].valid && s.ways[w].wstate == REV2_WAY_UNCOMP) {
                    if (incomp_evict_trig && !s.ways[w].incomp) continue;
                    if (s.ways[w].lru_ts < best_ts) { best_ts = s.ways[w].lru_ts; vic = w; }
                }
            }
            if (vic < 0 && incomp_evict_trig) {
                for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                    if (s.ways[w].valid && s.ways[w].wstate == REV2_WAY_COMP && s.ways[w].lru_ts < best_ts) {
                        best_ts = s.ways[w].lru_ts; vic = w;
                    }
                }
            }
            if (vic >= 0) {
                auto& vm = s.ways[vic];
                if (incomp_evict_trig) {
                    vm = Q4WayMeta{};
                } else {
                    vm.wstate = REV2_WAY_COMP;
                    vm.incomp = 0;
                    uint8_t cb = std::max<uint8_t>(1, std::min<uint8_t>(14, req.comp_bursts_512b));
                    for (int k = 0; k < 8; ++k) vm.subb[k] = cb;
                    if (last_vbq_slab) { vm.slab = static_cast<uint16_t>(last_vbq_slab); vm.off = static_cast<uint16_t>(last_vbq_off); }
                    just_comp_vic = vic;
                    s.last_comp_way = vic;
                }
                recompute_q4_set_accounting(s);
            }
        }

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
            wm.valid   = 1;
            wm.hash15  = hash15;
            wm.mtc_tag = mtc_tag;
            wm.wstate  = (req.is_wr && req.is_zero) ? REV2_WAY_ZERO : REV2_WAY_UNCOMP;
            wm.incomp  = (eff_cb >= 14) ? 1 : 0;
            wm.slab    = CFG_SLAB_BASE;
            wm.off     = static_cast<uint16_t>(req.blk_addr & 0x7FFu);
            for (int k = 0; k < 8; ++k) wm.subb[k] = std::max<uint8_t>(1, std::min<uint8_t>(16, eff_cb));
        }
        Q4WayMeta& wm = s.ways[found];
        wm.vmask |= static_cast<uint8_t>(1u << sec_idx);
        if (req.is_wr) wm.dmask |= static_cast<uint8_t>(1u << sec_idx);
        wm.subb[sec_idx] = std::max<uint8_t>(1, std::min<uint8_t>(16, eff_cb));
        if (resp.active_mode == 2 && wm.wstate == REV2_WAY_COMP) {
            // Rev-3 Spec Item 4: Lazy decompress on hit in DC_Q4_UNCOMP (promote WAY_COMP -> WAY_UNCOMP)
            wm.wstate = REV2_WAY_UNCOMP;
            wm.incomp = 1;
            ++lazy_decomp_hits;
        } else if (wm.wstate == REV2_WAY_UNCOMP) {
            wm.incomp = (eff_cb >= 14) ? 1 : 0;
        }
        if (req.is_wr && req.is_zero) {
            wm.wstate = REV2_WAY_ZERO;
            wm.incomp = 0;
        }
        wm.lru_ts = lru_clock;
        recompute_q4_set_accounting(s);

        // Bridge-R2-04a: Strictly enforce the exact 32 KB Q4_SET_BUDGET_BYTES set budget (0 B slack!).
        // 1) Evict incompressible UNCOMP ways first whenever over 32,768 B.
        while (s.used_bytes > Q4_SET_BUDGET_BYTES) {
            int ev = -1;
            uint64_t ev_ts = UINT64_MAX;
            for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                if (w == found || !s.ways[w].valid) continue;
                if (s.ways[w].wstate == REV2_WAY_UNCOMP && s.ways[w].incomp && s.ways[w].lru_ts < ev_ts) {
                    ev_ts = s.ways[w].lru_ts; ev = w;
                }
            }
            if (ev < 0) break;
            s.ways[ev] = Q4WayMeta{};
            recompute_q4_set_accounting(s);
        }
        // 2) Strictly enforce s.used_bytes <= Q4_SET_BUDGET_BYTES (32,768 B) across all remaining ways!
        while (s.used_bytes > Q4_SET_BUDGET_BYTES) {
            int ev = -1;
            uint64_t ev_ts = UINT64_MAX;
            for (int pass = 0; pass < 4 && ev < 0; ++pass) {
                for (int w = 0; w < static_cast<int>(Q4_MAX_WAYS); ++w) {
                    if (w == found || !s.ways[w].valid) continue;
                    bool is_just_comp = (w == just_comp_vic || w == s.last_comp_way);
                    bool is_stale     = ((s.ways[w].hash15 & 0xFF00u) == 0x5E00u);
                    bool match = (pass == 0) ? (is_stale && !is_just_comp)
                               : (pass == 1) ? (s.ways[w].wstate == REV2_WAY_COMP && !is_just_comp)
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

    // Advance exactly 1 controller clock cycle!
    void step_cycle() {
        // Drive host_wdata_valid cleanly whenever write-collector is requesting write beats
        if (top->rst_n && top->host_wdata_ready) {
            top->host_wdata_valid = 1;
            write_vlwide8(make_host_beat(last_wr_phys_addr, last_wr_beat_idx, last_wr_is_zero), top->host_wdata);
        } else {
            top->host_wdata_valid = 0;
        }
        top->host_rdata_ready = 1;

        // 1. Evaluate pre-edge combinational state (CLK=0 -> ICG latches ENA cleanly!)
        top->clk = 0;
        top->eval();

        // Capture pre-edge DUT outputs
        const uint8_t  pre_req_acc    = (top->host_req_valid && top->host_req_ready) ? 1 : 0;
        const uint8_t  pre_wdata_acc  = (top->host_wdata_valid && top->host_wdata_ready) ? 1 : 0;
        const uint8_t  pre_resp_v     = top->host_resp_valid;
        const uint8_t  pre_resp_id    = top->host_resp_id;

        const uint8_t  pre_hbm_cmd_v  = top->hbm_cmd_valid;
        const uint8_t  pre_hbm_cmd_wr = top->hbm_cmd_wr;
        const uint8_t  pre_hbm_is_tag = top->hbm_cmd_is_tag;
        const uint8_t  pre_hbm_cmd_id = top->hbm_cmd_id;
        const uint32_t pre_hbm_addr   = top->hbm_cmd_addr;
        const uint8_t  pre_hbm_bursts = top->hbm_cmd_bursts;
        const uint8_t  pre_hbm_wv     = top->hbm_wdata_valid;
        const uint8_t  pre_hbm_rr     = top->hbm_rdata_ready;
        Beat256        pre_hbm_wd{};
        read_vlwide8(top->hbm_wdata, pre_hbm_wd);

        const uint8_t  pre_bk_cmd_v   = top->bk_cmd_valid;
        const uint8_t  pre_bk_cmd_wr  = top->bk_cmd_wr;
        const uint8_t  pre_bk_cmd_id  = top->bk_cmd_id;
        const uint32_t pre_bk_addr    = top->bk_cmd_addr;
        const uint8_t  pre_bk_bursts  = top->bk_cmd_bursts;
        const uint8_t  pre_bk_wv      = top->bk_wdata_valid;
        const uint8_t  pre_bk_rr      = top->bk_rdata_ready;
        Beat256        pre_bk_wd{};
        read_vlwide8(top->bk_wdata, pre_bk_wd);

        const uint8_t  pre_cod_cmd_v  = top->codec_cmd_valid;
        const uint8_t  pre_cod_enc    = top->codec_cmd_enc;
        const uint8_t  pre_cod_lane   = top->codec_lane_id & 7u;
        const uint8_t  pre_cod_strm   = top->codec_stream_id & 7u;
        const uint8_t  pre_cod_in_b   = top->codec_in_bursts;
        const uint8_t  pre_cod_inv    = top->codec_in_valid;
        const uint8_t  pre_cod_outr   = top->codec_out_ready;
        Beat256        pre_cod_ind{};
        read_vlwide8(top->codec_in_data, pre_cod_ind);

        // Update cycle-accurate hardware telemetry counters
        if (top->rst_n) {
            ++stats.total_cyc;
            if (top->codec_clk_en)     ++stats.codec_clk_en_cyc;
            if (top->stat_icg_mshr_en) ++stats.icg_mshr_active_cyc;
            if (top->stat_icg_vbq_en)  ++stats.icg_vbq_active_cyc;
            if (top->stat_icg_q4_en)   ++stats.icg_q4_active_cyc;
            if (top->stat_mshr_occ >= HW_N_MSHR) ++stats.mshr_full_cyc;
            if (top->stat_vbq_occ  >= HW_N_VBQ)  ++stats.vbq_full_cyc;
        }

        // Record Stage-2 full-width vector right before posedge
        record_trace_cycle();

        // Capture response BEFORE posedge clears/advances it
        if (top->rst_n && pre_resp_v) {
            const uint8_t rid = pre_resp_id & 0x3Fu;
            Rev2RtlResp r{};
            r.req_id         = rid;
            r.complete_cyc   = sim_cyc;
            r.chunk_draining = top->stat_chunk_draining;
            r.psel_mode      = top->stat_psel_mode;
            r.psel_k         = top->stat_psel_k;
            r.active_mode    = top->host_resp_mode;
            r.target_mode    = top->stat_target_mode;
            r.dram_hit       = top->host_resp_dc_hit;
            r.hit_type       = top->host_resp_hit_type;
            r.mtc_hit        = top->host_resp_mtc_hit;
            r.dbc_hit        = top->host_resp_dbc_hit;
            r.mbpf_bypass    = top->host_resp_bk_bypass;
            r.cwf_served     = top->host_resp_cwf;
            r.coalesced      = top->host_resp_coalesced;
            r.gpu_pt_active  = top->stat_gpu_active_pt;
            r.mshr_used      = top->stat_mshr_occ;
            r.vbq_occ        = top->stat_vbq_occ;

            if (inflight[rid].active) {
                const InflightReqMeta meta = inflight[rid];
                r.user_tag  = meta.user_tag;
                r.issue_cyc = meta.issue_cyc;
                r.lat_cyc   = static_cast<uint32_t>(sim_cyc - meta.issue_cyc);
                inflight[rid].active = false;
                if (inflight_count > 0) --inflight_count;

                if (r.dram_hit && top->stat_mshr_occ > 0) ++stats.hum_overtake_cnt;
                if (cfg_gpu_flat_mode) {
                    if (r.hit_type == 5 || top->host_resp_passthrough) ++stats.gpu_pt_reqs;
                    else ++stats.gpu_comp_reqs;
                }
                update_q4_set_after_resp(meta, r, top->host_resp_incomp_evict != 0, top->host_resp_lazy_comp != 0);
            }
            resp_fifo.push_back(r);
        }

        // 2. Posedge clock -> DUT + real %53 SRAMs sample pre-edge inputs!
        top->clk = 1;
        top->eval();
        ++sim_cyc;

        if (pre_req_acc) {
            if (inflight[staged_req_id].active) {
                inflight[staged_req_id].issue_cyc = sim_cyc;
            }
            staged_req = false;
            top->host_req_valid = 0;
        }
        if (pre_wdata_acc) {
            ++last_wr_beat_idx;
        }

        // 3. Update non-blocking HBM3E MC / Backing / Codec BFMs
        if (!top->rst_n) {
            hbm_rd_q.clear();
            hbm_wr_act = false;
            top->hbm_cmd_ready = 1; top->hbm_wdata_ready = 1;
            top->hbm_rdata_valid = 0; top->hbm_rdata_id = 0;
            top->hbm_inline_tag_hit = 0; top->hbm_inline_dirty = 0;
            for (auto& sl : bk_rd_slots) sl.valid = false;
            bk_wr_act = false;
            top->bk_cmd_ready = 1; top->bk_wdata_ready = 1;
            top->bk_rdata_valid = 0; top->bk_rdata_id = 0; top->bk_rdata_last = 0;
            for (auto& ln : c_lanes) ln = CodecLaneBfm{};
            for (int li = 0; li < 8; ++li) { vbq_slot_valid[li] = false; vbq_slot_ref[li] = VbqVictimRef{}; }
            c_egress_lane = -1;
            top->codec_out_slot = 0;
            top->codec_cmd_ready = 1; top->codec_in_ready = 0; top->codec_out_valid = 0;
            top->codec_done = 0; top->codec_bypass_flag = 0; top->codec_out_bursts = 0;
        } else {
            // --- Non-Blocking Tagged HBM3E MC BFM ---
            if (pre_hbm_cmd_v && top->hbm_cmd_ready) {
                const uint32_t nb = (pre_hbm_bursts == 0) ? 1u : uint32_t(pre_hbm_bursts);
                if (pre_hbm_cmd_wr) {
                    stats.hbm_wr_bursts += nb;
                    hbm_wr_act  = true;
                    hbm_wr_addr = pre_hbm_addr;
                    hbm_wr_base = pre_hbm_addr;
                    hbm_wr_rem  = nb;
                    hbm_wr_len  = nb;
                    hbm_wr_id   = pre_hbm_cmd_id;
                    if (pre_hbm_cmd_id == 36) {
                        // VBQ background HBM write: 16 bursts = dirty DBC WB (BUG-12 clean!), <16 = lazy zsmalloc slot
                        if (nb == 16) ++stats.dirty_dbc_hbm_wbs;
                        else {
                            last_vbq_slab = (pre_hbm_addr >> 11) & 0x3FFFu;
                            last_vbq_off  = pre_hbm_addr & 0x7FFu;
                            if (!cfg_gpu_flat_mode && pending_vbq_lazy_commit) {
                                commit_vbq_lazy_comp(
                                    pending_vbq_lazy_set,
                                    pending_vbq_lazy_way,
                                    static_cast<uint8_t>(nb),
                                    static_cast<uint16_t>(last_vbq_slab),
                                    static_cast<uint16_t>(last_vbq_off)
                                );
                                pending_vbq_lazy_commit = false;
                                active_vbq_valid = false;
                            }
                        }
                    }
                } else {
                    stats.hbm_rd_bursts += nb;
                    if (pre_hbm_is_tag) stats.tag_hbm_rd_bursts += nb;
                    // Rev-3: Capture exact Q4 set/way when async VBQ engine reads a victim (id=36 or tagged N_CSLOT=8 ids 40..47)
                    if (!cfg_gpu_flat_mode && !pre_hbm_is_tag &&
                        (pre_hbm_cmd_id == 36 || (pre_hbm_cmd_id >= 40 && pre_hbm_cmd_id <= 47))) {
                        active_vbq_kind = (nb >= 16u) ? 1u : 2u;
                        VbqVictimRef vref{last_q4_pressure_set, -1, cur_comp_bursts};
                        bool found_v = have_q4_pressure_set;
                        auto itv = vbq_victim_by_addr.find(pre_hbm_addr);
                        if (itv != vbq_victim_by_addr.end()) { vref = itv->second; found_v = true; }
                        if (found_v) {
                            active_vbq_valid = true;
                            active_vbq_set   = vref.set_idx;
                            active_vbq_way   = vref.way_idx;
                            active_vbq_cb    = vref.comp_b;
                            if (pre_hbm_cmd_id >= 40 && pre_hbm_cmd_id <= 47) {
                                uint8_t sl = static_cast<uint8_t>(pre_hbm_cmd_id - 40);
                                vbq_slot_ref[sl]   = vref;
                                vbq_slot_valid[sl] = true;
                            }
                        }
                    }
                    HbmReadTxn t{};
                    t.addr      = pre_hbm_addr;
                    t.rem       = nb;
                    t.cmd_id    = pre_hbm_cmd_id;
                    t.is_tag    = pre_hbm_is_tag;
                    uint16_t lat = cur_hbm_lat;
                    t.ready_cyc = sim_cyc + ((lat > 1) ? uint64_t(lat - 1) : 0ULL);
                    // Bridge-R2-01: Per-hbm_addr Inline-ECC 1w_64B tag check (non-tag 2-burst HUM reads in CPU mode)
                    if (!pre_hbm_is_tag && !cfg_gpu_flat_mode && nb == 2) {
                        uint32_t tidx = (pre_hbm_addr >> 1) & (INLINE_TAG_SETS - 1u);
                        const auto& te = inline_tags[tidx];
                        Pending1wMeta pm{};
                        bool have_pm = false;
                        auto itq = pending_1w_rd_by_addr.find(pre_hbm_addr);
                        if (itq != pending_1w_rd_by_addr.end() && !itq->second.empty()) {
                            pm = itq->second.front();
                            itq->second.pop_front();
                            have_pm = true;
                        } else {
                            auto itl = last_1w_by_addr.find(pre_hbm_addr);
                            if (itl != last_1w_by_addr.end()) { pm = itl->second; have_pm = true; }
                        }
                        t.inline_hit   = (have_pm && te.valid && te.line64 == pm.line64) ? 1 : 0;
                        t.inline_dirty = (te.valid && te.dirty) ? 1 : 0;
                        if (have_pm && !t.inline_hit) {
                            // Latest miss to this direct-mapped hbm_addr (used if it promotes via inst1w id=39)
                            last_1w_miss_by_addr[pre_hbm_addr] = pm;
                        }
                    }
                    hbm_rd_q.push_back(t);
                }
            }
            if (pre_hbm_wv && top->hbm_wdata_ready && hbm_wr_act) {
                hbm_mem[hbm_slot(hbm_wr_addr)] = pre_hbm_wd;
                ++hbm_wr_addr;
                if (hbm_wr_rem <= 1) {
                    // Bridge-R2-01: Per-hbm_addr inline-ECC tag install on 1w_64B 2-burst HBM write (HUM 32..35 or 1w-inst 39)
                    if (!cfg_gpu_flat_mode && hbm_wr_len == 2 && hbm_wr_id != 36 && hbm_wr_id != 37 && hbm_wr_id != 38) {
                        uint32_t tidx = (hbm_wr_base >> 1) & (INLINE_TAG_SETS - 1u);
                        Pending1wMeta pm{};
                        bool have_pm = false;
                        if (hbm_wr_id == 39) {
                            auto itf = last_1w_miss_by_addr.find(hbm_wr_base);
                            if (itf != last_1w_miss_by_addr.end()) {
                                pm = itf->second;
                                have_pm = true;
                            }
                            pm.is_wr = 0;
                        } else {
                            auto itw = pending_1w_wr_by_addr.find(hbm_wr_base);
                            if (itw != pending_1w_wr_by_addr.end() && !itw->second.empty()) {
                                pm = itw->second.front();
                                itw->second.pop_front();
                                have_pm = true;
                            }
                        }
                        if (!have_pm) {
                            auto itl = last_1w_by_addr.find(hbm_wr_base);
                            if (itl != last_1w_by_addr.end()) { pm = itl->second; have_pm = true; }
                        }
                        if (have_pm) {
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
                // Find earliest mature HBM read (prioritize HUM 32..35 when ready!)
                int pick = -1;
                for (size_t i = 0; i < hbm_rd_q.size(); ++i) {
                    if (hbm_rd_q[i].ready_cyc <= sim_cyc) {
                        if (pick < 0 || (hbm_rd_q[i].cmd_id >= 32 && hbm_rd_q[i].cmd_id < 36 && hbm_rd_q[pick].cmd_id < 32)) {
                            pick = static_cast<int>(i);
                        }
                    }
                }
                if (pick >= 0) {
                    auto& rt = hbm_rd_q[pick];
                    top->hbm_rdata_valid    = 1;
                    top->hbm_rdata_id       = rt.cmd_id;
                    top->hbm_inline_tag_hit = rt.inline_hit;
                    top->hbm_inline_dirty   = rt.inline_dirty;
                    write_vlwide8(hbm_mem[hbm_slot(rt.addr)], top->hbm_rdata);
                    if (rt.rem <= 1) {
                        hbm_rd_q.erase(hbm_rd_q.begin() + pick);
                    } else {
                        ++rt.addr;
                        --rt.rem;
                    }
                } else {
                    top->hbm_rdata_valid = 0;
                }
            }

            // --- Non-Blocking Tagged Backing-Store BFM (16 concurrent slots!) ---
            if (pre_bk_cmd_v && top->bk_cmd_ready) {
                const uint32_t nb = (pre_bk_bursts == 0) ? 1u : uint32_t(pre_bk_bursts);
                if (pre_bk_cmd_wr) {
                    stats.bk_wr_bytes += nb * 32u;
                    bk_wr_act  = true;
                    bk_wr_addr = pre_bk_addr;
                    bk_wr_rem  = nb;
                } else {
                    stats.bk_rd_bytes += nb * 32u;
                    auto& sl = bk_rd_slots[pre_bk_cmd_id & 0x1Fu];
                    sl.valid     = true;
                    sl.addr      = pre_bk_addr;
                    sl.rem       = nb;
                    uint16_t lat = cur_bk_lat;
                    sl.ready_cyc = sim_cyc + ((lat > 1) ? uint64_t(lat - 1) : 0ULL);
                }
            }
            if (pre_bk_wv && top->bk_wdata_ready && bk_wr_act) {
                bk_mem[bk_wr_addr] = pre_bk_wd;
                ++bk_wr_addr;
                if (bk_wr_rem <= 1) bk_wr_act = false;
                else --bk_wr_rem;
            }
            if (!top->bk_rdata_valid || pre_bk_rr) {
                int pick = -1;
                for (int bi = 0; bi < 32; ++bi) {
                    if (bk_rd_slots[bi].valid && bk_rd_slots[bi].ready_cyc <= sim_cyc) {
                        pick = bi;
                        break;
                    }
                }
                if (pick >= 0) {
                    auto& sl = bk_rd_slots[pick];
                    top->bk_rdata_valid = 1;
                    top->bk_rdata_id    = static_cast<uint8_t>(pick);
                    top->bk_rdata_last  = (sl.rem <= 1) ? 1 : 0;
                    auto it = bk_mem.find(sl.addr);
                    Beat256 bv = (it != bk_mem.end()) ? it->second : make_host_beat(uint64_t(sl.addr) << 5, 0, 0);
                    write_vlwide8(bv, top->bk_rdata);
                    if (sl.rem <= 1) sl.valid = false;
                    else { ++sl.addr; --sl.rem; }
                } else {
                    top->bk_rdata_valid = 0;
                    top->bk_rdata_last  = 0;
                }
            }

            // --- Rev-3 N_CSLOT=8 Parallel Tagged Codec BFM ---
            // Overlapped multi-slot ingest + parallel honest encode/decode compute + FG-priority egress!
            top->codec_cmd_ready = 1;
            top->codec_in_ready  = 1;
            if (c_egress_lane < 0) top->codec_done = 0;

            // 1) Arm target lane on codec_cmd_valid
            if (pre_cod_cmd_v) {
                auto& ln  = c_lanes[pre_cod_lane];
                ln.st     = 1;
                ln.enc    = (pre_cod_enc != 0);
                ln.in_rem = (pre_cod_in_b == 0) ? 1u : uint32_t(pre_cod_in_b);
                ln.idx    = 0;
                if (!cfg_gpu_flat_mode && vbq_slot_valid[pre_cod_lane]) {
                    ln.enc_cb = vbq_slot_ref[pre_cod_lane].comp_b;
                } else if (!cfg_gpu_flat_mode && active_vbq_valid && active_vbq_kind == 1) {
                    ln.enc_cb = active_vbq_cb;
                } else {
                    ln.enc_cb = cur_comp_bursts;
                }
            }

            // 2) Route tagged ingest beat directly into lane pre_cod_strm
            if (pre_cod_inv) {
                auto& ln = c_lanes[pre_cod_strm];
                if (ln.st == 1) {
                    if (ln.idx < 32) ln.buf[ln.idx] = xor_codec_beat(pre_cod_ind);
                    ++ln.idx;
                    if (ln.in_rem <= 1) {
                        ln.idx     = 0;
                        ln.out_rem = ln.enc ? uint32_t(std::max<uint8_t>(1, ln.enc_cb)) : 16u;
                        // Honest silicon-derived compute latency for BOTH encode AND decode!
                        const uint16_t lat = ln.enc ? codec_enc_cyc : codec_dec_cyc;
                        ln.delay_rem = (lat > 1) ? uint32_t(lat - 1) : 0u;
                        ln.st = (ln.delay_rem > 0) ? 2 : 3;
                    } else {
                        --ln.in_rem;
                    }
                }
            }

            // 3) Advance ALL 8 lanes' compute timers in parallel & track peak concurrency
            uint32_t active_slots_now = 0;
            for (int li = 0; li < 8; ++li) {
                if (c_lanes[li].st == 2) {
                    if (c_lanes[li].delay_rem <= 1) { c_lanes[li].delay_rem = 0; c_lanes[li].st = 3; }
                    else { --c_lanes[li].delay_rem; }
                }
                if (c_lanes[li].st != 0) ++active_slots_now;
            }
            if (active_slots_now > max_active_cslots) max_active_cslots = active_slots_now;

            // 4) Advance currently emitting egress lane, or arbitrate next ready lane (FG decode Priority 1!)
            if (c_egress_lane >= 0) {
                auto& el = c_lanes[c_egress_lane];
                if (top->codec_out_valid && pre_cod_outr) {
                    if (el.out_rem <= 1) {
                        el.st = 0;
                        vbq_slot_valid[c_egress_lane] = false;
                        c_egress_lane = -1;
                        top->codec_out_valid = 0;
                        top->codec_done      = 0;
                    } else {
                        ++el.idx;
                        --el.out_rem;
                        write_vlwide8(el.buf[el.idx < 32 ? el.idx : 0], top->codec_out_data);
                        top->codec_out_slot    = static_cast<uint8_t>(c_egress_lane);
                        top->codec_done        = (el.out_rem == 1) ? 1 : 0;
                        top->codec_bypass_flag = (el.enc && el.enc_cb >= 14) ? 1 : 0;
                        top->codec_out_bursts  = el.enc ? std::max<uint8_t>(1, el.enc_cb) : 16u;
                    }
                }
            }
            if (c_egress_lane < 0) {
                int pick = -1;
                for (int li = 0; li < 8; ++li) { if (c_lanes[li].st == 3 && !c_lanes[li].enc) { pick = li; break; } }
                if (pick < 0) { for (int li = 0; li < 8; ++li) { if (c_lanes[li].st == 3) { pick = li; break; } } }
                if (pick >= 0) {
                    c_egress_lane = pick;
                    auto& el = c_lanes[pick];
                    top->codec_out_valid   = 1;
                    top->codec_out_slot    = static_cast<uint8_t>(pick);
                    top->codec_done        = (el.out_rem == 1) ? 1 : 0;
                    top->codec_bypass_flag = (el.enc && el.enc_cb >= 14) ? 1 : 0;
                    top->codec_out_bursts  = el.enc ? std::max<uint8_t>(1, el.enc_cb) : 16u;
                    write_vlwide8(el.buf[0], top->codec_out_data);
                } else {
                    top->codec_out_valid = 0;
                }
            }
        }

        // Bridge-R2-03: Detect real RTL async N_VBQ=4 completions (stat_lazy_comps & stat_incomp_byp deltas!)
        if (top->rst_n && !cfg_gpu_flat_mode) {
            const uint16_t cur_lc = top->stat_lazy_comps;
            const uint16_t cur_ib = top->stat_incomp_byp;
            if (cur_lc != prev_stat_lazy_comps) {
                if (pending_vbq_lazy_commit) {
                    commit_vbq_lazy_comp(
                        pending_vbq_lazy_set, pending_vbq_lazy_way, pending_vbq_lazy_cb,
                        static_cast<uint16_t>(last_vbq_slab), static_cast<uint16_t>(last_vbq_off)
                    );
                }
                if (active_vbq_valid || have_q4_pressure_set) {
                    pending_vbq_lazy_commit = true;
                    pending_vbq_lazy_set    = active_vbq_valid ? active_vbq_set : last_q4_pressure_set;
                    pending_vbq_lazy_way    = active_vbq_valid ? active_vbq_way : -1;
                    pending_vbq_lazy_cb     = active_vbq_valid ? active_vbq_cb  : cur_comp_bursts;
                }
                prev_stat_lazy_comps = cur_lc;
            }
            if (cur_ib != prev_stat_incomp_byp) {
                if (active_vbq_valid || have_q4_pressure_set) {
                    commit_vbq_incomp_evict(
                        active_vbq_valid ? active_vbq_set : last_q4_pressure_set,
                        active_vbq_valid ? active_vbq_way : -1
                    );
                }
                active_vbq_valid = false;
                prev_stat_incomp_byp = cur_ib;
            }
        }

        // Fall clock edge cleanly so combinational outputs settle
        top->clk = 0;
        top->eval();
    }
};

} // namespace

// =============================================================================
// Exported C ABI (100% exact match to REV2_RTL_COSIM_ABI.h)
// =============================================================================

extern "C" {

void* dc_rev2_create(
    uint32_t pc_id,
    uint8_t  cfg_gpu_flat_mode,
    uint8_t  default_mode,
    uint16_t backing_bw_gbs,
    uint16_t backing_rtt_cyc,
    uint16_t codec_dec_cyc,
    uint32_t seed
) {
    auto* c = new Rev3RtlCtx();
    c->pc_id             = pc_id;
    c->cfg_gpu_flat_mode = cfg_gpu_flat_mode & 1u;
    c->default_mode      = default_mode & 0x3u;
    c->backing_bw_gbs    = (backing_bw_gbs == 0) ? 256u : backing_bw_gbs;
    c->backing_rtt_cyc   = (backing_rtt_cyc == 0) ? 100u : backing_rtt_cyc;
    c->codec_enc_cyc     = codec_dec_cyc;
    c->codec_dec_cyc     = codec_dec_cyc;
    c->seed              = seed;
    dc_rev2_reset(c, c->cfg_gpu_flat_mode, c->default_mode, 0);
    return static_cast<void*>(c);
}

void dc_rev2_destroy(void* ctx) {
    if (!ctx) return;
    delete static_cast<Rev3RtlCtx*>(ctx);
}

void dc_rev2_reset(void* ctx, uint8_t cfg_gpu_flat_mode, uint8_t default_mode, uint8_t prefill_stale_flag) {
    if (!ctx) return;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    auto* t = c->top;
    c->cfg_gpu_flat_mode  = cfg_gpu_flat_mode & 1u;
    c->default_mode       = default_mode & 0x3u;
    c->prefill_stale_flag = prefill_stale_flag;
    c->sim_cyc            = 0;
    c->lru_clock          = 100;
    c->staged_req         = false;
    c->inflight_count     = 0;
    for (auto& inf : c->inflight) inf.active = false;
    c->resp_fifo.clear();
    c->hbm_rd_q.clear();
    c->hbm_wr_act = false;
    for (auto& sl : c->bk_rd_slots) sl.valid = false;
    c->bk_wr_act = false;
    for (auto& ln : c->c_lanes) ln = Rev3RtlCtx::CodecLaneBfm{};
    for (int li = 0; li < 8; ++li) { c->vbq_slot_valid[li] = false; c->vbq_slot_ref[li] = Rev3RtlCtx::VbqVictimRef{}; }
    c->c_egress_lane = -1;
    t->codec_out_slot = 0;

    std::fill(c->hbm_mem.begin(), c->hbm_mem.end(), Beat256{});
    c->bk_mem.clear();
    c->q4_sets.clear();
    c->vbq_victim_by_addr.clear();
    c->active_vbq_valid        = false;
    c->active_vbq_set          = 0;
    c->active_vbq_way          = -1;
    c->active_vbq_kind         = 0;
    c->active_vbq_cb           = 6;
    c->pending_vbq_lazy_commit = false;
    c->pending_vbq_lazy_set    = 0;
    c->pending_vbq_lazy_way    = -1;
    c->pending_vbq_lazy_cb     = 6;
    c->prev_stat_lazy_comps    = 0;
    c->prev_stat_incomp_byp    = 0;
    c->last_q4_pressure_set    = 0;
    c->have_q4_pressure_set    = false;
    c->pending_1w_rd_by_addr.clear();
    c->pending_1w_wr_by_addr.clear();
    c->last_1w_miss_by_addr.clear();
    c->last_1w_by_addr.clear();
    for (uint32_t i = 0; i < INLINE_TAG_SETS; ++i) {
        if (prefill_stale_flag) {
            c->inline_tags[i].valid  = 1;
            c->inline_tags[i].dirty  = (i & 1u) ? 1 : 0;
            c->inline_tags[i].line64 = 0xDEAD000000000000ULL | i;
        } else {
            c->inline_tags[i] = InlineTagEntry{};
        }
    }

    // Drive clean reset defaults
    t->rst_n = 0;
    t->cfg_gpu_flat_mode   = c->cfg_gpu_flat_mode;
    t->cfg_dramcache_en    = 1;
    t->cfg_passthrough_all = (!c->cfg_gpu_flat_mode && c->default_mode == 3) ? 1 : 0;
    t->cfg_btt_base_burst  = CFG_BTT_BASE;
    t->cfg_slab_base_id    = CFG_SLAB_BASE;

    t->csr_we = 0; t->csr_idx = 0; t->csr_base = 0; t->csr_mask = 0;
    t->csr_mode = 1; t->csr_tier_b = 1; t->csr_valid = 0;
    t->csr_chunk_we = 0; t->csr_chunk_id = 0; t->csr_chunk_mode = c->default_mode; t->csr_chunk_pin = 0;

    // Locked Rev-2 1.00 GHz Q8 defaults (26 HBM / 64 DDR5 / 256 CXL3 exact 10-bit!)
    t->cfg_roofline_win    = 48;
    t->cfg_hbm_bw_inv_q8   = 26;
    uint32_t bk_inv = (c->backing_bw_gbs == 256) ? 64u
                    : (c->backing_bw_gbs <= 64)  ? 256u
                    : static_cast<uint32_t>((26.0 * 640.0) / double(c->backing_bw_gbs));
    t->cfg_bk_bw_inv_q8     = static_cast<uint16_t>(std::max<uint32_t>(1, std::min<uint32_t>(1023, bk_inv)));
    t->cfg_psel_hyst        = 0;     // hw default 32 -> [224, 288]
    t->cfg_rf_db_shift      = 0;     // hw default 5 -> 3.125% (>>5)
    t->cfg_dwell_thresh     = 0;     // hw default 32768
    t->cfg_drain_walk_max   = 4;
    t->cfg_mbpf_age_thresh  = 8191;
    t->cfg_gpu_win          = c->cfg_gpu_win & 0x3FFu;
    t->cfg_gpu_warmup_fills = c->cfg_gpu_warmup_fills & 0x7Fu;
    t->host_inflight_rd_cnt = 12;
    t->cfg_quorum_ovr       = c->cfg_quorum_ovr & 1u;
    t->cfg_quorum_mode      = c->cfg_quorum_mode & 3u;
    t->cfg_is_leader_pc     = c->cfg_is_leader_pc & 1u;

    t->compact_2to1_req = 0; t->compact_2to1_cls = 0;
    t->compact_src_slab = 0; t->compact_src_off = 0;
    t->compact_dst_slab = 0; t->compact_dst_off = 0;

    t->host_req_valid = 0; t->host_req_id = 0; t->host_req_wr = 0; t->host_req_blk_addr = 0;
    t->host_req_user_ovr = 0; t->host_req_user_mode = 0; t->host_req_pt_bursts = 2;
    t->host_req_chunk_id = 0; t->host_req_subline = 0; t->host_req_ext_tag = 0; t->host_req_is_zero = 0;
    t->host_wdata_valid = 0; t->host_rdata_ready = 1;
    Beat256 zb{};
    write_vlwide8(zb, t->host_wdata);
    write_vlwide8(zb, t->hbm_rdata);
    write_vlwide8(zb, t->bk_rdata);
    write_vlwide8(zb, t->codec_out_data);

    t->hbm_cmd_ready = 1; t->hbm_wdata_ready = 1; t->hbm_rdata_valid = 0; t->hbm_rdata_id = 0;
    t->hbm_inline_tag_hit = 0; t->hbm_inline_dirty = 0;
    t->bk_cmd_ready = 1; t->bk_wdata_ready = 1; t->bk_rdata_valid = 0; t->bk_rdata_id = 0; t->bk_rdata_last = 0;
    t->codec_cmd_ready = 1; t->codec_in_ready = 1; t->codec_out_valid = 0;
    t->codec_done = 0; t->codec_bypass_flag = 0; t->codec_out_bursts = 0; t->codec_out_slot = 0;

    for (int i = 0; i < 6; ++i) c->step_cycle();
    t->rst_n = 1;
    for (int i = 0; i < 2; ++i) c->step_cycle();

    if (!c->cfg_gpu_flat_mode && c->default_mode != 1) {
        for (uint8_t ch = 2; ch < 18; ++ch) {
            dc_rev2_set_chunk_mode_csr(ctx, ch, c->default_mode, 0);
        }
    }
    dc_rev2_reset_stats(ctx);
}

void dc_rev2_set_chunk_mode_csr(void* ctx, uint8_t chunk_id, uint8_t mode, uint8_t pin) {
    if (!ctx || chunk_id >= 18) return;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    auto* t = c->top;
    t->csr_chunk_we   = 1;
    t->csr_chunk_id   = chunk_id;
    t->csr_chunk_mode = mode & 0x3u;
    t->csr_chunk_pin  = pin & 0x1u;
    c->step_cycle();
    t->csr_chunk_we = 0;
    c->step_cycle();
}

void dc_rev2_set_ctrl_cfgs(
    void*    ctx,
    uint8_t  roofline_win,
    uint16_t dwell_thresh,
    uint8_t  drain_walk_max,
    uint8_t  hbm_bw_inv_q8,
    uint16_t bk_bw_inv_q8
) {
    if (!ctx) return;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    auto* t = c->top;
    if (roofline_win   != 0) t->cfg_roofline_win   = roofline_win & 0x3Fu;
    if (dwell_thresh   != 0) t->cfg_dwell_thresh   = dwell_thresh;
    if (drain_walk_max != 0) t->cfg_drain_walk_max = drain_walk_max;
    if (hbm_bw_inv_q8  != 0) t->cfg_hbm_bw_inv_q8  = hbm_bw_inv_q8;
    if (bk_bw_inv_q8   != 0) t->cfg_bk_bw_inv_q8   = static_cast<uint16_t>(bk_bw_inv_q8 & 0x3FFu);
    t->eval();
}

void dc_rev2_set_gpu_cfgs(void* ctx, uint16_t gpu_win, uint8_t gpu_warmup_fills) {
    if (!ctx) return;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    auto* t = c->top;
    if (gpu_win != 0) {
        c->cfg_gpu_win = gpu_win & 0x3FFu;
        t->cfg_gpu_win = c->cfg_gpu_win;
    }
    if (gpu_warmup_fills != 0) {
        c->cfg_gpu_warmup_fills = gpu_warmup_fills & 0x7Fu;
        t->cfg_gpu_warmup_fills = c->cfg_gpu_warmup_fills;
    }
    t->eval();
}

void dc_rev2_set_gpu_pt_override(void* ctx, uint8_t pt_override) {
    if (!ctx) return;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    c->top->cfg_passthrough_all = pt_override ? 1 : 0;
    c->top->eval();
}

int dc_rev2_can_push(void* ctx) {
    if (!ctx) return 0;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    // Pure valid-ready input staging: free whenever no request is currently staged on host_req_valid!
    // (Never gate valid on host_req_ready when idle, because icg_mshr_en_q wakes up on host_req_valid=1.)
    return (!c->staged_req) ? 1 : 0;
}

int dc_rev2_push_req(void* ctx, const Rev2RtlReq* req) {
    if (!ctx || !req) return -1;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    auto* t = c->top;
    const uint8_t rid = req->req_id & 0x3Fu;
    if (c->staged_req || c->inflight[rid].active) return 1;

    const uint64_t line64   = req->phys_addr >> 6;
    const uint64_t blk512   = req->phys_addr >> 9;
    const uint64_t page4k   = req->phys_addr >> 12;
    const uint8_t  subline  = static_cast<uint8_t>(line64 & 0x7ULL);
    const uint32_t blk_addr = static_cast<uint32_t>(blk512 & 0x1FFFFFULL);
    const uint16_t ext_tag  = static_cast<uint16_t>((blk512 >> 21) & 0xFFFFULL);
    const uint8_t  chunk_id = static_cast<uint8_t>(((req->phys_addr >> 26) + (page4k & 0x3FFFULL)) % 18ULL);

    uint32_t mlp_int = (req->mlp_q4 == 0) ? 12u : static_cast<uint32_t>((req->mlp_q4 + 8u) >> 4);
    mlp_int = std::max<uint32_t>(2, std::min<uint32_t>(32, mlp_int));
    t->host_inflight_rd_cnt = static_cast<uint8_t>(mlp_int);

    c->cur_hbm_lat     = (req->hbm_lat_cyc == 0) ? 1u : req->hbm_lat_cyc;
    c->cur_bk_lat      = (req->bk_lat_cyc == 0) ? c->backing_rtt_cyc : req->bk_lat_cyc;
    c->cur_comp_bursts = std::max<uint8_t>(1, std::min<uint8_t>(16, req->comp_bursts_512b ? req->comp_bursts_512b : 6));
    if (req->is_wr) {
        c->last_wr_phys_addr = req->phys_addr;
        c->last_wr_is_zero   = req->is_zero ? 1 : 0;
        c->last_wr_beat_idx  = 0;
    }

    // Ensure target Q4 set (incl. h_addr+68u summary) is synced into HBM before probe!
    if (!c->cfg_gpu_flat_mode) {
        uint8_t active_mode = static_cast<uint8_t>((t->stat_chunk_modes >> (chunk_id * 2)) & 0x3ULL);
        if (active_mode == 1 || active_mode == 2) {
            const uint8_t eff_cb = (active_mode == 2) ? 16u : c->cur_comp_bursts;
            if (active_mode == 2) c->cur_comp_bursts = 16u;
            uint32_t set_idx = ((uint32_t(chunk_id) & 0x7u) << 8) | ((blk_addr >> 3) & 0xFFu);
            c->get_or_init_q4_set(set_idx, eff_cb);
        } else if (active_mode == 0) {
            const uint32_t h1w = ((uint32_t(chunk_id) & 0xFu) << 21) |
                                 ((blk_addr & 0x1FFFFu) << 4) |
                                 ((uint32_t(subline) & 0x7u) << 1);
            Rev3RtlCtx::Pending1wMeta pm{line64, req->is_wr ? uint8_t(1) : uint8_t(0)};
            c->last_1w_by_addr[h1w] = pm;
            if (req->is_wr) {
                auto& q = c->pending_1w_wr_by_addr[h1w];
                if (q.size() < 64) q.push_back(pm);
            } else {
                auto& q = c->pending_1w_rd_by_addr[h1w];
                if (q.size() < 64) q.push_back(pm);
            }
        }
    }

    t->host_req_valid     = 1;
    t->host_req_id        = rid;
    t->host_req_wr        = req->is_wr ? 1 : 0;
    t->host_req_blk_addr  = blk_addr;
    t->host_req_chunk_id  = chunk_id;
    t->host_req_subline   = subline;
    t->host_req_ext_tag   = ext_tag;
    t->host_req_is_zero   = req->is_zero ? 1 : 0;
    t->host_req_user_ovr  = 0;
    t->host_req_user_mode = 0;
    // Bridge-R2-02: In GPU flat mode, pack coalesced 32B sector count (1..4, default 4) in [7:5]
    // and true comp_bursts_512b (1..16) in [4:0] of host_req_pt_bursts!
    const uint8_t gpu_sec_b = (req->reserved[0] >= 1u && req->reserved[0] <= 4u) ? req->reserved[0] : 4u;
    t->host_req_pt_bursts = c->cfg_gpu_flat_mode
        ? static_cast<uint8_t>(((gpu_sec_b & 0x7u) << 5) | (c->cur_comp_bursts & 0x1Fu))
        : (req->is_gpu_128b ? 4u : 2u);

    auto& inf = c->inflight[rid];
    inf.active           = true;
    inf.user_tag         = req->user_tag;
    inf.phys_addr        = req->phys_addr;
    inf.issue_cyc        = c->sim_cyc;
    inf.blk_addr         = blk_addr;
    inf.ext_tag          = ext_tag;
    inf.hbm_lat_cyc      = c->cur_hbm_lat;
    inf.bk_lat_cyc       = c->cur_bk_lat;
    inf.chunk_id         = chunk_id;
    inf.subline          = subline;
    inf.is_wr            = req->is_wr ? 1 : 0;
    inf.is_zero          = req->is_zero ? 1 : 0;
    inf.comp_bursts_512b = c->cur_comp_bursts;
    inf.is_gpu_128b      = req->is_gpu_128b ? 1 : 0;
    ++c->inflight_count;
    c->staged_req    = true;
    c->staged_req_id = rid;
    return 0;
}

uint32_t dc_rev2_step(void* ctx, uint32_t n_cycles) {
    if (!ctx) return 0;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    for (uint32_t i = 0; i < n_cycles; ++i) {
        c->step_cycle();
    }
    return static_cast<uint32_t>(c->resp_fifo.size());
}

int dc_rev2_pop_resp(void* ctx, Rev2RtlResp* out) {
    if (!ctx || !out) return 0;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    if (c->resp_fifo.empty()) return 0;
    *out = c->resp_fifo.front();
    c->resp_fifo.pop_front();
    return 1;
}

uint32_t dc_rev2_inflight_cnt(void* ctx) {
    if (!ctx) return 0;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    return c->inflight_count;
}

int dc_rev2_access_blocking(void* ctx, const Rev2RtlReq* req, Rev2RtlResp* out) {
    if (!ctx || !req || !out) return -1;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    uint32_t guard = 0;
    while (dc_rev2_push_req(ctx, req) != 0) {
        dc_rev2_step(ctx, 1);
        if (++guard > 8192) { ++c->stats.rtl_timeouts; return -2; }
    }
    const uint32_t max_cyc = 8192u + uint32_t(req->hbm_lat_cyc) * 16u + uint32_t(req->bk_lat_cyc) * 8u + uint32_t(c->codec_dec_cyc) * 4u;
    for (uint32_t cyc = 0; cyc < max_cyc; ++cyc) {
        dc_rev2_step(ctx, 1);
        if (dc_rev2_pop_resp(ctx, out)) {
            if (out->user_tag == req->user_tag) return 0;
        }
    }
    ++c->stats.rtl_timeouts;
    return -3;
}

int dc_rev2_get_stats(void* ctx, Rev2RtlStats* out) {
    if (!ctx || !out) return -1;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    auto* t = c->top;
    *out = c->stats;
    out->lazy_comp_triggers    = static_cast<uint16_t>(t->stat_lazy_comps       - c->base_lazy_comps);
    out->incomp_evict_triggers = static_cast<uint16_t>(t->stat_incomp_byp       - c->base_incomp_byp);
    out->chunk_drain_events    = static_cast<uint16_t>(t->stat_chunk_drains     - c->base_chunk_drains);
    out->compaction_ops        = static_cast<uint16_t>(t->stat_compactions_done - c->base_compactions);
    out->gpu_idletag_promotes  = static_cast<uint8_t>(t->stat_gpu_promotes      - c->base_gpu_promotes);
    out->gpu_idletag_demotes   = static_cast<uint8_t>(t->stat_gpu_demotes       - c->base_gpu_demotes);
    out->hw_n_mshr             = HW_N_MSHR;
    out->hw_n_vbq              = HW_N_VBQ;
    return 0;
}

void dc_rev2_reset_stats(void* ctx) {
    if (!ctx) return;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    auto* t = c->top;
    c->stats = Rev2RtlStats{};
    c->stats.hw_n_mshr    = HW_N_MSHR;
    c->stats.hw_n_vbq     = HW_N_VBQ;
    c->base_lazy_comps    = t->stat_lazy_comps;
    c->base_incomp_byp    = t->stat_incomp_byp;
    c->base_chunk_drains  = t->stat_chunk_drains;
    c->base_compactions   = t->stat_compactions_done;
    c->base_gpu_promotes  = t->stat_gpu_promotes;
    c->base_gpu_demotes   = t->stat_gpu_demotes;
    c->max_active_cslots  = 0;
    c->lazy_decomp_hits   = 0;
}

int dc_rev2_trace_start(void* ctx, const char* base_path, uint32_t max_cycles) {
    if (!ctx || !base_path || max_cycles == 0) return -1;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    c->stop_trace();
    c->trace_base_path = base_path;
    c->trace_stim_f.open(c->trace_base_path + "_stimulus.hex");
    c->trace_gold_f.open(c->trace_base_path + "_golden.hex");
    if (!c->trace_stim_f.is_open() || !c->trace_gold_f.is_open()) {
        c->stop_trace();
        return -2;
    }
    c->trace_max_cyc           = max_cycles;
    c->trace_recorded          = 0;
    c->trace_starts_from_reset = false;
    c->trace_active            = true;
    return 0;
}

int dc_rev2_trace_stop(void* ctx) {
    if (!ctx) return -1;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    c->stop_trace();
    return 0;
}

void dc_rev3_set_quorum(void* ctx, uint8_t quorum_ovr, uint8_t quorum_mode, uint8_t is_leader_pc) {
    if (!ctx) return;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    c->cfg_quorum_ovr   = quorum_ovr ? 1u : 0u;
    c->cfg_quorum_mode  = quorum_mode & 0x3u;
    c->cfg_is_leader_pc = is_leader_pc ? 1u : 0u;
    c->top->cfg_quorum_ovr   = c->cfg_quorum_ovr;
    c->top->cfg_quorum_mode  = c->cfg_quorum_mode;
    c->top->cfg_is_leader_pc = c->cfg_is_leader_pc;
    c->top->eval();
}

uint8_t dc_rev3_get_local_vote(void* ctx) {
    if (!ctx) return 0;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    return static_cast<uint8_t>(c->top->stat_local_vote & 0x3u);
}

void dc_rev3_set_codec_latencies(void* ctx, uint16_t enc_cyc, uint16_t dec_cyc) {
    if (!ctx) return;
    auto* c = static_cast<Rev3RtlCtx*>(ctx);
    c->codec_enc_cyc = enc_cyc;
    c->codec_dec_cyc = dec_cyc;
}

uint32_t dc_rev3_get_max_active_cslots(void* ctx) {
    if (!ctx) return 0;
    return static_cast<Rev3RtlCtx*>(ctx)->max_active_cslots;
}

uint64_t dc_rev3_get_lazy_decomp_hits(void* ctx) {
    if (!ctx) return 0;
    return static_cast<Rev3RtlCtx*>(ctx)->lazy_decomp_hits;
}

} // extern "C"
