// =============================================================================
// mock_rtl_cosim.cpp — Reference/Mock Stage-1 RTL Co-Sim .so for Self-Testing
//
// Implements the exact C ABI defined in ../rtl_cosim_bridge.h (cosim_rtl_*)
// mimicking pc_hbm3e_ctrl_cap_bw.v (4-way PLRU 8KB MTC, K=32/K=16 zsmalloc
// same-class in-place vs cross-class O(1) reuse, pc_codec_lane_arbiter queuing,
// host_req_ready backpressure, and mode=00 Pass-Through) so the Stage-1 dlopen()
// bridge can be unit-tested end-to-end before swapping in %54's final Verilator
// 5.055 .so!
// =============================================================================
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "../rtl_cosim_bridge.h"

namespace {

struct MockMtc4Way {
    struct Set {
        uint64_t tag[4] = {0, 0, 0, 0};
        uint8_t valid[4] = {0, 0, 0, 0};
        uint8_t plru = 0;
    };
    Set sets[64];

    bool access(uint64_t key) {
        int s = static_cast<int>(key & 63ULL);
        uint64_t tg = key >> 6;
        Set &st = sets[s];
        for (int w = 0; w < 4; w++) {
            if (st.valid[w] && st.tag[w] == tg) {
                if (w == 0) st.plru = static_cast<uint8_t>((st.plru | 1) | 2);
                else if (w == 1) st.plru = static_cast<uint8_t>((st.plru | 1) & ~2);
                else if (w == 2) st.plru = static_cast<uint8_t>((st.plru & ~1) | 4);
                else st.plru = static_cast<uint8_t>((st.plru & ~1) & ~4);
                return true;
            }
        }
        int v = -1;
        for (int w = 0; w < 4; w++) if (!st.valid[w]) { v = w; break; }
        if (v < 0) v = ((st.plru & 1) == 0) ? (((st.plru & 2) == 0) ? 0 : 1) : (((st.plru & 4) == 0) ? 2 : 3);
        st.valid[v] = 1;
        st.tag[v] = tg;
        if (v == 0) st.plru = static_cast<uint8_t>((st.plru | 1) | 2);
        else if (v == 1) st.plru = static_cast<uint8_t>((st.plru | 1) & ~2);
        else if (v == 2) st.plru = static_cast<uint8_t>((st.plru & ~1) | 4);
        else st.plru = static_cast<uint8_t>((st.plru & ~1) & ~4);
        return false;
    }
};

struct MockPcRtl {
    MockMtc4Way mtc;
    std::unordered_map<uint64_t, uint8_t> blk_class; // Tracks K=32 / K=16 zsmalloc class per logical block
    uint64_t ctrl_free_cyc = 0;
    uint64_t arb_free_cyc = 0;
};

struct MockRtlCtx {
    int n_pcs = 32;
    int mode_init = COSIM_MODE_4KB;
    int cfg_pt_all = 0;
    double clk_ghz = 1.20;
    uint64_t seed = 0;
    std::vector<MockPcRtl> pcs;
};

static inline uint8_t size_to_zsmalloc_class(uint16_t bursts, uint8_t mode) {
    if (mode == COSIM_MODE_512B) {
        // K=16 Exact [1..16] bursts
        uint16_t b = std::max<uint16_t>(1, std::min<uint16_t>(16, bursts));
        return static_cast<uint8_t>(b - 1);
    }
    // K=32 Uniform 4-burst [128B] classes (4, 8, 12, ..., 128 bursts)
    uint16_t b = std::max<uint16_t>(1, std::min<uint16_t>(128, bursts));
    return static_cast<uint8_t>((b - 1) / 4);
}

static inline uint16_t class_to_slot_bursts(uint8_t cls, uint8_t mode) {
    if (mode == COSIM_MODE_512B) return static_cast<uint16_t>(cls + 1);
    return static_cast<uint16_t>((cls + 1) * 4);
}

} // namespace

extern "C" {

const char *cosim_rtl_version(void) {
    return "mock_rtl_cosim_v1.0 (reference ABI stub; swap with %54 Verilator 5.055 .so)";
}

void *cosim_rtl_create(int n_pcs, int mode_init, int cfg_passthrough_all, double ctrl_clk_ghz, uint64_t seed) {
    auto *ctx = new MockRtlCtx();
    ctx->n_pcs = std::max(1, n_pcs);
    ctx->mode_init = mode_init;
    ctx->cfg_pt_all = cfg_passthrough_all;
    ctx->clk_ghz = (ctrl_clk_ghz > 0.01) ? ctrl_clk_ghz : 1.20;
    ctx->seed = seed;
    ctx->pcs.resize(static_cast<size_t>(ctx->n_pcs));
    return ctx;
}

void cosim_rtl_destroy(void *vctx) {
    delete static_cast<MockRtlCtx *>(vctx);
}

void cosim_rtl_reset(void *vctx) {
    auto *ctx = static_cast<MockRtlCtx *>(vctx);
    if (!ctx) return;
    for (auto &pc : ctx->pcs) {
        pc = MockPcRtl{};
    }
}

int cosim_rtl_submit_txn(void *vctx, const CosimRtlTxnReq *req, CosimRtlTxnResp *resp) {
    if (!vctx || !req || !resp) return -1;
    auto *ctx = static_cast<MockRtlCtx *>(vctx);
    MockPcRtl &pc = ctx->pcs[req->pc_id % static_cast<uint32_t>(ctx->n_pcs)];
    std::memset(resp, 0, sizeof(CosimRtlTxnResp));

    uint8_t eff_mode = (ctx->cfg_pt_all || req->cfg_passthrough) ? COSIM_MODE_PASSTHROUGH : req->mode;

    // 1) Consumer Pass-Through (mode=00): 1-cycle raw mux bypass, codec_clk_en=0, zero MTC/BTT!
    if (eff_mode == COSIM_MODE_PASSTHROUGH) {
        uint64_t st = std::max(req->arr_cycle, pc.ctrl_free_cyc);
        uint32_t bp = static_cast<uint32_t>(std::min<uint64_t>(255, st - req->arr_cycle));
        uint32_t bursts = std::max<uint32_t>(1, req->pt_bursts ? req->pt_bursts : 2);
        pc.ctrl_free_cyc = st + bursts;
        resp->passthrough = 1;
        resp->mtc_hit = 0;
        resp->bypass = 1;
        resp->ctrl_queue_cycles = 1;
        resp->backpressure_stalls = static_cast<uint8_t>(bp);
        resp->dram_cmd_bursts = bursts;
        resp->total_rtl_cycles = 1 + bp + bursts;
        resp->status = 0;
        return 0;
    }

    // 2) Compressed Tier-B K=32 / K=16 zsmalloc controller path
    uint64_t blk_key = (eff_mode == COSIM_MODE_4KB) ? (req->blk_addr >> 3) : req->blk_addr;
    uint64_t btt_line = blk_key >> 3;

    // Host request acceptance + backpressure
    uint64_t st = std::max(req->arr_cycle, pc.ctrl_free_cyc);
    uint32_t bp = static_cast<uint32_t>(std::min<uint64_t>(255, st - req->arr_cycle));

    // 4-way PLRU MTC lookup (2 ctrl cycles hit, 4 ctrl cycles miss setup + BTT fetch)
    bool hit = pc.mtc.access(btt_line);
    uint32_t mtc_cyc = hit ? 2 : 4;

    // K=32 / K=16 zsmalloc size-class & same-class in-place vs cross-class O(1) reuse!
    uint16_t max_b = (eff_mode == COSIM_MODE_4KB) ? 128 : 16;
    uint16_t raw_b = std::max<uint16_t>(1, std::min<uint16_t>(max_b, req->comp_bursts_hint ? req->comp_bursts_hint : max_b));
    uint8_t cls = size_to_zsmalloc_class(raw_b, eff_mode);
    uint16_t slot_b = class_to_slot_bursts(cls, eff_mode);
    uint8_t is_bypass = (raw_b >= (eff_mode == COSIM_MODE_4KB ? 127 : 16)) ? 1 : 0;

    uint8_t is_inplace = 0;
    uint8_t is_cross = 0;
    if (req->is_wr) {
        auto it = pc.blk_class.find(blk_key);
        if (it != pc.blk_class.end()) {
            if (it->second == cls) is_inplace = 1;
            else { is_cross = 1; it->second = cls; }
        } else {
            pc.blk_class[blk_key] = cls;
        }
    }

    // pc_codec_lane_arbiter queuing + real U0_K2_1L codec pipeline (294 cyc parallel @ 0.70V = ~252 ctrl cyc)
    uint64_t arb_in = st + 2 + mtc_cyc;
    uint64_t arb_st = std::max(arb_in, pc.arb_free_cyc);
    uint32_t arb_wait = static_cast<uint32_t>(arb_st - arb_in);
    uint32_t codec_pipe = is_bypass ? 4 : ((eff_mode == COSIM_MODE_4KB) ? 166 : 166); // critical-word-first U0 @ 0.70V
    uint32_t beat_svc = std::max<uint32_t>(1, (eff_mode == COSIM_MODE_4KB) ? (slot_b / 2) : slot_b);
    pc.arb_free_cyc = arb_st + beat_svc;
    pc.ctrl_free_cyc = st + std::max<uint32_t>(2, beat_svc / 2);

    resp->passthrough = 0;
    resp->mtc_hit = hit ? 1 : 0;
    resp->bypass = is_bypass;
    resp->inplace = is_inplace;
    resp->cross_class_realloc = is_cross;
    resp->zsmalloc_class = cls;
    resp->backpressure_stalls = static_cast<uint8_t>(bp);
    resp->ctrl_queue_cycles = 2;
    resp->mtc_btt_cycles = mtc_cyc;
    resp->codec_arb_cycles = arb_wait + codec_pipe;
    resp->dram_cmd_bursts = raw_b;
    resp->total_rtl_cycles = bp + 2 + mtc_cyc + arb_wait + codec_pipe;
    resp->status = 0;
    return 0;
}

} // extern "C"
