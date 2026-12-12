//==============================================================================
// Final Stage-1 Closed-Loop Verilator 5.055 C Shared Library
// Implements `cosim_stage1_abi.h` (`libhbm_final_rtl_cosim.so`)
//==============================================================================

#include "cosim_stage1_abi.h"
#include "Vcosim_pc_subsys_top.h"
#include "verilated.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

// Exact 5-Design Pareto Default Compressed Bursts (4KB / 512B)
static const uint8_t MODEL_COMP_4K[5]  = {67, 63, 57, 50, 47}; // U0, D1, D2, D3, D5
static const uint8_t MODEL_COMP_512[5] = { 9,  8,  8,  7,  7};

// Registered HBM3E BL8 Channel Model (exact 1-cycle synchronous Verilog parity!)
struct HbmChannelModel {
    std::unordered_map<uint32_t, std::array<uint32_t, 8>> mem;
    bool     act = false;
    bool     wr = false;
    uint32_t addr = 0;
    uint8_t  rem = 0;
    int      lat_cnt = 0;

    // Registered pin outputs presented to DUT BEFORE posedge clk
    uint8_t  cmd_ready = 1;
    uint8_t  wdata_ready = 0;
    uint8_t  rdata_valid = 0;
    uint32_t rdata[8] = {0};

    void reset() {
        act = false; wr = false; addr = 0; rem = 0; lat_cnt = 0;
        cmd_ready = 1; wdata_ready = 0; rdata_valid = 0;
        std::memset(rdata, 0, sizeof(rdata));
    }

    void drive_pins(rtl_sub_in_t& in) const {
        in.hbm_cmd_ready   = cmd_ready;
        in.hbm_wdata_ready = wdata_ready;
        in.hbm_rdata_valid = rdata_valid;
        std::memcpy(in.hbm_rdata, rdata, 32);
    }

    // Call AFTER capturing pre-edge DUT outputs & ticking clock (mirrors always @(posedge clk)!)
    void on_posedge(const rtl_sub_out_t& pre_out, int extra_rd_lat, int extra_wr_lat) {
        if (!act) {
            wdata_ready = 0;
            rdata_valid = 0;
            if (pre_out.hbm_cmd_valid && cmd_ready) {
                act  = true;
                wr   = (pre_out.hbm_cmd_wr != 0);
                addr = pre_out.hbm_cmd_addr;
                rem  = pre_out.hbm_cmd_bursts ? pre_out.hbm_cmd_bursts : 1;
                lat_cnt = wr ? extra_wr_lat : extra_rd_lat;
                cmd_ready = 0;
                if (lat_cnt == 0) {
                    if (!wr) {
                        rdata_valid = 1;
                        auto it = mem.find(addr);
                        if (it != mem.end()) std::memcpy(rdata, it->second.data(), 32);
                        else                 std::memset(rdata, 0, 32);
                    } else {
                        wdata_ready = 1;
                    }
                }
            } else {
                cmd_ready = 1;
            }
        } else if (lat_cnt > 0) {
            lat_cnt--;
            if (lat_cnt == 0) {
                if (!wr) {
                    rdata_valid = 1;
                    auto it = mem.find(addr);
                    if (it != mem.end()) std::memcpy(rdata, it->second.data(), 32);
                    else                 std::memset(rdata, 0, 32);
                } else {
                    wdata_ready = 1;
                }
            }
        } else if (wr) {
            if (pre_out.hbm_wdata_valid && wdata_ready) {
                std::array<uint32_t, 8> w;
                std::memcpy(w.data(), pre_out.hbm_wdata, 32);
                mem[addr] = w;
                if (rem <= 1) {
                    act = false; wdata_ready = 0; cmd_ready = 1;
                } else {
                    addr++; rem--;
                }
            }
        } else {
            if (rdata_valid && pre_out.hbm_rdata_ready) {
                if (rem <= 1) {
                    act = false; rdata_valid = 0; cmd_ready = 1;
                } else {
                    addr++; rem--;
                    auto it = mem.find(addr);
                    if (it != mem.end()) std::memcpy(rdata, it->second.data(), 32);
                    else                 std::memset(rdata, 0, 32);
                }
            }
        }
    }
};

struct rtl_pc_handle {
    Vcosim_pc_subsys_top* dut = nullptr;
    int      model_id = 0;
    int      regime_mode = 1;
    int      n_way = 1;
    uint64_t seed = 0;
    uint32_t btt_base = 0x0800000;
    uint16_t slab_base = 4;
    uint8_t  cfg_passthrough_all = 0;
    uint8_t  cfg_dyn_en = 1;
    uint8_t  cfg_dyn_4k = 67;
    uint8_t  cfg_dyn_512 = 9;
    uint64_t cycle = 0;

    HbmChannelModel hbm[2];
    rtl_pc_in_t     cur_in   = {};
    rtl_pc_out_t    last_out = {};

    FILE* stim_fp = nullptr;
    FILE* exp_fp  = nullptr;
    int   trace_sub_id = 0;
};

static inline void copy_w8_to_vl(const uint32_t src[8], VlWide<8>& dst) {
    for (int i = 0; i < 8; ++i) dst[i] = src[i];
}
static inline void copy_vl_to_w8(const VlWide<8>& src, uint32_t dst[8]) {
    for (int i = 0; i < 8; ++i) dst[i] = src[i];
}

// =============================================================================
// Fixed-Width Pure-Hex $readmemh Vector Writers (Zero Comments -> Direct $readmemh!)
//
// stimulus.hex (592 bits = 148 hex digits / line, MSB -> LSB):
//   [591:576] 16b: {6'd0, rst_n[9], csr_we[8], csr_idx[7:5], csr_mode[4:3], csr_tier_b[2], csr_valid[1], cfg_pt_all[0]}
//   [575:552] 24b: {3'd0, csr_base[20:0]}
//   [551:528] 24b: {3'd0, csr_mask[20:0]}
//   [527:512] 16b: {3'd0, host_req_valid[12], host_req_wr[11], host_req_user_ovr[10], host_req_user_mode[9:8], host_req_pt_bursts[7:0]}
//   [511:488] 24b: {3'd0, host_req_blk_addr[20:0]}
//   [487:480]  8b: {3'd0, host_wdata_valid[4], host_rdata_ready[3], hbm_cmd_ready[2], hbm_wdata_ready[1], hbm_rdata_valid[0]}
//   [479:464] 16b: {cfg_dyn_en[15], 7'd0, cfg_dyn_4k[7:0]}  (or 8b dyn_4k + 8b dyn_512 packed!)
//   [463:456]  8b: cfg_dyn_512[7:0] (Wait -> keep exact 592b = 16+24+24+16+24+8+256+256? Check sum!)
//   Exact sum: 16+24+24+16+24+8+16+256+256 = 640 bits (160 hex digits)!
//   Let's use EXACT 640 bits (160 hex digits) for stimulus.hex & 576 bits (144 hex digits) for golden_expected.hex!
// =============================================================================
static void write_readmemh_vectors(FILE* sfp, FILE* efp, const rtl_pc_in_t& in, const rtl_pc_out_t& out, int s) {
    const auto& si = in.sub[s];
    const auto& so = out.sub[s];

    // stimulus.hex: 640 bits = 160 hex chars (MSB -> LSB):
    //   [639:624] 16b ctrl_in  = {6'd0, rst_n, csr_we, csr_idx[2:0], csr_mode[1:0], csr_tier_b, csr_valid, cfg_pt_all}
    //   [623:600] 24b csr_base = {3'd0, csr_base[20:0]}
    //   [599:576] 24b csr_mask = {3'd0, csr_mask[20:0]}
    //   [575:560] 16b req_in   = {3'd0, req_v, req_wr, req_ovr, req_umode[1:0], req_ptb[7:0]}
    //   [559:536] 24b req_blk  = {3'd0, req_blk[20:0]}
    //   [535:528]  8b hs_in    = {2'd0, cfg_dyn_en, wd_v, rd_rdy, hbm_cr, hbm_wr, hbm_rv}
    //   [527:512] 16b dyn_cfg  = {cfg_dyn_4k[7:0], cfg_dyn_512[7:0]}
    //   [511:256] 256b host_wdata
    //   [255:  0] 256b hbm_rdata
    uint16_t ctrl_in = ((in.rst_n & 1U) << 9) | ((in.csr_we & 1U) << 8) | ((in.csr_idx & 7U) << 5)
                     | ((in.csr_mode & 3U) << 3) | ((in.csr_tier_b & 1U) << 2) | ((in.csr_valid & 1U) << 1)
                     | (in.cfg_passthrough_all & 1U);
    uint16_t req_in  = ((si.host_req_valid & 1U) << 12) | ((si.host_req_wr & 1U) << 11)
                     | ((si.host_req_user_ovr & 1U) << 10) | ((si.host_req_user_mode & 3U) << 8)
                     | (si.host_req_pt_bursts & 0xFFU);
    uint8_t  hs_in   = ((in.cfg_dyn_en & 1U) << 5) | ((si.host_wdata_valid & 1U) << 4)
                     | ((si.host_rdata_ready & 1U) << 3) | ((si.hbm_cmd_ready & 1U) << 2)
                     | ((si.hbm_wdata_ready & 1U) << 1) | (si.hbm_rdata_valid & 1U);
    uint16_t dyn_cfg = (uint16_t(in.cfg_dyn_4k) << 8) | uint16_t(in.cfg_dyn_512);

    std::fprintf(sfp, "%04x%06x%06x%04x%06x%02x%04x",
                 ctrl_in, in.csr_base & 0x1FFFFF, in.csr_mask & 0x1FFFFF,
                 req_in, si.host_req_blk_addr & 0x1FFFFF, hs_in, dyn_cfg);
    for (int w = 7; w >= 0; --w) std::fprintf(sfp, "%08x", si.host_wdata[w]);
    for (int w = 7; w >= 0; --w) std::fprintf(sfp, "%08x", si.hbm_rdata[w]);
    std::fputc('\n', sfp);

    // golden_expected.hex: 576 bits = 144 hex chars (MSB -> LSB):
    //   [575:540] 36b exp_flags:
    //     35:req_r 34:wd_r 33:rd_v 32:rd_last 31:resp_v 30:resp_wr 29:28:resp_mode 27:resp_pt
    //     26:resp_hit 25:resp_bp 24:resp_inp 23:16:resp_b 15:hbm_cv 14:hbm_cw 13:6:hbm_cb
    //      5:hbm_wv  4:hbm_wl  3:hbm_rr  2:clk_en  1:avfs_alrt  0:cmp_req
    //   [539:512] 28b exp_hbm_addr = {3'd0, hbm_cmd_addr[24:0]}
    //   [511:256] 256b exp_host_rdata
    //   [255:  0] 256b exp_hbm_wdata
    uint64_t exp_flags =
        ((uint64_t)(so.host_req_ready & 1U)        << 35) |
        ((uint64_t)(so.host_wdata_ready & 1U)      << 34) |
        ((uint64_t)(so.host_rdata_valid & 1U)      << 33) |
        ((uint64_t)(so.host_rdata_last & 1U)       << 32) |
        ((uint64_t)(so.host_resp_valid & 1U)       << 31) |
        ((uint64_t)(so.host_resp_wr & 1U)          << 30) |
        ((uint64_t)(so.host_resp_mode & 3U)        << 28) |
        ((uint64_t)(so.host_resp_passthrough & 1U) << 27) |
        ((uint64_t)(so.host_resp_mtc_hit & 1U)     << 26) |
        ((uint64_t)(so.host_resp_bypass & 1U)      << 25) |
        ((uint64_t)(so.host_resp_inplace & 1U)     << 24) |
        ((uint64_t)(so.host_resp_bursts & 0xFFU)   << 16) |
        ((uint64_t)(so.hbm_cmd_valid & 1U)         << 15) |
        ((uint64_t)(so.hbm_cmd_wr & 1U)            << 14) |
        ((uint64_t)(so.hbm_cmd_bursts & 0xFFU)     <<  6) |
        ((uint64_t)(so.hbm_wdata_valid & 1U)       <<  5) |
        ((uint64_t)(so.hbm_wdata_last & 1U)        <<  4) |
        ((uint64_t)(so.hbm_rdata_ready & 1U)       <<  3) |
        ((uint64_t)(so.codec_clk_en & 1U)          <<  2) |
        ((uint64_t)(so.avfs_alert & 1U)            <<  1) |
        ((uint64_t)(so.compact_req & 1U)           <<  0);

    std::fprintf(efp, "%09llx%07x", (unsigned long long)exp_flags, so.hbm_cmd_addr & 0x1FFFFFF);
    for (int w = 7; w >= 0; --w) std::fprintf(efp, "%08x", so.host_rdata[w]);
    for (int w = 7; w >= 0; --w) std::fprintf(efp, "%08x", so.hbm_wdata[w]);
    std::fputc('\n', efp);
}

static void capture_outputs(const Vcosim_pc_subsys_top* d, uint64_t cyc, rtl_pc_out_t& out) {
    out.cycle              = cyc;
    out.avfs_alert_any     = d->avfs_alert_any;
    out.compact_req_any    = d->compact_req_any;
    out.codec_clk_en_any   = d->codec_clk_en_any;
    out.glue_routed_sub    = d->glue_routed_sub;
    out.glue_resp_valid    = d->glue_host_resp_valid;
    out.glue_resp_sub_id   = d->glue_host_resp_sub_id;
    out.glue_hbm_arb_valid = d->glue_hbm_arb_valid;
    out.glue_hbm_arb_sub_id= d->glue_hbm_arb_sub_id;
    out.glue_hbm_cmd_grant = d->glue_hbm_cmd_grant;

    auto& s0 = out.sub[0];
    s0.host_req_ready        = d->s0_host_req_ready;
    s0.host_wdata_ready      = d->s0_host_wdata_ready;
    s0.host_rdata_valid      = d->s0_host_rdata_valid;
    s0.host_rdata_last       = d->s0_host_rdata_last;
    copy_vl_to_w8(d->s0_host_rdata, s0.host_rdata);
    s0.host_resp_valid       = d->s0_host_resp_valid;
    s0.host_resp_wr          = d->s0_host_resp_wr;
    s0.host_resp_mode        = d->s0_host_resp_mode;
    s0.host_resp_mode4k      = d->s0_host_resp_mode4k;
    s0.host_resp_passthrough = d->s0_host_resp_passthrough;
    s0.host_resp_tier_b      = d->s0_host_resp_tier_b;
    s0.host_resp_mtc_hit     = d->s0_host_resp_mtc_hit;
    s0.host_resp_bypass      = d->s0_host_resp_bypass;
    s0.host_resp_inplace     = d->s0_host_resp_inplace;
    s0.host_resp_bursts      = d->s0_host_resp_bursts;
    s0.hbm_cmd_valid         = d->s0_hbm_cmd_valid;
    s0.hbm_cmd_wr            = d->s0_hbm_cmd_wr;
    s0.hbm_cmd_addr          = d->s0_hbm_cmd_addr;
    s0.hbm_cmd_bursts        = d->s0_hbm_cmd_bursts;
    s0.hbm_wdata_valid       = d->s0_hbm_wdata_valid;
    s0.hbm_wdata_last        = d->s0_hbm_wdata_last;
    copy_vl_to_w8(d->s0_hbm_wdata, s0.hbm_wdata);
    s0.hbm_rdata_ready       = d->s0_hbm_rdata_ready;
    s0.codec_clk_en          = d->s0_codec_clk_en;
    s0.avfs_alert            = d->s0_avfs_alert;
    s0.compact_req           = d->s0_compact_req;
    s0.compact_slab_id       = d->s0_compact_slab_id;
    s0.stat_active_slab      = d->s0_stat_active_slab;
    s0.stat_active_offset    = d->s0_stat_active_offset;
    s0.stat_dead_bursts      = d->s0_stat_dead_bursts;
    s0.stat_mtc_hits         = d->s0_stat_mtc_hits;
    s0.stat_mtc_misses       = d->s0_stat_mtc_misses;
    s0.stat_pt_ops           = d->s0_stat_pt_ops;
    s0.mtc_sram_ce           = d->s0_mtc_ce;
    s0.buf_sram_ce           = d->s0_buf_ce;

    auto& s1 = out.sub[1];
    s1.host_req_ready        = d->s1_host_req_ready;
    s1.host_wdata_ready      = d->s1_host_wdata_ready;
    s1.host_rdata_valid      = d->s1_host_rdata_valid;
    s1.host_rdata_last       = d->s1_host_rdata_last;
    copy_vl_to_w8(d->s1_host_rdata, s1.host_rdata);
    s1.host_resp_valid       = d->s1_host_resp_valid;
    s1.host_resp_wr          = d->s1_host_resp_wr;
    s1.host_resp_mode        = d->s1_host_resp_mode;
    s1.host_resp_mode4k      = d->s1_host_resp_mode4k;
    s1.host_resp_passthrough = d->s1_host_resp_passthrough;
    s1.host_resp_tier_b      = d->s1_host_resp_tier_b;
    s1.host_resp_mtc_hit     = d->s1_host_resp_mtc_hit;
    s1.host_resp_bypass      = d->s1_host_resp_bypass;
    s1.host_resp_inplace     = d->s1_host_resp_inplace;
    s1.host_resp_bursts      = d->s1_host_resp_bursts;
    s1.hbm_cmd_valid         = d->s1_hbm_cmd_valid;
    s1.hbm_cmd_wr            = d->s1_hbm_cmd_wr;
    s1.hbm_cmd_addr          = d->s1_hbm_cmd_addr;
    s1.hbm_cmd_bursts        = d->s1_hbm_cmd_bursts;
    s1.hbm_wdata_valid       = d->s1_hbm_wdata_valid;
    s1.hbm_wdata_last        = d->s1_hbm_wdata_last;
    copy_vl_to_w8(d->s1_hbm_wdata, s1.hbm_wdata);
    s1.hbm_rdata_ready       = d->s1_hbm_rdata_ready;
    s1.codec_clk_en          = d->s1_codec_clk_en;
    s1.avfs_alert            = d->s1_avfs_alert;
    s1.compact_req           = d->s1_compact_req;
    s1.compact_slab_id       = d->s1_compact_slab_id;
    s1.stat_active_slab      = d->s1_stat_active_slab;
    s1.stat_active_offset    = d->s1_stat_active_offset;
    s1.stat_dead_bursts      = d->s1_stat_dead_bursts;
    s1.stat_mtc_hits         = d->s1_stat_mtc_hits;
    s1.stat_mtc_misses       = d->s1_stat_mtc_misses;
    s1.stat_pt_ops           = d->s1_stat_pt_ops;
    s1.mtc_sram_ce           = d->s1_mtc_ce;
    s1.buf_sram_ce           = d->s1_buf_ce;
}

static void apply_inputs(Vcosim_pc_subsys_top* d, const rtl_pc_handle* h, const rtl_pc_in_t* in) {
    d->rst_n               = in->rst_n & 1U;
    d->cfg_n2_enable       = (h->n_way == 2) ? 1 : 0;
    d->csr_we              = in->csr_we & 1U;
    d->csr_idx             = in->csr_idx & 7U;
    d->csr_base            = in->csr_base & 0x1FFFFF;
    d->csr_mask            = in->csr_mask & 0x1FFFFF;
    d->csr_mode            = in->csr_mode & 3U;
    d->csr_tier_b          = in->csr_tier_b & 1U;
    d->csr_valid           = in->csr_valid & 1U;
    d->cfg_passthrough_all = in->cfg_passthrough_all & 1U;
    d->cfg_btt_base_burst  = h->btt_base & 0x1FFFFFF;
    d->cfg_slab_base_id    = h->slab_base & 0x3FFF;
    d->cfg_dyn_en          = in->cfg_dyn_en & 1U;
    d->cfg_dyn_4k          = in->cfg_dyn_4k;
    d->cfg_dyn_512         = in->cfg_dyn_512;

    d->glue_req_valid      = in->sub[0].host_req_valid & 1U;
    d->glue_req_blk_addr   = in->sub[0].host_req_blk_addr & 0x1FFFFF;

    d->s0_host_req_valid     = in->sub[0].host_req_valid & 1U;
    d->s0_host_req_wr        = in->sub[0].host_req_wr & 1U;
    d->s0_host_req_blk_addr  = in->sub[0].host_req_blk_addr & 0x1FFFFF;
    d->s0_host_req_user_ovr  = in->sub[0].host_req_user_ovr & 1U;
    d->s0_host_req_user_mode = in->sub[0].host_req_user_mode & 3U;
    d->s0_host_req_pt_bursts = in->sub[0].host_req_pt_bursts;
    d->s0_host_wdata_valid   = in->sub[0].host_wdata_valid & 1U;
    copy_w8_to_vl(in->sub[0].host_wdata, d->s0_host_wdata);
    d->s0_host_rdata_ready   = in->sub[0].host_rdata_ready & 1U;
    d->s0_hbm_cmd_ready      = in->sub[0].hbm_cmd_ready & 1U;
    d->s0_hbm_wdata_ready    = in->sub[0].hbm_wdata_ready & 1U;
    d->s0_hbm_rdata_valid    = in->sub[0].hbm_rdata_valid & 1U;
    copy_w8_to_vl(in->sub[0].hbm_rdata, d->s0_hbm_rdata);

    d->s1_host_req_valid     = in->sub[1].host_req_valid & 1U;
    d->s1_host_req_wr        = in->sub[1].host_req_wr & 1U;
    d->s1_host_req_blk_addr  = in->sub[1].host_req_blk_addr & 0x1FFFFF;
    d->s1_host_req_user_ovr  = in->sub[1].host_req_user_ovr & 1U;
    d->s1_host_req_user_mode = in->sub[1].host_req_user_mode & 3U;
    d->s1_host_req_pt_bursts = in->sub[1].host_req_pt_bursts;
    d->s1_host_wdata_valid   = in->sub[1].host_wdata_valid & 1U;
    copy_w8_to_vl(in->sub[1].host_wdata, d->s1_host_wdata);
    d->s1_host_rdata_ready   = in->sub[1].host_rdata_ready & 1U;
    d->s1_hbm_cmd_ready      = in->sub[1].hbm_cmd_ready & 1U;
    d->s1_hbm_wdata_ready    = in->sub[1].hbm_wdata_ready & 1U;
    d->s1_hbm_rdata_valid    = in->sub[1].hbm_rdata_valid & 1U;
    copy_w8_to_vl(in->sub[1].hbm_rdata, d->s1_hbm_rdata);
}

extern "C" {

rtl_pc_t* rtl_pc_create(int model_id, int regime_mode, int n_way, uint64_t seed) {
    auto* h = new rtl_pc_handle();
    h->dut = new Vcosim_pc_subsys_top();
    h->model_id    = (model_id >= 0 && model_id < 5) ? model_id : 0;
    h->regime_mode = (regime_mode == 2) ? 2 : 1;
    h->n_way       = (n_way >= 2 || h->regime_mode == 2) ? 2 : 1;
    h->seed        = seed;
    h->cfg_dyn_en  = 1;
    h->cfg_dyn_4k  = MODEL_COMP_4K[h->model_id];
    h->cfg_dyn_512 = MODEL_COMP_512[h->model_id];
    h->dut->clk    = 0;
    rtl_pc_reset(h, 0);
    return h;
}

void rtl_pc_destroy(rtl_pc_t* h) {
    if (!h) return;
    rtl_pc_trace_close(h);
    delete h->dut;
    delete h;
}

void rtl_pc_tick(rtl_pc_t* h, const rtl_pc_in_t* in, rtl_pc_out_t* out) {
    auto* d = h->dut;
    apply_inputs(d, h, in);
    d->clk = 1; d->eval();
    d->clk = 0; d->eval();
    h->cycle++;

    rtl_pc_out_t local_out;
    capture_outputs(d, h->cycle, local_out);
    h->last_out = local_out;
    if (out) *out = local_out;

    if (h->stim_fp && h->exp_fp) {
        write_readmemh_vectors(h->stim_fp, h->exp_fp, *in, local_out, h->trace_sub_id);
    }
}

void rtl_pc_reset(rtl_pc_t* h, uint8_t cfg_passthrough_all) {
    h->hbm[0].reset();
    h->hbm[1].reset();
    h->cfg_passthrough_all = cfg_passthrough_all & 1U;
    std::memset(&h->cur_in, 0, sizeof(h->cur_in));
    h->cur_in.cfg_passthrough_all = h->cfg_passthrough_all;
    h->cur_in.cfg_dyn_en  = h->cfg_dyn_en;
    h->cur_in.cfg_dyn_4k  = h->cfg_dyn_4k;
    h->cur_in.cfg_dyn_512 = h->cfg_dyn_512;
    h->hbm[0].drive_pins(h->cur_in.sub[0]);
    h->hbm[1].drive_pins(h->cur_in.sub[1]);
    h->cur_in.sub[0].host_rdata_ready = 1;
    h->cur_in.sub[1].host_rdata_ready = 1;
    h->cur_in.rst_n = 0;
    for (int i = 0; i < 8; ++i) rtl_pc_tick(h, &h->cur_in, nullptr);
    h->cur_in.rst_n = 1;
    for (int i = 0; i < 3; ++i) rtl_pc_tick(h, &h->cur_in, nullptr);
}

void rtl_pc_prog_rmt(rtl_pc_t* h, uint8_t idx, uint32_t base, uint32_t mask,
                     uint8_t mode, uint8_t tier_b, uint8_t valid) {
    h->cur_in.rst_n      = 1;
    h->cur_in.csr_we     = 1;
    h->cur_in.csr_idx    = idx & 7U;
    h->cur_in.csr_base   = base & 0x1FFFFF;
    h->cur_in.csr_mask   = mask & 0x1FFFFF;
    h->cur_in.csr_mode   = mode & 3U;
    h->cur_in.csr_tier_b = tier_b & 1U;
    h->cur_in.csr_valid  = valid & 1U;
    rtl_pc_tick(h, &h->cur_in, nullptr);
    h->cur_in.csr_we = 0;
}

void rtl_pc_set_passthrough_all(rtl_pc_t* h, uint8_t en) {
    h->cfg_passthrough_all = en & 1U;
    h->cur_in.cfg_passthrough_all = h->cfg_passthrough_all;
}

void rtl_pc_set_dyn_comp(rtl_pc_t* h, uint8_t en, uint8_t comp_4k, uint8_t comp_512) {
    h->cfg_dyn_en  = en & 1U;
    h->cfg_dyn_4k  = comp_4k;
    h->cfg_dyn_512 = comp_512;
    h->cur_in.cfg_dyn_en  = h->cfg_dyn_en;
    h->cur_in.cfg_dyn_4k  = comp_4k;
    h->cur_in.cfg_dyn_512 = comp_512;
}

int rtl_pc_exec_txn(rtl_pc_t* h, int sub_id, uint8_t wr, uint32_t blk_addr,
                    uint8_t n_beats, uint8_t user_ovr, uint8_t user_mode,
                    const uint32_t* wdata_8w_per_beat, uint32_t* rdata_8w_per_beat,
                    int hbm_extra_rd_lat_cyc, int hbm_extra_wr_lat_cyc,
                    rtl_pc_txn_res_t* res) {
    int s = (sub_id >= 1 && h->n_way == 2) ? 1 : 0;
    auto& in = h->cur_in;
    auto& si = in.sub[s];
    rtl_pc_txn_res_t r = {};

    // Helper: advance 1 full cycle with exact registered HBM channel timing!
    auto step_with_hbm = [&]() {
        // 1. Present registered HBM outputs to DUT inputs
        h->hbm[s].drive_pins(si);
        // 2. Evaluate combinational DUT outputs BEFORE rising edge so HBM & host see exact pre-edge handshakes!
        apply_inputs(h->dut, h, &in);
        h->dut->eval();
        rtl_pc_out_t pre_out;
        capture_outputs(h->dut, h->cycle, pre_out);
        // 3. Tick rising+falling clock edge (also records exact stimulus + post-edge golden!)
        rtl_pc_tick(h, &in, nullptr);
        // 4. Advance HBM model on that same posedge using pre-edge DUT outputs!
        if (pre_out.sub[s].hbm_cmd_valid && si.hbm_cmd_ready) {
            r.hbm_cmds++;
            r.hbm_bursts += pre_out.sub[s].hbm_cmd_bursts;
        }
        h->hbm[s].on_posedge(pre_out.sub[s], hbm_extra_rd_lat_cyc, hbm_extra_wr_lat_cyc);
        return pre_out.sub[s];
    };

    // Wait for host_req_ready
    int wd = 0;
    while (!h->last_out.sub[s].host_req_ready && wd < 2000) {
        si.host_req_valid = 0; si.host_wdata_valid = 0; si.host_rdata_ready = 1;
        step_with_hbm();
        wd++;
    }
    if (wd >= 2000) { r.timed_out = 1; if (res) *res = r; return -1; }

    // Issue request
    uint64_t t0 = h->cycle;
    si.host_req_valid     = 1;
    si.host_req_wr        = wr & 1U;
    si.host_req_blk_addr  = blk_addr & 0x1FFFFF;
    si.host_req_user_ovr  = user_ovr & 1U;
    si.host_req_user_mode = user_mode & 3U;
    si.host_req_pt_bursts = n_beats;
    si.host_wdata_valid   = 0;
    si.host_rdata_ready   = 1;
    step_with_hbm();
    si.host_req_valid = 0;

    int wi = 0, ri = 0;
    for (int cyc = 0; cyc < 4000; ++cyc) {
        if (wr && wi < n_beats) {
            si.host_wdata_valid = 1;
            if (wdata_8w_per_beat) std::memcpy(si.host_wdata, wdata_8w_per_beat + wi * 8, 32);
            else                   std::memset(si.host_wdata, 0, 32);
        } else {
            si.host_wdata_valid = 0;
        }
        auto pre = step_with_hbm();
        auto post = h->last_out.sub[s];

        if (post.codec_clk_en) r.codec_clk_en_cycles++;
        if (si.host_wdata_valid && pre.host_wdata_ready) wi++;
        if (!wr && pre.host_rdata_valid && si.host_rdata_ready) {
            if (rdata_8w_per_beat && ri < n_beats) std::memcpy(rdata_8w_per_beat + ri * 8, pre.host_rdata, 32);
            ri++;
        }
        if (post.host_resp_valid) {
            // Capture final read beat if simultaneous with host_resp_valid
            r.rtl_cycles       = (uint32_t)(h->cycle - t0);
            r.resp_mode        = post.host_resp_mode;
            r.resp_passthrough = post.host_resp_passthrough;
            r.mtc_hit          = post.host_resp_mtc_hit;
            r.bypass           = post.host_resp_bypass;
            r.inplace          = post.host_resp_inplace;
            r.resp_bursts      = post.host_resp_bursts;
            si.host_wdata_valid = 0;
            if (res) *res = r;
            return 0;
        }
    }
    si.host_wdata_valid = 0;
    r.timed_out = 1;
    if (res) *res = r;
    return -1;
}

int rtl_pc_trace_open_readmemh(rtl_pc_t* h, const char* stim_hex_path,
                               const char* exp_hex_path, int sub_id_to_record) {
    rtl_pc_trace_close(h);
    h->stim_fp = std::fopen(stim_hex_path, "w");
    h->exp_fp  = std::fopen(exp_hex_path, "w");
    if (!h->stim_fp || !h->exp_fp) { rtl_pc_trace_close(h); return -1; }
    h->trace_sub_id = (sub_id_to_record >= 1 && h->n_way == 2) ? 1 : 0;
    return 0;
}

void rtl_pc_trace_close(rtl_pc_t* h) {
    if (!h) return;
    if (h->stim_fp) { std::fclose(h->stim_fp); h->stim_fp = nullptr; }
    if (h->exp_fp)  { std::fclose(h->exp_fp);  h->exp_fp  = nullptr; }
}

uint64_t rtl_pc_get_cycles(const rtl_pc_t* h) {
    return h ? h->cycle : 0ULL;
}

} // extern "C"
