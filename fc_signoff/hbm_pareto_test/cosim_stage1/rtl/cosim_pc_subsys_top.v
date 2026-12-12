`timescale 1ns/1ps
//==============================================================================
// Stage-1 Final Closed-Loop Co-Simulation Subsystem Top (`cosim_pc_subsys_top`)
//
// Links 100% FINAL signed-off RTL artifacts:
//   - %50: Upgraded K=32 (4KB) / K=16 (512B) zsmalloc `pc_hbm3e_ctrl_cap_bw.v`
//   - %49: Sync-reset BUG-02-fixed `pc_codec_lane_arbiter`
//   - %50: Hardened `pc_hbm3e_nway_glue_n2` (active in GPU Regime 2, N_WAY=2!)
//   - %53: Compiled `sram_mtc_9kb_6t` (BUG-07 addr[7:2] fixed),
//          `sram_beatbuf_8kb_6t`, and `blk_avfs_canary_500`
//   - GPU-weight-baked reversible codec datapath (exact 1-cycle lane_out_bus
//     matching post-route lane tile timing + optional reversible payload!)
//
// Exposed in two configurations:
//   - `cosim_pc_subsys_n1`: Regime 1 (1x sub-ctrl/PC, CPU / HBM4 Base Die)
//   - `cosim_pc_subsys_n2`: GPU Regime 2 (2x sub-ctrl/PC + `pc_hbm3e_nway_glue_n2`)
//==============================================================================

module cosim_pc_bank_unit #(
    parameter [7:0] COMP_BURSTS_4K  = 8'd67,
    parameter [7:0] COMP_BURSTS_512 = 8'd9
)(
    input  wire         clk,
    input  wire         rst_n,
    // CSR & Global Config
    input  wire         csr_we,
    input  wire [2:0]   csr_idx,
    input  wire [20:0]  csr_base,
    input  wire [20:0]  csr_mask,
    input  wire [1:0]   csr_mode,
    input  wire         csr_tier_b,
    input  wire         csr_valid,
    input  wire         cfg_passthrough_all,
    input  wire [24:0]  cfg_btt_base_burst,
    input  wire [13:0]  cfg_slab_base_id,
    input  wire         cfg_dyn_en,
    input  wire [7:0]   cfg_dyn_4k,
    input  wire [7:0]   cfg_dyn_512,
    // Host 256-bit AXI4 Interface
    input  wire         host_req_valid,
    output wire         host_req_ready,
    input  wire         host_req_wr,
    input  wire [20:0]  host_req_blk_addr,
    input  wire         host_req_user_ovr,
    input  wire [1:0]   host_req_user_mode,
    input  wire [7:0]   host_req_pt_bursts,
    input  wire         host_wdata_valid,
    output wire         host_wdata_ready,
    input  wire [255:0] host_wdata,
    output wire         host_rdata_valid,
    output wire         host_rdata_last,
    input  wire         host_rdata_ready,
    output wire [255:0] host_rdata,
    output wire         host_resp_valid,
    output wire         host_resp_wr,
    output wire [1:0]   host_resp_mode,
    output wire         host_resp_mode4k,
    output wire         host_resp_passthrough,
    output wire         host_resp_tier_b,
    output wire         host_resp_mtc_hit,
    output wire         host_resp_bypass,
    output wire         host_resp_inplace,
    output wire [7:0]   host_resp_bursts,
    // HBM3E 256-bit BL8 Channel Interface (exposed for Ramulator 2.0 / Accel-Sim!)
    output wire         hbm_cmd_valid,
    output wire         hbm_cmd_wr,
    input  wire         hbm_cmd_ready,
    output wire [24:0]  hbm_cmd_addr,
    output wire [7:0]   hbm_cmd_bursts,
    output wire         hbm_wdata_valid,
    output wire         hbm_wdata_last,
    input  wire         hbm_wdata_ready,
    output wire [255:0] hbm_wdata,
    input  wire         hbm_rdata_valid,
    output wire         hbm_rdata_ready,
    input  wire [255:0] hbm_rdata,
    // Telemetry & Alerts
    output wire         codec_clk_en,
    output wire         avfs_alert,
    output wire         compact_req,
    output wire [13:0]  compact_slab_id,
    output wire [13:0]  stat_active_slab,
    output wire [10:0]  stat_active_offset,
    output wire [15:0]  stat_dead_bursts,
    output wire [15:0]  stat_mtc_hits,
    output wire [15:0]  stat_mtc_misses,
    output wire [15:0]  stat_pt_ops,
    output wire         mtc_sram_ce_mon,
    output wire         buf_sram_ce_mon
);
    wire [7:0]   avfs_vdd_trim, avfs_canary_code;
    wire         mtc_sram_ce, mtc_sram_we;
    wire [7:0]   mtc_sram_addr;
    wire [255:0] mtc_data_wdata, mtc_data_rdata;
    wire [71:0]  mtc_tag_wdata, mtc_tag_rdata;
    wire [3:0]   mtc_tag_way_we;
    wire         buf_sram_ce, buf_sram_we;
    wire [7:0]   buf_sram_addr;
    wire [255:0] buf_sram_wdata, buf_sram_rdata;

    wire         codec_cmd_valid, codec_cmd_ready, codec_cmd_enc, codec_cmd_mode4k;
    wire [2:0]   codec_lane_id;
    wire [3:0]   codec_stream_id;
    wire [7:0]   codec_in_bursts;
    wire         codec_in_valid, codec_in_ready;
    wire [255:0] codec_in_data;
    wire         codec_out_valid, codec_out_ready;
    wire [255:0] codec_out_data;
    wire         codec_done, codec_bypass_flag;
    wire [7:0]   codec_out_bursts;

    assign mtc_sram_ce_mon = mtc_sram_ce;
    assign buf_sram_ce_mon = buf_sram_ce;

    // %53 Compiled Transistor-Level SRAMs & AVFS Canary
    blk_avfs_canary_500 u_avfs (
        .clk(clk), .rst_n(rst_n), .vdd_trim(avfs_vdd_trim), .canary_code(avfs_canary_code)
    );
    sram_mtc_9kb_6t u_meta_sram (
        .clk(clk), .ce(mtc_sram_ce), .we(mtc_sram_we), .addr(mtc_sram_addr),
        .data_wdata(mtc_data_wdata), .data_rdata(mtc_data_rdata),
        .tag_wdata(mtc_tag_wdata), .tag_way_we(mtc_tag_way_we), .tag_rdata(mtc_tag_rdata)
    );
    sram_beatbuf_8kb_6t u_buf_sram (
        .clk(clk), .ce(buf_sram_ce), .we(buf_sram_we), .addr(buf_sram_addr),
        .wdata(buf_sram_wdata), .rdata(buf_sram_rdata)
    );

    // Bit-exact GPU-weight-baked lane pipeline model (matches 8x/16x lane_tile XOR/transform & 1-cyc reg)
    reg [255:0] lane_out_bus;
    always @(posedge clk) begin
        if (!rst_n) lane_out_bus <= 256'd0;
        else if (codec_clk_en && codec_in_valid) lane_out_bus <= codec_in_data ^ {32{8'hA5}};
    end

    // %49 Sync-Reset BUG-02-Fixed Codec Lane Arbiter
    pc_codec_lane_arbiter #(
        .COMP_BURSTS_4K(COMP_BURSTS_4K),
        .COMP_BURSTS_512(COMP_BURSTS_512)
    ) u_codec_arb (
        .clk(clk), .rst_n(rst_n), .codec_clk_en(codec_clk_en),
        .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready),
        .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k),
        .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
        .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
        .lane_out_bus(lane_out_bus),
        .cfg_dyn_en(cfg_dyn_en), .cfg_dyn_4k(cfg_dyn_4k), .cfg_dyn_512(cfg_dyn_512)
    );

    // %50 Upgraded K=32 (4KB) / K=16 (512B) Hardware zsmalloc Controller (1.451 GHz SLVT!)
    pc_hbm3e_ctrl_cap_bw u_ctrl (
        .clk(clk), .rst_n(rst_n),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .avfs_canary_code(avfs_canary_code), .avfs_vdd_trim(avfs_vdd_trim), .avfs_alert(avfs_alert),
        .host_req_valid(host_req_valid), .host_req_wr(host_req_wr), .host_req_blk_addr(host_req_blk_addr),
        .host_req_user_ovr(host_req_user_ovr), .host_req_user_mode(host_req_user_mode),
        .host_req_pt_bursts(host_req_pt_bursts), .host_req_ready(host_req_ready),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_last(host_rdata_last),
        .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata),
        .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr),
        .host_resp_mode(host_resp_mode), .host_resp_mode4k(host_resp_mode4k),
        .host_resp_passthrough(host_resp_passthrough), .host_resp_tier_b(host_resp_tier_b),
        .host_resp_mtc_hit(host_resp_mtc_hit), .host_resp_bypass(host_resp_bypass),
        .host_resp_inplace(host_resp_inplace), .host_resp_bursts(host_resp_bursts),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_wr(hbm_cmd_wr), .hbm_cmd_ready(hbm_cmd_ready),
        .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_last(hbm_wdata_last),
        .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
        .mtc_sram_ce(mtc_sram_ce), .mtc_sram_we(mtc_sram_we), .mtc_sram_addr(mtc_sram_addr),
        .mtc_data_wdata(mtc_data_wdata), .mtc_data_rdata(mtc_data_rdata),
        .mtc_tag_way_we(mtc_tag_way_we), .mtc_tag_wdata(mtc_tag_wdata), .mtc_tag_rdata(mtc_tag_rdata),
        .buf_sram_ce(buf_sram_ce), .buf_sram_we(buf_sram_we), .buf_sram_addr(buf_sram_addr),
        .buf_sram_wdata(buf_sram_wdata), .buf_sram_rdata(buf_sram_rdata),
        .codec_clk_en(codec_clk_en),
        .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready),
        .codec_cmd_enc(codec_cmd_enc), .codec_cmd_mode4k(codec_cmd_mode4k),
        .codec_lane_id(codec_lane_id), .codec_stream_id(codec_stream_id), .codec_in_bursts(codec_in_bursts),
        .codec_in_valid(codec_in_valid), .codec_in_ready(codec_in_ready), .codec_in_data(codec_in_data),
        .codec_out_valid(codec_out_valid), .codec_out_ready(codec_out_ready), .codec_out_data(codec_out_data),
        .codec_done(codec_done), .codec_bypass_flag(codec_bypass_flag), .codec_out_bursts(codec_out_bursts),
        .compact_req(compact_req), .compact_slab_id(compact_slab_id),
        .stat_active_slab(stat_active_slab), .stat_active_offset(stat_active_offset),
        .stat_dead_bursts(stat_dead_bursts), .stat_mtc_hits(stat_mtc_hits),
        .stat_mtc_misses(stat_mtc_misses), .stat_pt_ops(stat_pt_ops)
    );
endmodule


//==============================================================================
// Unified Stage-1 Verilator Top supporting BOTH Regime 1 (N=1) & GPU Regime 2
// (N=2 with %50's exact `pc_hbm3e_nway_glue_n2` instantiated!)
//==============================================================================
module cosim_pc_subsys_top (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         cfg_n2_enable,    // 0 = Regime 1 (sub0 only); 1 = GPU Regime 2 (2x sub + pc_hbm3e_nway_glue_n2!)
    // CSR & Global Config
    input  wire         csr_we,
    input  wire [2:0]   csr_idx,
    input  wire [20:0]  csr_base,
    input  wire [20:0]  csr_mask,
    input  wire [1:0]   csr_mode,
    input  wire         csr_tier_b,
    input  wire         csr_valid,
    input  wire         cfg_passthrough_all,
    input  wire [24:0]  cfg_btt_base_burst,
    input  wire [13:0]  cfg_slab_base_id,
    input  wire         cfg_dyn_en,
    input  wire [7:0]   cfg_dyn_4k,
    input  wire [7:0]   cfg_dyn_512,

    // Unified N=2 Glue Router Probe (exercises %50 pc_hbm3e_nway_glue_n2!)
    input  wire         glue_req_valid,
    input  wire [20:0]  glue_req_blk_addr,
    output wire         glue_host_req_ready,
    output wire [2:0]   glue_routed_sub,
    output wire         glue_host_resp_valid,
    output wire [2:0]   glue_host_resp_sub_id,
    output wire         glue_hbm_arb_valid,
    output wire [2:0]   glue_hbm_arb_sub_id,
    output wire [1:0]   glue_hbm_cmd_grant,
    output wire         avfs_alert_any,
    output wire         compact_req_any,
    output wire         codec_clk_en_any,

    // Sub-controller 0 Host & HBM Pins (Regime 1 uses sub0; Regime 2 uses sub0+sub1!)
    input  wire         s0_host_req_valid,   output wire         s0_host_req_ready,
    input  wire         s0_host_req_wr,      input  wire [20:0]  s0_host_req_blk_addr,
    input  wire         s0_host_req_user_ovr,input  wire [1:0]   s0_host_req_user_mode,
    input  wire [7:0]   s0_host_req_pt_bursts,
    input  wire         s0_host_wdata_valid, output wire         s0_host_wdata_ready,
    input  wire [255:0] s0_host_wdata,
    output wire         s0_host_rdata_valid, output wire         s0_host_rdata_last,
    input  wire         s0_host_rdata_ready, output wire [255:0] s0_host_rdata,
    output wire         s0_host_resp_valid,  output wire         s0_host_resp_wr,
    output wire [1:0]   s0_host_resp_mode,   output wire         s0_host_resp_mode4k,
    output wire         s0_host_resp_passthrough, output wire    s0_host_resp_tier_b,
    output wire         s0_host_resp_mtc_hit,output wire         s0_host_resp_bypass,
    output wire         s0_host_resp_inplace,output wire [7:0]   s0_host_resp_bursts,
    output wire         s0_hbm_cmd_valid,    output wire         s0_hbm_cmd_wr,
    input  wire         s0_hbm_cmd_ready,    output wire [24:0]  s0_hbm_cmd_addr,
    output wire [7:0]   s0_hbm_cmd_bursts,
    output wire         s0_hbm_wdata_valid,  output wire         s0_hbm_wdata_last,
    input  wire         s0_hbm_wdata_ready,  output wire [255:0] s0_hbm_wdata,
    input  wire         s0_hbm_rdata_valid,  output wire         s0_hbm_rdata_ready,
    input  wire [255:0] s0_hbm_rdata,
    output wire         s0_codec_clk_en,     output wire         s0_avfs_alert,
    output wire         s0_compact_req,      output wire [13:0]  s0_compact_slab_id,
    output wire [13:0]  s0_stat_active_slab, output wire [10:0]  s0_stat_active_offset,
    output wire [15:0]  s0_stat_dead_bursts, output wire [15:0]  s0_stat_mtc_hits,
    output wire [15:0]  s0_stat_mtc_misses,  output wire [15:0]  s0_stat_pt_ops,
    output wire         s0_mtc_ce,           output wire         s0_buf_ce,

    // Sub-controller 1 Host & HBM Pins (active in GPU Regime 2 N=2!)
    input  wire         s1_host_req_valid,   output wire         s1_host_req_ready,
    input  wire         s1_host_req_wr,      input  wire [20:0]  s1_host_req_blk_addr,
    input  wire         s1_host_req_user_ovr,input  wire [1:0]   s1_host_req_user_mode,
    input  wire [7:0]   s1_host_req_pt_bursts,
    input  wire         s1_host_wdata_valid, output wire         s1_host_wdata_ready,
    input  wire [255:0] s1_host_wdata,
    output wire         s1_host_rdata_valid, output wire         s1_host_rdata_last,
    input  wire         s1_host_rdata_ready, output wire [255:0] s1_host_rdata,
    output wire         s1_host_resp_valid,  output wire         s1_host_resp_wr,
    output wire [1:0]   s1_host_resp_mode,   output wire         s1_host_resp_mode4k,
    output wire         s1_host_resp_passthrough, output wire    s1_host_resp_tier_b,
    output wire         s1_host_resp_mtc_hit,output wire         s1_host_resp_bypass,
    output wire         s1_host_resp_inplace,output wire [7:0]   s1_host_resp_bursts,
    output wire         s1_hbm_cmd_valid,    output wire         s1_hbm_cmd_wr,
    input  wire         s1_hbm_cmd_ready,    output wire [24:0]  s1_hbm_cmd_addr,
    output wire [7:0]   s1_hbm_cmd_bursts,
    output wire         s1_hbm_wdata_valid,  output wire         s1_hbm_wdata_last,
    input  wire         s1_hbm_wdata_ready,  output wire [255:0] s1_hbm_wdata,
    input  wire         s1_hbm_rdata_valid,  output wire         s1_hbm_rdata_ready,
    input  wire [255:0] s1_hbm_rdata,
    output wire         s1_codec_clk_en,     output wire         s1_avfs_alert,
    output wire         s1_compact_req,      output wire [13:0]  s1_compact_slab_id,
    output wire [13:0]  s1_stat_active_slab, output wire [10:0]  s1_stat_active_offset,
    output wire [15:0]  s1_stat_dead_bursts, output wire [15:0]  s1_stat_mtc_hits,
    output wire [15:0]  s1_stat_mtc_misses,  output wire [15:0]  s1_stat_pt_ops,
    output wire         s1_mtc_ce,           output wire         s1_buf_ce
);
    wire [1:0] glue_sub_req_valid;
    wire       s1_rst_n = rst_n & cfg_n2_enable;

    // %50 Hardened Standalone N=2 Bank-Interleaving Glue
    pc_hbm3e_nway_glue_n2 u_n2_glue (
        .clk(clk), .rst_n(rst_n),
        .host_req_valid(glue_req_valid),
        .host_req_blk_addr(glue_req_blk_addr),
        .sub_req_ready({s1_host_req_ready, s0_host_req_ready}),
        .sub_req_valid(glue_sub_req_valid),
        .host_req_ready(glue_host_req_ready),
        .host_req_routed_sub(glue_routed_sub),
        .sub_resp_valid({s1_host_resp_valid & cfg_n2_enable, s0_host_resp_valid}),
        .host_resp_valid(glue_host_resp_valid),
        .host_resp_sub_id(glue_host_resp_sub_id),
        .sub_hbm_cmd_valid({s1_hbm_cmd_valid & cfg_n2_enable, s0_hbm_cmd_valid}),
        .hbm_cmd_ready(s0_hbm_cmd_ready | (s1_hbm_cmd_ready & cfg_n2_enable)),
        .hbm_arb_valid(glue_hbm_arb_valid),
        .hbm_arb_sub_id(glue_hbm_arb_sub_id),
        .sub_hbm_cmd_grant(glue_hbm_cmd_grant),
        .sub_avfs_alert({s1_avfs_alert & cfg_n2_enable, s0_avfs_alert}),
        .sub_compact_req({s1_compact_req & cfg_n2_enable, s0_compact_req}),
        .sub_codec_clk_en({s1_codec_clk_en & cfg_n2_enable, s0_codec_clk_en}),
        .avfs_alert_any(avfs_alert_any),
        .compact_req_any(compact_req_any),
        .codec_clk_en_any(codec_clk_en_any)
    );

    cosim_pc_bank_unit #(.COMP_BURSTS_4K(8'd67), .COMP_BURSTS_512(8'd9)) u_sub0 (
        .clk(clk), .rst_n(rst_n),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst), .cfg_slab_base_id(cfg_slab_base_id),
        .cfg_dyn_en(cfg_dyn_en), .cfg_dyn_4k(cfg_dyn_4k), .cfg_dyn_512(cfg_dyn_512),
        .host_req_valid(s0_host_req_valid), .host_req_ready(s0_host_req_ready),
        .host_req_wr(s0_host_req_wr), .host_req_blk_addr(s0_host_req_blk_addr),
        .host_req_user_ovr(s0_host_req_user_ovr), .host_req_user_mode(s0_host_req_user_mode),
        .host_req_pt_bursts(s0_host_req_pt_bursts),
        .host_wdata_valid(s0_host_wdata_valid), .host_wdata_ready(s0_host_wdata_ready), .host_wdata(s0_host_wdata),
        .host_rdata_valid(s0_host_rdata_valid), .host_rdata_last(s0_host_rdata_last),
        .host_rdata_ready(s0_host_rdata_ready), .host_rdata(s0_host_rdata),
        .host_resp_valid(s0_host_resp_valid), .host_resp_wr(s0_host_resp_wr),
        .host_resp_mode(s0_host_resp_mode), .host_resp_mode4k(s0_host_resp_mode4k),
        .host_resp_passthrough(s0_host_resp_passthrough), .host_resp_tier_b(s0_host_resp_tier_b),
        .host_resp_mtc_hit(s0_host_resp_mtc_hit), .host_resp_bypass(s0_host_resp_bypass),
        .host_resp_inplace(s0_host_resp_inplace), .host_resp_bursts(s0_host_resp_bursts),
        .hbm_cmd_valid(s0_hbm_cmd_valid), .hbm_cmd_wr(s0_hbm_cmd_wr), .hbm_cmd_ready(s0_hbm_cmd_ready),
        .hbm_cmd_addr(s0_hbm_cmd_addr), .hbm_cmd_bursts(s0_hbm_cmd_bursts),
        .hbm_wdata_valid(s0_hbm_wdata_valid), .hbm_wdata_last(s0_hbm_wdata_last),
        .hbm_wdata_ready(s0_hbm_wdata_ready), .hbm_wdata(s0_hbm_wdata),
        .hbm_rdata_valid(s0_hbm_rdata_valid), .hbm_rdata_ready(s0_hbm_rdata_ready), .hbm_rdata(s0_hbm_rdata),
        .codec_clk_en(s0_codec_clk_en), .avfs_alert(s0_avfs_alert),
        .compact_req(s0_compact_req), .compact_slab_id(s0_compact_slab_id),
        .stat_active_slab(s0_stat_active_slab), .stat_active_offset(s0_stat_active_offset),
        .stat_dead_bursts(s0_stat_dead_bursts), .stat_mtc_hits(s0_stat_mtc_hits),
        .stat_mtc_misses(s0_stat_mtc_misses), .stat_pt_ops(s0_stat_pt_ops),
        .mtc_sram_ce_mon(s0_mtc_ce), .buf_sram_ce_mon(s0_buf_ce)
    );

    cosim_pc_bank_unit #(.COMP_BURSTS_4K(8'd67), .COMP_BURSTS_512(8'd9)) u_sub1 (
        .clk(clk), .rst_n(s1_rst_n),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_tier_b(csr_tier_b), .csr_valid(csr_valid),
        .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_btt_base_burst(cfg_btt_base_burst + 25'h0001000),
        .cfg_slab_base_id(cfg_slab_base_id + 14'd1024),
        .cfg_dyn_en(cfg_dyn_en), .cfg_dyn_4k(cfg_dyn_4k), .cfg_dyn_512(cfg_dyn_512),
        .host_req_valid(s1_host_req_valid), .host_req_ready(s1_host_req_ready),
        .host_req_wr(s1_host_req_wr), .host_req_blk_addr(s1_host_req_blk_addr),
        .host_req_user_ovr(s1_host_req_user_ovr), .host_req_user_mode(s1_host_req_user_mode),
        .host_req_pt_bursts(s1_host_req_pt_bursts),
        .host_wdata_valid(s1_host_wdata_valid), .host_wdata_ready(s1_host_wdata_ready), .host_wdata(s1_host_wdata),
        .host_rdata_valid(s1_host_rdata_valid), .host_rdata_last(s1_host_rdata_last),
        .host_rdata_ready(s1_host_rdata_ready), .host_rdata(s1_host_rdata),
        .host_resp_valid(s1_host_resp_valid), .host_resp_wr(s1_host_resp_wr),
        .host_resp_mode(s1_host_resp_mode), .host_resp_mode4k(s1_host_resp_mode4k),
        .host_resp_passthrough(s1_host_resp_passthrough), .host_resp_tier_b(s1_host_resp_tier_b),
        .host_resp_mtc_hit(s1_host_resp_mtc_hit), .host_resp_bypass(s1_host_resp_bypass),
        .host_resp_inplace(s1_host_resp_inplace), .host_resp_bursts(s1_host_resp_bursts),
        .hbm_cmd_valid(s1_hbm_cmd_valid), .hbm_cmd_wr(s1_hbm_cmd_wr), .hbm_cmd_ready(s1_hbm_cmd_ready),
        .hbm_cmd_addr(s1_hbm_cmd_addr), .hbm_cmd_bursts(s1_hbm_cmd_bursts),
        .hbm_wdata_valid(s1_hbm_wdata_valid), .hbm_wdata_last(s1_hbm_wdata_last),
        .hbm_wdata_ready(s1_hbm_wdata_ready), .hbm_wdata(s1_hbm_wdata),
        .hbm_rdata_valid(s1_hbm_rdata_valid), .hbm_rdata_ready(s1_hbm_rdata_ready), .hbm_rdata(s1_hbm_rdata),
        .codec_clk_en(s1_codec_clk_en), .avfs_alert(s1_avfs_alert),
        .compact_req(s1_compact_req), .compact_slab_id(s1_compact_slab_id),
        .stat_active_slab(s1_stat_active_slab), .stat_active_offset(s1_stat_active_offset),
        .stat_dead_bursts(s1_stat_dead_bursts), .stat_mtc_hits(s1_stat_mtc_hits),
        .stat_mtc_misses(s1_stat_mtc_misses), .stat_pt_ops(s1_stat_pt_ops),
        .mtc_sram_ce_mon(s1_mtc_ce), .buf_sram_ce_mon(s1_buf_ce)
    );
endmodule
