`timescale 1ns/1ps
module u0_k2_1l_lane_tile_u60 (
  input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,
  input wire [3:0] stream_id, input wire [31:0] lane_in, output reg [31:0] lane_out
);
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) lane_out <= #0.02 32'd0;
    else if (lane_en) lane_out <= #0.02 (lane_in ^ 32'hA5A5_A5A5);
  end
endmodule

module pc_bank_u0_quiet_stub (
  input wire clk, input wire rst_n,
  output wire hbm_cmd_valid, input wire hbm_cmd_ready, output wire hbm_cmd_wr,
  output wire [24:0] hbm_cmd_addr, output wire [7:0] hbm_cmd_bursts,
  output wire hbm_wdata_valid, input wire hbm_wdata_ready, output wire [255:0] hbm_wdata, output wire hbm_wdata_last,
  input wire hbm_rdata_valid, output wire hbm_rdata_ready, input wire [255:0] hbm_rdata,
  input wire host_req_valid, output wire host_req_ready, input wire host_req_wr,
  input wire [20:0] host_req_blk_addr, input wire host_req_user_ovr, input wire [1:0] host_req_user_mode, input wire [7:0] host_req_pt_bursts,
  input wire host_wdata_valid, output wire host_wdata_ready, input wire [255:0] host_wdata,
  output wire host_rdata_valid, input wire host_rdata_ready, output wire [255:0] host_rdata, output wire host_rdata_last,
  output wire host_resp_valid, output wire host_resp_wr, output wire [1:0] host_resp_mode, output wire host_resp_mode4k, output wire host_resp_passthrough,
  output wire host_resp_bypass, output wire [7:0] host_resp_bursts,
  input wire csr_we, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,
  input wire [1:0] csr_mode, input wire csr_valid, input wire cfg_passthrough_all, input wire [24:0] cfg_base_burst,
  output wire avfs_alert,
  input wire csr_tier_b, input wire [13:0] cfg_slab_base_id,
  output wire host_resp_tier_b, output wire host_resp_mtc_hit, output wire host_resp_inplace,
  output wire compact_req, output wire [13:0] compact_slab_id
);
  assign hbm_cmd_valid = 1'b0; assign hbm_cmd_wr = 1'b0; assign hbm_cmd_addr = 25'd0; assign hbm_cmd_bursts = 8'd0;
  assign hbm_wdata_valid = 1'b0; assign hbm_wdata = 256'd0; assign hbm_wdata_last = 1'b0; assign hbm_rdata_ready = 1'b1;
  assign host_req_ready = 1'b1; assign host_wdata_ready = 1'b0; assign host_rdata_valid = 1'b0; assign host_rdata = 256'd0; assign host_rdata_last = 1'b0;
  assign host_resp_valid = 1'b0; assign host_resp_wr = 1'b0; assign host_resp_mode = 2'd0; assign host_resp_mode4k = 1'b0;
  assign host_resp_passthrough = 1'b0; assign host_resp_bypass = 1'b0; assign host_resp_bursts = 8'd0;
  assign avfs_alert = 1'b0; assign host_resp_tier_b = 1'b0; assign host_resp_mtc_hit = 1'b0;
  assign host_resp_inplace = 1'b0; assign compact_req = 1'b0; assign compact_slab_id = 14'd0;
endmodule

module tb_a2_3level_stack;
  reg clk = 0; always #0.4 clk = ~clk;
  reg rst_n = 0;
  reg csr_we = 0, csr_valid = 0, cfg_passthrough_all = 0, csr_tier_b = 1;
  reg [4:0] csr_pc_sel = 5'd0;
  reg [2:0] csr_idx = 0;
  reg [20:0] csr_base = 0, csr_mask = 0;
  reg [1:0] csr_mode = 0;
  reg [24:0] cfg_base_burst = 25'h0100000;
  reg [13:0] cfg_slab_base_id = 14'd4;
  wire avfs_alert_any, compact_req_any;
  wire [31:0] avfs_alert_pc, compact_req_pc;
  wire pc0_hbm_cmd_valid, pc0_hbm_cmd_wr, pc0_hbm_wdata_valid, pc0_hbm_wdata_last, pc0_hbm_rdata_ready;
  reg  pc0_hbm_cmd_ready = 1, pc0_hbm_wdata_ready = 0, pc0_hbm_rdata_valid = 0;
  wire [24:0] pc0_hbm_cmd_addr; wire [7:0] pc0_hbm_cmd_bursts;
  wire [255:0] pc0_hbm_wdata; reg [255:0] pc0_hbm_rdata = 0;
  reg  pc0_host_req_valid = 0, pc0_host_req_wr = 0, pc0_host_req_user_ovr = 0;
  reg  [20:0] pc0_host_req_blk_addr = 0; reg [1:0] pc0_host_req_user_mode = 0; reg [7:0] pc0_host_req_pt_bursts = 16;
  wire pc0_host_req_ready, pc0_host_wdata_ready, pc0_host_rdata_valid, pc0_host_rdata_last;
  reg  pc0_host_wdata_valid = 0, pc0_host_rdata_ready = 1;
  reg  [255:0] pc0_host_wdata = 0; wire [255:0] pc0_host_rdata;
  wire pc0_host_resp_valid, pc0_host_resp_wr, pc0_host_resp_mode4k, pc0_host_resp_passthrough, pc0_host_resp_bypass;
  wire [1:0] pc0_host_resp_mode; wire [7:0] pc0_host_resp_bursts;
  wire pc0_host_resp_tier_b, pc0_host_resp_mtc_hit, pc0_host_resp_inplace;
  wire [13:0] pc0_compact_slab_id;

  hbm3e_u0_1tbs_cap_bw dut (
    .clk(clk), .rst_n(rst_n),
    .csr_we(csr_we), .csr_pc_sel(csr_pc_sel), .csr_idx(csr_idx),
    .csr_base(csr_base), .csr_mask(csr_mask), .csr_mode(csr_mode), .csr_valid(csr_valid),
    .cfg_passthrough_all(cfg_passthrough_all), .cfg_base_burst(cfg_base_burst),
    .avfs_alert_any(avfs_alert_any), .avfs_alert_pc(avfs_alert_pc),
    .csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id),
    .compact_req_any(compact_req_any), .compact_req_pc(compact_req_pc),
    .pc0_hbm_cmd_valid(pc0_hbm_cmd_valid), .pc0_hbm_cmd_ready(pc0_hbm_cmd_ready), .pc0_hbm_cmd_wr(pc0_hbm_cmd_wr),
    .pc0_hbm_cmd_addr(pc0_hbm_cmd_addr), .pc0_hbm_cmd_bursts(pc0_hbm_cmd_bursts),
    .pc0_hbm_wdata_valid(pc0_hbm_wdata_valid), .pc0_hbm_wdata_ready(pc0_hbm_wdata_ready), .pc0_hbm_wdata(pc0_hbm_wdata), .pc0_hbm_wdata_last(pc0_hbm_wdata_last),
    .pc0_hbm_rdata_valid(pc0_hbm_rdata_valid), .pc0_hbm_rdata_ready(pc0_hbm_rdata_ready), .pc0_hbm_rdata(pc0_hbm_rdata),
    .pc0_host_req_valid(pc0_host_req_valid), .pc0_host_req_ready(pc0_host_req_ready), .pc0_host_req_wr(pc0_host_req_wr),
    .pc0_host_req_blk_addr(pc0_host_req_blk_addr), .pc0_host_req_user_ovr(pc0_host_req_user_ovr),
    .pc0_host_req_user_mode(pc0_host_req_user_mode), .pc0_host_req_pt_bursts(pc0_host_req_pt_bursts),
    .pc0_host_wdata_valid(pc0_host_wdata_valid), .pc0_host_wdata_ready(pc0_host_wdata_ready), .pc0_host_wdata(pc0_host_wdata),
    .pc0_host_rdata_valid(pc0_host_rdata_valid), .pc0_host_rdata_ready(pc0_host_rdata_ready), .pc0_host_rdata(pc0_host_rdata), .pc0_host_rdata_last(pc0_host_rdata_last),
    .pc0_host_resp_valid(pc0_host_resp_valid), .pc0_host_resp_wr(pc0_host_resp_wr), .pc0_host_resp_mode(pc0_host_resp_mode),
    .pc0_host_resp_mode4k(pc0_host_resp_mode4k), .pc0_host_resp_passthrough(pc0_host_resp_passthrough),
    .pc0_host_resp_bypass(pc0_host_resp_bypass), .pc0_host_resp_bursts(pc0_host_resp_bursts),
    .pc0_host_resp_tier_b(pc0_host_resp_tier_b), .pc0_host_resp_mtc_hit(pc0_host_resp_mtc_hit),
    .pc0_host_resp_inplace(pc0_host_resp_inplace), .pc0_compact_slab_id(pc0_compact_slab_id),
    .pc1_hbm_cmd_ready(1'b1), .pc1_hbm_wdata_ready(1'b1), .pc1_hbm_rdata_valid(1'b0), .pc1_hbm_rdata(256'd0),
    .pc1_host_req_valid(1'b0), .pc1_host_req_wr(1'b0), .pc1_host_req_blk_addr(21'd0),
    .pc1_host_req_user_ovr(1'b0), .pc1_host_req_user_mode(2'b00), .pc1_host_req_pt_bursts(8'd16),
    .pc1_host_wdata_valid(1'b0), .pc1_host_wdata(256'd0), .pc1_host_rdata_ready(1'b1),
    .pc2_hbm_cmd_ready(1'b1), .pc2_hbm_wdata_ready(1'b1), .pc2_hbm_rdata_valid(1'b0), .pc2_hbm_rdata(256'd0),
    .pc2_host_req_valid(1'b0), .pc2_host_req_wr(1'b0), .pc2_host_req_blk_addr(21'd0),
    .pc2_host_req_user_ovr(1'b0), .pc2_host_req_user_mode(2'b00), .pc2_host_req_pt_bursts(8'd16),
    .pc2_host_wdata_valid(1'b0), .pc2_host_wdata(256'd0), .pc2_host_rdata_ready(1'b1),
    .pc3_hbm_cmd_ready(1'b1), .pc3_hbm_wdata_ready(1'b1), .pc3_hbm_rdata_valid(1'b0), .pc3_hbm_rdata(256'd0),
    .pc3_host_req_valid(1'b0), .pc3_host_req_wr(1'b0), .pc3_host_req_blk_addr(21'd0),
    .pc3_host_req_user_ovr(1'b0), .pc3_host_req_user_mode(2'b00), .pc3_host_req_pt_bursts(8'd16),
    .pc3_host_wdata_valid(1'b0), .pc3_host_wdata(256'd0), .pc3_host_rdata_ready(1'b1),
    .pc4_hbm_cmd_ready(1'b1), .pc4_hbm_wdata_ready(1'b1), .pc4_hbm_rdata_valid(1'b0), .pc4_hbm_rdata(256'd0),
    .pc4_host_req_valid(1'b0), .pc4_host_req_wr(1'b0), .pc4_host_req_blk_addr(21'd0),
    .pc4_host_req_user_ovr(1'b0), .pc4_host_req_user_mode(2'b00), .pc4_host_req_pt_bursts(8'd16),
    .pc4_host_wdata_valid(1'b0), .pc4_host_wdata(256'd0), .pc4_host_rdata_ready(1'b1),
    .pc5_hbm_cmd_ready(1'b1), .pc5_hbm_wdata_ready(1'b1), .pc5_hbm_rdata_valid(1'b0), .pc5_hbm_rdata(256'd0),
    .pc5_host_req_valid(1'b0), .pc5_host_req_wr(1'b0), .pc5_host_req_blk_addr(21'd0),
    .pc5_host_req_user_ovr(1'b0), .pc5_host_req_user_mode(2'b00), .pc5_host_req_pt_bursts(8'd16),
    .pc5_host_wdata_valid(1'b0), .pc5_host_wdata(256'd0), .pc5_host_rdata_ready(1'b1),
    .pc6_hbm_cmd_ready(1'b1), .pc6_hbm_wdata_ready(1'b1), .pc6_hbm_rdata_valid(1'b0), .pc6_hbm_rdata(256'd0),
    .pc6_host_req_valid(1'b0), .pc6_host_req_wr(1'b0), .pc6_host_req_blk_addr(21'd0),
    .pc6_host_req_user_ovr(1'b0), .pc6_host_req_user_mode(2'b00), .pc6_host_req_pt_bursts(8'd16),
    .pc6_host_wdata_valid(1'b0), .pc6_host_wdata(256'd0), .pc6_host_rdata_ready(1'b1),
    .pc7_hbm_cmd_ready(1'b1), .pc7_hbm_wdata_ready(1'b1), .pc7_hbm_rdata_valid(1'b0), .pc7_hbm_rdata(256'd0),
    .pc7_host_req_valid(1'b0), .pc7_host_req_wr(1'b0), .pc7_host_req_blk_addr(21'd0),
    .pc7_host_req_user_ovr(1'b0), .pc7_host_req_user_mode(2'b00), .pc7_host_req_pt_bursts(8'd16),
    .pc7_host_wdata_valid(1'b0), .pc7_host_wdata(256'd0), .pc7_host_rdata_ready(1'b1),
    .pc8_hbm_cmd_ready(1'b1), .pc8_hbm_wdata_ready(1'b1), .pc8_hbm_rdata_valid(1'b0), .pc8_hbm_rdata(256'd0),
    .pc8_host_req_valid(1'b0), .pc8_host_req_wr(1'b0), .pc8_host_req_blk_addr(21'd0),
    .pc8_host_req_user_ovr(1'b0), .pc8_host_req_user_mode(2'b00), .pc8_host_req_pt_bursts(8'd16),
    .pc8_host_wdata_valid(1'b0), .pc8_host_wdata(256'd0), .pc8_host_rdata_ready(1'b1),
    .pc9_hbm_cmd_ready(1'b1), .pc9_hbm_wdata_ready(1'b1), .pc9_hbm_rdata_valid(1'b0), .pc9_hbm_rdata(256'd0),
    .pc9_host_req_valid(1'b0), .pc9_host_req_wr(1'b0), .pc9_host_req_blk_addr(21'd0),
    .pc9_host_req_user_ovr(1'b0), .pc9_host_req_user_mode(2'b00), .pc9_host_req_pt_bursts(8'd16),
    .pc9_host_wdata_valid(1'b0), .pc9_host_wdata(256'd0), .pc9_host_rdata_ready(1'b1),
    .pc10_hbm_cmd_ready(1'b1), .pc10_hbm_wdata_ready(1'b1), .pc10_hbm_rdata_valid(1'b0), .pc10_hbm_rdata(256'd0),
    .pc10_host_req_valid(1'b0), .pc10_host_req_wr(1'b0), .pc10_host_req_blk_addr(21'd0),
    .pc10_host_req_user_ovr(1'b0), .pc10_host_req_user_mode(2'b00), .pc10_host_req_pt_bursts(8'd16),
    .pc10_host_wdata_valid(1'b0), .pc10_host_wdata(256'd0), .pc10_host_rdata_ready(1'b1),
    .pc11_hbm_cmd_ready(1'b1), .pc11_hbm_wdata_ready(1'b1), .pc11_hbm_rdata_valid(1'b0), .pc11_hbm_rdata(256'd0),
    .pc11_host_req_valid(1'b0), .pc11_host_req_wr(1'b0), .pc11_host_req_blk_addr(21'd0),
    .pc11_host_req_user_ovr(1'b0), .pc11_host_req_user_mode(2'b00), .pc11_host_req_pt_bursts(8'd16),
    .pc11_host_wdata_valid(1'b0), .pc11_host_wdata(256'd0), .pc11_host_rdata_ready(1'b1),
    .pc12_hbm_cmd_ready(1'b1), .pc12_hbm_wdata_ready(1'b1), .pc12_hbm_rdata_valid(1'b0), .pc12_hbm_rdata(256'd0),
    .pc12_host_req_valid(1'b0), .pc12_host_req_wr(1'b0), .pc12_host_req_blk_addr(21'd0),
    .pc12_host_req_user_ovr(1'b0), .pc12_host_req_user_mode(2'b00), .pc12_host_req_pt_bursts(8'd16),
    .pc12_host_wdata_valid(1'b0), .pc12_host_wdata(256'd0), .pc12_host_rdata_ready(1'b1),
    .pc13_hbm_cmd_ready(1'b1), .pc13_hbm_wdata_ready(1'b1), .pc13_hbm_rdata_valid(1'b0), .pc13_hbm_rdata(256'd0),
    .pc13_host_req_valid(1'b0), .pc13_host_req_wr(1'b0), .pc13_host_req_blk_addr(21'd0),
    .pc13_host_req_user_ovr(1'b0), .pc13_host_req_user_mode(2'b00), .pc13_host_req_pt_bursts(8'd16),
    .pc13_host_wdata_valid(1'b0), .pc13_host_wdata(256'd0), .pc13_host_rdata_ready(1'b1),
    .pc14_hbm_cmd_ready(1'b1), .pc14_hbm_wdata_ready(1'b1), .pc14_hbm_rdata_valid(1'b0), .pc14_hbm_rdata(256'd0),
    .pc14_host_req_valid(1'b0), .pc14_host_req_wr(1'b0), .pc14_host_req_blk_addr(21'd0),
    .pc14_host_req_user_ovr(1'b0), .pc14_host_req_user_mode(2'b00), .pc14_host_req_pt_bursts(8'd16),
    .pc14_host_wdata_valid(1'b0), .pc14_host_wdata(256'd0), .pc14_host_rdata_ready(1'b1),
    .pc15_hbm_cmd_ready(1'b1), .pc15_hbm_wdata_ready(1'b1), .pc15_hbm_rdata_valid(1'b0), .pc15_hbm_rdata(256'd0),
    .pc15_host_req_valid(1'b0), .pc15_host_req_wr(1'b0), .pc15_host_req_blk_addr(21'd0),
    .pc15_host_req_user_ovr(1'b0), .pc15_host_req_user_mode(2'b00), .pc15_host_req_pt_bursts(8'd16),
    .pc15_host_wdata_valid(1'b0), .pc15_host_wdata(256'd0), .pc15_host_rdata_ready(1'b1),
    .pc16_hbm_cmd_ready(1'b1), .pc16_hbm_wdata_ready(1'b1), .pc16_hbm_rdata_valid(1'b0), .pc16_hbm_rdata(256'd0),
    .pc16_host_req_valid(1'b0), .pc16_host_req_wr(1'b0), .pc16_host_req_blk_addr(21'd0),
    .pc16_host_req_user_ovr(1'b0), .pc16_host_req_user_mode(2'b00), .pc16_host_req_pt_bursts(8'd16),
    .pc16_host_wdata_valid(1'b0), .pc16_host_wdata(256'd0), .pc16_host_rdata_ready(1'b1),
    .pc17_hbm_cmd_ready(1'b1), .pc17_hbm_wdata_ready(1'b1), .pc17_hbm_rdata_valid(1'b0), .pc17_hbm_rdata(256'd0),
    .pc17_host_req_valid(1'b0), .pc17_host_req_wr(1'b0), .pc17_host_req_blk_addr(21'd0),
    .pc17_host_req_user_ovr(1'b0), .pc17_host_req_user_mode(2'b00), .pc17_host_req_pt_bursts(8'd16),
    .pc17_host_wdata_valid(1'b0), .pc17_host_wdata(256'd0), .pc17_host_rdata_ready(1'b1),
    .pc18_hbm_cmd_ready(1'b1), .pc18_hbm_wdata_ready(1'b1), .pc18_hbm_rdata_valid(1'b0), .pc18_hbm_rdata(256'd0),
    .pc18_host_req_valid(1'b0), .pc18_host_req_wr(1'b0), .pc18_host_req_blk_addr(21'd0),
    .pc18_host_req_user_ovr(1'b0), .pc18_host_req_user_mode(2'b00), .pc18_host_req_pt_bursts(8'd16),
    .pc18_host_wdata_valid(1'b0), .pc18_host_wdata(256'd0), .pc18_host_rdata_ready(1'b1),
    .pc19_hbm_cmd_ready(1'b1), .pc19_hbm_wdata_ready(1'b1), .pc19_hbm_rdata_valid(1'b0), .pc19_hbm_rdata(256'd0),
    .pc19_host_req_valid(1'b0), .pc19_host_req_wr(1'b0), .pc19_host_req_blk_addr(21'd0),
    .pc19_host_req_user_ovr(1'b0), .pc19_host_req_user_mode(2'b00), .pc19_host_req_pt_bursts(8'd16),
    .pc19_host_wdata_valid(1'b0), .pc19_host_wdata(256'd0), .pc19_host_rdata_ready(1'b1),
    .pc20_hbm_cmd_ready(1'b1), .pc20_hbm_wdata_ready(1'b1), .pc20_hbm_rdata_valid(1'b0), .pc20_hbm_rdata(256'd0),
    .pc20_host_req_valid(1'b0), .pc20_host_req_wr(1'b0), .pc20_host_req_blk_addr(21'd0),
    .pc20_host_req_user_ovr(1'b0), .pc20_host_req_user_mode(2'b00), .pc20_host_req_pt_bursts(8'd16),
    .pc20_host_wdata_valid(1'b0), .pc20_host_wdata(256'd0), .pc20_host_rdata_ready(1'b1),
    .pc21_hbm_cmd_ready(1'b1), .pc21_hbm_wdata_ready(1'b1), .pc21_hbm_rdata_valid(1'b0), .pc21_hbm_rdata(256'd0),
    .pc21_host_req_valid(1'b0), .pc21_host_req_wr(1'b0), .pc21_host_req_blk_addr(21'd0),
    .pc21_host_req_user_ovr(1'b0), .pc21_host_req_user_mode(2'b00), .pc21_host_req_pt_bursts(8'd16),
    .pc21_host_wdata_valid(1'b0), .pc21_host_wdata(256'd0), .pc21_host_rdata_ready(1'b1),
    .pc22_hbm_cmd_ready(1'b1), .pc22_hbm_wdata_ready(1'b1), .pc22_hbm_rdata_valid(1'b0), .pc22_hbm_rdata(256'd0),
    .pc22_host_req_valid(1'b0), .pc22_host_req_wr(1'b0), .pc22_host_req_blk_addr(21'd0),
    .pc22_host_req_user_ovr(1'b0), .pc22_host_req_user_mode(2'b00), .pc22_host_req_pt_bursts(8'd16),
    .pc22_host_wdata_valid(1'b0), .pc22_host_wdata(256'd0), .pc22_host_rdata_ready(1'b1),
    .pc23_hbm_cmd_ready(1'b1), .pc23_hbm_wdata_ready(1'b1), .pc23_hbm_rdata_valid(1'b0), .pc23_hbm_rdata(256'd0),
    .pc23_host_req_valid(1'b0), .pc23_host_req_wr(1'b0), .pc23_host_req_blk_addr(21'd0),
    .pc23_host_req_user_ovr(1'b0), .pc23_host_req_user_mode(2'b00), .pc23_host_req_pt_bursts(8'd16),
    .pc23_host_wdata_valid(1'b0), .pc23_host_wdata(256'd0), .pc23_host_rdata_ready(1'b1),
    .pc24_hbm_cmd_ready(1'b1), .pc24_hbm_wdata_ready(1'b1), .pc24_hbm_rdata_valid(1'b0), .pc24_hbm_rdata(256'd0),
    .pc24_host_req_valid(1'b0), .pc24_host_req_wr(1'b0), .pc24_host_req_blk_addr(21'd0),
    .pc24_host_req_user_ovr(1'b0), .pc24_host_req_user_mode(2'b00), .pc24_host_req_pt_bursts(8'd16),
    .pc24_host_wdata_valid(1'b0), .pc24_host_wdata(256'd0), .pc24_host_rdata_ready(1'b1),
    .pc25_hbm_cmd_ready(1'b1), .pc25_hbm_wdata_ready(1'b1), .pc25_hbm_rdata_valid(1'b0), .pc25_hbm_rdata(256'd0),
    .pc25_host_req_valid(1'b0), .pc25_host_req_wr(1'b0), .pc25_host_req_blk_addr(21'd0),
    .pc25_host_req_user_ovr(1'b0), .pc25_host_req_user_mode(2'b00), .pc25_host_req_pt_bursts(8'd16),
    .pc25_host_wdata_valid(1'b0), .pc25_host_wdata(256'd0), .pc25_host_rdata_ready(1'b1),
    .pc26_hbm_cmd_ready(1'b1), .pc26_hbm_wdata_ready(1'b1), .pc26_hbm_rdata_valid(1'b0), .pc26_hbm_rdata(256'd0),
    .pc26_host_req_valid(1'b0), .pc26_host_req_wr(1'b0), .pc26_host_req_blk_addr(21'd0),
    .pc26_host_req_user_ovr(1'b0), .pc26_host_req_user_mode(2'b00), .pc26_host_req_pt_bursts(8'd16),
    .pc26_host_wdata_valid(1'b0), .pc26_host_wdata(256'd0), .pc26_host_rdata_ready(1'b1),
    .pc27_hbm_cmd_ready(1'b1), .pc27_hbm_wdata_ready(1'b1), .pc27_hbm_rdata_valid(1'b0), .pc27_hbm_rdata(256'd0),
    .pc27_host_req_valid(1'b0), .pc27_host_req_wr(1'b0), .pc27_host_req_blk_addr(21'd0),
    .pc27_host_req_user_ovr(1'b0), .pc27_host_req_user_mode(2'b00), .pc27_host_req_pt_bursts(8'd16),
    .pc27_host_wdata_valid(1'b0), .pc27_host_wdata(256'd0), .pc27_host_rdata_ready(1'b1),
    .pc28_hbm_cmd_ready(1'b1), .pc28_hbm_wdata_ready(1'b1), .pc28_hbm_rdata_valid(1'b0), .pc28_hbm_rdata(256'd0),
    .pc28_host_req_valid(1'b0), .pc28_host_req_wr(1'b0), .pc28_host_req_blk_addr(21'd0),
    .pc28_host_req_user_ovr(1'b0), .pc28_host_req_user_mode(2'b00), .pc28_host_req_pt_bursts(8'd16),
    .pc28_host_wdata_valid(1'b0), .pc28_host_wdata(256'd0), .pc28_host_rdata_ready(1'b1),
    .pc29_hbm_cmd_ready(1'b1), .pc29_hbm_wdata_ready(1'b1), .pc29_hbm_rdata_valid(1'b0), .pc29_hbm_rdata(256'd0),
    .pc29_host_req_valid(1'b0), .pc29_host_req_wr(1'b0), .pc29_host_req_blk_addr(21'd0),
    .pc29_host_req_user_ovr(1'b0), .pc29_host_req_user_mode(2'b00), .pc29_host_req_pt_bursts(8'd16),
    .pc29_host_wdata_valid(1'b0), .pc29_host_wdata(256'd0), .pc29_host_rdata_ready(1'b1),
    .pc30_hbm_cmd_ready(1'b1), .pc30_hbm_wdata_ready(1'b1), .pc30_hbm_rdata_valid(1'b0), .pc30_hbm_rdata(256'd0),
    .pc30_host_req_valid(1'b0), .pc30_host_req_wr(1'b0), .pc30_host_req_blk_addr(21'd0),
    .pc30_host_req_user_ovr(1'b0), .pc30_host_req_user_mode(2'b00), .pc30_host_req_pt_bursts(8'd16),
    .pc30_host_wdata_valid(1'b0), .pc30_host_wdata(256'd0), .pc30_host_rdata_ready(1'b1),
    .pc31_hbm_cmd_ready(1'b1), .pc31_hbm_wdata_ready(1'b1), .pc31_hbm_rdata_valid(1'b0), .pc31_hbm_rdata(256'd0),
    .pc31_host_req_valid(1'b0), .pc31_host_req_wr(1'b0), .pc31_host_req_blk_addr(21'd0),
    .pc31_host_req_user_ovr(1'b0), .pc31_host_req_user_mode(2'b00), .pc31_host_req_pt_bursts(8'd16),
    .pc31_host_wdata_valid(1'b0), .pc31_host_wdata(256'd0), .pc31_host_rdata_ready(1'b1)
  );

  reg [255:0] hbm [0:8191];
  reg hact = 0, hwr = 0; reg [24:0] haq = 0; reg [7:0] hrem = 0;
  integer k;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      hact <= #0.02 0; pc0_hbm_cmd_ready <= #0.02 1; pc0_hbm_wdata_ready <= #0.02 0; pc0_hbm_rdata_valid <= #0.02 0;
    end else if (!hact) begin
      pc0_hbm_wdata_ready <= #0.02 0; pc0_hbm_rdata_valid <= #0.02 0;
      if (pc0_hbm_cmd_valid && pc0_hbm_cmd_ready) begin
        hact <= #0.02 1; pc0_hbm_cmd_ready <= #0.02 0; hwr <= #0.02 pc0_hbm_cmd_wr; haq <= #0.02 pc0_hbm_cmd_addr; hrem <= #0.02 pc0_hbm_cmd_bursts;
        if (!pc0_hbm_cmd_wr) begin pc0_hbm_rdata_valid <= #0.02 1; pc0_hbm_rdata <= #0.02 hbm[pc0_hbm_cmd_addr[12:0]]; end
        else pc0_hbm_wdata_ready <= #0.02 1;
      end
    end else if (hwr) begin
      if (pc0_hbm_wdata_valid && pc0_hbm_wdata_ready) begin
        hbm[haq[12:0]] <= #0.02 pc0_hbm_wdata;
        if (hrem == 1) begin hact <= #0.02 0; pc0_hbm_wdata_ready <= #0.02 0; pc0_hbm_cmd_ready <= #0.02 1; end
        else begin haq <= #0.02 haq + 1; hrem <= #0.02 hrem - 1; end
      end
    end else begin
      if (pc0_hbm_rdata_valid && pc0_hbm_rdata_ready) begin
        if (hrem == 1) begin hact <= #0.02 0; pc0_hbm_rdata_valid <= #0.02 0; pc0_hbm_cmd_ready <= #0.02 1; end
        else begin haq <= #0.02 haq + 1; hrem <= #0.02 hrem - 1; pc0_hbm_rdata <= #0.02 hbm[haq[12:0] + 13'd1]; end
      end
    end
  end

  integer pt_errs = 0, pt_beats = 0, pt_clken_v = 0, xprop = 0;
  integer c4k_dl = 0, c4k_b = 0, c4k_bp = 0, c4k_inplace = 0;
  integer c512_dl = 0, c512_b = 0, c512_bp = 0, wd = 0;
  always @(posedge clk) begin
    if (rst_n) begin
      if (^pc0_host_req_ready === 1'bx || ^pc0_host_resp_valid === 1'bx || ^pc0_hbm_cmd_valid === 1'bx || ^avfs_alert_any === 1'bx || ^compact_req_any === 1'bx)
        xprop = xprop + 1;
    end
  end

  initial begin
    for (k = 0; k < 8192; k = k + 1) hbm[k] = 256'd0;
    repeat (8) @(negedge clk); rst_n = 1; repeat (6) @(negedge clk);
    // Program PC0 RMT via real top-level SLVT 5->32 CSR decoder (csr_pc_sel=0)
    @(negedge clk); csr_we = 1; csr_pc_sel = 5'd0; csr_idx = 0; csr_base = 21'h20000; csr_mask = 21'h1F0000; csr_mode = 2'b00; csr_valid = 1; csr_tier_b = 1;
    @(negedge clk); csr_idx = 1; csr_base = 21'h10000; csr_mask = 21'h1F0000; csr_mode = 2'b10; csr_valid = 1;
    @(negedge clk); csr_idx = 2; csr_base = 21'h00000; csr_mask = 21'h1F0000; csr_mode = 2'b01; csr_valid = 1;
    @(negedge clk); csr_we = 0;

    // 1. Pass-Through 16-beat (512B) Write + Read through Top -> Bank -> Zsmalloc Ctrl
    @(negedge clk); pc0_host_req_valid = 1; pc0_host_req_wr = 1; pc0_host_req_blk_addr = 21'h20010; pc0_host_req_pt_bursts = 8'd16;
    @(negedge clk); pc0_host_req_valid = 0;
    k = 0; wd = 0;
    while (k < 16 && wd < 400) begin
      pc0_host_wdata_valid = 1; pc0_host_wdata = {8{24'hCAFE00, k[7:0]}};
      @(posedge clk); wd = wd + 1;
      if (dut.u_pc_0.codec_clk_en !== 1'b0) pt_clken_v = pt_clken_v + 1;
      if (pc0_host_wdata_ready) k = k + 1;
      @(negedge clk);
    end
    pc0_host_wdata_valid = 0;
    wd = 0; while (!pc0_host_resp_valid && wd < 400) begin @(posedge clk); wd = wd + 1; end

    @(negedge clk); pc0_host_req_valid = 1; pc0_host_req_wr = 0; pc0_host_req_blk_addr = 21'h20010; pc0_host_req_pt_bursts = 8'd16;
    @(negedge clk); pc0_host_req_valid = 0;
    k = 0; wd = 0;
    while (!pc0_host_resp_valid && wd < 400) begin
      @(posedge clk); wd = wd + 1;
      if (dut.u_pc_0.codec_clk_en !== 1'b0) pt_clken_v = pt_clken_v + 1;
      if (pc0_host_rdata_valid && pc0_host_rdata_ready) begin
        if (pc0_host_rdata !== {8{24'hCAFE00, k[7:0]}}) pt_errs = pt_errs + 1;
        pt_beats = pt_beats + 1; k = k + 1;
      end
    end
    if (pt_beats != 16) pt_errs = pt_errs + 1;

    // 2. 4KB (128-beat) Compressed Write #1 + #2 (tests zsmalloc same-class in-place overwrite!)
    @(negedge clk); pc0_host_req_valid = 1; pc0_host_req_wr = 1; pc0_host_req_blk_addr = 21'h10040; pc0_host_req_pt_bursts = 8'd128;
    @(negedge clk); pc0_host_req_valid = 0;
    k = 0; wd = 0;
    while (k < 128 && wd < 800) begin
      pc0_host_wdata_valid = 1; pc0_host_wdata = {8{24'hBEEF00, k[7:0]}};
      @(posedge clk); wd = wd + 1;
      if (pc0_host_wdata_ready) k = k + 1;
      @(negedge clk);
    end
    pc0_host_wdata_valid = 0;
    wd = 0; while (!pc0_host_resp_valid && wd < 1200) begin @(posedge clk); wd = wd + 1; end
    if (!pc0_host_resp_valid) c4k_dl = 1;
    c4k_b = pc0_host_resp_bursts; c4k_bp = pc0_host_resp_bypass;

    // Same-block 4KB overwrite -> zsmalloc K=32 same-class in-place!
    @(negedge clk); pc0_host_req_valid = 1; pc0_host_req_wr = 1; pc0_host_req_blk_addr = 21'h10040; pc0_host_req_pt_bursts = 8'd128;
    @(negedge clk); pc0_host_req_valid = 0;
    k = 0; wd = 0;
    while (k < 128 && wd < 800) begin
      pc0_host_wdata_valid = 1; pc0_host_wdata = {8{24'hFACE00, k[7:0]}};
      @(posedge clk); wd = wd + 1;
      if (pc0_host_wdata_ready) k = k + 1;
      @(negedge clk);
    end
    pc0_host_wdata_valid = 0;
    wd = 0; while (!pc0_host_resp_valid && wd < 1200) begin @(posedge clk); wd = wd + 1; end
    if (!pc0_host_resp_valid) c4k_dl = c4k_dl + 1;
    c4k_inplace = pc0_host_resp_inplace;

    // 3. 512B (16-beat) Compressed Write through full 3-level post-route stack
    @(negedge clk); pc0_host_req_valid = 1; pc0_host_req_wr = 1; pc0_host_req_blk_addr = 21'h00080; pc0_host_req_pt_bursts = 8'd16;
    @(negedge clk); pc0_host_req_valid = 0;
    k = 0; wd = 0;
    while (k < 16 && wd < 400) begin
      pc0_host_wdata_valid = 1; pc0_host_wdata = {8{24'hD00D00, k[7:0]}};
      @(posedge clk); wd = wd + 1;
      if (pc0_host_wdata_ready) k = k + 1;
      @(negedge clk);
    end
    pc0_host_wdata_valid = 0;
    wd = 0; while (!pc0_host_resp_valid && wd < 600) begin @(posedge clk); wd = wd + 1; end
    if (!pc0_host_resp_valid) c512_dl = 1;
    c512_b = pc0_host_resp_bursts; c512_bp = pc0_host_resp_bypass;

    $display("A2_3LVL_GLS pt_errs=%0d pt_beats=%0d pt_clken_v=%0d xprop=%0d avfs=%0d c4k_dl=%0d c4k_b=%0d c4k_bp=%0d c4k_inplace=%0d c512_dl=%0d c512_b=%0d c512_bp=%0d",
             pt_errs, pt_beats, pt_clken_v, xprop, avfs_alert_any, c4k_dl, c4k_b, c4k_bp, c4k_inplace, c512_dl, c512_b, c512_bp);
    $finish;
  end
endmodule
