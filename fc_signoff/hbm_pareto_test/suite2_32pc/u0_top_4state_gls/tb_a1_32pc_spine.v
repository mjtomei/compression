`timescale 1ns/1ps
module pc_bank_u0_cap_bw (
  input  wire        clk, input wire rst_n,
  output wire        hbm_cmd_valid, input wire hbm_cmd_ready, output wire hbm_cmd_wr,
  output wire [24:0] hbm_cmd_addr, output wire [7:0] hbm_cmd_bursts,
  output wire        hbm_wdata_valid, input wire hbm_wdata_ready, output wire [255:0] hbm_wdata, output wire hbm_wdata_last,
  input  wire        hbm_rdata_valid, output wire hbm_rdata_ready, input wire [255:0] hbm_rdata,
  input  wire        host_req_valid, output wire host_req_ready, input wire host_req_wr,
  input  wire [20:0] host_req_blk_addr, input wire host_req_user_ovr, input wire [1:0] host_req_user_mode, input wire [7:0] host_req_pt_bursts,
  input  wire        host_wdata_valid, output wire host_wdata_ready, input wire [255:0] host_wdata,
  output wire        host_rdata_valid, input wire host_rdata_ready, output wire [255:0] host_rdata, output wire host_rdata_last,
  output wire        host_resp_valid, output wire host_resp_wr, output wire [1:0] host_resp_mode, output wire host_resp_mode4k, output wire host_resp_passthrough,
  output wire        host_resp_bypass, output wire [7:0] host_resp_bursts,
  input  wire        csr_we, input wire [2:0] csr_idx, input wire [20:0] csr_base, input wire [20:0] csr_mask,
  input  wire [1:0]  csr_mode, input wire csr_valid, input wire cfg_passthrough_all, input wire [24:0] cfg_base_burst,
  output reg         avfs_alert,
  input  wire        csr_tier_b, input wire [13:0] cfg_slab_base_id,
  output wire        host_resp_tier_b, output wire host_resp_mtc_hit, output wire host_resp_inplace,
  output reg         compact_req, output wire [13:0] compact_slab_id
);
  initial begin avfs_alert = 1'b0; compact_req = 1'b0; end
  // Loopback data & control through bank boundary so top-level routing buffers are exercised on every bit!
  assign hbm_cmd_valid       = host_req_valid;
  assign hbm_cmd_wr          = host_req_wr;
  assign hbm_cmd_addr        = {4'd0, host_req_blk_addr};
  assign hbm_cmd_bursts      = host_req_pt_bursts;
  assign host_req_ready      = hbm_cmd_ready;
  assign hbm_wdata_valid     = host_wdata_valid;
  assign hbm_wdata           = host_wdata;
  assign hbm_wdata_last      = host_req_user_ovr;
  assign host_wdata_ready    = hbm_wdata_ready;
  assign host_rdata_valid    = hbm_rdata_valid;
  assign host_rdata          = hbm_rdata;
  assign host_rdata_last     = cfg_passthrough_all;
  assign hbm_rdata_ready     = host_rdata_ready;
  assign host_resp_valid     = csr_we;
  assign host_resp_wr        = csr_valid;
  assign host_resp_mode      = csr_mode;
  assign host_resp_mode4k    = csr_tier_b;
  assign host_resp_passthrough = cfg_passthrough_all;
  assign host_resp_bypass    = host_req_user_mode[0];
  assign host_resp_bursts    = {5'd0, csr_idx};
  assign host_resp_tier_b    = csr_tier_b;
  assign host_resp_mtc_hit   = |csr_base;
  assign host_resp_inplace   = |csr_mask;
  assign compact_slab_id     = cfg_slab_base_id ^ cfg_base_burst[13:0];
endmodule

module tb_a1_32pc_spine;
  reg clk = 0; always #1 clk = ~clk;
  reg rst_n = 0;
  reg csr_we = 0, csr_valid = 0, cfg_passthrough_all = 0, csr_tier_b = 0;
  reg [4:0] csr_pc_sel = 0;
  reg [2:0] csr_idx = 0;
  reg [20:0] csr_base = 0, csr_mask = 0;
  reg [1:0] csr_mode = 0;
  reg [24:0] cfg_base_burst = 25'h0100000;
  reg [13:0] cfg_slab_base_id = 14'd4;
  wire avfs_alert_any, compact_req_any;
  wire [31:0] avfs_alert_pc, compact_req_pc;
  reg  [255:0] host_wdata [0:31];
  wire [255:0] hbm_wdata  [0:31];
  reg  [255:0] hbm_rdata  [0:31];
  wire [255:0] host_rdata [0:31];
  wire [31:0]  pc_resp_valid;
  wire [31:0]  pc_resp_pt;
  wire [13:0]  pc_slab_id [0:31];

  hbm3e_u0_1tbs_cap_bw dut (
    .clk(clk), .rst_n(rst_n),
    .csr_we(csr_we), .csr_pc_sel(csr_pc_sel), .csr_idx(csr_idx),
    .csr_base(csr_base), .csr_mask(csr_mask), .csr_mode(csr_mode), .csr_valid(csr_valid),
    .cfg_passthrough_all(cfg_passthrough_all), .cfg_base_burst(cfg_base_burst),
    .avfs_alert_any(avfs_alert_any), .avfs_alert_pc(avfs_alert_pc),
    .csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id),
    .compact_req_any(compact_req_any), .compact_req_pc(compact_req_pc),
    .pc0_hbm_cmd_ready(1'b1), .pc0_hbm_wdata_ready(1'b1), .pc0_hbm_wdata(hbm_wdata[0]),
    .pc0_hbm_rdata_valid(1'b1), .pc0_hbm_rdata(hbm_rdata[0]),
    .pc0_host_req_valid(1'b0), .pc0_host_req_wr(1'b0), .pc0_host_req_blk_addr(21'd0),
    .pc0_host_req_user_ovr(1'b0), .pc0_host_req_user_mode(2'b00), .pc0_host_req_pt_bursts(8'd16),
    .pc0_host_wdata_valid(1'b1), .pc0_host_wdata(host_wdata[0]),
    .pc0_host_rdata_ready(1'b1), .pc0_host_rdata(host_rdata[0]),
    .pc0_host_resp_valid(pc_resp_valid[0]), .pc0_host_resp_passthrough(pc_resp_pt[0]),
    .pc0_compact_slab_id(pc_slab_id[0]),
    .pc1_hbm_cmd_ready(1'b1), .pc1_hbm_wdata_ready(1'b1), .pc1_hbm_wdata(hbm_wdata[1]),
    .pc1_hbm_rdata_valid(1'b1), .pc1_hbm_rdata(hbm_rdata[1]),
    .pc1_host_req_valid(1'b0), .pc1_host_req_wr(1'b0), .pc1_host_req_blk_addr(21'd1),
    .pc1_host_req_user_ovr(1'b0), .pc1_host_req_user_mode(2'b00), .pc1_host_req_pt_bursts(8'd16),
    .pc1_host_wdata_valid(1'b1), .pc1_host_wdata(host_wdata[1]),
    .pc1_host_rdata_ready(1'b1), .pc1_host_rdata(host_rdata[1]),
    .pc1_host_resp_valid(pc_resp_valid[1]), .pc1_host_resp_passthrough(pc_resp_pt[1]),
    .pc1_compact_slab_id(pc_slab_id[1]),
    .pc2_hbm_cmd_ready(1'b1), .pc2_hbm_wdata_ready(1'b1), .pc2_hbm_wdata(hbm_wdata[2]),
    .pc2_hbm_rdata_valid(1'b1), .pc2_hbm_rdata(hbm_rdata[2]),
    .pc2_host_req_valid(1'b0), .pc2_host_req_wr(1'b0), .pc2_host_req_blk_addr(21'd2),
    .pc2_host_req_user_ovr(1'b0), .pc2_host_req_user_mode(2'b00), .pc2_host_req_pt_bursts(8'd16),
    .pc2_host_wdata_valid(1'b1), .pc2_host_wdata(host_wdata[2]),
    .pc2_host_rdata_ready(1'b1), .pc2_host_rdata(host_rdata[2]),
    .pc2_host_resp_valid(pc_resp_valid[2]), .pc2_host_resp_passthrough(pc_resp_pt[2]),
    .pc2_compact_slab_id(pc_slab_id[2]),
    .pc3_hbm_cmd_ready(1'b1), .pc3_hbm_wdata_ready(1'b1), .pc3_hbm_wdata(hbm_wdata[3]),
    .pc3_hbm_rdata_valid(1'b1), .pc3_hbm_rdata(hbm_rdata[3]),
    .pc3_host_req_valid(1'b0), .pc3_host_req_wr(1'b0), .pc3_host_req_blk_addr(21'd3),
    .pc3_host_req_user_ovr(1'b0), .pc3_host_req_user_mode(2'b00), .pc3_host_req_pt_bursts(8'd16),
    .pc3_host_wdata_valid(1'b1), .pc3_host_wdata(host_wdata[3]),
    .pc3_host_rdata_ready(1'b1), .pc3_host_rdata(host_rdata[3]),
    .pc3_host_resp_valid(pc_resp_valid[3]), .pc3_host_resp_passthrough(pc_resp_pt[3]),
    .pc3_compact_slab_id(pc_slab_id[3]),
    .pc4_hbm_cmd_ready(1'b1), .pc4_hbm_wdata_ready(1'b1), .pc4_hbm_wdata(hbm_wdata[4]),
    .pc4_hbm_rdata_valid(1'b1), .pc4_hbm_rdata(hbm_rdata[4]),
    .pc4_host_req_valid(1'b0), .pc4_host_req_wr(1'b0), .pc4_host_req_blk_addr(21'd4),
    .pc4_host_req_user_ovr(1'b0), .pc4_host_req_user_mode(2'b00), .pc4_host_req_pt_bursts(8'd16),
    .pc4_host_wdata_valid(1'b1), .pc4_host_wdata(host_wdata[4]),
    .pc4_host_rdata_ready(1'b1), .pc4_host_rdata(host_rdata[4]),
    .pc4_host_resp_valid(pc_resp_valid[4]), .pc4_host_resp_passthrough(pc_resp_pt[4]),
    .pc4_compact_slab_id(pc_slab_id[4]),
    .pc5_hbm_cmd_ready(1'b1), .pc5_hbm_wdata_ready(1'b1), .pc5_hbm_wdata(hbm_wdata[5]),
    .pc5_hbm_rdata_valid(1'b1), .pc5_hbm_rdata(hbm_rdata[5]),
    .pc5_host_req_valid(1'b0), .pc5_host_req_wr(1'b0), .pc5_host_req_blk_addr(21'd5),
    .pc5_host_req_user_ovr(1'b0), .pc5_host_req_user_mode(2'b00), .pc5_host_req_pt_bursts(8'd16),
    .pc5_host_wdata_valid(1'b1), .pc5_host_wdata(host_wdata[5]),
    .pc5_host_rdata_ready(1'b1), .pc5_host_rdata(host_rdata[5]),
    .pc5_host_resp_valid(pc_resp_valid[5]), .pc5_host_resp_passthrough(pc_resp_pt[5]),
    .pc5_compact_slab_id(pc_slab_id[5]),
    .pc6_hbm_cmd_ready(1'b1), .pc6_hbm_wdata_ready(1'b1), .pc6_hbm_wdata(hbm_wdata[6]),
    .pc6_hbm_rdata_valid(1'b1), .pc6_hbm_rdata(hbm_rdata[6]),
    .pc6_host_req_valid(1'b0), .pc6_host_req_wr(1'b0), .pc6_host_req_blk_addr(21'd6),
    .pc6_host_req_user_ovr(1'b0), .pc6_host_req_user_mode(2'b00), .pc6_host_req_pt_bursts(8'd16),
    .pc6_host_wdata_valid(1'b1), .pc6_host_wdata(host_wdata[6]),
    .pc6_host_rdata_ready(1'b1), .pc6_host_rdata(host_rdata[6]),
    .pc6_host_resp_valid(pc_resp_valid[6]), .pc6_host_resp_passthrough(pc_resp_pt[6]),
    .pc6_compact_slab_id(pc_slab_id[6]),
    .pc7_hbm_cmd_ready(1'b1), .pc7_hbm_wdata_ready(1'b1), .pc7_hbm_wdata(hbm_wdata[7]),
    .pc7_hbm_rdata_valid(1'b1), .pc7_hbm_rdata(hbm_rdata[7]),
    .pc7_host_req_valid(1'b0), .pc7_host_req_wr(1'b0), .pc7_host_req_blk_addr(21'd7),
    .pc7_host_req_user_ovr(1'b0), .pc7_host_req_user_mode(2'b00), .pc7_host_req_pt_bursts(8'd16),
    .pc7_host_wdata_valid(1'b1), .pc7_host_wdata(host_wdata[7]),
    .pc7_host_rdata_ready(1'b1), .pc7_host_rdata(host_rdata[7]),
    .pc7_host_resp_valid(pc_resp_valid[7]), .pc7_host_resp_passthrough(pc_resp_pt[7]),
    .pc7_compact_slab_id(pc_slab_id[7]),
    .pc8_hbm_cmd_ready(1'b1), .pc8_hbm_wdata_ready(1'b1), .pc8_hbm_wdata(hbm_wdata[8]),
    .pc8_hbm_rdata_valid(1'b1), .pc8_hbm_rdata(hbm_rdata[8]),
    .pc8_host_req_valid(1'b0), .pc8_host_req_wr(1'b0), .pc8_host_req_blk_addr(21'd8),
    .pc8_host_req_user_ovr(1'b0), .pc8_host_req_user_mode(2'b00), .pc8_host_req_pt_bursts(8'd16),
    .pc8_host_wdata_valid(1'b1), .pc8_host_wdata(host_wdata[8]),
    .pc8_host_rdata_ready(1'b1), .pc8_host_rdata(host_rdata[8]),
    .pc8_host_resp_valid(pc_resp_valid[8]), .pc8_host_resp_passthrough(pc_resp_pt[8]),
    .pc8_compact_slab_id(pc_slab_id[8]),
    .pc9_hbm_cmd_ready(1'b1), .pc9_hbm_wdata_ready(1'b1), .pc9_hbm_wdata(hbm_wdata[9]),
    .pc9_hbm_rdata_valid(1'b1), .pc9_hbm_rdata(hbm_rdata[9]),
    .pc9_host_req_valid(1'b0), .pc9_host_req_wr(1'b0), .pc9_host_req_blk_addr(21'd9),
    .pc9_host_req_user_ovr(1'b0), .pc9_host_req_user_mode(2'b00), .pc9_host_req_pt_bursts(8'd16),
    .pc9_host_wdata_valid(1'b1), .pc9_host_wdata(host_wdata[9]),
    .pc9_host_rdata_ready(1'b1), .pc9_host_rdata(host_rdata[9]),
    .pc9_host_resp_valid(pc_resp_valid[9]), .pc9_host_resp_passthrough(pc_resp_pt[9]),
    .pc9_compact_slab_id(pc_slab_id[9]),
    .pc10_hbm_cmd_ready(1'b1), .pc10_hbm_wdata_ready(1'b1), .pc10_hbm_wdata(hbm_wdata[10]),
    .pc10_hbm_rdata_valid(1'b1), .pc10_hbm_rdata(hbm_rdata[10]),
    .pc10_host_req_valid(1'b0), .pc10_host_req_wr(1'b0), .pc10_host_req_blk_addr(21'd10),
    .pc10_host_req_user_ovr(1'b0), .pc10_host_req_user_mode(2'b00), .pc10_host_req_pt_bursts(8'd16),
    .pc10_host_wdata_valid(1'b1), .pc10_host_wdata(host_wdata[10]),
    .pc10_host_rdata_ready(1'b1), .pc10_host_rdata(host_rdata[10]),
    .pc10_host_resp_valid(pc_resp_valid[10]), .pc10_host_resp_passthrough(pc_resp_pt[10]),
    .pc10_compact_slab_id(pc_slab_id[10]),
    .pc11_hbm_cmd_ready(1'b1), .pc11_hbm_wdata_ready(1'b1), .pc11_hbm_wdata(hbm_wdata[11]),
    .pc11_hbm_rdata_valid(1'b1), .pc11_hbm_rdata(hbm_rdata[11]),
    .pc11_host_req_valid(1'b0), .pc11_host_req_wr(1'b0), .pc11_host_req_blk_addr(21'd11),
    .pc11_host_req_user_ovr(1'b0), .pc11_host_req_user_mode(2'b00), .pc11_host_req_pt_bursts(8'd16),
    .pc11_host_wdata_valid(1'b1), .pc11_host_wdata(host_wdata[11]),
    .pc11_host_rdata_ready(1'b1), .pc11_host_rdata(host_rdata[11]),
    .pc11_host_resp_valid(pc_resp_valid[11]), .pc11_host_resp_passthrough(pc_resp_pt[11]),
    .pc11_compact_slab_id(pc_slab_id[11]),
    .pc12_hbm_cmd_ready(1'b1), .pc12_hbm_wdata_ready(1'b1), .pc12_hbm_wdata(hbm_wdata[12]),
    .pc12_hbm_rdata_valid(1'b1), .pc12_hbm_rdata(hbm_rdata[12]),
    .pc12_host_req_valid(1'b0), .pc12_host_req_wr(1'b0), .pc12_host_req_blk_addr(21'd12),
    .pc12_host_req_user_ovr(1'b0), .pc12_host_req_user_mode(2'b00), .pc12_host_req_pt_bursts(8'd16),
    .pc12_host_wdata_valid(1'b1), .pc12_host_wdata(host_wdata[12]),
    .pc12_host_rdata_ready(1'b1), .pc12_host_rdata(host_rdata[12]),
    .pc12_host_resp_valid(pc_resp_valid[12]), .pc12_host_resp_passthrough(pc_resp_pt[12]),
    .pc12_compact_slab_id(pc_slab_id[12]),
    .pc13_hbm_cmd_ready(1'b1), .pc13_hbm_wdata_ready(1'b1), .pc13_hbm_wdata(hbm_wdata[13]),
    .pc13_hbm_rdata_valid(1'b1), .pc13_hbm_rdata(hbm_rdata[13]),
    .pc13_host_req_valid(1'b0), .pc13_host_req_wr(1'b0), .pc13_host_req_blk_addr(21'd13),
    .pc13_host_req_user_ovr(1'b0), .pc13_host_req_user_mode(2'b00), .pc13_host_req_pt_bursts(8'd16),
    .pc13_host_wdata_valid(1'b1), .pc13_host_wdata(host_wdata[13]),
    .pc13_host_rdata_ready(1'b1), .pc13_host_rdata(host_rdata[13]),
    .pc13_host_resp_valid(pc_resp_valid[13]), .pc13_host_resp_passthrough(pc_resp_pt[13]),
    .pc13_compact_slab_id(pc_slab_id[13]),
    .pc14_hbm_cmd_ready(1'b1), .pc14_hbm_wdata_ready(1'b1), .pc14_hbm_wdata(hbm_wdata[14]),
    .pc14_hbm_rdata_valid(1'b1), .pc14_hbm_rdata(hbm_rdata[14]),
    .pc14_host_req_valid(1'b0), .pc14_host_req_wr(1'b0), .pc14_host_req_blk_addr(21'd14),
    .pc14_host_req_user_ovr(1'b0), .pc14_host_req_user_mode(2'b00), .pc14_host_req_pt_bursts(8'd16),
    .pc14_host_wdata_valid(1'b1), .pc14_host_wdata(host_wdata[14]),
    .pc14_host_rdata_ready(1'b1), .pc14_host_rdata(host_rdata[14]),
    .pc14_host_resp_valid(pc_resp_valid[14]), .pc14_host_resp_passthrough(pc_resp_pt[14]),
    .pc14_compact_slab_id(pc_slab_id[14]),
    .pc15_hbm_cmd_ready(1'b1), .pc15_hbm_wdata_ready(1'b1), .pc15_hbm_wdata(hbm_wdata[15]),
    .pc15_hbm_rdata_valid(1'b1), .pc15_hbm_rdata(hbm_rdata[15]),
    .pc15_host_req_valid(1'b0), .pc15_host_req_wr(1'b0), .pc15_host_req_blk_addr(21'd15),
    .pc15_host_req_user_ovr(1'b0), .pc15_host_req_user_mode(2'b00), .pc15_host_req_pt_bursts(8'd16),
    .pc15_host_wdata_valid(1'b1), .pc15_host_wdata(host_wdata[15]),
    .pc15_host_rdata_ready(1'b1), .pc15_host_rdata(host_rdata[15]),
    .pc15_host_resp_valid(pc_resp_valid[15]), .pc15_host_resp_passthrough(pc_resp_pt[15]),
    .pc15_compact_slab_id(pc_slab_id[15]),
    .pc16_hbm_cmd_ready(1'b1), .pc16_hbm_wdata_ready(1'b1), .pc16_hbm_wdata(hbm_wdata[16]),
    .pc16_hbm_rdata_valid(1'b1), .pc16_hbm_rdata(hbm_rdata[16]),
    .pc16_host_req_valid(1'b0), .pc16_host_req_wr(1'b0), .pc16_host_req_blk_addr(21'd16),
    .pc16_host_req_user_ovr(1'b0), .pc16_host_req_user_mode(2'b00), .pc16_host_req_pt_bursts(8'd16),
    .pc16_host_wdata_valid(1'b1), .pc16_host_wdata(host_wdata[16]),
    .pc16_host_rdata_ready(1'b1), .pc16_host_rdata(host_rdata[16]),
    .pc16_host_resp_valid(pc_resp_valid[16]), .pc16_host_resp_passthrough(pc_resp_pt[16]),
    .pc16_compact_slab_id(pc_slab_id[16]),
    .pc17_hbm_cmd_ready(1'b1), .pc17_hbm_wdata_ready(1'b1), .pc17_hbm_wdata(hbm_wdata[17]),
    .pc17_hbm_rdata_valid(1'b1), .pc17_hbm_rdata(hbm_rdata[17]),
    .pc17_host_req_valid(1'b0), .pc17_host_req_wr(1'b0), .pc17_host_req_blk_addr(21'd17),
    .pc17_host_req_user_ovr(1'b0), .pc17_host_req_user_mode(2'b00), .pc17_host_req_pt_bursts(8'd16),
    .pc17_host_wdata_valid(1'b1), .pc17_host_wdata(host_wdata[17]),
    .pc17_host_rdata_ready(1'b1), .pc17_host_rdata(host_rdata[17]),
    .pc17_host_resp_valid(pc_resp_valid[17]), .pc17_host_resp_passthrough(pc_resp_pt[17]),
    .pc17_compact_slab_id(pc_slab_id[17]),
    .pc18_hbm_cmd_ready(1'b1), .pc18_hbm_wdata_ready(1'b1), .pc18_hbm_wdata(hbm_wdata[18]),
    .pc18_hbm_rdata_valid(1'b1), .pc18_hbm_rdata(hbm_rdata[18]),
    .pc18_host_req_valid(1'b0), .pc18_host_req_wr(1'b0), .pc18_host_req_blk_addr(21'd18),
    .pc18_host_req_user_ovr(1'b0), .pc18_host_req_user_mode(2'b00), .pc18_host_req_pt_bursts(8'd16),
    .pc18_host_wdata_valid(1'b1), .pc18_host_wdata(host_wdata[18]),
    .pc18_host_rdata_ready(1'b1), .pc18_host_rdata(host_rdata[18]),
    .pc18_host_resp_valid(pc_resp_valid[18]), .pc18_host_resp_passthrough(pc_resp_pt[18]),
    .pc18_compact_slab_id(pc_slab_id[18]),
    .pc19_hbm_cmd_ready(1'b1), .pc19_hbm_wdata_ready(1'b1), .pc19_hbm_wdata(hbm_wdata[19]),
    .pc19_hbm_rdata_valid(1'b1), .pc19_hbm_rdata(hbm_rdata[19]),
    .pc19_host_req_valid(1'b0), .pc19_host_req_wr(1'b0), .pc19_host_req_blk_addr(21'd19),
    .pc19_host_req_user_ovr(1'b0), .pc19_host_req_user_mode(2'b00), .pc19_host_req_pt_bursts(8'd16),
    .pc19_host_wdata_valid(1'b1), .pc19_host_wdata(host_wdata[19]),
    .pc19_host_rdata_ready(1'b1), .pc19_host_rdata(host_rdata[19]),
    .pc19_host_resp_valid(pc_resp_valid[19]), .pc19_host_resp_passthrough(pc_resp_pt[19]),
    .pc19_compact_slab_id(pc_slab_id[19]),
    .pc20_hbm_cmd_ready(1'b1), .pc20_hbm_wdata_ready(1'b1), .pc20_hbm_wdata(hbm_wdata[20]),
    .pc20_hbm_rdata_valid(1'b1), .pc20_hbm_rdata(hbm_rdata[20]),
    .pc20_host_req_valid(1'b0), .pc20_host_req_wr(1'b0), .pc20_host_req_blk_addr(21'd20),
    .pc20_host_req_user_ovr(1'b0), .pc20_host_req_user_mode(2'b00), .pc20_host_req_pt_bursts(8'd16),
    .pc20_host_wdata_valid(1'b1), .pc20_host_wdata(host_wdata[20]),
    .pc20_host_rdata_ready(1'b1), .pc20_host_rdata(host_rdata[20]),
    .pc20_host_resp_valid(pc_resp_valid[20]), .pc20_host_resp_passthrough(pc_resp_pt[20]),
    .pc20_compact_slab_id(pc_slab_id[20]),
    .pc21_hbm_cmd_ready(1'b1), .pc21_hbm_wdata_ready(1'b1), .pc21_hbm_wdata(hbm_wdata[21]),
    .pc21_hbm_rdata_valid(1'b1), .pc21_hbm_rdata(hbm_rdata[21]),
    .pc21_host_req_valid(1'b0), .pc21_host_req_wr(1'b0), .pc21_host_req_blk_addr(21'd21),
    .pc21_host_req_user_ovr(1'b0), .pc21_host_req_user_mode(2'b00), .pc21_host_req_pt_bursts(8'd16),
    .pc21_host_wdata_valid(1'b1), .pc21_host_wdata(host_wdata[21]),
    .pc21_host_rdata_ready(1'b1), .pc21_host_rdata(host_rdata[21]),
    .pc21_host_resp_valid(pc_resp_valid[21]), .pc21_host_resp_passthrough(pc_resp_pt[21]),
    .pc21_compact_slab_id(pc_slab_id[21]),
    .pc22_hbm_cmd_ready(1'b1), .pc22_hbm_wdata_ready(1'b1), .pc22_hbm_wdata(hbm_wdata[22]),
    .pc22_hbm_rdata_valid(1'b1), .pc22_hbm_rdata(hbm_rdata[22]),
    .pc22_host_req_valid(1'b0), .pc22_host_req_wr(1'b0), .pc22_host_req_blk_addr(21'd22),
    .pc22_host_req_user_ovr(1'b0), .pc22_host_req_user_mode(2'b00), .pc22_host_req_pt_bursts(8'd16),
    .pc22_host_wdata_valid(1'b1), .pc22_host_wdata(host_wdata[22]),
    .pc22_host_rdata_ready(1'b1), .pc22_host_rdata(host_rdata[22]),
    .pc22_host_resp_valid(pc_resp_valid[22]), .pc22_host_resp_passthrough(pc_resp_pt[22]),
    .pc22_compact_slab_id(pc_slab_id[22]),
    .pc23_hbm_cmd_ready(1'b1), .pc23_hbm_wdata_ready(1'b1), .pc23_hbm_wdata(hbm_wdata[23]),
    .pc23_hbm_rdata_valid(1'b1), .pc23_hbm_rdata(hbm_rdata[23]),
    .pc23_host_req_valid(1'b0), .pc23_host_req_wr(1'b0), .pc23_host_req_blk_addr(21'd23),
    .pc23_host_req_user_ovr(1'b0), .pc23_host_req_user_mode(2'b00), .pc23_host_req_pt_bursts(8'd16),
    .pc23_host_wdata_valid(1'b1), .pc23_host_wdata(host_wdata[23]),
    .pc23_host_rdata_ready(1'b1), .pc23_host_rdata(host_rdata[23]),
    .pc23_host_resp_valid(pc_resp_valid[23]), .pc23_host_resp_passthrough(pc_resp_pt[23]),
    .pc23_compact_slab_id(pc_slab_id[23]),
    .pc24_hbm_cmd_ready(1'b1), .pc24_hbm_wdata_ready(1'b1), .pc24_hbm_wdata(hbm_wdata[24]),
    .pc24_hbm_rdata_valid(1'b1), .pc24_hbm_rdata(hbm_rdata[24]),
    .pc24_host_req_valid(1'b0), .pc24_host_req_wr(1'b0), .pc24_host_req_blk_addr(21'd24),
    .pc24_host_req_user_ovr(1'b0), .pc24_host_req_user_mode(2'b00), .pc24_host_req_pt_bursts(8'd16),
    .pc24_host_wdata_valid(1'b1), .pc24_host_wdata(host_wdata[24]),
    .pc24_host_rdata_ready(1'b1), .pc24_host_rdata(host_rdata[24]),
    .pc24_host_resp_valid(pc_resp_valid[24]), .pc24_host_resp_passthrough(pc_resp_pt[24]),
    .pc24_compact_slab_id(pc_slab_id[24]),
    .pc25_hbm_cmd_ready(1'b1), .pc25_hbm_wdata_ready(1'b1), .pc25_hbm_wdata(hbm_wdata[25]),
    .pc25_hbm_rdata_valid(1'b1), .pc25_hbm_rdata(hbm_rdata[25]),
    .pc25_host_req_valid(1'b0), .pc25_host_req_wr(1'b0), .pc25_host_req_blk_addr(21'd25),
    .pc25_host_req_user_ovr(1'b0), .pc25_host_req_user_mode(2'b00), .pc25_host_req_pt_bursts(8'd16),
    .pc25_host_wdata_valid(1'b1), .pc25_host_wdata(host_wdata[25]),
    .pc25_host_rdata_ready(1'b1), .pc25_host_rdata(host_rdata[25]),
    .pc25_host_resp_valid(pc_resp_valid[25]), .pc25_host_resp_passthrough(pc_resp_pt[25]),
    .pc25_compact_slab_id(pc_slab_id[25]),
    .pc26_hbm_cmd_ready(1'b1), .pc26_hbm_wdata_ready(1'b1), .pc26_hbm_wdata(hbm_wdata[26]),
    .pc26_hbm_rdata_valid(1'b1), .pc26_hbm_rdata(hbm_rdata[26]),
    .pc26_host_req_valid(1'b0), .pc26_host_req_wr(1'b0), .pc26_host_req_blk_addr(21'd26),
    .pc26_host_req_user_ovr(1'b0), .pc26_host_req_user_mode(2'b00), .pc26_host_req_pt_bursts(8'd16),
    .pc26_host_wdata_valid(1'b1), .pc26_host_wdata(host_wdata[26]),
    .pc26_host_rdata_ready(1'b1), .pc26_host_rdata(host_rdata[26]),
    .pc26_host_resp_valid(pc_resp_valid[26]), .pc26_host_resp_passthrough(pc_resp_pt[26]),
    .pc26_compact_slab_id(pc_slab_id[26]),
    .pc27_hbm_cmd_ready(1'b1), .pc27_hbm_wdata_ready(1'b1), .pc27_hbm_wdata(hbm_wdata[27]),
    .pc27_hbm_rdata_valid(1'b1), .pc27_hbm_rdata(hbm_rdata[27]),
    .pc27_host_req_valid(1'b0), .pc27_host_req_wr(1'b0), .pc27_host_req_blk_addr(21'd27),
    .pc27_host_req_user_ovr(1'b0), .pc27_host_req_user_mode(2'b00), .pc27_host_req_pt_bursts(8'd16),
    .pc27_host_wdata_valid(1'b1), .pc27_host_wdata(host_wdata[27]),
    .pc27_host_rdata_ready(1'b1), .pc27_host_rdata(host_rdata[27]),
    .pc27_host_resp_valid(pc_resp_valid[27]), .pc27_host_resp_passthrough(pc_resp_pt[27]),
    .pc27_compact_slab_id(pc_slab_id[27]),
    .pc28_hbm_cmd_ready(1'b1), .pc28_hbm_wdata_ready(1'b1), .pc28_hbm_wdata(hbm_wdata[28]),
    .pc28_hbm_rdata_valid(1'b1), .pc28_hbm_rdata(hbm_rdata[28]),
    .pc28_host_req_valid(1'b0), .pc28_host_req_wr(1'b0), .pc28_host_req_blk_addr(21'd28),
    .pc28_host_req_user_ovr(1'b0), .pc28_host_req_user_mode(2'b00), .pc28_host_req_pt_bursts(8'd16),
    .pc28_host_wdata_valid(1'b1), .pc28_host_wdata(host_wdata[28]),
    .pc28_host_rdata_ready(1'b1), .pc28_host_rdata(host_rdata[28]),
    .pc28_host_resp_valid(pc_resp_valid[28]), .pc28_host_resp_passthrough(pc_resp_pt[28]),
    .pc28_compact_slab_id(pc_slab_id[28]),
    .pc29_hbm_cmd_ready(1'b1), .pc29_hbm_wdata_ready(1'b1), .pc29_hbm_wdata(hbm_wdata[29]),
    .pc29_hbm_rdata_valid(1'b1), .pc29_hbm_rdata(hbm_rdata[29]),
    .pc29_host_req_valid(1'b0), .pc29_host_req_wr(1'b0), .pc29_host_req_blk_addr(21'd29),
    .pc29_host_req_user_ovr(1'b0), .pc29_host_req_user_mode(2'b00), .pc29_host_req_pt_bursts(8'd16),
    .pc29_host_wdata_valid(1'b1), .pc29_host_wdata(host_wdata[29]),
    .pc29_host_rdata_ready(1'b1), .pc29_host_rdata(host_rdata[29]),
    .pc29_host_resp_valid(pc_resp_valid[29]), .pc29_host_resp_passthrough(pc_resp_pt[29]),
    .pc29_compact_slab_id(pc_slab_id[29]),
    .pc30_hbm_cmd_ready(1'b1), .pc30_hbm_wdata_ready(1'b1), .pc30_hbm_wdata(hbm_wdata[30]),
    .pc30_hbm_rdata_valid(1'b1), .pc30_hbm_rdata(hbm_rdata[30]),
    .pc30_host_req_valid(1'b0), .pc30_host_req_wr(1'b0), .pc30_host_req_blk_addr(21'd30),
    .pc30_host_req_user_ovr(1'b0), .pc30_host_req_user_mode(2'b00), .pc30_host_req_pt_bursts(8'd16),
    .pc30_host_wdata_valid(1'b1), .pc30_host_wdata(host_wdata[30]),
    .pc30_host_rdata_ready(1'b1), .pc30_host_rdata(host_rdata[30]),
    .pc30_host_resp_valid(pc_resp_valid[30]), .pc30_host_resp_passthrough(pc_resp_pt[30]),
    .pc30_compact_slab_id(pc_slab_id[30]),
    .pc31_hbm_cmd_ready(1'b1), .pc31_hbm_wdata_ready(1'b1), .pc31_hbm_wdata(hbm_wdata[31]),
    .pc31_hbm_rdata_valid(1'b1), .pc31_hbm_rdata(hbm_rdata[31]),
    .pc31_host_req_valid(1'b0), .pc31_host_req_wr(1'b0), .pc31_host_req_blk_addr(21'd31),
    .pc31_host_req_user_ovr(1'b0), .pc31_host_req_user_mode(2'b00), .pc31_host_req_pt_bursts(8'd16),
    .pc31_host_wdata_valid(1'b1), .pc31_host_wdata(host_wdata[31]),
    .pc31_host_rdata_ready(1'b1), .pc31_host_rdata(host_rdata[31]),
    .pc31_host_resp_valid(pc_resp_valid[31]), .pc31_host_resp_passthrough(pc_resp_pt[31]),
    .pc31_compact_slab_id(pc_slab_id[31])
  );

  integer i, csr_errs = 0, avfs_errs = 0, comp_errs = 0, bcast_errs = 0, bus_errs = 0, x_errs = 0;
  reg [31:0] exp_mask;
  reg [255:0] pat_w, pat_r;

  task set_avfs_mask;
    input [31:0] m;
    begin
      dut.u_pc_0.avfs_alert = m[0];
      dut.u_pc_1.avfs_alert = m[1];
      dut.u_pc_2.avfs_alert = m[2];
      dut.u_pc_3.avfs_alert = m[3];
      dut.u_pc_4.avfs_alert = m[4];
      dut.u_pc_5.avfs_alert = m[5];
      dut.u_pc_6.avfs_alert = m[6];
      dut.u_pc_7.avfs_alert = m[7];
      dut.u_pc_8.avfs_alert = m[8];
      dut.u_pc_9.avfs_alert = m[9];
      dut.u_pc_10.avfs_alert = m[10];
      dut.u_pc_11.avfs_alert = m[11];
      dut.u_pc_12.avfs_alert = m[12];
      dut.u_pc_13.avfs_alert = m[13];
      dut.u_pc_14.avfs_alert = m[14];
      dut.u_pc_15.avfs_alert = m[15];
      dut.u_pc_16.avfs_alert = m[16];
      dut.u_pc_17.avfs_alert = m[17];
      dut.u_pc_18.avfs_alert = m[18];
      dut.u_pc_19.avfs_alert = m[19];
      dut.u_pc_20.avfs_alert = m[20];
      dut.u_pc_21.avfs_alert = m[21];
      dut.u_pc_22.avfs_alert = m[22];
      dut.u_pc_23.avfs_alert = m[23];
      dut.u_pc_24.avfs_alert = m[24];
      dut.u_pc_25.avfs_alert = m[25];
      dut.u_pc_26.avfs_alert = m[26];
      dut.u_pc_27.avfs_alert = m[27];
      dut.u_pc_28.avfs_alert = m[28];
      dut.u_pc_29.avfs_alert = m[29];
      dut.u_pc_30.avfs_alert = m[30];
      dut.u_pc_31.avfs_alert = m[31];
    end
  endtask
  task set_comp_mask;
    input [31:0] m;
    begin
      dut.u_pc_0.compact_req = m[0];
      dut.u_pc_1.compact_req = m[1];
      dut.u_pc_2.compact_req = m[2];
      dut.u_pc_3.compact_req = m[3];
      dut.u_pc_4.compact_req = m[4];
      dut.u_pc_5.compact_req = m[5];
      dut.u_pc_6.compact_req = m[6];
      dut.u_pc_7.compact_req = m[7];
      dut.u_pc_8.compact_req = m[8];
      dut.u_pc_9.compact_req = m[9];
      dut.u_pc_10.compact_req = m[10];
      dut.u_pc_11.compact_req = m[11];
      dut.u_pc_12.compact_req = m[12];
      dut.u_pc_13.compact_req = m[13];
      dut.u_pc_14.compact_req = m[14];
      dut.u_pc_15.compact_req = m[15];
      dut.u_pc_16.compact_req = m[16];
      dut.u_pc_17.compact_req = m[17];
      dut.u_pc_18.compact_req = m[18];
      dut.u_pc_19.compact_req = m[19];
      dut.u_pc_20.compact_req = m[20];
      dut.u_pc_21.compact_req = m[21];
      dut.u_pc_22.compact_req = m[22];
      dut.u_pc_23.compact_req = m[23];
      dut.u_pc_24.compact_req = m[24];
      dut.u_pc_25.compact_req = m[25];
      dut.u_pc_26.compact_req = m[26];
      dut.u_pc_27.compact_req = m[27];
      dut.u_pc_28.compact_req = m[28];
      dut.u_pc_29.compact_req = m[29];
      dut.u_pc_30.compact_req = m[30];
      dut.u_pc_31.compact_req = m[31];
    end
  endtask

  initial begin
    for (i = 0; i < 32; i = i + 1) begin
      host_wdata[i] = 256'd0;
      hbm_rdata[i]  = 256'd0;
    end
    #5; rst_n = 1'b1; #5;

    // 1. Exhaustive 5->32 CSR decoder test through real SLVT gates (csr_we=0 + all 32 1-hot selects)
    csr_we = 1'b0; csr_pc_sel = 5'd0; #2;
    if (pc_resp_valid !== 32'd0) csr_errs = csr_errs + 1;
    for (i = 0; i < 32; i = i + 1) begin
      csr_we = 1'b1; csr_pc_sel = i[4:0]; #2;
      exp_mask = (32'd1 << i);
      if (pc_resp_valid !== exp_mask) begin
        $display("CSR_ERR sel=%0d got=%h exp=%h", i, pc_resp_valid, exp_mask);
        csr_errs = csr_errs + 1;
      end
    end
    csr_we = 1'b0; #2;

    // 2. Exhaustive 32-way AVFS OR-tree test through real SLVT NOR/NAND/OR tree
    set_avfs_mask(32'd0); #2;
    if (avfs_alert_any !== 1'b0 || avfs_alert_pc !== 32'd0) avfs_errs = avfs_errs + 1;
    for (i = 0; i < 32; i = i + 1) begin
      exp_mask = (32'd1 << i);
      set_avfs_mask(exp_mask); #2;
      if (avfs_alert_any !== 1'b1 || avfs_alert_pc !== exp_mask) begin
        $display("AVFS_ERR pc=%0d any=%b pc_vec=%h", i, avfs_alert_any, avfs_alert_pc);
        avfs_errs = avfs_errs + 1;
      end
    end
    set_avfs_mask(32'hFFFF_FFFF); #2;
    if (avfs_alert_any !== 1'b1 || avfs_alert_pc !== 32'hFFFF_FFFF) avfs_errs = avfs_errs + 1;
    set_avfs_mask(32'd0); #2;

    // 3. Exhaustive 32-way COMPACT_REQ OR-tree test through real SLVT gates
    set_comp_mask(32'd0); #2;
    if (compact_req_any !== 1'b0 || compact_req_pc !== 32'd0) comp_errs = comp_errs + 1;
    for (i = 0; i < 32; i = i + 1) begin
      exp_mask = (32'd1 << i);
      set_comp_mask(exp_mask); #2;
      if (compact_req_any !== 1'b1 || compact_req_pc !== exp_mask) begin
        $display("COMP_ERR pc=%0d any=%b pc_vec=%h", i, compact_req_any, compact_req_pc);
        comp_errs = comp_errs + 1;
      end
    end
    set_comp_mask(32'hFFFF_FFFF); #2;
    if (compact_req_any !== 1'b1 || compact_req_pc !== 32'hFFFF_FFFF) comp_errs = comp_errs + 1;
    set_comp_mask(32'd0); #2;

    // 4. Global broadcast buffers (cfg_passthrough_all, cfg_slab_base_id, cfg_base_burst) to all 32 PCs
    cfg_passthrough_all = 1'b1; cfg_slab_base_id = 14'h2A55; cfg_base_burst = 25'h00015AA; #2;
    if (pc_resp_pt !== 32'hFFFF_FFFF) bcast_errs = bcast_errs + 1;
    for (i = 0; i < 32; i = i + 1) begin
      if (pc_slab_id[i] !== (14'h2A55 ^ 14'h15AA)) bcast_errs = bcast_errs + 1;
    end
    cfg_passthrough_all = 1'b0; #2;
    if (pc_resp_pt !== 32'd0) bcast_errs = bcast_errs + 1;

    // 5. All 32 PCs x 256-bit host_wdata->hbm_wdata AND hbm_rdata->host_rdata (16,384 buffered top wires!)
    for (i = 0; i < 32; i = i + 1) begin
      host_wdata[i] = {8{24'hA5C300, i[7:0]}};
      hbm_rdata[i]  = {8{24'h5A3C00, i[7:0]}};
    end
    #2;
    for (i = 0; i < 32; i = i + 1) begin
      pat_w = {8{24'hA5C300, i[7:0]}};
      pat_r = {8{24'h5A3C00, i[7:0]}};
      if (hbm_wdata[i]  !== pat_w) bus_errs = bus_errs + 1;
      if (host_rdata[i] !== pat_r) bus_errs = bus_errs + 1;
      if (^hbm_wdata[i] === 1'bx || ^host_rdata[i] === 1'bx) x_errs = x_errs + 1;
    end
    // Complement pattern (0xAA/0x55 bit-flip check)
    for (i = 0; i < 32; i = i + 1) begin
      host_wdata[i] = ~{8{24'hA5C300, i[7:0]}};
      hbm_rdata[i]  = ~{8{24'h5A3C00, i[7:0]}};
    end
    #2;
    for (i = 0; i < 32; i = i + 1) begin
      pat_w = ~{8{24'hA5C300, i[7:0]}};
      pat_r = ~{8{24'h5A3C00, i[7:0]}};
      if (hbm_wdata[i]  !== pat_w) bus_errs = bus_errs + 1;
      if (host_rdata[i] !== pat_r) bus_errs = bus_errs + 1;
      if (^hbm_wdata[i] === 1'bx || ^host_rdata[i] === 1'bx) x_errs = x_errs + 1;
    end
    if (^avfs_alert_any === 1'bx || ^compact_req_any === 1'bx || ^pc_resp_valid === 1'bx) x_errs = x_errs + 1;

    $display("A1_SPINE_GLS csr_errs=%0d avfs_errs=%0d comp_errs=%0d bcast_errs=%0d bus_errs=%0d x_errs=%0d",
             csr_errs, avfs_errs, comp_errs, bcast_errs, bus_errs, x_errs);
    $finish;
  end
endmodule
