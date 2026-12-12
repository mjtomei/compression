`timescale 1ns/1ps
// Exact FINAL BUG-02-fixed synchronous-reset pc_codec_lane_arbiter RTL from %49
// (0 DFFASRHQN flops, 34x DFFHQNx1 when synthesized in SLVT!)
// Extended with optional dynamic compressed-burst override ports (cfg_dyn_en=0
// keeps 100% identical behavior to fixed COMP_BURSTS_4K / COMP_BURSTS_512 silicon!)
module pc_codec_lane_arbiter #(
  parameter [7:0] COMP_BURSTS_4K  = 8'd67,
  parameter [7:0] COMP_BURSTS_512 = 8'd9
)(
  input  wire         clk,
  input  wire         rst_n,
  input  wire         codec_clk_en,
  input  wire         codec_cmd_valid,
  output wire         codec_cmd_ready,
  input  wire         codec_cmd_enc,
  input  wire         codec_cmd_mode4k,
  input  wire [7:0]   codec_in_bursts,
  input  wire         codec_in_valid,
  output wire         codec_in_ready,
  input  wire [255:0] codec_in_data,
  output wire         codec_out_valid,
  input  wire         codec_out_ready,
  output wire [255:0] codec_out_data,
  output wire         codec_done,
  output wire         codec_bypass_flag,
  output wire [7:0]   codec_out_bursts,
  input  wire [255:0] lane_out_bus,
  // Optional Stage-1 architectural dynamic compressed-size feed (tie cfg_dyn_en=0 for fixed silicon!)
  input  wire         cfg_dyn_en,
  input  wire [7:0]   cfg_dyn_4k,
  input  wire [7:0]   cfg_dyn_512
);
  localparam [1:0] ARB_IDLE = 2'd0, ARB_IN = 2'd1, ARB_OUT = 2'd2;
  reg [1:0] arb_st;
  reg       r_enc, r_mode4k, r_bypass;
  reg [7:0] r_in_cnt, r_in_tot, r_out_cnt, r_out_tot;
  wire [7:0] eff_4k   = cfg_dyn_en ? cfg_dyn_4k  : COMP_BURSTS_4K;
  wire [7:0] eff_512  = cfg_dyn_en ? cfg_dyn_512 : COMP_BURSTS_512;
  wire [7:0] raw_tot  = r_mode4k ? 8'd128 : 8'd16;
  wire [7:0] comp_tot = r_mode4k ? eff_4k : eff_512;
  assign codec_cmd_ready   = (arb_st == ARB_IDLE);
  assign codec_in_ready    = (arb_st == ARB_IN);
  assign codec_out_valid   = (arb_st == ARB_OUT);
  assign codec_out_data    = lane_out_bus;
  assign codec_bypass_flag = r_bypass;
  assign codec_out_bursts  = r_bypass ? raw_tot : comp_tot;
  assign codec_done        = (arb_st == ARB_OUT) && codec_out_ready && (r_out_cnt == (r_out_tot - 8'd1));
  always @(posedge clk) begin
    if (!rst_n) begin
      arb_st <= #0.02 ARB_IDLE; r_enc <= #0.02 1'b0; r_mode4k <= #0.02 1'b0; r_bypass <= #0.02 1'b0;
      r_in_cnt <= #0.02 8'd0; r_in_tot <= #0.02 8'd1; r_out_cnt <= #0.02 8'd0; r_out_tot <= #0.02 8'd1;
    end else if (codec_clk_en) begin
      case (arb_st)
        ARB_IDLE: if (codec_cmd_valid) begin
          r_enc <= #0.02 codec_cmd_enc; r_mode4k <= #0.02 codec_cmd_mode4k; r_bypass <= #0.02 1'b0;
          r_in_cnt <= #0.02 8'd0; r_in_tot <= #0.02 (codec_in_bursts == 8'd0) ? 8'd1 : codec_in_bursts;
          r_out_cnt <= #0.02 8'd0; arb_st <= #0.02 ARB_IN;
        end
        ARB_IN: if (codec_in_valid) begin
          if (r_in_cnt == 8'd0) r_bypass <= #0.02 r_enc && (codec_in_data[255:252] == 4'hE);
          if (r_in_cnt == (r_in_tot - 8'd1)) begin
            r_out_cnt <= #0.02 8'd0;
            if (r_enc) begin
              if ((r_in_cnt == 8'd0) ? (codec_in_data[255:252] == 4'hE) : r_bypass) r_out_tot <= #0.02 raw_tot;
              else r_out_tot <= #0.02 comp_tot;
            end else r_out_tot <= #0.02 raw_tot;
            arb_st <= #0.02 ARB_OUT;
          end else r_in_cnt <= #0.02 r_in_cnt + 8'd1;
        end
        ARB_OUT: if (codec_out_ready) begin
          if (r_out_cnt == (r_out_tot - 8'd1)) arb_st <= #0.02 ARB_IDLE;
          else r_out_cnt <= #0.02 r_out_cnt + 8'd1;
        end
        default: arb_st <= #0.02 ARB_IDLE;
      endcase
    end else arb_st <= #0.02 ARB_IDLE;
  end
endmodule
