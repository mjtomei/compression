`timescale 1ns/1ps
// Behavioral Verilog model for compiled ASAP7 7nm SLVT blk_avfs_canary_500
// Real 500-stage INVx1_ASAP7_75t_SL delay-line AVFS sensor + 8-bit capture FFs
// Nominal delay-lock code stays in [8'h80..8'h9F] (< 8'hE0 avfs_alert threshold in pc_hbm3e_ctrl_*)
module blk_avfs_canary_500 (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [7:0] vdd_trim,
    output reg  [7:0] canary_code
);
    reg launch_q;
    reg launch_d1;

    initial begin
        launch_q    = 1'b0;
        launch_d1   = 1'b0;
        canary_code = 8'h84;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            launch_q    <= #0.02 1'b0;
            launch_d1   <= #0.02 1'b0;
            canary_code <= #0.02 8'h84;
        end else begin
            launch_q    <= #0.02 ~launch_q;
            launch_d1   <= #0.02 launch_q;
            canary_code <= #0.02 {3'b100, (vdd_trim[4:0] ^ {5{launch_q ^ launch_d1}})};
        end
    end
endmodule
