`timescale 1ns/1ps
// Parameterized 4-state verification testbench for pc_hbm3e_nway_glue_n{2,3,6}
// Compile with -DN_WAY_TEST=2 (or 3 or 6)!
module tb_pc_hbm3e_nway_glue;
`ifdef N_WAY_2
    localparam integer N = 2;
`elsif N_WAY_3
    localparam integer N = 3;
`elsif N_WAY_4
    localparam integer N = 4;
`else
    localparam integer N = 6;
`endif

    reg         clk = 1'b0;
    always #0.5 clk = ~clk;

    reg         rst_n;
    reg         host_req_valid;
    reg  [20:0] host_req_blk_addr;
    reg  [N-1:0] sub_req_ready;
    wire [N-1:0] sub_req_valid;
    wire        host_req_ready;
    wire [2:0]  host_req_routed_sub;

    reg  [N-1:0] sub_resp_valid;
    wire        host_resp_valid;
    wire [2:0]  host_resp_sub_id;

    reg  [N-1:0] sub_hbm_cmd_valid;
    reg         hbm_cmd_ready;
    wire [N-1:0] sub_hbm_cmd_grant;
    wire        hbm_arb_valid;
    wire [2:0]  hbm_arb_sub_id;

    reg  [N-1:0] sub_avfs_alert;
    reg  [N-1:0] sub_compact_req;
    reg  [N-1:0] sub_codec_clk_en;
    wire        avfs_alert_any;
    wire        compact_req_any;
    wire        codec_clk_en_any;

`ifdef N_WAY_2
    pc_hbm3e_nway_glue_n2 dut (
`elsif N_WAY_3
    pc_hbm3e_nway_glue_n3 dut (
`elsif N_WAY_4
    pc_hbm3e_nway_glue_n4 dut (
`else
    pc_hbm3e_nway_glue_n6 dut (
`endif
        .clk(clk), .rst_n(rst_n),
        .host_req_valid(host_req_valid), .host_req_blk_addr(host_req_blk_addr),
        .sub_req_ready(sub_req_ready), .sub_req_valid(sub_req_valid),
        .host_req_ready(host_req_ready), .host_req_routed_sub(host_req_routed_sub),
        .sub_resp_valid(sub_resp_valid), .host_resp_valid(host_resp_valid), .host_resp_sub_id(host_resp_sub_id),
        .sub_hbm_cmd_valid(sub_hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .sub_hbm_cmd_grant(sub_hbm_cmd_grant), .hbm_arb_valid(hbm_arb_valid), .hbm_arb_sub_id(hbm_arb_sub_id),
        .sub_avfs_alert(sub_avfs_alert), .sub_compact_req(sub_compact_req), .sub_codec_clk_en(sub_codec_clk_en),
        .avfs_alert_any(avfs_alert_any), .compact_req_any(compact_req_any), .codec_clk_en_any(codec_clk_en_any)
    );

    integer errs = 0, xprop_errs = 0, b, exp_s, i;
    reg xprop_arm = 1'b0;

    always @(posedge clk) begin
        if (xprop_arm) begin
            if (^({sub_req_valid, host_req_ready, host_req_routed_sub,
                   host_resp_valid, host_resp_sub_id,
                   sub_hbm_cmd_grant, hbm_arb_valid, hbm_arb_sub_id,
                   avfs_alert_any, compact_req_any, codec_clk_en_any}) === 1'bx) begin
                $display("ERROR: X/Z detected on N=%0d glue outputs at t=%0t!", N, $time);
                xprop_errs = xprop_errs + 1;
                errs = errs + 1;
            end
        end
    end

    initial begin
        rst_n = 1'b0;
        host_req_valid = 1'b0; host_req_blk_addr = 21'd0;
        sub_req_ready = {N{1'b1}};
        sub_resp_valid = {N{1'b0}};
        sub_hbm_cmd_valid = {N{1'b0}}; hbm_cmd_ready = 1'b1;
        sub_avfs_alert = {N{1'b0}}; sub_compact_req = {N{1'b0}}; sub_codec_clk_en = {N{1'b0}};

        repeat (5) @(posedge clk);
        #0.1;
        if (host_resp_valid !== 1'b0 || hbm_arb_valid !== 1'b0 ||
            avfs_alert_any !== 1'b0 || compact_req_any !== 1'b0 || codec_clk_en_any !== 1'b0) begin
            $display("ERROR: Reset state mismatch on N=%0d glue!", N);
            errs = errs + 1;
        end
        rst_n = 1'b1;
        @(posedge clk); #0.1; xprop_arm = 1'b1;

        // 1. Exhaustive 16-bank XOR-fold modulo-N demux & ready forwarding check
        for (b = 0; b < 16; b = b + 1) begin
            @(negedge clk);
            host_req_valid = 1'b1;
            host_req_blk_addr = {11'd0, 4'h5, 2'b00, (b[3:0] ^ 4'h5)}; // XOR fold == b!
            exp_s = b % N;
            sub_req_ready = ({{(32-N){1'b0}}, {N{1'b1}}}) & (1 << exp_s);
            #0.2;
            if (host_req_routed_sub !== exp_s[2:0] || sub_req_valid !== (1 << exp_s) || host_req_ready !== 1'b1) begin
                $display("ERROR: Demux bank=%0d N=%0d got sub=%0d v=%b rdy=%b exp=%0d",
                         b, N, host_req_routed_sub, sub_req_valid, host_req_ready, exp_s);
                errs = errs + 1;
            end
            sub_req_ready = ~(1 << exp_s);
            #0.2;
            if (host_req_ready !== 1'b0) begin
                $display("ERROR: Ready mux bank=%0d N=%0d expected 0 got %b", b, N, host_req_ready);
                errs = errs + 1;
            end
        end
        @(negedge clk); host_req_valid = 1'b0; sub_req_ready = {N{1'b1}};

        // 2. Fair round-robin Host response & HBM command arbiters (all N active for 2*N cycles)
        @(negedge clk);
        sub_resp_valid    = {N{1'b1}};
        sub_hbm_cmd_valid = {N{1'b1}};
        hbm_cmd_ready     = 1'b1;
        for (i = 0; i < 2 * N; i = i + 1) begin
            @(posedge clk); #0.1;
            if (host_resp_valid !== 1'b1 || host_resp_sub_id !== (i % N)) begin
                $display("ERROR: RR resp cycle %0d got v=%b id=%0d exp=%0d", i, host_resp_valid, host_resp_sub_id, i % N);
                errs = errs + 1;
            end
            if (hbm_arb_valid !== 1'b1 || hbm_arb_sub_id !== (i % N)) begin
                $display("ERROR: RR hbm cycle %0d got v=%b id=%0d exp=%0d", i, hbm_arb_valid, hbm_arb_sub_id, i % N);
                errs = errs + 1;
            end
        end
        // HBM stall check (hbm_cmd_ready = 0 -> grant=0, hbm_arb_valid=0)
        @(negedge clk); hbm_cmd_ready = 1'b0; sub_resp_valid = {N{1'b0}}; #0.1;
        if (sub_hbm_cmd_grant !== {N{1'b0}}) begin
            $display("ERROR: HBM grant nonzero during stall: %b", sub_hbm_cmd_grant);
            errs = errs + 1;
        end
        @(posedge clk); #0.1;
        if (hbm_arb_valid !== 1'b0) begin
            $display("ERROR: hbm_arb_valid asserted during stall!");
            errs = errs + 1;
        end

        // 3. Global spine OR-reduction checks (incl. Pass-Through codec_clk_en_any == 0)
        @(negedge clk);
        sub_hbm_cmd_valid = {N{1'b0}};
        sub_avfs_alert    = 1'b1 << (N - 1);
        sub_compact_req   = 1'b1;
        sub_codec_clk_en  = {N{1'b0}};
        #0.2;
        if (avfs_alert_any !== 1'b1 || compact_req_any !== 1'b1 || codec_clk_en_any !== 1'b0) begin
            $display("ERROR: Spine OR check 1 failed: avfs=%b comp=%b clk=%b", avfs_alert_any, compact_req_any, codec_clk_en_any);
            errs = errs + 1;
        end
        sub_codec_clk_en = 1'b1 << (N - 1);
        #0.2;
        if (codec_clk_en_any !== 1'b1) begin
            $display("ERROR: Spine OR check 2 failed: clk=%b", codec_clk_en_any);
            errs = errs + 1;
        end

        $display("NWAY_GLUE_N%0d_SUMMARY xprop=%0d IVERILOG_ERRS=%0d", N, xprop_errs, errs);
        $finish;
    end
endmodule
