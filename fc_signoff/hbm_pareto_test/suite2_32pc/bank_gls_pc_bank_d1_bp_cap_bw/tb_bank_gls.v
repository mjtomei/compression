`timescale 1ns/1ps
module d1_k2_2l_bitpar_lane_tile (
    input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,
    input wire [3:0] stream_id, input wire [31:0] lane_in, output reg [31:0] lane_out
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) lane_out <= #0.02 32'd0;
        else if (lane_en) lane_out <= #0.02 lane_in ^ {4{8'hA5}};
    end
endmodule

module tb_bank_gls;
    reg clk = 0; always #0.4 clk = ~clk;
    reg rst_n = 0;
    wire hbm_cmd_valid, hbm_cmd_wr, hbm_wdata_valid, hbm_wdata_last, hbm_rdata_ready;
    reg hbm_cmd_ready = 1, hbm_wdata_ready = 0, hbm_rdata_valid = 0;
    wire [24:0] hbm_cmd_addr; wire [7:0] hbm_cmd_bursts;
    wire [255:0] hbm_wdata; reg [255:0] hbm_rdata = 0;
    reg host_req_valid = 0, host_req_wr = 0, host_req_user_ovr = 0;
    reg [20:0] host_req_blk_addr = 0; reg [1:0] host_req_user_mode = 0; reg [7:0] host_req_pt_bursts = 16;
    wire host_req_ready, host_wdata_ready, host_rdata_valid, host_rdata_last;
    reg host_wdata_valid = 0, host_rdata_ready = 1;
    reg [255:0] host_wdata = 0; wire [255:0] host_rdata;
    wire host_resp_valid, host_resp_wr, host_resp_mode4k, host_resp_passthrough, host_resp_bypass;
    wire [1:0] host_resp_mode; wire [7:0] host_resp_bursts;
    wire host_resp_tier_b, host_resp_mtc_hit, host_resp_inplace, avfs_alert, compact_req;
    wire [13:0] compact_slab_id;
    reg csr_we = 0, csr_valid = 0, cfg_passthrough_all = 0, csr_tier_b = 1;
    reg [2:0] csr_idx = 0; reg [20:0] csr_base = 0, csr_mask = 0; reg [1:0] csr_mode = 0;
    reg [24:0] cfg_base_burst = 25'h0800000; reg [13:0] cfg_slab_base_id = 14'd4;

    pc_bank_d1_bp_cap_bw dut (
        .clk(clk), .rst_n(rst_n),
        .hbm_cmd_valid(hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready), .hbm_cmd_wr(hbm_cmd_wr),
        .hbm_cmd_addr(hbm_cmd_addr), .hbm_cmd_bursts(hbm_cmd_bursts),
        .hbm_wdata_valid(hbm_wdata_valid), .hbm_wdata_ready(hbm_wdata_ready), .hbm_wdata(hbm_wdata), .hbm_wdata_last(hbm_wdata_last),
        .hbm_rdata_valid(hbm_rdata_valid), .hbm_rdata_ready(hbm_rdata_ready), .hbm_rdata(hbm_rdata),
        .host_req_valid(host_req_valid), .host_req_ready(host_req_ready), .host_req_wr(host_req_wr),
        .host_req_blk_addr(host_req_blk_addr), .host_req_user_ovr(host_req_user_ovr),
        .host_req_user_mode(host_req_user_mode), .host_req_pt_bursts(host_req_pt_bursts),
        .host_wdata_valid(host_wdata_valid), .host_wdata_ready(host_wdata_ready), .host_wdata(host_wdata),
        .host_rdata_valid(host_rdata_valid), .host_rdata_ready(host_rdata_ready), .host_rdata(host_rdata), .host_rdata_last(host_rdata_last),
        .host_resp_valid(host_resp_valid), .host_resp_wr(host_resp_wr), .host_resp_mode(host_resp_mode),
        .host_resp_mode4k(host_resp_mode4k), .host_resp_passthrough(host_resp_passthrough),
        .host_resp_bypass(host_resp_bypass), .host_resp_bursts(host_resp_bursts),
        .csr_we(csr_we), .csr_idx(csr_idx), .csr_base(csr_base), .csr_mask(csr_mask),
        .csr_mode(csr_mode), .csr_valid(csr_valid), .cfg_passthrough_all(cfg_passthrough_all),
        .cfg_base_burst(cfg_base_burst), .avfs_alert(avfs_alert),
        .csr_tier_b(csr_tier_b), .cfg_slab_base_id(cfg_slab_base_id),
        .host_resp_tier_b(host_resp_tier_b), .host_resp_mtc_hit(host_resp_mtc_hit),
        .host_resp_inplace(host_resp_inplace), .compact_req(compact_req), .compact_slab_id(compact_slab_id)
    );

    reg [255:0] hbm [0:4095];
    reg hact = 0, hwr = 0; reg [24:0] haq = 0; reg [7:0] hrem = 0;
    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin hact <= #0.02 0; hbm_cmd_ready <= #0.02 1; hbm_wdata_ready <= #0.02 0; hbm_rdata_valid <= #0.02 0; end
        else if (!hact) begin
            hbm_wdata_ready <= #0.02 0; hbm_rdata_valid <= #0.02 0;
            if (hbm_cmd_valid && hbm_cmd_ready) begin
                hact <= #0.02 1; hbm_cmd_ready <= #0.02 0; hwr <= #0.02 hbm_cmd_wr; haq <= #0.02 hbm_cmd_addr; hrem <= #0.02 hbm_cmd_bursts;
                if (!hbm_cmd_wr) begin hbm_rdata_valid <= #0.02 1; hbm_rdata <= #0.02 hbm[hbm_cmd_addr[11:0]]; end
                else hbm_wdata_ready <= #0.02 1;
            end
        end else if (hwr) begin
            if (hbm_wdata_valid && hbm_wdata_ready) begin
                hbm[haq[11:0]] <= #0.02 hbm_wdata;
                if (hrem == 1) begin hact <= #0.02 0; hbm_wdata_ready <= #0.02 0; hbm_cmd_ready <= #0.02 1; end
                else begin haq <= #0.02 haq + 1; hrem <= #0.02 hrem - 1; end
            end
        end else begin
            if (hbm_rdata_valid && hbm_rdata_ready) begin
                if (hrem == 1) begin hact <= #0.02 0; hbm_rdata_valid <= #0.02 0; hbm_cmd_ready <= #0.02 1; end
                else begin haq <= #0.02 haq + 1; hrem <= #0.02 hrem - 1; hbm_rdata <= #0.02 hbm[haq[11:0] + 12'd1]; end
            end
        end
    end

    integer pt_errs = 0, pt_beats = 0, pt_clken_viols = 0, c4k_deadlock = 0, c512_deadlock = 0, wd = 0;
    reg [7:0] c4k_b = 0, c512_b = 0; reg c4k_bp = 0, c512_bp = 0;
    initial begin
        for (k = 0; k < 4096; k = k + 1) hbm[k] = 0;
        repeat (8) @(posedge clk); @(negedge clk); rst_n = 1; repeat (4) @(posedge clk);
        // Program RMT: 0->PT, 1->4KB, 2->512B
        @(posedge clk); csr_we <= #0.02 1; csr_idx <= #0.02 0; csr_base <= #0.02 21'h20000; csr_mask <= #0.02 21'h1F0000; csr_mode <= #0.02 2'b00; csr_valid <= #0.02 1;
        @(posedge clk); csr_idx <= #0.02 1; csr_base <= #0.02 21'h10000; csr_mask <= #0.02 21'h1F0000; csr_mode <= #0.02 2'b10; csr_valid <= #0.02 1;
        @(posedge clk); csr_idx <= #0.02 2; csr_base <= #0.02 21'h00000; csr_mask <= #0.02 21'h1F0000; csr_mode <= #0.02 2'b01; csr_valid <= #0.02 1;
        @(posedge clk); csr_we <= #0.02 0;

        // 1) Pass-Through 16-beat Write + Read (FULL POST-ROUTE BANK + FULL POST-ROUTE 3.0MB CTRL!)
        @(posedge clk); host_req_valid <= #0.02 1; host_req_wr <= #0.02 1; host_req_blk_addr <= #0.02 21'h20010; host_req_pt_bursts <= #0.02 8'd16;
        @(posedge clk); host_req_valid <= #0.02 0;
        k = 0; wd = 0;
        while (k < 16 && wd < 200) begin
            host_wdata_valid <= #0.02 1; host_wdata <= #0.02 {8{24'hCAFE00, k[7:0]}};
            @(posedge clk); wd = wd + 1;
            if (dut.u_ctrl.codec_clk_en !== 1'b0) pt_clken_viols = pt_clken_viols + 1;
            if (host_wdata_valid && host_wdata_ready) k = k + 1;
        end
        host_wdata_valid <= #0.02 0;
        while (!host_resp_valid && wd < 300) begin @(posedge clk); wd = wd + 1; end

        @(posedge clk); host_req_valid <= #0.02 1; host_req_wr <= #0.02 0; host_req_blk_addr <= #0.02 21'h20010; host_req_pt_bursts <= #0.02 8'd16;
        @(posedge clk); host_req_valid <= #0.02 0;
        k = 0; wd = 0;
        while (!host_resp_valid && wd < 400) begin
            @(posedge clk); wd = wd + 1;
            if (dut.u_ctrl.codec_clk_en !== 1'b0) pt_clken_viols = pt_clken_viols + 1;
            if (host_rdata_valid && host_rdata_ready) begin
                if (host_rdata !== {8{24'hCAFE00, k[7:0]}}) pt_errs = pt_errs + 1;
                pt_beats = pt_beats + 1; k = k + 1;
            end
        end
        if (pt_beats != 16) pt_errs = pt_errs + 1;

        // 2) 4KB Compressed Write (FULL POST-ROUTE BANK + POST-ROUTE CTRL!)
        while (!host_req_ready) @(posedge clk);
        @(posedge clk); host_req_valid <= #0.02 1; host_req_wr <= #0.02 1; host_req_blk_addr <= #0.02 21'h10040; host_req_pt_bursts <= #0.02 8'd128;
        @(posedge clk); host_req_valid <= #0.02 0;
        k = 0; wd = 0;
        while (k < 128 && wd < 500) begin
            host_wdata_valid <= #0.02 1; host_wdata <= #0.02 {8{24'hBEEF00, k[7:0]}};
            @(posedge clk); wd = wd + 1;
            if (host_wdata_valid && host_wdata_ready) k = k + 1;
        end
        host_wdata_valid <= #0.02 0;
        wd = 0;
        while (!host_resp_valid && wd < 600) begin @(posedge clk); wd = wd + 1; end
        if (!host_resp_valid) c4k_deadlock = 1; else begin c4k_b = host_resp_bursts; c4k_bp = host_resp_bypass; end

        // 3) 512B Compressed Write (verifies NO forced bypass=1!)
        while (!host_req_ready && wd < 700) begin @(posedge clk); wd = wd + 1; end
        @(posedge clk); host_req_valid <= #0.02 1; host_req_wr <= #0.02 1; host_req_blk_addr <= #0.02 21'h00010; host_req_pt_bursts <= #0.02 8'd16;
        @(posedge clk); host_req_valid <= #0.02 0;
        k = 0; wd = 0;
        while (k < 16 && wd < 300) begin
            host_wdata_valid <= #0.02 1; host_wdata <= #0.02 {8{24'hFACE00, k[7:0]}};
            @(posedge clk); wd = wd + 1;
            if (host_wdata_valid && host_wdata_ready) k = k + 1;
        end
        host_wdata_valid <= #0.02 0;
        wd = 0;
        while (!host_resp_valid && wd < 400) begin @(posedge clk); wd = wd + 1; end
        if (!host_resp_valid) c512_deadlock = 1; else begin c512_b = host_resp_bursts; c512_bp = host_resp_bypass; end

        $display("GLS_BANK_AUDIT pt_errs=%0d pt_beats=%0d pt_clken_viols=%0d c4k_deadlock=%0d c4k_b=%0d c4k_bp=%0d c512_deadlock=%0d c512_b=%0d c512_bp=%0d",
                 pt_errs, pt_beats, pt_clken_viols, c4k_deadlock, c4k_b, c4k_bp, c512_deadlock, c512_b, c512_bp);
        $finish;
    end
endmodule
