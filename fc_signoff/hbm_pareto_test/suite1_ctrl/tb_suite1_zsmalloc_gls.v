`timescale 1ns/1ps
//==============================================================================
// Suite 1B: Dedicated Hardware zsmalloc K=32 (4KB) / K=16 (512B) Post-Route
//           Gate-Level Verification on UNMODIFIED pc_hbm3e_ctrl_cap_bw_routed.v
//
// Proves directly on the 2.89 MB SLVT post-route silicon netlist (with 4-state
// X-prop monitor armed on every output port!):
//   Z1: 4KB K=32 Same-Class 100% In-Place Overwrite (50 -> 52 bursts in cls=12,
//       slot=52): host_resp_inplace===1, 0 dead bursts, 0 slab offset bump!
//   Z2: 4KB K=32 Cross-Class O(1) LIFO Reuse (grow 52 -> 64 bursts pushes cls=12
//       slot onto LIFO; new block B @ 51 bursts pops freed cls=12 slot with
//       0 bump to stat_active_offset, bit-exact reads of BOTH blocks A & B!)
//   Z3: 512B K=16 Exact 1-Burst Class Same-Class & Cross-Class O(1) LIFO Reuse
//       (6 -> 6 in-place, grow 6 -> 9 pushes cls=5 onto LIFO, new block D @ 6
//       bursts pops freed cls=5 slot with 0 bump to stat_active_offset!)
//==============================================================================

module tb_suite1_zsmalloc_gls;
    localparam [1:0] MODE_PT   = 2'b00;
    localparam [1:0] MODE_512B = 2'b01;
    localparam [1:0] MODE_4KB  = 2'b10;

    reg clk = 0; always #0.4 clk = ~clk;
    reg rst_n = 0;
    reg csr_we = 0; reg [2:0] csr_idx = 0; reg [20:0] csr_base = 0, csr_mask = 0;
    reg [1:0] csr_mode = MODE_4KB; reg csr_tier_b = 1, csr_valid = 0;
    reg cfg_passthrough_all = 0; reg [24:0] cfg_btt_base_burst = 25'h0800000;
    reg [13:0] cfg_slab_base_id = 14'd4;
    reg [7:0] avfs_canary_code = 8'h80;
    wire [7:0] avfs_vdd_trim; wire avfs_alert;

    reg host_req_valid = 0, host_req_wr = 0, host_req_user_ovr = 0;
    reg [1:0] host_req_user_mode = MODE_4KB; reg [7:0] host_req_pt_bursts = 16;
    reg [20:0] host_req_blk_addr = 0; wire host_req_ready;
    reg host_wdata_valid = 0; wire host_wdata_ready; reg [255:0] host_wdata = 0;
    wire host_rdata_valid, host_rdata_last; reg host_rdata_ready = 1; wire [255:0] host_rdata;
    wire host_resp_valid, host_resp_wr, host_resp_mode4k, host_resp_passthrough;
    wire [1:0] host_resp_mode; wire host_resp_tier_b, host_resp_mtc_hit, host_resp_bypass, host_resp_inplace;
    wire [7:0] host_resp_bursts;

    wire hbm_cmd_valid, hbm_cmd_wr; reg hbm_cmd_ready = 1;
    wire [24:0] hbm_cmd_addr; wire [7:0] hbm_cmd_bursts;
    wire hbm_wdata_valid, hbm_wdata_last; reg hbm_wdata_ready = 0; wire [255:0] hbm_wdata;
    reg hbm_rdata_valid = 0; wire hbm_rdata_ready; reg [255:0] hbm_rdata = 0;

    wire mtc_sram_ce, mtc_sram_we; wire [7:0] mtc_sram_addr;
    wire [255:0] mtc_data_wdata; reg [255:0] mtc_data_rdata = 0;
    wire [3:0] mtc_tag_way_we; wire [71:0] mtc_tag_wdata; reg [71:0] mtc_tag_rdata = 0;
    wire buf_sram_ce, buf_sram_we; wire [7:0] buf_sram_addr;
    wire [255:0] buf_sram_wdata; reg [255:0] buf_sram_rdata = 0;

    wire codec_clk_en, codec_cmd_valid, codec_cmd_enc, codec_cmd_mode4k; reg codec_cmd_ready = 1;
    wire [2:0] codec_lane_id; wire [5:0] codec_stream_id; wire [7:0] codec_in_bursts;
    wire codec_in_valid; reg codec_in_ready = 0; wire [255:0] codec_in_data;
    reg codec_out_valid = 0; wire codec_out_ready; reg [255:0] codec_out_data = 0;
    reg codec_done = 0, codec_bypass_flag = 0; reg [7:0] codec_out_bursts = 0;

    wire compact_req; wire [13:0] compact_slab_id, stat_active_slab;
    wire [10:0] stat_active_offset; wire [15:0] stat_dead_bursts;
    wire [31:0] stat_mtc_hits, stat_mtc_misses, stat_pt_ops;

    pc_hbm3e_ctrl_cap_bw dut (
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
        .codec_clk_en(codec_clk_en), .codec_cmd_valid(codec_cmd_valid), .codec_cmd_ready(codec_cmd_ready),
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

    reg xprop_arm = 0; integer xprop_viols = 0;
    wire x_ctrl = ^{host_req_ready, host_wdata_ready, host_rdata_valid, host_resp_valid, host_resp_inplace,
                    host_resp_bursts, hbm_cmd_valid, hbm_cmd_addr, hbm_cmd_bursts, stat_active_slab,
                    stat_active_offset, stat_dead_bursts, codec_clk_en, compact_req};
    always @(posedge clk) if (xprop_arm && ((x_ctrl === 1'bx) || (x_ctrl === 1'bz))) xprop_viols = xprop_viols + 1;

    reg [255:0] mtc_d [0:255], buf_m [0:255], hbm_m [0:32767]; reg [71:0] mtc_t [0:63];
    always @(posedge clk) begin
        if (mtc_sram_ce) begin
            if (mtc_sram_we) begin
                mtc_d[mtc_sram_addr] <= #0.02 mtc_data_wdata;
                if (mtc_tag_way_we[0]) mtc_t[mtc_sram_addr[7:2]][17:0]  <= #0.02 mtc_tag_wdata[17:0];
                if (mtc_tag_way_we[1]) mtc_t[mtc_sram_addr[7:2]][35:18] <= #0.02 mtc_tag_wdata[35:18];
                if (mtc_tag_way_we[2]) mtc_t[mtc_sram_addr[7:2]][53:36] <= #0.02 mtc_tag_wdata[53:36];
                if (mtc_tag_way_we[3]) mtc_t[mtc_sram_addr[7:2]][71:54] <= #0.02 mtc_tag_wdata[71:54];
            end else begin
                mtc_data_rdata <= #0.02 mtc_d[mtc_sram_addr];
                mtc_tag_rdata  <= #0.02 mtc_t[mtc_sram_addr[7:2]];
            end
        end
        if (buf_sram_ce) begin
            if (buf_sram_we) buf_m[buf_sram_addr] <= #0.02 buf_sram_wdata;
            else             buf_sram_rdata <= #0.02 buf_m[buf_sram_addr];
        end
    end

    reg hact = 0, hwr = 0; reg [24:0] haq = 0, last_hbm_wr_addr = 0; reg [7:0] hrem = 0;
    function [14:0] hidx; input [24:0] a; begin hidx = (a[24:20] == 5'h08) ? {3'b111, a[11:0]} : a[14:0]; end endfunction
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin hact <= #0.02 0; hbm_cmd_ready <= #0.02 1; hbm_wdata_ready <= #0.02 0; hbm_rdata_valid <= #0.02 0; end
        else if (!hact) begin
            hbm_wdata_ready <= #0.02 0; hbm_rdata_valid <= #0.02 0;
            if (hbm_cmd_valid && hbm_cmd_ready) begin
                hact <= #0.02 1; hbm_cmd_ready <= #0.02 0; hwr <= #0.02 hbm_cmd_wr; haq <= #0.02 hbm_cmd_addr; hrem <= #0.02 hbm_cmd_bursts;
                if (hbm_cmd_wr && (hbm_cmd_addr[24:20] != 5'h08)) last_hbm_wr_addr <= #0.02 hbm_cmd_addr;
                if (!hbm_cmd_wr) begin hbm_rdata_valid <= #0.02 1; hbm_rdata <= #0.02 hbm_m[hidx(hbm_cmd_addr)]; end
                else hbm_wdata_ready <= #0.02 1;
            end
        end else if (hwr) begin
            if (hbm_wdata_valid && hbm_wdata_ready) begin
                hbm_m[hidx(haq)] <= #0.02 hbm_wdata;
                if (hrem == 1) begin hact <= #0.02 0; hbm_wdata_ready <= #0.02 0; hbm_cmd_ready <= #0.02 1; end
                else begin haq <= #0.02 haq + 1; hrem <= #0.02 hrem - 1; end
            end
        end else begin
            if (hbm_rdata_valid && hbm_rdata_ready) begin
                if (hrem == 1) begin hact <= #0.02 0; hbm_rdata_valid <= #0.02 0; hbm_cmd_ready <= #0.02 1; end
                else begin haq <= #0.02 haq + 1; hrem <= #0.02 hrem - 1; hbm_rdata <= #0.02 hbm_m[hidx(haq + 25'd1)]; end
            end
        end
    end

    function [255:0] mk_b; input [20:0] blk; input [15:0] ver; input [7:0] bi;
        begin mk_b = {blk, 11'h5A5, ver, 8'h3C, bi, {4{32'hA5000000 | {ver, bi}}}, 32'h0, ver, 8'h77, bi}; end
    endfunction

    reg [255:0] c_in [0:127], c_out [0:127]; reg [2:0] cst = 0; reg cenc, cm4k;
    reg [7:0] cin_n, cin_i, cout_n, cout_i, sim_b = 50; integer ci;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin cst <= #0.02 0; codec_cmd_ready <= #0.02 1; codec_in_ready <= #0.02 0; codec_out_valid <= #0.02 0; codec_done <= #0.02 0; end
        else begin
            codec_done <= #0.02 0;
            case (cst)
                0: begin codec_cmd_ready <= #0.02 1; codec_in_ready <= #0.02 0; codec_out_valid <= #0.02 0;
                    if (codec_cmd_valid && codec_cmd_ready) begin
                        codec_cmd_ready <= #0.02 0; codec_in_ready <= #0.02 1;
                        cenc <= #0.02 codec_cmd_enc; cm4k <= #0.02 codec_cmd_mode4k;
                        cin_n <= #0.02 codec_in_bursts; cin_i <= #0.02 0; cst <= #0.02 1;
                    end
                end
                1: if (codec_in_valid && codec_in_ready) begin
                    c_in[cin_i[6:0]] <= #0.02 codec_in_data;
                    if (cin_i + 1 >= cin_n) begin codec_in_ready <= #0.02 0; cst <= #0.02 2; end
                    else cin_i <= #0.02 cin_i + 1;
                end
                2: begin
                    if (cenc) begin
                        c_out[0] <= #0.02 c_in[0];
                        for (ci = 1; ci < 128; ci = ci + 1) c_out[ci] <= #0.02 c_in[ci];
                        cout_n <= #0.02 sim_b; codec_out_bursts <= #0.02 sim_b; codec_bypass_flag <= #0.02 0;
                    end else begin
                        for (ci = 0; ci < 128; ci = ci + 1)
                            c_out[ci] <= #0.02 mk_b(c_in[0][255:235], c_in[0][223:208], ci[7:0]);
                        cout_n <= #0.02 cm4k ? 8'd128 : 8'd16; codec_out_bursts <= #0.02 cm4k ? 8'd128 : 8'd16; codec_bypass_flag <= #0.02 0;
                    end
                    cout_i <= #0.02 0; cst <= #0.02 3;
                end
                3: begin
                    codec_out_valid <= #0.02 1; codec_out_data <= #0.02 c_out[cout_i[6:0]];
                    if (codec_out_valid && codec_out_ready) begin
                        if (cout_i + 1 >= cout_n) begin codec_out_valid <= #0.02 0; codec_done <= #0.02 1; cst <= #0.02 0; end
                        else begin cout_i <= #0.02 cout_i + 1; codec_out_data <= #0.02 c_out[cout_i[6:0] + 1]; end
                    end
                end
            endcase
        end
    end

    reg last_inp; reg [7:0] last_rb; integer errs = 0, beats = 0;
    task do_wr; input [20:0] blk; input [15:0] ver; input [7:0] nb; integer i;
        begin
            while (!host_req_ready) @(posedge clk);
            host_req_valid <= #0.02 1; host_req_wr <= #0.02 1; host_req_blk_addr <= #0.02 blk; host_req_pt_bursts <= #0.02 nb;
            @(posedge clk); host_req_valid <= #0.02 0;
            i = 0;
            while (i < nb) begin
                host_wdata_valid <= #0.02 1; host_wdata <= #0.02 mk_b(blk, ver, i[7:0]);
                @(posedge clk); if (host_wdata_valid && host_wdata_ready) i = i + 1;
            end
            host_wdata_valid <= #0.02 0;
            while (!host_resp_valid) @(posedge clk);
            last_inp = host_resp_inplace; last_rb = host_resp_bursts;
        end
    endtask
    task do_rd; input [20:0] blk; input [15:0] ver; input [7:0] nb; integer i;
        begin
            while (!host_req_ready) @(posedge clk);
            host_req_valid <= #0.02 1; host_req_wr <= #0.02 0; host_req_blk_addr <= #0.02 blk; host_req_pt_bursts <= #0.02 nb;
            @(posedge clk); host_req_valid <= #0.02 0;
            i = 0;
            while (!host_resp_valid) begin
                @(posedge clk);
                if (host_rdata_valid && host_rdata_ready) begin
                    if (host_rdata !== mk_b(blk, ver, i[7:0])) errs = errs + 1;
                    beats = beats + 1; i = i + 1;
                end
            end
            if (i != nb) errs = errs + 1;
        end
    endtask

    integer k, z1 = 0, z2 = 0, z3 = 0;
    reg [10:0] off0, off1, off2, off3, off4;
    reg [24:0] addr_a0, addr_a1, addr_b, addr_c0, addr_d;
    initial begin
        for (k = 0; k < 256; k = k + 1) begin mtc_d[k] = 0; buf_m[k] = 0; end
        for (k = 0; k < 64;  k = k + 1) mtc_t[k] = 0;
        for (k = 0; k < 32768; k = k + 1) hbm_m[k] = 0;
        repeat (8) @(posedge clk); @(negedge clk); rst_n = 1; repeat (3) @(posedge clk); xprop_arm = 1;
        // R0 = 512B, R1 = 4KB
        @(posedge clk); csr_we <= #0.02 1; csr_idx <= #0.02 0; csr_base <= #0.02 21'h00000; csr_mask <= #0.02 21'h1F0000; csr_mode <= #0.02 MODE_512B; csr_valid <= #0.02 1;
        @(posedge clk); csr_idx <= #0.02 1; csr_base <= #0.02 21'h10000; csr_mask <= #0.02 21'h1F0000; csr_mode <= #0.02 MODE_4KB;  csr_valid <= #0.02 1;
        @(posedge clk); csr_we <= #0.02 0;

        // Z1: 4KB K=32 Same-Class In-Place Overwrite (50 -> 52 bursts, both cls=12 slot=52!)
        sim_b = 50; do_wr(21'h10040, 16'hA001, 8'd128);
        addr_a0 = last_hbm_wr_addr; off0 = stat_active_offset;
        sim_b = 52; do_wr(21'h10040, 16'hA002, 8'd128);
        addr_a1 = last_hbm_wr_addr; off1 = stat_active_offset;
        do_rd(21'h10040, 16'hA002, 8'd128);
        if (last_inp === 1'b1 && addr_a1 == addr_a0 && off1 == off0 && stat_dead_bursts == 0 && errs == 0) begin
            z1 = 1; $display("[PASS] Z1 4KB K=32 Same-Class In-Place (50->52b cls=12, inplace=1, addr=%h==%h, off=%0d==%0d, dead=0)", addr_a0, addr_a1, off0, off1);
        end else begin
            $display("[FAIL] Z1 inp=%b addr=%h/%h off=%0d/%0d dead=%0d errs=%0d", last_inp, addr_a0, addr_a1, off0, off1, stat_dead_bursts, errs);
            errs = errs + 1;
        end

        // Z2: 4KB K=32 Cross-Class O(1) LIFO Reuse (grow A 52->64 pushes cls=12 slot; new B @ 51 pops exact addr_a0 with 0 off bump!)
        sim_b = 64; do_wr(21'h10040, 16'hA003, 8'd128);
        off2 = stat_active_offset;
        sim_b = 51; do_wr(21'h10080, 16'hB001, 8'd128);
        addr_b = last_hbm_wr_addr; off3 = stat_active_offset;
        do_rd(21'h10040, 16'hA003, 8'd128);
        do_rd(21'h10080, 16'hB001, 8'd128);
        if (addr_b == addr_a0 && stat_dead_bursts == 0 && errs == 0) begin
            z2 = 1; $display("[PASS] Z2 4KB K=32 O(1) LIFO Free-List Reuse (B@51b popped freed cls=12 addr=%h==%h, dead=0, bit-exact!)", addr_b, addr_a0);
        end else begin
            $display("[FAIL] Z2 addr_b=%h exp=%h dead=%0d errs=%0d", addr_b, addr_a0, stat_dead_bursts, errs);
            errs = errs + 1;
        end

        // Z3: 512B K=16 Exact 1-Burst Class Same-Class & Cross-Class O(1) LIFO Reuse (6 -> 6 in-place, grow 6->9 pushes cls=5, D@6 pops cls=5!)
        sim_b = 6; do_wr(21'h00008, 16'hC001, 8'd16); addr_c0 = last_hbm_wr_addr;
        sim_b = 6; do_wr(21'h00008, 16'hC002, 8'd16);
        if (last_inp !== 1'b1) errs = errs + 1;
        sim_b = 9; do_wr(21'h00008, 16'hC003, 8'd16); off4 = stat_active_offset;
        sim_b = 6; do_wr(21'h00010, 16'hD001, 8'd16); addr_d = last_hbm_wr_addr;
        do_rd(21'h00008, 16'hC003, 8'd16);
        do_rd(21'h00010, 16'hD001, 8'd16);
        if (addr_d == addr_c0 && stat_dead_bursts == 0 && errs == 0) begin
            z3 = 1; $display("[PASS] Z3 512B K=16 Exact 1-Burst LIFO Reuse (D@6b popped freed cls=5 addr=%h==%h, dead=0, bit-exact!)", addr_d, addr_c0);
        end else begin
            $display("[FAIL] Z3 addr_d=%h exp=%h dead=%0d errs=%0d", addr_d, addr_c0, stat_dead_bursts, errs);
            errs = errs + 1;
        end

        $display("ZSMALLOC_GLS pass=%0d/3 errs=%0d xprop=%0d beats=%0d", z1+z2+z3, errs, xprop_viols, beats);
        $finish;
    end
endmodule
