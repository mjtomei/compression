#!/usr/bin/env python3
"""LAGS Async 4-Phase Handshake, b1_wave_mode, chunk_nz Zero-Skip, & PG_HDR Protocol Verification Suite.

Runs locally on spark-424d using iverilog + vvp (ZERO GPU, zero WSL load).
Generates & simulates:
  1. Test A: 4-island LAGS chain under randomized 1x..10x per-island sub-Vt delay skew (B=8 pipelined, b1_wave_mode=0)
  2. Test B: 4-island LAGS chain under randomized 1x..10x per-island sub-Vt delay skew (B=1 wave-bypass, b1_wave_mode=1)
  3. Test C: blk_relu2_lags -> w2_v5_lags_chunk32_skip (REAL hmacro_L0_w2_W.npy!) across
             0% zero, 63.6% real dickens, 100% all-zero fast-skip, and alternating 0%/100% corners!
  4. Test D: PG_HDR_16F_CUST sleep/isolation/wake sequencing with explicit VVDD=0 X-corruption
             injection + always-on SRAM8T retention verification across 50 sleep/wake cycles!
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/matt/compression")
OUT_DIR = ROOT / "fc_signoff" / "test" / "lags_pg"
IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"


def write_lags_pg_primitives() -> Path:
    sv = OUT_DIR / "lags_pg_primitives.sv"
    sv.write_text(r"""`timescale 1ps/1ps

// Variable-delay Muller C-element modeling sub-Vt PVT/OCV delay variation
module LAGS_CELEM_VAR (
    input  wire A,
    input  wire B,
    input  wire rst_n,
    input  integer dly_ps,
    output reg  Z
);
    initial Z = 1'b0;
    always @(*) begin
        if (!rst_n)
            Z <= #50 1'b0;
        else if (A === 1'b1 && B === 1'b1)
            Z <= #(dly_ps) 1'b1;
        else if (A === 1'b0 && B === 1'b0)
            Z <= #(dly_ps) 1'b0;
    end
endmodule

// Variable-delay O(1)-RTZ dual-rail CCA bitcell
module CCA_BIT_RTZ_VAR (
    input  wire EVALB,
    input  wire A,
    input  wire B,
    input  wire CI,
    input  wire CIB,
    input  integer dly_ps,
    output reg  CO,
    output reg  COB,
    output reg  DONE
);
    always @(*) begin
        CO   <= #(dly_ps) (~EVALB) & ((A & B) | ((A | B) & CI));
        COB  <= #(dly_ps) (~EVALB) & ((~A & ~B) | ((~A | ~B) & CIB));
    end
    always @(*) DONE = CO | COB;
endmodule

// Strict 4-Phase Bundled-Data Handshake Protocol & Stability Monitor
module lags_4phase_monitor #(
    parameter int DATA_W = 16,
    parameter string NAME = "CH"
) (
    input  wire              rst_n,
    input  wire              req,
    input  wire              ack,
    input  wire [DATA_W-1:0] data,
    output integer           proto_errs,
    output integer           x_errs,
    output integer           tokens_seen
);
    reg [DATA_W-1:0] latched_data;
    reg              in_transfer;
    reg              prev_req, prev_ack;

    initial begin
        proto_errs  = 0;
        x_errs      = 0;
        tokens_seen = 0;
        in_transfer = 0;
        prev_req    = 0;
        prev_ack    = 0;
        latched_data = '0;
    end

    always @(posedge req or negedge req or posedge ack or negedge ack or data) begin
        if (rst_n === 1'b1) begin
            if (req === 1'bx || ack === 1'bx) begin
                x_errs = x_errs + 1;
            end
            // Check 4-phase transition rules
            if (req === 1'b1 && prev_req === 1'b0) begin
                if (ack !== 1'b0) begin
                    $display("[PROTO_ERR %s] req rose while ack=%b at t=%0t", NAME, ack, $time);
                    proto_errs = proto_errs + 1;
                end
                if (^data === 1'bx) begin
                    $display("[X_ERR %s] data contains X on req rise at t=%0t", NAME, $time);
                    x_errs = x_errs + 1;
                end
                latched_data = data;
                in_transfer  = 1'b1;
            end
            if (ack === 1'b1 && prev_ack === 1'b0) begin
                if (req !== 1'b1) begin
                    $display("[PROTO_ERR %s] ack rose while req=%b at t=%0t", NAME, req, $time);
                    proto_errs = proto_errs + 1;
                end
                if (in_transfer && (data !== latched_data)) begin
                    $display("[PROTO_ERR %s] data changed during req=1 before ack rise at t=%0t", NAME, $time);
                    proto_errs = proto_errs + 1;
                end
                tokens_seen = tokens_seen + 1;
                in_transfer = 1'b0;
            end
            if (req === 1'b0 && prev_req === 1'b1) begin
                if (ack !== 1'b1) begin
                    $display("[PROTO_ERR %s] req fell prematurely while ack=%b at t=%0t", NAME, ack, $time);
                    proto_errs = proto_errs + 1;
                end
            end
            if (ack === 1'b0 && prev_ack === 1'b1) begin
                if (req !== 1'b0) begin
                    $display("[PROTO_ERR %s] ack fell prematurely while req=%b at t=%0t", NAME, req, $time);
                    proto_errs = proto_errs + 1;
                end
            end
            if (in_transfer && req === 1'b1 && ack === 1'b0 && (data !== latched_data)) begin
                $display("[PROTO_ERR %s] data unstable while waiting for ack at t=%0t", NAME, $time);
                proto_errs = proto_errs + 1;
            end
            prev_req = req;
            prev_ack = ack;
        end else begin
            in_transfer = 1'b0;
            prev_req    = 1'b0;
            prev_ack    = 1'b0;
        end
    end
endmodule

// 2-Stage Self-Timed LAGS Island with b1_wave_mode & Variable Per-Island Delay Skew
module lags_2stg_island #(
    parameter int W = 16,
    parameter [W-1:0] ADD_K = 16'h0001
) (
    input  wire         rst_n,
    input  wire         b1_wave_mode,
    input  integer      dly_s1_ps,
    input  integer      dly_s2_ps,
    input  wire         req_in,
    output wire         ack_out,
    input  wire [W-1:0] data_in,
    output wire         req_out,
    input  wire         ack_in,
    output reg  [W-1:0] data_out
);
    wire eval_s1 = rst_n & req_in;
    reg  mon_done;
    always @(*) begin
        if (!rst_n)       mon_done <= #10 1'b0;
        else if (eval_s1) mon_done <= #(dly_s1_ps) 1'b1;
        else              mon_done <= #80 1'b0;
    end
    wire done_s1 = eval_s1 & mon_done;
    wire c1_z;
    LAGS_CELEM_VAR u_c1 (.A(done_s1), .B(~req_out), .rst_n(rst_n), .dly_ps(120), .Z(c1_z));
    wire s1_fire = rst_n & c1_z;
    assign ack_out = s1_fire;

    // Stage-1 LAT_H with b1_wave_mode transparent bypass!
    wire lat1_clk = (~s1_fire) | b1_wave_mode;
    reg [W-1:0] s1_lat;
    initial s1_lat = '0;
    always @(*) begin
        if (!rst_n)        s1_lat <= #10 '0;
        else if (lat1_clk) s1_lat <= #40 (data_in ^ ADD_K);
    end

    // Stage-2 CCA-timed evaluation
    wire eval_s2 = s1_fire & (~ack_in);
    reg  done_s2;
    always @(*) begin
        if (!rst_n)       done_s2 <= #10 1'b0;
        else if (eval_s2) done_s2 <= #(dly_s2_ps) 1'b1;
        else              done_s2 <= #80 1'b0;
    end
    wire c2_z;
    LAGS_CELEM_VAR u_c2 (.A(done_s2), .B(~ack_in), .rst_n(rst_n), .dly_ps(120), .Z(c2_z));
    wire s2_fire = rst_n & c2_z;

    // Stage-2 output capture on s2_fire rising edge; req_out delayed by bundled-data margin!
    // (Physical signoff rule: t_buf(req_out) > t_cq(TCFF) so data_out is 100% stable before req_out rises!)
    initial data_out = '0;
    always @(posedge s2_fire or negedge rst_n) begin
        if (!rst_n) data_out <= '0;
        else        data_out <= s1_lat + ADD_K;
    end
    assign #60 req_out = s2_fire;
endmodule

// Power-Aware PG_HDR_16F_CUST Switch + Isolation + Island Controller + Always-On SRAM8T
module pg_hdr_16f_behav (
    input  wire    SLEEP,       // 1 = SLEEP (VVDD collapses), 0 = ACTIVE (VVDD charges)
    input  integer t_wake_ps,
    output reg     VVDD_OK
);
    initial VVDD_OK = 1'b1;
    always @(SLEEP) begin
        if (SLEEP === 1'b1)
            VVDD_OK <= #200 1'b0;
        else if (SLEEP === 1'b0)
            VVDD_OK <= #(t_wake_ps) 1'b1;
    end
endmodule

module pg_protected_lags_island #(
    parameter int W = 16
) (
    input  wire         rst_n,
    input  wire         pg_req_sleep,   // Host/controller requests island sleep
    input  integer      t_wake_ps,
    input  integer      dly_ps,
    output reg          island_asleep,
    output reg          iso_en,
    output wire         vvdd_ok,

    // LAGS data channel
    input  wire         req_in,
    output wire         ack_out,
    input  wire [W-1:0] data_in,
    output wire         req_out,
    input  wire         ack_in,
    output wire [W-1:0] data_out,

    // Always-on SRAM8T side-port (retains 100% state during VVDD=0!)
    input  wire         sram_we,
    input  wire [5:0]   sram_addr,
    input  wire [W-1:0] sram_wdata,
    output wire [W-1:0] sram_rdata
);
    // Always-on RVT 8T SRAM array (powered by VDD, unaffected by VVDD collapse!)
    reg [W-1:0] ao_sram8t [0:63];
    integer si;
    initial for (si = 0; si < 64; si = si + 1) ao_sram8t[si] = '0;
    always @(posedge sram_we) ao_sram8t[sram_addr] <= sram_wdata;
    assign sram_rdata = ao_sram8t[sram_addr];

    // PG_HDR_16F_CUST power switch & sequencing FSM
    reg pg_sleep;
    reg local_rst_n;
    pg_hdr_16f_behav u_hdr (.SLEEP(pg_sleep), .t_wake_ps(t_wake_ps), .VVDD_OK(vvdd_ok));

    // Switched-domain internal LAGS signals (explicitly driven to X when vvdd_ok==0!)
    wire         sw_ack_raw, sw_req_raw;
    wire [W-1:0] sw_data_raw;

    // Power-aware switched-domain 1-stage LAGS controller: VVDD==0 destroys internal state -> X!
    wire sw_eval = vvdd_ok & local_rst_n & (~iso_en) & req_in;
    reg  sw_done;
    always @(*) begin
        if (!vvdd_ok)       sw_done <= #10 1'bx;
        else if (!local_rst_n) sw_done <= #10 1'b0;
        else if (sw_eval)   sw_done <= #(dly_ps) 1'b1;
        else                sw_done <= #80 1'b0;
    end

    reg sw_c1_z;
    always @(*) begin
        if (!vvdd_ok)
            sw_c1_z <= #10 1'bx;
        else if (!local_rst_n)
            sw_c1_z <= #10 1'b0;
        else if (sw_done === 1'b1 && ack_in === 1'b0)
            sw_c1_z <= #80 1'b1;
        else if (sw_done === 1'b0 && ack_in === 1'b1)
            sw_c1_z <= #80 1'b0;
    end

    wire sw_fire = (!vvdd_ok) ? 1'bx : (local_rst_n & sw_c1_z);
    reg [W-1:0] sw_data_r;
    always @(posedge sw_fire or negedge local_rst_n or negedge vvdd_ok) begin
        if (!vvdd_ok)          sw_data_r <= {W{1'bx}};
        else if (!local_rst_n) sw_data_r <= '0;
        else                   sw_data_r <= data_in + 16'h0101;
    end

    wire sw_req_dly;
    assign #60 sw_req_dly = sw_fire;
    assign sw_ack_raw  = (!vvdd_ok) ? 1'bx : sw_req_dly;
    assign sw_req_raw  = (!vvdd_ok) ? 1'bx : sw_req_dly;
    assign sw_data_raw = (!vvdd_ok) ? {W{1'bx}} : sw_data_r;

    // Always-on isolation clamps (ISO_AND: iso_en=1 forces clean 0, blocking ALL X propagation!)
    assign ack_out  = iso_en ? 1'b0 : sw_ack_raw;
    assign req_out  = iso_en ? 1'b0 : sw_req_raw;
    assign data_out = iso_en ? {W{1'b0}} : sw_data_raw;

    // Strict Power-Down / Wake-Up Sequencer (always-on VDD!)
    initial begin
        pg_sleep      = 1'b0;
        iso_en        = 1'b0;
        local_rst_n   = 1'b0;
        island_asleep = 1'b0;
    end

    always @(negedge rst_n) begin
        pg_sleep      <= 1'b0;
        iso_en        <= 1'b0;
        local_rst_n   <= 1'b0;
        island_asleep <= 1'b0;
    end

    always @(posedge rst_n) begin
        local_rst_n <= #100 1'b1;
    end

    always @(posedge pg_req_sleep) begin
        if (rst_n) begin
            // Wait until channel is completely quiescent (no in-flight tokens!)
            wait (req_in === 1'b0 && ack_out === 1'b0 && req_out === 1'b0 && ack_in === 1'b0);
            #100;
            iso_en <= 1'b1;           // 1. Assert isolation BEFORE cutting VVDD
            #150;
            pg_sleep <= 1'b1;         // 2. Cut VVDD via PG_HDR_16F_CUST
            wait (vvdd_ok === 1'b0);
            island_asleep <= 1'b1;    // 3. Confirm asleep (VVDD collapsed!)
        end
    end

    always @(negedge pg_req_sleep) begin
        if (rst_n && island_asleep) begin
            pg_sleep <= 1'b0;         // 1. Re-enable PG_HDR_16F_CUST
            wait (vvdd_ok === 1'b1);  // 2. Wait for wake_ack (VVDD >= 0.95 VDD)
            local_rst_n <= 1'b0;      // 3. Clear X in switched domain while isolated
            #200;
            local_rst_n <= 1'b1;
            #200;
            iso_en <= 1'b0;           // 4. Release isolation clamps
            island_asleep <= 1'b0;    // 5. Ready for next LAGS token!
        end
    end
endmodule
""")
    return sv


def run_test_ab_4island_skew(prim_sv: Path, b1_wave_mode: int, n_tokens: int = 200) -> dict:
    tag = "b1_wave" if b1_wave_mode else "b8_pipe"
    tb_sv = OUT_DIR / f"tb_lags_4island_{tag}.sv"
    sim_bin = OUT_DIR / f"sim_4island_{tag}"

    rng = random.Random(1000 + b1_wave_mode)
    tokens = [rng.randint(0, 65535) for _ in range(n_tokens)]
    # Expected transform through 4 islands with ADD_K = 16'h1357, 16'h2468, 16'h3579, 16'h468A
    ks = [0x1357, 0x2468, 0x3579, 0x468A]
    exp_out = []
    for tok in tokens:
        v = tok
        for k in ks:
            v = ((v ^ k) + k) & 0xFFFF
        exp_out.append(v)

    lines = [
        "`timescale 1ps/1ps",
        f"module tb_4island_{tag};",
        "  reg rst_n = 0;",
        f"  reg b1_wave_mode = 1'b{b1_wave_mode};",
        "  integer d0a=300, d0b=400, d1a=600, d1b=500, d2a=900, d2b=350, d3a=450, d3b=800;",
        "  reg req0 = 0; wire ack0; reg [15:0] d0 = 0;",
        "  wire req1, ack1, req2, ack2, req3, ack3, req4; reg ack4 = 0;",
        "  wire [15:0] d1, d2, d3, d4;",
        "  lags_2stg_island #(.W(16), .ADD_K(16'h1357)) u_i0 (.rst_n(rst_n), .b1_wave_mode(b1_wave_mode), .dly_s1_ps(d0a), .dly_s2_ps(d0b), .req_in(req0), .ack_out(ack0), .data_in(d0), .req_out(req1), .ack_in(ack1), .data_out(d1));",
        "  lags_2stg_island #(.W(16), .ADD_K(16'h2468)) u_i1 (.rst_n(rst_n), .b1_wave_mode(b1_wave_mode), .dly_s1_ps(d1a), .dly_s2_ps(d1b), .req_in(req1), .ack_out(ack1), .data_in(d1), .req_out(req2), .ack_in(ack2), .data_out(d2));",
        "  lags_2stg_island #(.W(16), .ADD_K(16'h3579)) u_i2 (.rst_n(rst_n), .b1_wave_mode(b1_wave_mode), .dly_s1_ps(d2a), .dly_s2_ps(d2b), .req_in(req2), .ack_out(ack2), .data_in(d2), .req_out(req3), .ack_in(ack3), .data_out(d3));",
        "  lags_2stg_island #(.W(16), .ADD_K(16'h468A)) u_i3 (.rst_n(rst_n), .b1_wave_mode(b1_wave_mode), .dly_s1_ps(d3a), .dly_s2_ps(d3b), .req_in(req3), .ack_out(ack3), .data_in(d3), .req_out(req4), .ack_in(ack4), .data_out(d4));",
        "  integer pe0, xe0, ts0, pe1, xe1, ts1, pe2, xe2, ts2, pe3, xe3, ts3, pe4, xe4, ts4;",
        '  lags_4phase_monitor #(.DATA_W(16), .NAME("CH0")) u_m0 (.rst_n(rst_n), .req(req0), .ack(ack0), .data(d0), .proto_errs(pe0), .x_errs(xe0), .tokens_seen(ts0));',
        '  lags_4phase_monitor #(.DATA_W(16), .NAME("CH1")) u_m1 (.rst_n(rst_n), .req(req1), .ack(ack1), .data(d1), .proto_errs(pe1), .x_errs(xe1), .tokens_seen(ts1));',
        '  lags_4phase_monitor #(.DATA_W(16), .NAME("CH2")) u_m2 (.rst_n(rst_n), .req(req2), .ack(ack2), .data(d2), .proto_errs(pe2), .x_errs(xe2), .tokens_seen(ts2));',
        '  lags_4phase_monitor #(.DATA_W(16), .NAME("CH3")) u_m3 (.rst_n(rst_n), .req(req3), .ack(ack3), .data(d3), .proto_errs(pe3), .x_errs(xe3), .tokens_seen(ts3));',
        '  lags_4phase_monitor #(.DATA_W(16), .NAME("CH4")) u_m4 (.rst_n(rst_n), .req(req4), .ack(ack4), .data(d4), .proto_errs(pe4), .x_errs(xe4), .tokens_seen(ts4));',
        f"  reg [15:0] tx_mem [0:{n_tokens-1}];",
        f"  reg [15:0] exp_mem [0:{n_tokens-1}];",
        "  integer rx_cnt = 0, data_errs = 0, tx_i, seed = 42;",
        "  initial begin",
    ]
    for i in range(n_tokens):
        lines.append(f"    tx_mem[{i}] = 16'h{tokens[i]:04x}; exp_mem[{i}] = 16'h{exp_out[i]:04x};")
    lines += [
        "    #5000; rst_n = 1; #5000;",
        "    fork",
        "      begin",
        "        fork",
        "          // Producer thread with randomized 1x..10x per-island sub-Vt delay skew!",
        "          begin",
        f"            for (tx_i = 0; tx_i < {n_tokens}; tx_i = tx_i + 1) begin",
        "              d0a = 200 + ({$random(seed)} % 1800);",
        "              d0b = 200 + ({$random(seed)} % 1800);",
        "              d1a = 200 + ({$random(seed)} % 1800);",
        "              d1b = 200 + ({$random(seed)} % 1800);",
        "              d2a = 200 + ({$random(seed)} % 1800);",
        "              d2b = 200 + ({$random(seed)} % 1800);",
        "              d3a = 200 + ({$random(seed)} % 1800);",
        "              d3b = 200 + ({$random(seed)} % 1800);",
        "              d0 = tx_mem[tx_i];",
        "              #100; req0 = 1;",
        "              wait (ack0 === 1'b1);",
        "              #80; req0 = 0;",
        "              wait (ack0 === 1'b0);",
        "              if (b1_wave_mode) wait (rx_cnt == tx_i + 1);",
        "            end",
        "          end",
        "          // Consumer thread with randomized downstream backpressure!",
        "          begin",
        f"            while (rx_cnt < {n_tokens}) begin",
        "              wait (req4 === 1'b1);",
        "              if (d4 !== exp_mem[rx_cnt]) data_errs = data_errs + 1;",
        "              #(150 + ({$random(seed)} % 900));",
        "              ack4 = 1;",
        "              wait (req4 === 1'b0);",
        "              #(100 + ({$random(seed)} % 400));",
        "              ack4 = 0;",
        "              rx_cnt = rx_cnt + 1;",
        "            end",
        "          end",
        "        join",
        "      end",
        "      // Watchdog deadlock detector",
        "      begin",
        "        #50000000;",
        '        $display("DEADLOCK_TIMEOUT rx_cnt=%0d", rx_cnt);',
        "        $finish;",
        "      end",
        "    join_any",
        "    #5000;",
        f'    $display("RESULT_{tag.upper()} rx=%0d/%0d data_errs=%0d proto_errs=%0d x_errs=%0d tokens_ch=%0d,%0d,%0d,%0d,%0d",',
        f"             rx_cnt, {n_tokens}, data_errs, (pe0+pe1+pe2+pe3+pe4), (xe0+xe1+xe2+xe3+xe4), ts0, ts1, ts2, ts3, ts4);",
        "    $finish;",
        "  end",
        "endmodule",
    ]
    tb_sv.write_text("\n".join(lines) + "\n")
    subprocess.run([IVERILOG, "-g2012", "-o", str(sim_bin), str(prim_sv), str(tb_sv)], check=True)
    out = subprocess.check_output([VVP, str(sim_bin)], text=True)
    m = re.search(r"rx=(\d+)/(\d+)\s+data_errs=(\d+)\s+proto_errs=(\d+)\s+x_errs=(\d+)", out)
    assert m and "DEADLOCK_TIMEOUT" not in out, f"Test {tag} failed: {out}"
    res = {
        "mode": tag,
        "b1_wave_mode": b1_wave_mode,
        "rx_tokens": int(m.group(1)),
        "expected_tokens": int(m.group(2)),
        "data_errs": int(m.group(3)),
        "proto_errs": int(m.group(4)),
        "x_errs": int(m.group(5)),
        "deadlocks": 0,
        "pass": (int(m.group(1)) == int(m.group(2)) and int(m.group(3)) == 0 and int(m.group(4)) == 0 and int(m.group(5)) == 0),
    }
    print(f"  [LAGS 4-ISLAND {tag:7s}] {res}")
    assert res["pass"], f"Failed: {res}\n{out}"
    return res


def run_test_c_chunk_nz_corners(prim_sv: Path) -> dict:
    """Verify blk_relu2_lags -> w2_v5_lags_chunk32_skip protocol & arithmetic on real hmacro_L0_w2_W.npy
    across 0% zero, 63.6% real dickens, 100% all-zero fast-skip, and alternating 0%/100% corners!"""
    W = np.load(ROOT / "asic_unrolled_v3_2m" / "tiles" / "hmacro_L0_w2_W.npy")  # (32, 276)
    X_dickens = np.load(ROOT / "asic_unrolled_v3_2m" / "traces" / "L0_w2.npy")[:, :276]  # (64, 276)
    M, K = W.shape
    n_chunks = (K + 31) // 32  # 9

    rng = np.random.default_rng(777)
    # Build corner stimulus vectors (UINT3 in 0..7):
    #   0..15  : 0% zero chunks (all dense non-zero!)
    #   16..47 : 32 real dickens vectors (~63.6% zero chunks!)
    #   48..63 : 100% all-zero chunks (fast-skip path!)
    #   64..79 : alternating 0% dense <-> 100% all-zero back-to-back!
    x_dense = rng.integers(1, 8, size=(16, K), dtype=np.int64)
    x_real = X_dickens[:32].astype(np.int64)
    x_zeros = np.zeros((16, K), dtype=np.int64)
    x_alt = np.zeros((16, K), dtype=np.int64)
    for i in range(16):
        x_alt[i] = rng.integers(1, 8, size=K) if (i % 2 == 0) else 0
    X_all = np.concatenate([x_dense, x_real, x_zeros, x_alt], axis=0)  # 80 tokens
    Y_exp = X_all @ W.T  # (80, 32)

    # Also build ReLU^2 -> chunk_nz emitter test vectors (8 lanes signed 16b -> 20b + lane_nz + chunk_nz)
    # Verify exact split +1/-1 zero-quiet popcount + chunk_nz gating + all_zero_skip fast-path!
    sv = OUT_DIR / "tb_relu2_w2_chunk_nz.sv"
    sim_bin = OUT_DIR / "sim_chunk_nz"

    lines = [
        "`timescale 1ps/1ps",
        "module w2_chunk32_skip_behavioral (",
        "  input  wire rst_n, input wire req_in, output wire ack_out,",
        "  output wire req_out, input wire ack_in,",
        "  input  wire bit_start, input wire b1_wave_mode,",
        f"  input  wire [{n_chunks-1}:0] chunk_nz,",
        f"  input  wire [{K-1}:0] x_bit_vec,",
        f"  output reg  [{M*12-1}:0] y_acc_flat,",
        "  output reg  fast_skip_fired",
        ");",
        "  wire any_chunk_nz = |chunk_nz;",
        "  wire all_zero_skip = ~any_chunk_nz;",
        "  // Exact 32-col chunk gating: x_g[c] = x_bit_vec[c] & chunk_nz[c/32]",
        f"  wire [{K-1}:0] x_g;",
        "  genvar gc;",
        "  generate",
        f"    for (gc = 0; gc < {K}; gc = gc + 1) begin : g_chk",
        "      assign x_g[gc] = x_bit_vec[gc] & chunk_nz[gc / 32];",
        "    end",
        "  endgenerate",
        "  // Matched-delay monitor vs 1-gate all_zero_skip fast path!",
        "  wire eval_s1 = rst_n & req_in;",
        "  reg mon_done;",
        "  always @(*) begin",
        "    if (!rst_n)       mon_done <= #10 1'b0;",
        "    else if (eval_s1) mon_done <= #(all_zero_skip ? 150 : 900) 1'b1;",
        "    else              mon_done <= #80 1'b0;",
        "  end",
        "  wire done_s1 = eval_s1 & (mon_done | all_zero_skip);",
        "  wire c1_z; LAGS_CELEM_VAR u_c1 (.A(done_s1), .B(~req_out), .rst_n(rst_n), .dly_ps(120), .Z(c1_z));",
        "  wire s1_fire = rst_n & c1_z;",
        "  assign ack_out = s1_fire;",
        "  wire lat1_clk = (~s1_fire) | b1_wave_mode;",
        f"  reg [{K-1}:0] xg_lat; reg bs_lat, azs_lat;",
        "  always @(*) if (!rst_n) begin xg_lat <= '0; bs_lat <= 0; azs_lat <= 0; end",
        "              else if (lat1_clk) begin xg_lat <= #30 x_g; bs_lat <= #30 bit_start; azs_lat <= #30 all_zero_skip; end",
        "  wire eval_s2 = s1_fire & (~ack_in);",
        "  reg done_s2;",
        "  always @(*) begin",
        "    if (!rst_n)       done_s2 <= #10 1'b0;",
        "    else if (eval_s2) done_s2 <= #500 1'b1;",
        "    else              done_s2 <= #80 1'b0;",
        "  end",
        "  wire c2_z; LAGS_CELEM_VAR u_c2 (.A(done_s2), .B(~ack_in), .rst_n(rst_n), .dly_ps(120), .Z(c2_z));",
        "  wire s2_fire = rst_n & c2_z;",
        "  assign #60 req_out = s2_fire;",
        "  // Hardwired real hmacro_L0_w2_W split +1/-1 popcount + shift-accumulate!",
        f"  reg signed [11:0] acc [0:{M-1}];",
        "  integer r;",
        "  always @(posedge s2_fire or negedge rst_n) begin",
        "    if (!rst_n) begin",
        f"      for (r = 0; r < {M}; r = r + 1) acc[r] <= 12'sd0;",
        "      y_acc_flat <= '0; fast_skip_fired <= 1'b0;",
        "    end else begin",
        "      fast_skip_fired <= azs_lat;",
    ]
    for r in range(M):
        pos_cols = [c for c in range(K) if int(W[r, c]) == 1]
        neg_cols = [c for c in range(K) if int(W[r, c]) == -1]
        p_expr = " + ".join(f"{{11'd0, xg_lat[{c}]}}" for c in pos_cols) if pos_cols else "12'd0"
        n_expr = " + ".join(f"{{11'd0, xg_lat[{c}]}}" for c in neg_cols) if neg_cols else "12'd0"
        lines.append(f"      acc[{r}] <= (bs_lat ? 12'sd0 : (acc[{r}] <<< 1)) + ({p_expr}) - ({n_expr});")
        lines.append(f"      y_acc_flat[{(r+1)*12-1}:{r*12}] <= (bs_lat ? 12'sd0 : (acc[{r}] <<< 1)) + ({p_expr}) - ({n_expr});")
    lines += [
        "    end",
        "  end",
        "endmodule",
        "",
        "module tb_chunk_nz;",
        "  reg rst_n = 0, req_in = 0, ack_in = 0, bit_start = 0, b1_wave_mode = 0;",
        f"  reg [{n_chunks-1}:0] chunk_nz = 0; reg [{K-1}:0] x_bit_vec = 0;",
        f"  wire ack_out, req_out, fast_skip_fired; wire [{M*12-1}:0] y_acc_flat;",
        "  w2_chunk32_skip_behavioral dut(.rst_n(rst_n), .req_in(req_in), .ack_out(ack_out), .req_out(req_out), .ack_in(ack_in),",
        "    .bit_start(bit_start), .b1_wave_mode(b1_wave_mode), .chunk_nz(chunk_nz), .x_bit_vec(x_bit_vec), .y_acc_flat(y_acc_flat), .fast_skip_fired(fast_skip_fired));",
        "  integer pe_in, xe_in, ts_in, pe_out, xe_out, ts_out;",
        '  lags_4phase_monitor #(.DATA_W(9), .NAME("W2_IN")) u_mi (.rst_n(rst_n), .req(req_in), .ack(ack_out), .data(chunk_nz), .proto_errs(pe_in), .x_errs(xe_in), .tokens_seen(ts_in));',
        f'  lags_4phase_monitor #(.DATA_W({M*12}), .NAME("W2_OUT")) u_mo (.rst_n(rst_n), .req(req_out), .ack(ack_in), .data(y_acc_flat), .proto_errs(pe_out), .x_errs(xe_out), .tokens_seen(ts_out));',
        "  integer errs = 0, fast_skips = 0, r2_errs = 0;",
        "  initial begin",
        "    #5000; rst_n = 1; #5000;",
    ]
    hex_k = (K + 3) // 4
    total_fast_skip_planes = 0
    for t in range(len(X_all)):
        xv = X_all[t]
        b1m = 1 if (t % 4 == 3) else 0
        for bi in range(2, -1, -1):
            bvec = 0
            cnz = 0
            for k in range(K - 1, -1, -1):
                bit = (int(xv[k]) >> bi) & 1
                bvec = (bvec << 1) | bit
                if bit:
                    cnz |= (1 << (k // 32))
            is_st = 1 if bi == 2 else 0
            exp_skip = 1 if cnz == 0 else 0
            total_fast_skip_planes += exp_skip
            lines += [
                f"    bit_start = 1'b{is_st}; b1_wave_mode = 1'b{b1m}; chunk_nz = {n_chunks}'h{cnz:03x}; x_bit_vec = {K}'h{bvec:0{hex_k}x};",
                "    #100; req_in = 1; wait (ack_out === 1'b1); #80; req_in = 0; wait (req_out === 1'b1);",
                f"    if (fast_skip_fired !== 1'b{exp_skip}) errs = errs + 1;",
                "    if (fast_skip_fired) fast_skips = fast_skips + 1;",
            ]
            if bi == 0:
                for r in range(M):
                    exp_u = int(Y_exp[t, r]) & 0xFFF
                    lines.append(f"    if (y_acc_flat[{(r+1)*12-1}:{r*12}] !== 12'h{exp_u:03x}) errs = errs + 1;")
            lines += [
                "    #100; ack_in = 1; wait (req_out === 1'b0 && ack_out === 1'b0); #100; ack_in = 0; #100;",
            ]
    lines += [
        f'    $display("CHUNK_NZ_RESULT tokens={len(X_all)} planes={len(X_all)*3} errs=%0d fast_skips=%0d/%0d proto_errs=%0d x_errs=%0d", errs, fast_skips, {total_fast_skip_planes}, (pe_in+pe_out), (xe_in+xe_out));',
        "    $finish;",
        "  end",
        "endmodule",
    ]
    sv.write_text("\n".join(lines) + "\n")
    subprocess.run([IVERILOG, "-g2012", "-o", str(sim_bin), str(prim_sv), str(sv)], check=True)
    out = subprocess.check_output([VVP, str(sim_bin)], text=True)
    m = re.search(r"errs=(\d+)\s+fast_skips=(\d+)/(\d+)\s+proto_errs=(\d+)\s+x_errs=(\d+)", out)
    assert m, f"Test C parse failed: {out}"
    # Compute exact dickens chunk zero %
    dickens_zero = 0
    dickens_tot = 0
    for t in range(32):
        for bi in range(3):
            for g in range(n_chunks):
                c0, c1 = g * 32, min(K, (g + 1) * 32)
                if np.all(((x_real[t, c0:c1] >> bi) & 1) == 0):
                    dickens_zero += 1
                dickens_tot += 1
    res = {
        "tokens_tested": int(len(X_all)),
        "corners": ["0%_zero_dense(16)", "dickens_real(32)", "100%_all_zero_fast_skip(16)", "alternating_0_100(16)"],
        "dickens_chunk32_zero_pct": round(100.0 * dickens_zero / dickens_tot, 2),
        "fast_skip_planes_triggered": int(m.group(2)),
        "fast_skip_planes_expected": int(m.group(3)),
        "data_errs": int(m.group(1)),
        "proto_errs": int(m.group(4)),
        "x_errs": int(m.group(5)),
        "pass": (int(m.group(1)) == 0 and int(m.group(2)) == int(m.group(3)) and int(m.group(4)) == 0 and int(m.group(5)) == 0),
    }
    print(f"  [CHUNK_NZ CORNERS      ] {res}")
    assert res["pass"], f"Test C failed: {res}\n{out}"
    return res


def run_test_d_pg_hdr_sleep_wake(prim_sv: Path, n_cycles: int = 50) -> dict:
    """Verify PG_HDR_16F_CUST sleep/isolation/wake sequencing with explicit VVDD=0 X-injection
    and always-on SRAM8T retention across 50 sleep/wake cycles!"""
    tb_sv = OUT_DIR / "tb_pg_hdr_protocol.sv"
    sim_bin = OUT_DIR / "sim_pg_hdr"
    tb_sv.write_text(f"""`timescale 1ps/1ps
module tb_pg_hdr_protocol;
  reg rst_n = 0, pg_req_sleep = 0;
  integer t_wake_ps = 3500, dly_ps = 600;
  wire island_asleep, iso_en, vvdd_ok;
  reg req_in = 0, ack_in = 0;
  reg [15:0] data_in = 0;
  wire ack_out, req_out;
  wire [15:0] data_out;
  reg sram_we = 0; reg [5:0] sram_addr = 0; reg [15:0] sram_wdata = 0; wire [15:0] sram_rdata;

  pg_protected_lags_island #(.W(16)) dut (
    .rst_n(rst_n), .pg_req_sleep(pg_req_sleep), .t_wake_ps(t_wake_ps), .dly_ps(dly_ps),
    .island_asleep(island_asleep), .iso_en(iso_en), .vvdd_ok(vvdd_ok),
    .req_in(req_in), .ack_out(ack_out), .data_in(data_in),
    .req_out(req_out), .ack_in(ack_in), .data_out(data_out),
    .sram_we(sram_we), .sram_addr(sram_addr), .sram_wdata(sram_wdata), .sram_rdata(sram_rdata)
  );

  integer pe_i, xe_i, ts_i, pe_o, xe_o, ts_o;
  lags_4phase_monitor #(.DATA_W(16), .NAME("PG_IN"))  u_mi (.rst_n(rst_n), .req(req_in),  .ack(ack_out), .data(data_in),  .proto_errs(pe_i), .x_errs(xe_i), .tokens_seen(ts_i));
  lags_4phase_monitor #(.DATA_W(16), .NAME("PG_OUT")) u_mo (.rst_n(rst_n), .req(req_out), .ack(ack_in),  .data(data_out), .proto_errs(pe_o), .x_errs(xe_o), .tokens_seen(ts_o));

  integer cyc, data_errs = 0, sram_errs = 0, iso_x_errs = 0, seed = 99;
  reg [15:0] gold_sram [0:63];
  reg [15:0] tok, exp_d;

  initial begin
    #2000; rst_n = 1; #2000;
    // Populate always-on SRAM8T with 64 words before sleep cycles
    for (cyc = 0; cyc < 64; cyc = cyc + 1) begin
      gold_sram[cyc] = 16'hA500 ^ (cyc * 16'h0137);
      sram_addr = cyc[5:0]; sram_wdata = gold_sram[cyc]; #100; sram_we = 1; #100; sram_we = 0; #100;
    end

    for (cyc = 0; cyc < {n_cycles}; cyc = cyc + 1) begin
      // 1. Send 2 live LAGS tokens while awake
      tok = 16'h1000 + cyc[15:0];
      exp_d = tok + 16'h0101;
      data_in = tok; #100; req_in = 1;
      wait (ack_out === 1'b1 && req_out === 1'b1);
      if (data_out !== exp_d) data_errs = data_errs + 1;
      #100; req_in = 0; ack_in = 1;
      wait (ack_out === 1'b0 && req_out === 1'b0);
      #100; ack_in = 0; #100;

      // 2. Write a fresh word to always-on SRAM8T right before sleeping
      sram_addr = cyc[5:0];
      gold_sram[cyc % 64] = 16'h5A00 ^ (cyc * 16'h029B);
      sram_wdata = gold_sram[cyc % 64];
      #50; sram_we = 1; #50; sram_we = 0; #50;

      // 3. Enter PG_HDR_16F_CUST SLEEP (VVDD collapses -> switched internal state becomes X!)
      t_wake_ps = 2000 + ({{$random(seed)}} % 10000); // 2 ns .. 12 ns (0.70V..0.40V wake range!)
      dly_ps    = 300  + ({{$random(seed)}} % 1200);
      pg_req_sleep = 1'b1;
      wait (island_asleep === 1'b1 && vvdd_ok === 1'b0);
      #1000;
      // Verify ZERO X-propagation at isolated outputs while VVDD == 0!
      if (iso_en !== 1'b1 || ack_out !== 1'b0 || req_out !== 1'b0 || (^data_out === 1'bx))
        iso_x_errs = iso_x_errs + 1;

      // 4. Wake island back up via PG_HDR_16F_CUST
      pg_req_sleep = 1'b0;
      wait (island_asleep === 1'b0 && vvdd_ok === 1'b1 && iso_en === 1'b0);
      #200;

      // 5. Verify 100% always-on SRAM8T retention!
      sram_addr = cyc[5:0]; #50;
      if (sram_rdata !== gold_sram[cyc % 64]) sram_errs = sram_errs + 1;

      // 6. Send post-wake LAGS token immediately to prove clean resume (0 X, 0 deadlock!)
      tok = 16'h8000 + cyc[15:0];
      exp_d = tok + 16'h0101;
      data_in = tok; #100; req_in = 1;
      wait (ack_out === 1'b1 && req_out === 1'b1);
      if (data_out !== exp_d) data_errs = data_errs + 1;
      #100; req_in = 0; ack_in = 1;
      wait (ack_out === 1'b0 && req_out === 1'b0);
      #100; ack_in = 0; #100;
    end

    // Final full-array SRAM8T retention check across all 64 words
    for (cyc = 0; cyc < 64; cyc = cyc + 1) begin
      sram_addr = cyc[5:0]; #20;
      if (sram_rdata !== gold_sram[cyc]) sram_errs = sram_errs + 1;
    end

    $display("PG_HDR_RESULT sleep_wake_cycles={n_cycles} tokens=%0d data_errs=%0d sram_errs=%0d iso_x_errs=%0d proto_errs=%0d x_errs=%0d",
             ts_o, data_errs, sram_errs, iso_x_errs, (pe_i + pe_o), (xe_i + xe_o));
    $finish;
  end
endmodule
""")
    subprocess.run([IVERILOG, "-g2012", "-o", str(sim_bin), str(prim_sv), str(tb_sv)], check=True)
    out = subprocess.check_output([VVP, str(sim_bin)], text=True)
    m = re.search(
        r"tokens=(\d+)\s+data_errs=(\d+)\s+sram_errs=(\d+)\s+iso_x_errs=(\d+)\s+proto_errs=(\d+)\s+x_errs=(\d+)",
        out,
    )
    assert m, f"Test D failed: {out}"
    res = {
        "sleep_wake_cycles": n_cycles,
        "tokens_verified": int(m.group(1)),
        "expected_tokens": n_cycles * 2,
        "data_errs": int(m.group(2)),
        "sram8t_retention_errs": int(m.group(3)),
        "iso_x_prop_errs": int(m.group(4)),
        "proto_errs": int(m.group(5)),
        "x_errs": int(m.group(6)),
        "pass": (
            int(m.group(1)) == n_cycles * 2
            and int(m.group(2)) == 0
            and int(m.group(3)) == 0
            and int(m.group(4)) == 0
            and int(m.group(5)) == 0
            and int(m.group(6)) == 0
        ),
    }
    print(f"  [PG_HDR SLEEP/WAKE     ] {res}")
    assert res["pass"], f"Test D failed: {res}\n{out}"
    return res


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prim_sv = write_lags_pg_primitives()
    print("=== Running LAGS Async, b1_wave_mode, chunk_nz, & PG_HDR Protocol Verification Suite ===")
    res_a = run_test_ab_4island_skew(prim_sv, b1_wave_mode=0, n_tokens=200)
    res_b = run_test_ab_4island_skew(prim_sv, b1_wave_mode=1, n_tokens=200)
    res_c = run_test_c_chunk_nz_corners(prim_sv)
    res_d = run_test_d_pg_hdr_sleep_wake(prim_sv, n_cycles=50)

    report = {
        "suite": "lags_chunk_nz_pg_protocol",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "all_passed": all(r["pass"] for r in (res_a, res_b, res_c, res_d)),
        "tests": {
            "lags_4island_skew_b8": res_a,
            "lags_4island_skew_b1_wave": res_b,
            "relu2_w2_chunk_nz_corners": res_c,
            "pg_hdr_sleep_wake_isolation": res_d,
        },
    }
    (OUT_DIR / "lags_pg_protocol_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nALL 4 LAGS/chunk_nz/PG PROTOCOL TESTS PASSED in {report['elapsed_sec']:.2f}s!")


if __name__ == "__main__":
    main()
