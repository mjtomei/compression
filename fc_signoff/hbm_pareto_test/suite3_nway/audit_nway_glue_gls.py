#!/usr/bin/env python3
"""Independent 4-state X-prop post-route gate-level audit of %50's hardened
pc_hbm3e_nway_glue_n{2,3,4,6}_routed.v netlists against official ASAP7 PDK library.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path("/home/matt/compression/fc_signoff/hbm_pareto_test")
GLUE_DIR = ROOT / "netlists" / "nway_glue"
S3_DIR = ROOT / "suite3_nway"
RPT_DIR = ROOT / "reports"
ASAP7_LIB = ROOT / "netlists" / "asap7_slvt_behav.v"
IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"

BAN = re.compile(r"\b(AND[45]x|OR[45]x|NAND[45]x|NOR[45]x|AO3[123]|AOI3[123]|AOI211|AOI222|OA3[13]|OAI3[123]|OAI211|OAI222|FAx1|HAxp5|MAJ)")


def run_glue_audit(n: int) -> dict:
    mod = f"pc_hbm3e_nway_glue_n{n}"
    rv = GLUE_DIR / f"{mod}_routed.v"
    txt = rv.read_text()
    n_slvt = len(re.findall(r"_ASAP7_75t_SL\b", txt))
    n_asrh = len(re.findall(r"\bDFFASRHQN\w+", txt))
    n_hqn = len(re.findall(r"\bDFFHQN\w+", txt))
    n_ban = len(BAN.findall(txt))
    n_hb = len(re.findall(r"\bHB\d+xp\d+\w*", txt))

    wdir = S3_DIR / f"gls_glue_n{n}"
    wdir.mkdir(parents=True, exist_ok=True)
    tb = wdir / f"tb_{mod}_gls.v"
    tb.write_text(f"""`timescale 1ns/1ps
module tb_{mod}_gls;
    localparam integer N = {n};
    reg clk = 0; always #0.4 clk = ~clk;
    reg rst_n = 0;
    reg host_req_valid = 0;
    reg [20:0] host_req_blk_addr = 0;
    reg [N-1:0] sub_req_ready = 0;
    wire [N-1:0] sub_req_valid;
    wire host_req_ready;
    wire [2:0] host_req_routed_sub;
    reg [N-1:0] sub_resp_valid = 0;
    wire host_resp_valid;
    wire [2:0] host_resp_sub_id;
    reg [N-1:0] sub_hbm_cmd_valid = 0;
    reg hbm_cmd_ready = 1;
    wire hbm_arb_valid;
    wire [2:0] hbm_arb_sub_id;
    wire [N-1:0] sub_hbm_cmd_grant;
    reg [N-1:0] sub_avfs_alert = 0, sub_compact_req = 0, sub_codec_clk_en = 0;
    wire avfs_alert_any, compact_req_any, codec_clk_en_any;

    {mod} dut (
        .clk(clk), .rst_n(rst_n),
        .host_req_valid(host_req_valid), .host_req_blk_addr(host_req_blk_addr),
        .sub_req_ready(sub_req_ready), .sub_req_valid(sub_req_valid),
        .host_req_ready(host_req_ready), .host_req_routed_sub(host_req_routed_sub),
        .sub_resp_valid(sub_resp_valid), .host_resp_valid(host_resp_valid), .host_resp_sub_id(host_resp_sub_id),
        .sub_hbm_cmd_valid(sub_hbm_cmd_valid), .hbm_cmd_ready(hbm_cmd_ready),
        .hbm_arb_valid(hbm_arb_valid), .hbm_arb_sub_id(hbm_arb_sub_id), .sub_hbm_cmd_grant(sub_hbm_cmd_grant),
        .sub_avfs_alert(sub_avfs_alert), .sub_compact_req(sub_compact_req), .sub_codec_clk_en(sub_codec_clk_en),
        .avfs_alert_any(avfs_alert_any), .compact_req_any(compact_req_any), .codec_clk_en_any(codec_clk_en_any)
    );

    reg xprop_arm = 0;
    integer xprop_viols = 0, errs = 0;
    wire x_all = ^{{sub_req_valid, host_req_ready, host_req_routed_sub, host_resp_valid, host_resp_sub_id,
                    hbm_arb_valid, hbm_arb_sub_id, sub_hbm_cmd_grant, avfs_alert_any, compact_req_any, codec_clk_en_any}};
    always @(posedge clk) begin
        if (xprop_arm && ((x_all === 1'bx) || (x_all === 1'bz))) xprop_viols = xprop_viols + 1;
    end

    integer k, j, exp_s;
    integer resp_wins [0:7];
    integer hbm_wins  [0:7];
    reg [N-1:0] mask_1hot;

    initial begin
        for (k = 0; k < 8; k = k + 1) begin resp_wins[k] = 0; hbm_wins[k] = 0; end
        repeat (6) @(posedge clk);
        @(negedge clk); rst_n = 1;
        repeat (2) @(posedge clk);
        xprop_arm = 1;

        // 1. Exhaustive 16-bank bank_id % N demux + 1-hot sub_req_valid + host_req_ready mux
        for (k = 0; k < 16; k = k + 1) begin
            host_req_valid <= #0.02 1'b1;
            host_req_blk_addr <= #0.02 (21'h10000 | (k[3:0] << 6)); // XOR fold bid = k
            exp_s = k % N;
            mask_1hot = ({{N{{1'b0}}}} | (1 << exp_s));
            sub_req_ready <= #0.02 mask_1hot;
            @(posedge clk); #0.1;
            if (host_req_routed_sub !== exp_s[2:0]) errs = errs + 1;
            if (sub_req_valid !== mask_1hot) errs = errs + 1;
            if (host_req_ready !== 1'b1) errs = errs + 1;
            sub_req_ready <= #0.02 ~mask_1hot;
            @(posedge clk); #0.1;
            if (host_req_ready !== 1'b0) errs = errs + 1;
        end
        host_req_valid <= #0.02 1'b0;

        // 2. Round-Robin Response Arbiter fairness (all N sub-ctrls contending for 4*N cycles!)
        sub_resp_valid <= #0.02 {{N{{1'b1}}}};
        @(posedge clk); // latch first
        for (k = 0; k < 4 * N; k = k + 1) begin
            @(posedge clk); #0.1;
            if (host_resp_valid !== 1'b1) errs = errs + 1;
            if (host_resp_sub_id < N) resp_wins[host_resp_sub_id] = resp_wins[host_resp_sub_id] + 1;
            else errs = errs + 1;
        end
        sub_resp_valid <= #0.02 {{N{{1'b0}}}};
        for (k = 0; k < N; k = k + 1) if (resp_wins[k] != 4) errs = errs + 1;

        // 3. Round-Robin HBM Command Arbiter: combinational 0-cycle sub_hbm_cmd_grant
        //    latched into registered (hbm_arb_valid, hbm_arb_sub_id) on posedge clk!
        sub_hbm_cmd_valid <= #0.02 {{N{{1'b1}}}};
        hbm_cmd_ready <= #0.02 1'b1;
        #0.1;
        for (k = 0; k < 4 * N; k = k + 1) begin
            mask_1hot = sub_hbm_cmd_grant; // capture combinational 0-cycle grant BEFORE posedge
            @(posedge clk); #0.1;
            if (hbm_arb_valid !== 1'b1) errs = errs + 1;
            if (mask_1hot !== ({{N{{1'b0}}}} | (1 << hbm_arb_sub_id))) errs = errs + 1;
            if (hbm_arb_sub_id < N) hbm_wins[hbm_arb_sub_id] = hbm_wins[hbm_arb_sub_id] + 1;
            else errs = errs + 1;
        end
        for (k = 0; k < N; k = k + 1) if (hbm_wins[k] != 4) errs = errs + 1;
        // Backpressure check: hbm_cmd_ready=0 must deassert all combinational grants!
        hbm_cmd_ready <= #0.02 1'b0;
        @(posedge clk); #0.1;
        if (sub_hbm_cmd_grant !== {{N{{1'b0}}}}) errs = errs + 1;
        sub_hbm_cmd_valid <= #0.02 {{N{{1'b0}}}}; hbm_cmd_ready <= #0.02 1'b1;

        // 4. Global Spine OR-Trees (avfs_alert_any, compact_req_any, codec_clk_en_any)
        sub_avfs_alert <= #0.02 0; sub_compact_req <= #0.02 0; sub_codec_clk_en <= #0.02 0;
        @(posedge clk); #0.1;
        if (avfs_alert_any !== 0 || compact_req_any !== 0 || codec_clk_en_any !== 0) errs = errs + 1;
        for (k = 0; k < N; k = k + 1) begin
            sub_avfs_alert   <= #0.02 ({{N{{1'b0}}}} | (1 << k));
            sub_compact_req  <= #0.02 ({{N{{1'b0}}}} | (1 << k));
            sub_codec_clk_en <= #0.02 ({{N{{1'b0}}}} | (1 << k));
            @(posedge clk); #0.1;
            if (avfs_alert_any !== 1 || compact_req_any !== 1 || codec_clk_en_any !== 1) errs = errs + 1;
        end

        $display("GLUE_GLS n=%0d errs=%0d xprop=%0d", N, errs, xprop_viols);
        $finish;
    end
endmodule
""")
    sim = wdir / f"sim_{mod}"
    subprocess.run([IVERILOG, "-g2005", "-o", str(sim), str(ASAP7_LIB), str(rv), str(tb)], check=True, capture_output=True, text=True)
    out = subprocess.run([VVP, str(sim)], check=True, capture_output=True, text=True, timeout=30).stdout
    m = re.search(r"GLUE_GLS n=(\d+) errs=(\d+) xprop=(\d+)", out)
    return {
        "module": mod,
        "n_way": n,
        "routed_bytes": rv.stat().st_size,
        "slvt_cells": n_slvt,
        "dff_asrhqn": n_asrh,
        "dff_hqn": n_hqn,
        "hb_cells": n_hb,
        "banned_stack4": n_ban,
        "gls_errors": int(m.group(2)) if m else -1,
        "gls_xprop_violations": int(m.group(3)) if m else -1,
        "pass": bool(m and int(m.group(2)) == 0 and int(m.group(3)) == 0 and n_ban == 0 and n_asrh == 0),
    }


def main():
    meta = json.loads((GLUE_DIR / "nway_glue_hardened.json").read_text()) if (GLUE_DIR / "nway_glue_hardened.json").exists() else {}
    res = {}
    for n in (2, 3, 4, 6):
        r = run_glue_audit(n)
        res[f"n{n}"] = r
        print(
            f"[GLUE GLS] {r['module']:24s} | PASS={r['pass']} | errs={r['gls_errors']} xprop={r['gls_xprop_violations']} | "
            f"SLVT={r['slvt_cells']:3d} DFFHQN={r['dff_hqn']} DFFASRHQN={r['dff_asrhqn']} HB={r['hb_cells']} ban4={r['banned_stack4']}",
            flush=True,
        )
    out_p = RPT_DIR / "suite3_nway_glue_post_route_gls.json"
    out_p.write_text(json.dumps({"independent_gls_audit": res, "hardened_meta_present": bool(meta)}, indent=2))
    print(f"[DONE] Wrote {out_p}")


if __name__ == "__main__":
    main()
