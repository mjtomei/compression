#!/usr/bin/env python3
"""Phase 1B: Real .sdf Timing-Annotated 4-State Gate-Level Simulation (SDF-GLS)
for ALL 5 Pass-1 BitPar_TDM1 Leaf Macros (256-cell scope-partitioned for >30x SDF speedup!):
  1. wg_w1_bitpar_p4_48x96_u60   (4-stage BitPar W1 matvec)
  2. wg_head_bitpar_p4_96x52_u60 (4-stage BitPar Head matvec)
  3. blk_exactnorm_96_p6_u60     (6-stage ExactNorm)
  4. blk_nibble_softmax_p10_u60  (10-stage Nibble Softmax)
  5. blk_tans4b_p7_u60           (7-stage 4-bit tANS entropy coder)
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from normalize_opensta_sdf import normalize_sdf
from scope_partition_netlist import partition_flat_netlist, remap_sdf_instances

GLS_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_gls")
P1_SDF = GLS_DIR / "pass1_sdf"
P1_RTL = GLS_DIR / "pass1_rtl"
P1_NET = GLS_DIR / "pass1_netlists"
P1_WORK = GLS_DIR / "pass1_work"
P1_WORK.mkdir(parents=True, exist_ok=True)
LIB_V = GLS_DIR / "lib" / "asap7_slvt_sdf_gls.v"
IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"


def make_rtl_renamed(macro: str) -> Path:
    src = (P1_RTL / f"{macro}.v").read_text()
    renamed = re.sub(rf"\bmodule\s+{re.escape(macro)}\b", f"module {macro}_rtl", src, count=1)
    out = P1_WORK / f"{macro}_rtl_golden.v"
    out.write_text(renamed)
    return out


def make_cts_balanced_sdf(norm_sdf: Path, out_sdf: Path) -> Path:
    """Diagnostic-only: zero ONLY manual clock-tree buffer IOPATH skew (u_ck* / clkbuf*)
    while preserving 100% of real 3D .spef data-path IOPATHs + $setup/$hold checks!"""
    txt = norm_sdf.read_text()
    blocks = re.split(r"(?=^ \(CELL\b)", txt, flags=re.M)
    out = []
    for blk in blocks:
        if re.search(r"\(INSTANCE\s+(?:b\d+/)?(?:u_ck|clkbuf|clkload)", blk):
            blk = re.sub(r"\([-0-9.eE]+:[-0-9.eE]+:[-0-9.eE]+\)", "(0.0000:0.0000:0.0000)", blk)
        out.append(blk)
    out_sdf.write_text("".join(out))
    return out_sdf


def gen_tb_feedforward(macro: str, in_port: str, in_w: int, out_ports: list[tuple[str, int]], n_stages: int, active_sdf: Path) -> Path:
    tb_p = P1_WORK / f"tb_{macro}_sdf.v"
    out_decls = "\n".join(f"  wire [{w-1}:0] {p}_dut, {p}_ref;" for p, w in out_ports)
    dut_conns = ", ".join(f".{p}({p}_dut)" for p, _ in out_ports)
    ref_conns = ", ".join(f".{p}({p}_ref)" for p, _ in out_ports)
    x_expr = " ^ ".join(f"(^{p}_dut)" for p, _ in out_ports)
    t0_x_expr = " || ".join(f"(^{p}_dut === 1'bx)" for p, _ in out_ports)
    cmp_expr = " || ".join(f"({p}_dut !== {p}_ref)" for p, _ in out_ports)
    n_words = (in_w + 31) // 32
    stim_lines = "\n".join(
        f"      vec_in[{min((i+1)*32, in_w)-1}:{i*32}] = $random(seed);" for i in range(n_words)
    )

    tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{macro}_sdf;
  real clk_half_ns = 0.250;
  real t_drive_ns  = 0.160;
  reg clk = 1'b0;
  reg [{in_w-1}:0] {in_port} = {in_w}'d0;
  reg [{in_w-1}:0] vec_in;
{out_decls}

  {macro} dut (.clk(clk), .{in_port}({in_port}), {dut_conns});
  {macro}_rtl u_ref (.clk(clk), .{in_port}({in_port}), {ref_conns});

  always #(clk_half_ns) clk = ~clk;

  integer seed = 32'h1357_2468;
  integer cyc, errs = 0, x_viols = 0, checked = 0;
  integer flush_cycs = {n_stages + 4};
  integer total_vecs = 80;
  reg t0_x_seen = 1'b0;

  initial begin
    if (!$value$plusargs("CLK_HALF_NS=%f", clk_half_ns)) clk_half_ns = 0.250;
    if (!$value$plusargs("DRIVE_DELAY_NS=%f", t_drive_ns)) t_drive_ns = 0.160;
    $sdf_annotate("{active_sdf}", dut);
    #0.02;
    if ({t0_x_expr}) begin
      t0_x_seen = 1'b1;
      $display("[PASS] T0_XBOOT: {macro} unreset TCFF/DFF flops genuinely start at 1'bx at t=0!");
    end else begin
      $display("[FAIL] T0_XBOOT: {macro} outputs were NOT 1'bx at t=0!");
    end

    for (cyc = 0; cyc < flush_cycs + total_vecs; cyc = cyc + 1) begin
{stim_lines}
      @(posedge clk);
      if (cyc >= flush_cycs) begin
        checked = checked + 1;
        if (({x_expr}) === 1'bx || ({x_expr}) === 1'bz) begin
          if (x_viols < 8)
            $display("[XPROP_ERR] {macro} cyc=%0d output has X/Z!", cyc);
          x_viols = x_viols + 1;
        end
        if ({cmp_expr}) begin
          if (errs < 8)
            $display("[MISMATCH] {macro} cyc=%0d dut != golden_rtl!", cyc);
          errs = errs + 1;
        end
      end
      {in_port} <= #(t_drive_ns) vec_in;
    end

    $display("PASS1_SUMMARY macro={macro} t0_x=%0d checked=%0d errs=%0d xprop_viol=%0d",
             t0_x_seen, checked, errs, x_viols);
    $finish;
  end
endmodule
""")
    return tb_p


def gen_tb_tans4b(active_sdf: Path) -> Path:
    macro = "blk_tans4b_p7_u60"
    tb_p = P1_WORK / f"tb_{macro}_sdf.v"
    tb_p.write_text(f"""`timescale 1ns/1ps
module tb_{macro}_sdf;
  real clk_half_ns = 0.250;
  real t_drive_ns  = 0.090;
  reg clk = 1'b0;
  reg rst_n = 1'b0;
  reg mode_dec = 1'b0;
  reg [3:0] stream_id = 4'd0;
  reg [3:0] sym_in = 4'd0;
  reg [5:0] in_bits = 6'd0;
  reg [95:0] freq_in = 96'd0;
  reg [95:0] cdf_in = 96'd0;

  wire [3:0] sym_out_dut, sym_out_ref;
  wire [5:0] out_bits_dut, out_bits_ref;
  wire out_valid_dut, out_valid_ref, need_in_dut, need_in_ref;
  wire [11:0] state_out_dut, state_out_ref;

  {macro} dut (
    .clk(clk), .rst_n(rst_n), .mode_dec(mode_dec),
    .stream_id(stream_id), .sym_in(sym_in), .in_bits(in_bits),
    .freq_in(freq_in), .cdf_in(cdf_in),
    .sym_out(sym_out_dut), .out_bits(out_bits_dut),
    .out_valid(out_valid_dut), .need_in(need_in_dut), .state_out(state_out_dut)
  );
  {macro}_rtl u_ref (
    .clk(clk), .rst_n(rst_n), .mode_dec(mode_dec),
    .stream_id(stream_id), .sym_in(sym_in), .in_bits(in_bits),
    .freq_in(freq_in), .cdf_in(cdf_in),
    .sym_out(sym_out_ref), .out_bits(out_bits_ref),
    .out_valid(out_valid_ref), .need_in(need_in_ref), .state_out(state_out_ref)
  );

  always #(clk_half_ns) clk = ~clk;

  integer seed = 32'hCAFE_BABE;
  integer cyc, errs = 0, x_viols = 0, checked = 0;
  reg t0_x_seen = 1'b0;
  wire x_any = ^{{sym_out_dut, out_bits_dut, out_valid_dut, need_in_dut, state_out_dut}};

  initial begin
    if (!$value$plusargs("CLK_HALF_NS=%f", clk_half_ns)) clk_half_ns = 0.250;
    if (!$value$plusargs("DRIVE_DELAY_NS=%f", t_drive_ns)) t_drive_ns = 0.090;
    freq_in = {{16{{6'd4}}}};
    cdf_in  = {{6'd60,6'd56,6'd52,6'd48,6'd44,6'd40,6'd36,6'd32,6'd28,6'd24,6'd20,6'd16,6'd12,6'd8,6'd4,6'd0}};
    $sdf_annotate("{active_sdf}", dut);
    #0.02;
    if (x_any === 1'bx) begin
      t0_x_seen = 1'b1;
      $display("[PASS] T0_XBOOT: {macro} unreset TCFF flops genuinely start at 1'bx at t=0!");
    end else begin
      $display("[FAIL] T0_XBOOT: {macro} outputs were NOT 1'bx at t=0!");
    end

    for (cyc = 0; cyc < 20; cyc = cyc + 1) begin
      @(posedge clk);
      stream_id <= #(t_drive_ns) cyc[3:0];
      rst_n <= #(t_drive_ns) 1'b0;
    end
    @(posedge clk);
    rst_n <= #(t_drive_ns) 1'b1;
    for (cyc = 0; cyc < 10; cyc = cyc + 1) begin
      @(posedge clk);
      stream_id <= #(t_drive_ns) cyc[3:0];
      sym_in <= #(t_drive_ns) cyc[3:0];
    end

    for (cyc = 0; cyc < 100; cyc = cyc + 1) begin
      @(posedge clk);
      checked = checked + 1;
      if (x_any === 1'bx || x_any === 1'bz) begin
        if (x_viols < 8)
          $display("[XPROP_ERR] {macro} cyc=%0d out has X/Z! state=%h sym=%h bits=%h ov=%b ni=%b",
                   cyc, state_out_dut, sym_out_dut, out_bits_dut, out_valid_dut, need_in_dut);
        x_viols = x_viols + 1;
      end
      if (sym_out_dut !== sym_out_ref || out_bits_dut !== out_bits_ref ||
          out_valid_dut !== out_valid_ref || need_in_dut !== need_in_ref ||
          state_out_dut !== state_out_ref) begin
        if (errs < 8)
          $display("[MISMATCH] {macro} cyc=%0d dut=(%h,%h,%b,%b,%h) ref=(%h,%h,%b,%b,%h)",
                   cyc, sym_out_dut, out_bits_dut, out_valid_dut, need_in_dut, state_out_dut,
                   sym_out_ref, out_bits_ref, out_valid_ref, need_in_ref, state_out_ref);
        errs = errs + 1;
      end
      mode_dec  <= #(t_drive_ns) (cyc >= 50) ? 1'b1 : 1'b0;
      stream_id <= #(t_drive_ns) $random(seed);
      sym_in    <= #(t_drive_ns) $random(seed);
      in_bits   <= #(t_drive_ns) $random(seed);
    end

    $display("PASS1_SUMMARY macro={macro} t0_x=%0d checked=%0d errs=%0d xprop_viol=%0d",
             t0_x_seen, checked, errs, x_viols);
    $finish;
  end
endmodule
""")
    return tb_p


def run_one_sim(bin_p: Path, active_sdf: Path, sdf_src: Path, freq_ghz: float, drive_ns: float, log_p: Path, flush_cycs: int) -> dict:
    if active_sdf.exists() or active_sdf.is_symlink():
        active_sdf.unlink()
    active_sdf.symlink_to(sdf_src)
    half_ns = 0.5 / freq_ghz
    t0 = time.perf_counter()
    p = subprocess.run(
        [VVP, str(bin_p), f"+CLK_HALF_NS={half_ns:.6f}", f"+DRIVE_DELAY_NS={drive_ns:.4f}"],
        capture_output=True, text=True, timeout=180,
    )
    dt = time.perf_counter() - t0
    out = p.stdout + "\n" + p.stderr
    log_p.write_text(out)
    sdf_errs = len(re.findall(r"SDF ERROR:", out))
    t_min_ns = (flush_cycs - 1) * (1.0 / freq_ghz)
    setup_v, hold_v = 0, 0
    sample_viols = []
    for ln in out.splitlines():
        m = re.search(r"Timing violation: \$(\w+) at ([0-9.]+)", ln)
        if m and float(m.group(2)) >= t_min_ns:
            if m.group(1) == "setup": setup_v += 1
            elif m.group(1) == "hold": hold_v += 1
            if len(sample_viols) < 4:
                sample_viols.append(ln.strip())
    m = re.search(r"PASS1_SUMMARY macro=\S+ t0_x=(\d+) checked=(\d+) errs=(\d+) xprop_viol=(\d+)", out)
    return {
        "freq_ghz": freq_ghz,
        "period_ns": round(1.0 / freq_ghz, 4),
        "sdf_file": sdf_src.name,
        "wall_s": round(dt, 2),
        "sdf_errors": sdf_errs,
        "timing_violations_post_flush": setup_v + hold_v,
        "setup_violations": setup_v,
        "hold_violations": hold_v,
        "sample_viols": sample_viols,
        "t0_xboot_verified": bool(int(m.group(1))) if m else False,
        "vectors_checked": int(m.group(2)) if m else 0,
        "mismatches": int(m.group(3)) if m else -1,
        "xprop_violations": int(m.group(4)) if m else -1,
        "log": str(log_p),
    }


def process_macro(spec: dict) -> tuple[str, dict]:
    macro = spec["name"]
    rv_p = P1_NET / f"{macro}_routed.v"
    part_net = P1_WORK / f"{macro}_part256.v"
    imap = partition_flat_netlist(rv_p, part_net, bucket_size=256)

    norm_stats = {}
    for corner in ("070v_tt", "050v_tt", "ff_hold"):
        tmp_f = P1_WORK / f"{macro}_{corner}_folded.sdf"
        st = normalize_sdf(P1_SDF / f"{macro}_{corner}.sdf", tmp_f, fold_interconnect=True)
        fin = P1_WORK / f"{macro}_{corner}_part256.sdf"
        st["remapped_cells"] = remap_sdf_instances(tmp_f, fin, imap)
        norm_stats[corner] = st

    # +30ps hold skew corner
    tmp_sk = P1_WORK / f"{macro}_ff_skew30_folded.sdf"
    normalize_sdf(P1_SDF / f"{macro}_ff_hold.sdf", tmp_sk, hold_skew_ps=30.0, fold_interconnect=True)
    remap_sdf_instances(tmp_sk, P1_WORK / f"{macro}_ff_skew30_part256.sdf", imap)

    # CTS-balanced diagnostic SDFs
    for c in ("070v_tt", "050v_tt", "ff_hold"):
        make_cts_balanced_sdf(P1_WORK / f"{macro}_{c}_part256.sdf", P1_WORK / f"{macro}_{c}_ctsbal_part256.sdf")

    rv_txt = rv_p.read_text()
    all_inst = len(re.findall(r"^\s*(?:[A-Za-z0-9_]+_ASAP7_75t_SL|TCFF_1F_QUAD_CUST|MIRROR1F_POP7_3_GDS|FA24_2F_CUST|INV_2F_CUST)\s+", rv_txt, re.M))
    tie_inst = len(re.findall(r"^\s*TIE(?:HI|LO)x1_ASAP7_75t_SL\s+", rv_txt, re.M))
    active_inst = all_inst - tie_inst
    ann_cells = norm_stats["070v_tt"]["remapped_cells"]

    rtl_p = make_rtl_renamed(macro)
    active_sdf = P1_WORK / f"active_{macro}.sdf"
    if spec["kind"] == "tans":
        tb_p = gen_tb_tans4b(active_sdf)
        flush_c = 25
    else:
        tb_p = gen_tb_feedforward(macro, spec["in_port"], spec["in_w"], spec["out_ports"], spec["n_stages"], active_sdf)
        flush_c = spec["n_stages"] + 4

    bins = {}
    for tmode in ("typ", "min"):
        bp = P1_WORK / f"sim_{macro}_{tmode}"
        cmd = [IVERILOG, "-g2012", "-gspecify", f"-T{tmode}", "-o", str(bp), str(LIB_V), str(part_net), str(rtl_p), str(tb_p)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"Compile failed for {macro} ({tmode}):\n{p.stdout}\n{p.stderr}")
        bins[tmode] = bp

    sta_meta = json.loads((P1_SDF / "pass1_sta_summary.json").read_text())[macro]
    f_cliff_70 = round(max(3.5, (sta_meta["070v_tt"]["fmax_ghz"] or 2.3) * 1.55), 3)

    res = {
        "module": macro,
        "n_stages": spec["n_stages"],
        "timing_active_cells": active_inst,
        "sdf_annotated_cells": ann_cells,
        "sdf_annotation_coverage_pct": round(100.0 * ann_cells / max(1, active_inst), 3),
        "sdf_annotated_interconnects": norm_stats["070v_tt"]["annotated_interconnects"],
        "sdf_annotated_iopaths": norm_stats["070v_tt"]["annotated_iopaths"],
        "sdf_annotated_timingchecks": norm_stats["070v_tt"]["annotated_timingchecks"],
        "opensta": sta_meta,
        "unmodified_sdf_runs": {},
        "cts_balanced_diag_runs": {},
    }

    d70, d50, dff = spec["drive_070_ns"], spec["drive_050_ns"], spec["drive_ff_ns"]
    res["unmodified_sdf_runs"]["0p70v_tt_2p00ghz"] = run_one_sim(
        bins["typ"], active_sdf, P1_WORK / f"{macro}_070v_tt_part256.sdf", 2.000, d70, P1_WORK / f"{macro}_070v_unmod.log", flush_c
    )
    res["unmodified_sdf_runs"]["0p50v_tt_0p595ghz"] = run_one_sim(
        bins["typ"], active_sdf, P1_WORK / f"{macro}_050v_tt_part256.sdf", 0.595, d50, P1_WORK / f"{macro}_050v_unmod.log", flush_c
    )
    res["unmodified_sdf_runs"]["ff_hold_min"] = run_one_sim(
        bins["min"], active_sdf, P1_WORK / f"{macro}_ff_hold_part256.sdf", 2.000, dff, P1_WORK / f"{macro}_ff_unmod.log", flush_c
    )
    res["unmodified_sdf_runs"]["0p70v_overclock_cliff"] = run_one_sim(
        bins["typ"], active_sdf, P1_WORK / f"{macro}_070v_tt_part256.sdf", f_cliff_70, min(d70, 0.20 / f_cliff_70), P1_WORK / f"{macro}_cliff_unmod.log", flush_c
    )
    if macro == "blk_tans4b_p7_u60":
        res["unmodified_sdf_runs"]["ff_hold_skew30ps"] = run_one_sim(
            bins["min"], active_sdf, P1_WORK / f"{macro}_ff_skew30_part256.sdf", 2.000, dff + 0.03, P1_WORK / f"{macro}_ff_skew30.log", flush_c
        )

    res["cts_balanced_diag_runs"]["0p70v_tt_2p00ghz"] = run_one_sim(
        bins["typ"], active_sdf, P1_WORK / f"{macro}_070v_tt_ctsbal_part256.sdf", 2.000, 0.060, P1_WORK / f"{macro}_070v_ctsbal.log", flush_c
    )
    res["cts_balanced_diag_runs"]["0p50v_tt_0p595ghz"] = run_one_sim(
        bins["typ"], active_sdf, P1_WORK / f"{macro}_050v_tt_ctsbal_part256.sdf", 0.595, 0.120, P1_WORK / f"{macro}_050v_ctsbal.log", flush_c
    )
    res["cts_balanced_diag_runs"]["ff_hold_min"] = run_one_sim(
        bins["min"], active_sdf, P1_WORK / f"{macro}_ff_hold_ctsbal_part256.sdf", 2.000, 0.050, P1_WORK / f"{macro}_ff_ctsbal.log", flush_c
    )
    res["cts_balanced_diag_runs"]["0p70v_overclock_cliff"] = run_one_sim(
        bins["typ"], active_sdf, P1_WORK / f"{macro}_070v_tt_ctsbal_part256.sdf", f_cliff_70, 0.040, P1_WORK / f"{macro}_cliff_ctsbal.log", flush_c
    )

    u70 = res["unmodified_sdf_runs"]["0p70v_tt_2p00ghz"]
    c70 = res["cts_balanced_diag_runs"]["0p70v_tt_2p00ghz"]
    c50 = res["cts_balanced_diag_runs"]["0p50v_tt_0p595ghz"]
    cl  = res["cts_balanced_diag_runs"]["0p70v_overclock_cliff"]
    print(f"[{macro:28s}] cov={res['sdf_annotation_coverage_pct']:5.1f}% | "
          f"unmod070: errs={u70['mismatches']:2d} H={u70['hold_violations']:4d} S={u70['setup_violations']:3d} | "
          f"ctsbal070: errs={c70['mismatches']} xV={c70['xprop_violations']} V={c70['timing_violations_post_flush']} | "
          f"ctsbal050: errs={c50['mismatches']} V={c50['timing_violations_post_flush']} | "
          f"cliff@{f_cliff_70}GHz: S={cl['setup_violations']} errs={cl['mismatches']} xV={cl['xprop_violations']}", flush=True)
    return macro, res


MACROS = [
    {"name": "wg_w1_bitpar_p4_48x96_u60",  "kind": "ff", "in_port": "x_in",      "in_w": 192, "out_ports": [("y_out", 384)], "n_stages": 4,  "drive_070_ns": 0.140, "drive_050_ns": 0.280, "drive_ff_ns": 0.110},
    {"name": "wg_head_bitpar_p4_96x52_u60","kind": "ff", "in_port": "x_in",      "in_w": 288, "out_ports": [("y_out", 312)], "n_stages": 4,  "drive_070_ns": 0.140, "drive_050_ns": 0.280, "drive_ff_ns": 0.110},
    {"name": "blk_exactnorm_96_p6_u60",    "kind": "ff", "in_port": "x_in",      "in_w": 384, "out_ports": [("y_out", 384)], "n_stages": 6,  "drive_070_ns": 0.140, "drive_050_ns": 0.280, "drive_ff_ns": 0.110},
    {"name": "blk_nibble_softmax_p10_u60", "kind": "ff", "in_port": "logits_in", "in_w": 96,  "out_ports": [("freq_out", 96), ("cdf_out", 96)], "n_stages": 10, "drive_070_ns": 0.110, "drive_050_ns": 0.220, "drive_ff_ns": 0.090},
    {"name": "blk_tans4b_p7_u60",          "kind": "tans", "n_stages": 7, "drive_070_ns": 0.090, "drive_050_ns": 0.180, "drive_ff_ns": 0.075},
]


def main() -> None:
    out = {}
    with ThreadPoolExecutor(max_workers=5) as ex:
        for name, r in ex.map(process_macro, MACROS):
            out[name] = r
    out_p = GLS_DIR / "phase1b_pass1_macros_sdf_gls.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Phase 1B Pass-1 macro results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
