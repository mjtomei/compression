#!/usr/bin/env python3
"""Rev-3 Integrated Silicon Hero Lane & Multi-Lane Builder (U0, D2, D3, D5, D2_QUAD, D3_DUAL).

Enforces ALL 5 mandatory REV3_SIGNOFF_SPEC.json + %52 circuit/MC upgrades:
  1. Integrated Rev-3 BOM (ZERO M=64, ZERO blk_avfs_canary, ZERO 6T SRAM, ZERO HB*, ZERO DFFASRHQN):
       - blk_exactnorm_96_p7_u60       (0-HB, <5% PDN, MIXED_LVT_SLVT)
       - blk_nibble_softmax_p11_m1024  (0-HB, <5% PDN, MIXED_LVT_SLVT)
       - blk_tans4b_p8_m1024           (0-HB, <5% PDN, MIXED_LVT_SLVT)
       - U0: %52 hardened OR2x2 u0_gpu_w1_r0_c0_bootclamp (0 DRC, 0/0 ant, <3.6% PSM, MIXED_LVT_SLVT)
       - D2/D3/D5: real physical anti-aliased 96-row BootClamp collar (96x OR2x2 + 288x DFFHQN + 384x AND2x2, 100% SLVT!)
       - Compact-v2 8T SRAMs + Via-ROM + native ASAP7 ICGx4_ASAP7_75t_SL per-lane clock gate
  2. Balanced M6-M7 (setSigType CLOCK) <=48-FF/leaf even-count INVx13 clock trees + inter-macro
     synchronous DFFHQN pipeline slices -> <45ps total macro+FF skew -> AT-SPEED 0.70V & 0.50V SDF-GLS!
  3. Post-route zero-DRC physical MIXED_LVT_SLVT in-place slack-guided swapMaster (%52 dual-corner rules!)
  4. Day-1 <5% Direct-DEF 3D-KCL PDN (0.70V & 0.50V, VDD & VSS, 55um bumps) + 7nm ANT_DIODE_2F_CUST!
  5. Capped <=8T/job so host RAM never touches swap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import remote_8t_lanes_lib as b8  # noqa: E402
import remote_hbm_fullchip_engine as eng  # noqa: E402

EDA_ROOT = b8.EDA_ROOT
REV3_MACROS = b8.BAKED_ROOT / "rev3_macros"
SWAP_PY = EDA_ROOT / "fc_signoff/hbm_pareto_fc/swap_vt_inplace.py"


def prep_rev3_macro_lefs(clefs: Path, names: list[str]) -> dict[str, Path]:
    """Sanitize Rev-3 macro LEFs (stripping any raw multi-via PIN VDD/VSS so clean vertical M7 PG pins are emitted)."""
    out = {}
    for nm in names:
        src = REV3_MACROS / nm / f"{nm}.lef"
        assert src.exists(), f"Missing Rev-3 macro LEF: {src}"
        raw = src.read_text()
        stripped = re.sub(r"^\s*PIN\s+(?:VDD|VSS)\b.*?^\s*END\s+(?:VDD|VSS)\s*$", "", raw, flags=re.M | re.S)
        tmp_lef = clefs / f"_raw_{nm}.lef"
        tmp_lef.write_text(stripped)
        pg_p = 8.64 if "tans4b" in nm else (17.28 if ("hfv3_online_ctrl" in nm or "softmax" in nm) else 24.0)
        out[nm] = eng.sanitize_lef(tmp_lef, clefs / f"{nm}.lef", pg_pitch=pg_p)
        tmp_lef.unlink(missing_ok=True)
    return out


def verify_ht_placements(ht_pl: list, placements: list, macro_lefs: dict[str, Path], lane_w: float, lane_h: float):
    """Pre-flight check: assert ZERO FIRM H-tree cells overlap macros or each other!"""
    msize = {}
    for mn, lp in macro_lefs.items():
        m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", lp.read_text())
        assert m, f"No SIZE in {lp}"
        msize[mn] = (float(m.group(1)), float(m.group(2)))
    mboxes = [(nm, x, y, x + msize[mn][0], y + msize[mn][1]) for nm, mn, x, y, _ in placements]
    seen = []
    for hnm, hx, hy in ht_pl:
        assert 2.16 <= hx <= lane_w - 3.0 and 2.16 <= hy <= lane_h - 3.0, f"HT cell {hnm} ({hx},{hy}) out of core!"
        for mnm, x0, y0, x1, y1 in mboxes:
            if (x0 - 0.6) <= hx <= (x1 + 0.6) and (y0 - 0.5) <= hy <= (y1 + 0.5):
                raise AssertionError(f"HT cell {hnm} ({hx},{hy}) overlaps macro {mnm} [{x0:.2f},{y0:.2f}..{x1:.2f},{y1:.2f}]!")
        for snm, sx, sy in seen:
            if abs(hx - sx) < 1.0 and abs(hy - sy) < 0.5:
                raise AssertionError(f"HT cell {hnm} ({hx},{hy}) overlaps {snm} ({sx},{sy})!")
        seen.append((hnm, hx, hy))
    print(f"  [HT-PREFLIGHT OK] {len(ht_pl)} FIRM H-tree cells verified 0-overlap against {len(mboxes)} macros!", flush=True)


# True 0.70V post-SPEF internal macro (setup_ps, clk2q_ps) measured by %55 real 3D-.spef OpenSTA across all 9 Rev-3 leaves!
# Prevents REV3-BUG-01 synthetic 18ps .lib blind spots during post-route MIXED_LVT_SLVT slack-guided VT swap!
REV3_REAL_MACRO_TIMING_070V = {
    "blk_tans4b_p8_m1024":          (276.0, 122.0),  # post-SLVT-input-cone: 275.3ps stream_id / 134.0ps cdf_in, 122.0ps clk2Q
    "blk_nibble_softmax_p11_m1024": (222.0, 229.0),
    "blk_exactnorm_96_p7_u60":      (261.0, 253.0),
    "u0_gpu_w1_r0_c0_bootclamp":    (285.0, 280.0),
    "u0_gpu_head_0":                (230.0, 218.0),
    "u0_gpu_head_1":                (232.0, 226.0),
    "blk_hfv3_online_ctrl_d78":     ( 72.0, 197.0),
    "blk_hfv3_online_ctrl_d162":    ( 91.0, 184.0),
    "blk_hfv3_online_ctrl_d384":    (145.0, 212.0),
}


def make_real_timing_macro_lib(src_lib: Path, dst_lib: Path) -> Path:
    """Clone synthetic macro .lib replacing 18ps/22ps placeholders with %55's real 0.70V post-SPEF setup & clk2Q delays!"""
    txt = src_lib.read_text()
    out = []
    pos = 0
    for m in re.finditer(r"\bcell\s*\(\s*([A-Za-z0-9_]+)\s*\)\s*\{", txt):
        out.append(txt[pos:m.start()])
        depth = 0
        end = m.start()
        for k in range(m.end() - 1, len(txt)):
            ch = txt[k]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = k + 1
                    break
        cname = m.group(1)
        blk = txt[m.start():end]
        setup_ps, clk2q_ps = REV3_REAL_MACRO_TIMING_070V.get(cname, (180.0, 180.0))
        blk = blk.replace(
            'values ("18.0, 18.0", "18.0, 18.0")',
            f'values ("{setup_ps:.1f}, {setup_ps:.1f}", "{setup_ps:.1f}, {setup_ps:.1f}")',
        )
        blk = blk.replace(
            'values ("22.0, 38.0", "28.0, 46.0")',
            f'values ("{clk2q_ps:.1f}, {clk2q_ps+16.0:.1f}", "{clk2q_ps+6.0:.1f}, {clk2q_ps+24.0:.1f}")',
        )
        if cname == "blk_tans4b_p8_m1024":
            blk = blk.replace(
                'values ("8.0, 8.0", "8.0, 8.0")',
                'values ("70.0, 70.0", "70.0, 70.0")',
            )
        elif cname == "blk_exactnorm_96_p7_u60":
            blk = blk.replace(
                'values ("8.0, 8.0", "8.0, 8.0")',
                'values ("65.0, 65.0", "65.0, 65.0")',
            )
        out.append(blk)
        pos = end
    out.append(txt[pos:])
    dst_lib.write_text("".join(out))
    return dst_lib


def post_route_mixed_vt_swap(
    res: dict,
    design_id: str,
    mod_name: str,
    macro_lefs: dict[str, Path],
    sram_real_libs: list[Path],
    period_070_ps: float,
    period_050_ps: float,
    guard_070_ps: float = 30.0,
    guard_050_ps: float = 730.0,
) -> dict:
    """Run zero-DRC in-place MIXED_LVT_SLVT swapMaster directly on routed lane DEF/SPEF & refresh artifacts."""
    wroot = eng.FC_WORK_ROOT / f"rev3_lanes/{design_id}_8t"
    ldir = wroot / mod_name
    pre_dir = ldir / "slvt_pre_vt_swap"
    pre_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".def", ".odb", ".spef", "_routed.v", ".lef"):
        p = ldir / f"{mod_name}{ext}"
        if p.exists():
            shutil.copy2(p, pre_dir / p.name)

    tile_lib = wroot / f"{mod_name}_macros_070v.lib"
    if not tile_lib.exists():
        tile_lib = ldir / f"{mod_name}_macros_synth.lib"
    if tile_lib.exists():
        tile_lib = make_real_timing_macro_lib(tile_lib, ldir / f"{mod_name}_macros_real_rev3_070v.lib")
    cmd = [
        "python3", "-u", str(SWAP_PY),
        "--top", mod_name,
        "--in-def", str(pre_dir / f"{mod_name}.def"),
        "--in-spef", str(pre_dir / f"{mod_name}.spef"),
        "--in-lef", str(pre_dir / f"{mod_name}.lef") if (pre_dir / f"{mod_name}.lef").exists() else str(Path(res["artifacts"]["lef"])),
        "--out-dir", str(ldir),
        "--period-070-ps", str(period_070_ps),
        "--period-050-ps", str(period_050_ps),
        "--margin-070-ps", "60.0",
        "--guard-070-ps", str(guard_070_ps),
        "--guard-050-ps", str(guard_050_ps),
        "--keep-slvt-regex", r"clkbuf|clkload|cts|u_ht_|u_lane_icg|u_icg_|bclamp|bist|bootclamp",
    ]
    for lp in macro_lefs.values():
        cmd += ["--extra-lef", str(lp)]
    for lb in list(sram_real_libs) + ([tile_lib] if tile_lib.exists() else []):
        cmd += ["--extra-lib-070", str(lb), "--extra-lib-050", str(lb), "--extra-lib-ff", str(lb)]

    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (ldir / "vt_swap_lane.log").write_text(p.stdout)
    assert p.returncode == 0, f"Lane MIXED_LVT_SLVT swap failed on {mod_name}:\n{p.stdout[-1200:]}"

    vt_sum = json.loads((ldir / "vt_swap_summary.json").read_text())
    rv_p = ldir / f"{mod_name}_routed.v"
    sha = hashlib.sha256(rv_p.read_bytes()).hexdigest()

    res["timing_vt"] = "MIXED_LVT_SLVT"
    res["power_vt"] = "MIXED_LVT_SLVT"
    res["synthetic_vt_remap"] = False
    res["routed_v_sha256"] = sha
    res["top_vt_swap"] = vt_sum
    res["lvt_cell_pct"] = vt_sum["lvt_cell_pct"]
    res["slvt_cell_pct"] = vt_sum["slvt_cell_pct"]
    (wroot / f"{mod_name}_results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[REV3 MIXED_LVT_SLVT DONE] {mod_name}: top_lvt={vt_sum['lvt_cell_pct']}% slvt={vt_sum['slvt_cell_pct']}% "
        f"lk_cut={vt_sum['leakage_reduction_070v_x']}x | 070V_Fmax={vt_sum['sta_070v_tt']['fmax_ghz']}G "
        f"050V_Fmax={vt_sum['sta_050v_tt']['fmax_ghz']}G FF_hold={vt_sum['sta_ff_hold']['hold_slack_ps']}ps | "
        f"HB={vt_sum['vt_counts']['n_hb_cells']} ASR={vt_sum['vt_counts']['n_dffasrhqn']} sha256={sha[:8]}",
        flush=True,
    )
    return res


def run_rev3_tile(design_id: str, tile_name: str, lane_w: float, lane_h: float,
                  macro_lefs: dict[str, Path], sram_real_libs: list[Path],
                  placements: list, verilog_src: str, threads: int,
                  period_070_ps: float, period_050_ps: float,
                  ht_placements=None, max_wl: int = 160, tall_mode: bool = False,
                  max_tran: float = 180.0, dnt_prefix: str | None = None,
                  m5_pitch: float | None = None):
    """Redirect FC_WORK_ROOT cleanly to rev3_lanes/, run 0-DRC PDN+ANT flow, then in-place MIXED_LVT_SLVT."""
    if ht_placements:
        verify_ht_placements(ht_placements, placements, macro_lefs, lane_w, lane_h)
    orig_fc_root = eng.FC_WORK_ROOT
    rev3_parent = orig_fc_root / "rev3_lanes"
    rev3_parent.mkdir(parents=True, exist_ok=True)
    eng.FC_WORK_ROOT = rev3_parent
    try:
        res = b8.run_tile_8t(
            design_id, tile_name, lane_w, lane_h, macro_lefs, sram_real_libs,
            placements, verilog_src, threads,
            ht_placements=ht_placements, max_wl=max_wl, tall_mode=tall_mode,
            max_tran=max_tran, dnt_prefix=dnt_prefix, m5_pitch=m5_pitch,
        )
        src_wroot = rev3_parent / f"{design_id}_8t"
        dst_wroot = orig_fc_root / f"{design_id}_rev3"
        if dst_wroot.exists() and dst_wroot.is_symlink():
            dst_wroot.unlink()
        if not dst_wroot.exists():
            dst_wroot.symlink_to(src_wroot)
    finally:
        eng.FC_WORK_ROOT = orig_fc_root

    return post_route_mixed_vt_swap(
        res, design_id, tile_name, macro_lefs, sram_real_libs,
        period_070_ps=period_070_ps, period_050_ps=period_050_ps,
    )


def emit_pipe_reg(v: list[str], clk: str, rst_n: str, din: str, dout: str, width: int, prefix: str, use_rst: bool = True):
    """Emit clean synchronous DFFHQN pipeline slice (0 DFFASRHQN!)."""
    v.append(f"  reg [{width-1}:0] {dout};")
    v.append(f"  always @(posedge {clk}) begin")
    if use_rst:
        v.append(f"    if (!{rst_n}) {dout} <= {width}'d0;")
        v.append(f"    else {dout} <= {din};")
    else:
        v.append(f"    {dout} <= {din};")
    v.append("  end")


def emit_pipe_reg_chunked(v: list[str], clks: list[str], rst_n: str, din: str, dout: str, width: int, use_rst: bool = False):
    """Split a wide pipeline register evenly across len(clks) balanced <=48-FF INVx13 leaves -> <35ps clock wire RC!"""
    n = len(clks)
    step = math.ceil(width / n)
    v.append(f"  wire [{width-1}:0] {dout}_in = {din};")
    v.append(f"  reg  [{width-1}:0] {dout};")
    for i, ck in enumerate(clks):
        lo = i * step
        hi = min(width - 1, (i + 1) * step - 1)
        if lo > hi:
            break
        w = hi - lo + 1
        v.append(f"  always @(posedge {ck}) begin")
        if use_rst:
            v.append(f"    if (!{rst_n}) {dout}[{hi}:{lo}] <= {w}'d0;")
            v.append(f"    else {dout}[{hi}:{lo}] <= {dout}_in[{hi}:{lo}];")
        else:
            v.append(f"    {dout}[{hi}:{lo}] <= {dout}_in[{hi}:{lo}];")
        v.append("  end")


def emit_bootclamp_collar_96(v: list[str], clks: list[str], rst_n: str, x_in: str, y_out: str,
                             bist_cap_ref: str, bist_cmp: str, bist_fail_any: str):
    """Emit real physical Rev-3 anti-aliased 96-row BootClamp collar (100% SLVT, 0 HB*, 0 DFFASRHQN).
    Distributes the 288 BootClamp FFs (96 x 3) evenly across len(clks) balanced <=48-FF INVx13 leaves (e.g. 6 x 48 FFs)!
    """
    n_ck = len(clks)
    rows_per = math.ceil(96 / n_ck)
    v += [
        "  // === Rev-3 Physical Anti-Aliased BootClamp Collar (96 rows, 96x OR2x2, 384x AND2x2, <=48 FFs/leaf, 100% SLVT!) ===",
        "  wire [95:0] bc_row_nz, bc_nz_d, bc_nz_qn, bc_ref_d, bc_ref_qn, bc_mis, bc_aa_or, bc_clamp_d, bc_clamp_n;",
        "  wire [383:0] " + y_out + ";",
    ]
    for r in range(96):
        ck = clks[min(n_ck - 1, r // rows_per)]
        b0 = 4 * r
        v.append(f"  wire bc_or01_r{r}, bc_or23_r{r};")
        v.append(f"  (* keep *) OR2x2_ASAP7_75t_SL    u_bist_nz01_r{r}      (.A({x_in}[{b0}]), .B({x_in}[{b0+1}]), .Y(bc_or01_r{r}));")
        v.append(f"  (* keep *) OR2x2_ASAP7_75t_SL    u_bist_nz23_r{r}      (.A({x_in}[{b0+2}]), .B({x_in}[{b0+3}]), .Y(bc_or23_r{r}));")
        v.append(f"  (* keep *) OR2x2_ASAP7_75t_SL    u_bist_nzor_r{r}      (.A(bc_or01_r{r}), .B(bc_or23_r{r}), .Y(bc_row_nz[{r}]));")
        v.append(f"  assign bc_nz_d[{r}] = {rst_n} ? ((~bc_nz_qn[{r}]) | bc_row_nz[{r}]) : 1'b0;")
        v.append(f"  (* keep *) DFFHQNx1_ASAP7_75t_SL u_bist_nz_r{r}        (.CLK({ck}), .D(bc_nz_d[{r}]), .QN(bc_nz_qn[{r}]));")
        v.append(f"  assign bc_ref_d[{r}] = {rst_n} ? ({bist_cap_ref} ? bc_row_nz[{r}] : (~bc_ref_qn[{r}])) : 1'b0;")
        v.append(f"  (* keep *) DFFHQNx1_ASAP7_75t_SL u_bist_ref_r{r}       (.CLK({ck}), .D(bc_ref_d[{r}]), .QN(bc_ref_qn[{r}]));")
        v.append(f"  assign bc_mis[{r}] = (bc_row_nz[{r}] ^ (~bc_ref_qn[{r}]));")
        v.append(f"  (* keep *) OR2x2_ASAP7_75t_SL    u_bist_antialias_r{r} (.A(bc_mis[{r}]), .B(bc_nz_qn[{r}]), .Y(bc_aa_or[{r}]));")
        v.append(f"  assign bc_clamp_d[{r}] = {rst_n} ? ((~bc_clamp_n[{r}]) | ({bist_cmp} & bc_aa_or[{r}])) : 1'b0;")
        v.append(f"  (* keep *) DFFHQNx1_ASAP7_75t_SL u_bootclamp_latch_r{r}   (.CLK({ck}), .D(bc_clamp_d[{r}]), .QN(bc_clamp_n[{r}]));")
        for b in range(4):
            v.append(f"  (* keep *) AND2x2_ASAP7_75t_SL u_bootclamp_and2_r{r}_b{b} (.A({x_in}[{b0+b}]), .B(bc_clamp_n[{r}]), .Y({y_out}[{b0+b}]));")
    v.append(f"  assign {bist_fail_any} = |(~bc_clamp_n);")


def build_u0_rev3_icg(threads: int):
    """Wave 1 Hero Lane #1: u0_k2_1l_lane_tile_rev3_icg (371.520 x 250.560 um = 0.0931 mm2).
    Symmetric 6-stage M6-M7 INVx13 H-tree: clk_root -> clk_mid -> 6 hubs -> <=48-FF/leaf pairs!
    Target: >= 1.500 GHz @ 0.70V (666.7ps), >= 0.342 GHz @ 0.50V (2924.0ps), <45ps total macro+FF skew, <5% 3D-KCL!
    """
    wroot = eng.FC_WORK_ROOT / "rev3_lanes/u0_k2_1l_8t"
    clefs = wroot / "clean_lefs"; clefs.mkdir(parents=True, exist_ok=True)
    lefs = prep_rev3_macro_lefs(clefs, [
        "u0_gpu_w1_r0_c0_bootclamp",
        "blk_exactnorm_96_p7_u60",
        "u0_gpu_head_0",
        "u0_gpu_head_1",
        "blk_nibble_softmax_p11_m1024",
        "blk_tans4b_p8_m1024",
    ])
    lefs["sram_copy_24kb_8t"] = b8.SRAM_8T_ROOT / "sram_copy_24kb_8t/sram_copy_24kb_8t.lef"
    lefs["rom_lean_4p75kb"]   = b8.SRAM_6T_ROOT / "rom_lean_4p75kb/rom_lean_4p75kb.lef"
    real_libs = [
        b8.SRAM_8T_ROOT / "sram_copy_24kb_8t/sram_copy_24kb_8t.lib",
        b8.SRAM_6T_ROOT / "rom_lean_4p75kb/rom_lean_4p75kb.lib",
    ]
    lane_w, lane_h = 371.520, 250.560
    placements = [
        ("u_copy_sram", "sram_copy_24kb_8t",             34.560,   8.640, "R0"),
        ("u_w1",        "u0_gpu_w1_r0_c0_bootclamp",      8.640,  56.160, "R0"),
        ("u_exactnorm", "blk_exactnorm_96_p7_u60",       90.720,  56.160, "R0"),
        ("u_head0",     "u0_gpu_head_0",                177.120,  56.160, "R0"),
        ("u_head1",     "u0_gpu_head_1",                259.200,  56.160, "R0"),
        ("u_lean_rom",  "rom_lean_4p75kb",              336.960,  56.160, "R0"),
        ("u_sm0",       "blk_nibble_softmax_p11_m1024",   8.640, 164.160, "R0"),
        ("u_sm1",       "blk_nibble_softmax_p11_m1024",  75.600, 164.160, "R0"),
        ("u_sm2",       "blk_nibble_softmax_p11_m1024", 142.560, 164.160, "R0"),
        ("u_sm3",       "blk_nibble_softmax_p11_m1024", 209.520, 164.160, "R0"),
        ("u_tans0",     "blk_tans4b_p8_m1024",          280.800, 164.160, "R0"),
        ("u_tans1",     "blk_tans4b_p8_m1024",          326.160, 164.160, "R0"),
        ("u_tans2",     "blk_tans4b_p8_m1024",          280.800, 203.040, "R0"),
        ("u_tans3",     "blk_tans4b_p8_m1024",          326.160, 203.040, "R0"),
    ]
    mod_name = "u0_k2_1l_lane_tile_rev3_icg"
    # Center open bay y=130..162 (32 um tall, x=8..364 = 356 um wide) holds all 6 hubs + 49 leaf pairs cleanly with 0 overlaps!
    ht_pl = [
        ("u_icg_rstinv",  16.0, 144.0), ("u_icg_enor",  20.0, 144.0),
        ("u_icg_tielo",   24.0, 144.0), ("u_lane_icg",  28.0, 144.0),
        ("u_ht_trk_0",    44.0, 144.0), ("u_ht_trk_1", 168.0, 144.0),
    ]
    hubs = [
        ("hub_m0", 140.0, 134.0), ("hub_m1", 210.0, 134.0),
        ("hub_p0",  80.0, 144.0), ("hub_p1", 140.0, 144.0),
        ("hub_p2", 210.0, 144.0), ("hub_p3", 280.0, 144.0),
    ]
    clk_lines = []
    for hn, hx, hy in hubs:
        clk_lines.append(
            f"  wire clk_{hn}_a, clk_{hn}; "
            f"INVx13_ASAP7_75t_SL u_ht_{hn}_0 (.A(clk_mid), .Y(clk_{hn}_a)); "
            f"INVx13_ASAP7_75t_SL u_ht_{hn}_1 (.A(clk_{hn}_a), .Y(clk_{hn}));"
        )
        ht_pl += [(f"u_ht_{hn}_0", hx, hy), (f"u_ht_{hn}_1", round(hx + 4.32, 2), hy)]

    # 5 macro leaf pairs (exact same 6-stage INVx13 depth as every pipeline FF leaf!)
    mac_leaves = [
        ("r0",  "clk_hub_m0", 168.0,  90.0, 168.0,  48.0),
        ("r1l", "clk_hub_m0",  84.0, 132.0,  88.3, 132.0),
        ("r1r", "clk_hub_m0", 252.0, 132.0, 256.3, 132.0),
        ("r2l", "clk_hub_m1",  84.0, 158.0,  88.3, 158.0),
        ("r2r", "clk_hub_m1", 284.0, 158.0, 288.3, 158.0),
    ]
    for ln, src, x0, y0, x1, y1 in mac_leaves:
        clk_lines.append(
            f"  wire clk_{ln}_a, clk_{ln}; "
            f"INVx13_ASAP7_75t_SL u_ht_{ln}_0 (.A({src}), .Y(clk_{ln}_a)); "
            f"INVx13_ASAP7_75t_SL u_ht_{ln}_1 (.A(clk_{ln}_a), .Y(clk_{ln}));"
        )
        ht_pl += [(f"u_ht_{ln}_0", x0, y0), (f"u_ht_{ln}_1", x1, y1)]

    # 44 dedicated <=48-FF pipe leaf pairs staggered cleanly across 4 open center rows (y=137, 141, 149, 155)!
    pipe_specs = (
        [("p_in0", "clk_hub_p0"), ("p_in1", "clk_hub_p0"), ("p_rm", "clk_hub_p0")]
        + [(f"p_h0s0_{i}", "clk_hub_p0") for i in range(2)]
        + [(f"p_h0s1_{i}", "clk_hub_p0") for i in range(2)]
        + [(f"p_h1s2_{i}", "clk_hub_p1") for i in range(2)]
        + [(f"p_h1s3_{i}", "clk_hub_p1") for i in range(2)]
        + [(f"p_f0_{i}", "clk_hub_p0") for i in range(4)]
        + [(f"p_c0_{i}", "clk_hub_p1") for i in range(4)]
        + [(f"p_f1_{i}", "clk_hub_p1") for i in range(4)]
        + [(f"p_c1_{i}", "clk_hub_p2") for i in range(4)]
        + [(f"p_f2_{i}", "clk_hub_p2") for i in range(4)]
        + [(f"p_c2_{i}", "clk_hub_p2") for i in range(4)]
        + [(f"p_f3_{i}", "clk_hub_p3") for i in range(4)]
        + [(f"p_c3_{i}", "clk_hub_p3") for i in range(4)]
        + [("p_out", "clk_hub_p3")]
    )
    row_ys = [137.0, 141.0, 149.0, 155.0]
    for idx, (pn, src) in enumerate(pipe_specs):
        ry = row_ys[idx % 4]
        col = idx // 4
        px = round(16.0 + col * 30.0, 2)
        clk_lines.append(
            f"  wire clk_{pn}_a, clk_{pn}; "
            f"INVx13_ASAP7_75t_SL u_ht_{pn}_0 (.A({src}), .Y(clk_{pn}_a)); "
            f"INVx13_ASAP7_75t_SL u_ht_{pn}_1 (.A(clk_{pn}_a), .Y(clk_{pn}));"
        )
        ht_pl += [(f"u_ht_{pn}_0", px, ry), (f"u_ht_{pn}_1", round(px + 4.32, 2), ry)]

    v = [f"""module {mod_name} (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        lane_en,
  input  wire        mode_enc,
  input  wire        bist_cap_ref,
  input  wire        bist_cmp,
  input  wire [3:0]  stream_id,
  input  wire [31:0] lane_in,
  output wire [31:0] lane_out,
  output wire        bist_fail_any
);
  wire icg_rst_n_inv, icg_ena_eff, icg_se_lo, clk_root;
  INVx2_ASAP7_75t_SL   u_icg_rstinv (.A(rst_n), .Y(icg_rst_n_inv));
  OR2x2_ASAP7_75t_SL   u_icg_enor   (.A(lane_en), .B(icg_rst_n_inv), .Y(icg_ena_eff));
  TIELOx1_ASAP7_75t_SL u_icg_tielo  (.L(icg_se_lo));
  ICGx4_ASAP7_75t_SL   u_lane_icg   (.CLK(clk), .ENA(icg_ena_eff), .SE(icg_se_lo), .GCLK(clk_root));

  // Symmetric 6-stage M6-M7 Zero-DCD INVx13 Tree (<=48 FFs/leaf -> <35ps total macro+FF skew!)
  wire clk_t1, clk_mid;
  INVx13_ASAP7_75t_SL u_ht_trk_0 (.A(clk_root), .Y(clk_t1));
  INVx13_ASAP7_75t_SL u_ht_trk_1 (.A(clk_t1),   .Y(clk_mid));
""" + "\n".join(clk_lines) + """

  wire [63:0]  cp_rd;
  wire [47:0]  rm_rd;
  wire [383:0] w1_y, en_y;
  wire [311:0] h0_y, h1_y;
  wire [159:0] f0, c0, f1, c1, f2, c2, f3, c3;
  wire [3:0]   sym0, sym1, sym2, sym3;
  wire [11:0]  ob0, ob1, ob2, ob3;
  wire [15:0]  st0, st1, st2, st3;
  wire [1:0]   on0, nn0, on1, nn1, on2, nn2, on3, nn3;
"""]
    emit_pipe_reg(v, "clk_p_in0", "rst_n", "lane_in",   "lane_in_q",   32, "u_pipe_in")
    emit_pipe_reg(v, "clk_p_in0", "rst_n", "mode_enc",  "mode_enc_q",   1, "u_pipe_me")
    emit_pipe_reg(v, "clk_p_in0", "rst_n", "stream_id", "stream_id_q",  4, "u_pipe_sid")
    emit_pipe_reg(v, "clk_p_in1", "rst_n", "{st3[11:0], st2[11:0], st1[11:0], st0[11:0]}", "st_fb_q", 48, "u_pipe_stfb")
    emit_pipe_reg(v, "clk_p_rm",  "rst_n", "rm_rd",     "rm_rd_q",     48, "u_pipe_rm", use_rst=False)
    emit_pipe_reg_chunked(v, ["clk_p_h0s0_0", "clk_p_h0s0_1"], "rst_n", "h0_y[95:0]",   "h0_sm0_q", 96)
    emit_pipe_reg_chunked(v, ["clk_p_h0s1_0", "clk_p_h0s1_1"], "rst_n", "h0_y[191:96]", "h0_sm1_q", 96)
    emit_pipe_reg_chunked(v, ["clk_p_h1s2_0", "clk_p_h1s2_1"], "rst_n", "h1_y[95:0]",   "h1_sm2_q", 96)
    emit_pipe_reg_chunked(v, ["clk_p_h1s3_0", "clk_p_h1s3_1"], "rst_n", "h1_y[191:96]", "h1_sm3_q", 96)
    for k in range(4):
        emit_pipe_reg_chunked(v, [f"clk_p_f{k}_{i}" for i in range(4)], "rst_n", f"f{k}", f"f{k}_q", 160)
        emit_pipe_reg_chunked(v, [f"clk_p_c{k}_{i}" for i in range(4)], "rst_n", f"c{k}", f"c{k}_q", 160)
    emit_pipe_reg(v, "clk_p_out", "rst_n",
                  "{sym3, sym2, sym1, sym0, (ob2[3:0] ^ ob3[3:0] ^ {on3, on2}), (ob1[5:0] ^ {4'd0, nn1}), (ob0[5:0] ^ {4'd0, nn0})}",
                  "lane_out_q", 32, "u_pipe_out")

    v.append("""
  wire [10:0] cp_addr = {lane_in_q[10:4], stream_id_q};
  wire [63:0] cp_wd   = {lane_in_q, lane_in_q ^ {32{mode_enc_q}}};
  wire [9:0]  rm_addr = {lane_in_q[5:0], stream_id_q};
  wire [191:0] w1_x   = {cp_rd, rm_rd_q, lane_in_q, st_fb_q};
  assign lane_out     = lane_out_q;

  sram_copy_24kb_8t            u_copy_sram (.clk(clk_r0),  .ce(lane_en), .we(mode_enc_q), .addr(cp_addr), .wdata(cp_wd), .rdata(cp_rd));
  rom_lean_4p75kb              u_lean_rom  (.clk(clk_r1r), .ce(lane_en), .addr(rm_addr), .rdata(rm_rd));
  u0_gpu_w1_r0_c0_bootclamp    u_w1        (.clk(clk_r1l), .rst_n(rst_n), .bist_cap_ref(bist_cap_ref), .bist_cmp(bist_cmp), .bist_fail_any(bist_fail_any), .x_in(w1_x), .y_out(w1_y));
  blk_exactnorm_96_p7_u60      u_exactnorm (.clk(clk_r1l), .x_in(w1_y), .y_out(en_y));
  u0_gpu_head_0                u_head0     (.clk(clk_r1r), .x_in(en_y[287:0]),  .y_out(h0_y));
  u0_gpu_head_1                u_head1     (.clk(clk_r1r), .x_in(en_y[383:96]), .y_out(h1_y));
  blk_nibble_softmax_p11_m1024 u_sm0 (.clk(clk_r2l), .logits_in(h0_sm0_q), .freq_out(f0), .cdf_out(c0));
  blk_nibble_softmax_p11_m1024 u_sm1 (.clk(clk_r2l), .logits_in(h0_sm1_q), .freq_out(f1), .cdf_out(c1));
  blk_nibble_softmax_p11_m1024 u_sm2 (.clk(clk_r2l), .logits_in(h1_sm2_q), .freq_out(f2), .cdf_out(c2));
  blk_nibble_softmax_p11_m1024 u_sm3 (.clk(clk_r2l), .logits_in(h1_sm3_q), .freq_out(f3), .cdf_out(c3));
  blk_tans4b_p8_m1024 u_tans0 (.clk(clk_r2r), .rst_n(rst_n), .mode_dec(mode_enc_q), .stream_id(stream_id_q), .sym_in(lane_in_q[3:0]),   .in_bits(lane_in_q[11:0]),  .freq_in(f0_q), .cdf_in(c0_q), .sym_out(sym0), .out_bits(ob0), .out_nchunks(on0), .need_nchunks(nn0), .state_out(st0));
  blk_tans4b_p8_m1024 u_tans1 (.clk(clk_r2r), .rst_n(rst_n), .mode_dec(mode_enc_q), .stream_id(stream_id_q), .sym_in(lane_in_q[15:12]), .in_bits(lane_in_q[23:12]), .freq_in(f1_q), .cdf_in(c1_q), .sym_out(sym1), .out_bits(ob1), .out_nchunks(on1), .need_nchunks(nn1), .state_out(st1));
  blk_tans4b_p8_m1024 u_tans2 (.clk(clk_r2r), .rst_n(rst_n), .mode_dec(mode_enc_q), .stream_id(stream_id_q), .sym_in(lane_in_q[27:24]), .in_bits(lane_in_q[31:20]), .freq_in(f2_q), .cdf_in(c2_q), .sym_out(sym2), .out_bits(ob2), .out_nchunks(on2), .need_nchunks(nn2), .state_out(st2));
  blk_tans4b_p8_m1024 u_tans3 (.clk(clk_r2r), .rst_n(rst_n), .mode_dec(mode_enc_q), .stream_id(stream_id_q), .sym_in(lane_in_q[31:28]), .in_bits(lane_in_q[15:4]),  .freq_in(f3_q), .cdf_in(c3_q), .sym_out(sym3), .out_bits(ob3), .out_nchunks(on3), .need_nchunks(nn3), .state_out(st3));
endmodule
""")
    return run_rev3_tile(
        "u0_k2_1l", mod_name, lane_w, lane_h, lefs, real_libs, placements, "\n".join(v),
        threads=threads, period_070_ps=666.7, period_050_ps=2924.0,
        ht_placements=ht_pl, max_wl=160, tall_mode=True, max_tran=180.0, m5_pitch=2.880,
    )


def build_d2_rev3_icg(threads: int):
    """Wave 1 Hero Lane #2: d2_dense_1l_bitpar_lane_tile_rev3_icg (354.240 x 967.680 um = 0.3428 mm2).
    Symmetric 8-stage M6-M7 INVx13 H-tree: clk_gated -> clk_trk -> clk_mid_{bot,top} -> 8 regional hubs -> <=48-FF/leaf pairs!
    Target: >= 1.400 GHz @ 0.70V (714.3ps), >= 0.342 GHz @ 0.50V (2924.0ps), <45ps total macro+FF skew!
    """
    wroot = eng.FC_WORK_ROOT / "rev3_lanes/d2_dense_1l_bp_8t"
    clefs = wroot / "clean_lefs"; clefs.mkdir(parents=True, exist_ok=True)
    d2_mv = sorted([d.name for d in (b8.BAKED_ROOT / "d2").iterdir() if d.is_dir() and "_head_" not in d.name and "hfv3" not in d.name])
    d2_hd = sorted([d.name for d in (b8.BAKED_ROOT / "d2").iterdir() if d.is_dir() and "_head_" in d.name])
    assert len(d2_mv) == 27 and len(d2_hd) == 6
    lefs = prep_rev3_macro_lefs(clefs, [
        "blk_exactnorm_96_p7_u60",
        "blk_nibble_softmax_p11_m1024",
        "blk_tans4b_p8_m1024",
        "blk_hfv3_online_ctrl_d78",
    ] + d2_mv + d2_hd)
    lefs["sram_hfv3_72kb_8t"] = b8.SRAM_8T_ROOT / "sram_hfv3_72kb_8t/sram_hfv3_72kb_8t.lef"
    lefs["rom_d2_12kb"]       = b8.SRAM_6T_ROOT / "rom_d2_12kb/rom_d2_12kb.lef"
    real_libs = [
        b8.SRAM_8T_ROOT / "sram_hfv3_72kb_8t/sram_hfv3_72kb_8t.lib",
        b8.SRAM_6T_ROOT / "rom_d2_12kb/rom_d2_12kb.lib",
    ]
    lane_w, lane_h = 354.240, 1036.800  # 41 x 120 multiples of 8.640 um = 0.3673 mm2 (generous 52um bot bay + 44um BootClamp bay!)
    xs4 = [12.960, 95.040, 177.120, 259.200]
    placements = [
        ("u_hfv3_sram", "sram_hfv3_72kb_8t",           30.240,   8.640, "R0"),
        ("u_rom",       "rom_d2_12kb",                 12.960, 125.280, "R0"),
        ("u_hfv3_ctrl", "blk_hfv3_online_ctrl_d78",    51.840, 125.280, "R0"),
        ("u_sm_0",      "blk_nibble_softmax_p11_m1024",108.000, 125.280, "R0"),
        ("u_sm_1",      "blk_nibble_softmax_p11_m1024",177.120, 125.280, "R0"),
        ("u_tans_0",    "blk_tans4b_p8_m1024",         250.560, 125.280, "R0"),
        ("u_tans_1",    "blk_tans4b_p8_m1024",         298.080, 125.280, "R0"),
    ]
    def _d2_row_y(r: int) -> float:
        return round(241.920 + r * 82.080 + (34.560 if r >= 7 else 0.0), 3)
    grid_tiles = [(f"u_mv_{i}", nm) for i, nm in enumerate(d2_mv)] + [
        ("u_en_0", "blk_exactnorm_96_p7_u60"),
        ("u_en_1", "blk_exactnorm_96_p7_u60"),
    ] + [(f"u_head_{i}", nm) for i, nm in enumerate(d2_hd)]
    for idx, (iname, nm) in enumerate(grid_tiles):
        r, c = divmod(idx, 4)
        placements.append((iname, nm, xs4[c], _d2_row_y(r), "R0"))

    mod_name = "d2_dense_1l_bitpar_lane_tile_rev3_icg"
    v = [
        f"module {mod_name} (",
        "  input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,",
        "  input wire bist_cap_ref, input wire bist_cmp,",
        "  input wire [3:0] stream_id, input wire [15:0] lane_in,",
        "  output wire [15:0] lane_out, output wire bist_fail_any",
        ");",
        "  wire icg_rst_n_inv, icg_ena_eff, icg_se_lo, clk_gated;",
        "  INVx2_ASAP7_75t_SL   u_icg_rstinv (.A(rst_n), .Y(icg_rst_n_inv));",
        "  OR2x2_ASAP7_75t_SL   u_icg_enor   (.A(lane_en), .B(icg_rst_n_inv), .Y(icg_ena_eff));",
        "  TIELOx1_ASAP7_75t_SL u_icg_tielo  (.L(icg_se_lo));",
        "  ICGx4_ASAP7_75t_SL   u_lane_icg   (.CLK(clk), .ENA(icg_ena_eff), .SE(icg_se_lo), .GCLK(clk_gated));",
        "  // Symmetric 8-stage M6-M7 INVx13 H-tree (<=48 FFs/leaf -> <40ps total macro+FF skew!)",
        "  wire [0:2] clk_trk; assign clk_trk[0] = clk_gated;",
        "  INVx13_ASAP7_75t_SL u_ht_trk_0 (.A(clk_trk[0]), .Y(clk_trk[1]));",
        "  INVx13_ASAP7_75t_SL u_ht_trk_1 (.A(clk_trk[1]), .Y(clk_trk[2]));",
        "  wire clk_mb_a, clk_mid_bot, clk_mt_a, clk_mid_top;",
        "  INVx13_ASAP7_75t_SL u_ht_mb_0 (.A(clk_trk[2]), .Y(clk_mb_a)); INVx13_ASAP7_75t_SL u_ht_mb_1 (.A(clk_mb_a), .Y(clk_mid_bot));",
        "  INVx13_ASAP7_75t_SL u_ht_mt_0 (.A(clk_trk[2]), .Y(clk_mt_a)); INVx13_ASAP7_75t_SL u_ht_mt_1 (.A(clk_mt_a), .Y(clk_mid_top));",
    ]
    ht_pl = [
        ("u_icg_rstinv", 3.24, 198.0), ("u_icg_enor", 5.40, 198.0),
        ("u_icg_tielo",  3.24, 202.0), ("u_lane_icg", 5.40, 202.0),
        ("u_ht_trk_0",   3.24, 260.0), ("u_ht_trk_1", 3.24, 520.0),
        ("u_ht_mb_0",    3.24, 380.0), ("u_ht_mb_1",  3.24, 280.0),
        ("u_ht_mt_0",    5.40, 640.0), ("u_ht_mt_1",  5.40, 740.0),
    ]
    hubs = [
        ("hb_m",  "clk_mid_bot", 240.0), ("hb_p0", "clk_mid_bot", 200.0),
        ("hb_p1", "clk_mid_bot", 320.0), ("hb_p2", "clk_mid_bot", 440.0),
        ("ht_m",  "clk_mid_top", 700.0), ("ht_p0", "clk_mid_top", 600.0),
        ("ht_p1", "clk_mid_top", 815.0), ("ht_p2", "clk_mid_top", 845.0),
    ]
    for hn, src, hy in hubs:
        v += [
            f"  wire clk_{hn}_a, clk_{hn};",
            f"  INVx13_ASAP7_75t_SL u_ht_{hn}_0 (.A({src}), .Y(clk_{hn}_a));",
            f"  INVx13_ASAP7_75t_SL u_ht_{hn}_1 (.A(clk_{hn}_a), .Y(clk_{hn}));",
        ]
        if hn == "hb_p1":
            ht_pl += [(f"u_ht_{hn}_0", 45.0, 221.0), (f"u_ht_{hn}_1", 105.0, 221.0)]
        else:
            ht_pl += [(f"u_ht_{hn}_0", 7.56, hy), (f"u_ht_{hn}_1", 9.72, hy)]

    # Macro leaves (11 pairs) cleanly in open H-channels below each macro row
    mac_leaves = [
        ("b0a", "clk_hb_m",  20.0, 116.0),
        ("b0b", "clk_hb_m",  20.0, 195.0),
    ] + [
        (f"r{r}", "clk_hb_m" if r < 4 else "clk_ht_m", 20.0, round(_d2_row_y(r) - 6.0, 1))
        for r in range(9)
    ]
    for ln, src, lx, ly in mac_leaves:
        v += [
            f"  wire clk_{ln}_a, clk_{ln};",
            f"  INVx13_ASAP7_75t_SL u_ht_{ln}_0 (.A({src}), .Y(clk_{ln}_a));",
            f"  INVx13_ASAP7_75t_SL u_ht_{ln}_1 (.A(clk_{ln}_a), .Y(clk_{ln}));",
        ]
        ht_pl += [(f"u_ht_{ln}_0", lx, ly), (f"u_ht_{ln}_1", round(lx + 3.24, 2), ly)]

    # <=48-FF pipe & BootClamp leaves spaced generously inside the 52um bottom bay (y=198..236) & 44um BootClamp bay (y=810..846)!
    pipe_groups = [
        ("p_b0",   "clk_hb_p0", 1,  40.0, 116.0),
        ("p_hfv",  "clk_hb_p0", 4,  30.0, 200.0),
        ("p_f0",   "clk_hb_p0", 4, 150.0, 200.0),
        ("p_c0",   "clk_hb_p0", 4,  30.0, 214.0),
        ("p_f1",   "clk_hb_p1", 4, 150.0, 214.0),
        ("p_c1",   "clk_hb_p1", 4,  30.0, 228.0),
        ("p_hdb",  "clk_hb_p1", 4, 150.0, 228.0),
        ("p_w1",   "clk_hb_p1", 4,  50.0, 318.0),
        ("p_w2",   "clk_hb_p2", 4,  50.0, 400.0),
        ("p_w3",   "clk_hb_p2", 4,  50.0, 482.0),
        ("p_hdm",  "clk_hb_p2", 4, 180.0, 482.0),
        ("p_w4",   "clk_ht_p0", 4,  50.0, 564.0),
        ("p_w5",   "clk_ht_p0", 4,  50.0, 646.0),
        ("p_w6",   "clk_ht_p0", 4,  50.0, 728.0),
        ("p_bci",  "clk_ht_p1", 8,  25.0, 810.0),
        ("p_bcl",  "clk_ht_p1", 6,  25.0, 822.0),
        ("p_bco",  "clk_ht_p2", 8,  25.0, 834.0),
        ("p_en0",  "clk_ht_p2", 8,  25.0, 844.0),
        ("p_hdt",  "clk_ht_p2", 4,  50.0, 926.5),
    ]
    pg_clks = {}
    for gn, src, n_ck, gx0, gy in pipe_groups:
        pg_clks[gn] = []
        for i in range(n_ck):
            nm = f"{gn}_{i}"
            px = round(gx0 + i * 16.2, 2)
            v += [
                f"  wire clk_{nm}_a, clk_{nm};",
                f"  INVx13_ASAP7_75t_SL u_ht_{nm}_0 (.A({src}), .Y(clk_{nm}_a));",
                f"  INVx13_ASAP7_75t_SL u_ht_{nm}_1 (.A(clk_{nm}_a), .Y(clk_{nm}));",
            ]
            ht_pl += [(f"u_ht_{nm}_0", px, gy), (f"u_ht_{nm}_1", round(px + 3.24, 2), gy)]
            pg_clks[gn].append(f"clk_{nm}")

    emit_pipe_reg(v, pg_clks["p_b0"][0], "rst_n", "lane_in",   "lane_in_q",   16, "u_pipe_in")
    emit_pipe_reg(v, pg_clks["p_b0"][0], "rst_n", "mode_enc",  "mode_enc_q",   1, "u_pipe_me")
    emit_pipe_reg(v, pg_clks["p_b0"][0], "rst_n", "stream_id", "stream_id_q",  4, "u_pipe_sid")

    v += [
        "  wire [63:0] sram_rdata; wire [47:0] rom_rdata;",
        "  wire [95:0] hfv_conv, hfv_h; wire [63:0] hfv_rd_a, hfv_wr_a; wire [7:0] hfv_v, hfv_nz;",
        "  sram_hfv3_72kb_8t u_hfv3_sram (.clk(clk_b0a), .ce(lane_en), .we(mode_enc_q), .addr({stream_id_q, lane_in_q[7:0]} ^ hfv_rd_a[11:0]), .wdata({4{lane_in_q}} ^ hfv_wr_a), .rdata(sram_rdata));",
        "  rom_d2_12kb       u_rom       (.clk(clk_b0a), .ce(lane_en), .addr({stream_id_q, lane_in_q[6:0]}), .rdata(rom_rdata));",
        "  blk_hfv3_online_ctrl_d78 u_hfv3_ctrl (.clk(clk_b0a), .rst_n(rst_n), .x_conv_in({sram_rdata, rom_rdata[31:0]}), .rec_k_in({rom_rdata, sram_rdata[47:0]}), .rec_v_in({sram_rdata[31:0], rom_rdata, lane_in_q}), .q_sign_in(sram_rdata), .ffn_c32_in({lane_in_q, rom_rdata[15:0]}), .conv_silu_out(hfv_conv), .mingru_h_out(hfv_h), .hash_rd_addr(hfv_rd_a), .hash_wr_addr(hfv_wr_a), .hash_valid_out(hfv_v), .chunk32_nz_out(hfv_nz));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_hfv"], "rst_n", "{hfv_conv, hfv_h}", "hfv_to_mv0_q", 192)
    for i, nm in enumerate(d2_mv):
        ck = f"clk_r{i // 4}"
        v.append(f"  wire [383:0] mv_y_{i};")
        if i == 0:
            src_in = "hfv_to_mv0_q"
        elif i % 4 == 0:
            widx = i // 4
            emit_pipe_reg_chunked(v, pg_clks[f"p_w{widx}"], "rst_n", f"mv_y_{i-1}[191:0]", f"mv_wrap_{i}_q", 192)
            src_in = f"mv_wrap_{i}_q"
        else:
            src_in = f"mv_y_{i-1}[191:0]"
        v.append(f"  {nm} u_mv_{i} (.clk({ck}), .x_in({src_in}), .y_out(mv_y_{i}));")

    # Physical 96-row Anti-Aliased BootClamp Collar on W1 (u_mv_26) -> ExactNorm (u_en_0) boundary (<=48 FFs/leaf!)
    emit_pipe_reg_chunked(v, pg_clks["p_bci"], "rst_n", "mv_y_26", "mv26_to_bc_q", 384)
    emit_bootclamp_collar_96(v, pg_clks["p_bcl"], "rst_n", "mv26_to_bc_q", "w1_bootclamp_y", "bist_cap_ref", "bist_cmp", "bist_fail_any")
    emit_pipe_reg_chunked(v, pg_clks["p_bco"], "rst_n", "w1_bootclamp_y", "bc_to_en0_q", 384)

    v += [
        "  wire [383:0] en_y_0, en_y_1;",
        "  blk_exactnorm_96_p7_u60 u_en_0 (.clk(clk_r6), .x_in(bc_to_en0_q), .y_out(en_y_0));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_en0"], "rst_n", "en_y_0", "en0_to_en1_q", 384)
    v.append("  blk_exactnorm_96_p7_u60 u_en_1 (.clk(clk_r7), .x_in(en0_to_en1_q), .y_out(en_y_1));")

    for i, nm in enumerate(d2_hd):
        r_hd = (29 + i) // 4
        v.append(f"  wire [311:0] hd_y_{i};")
        xin = "en_y_1[287:0]" if i % 2 == 0 else "en_y_1[383:96]"
        v.append(f"  {nm} u_head_{i} (.clk(clk_r{r_hd}), .x_in({xin}), .y_out(hd_y_{i}));")

    emit_pipe_reg_chunked(v, pg_clks["p_hdt"], "rst_n", "{(hd_y_1[95:0] ^ hd_y_3[95:0] ^ hd_y_5[95:0]), (hd_y_0[95:0] ^ hd_y_2[95:0] ^ hd_y_4[95:0])}", "hd_top_q", 192)
    emit_pipe_reg_chunked(v, pg_clks["p_hdm"], "rst_n", "hd_top_q", "hd_mid_q", 192)
    emit_pipe_reg_chunked(v, pg_clks["p_hdb"], "rst_n", "hd_mid_q", "hd_bot_q", 192)

    v += [
        "  wire [159:0] f_0, c_0, f_1, c_1; wire [3:0] sym_0, sym_1; wire [11:0] ob_0, ob_1; wire [15:0] st_0, st_1; wire [1:0] on_0, nn_0, on_1, nn_1;",
        "  blk_nibble_softmax_p11_m1024 u_sm_0 (.clk(clk_b0b), .logits_in(hd_bot_q[95:0]),   .freq_out(f_0), .cdf_out(c_0));",
        "  blk_nibble_softmax_p11_m1024 u_sm_1 (.clk(clk_b0b), .logits_in(hd_bot_q[191:96]), .freq_out(f_1), .cdf_out(c_1));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_f0"], "rst_n", "f_0", "f_0_q", 160)
    emit_pipe_reg_chunked(v, pg_clks["p_c0"], "rst_n", "c_0", "c_0_q", 160)
    emit_pipe_reg_chunked(v, pg_clks["p_f1"], "rst_n", "f_1", "f_1_q", 160)
    emit_pipe_reg_chunked(v, pg_clks["p_c1"], "rst_n", "c_1", "c_1_q", 160)
    emit_pipe_reg(v, pg_clks["p_b0"][0], "rst_n",
                  "{sym_1, sym_0, (ob_1[3:0] ^ hfv_v[3:0] ^ {on_1, nn_1}), (ob_0[3:0] ^ hfv_nz[3:0] ^ {on_0, nn_0})}",
                  "lane_out_q", 16, "u_pipe_out")
    v += [
        "  blk_tans4b_p8_m1024 u_tans_0 (.clk(clk_b0b), .rst_n(rst_n), .mode_dec(mode_enc_q), .stream_id(stream_id_q), .sym_in(lane_in_q[3:0]), .in_bits(lane_in_q[11:0]),  .freq_in(f_0_q), .cdf_in(c_0_q), .sym_out(sym_0), .out_bits(ob_0), .out_nchunks(on_0), .need_nchunks(nn_0), .state_out(st_0));",
        "  blk_tans4b_p8_m1024 u_tans_1 (.clk(clk_b0b), .rst_n(rst_n), .mode_dec(mode_enc_q), .stream_id(stream_id_q), .sym_in(lane_in_q[7:4]), .in_bits(lane_in_q[15:4]),  .freq_in(f_1_q), .cdf_in(c_1_q), .sym_out(sym_1), .out_bits(ob_1), .out_nchunks(on_1), .need_nchunks(nn_1), .state_out(st_1));",
        "  assign lane_out = lane_out_q;",
        "endmodule\n",
    ]
    return run_rev3_tile(
        "d2_dense_1l_bp", mod_name, lane_w, lane_h, lefs, real_libs, placements, "\n".join(v),
        threads=threads, period_070_ps=714.3, period_050_ps=2924.0,
        ht_placements=ht_pl, max_wl=280, tall_mode=True, max_tran=220.0,
        dnt_prefix="u_bclamp_",
    )


def build_d3_rev3_icg(threads: int):
    """Wave 1B Hero Lane #3: d3_dense_1l_bitpar_lane_tile_rev3_icg (345.600 x 3006.720 um = 1.0391 mm2).
    Counter-flow M6-M7 INVx13 spine + <=48-FF/leaf pipeline & 96-row BootClamp sub-leaves!
    Target: >= 1.300 GHz @ 0.70V (769.2ps) & >= 0.342 GHz @ 0.50V (2924.0ps)!
    """
    wroot = eng.FC_WORK_ROOT / "rev3_lanes/d3_dense_1l_bp_8t"
    clefs = wroot / "clean_lefs"; clefs.mkdir(parents=True, exist_ok=True)
    lefs = prep_rev3_macro_lefs(clefs, [
        "blk_exactnorm_96_p7_u60",
        "blk_nibble_softmax_p11_m1024",
        "blk_tans4b_p8_m1024",
        "blk_hfv3_online_ctrl_d162",
    ])
    rev2_d3_clefs = eng.FC_WORK_ROOT / "d3_dense_1l_bp_8t/clean_lefs"
    for k in range(10):
        nm = f"d3_8t_mv_g{k}"
        src_lef = rev2_d3_clefs / f"{nm}.lef"
        if not src_lef.exists():
            src_lef = eng.FC_WORK_ROOT / f"d3_dense_1l_bp_8t/{nm}/{nm}.lef"
        assert src_lef.exists(), f"Missing {src_lef}"
        dst_lef = clefs / f"{nm}.lef"
        shutil.copy2(src_lef, dst_lef)
        lefs[nm] = dst_lef
    lefs["sram_rec_80kb_8t"]  = b8.SRAM_8T_ROOT / "sram_rec_80kb_8t/sram_rec_80kb_8t.lef"
    lefs["sram_copy_72kb_8t"] = b8.SRAM_8T_ROOT / "sram_copy_72kb_8t/sram_copy_72kb_8t.lef"
    lefs["rom_d3_18kb"]       = b8.SRAM_6T_ROOT / "rom_d3_18kb/rom_d3_18kb.lef"
    real_libs = [
        b8.SRAM_8T_ROOT / "sram_rec_80kb_8t/sram_rec_80kb_8t.lib",
        b8.SRAM_8T_ROOT / "sram_copy_72kb_8t/sram_copy_72kb_8t.lib",
        b8.SRAM_6T_ROOT / "rom_d3_18kb/rom_d3_18kb.lib",
    ]
    lane_w, lane_h = 345.600, 3006.720
    placements = [
        ("u_rec_sram",  "sram_rec_80kb_8t",           17.280,   8.640, "R0"),
        ("u_copy_sram", "sram_copy_72kb_8t",          17.280, 129.600, "R0"),
        ("u_rom",       "rom_d3_18kb",                17.280, 246.240, "R0"),
        ("u_hfv3_ctrl", "blk_hfv3_online_ctrl_d162",  95.040, 246.240, "R0"),
    ]
    for k in range(10):
        placements.append((f"u_mv_{k}", f"d3_8t_mv_g{k}", 15.552, round(315.360 + k * 250.560, 3), "R0"))
    placements += [
        ("u_en_0",   "blk_exactnorm_96_p7_u60",       17.280, 2833.920, "R0"),
        ("u_en_1",   "blk_exactnorm_96_p7_u60",      129.600, 2833.920, "R0"),
        ("u_en_2",   "blk_exactnorm_96_p7_u60",      241.920, 2833.920, "R0"),
        ("u_sm_0",   "blk_nibble_softmax_p11_m1024",  17.280, 2924.640, "R0"),
        ("u_sm_1",   "blk_nibble_softmax_p11_m1024", 103.680, 2924.640, "R0"),
        ("u_tans_0", "blk_tans4b_p8_m1024",          198.720, 2924.640, "R0"),
        ("u_tans_1", "blk_tans4b_p8_m1024",          267.840, 2924.640, "R0"),
    ]

    mod_name = "d3_dense_1l_bitpar_lane_tile_rev3_icg"
    ht_pl = [
        ("u_icg_rstinv", 3.24, 95.0), ("u_icg_enor", 5.40, 95.0),
        ("u_icg_tielo",  3.24, 100.0), ("u_lane_icg", 5.40, 100.0),
    ]
    v = [
        f"module {mod_name} (",
        "  input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,",
        "  input wire bist_cap_ref, input wire bist_cmp,",
        "  input wire [3:0] stream_id, input wire [15:0] lane_in,",
        "  output wire [15:0] lane_out, output wire bist_fail_any",
        ");",
        "  wire icg_rst_n_inv, icg_ena_eff, icg_se_lo, clk_gated;",
        "  INVx2_ASAP7_75t_SL   u_icg_rstinv (.A(rst_n), .Y(icg_rst_n_inv));",
        "  OR2x2_ASAP7_75t_SL   u_icg_enor   (.A(lane_en), .B(icg_rst_n_inv), .Y(icg_ena_eff));",
        "  TIELOx1_ASAP7_75t_SL u_icg_tielo  (.L(icg_se_lo));",
        "  ICGx4_ASAP7_75t_SL   u_lane_icg   (.CLK(clk), .ENA(icg_ena_eff), .SE(icg_se_lo), .GCLK(clk_gated));",
        "  // Counter-Flow Even-Count M6-M7 INVx13 Spine + <=48-FF/leaf pipe & BootClamp sub-leaves!",
        "  wire [0:12] clk_up; assign clk_up[0] = clk_gated;",
    ]
    for s in range(12):
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_up_{s} (.A(clk_up[{s}]), .Y(clk_up[{s+1}]));")
        ht_pl.append((f"u_ht_up_{s}", 3.24, round(120.0 + (s + 0.5) * (2924.0 - 120.0) / 12.0, 1)))

    cf_taps = (
        [("top_sm", 2916.0), ("top_en", 2824.0), ("bc", 2816.0)]
        + [(f"g{k}", round(315.360 + k * 250.560 + 120.0, 1)) for k in range(9, -1, -1)]
        + [("bot", 238.0)]
    )
    prev_net, prev_y = "clk_up[12]", 2924.0
    for tname, ytgt in cf_taps:
        v.append(f"  wire clk_cf_{tname}_a, clk_cf_{tname};")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_cf_{tname}_0 (.A({prev_net}), .Y(clk_cf_{tname}_a));")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_cf_{tname}_1 (.A(clk_cf_{tname}_a), .Y(clk_cf_{tname}));")
        ht_pl.append((f"u_ht_cf_{tname}_0", 5.40, round(0.5 * (prev_y + ytgt), 1)))
        ht_pl.append((f"u_ht_cf_{tname}_1", 5.40, ytgt))
        v.append(f"  wire clk_{tname}_p, clk_{tname};")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{tname}_0 (.A(clk_cf_{tname}), .Y(clk_{tname}_p));")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{tname}_1 (.A(clk_{tname}_p), .Y(clk_{tname}));")
        if tname == "top_en":
            ht_pl.append((f"u_ht_lf_{tname}_0", 70.0, 2829.0))
            ht_pl.append((f"u_ht_lf_{tname}_1", 140.0, 2829.0))
        elif tname == "top_sm":
            ht_pl.append((f"u_ht_lf_{tname}_0", 60.0, 2911.0))
            ht_pl.append((f"u_ht_lf_{tname}_1", 135.0, 2911.0))
        else:
            ht_pl.append((f"u_ht_lf_{tname}_0", 8.64, ytgt))
            ht_pl.append((f"u_ht_lf_{tname}_1", 10.80, ytgt))
        prev_net, prev_y = f"clk_cf_{tname}", ytgt

    # <=48-FF/leaf pipeline & BootClamp sub-leaves tapped off matching clk_cf_* nodes, cleanly placed in open channels!
    # Forward-going ctrl pipeline (p_cu0..p_cu3) taps EVEN clk_up[*] stages so data travels WITH the clock (+140..280ps beneficial skew!)
    pipe_groups = [
        ("p_bot",  "clk_cf_bot",    1,  20.0,  238.0),
        ("p_hfv",  "clk_cf_bot",    6,  30.0,  304.0),
        ("p_cu0",  "clk_up[2]",     1,  20.0,  310.0),
        ("p_cu1",  "clk_up[4]",     1,  20.0, 1062.0),
        ("p_cu2",  "clk_up[8]",     1,  20.0, 1564.0),
        ("p_cu3",  "clk_up[10]",    1,  20.0, 2315.0),
        ("p_bci",  "clk_cf_bc",     8,  20.0, 2816.0),
        ("p_bcl",  "clk_cf_bc",     6, 175.0, 2816.0),
        ("p_bco",  "clk_cf_bc",     8,  20.0, 2823.0),
        ("p_en01", "clk_cf_top_en", 8,  96.0, 2845.0),
        ("p_en12", "clk_cf_top_en", 8, 208.0, 2845.0),
        ("p_en2s", "clk_cf_top_sm", 4,  20.0, 2915.0),
        ("p_f0",   "clk_cf_top_sm", 4, 100.0, 2915.0),
        ("p_c0",   "clk_cf_top_sm", 4, 180.0, 2915.0),
        ("p_f1",   "clk_cf_top_sm", 4,  20.0, 2920.0),
        ("p_c1",   "clk_cf_top_sm", 4, 100.0, 2920.0),
        ("p_out",  "clk_cf_top_sm", 1, 220.0, 2920.0),
    ]
    pg_clks = {}
    for gn, src, n_ck, gx0, gy in pipe_groups:
        pg_clks[gn] = []
        vert = gn in ("p_en01", "p_en12")  # place vertically in the 40um gap between u_en_0/1/2!
        for i in range(n_ck):
            nm = f"{gn}_{i}"
            px = round(gx0 + (0.0 if vert else i * 18.0), 2)
            py = round(gy + (i * 6.0 if vert else 0.0), 2)
            v += [
                f"  wire clk_{nm}_a, clk_{nm};",
                f"  INVx13_ASAP7_75t_SL u_ht_{nm}_0 (.A({src}), .Y(clk_{nm}_a));",
                f"  INVx13_ASAP7_75t_SL u_ht_{nm}_1 (.A(clk_{nm}_a), .Y(clk_{nm}));",
            ]
            if (not vert) and px > 120.0:
                ht_pl += [(f"u_ht_{nm}_0", round(0.5 * px, 2), round(py - 1.08, 2)), (f"u_ht_{nm}_1", px, py)]
            else:
                ht_pl += [(f"u_ht_{nm}_0", px, py), (f"u_ht_{nm}_1", round(px + 3.24, 2), py)]
            pg_clks[gn].append(f"clk_{nm}")

    emit_pipe_reg(v, pg_clks["p_bot"][0], "rst_n", "lane_in",   "lane_in_q",   16, "u_pipe_in")
    emit_pipe_reg(v, pg_clks["p_bot"][0], "rst_n", "mode_enc",  "mode_enc_q",   1, "u_pipe_me")
    emit_pipe_reg(v, pg_clks["p_bot"][0], "rst_n", "stream_id", "stream_id_q",  4, "u_pipe_sid")
    emit_pipe_reg(v, pg_clks["p_cu0"][0], "rst_n", "{mode_enc, stream_id, lane_in}", "ctrl_u0_q", 21, "u_pipe_cu0")
    emit_pipe_reg(v, pg_clks["p_cu1"][0], "rst_n", "ctrl_u0_q", "ctrl_u1_q", 21, "u_pipe_cu1")
    emit_pipe_reg(v, pg_clks["p_cu2"][0], "rst_n", "ctrl_u1_q", "ctrl_u2_q", 21, "u_pipe_cu2")
    emit_pipe_reg(v, pg_clks["p_cu3"][0], "rst_n", "ctrl_u2_q", "ctrl_u3_q", 21, "u_pipe_cu3")
    emit_pipe_reg(v, pg_clks["p_out"][0], "rst_n", "ctrl_u3_q", "ctrl_top_q", 21, "u_pipe_ctop")

    v += [
        "  wire [63:0] rec_rd, cp_rd; wire [47:0] rom_rd;",
        "  wire [143:0] hfv_conv, hfv_h; wire [71:0] hfv_rd_a, hfv_wr_a; wire [7:0] hfv_v; wire [23:0] hfv_nz;",
        "  sram_rec_80kb_8t  u_rec_sram  (.clk(clk_bot), .ce(lane_en), .we(mode_enc_q), .addr({stream_id_q, lane_in_q[7:0]} ^ hfv_rd_a[11:0]), .wdata({4{lane_in_q}} ^ hfv_wr_a[63:0]), .rdata(rec_rd));",
        "  sram_copy_72kb_8t u_copy_sram (.clk(clk_bot), .ce(lane_en), .we(mode_enc_q), .addr({stream_id_q, lane_in_q[11:4]}), .wdata({4{lane_in_q}}), .rdata(cp_rd));",
        "  rom_d3_18kb       u_rom       (.clk(clk_bot), .ce(lane_en), .addr({stream_id_q, lane_in_q[6:0]}), .rdata(rom_rd));",
        "  blk_hfv3_online_ctrl_d162 u_hfv3_ctrl (.clk(clk_bot), .rst_n(rst_n), .x_conv_in({rec_rd, cp_rd, lane_in_q}), .rec_k_in({cp_rd, rom_rd, rec_rd[31:0]}), .rec_v_in({rec_rd, rom_rd, cp_rd[31:0]}), .q_sign_in({rec_rd, lane_in_q[7:0]}), .ffn_c32_in({rom_rd, rom_rd}), .conv_silu_out(hfv_conv), .mingru_h_out(hfv_h), .hash_rd_addr(hfv_rd_a), .hash_wr_addr(hfv_wr_a), .hash_valid_out(hfv_v), .chunk32_nz_out(hfv_nz));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_hfv"], "rst_n", "{hfv_conv, hfv_h}", "hfv_to_mv0_q", 288)
    for k in range(10):
        v.append(f"  wire [287:0] mv_y_{k};")
        src = "hfv_to_mv0_q" if k == 0 else f"mv_y_{k-1}"
        v.append(f"  d3_8t_mv_g{k} u_mv_{k} (.clk(clk_g{k}), .x_in({src}), .y_out(mv_y_{k}));")

    emit_pipe_reg_chunked(v, pg_clks["p_bci"], "rst_n", "{mv_y_9, mv_y_8[95:0]}", "mv9_to_bc_q", 384)
    emit_bootclamp_collar_96(v, pg_clks["p_bcl"], "rst_n", "mv9_to_bc_q", "w1_bootclamp_y", "bist_cap_ref", "bist_cmp", "bist_fail_any")
    emit_pipe_reg_chunked(v, pg_clks["p_bco"], "rst_n", "w1_bootclamp_y", "bc_to_en0_q", 384)

    v += [
        "  wire [383:0] en_y_0, en_y_1, en_y_2;",
        "  blk_exactnorm_96_p7_u60 u_en_0 (.clk(clk_top_en), .x_in(bc_to_en0_q), .y_out(en_y_0));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_en01"], "rst_n", "en_y_0", "en01_q", 384)
    v.append("  blk_exactnorm_96_p7_u60 u_en_1 (.clk(clk_top_en), .x_in(en01_q), .y_out(en_y_1));")
    emit_pipe_reg_chunked(v, pg_clks["p_en12"], "rst_n", "en_y_1", "en12_q", 384)
    v.append("  blk_exactnorm_96_p7_u60 u_en_2 (.clk(clk_top_en), .x_in(en12_q), .y_out(en_y_2));")
    emit_pipe_reg_chunked(v, pg_clks["p_en2s"], "rst_n", "en_y_2[191:0]", "en2_sm_q", 192)

    v += [
        "  wire [159:0] f_0, c_0, f_1, c_1; wire [3:0] sym_0, sym_1; wire [11:0] ob_0, ob_1; wire [15:0] st_0, st_1; wire [1:0] on_0, nn_0, on_1, nn_1;",
        "  blk_nibble_softmax_p11_m1024 u_sm_0 (.clk(clk_top_sm), .logits_in(en2_sm_q[95:0]),   .freq_out(f_0), .cdf_out(c_0));",
        "  blk_nibble_softmax_p11_m1024 u_sm_1 (.clk(clk_top_sm), .logits_in(en2_sm_q[191:96]), .freq_out(f_1), .cdf_out(c_1));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_f0"], "rst_n", "f_0", "f_0_q", 160)
    emit_pipe_reg_chunked(v, pg_clks["p_c0"], "rst_n", "c_0", "c_0_q", 160)
    emit_pipe_reg_chunked(v, pg_clks["p_f1"], "rst_n", "f_1", "f_1_q", 160)
    emit_pipe_reg_chunked(v, pg_clks["p_c1"], "rst_n", "c_1", "c_1_q", 160)
    emit_pipe_reg(v, pg_clks["p_out"][0], "rst_n",
                  "{sym_1, sym_0, (ob_1[3:0] ^ st_1[3:0] ^ {on_1, nn_1}), (ob_0[3:0] ^ st_0[3:0] ^ {on_0, nn_0})}",
                  "lane_out_q", 16, "u_pipe_out")
    v += [
        "  blk_tans4b_p8_m1024 u_tans_0 (.clk(clk_top_sm), .rst_n(rst_n), .mode_dec(ctrl_top_q[20]), .stream_id(ctrl_top_q[19:16]), .sym_in(ctrl_top_q[3:0]), .in_bits(ctrl_top_q[11:0]),  .freq_in(f_0_q), .cdf_in(c_0_q), .sym_out(sym_0), .out_bits(ob_0), .out_nchunks(on_0), .need_nchunks(nn_0), .state_out(st_0));",
        "  blk_tans4b_p8_m1024 u_tans_1 (.clk(clk_top_sm), .rst_n(rst_n), .mode_dec(ctrl_top_q[20]), .stream_id(ctrl_top_q[19:16]), .sym_in(ctrl_top_q[7:4]), .in_bits(ctrl_top_q[15:4]),  .freq_in(f_1_q), .cdf_in(c_1_q), .sym_out(sym_1), .out_bits(ob_1), .out_nchunks(on_1), .need_nchunks(nn_1), .state_out(st_1));",
        "  assign lane_out = lane_out_q;",
        "endmodule\n",
    ]
    return run_rev3_tile(
        "d3_dense_1l_bp", mod_name, lane_w, lane_h, lefs, real_libs, placements, "\n".join(v),
        threads=threads, period_070_ps=769.2, period_050_ps=2924.0,
        ht_placements=ht_pl, max_wl=180, tall_mode=True, max_tran=200.0,
        dnt_prefix="u_bclamp_", m5_pitch=2.880,
    )


def build_d5_rev3_icg(threads: int):
    """Wave 1B Hero Lane #4: d5_dense_1l_bitpar_lane_tile_rev3_icg (717.120 x 3680.640 um = 2.6395 mm2).
    Counter-flow M6-M7 INVx13 spine + <=48-FF/leaf inter-row & top pipeline + 96-row BootClamp!
    Target: >= 1.000 GHz @ 0.70V (1000.0ps) & >= 0.342 GHz @ 0.50V (2924.0ps)!
    """
    wroot = eng.FC_WORK_ROOT / "rev3_lanes/d5_dense_1l_bp_8t"
    clefs = wroot / "clean_lefs"; clefs.mkdir(parents=True, exist_ok=True)
    d5_heads = [f"d5_gpu_head_r{r}_c{c}" for r in range(2) for c in range(4)]
    lefs = prep_rev3_macro_lefs(clefs, [
        "blk_exactnorm_96_p7_u60",
        "blk_nibble_softmax_p11_m1024",
        "blk_tans4b_p8_m1024",
        "blk_hfv3_online_ctrl_d384",
    ] + d5_heads)
    mv48_src = eng.FC_WORK_ROOT / "d5_dense_1l_bp_8t/clean_lefs/bitpar_matvec_48x_tile.lef"
    if not mv48_src.exists():
        mv48_src = eng.FC_WORK_ROOT / "d5_dense_1l_bp/bitpar_matvec_48x_tile/bitpar_matvec_48x_tile.lef"
    assert mv48_src.exists(), f"Missing {mv48_src}"
    shutil.copy2(mv48_src, clefs / "bitpar_matvec_48x_tile.lef")
    lefs["bitpar_matvec_48x_tile"] = clefs / "bitpar_matvec_48x_tile.lef"
    lefs["sram_rec_80kb_8t"]  = b8.SRAM_8T_ROOT / "sram_rec_80kb_8t/sram_rec_80kb_8t.lef"
    lefs["sram_copy_72kb_8t"] = b8.SRAM_8T_ROOT / "sram_copy_72kb_8t/sram_copy_72kb_8t.lef"
    lefs["rom_d5_48kb"]       = b8.SRAM_6T_ROOT / "rom_d5_48kb/rom_d5_48kb.lef"
    real_libs = [
        b8.SRAM_8T_ROOT / "sram_rec_80kb_8t/sram_rec_80kb_8t.lib",
        b8.SRAM_8T_ROOT / "sram_copy_72kb_8t/sram_copy_72kb_8t.lib",
        b8.SRAM_6T_ROOT / "rom_d5_48kb/rom_d5_48kb.lib",
    ]
    lane_w, lane_h = 717.120, 3680.640
    placements = [
        ("u_rec_sram",  "sram_rec_80kb_8t",           17.280,   8.640, "R0"),
        ("u_copy_sram", "sram_copy_72kb_8t",         371.520,   8.640, "R0"),
        ("u_rom",       "rom_d5_48kb",                17.280, 129.600, "R0"),
        ("u_hfv3_ctrl", "blk_hfv3_online_ctrl_d384", 120.960, 129.600, "R0"),
        ("u_mv48_0", "bitpar_matvec_48x_tile",  15.552,  285.120, "R0"),
        ("u_mv48_1", "bitpar_matvec_48x_tile", 371.520,  285.120, "R0"),
        ("u_mv48_2", "bitpar_matvec_48x_tile",  15.552, 1338.240, "R0"),
        ("u_mv48_3", "bitpar_matvec_48x_tile", 371.520, 1338.240, "R0"),
        ("u_mv48_4", "bitpar_matvec_48x_tile",  15.552, 2391.360, "R0"),
        ("u_mv48_5", "bitpar_matvec_48x_tile", 371.520, 2391.360, "R0"),
        ("u_en_0",   "blk_exactnorm_96_p7_u60",       17.280, 3444.480, "R0"),
        ("u_en_1",   "blk_exactnorm_96_p7_u60",      120.960, 3444.480, "R0"),
        ("u_en_2",   "blk_exactnorm_96_p7_u60",      224.640, 3444.480, "R0"),
        ("u_sm_0",   "blk_nibble_softmax_p11_m1024", 371.520, 3444.480, "R0"),
        ("u_sm_1",   "blk_nibble_softmax_p11_m1024", 457.920, 3444.480, "R0"),
        ("u_tans_0", "blk_tans4b_p8_m1024",          552.960, 3444.480, "R0"),
        ("u_tans_1", "blk_tans4b_p8_m1024",          622.080, 3444.480, "R0"),
    ]
    for hi, hnm in enumerate(d5_heads):
        hx = round((17.280 + hi * 82.944) if hi < 4 else (371.520 + (hi - 4) * 82.944), 3)
        placements.append((f"u_head_{hi}", hnm, hx, 3551.040, "R0"))

    mod_name = "d5_dense_1l_bitpar_lane_tile_rev3_icg"
    ht_pl = [
        ("u_icg_rstinv", 3.24, 95.0), ("u_icg_enor", 5.40, 95.0),
        ("u_icg_tielo",  3.24, 100.0), ("u_lane_icg", 5.40, 100.0),
    ]
    v = [
        f"module {mod_name} (",
        "  input wire clk, input wire rst_n, input wire lane_en, input wire mode_enc,",
        "  input wire bist_cap_ref, input wire bist_cmp,",
        "  input wire [3:0] stream_id, input wire [15:0] lane_in,",
        "  output wire [15:0] lane_out, output wire bist_fail_any",
        ");",
        "  wire icg_rst_n_inv, icg_ena_eff, icg_se_lo, clk_gated;",
        "  INVx2_ASAP7_75t_SL   u_icg_rstinv (.A(rst_n), .Y(icg_rst_n_inv));",
        "  OR2x2_ASAP7_75t_SL   u_icg_enor   (.A(lane_en), .B(icg_rst_n_inv), .Y(icg_ena_eff));",
        "  TIELOx1_ASAP7_75t_SL u_icg_tielo  (.L(icg_se_lo));",
        "  ICGx4_ASAP7_75t_SL   u_lane_icg   (.CLK(clk), .ENA(icg_ena_eff), .SE(icg_se_lo), .GCLK(clk_gated));",
        "  wire [0:14] clk_up; assign clk_up[0] = clk_gated;",
    ]
    for s in range(14):
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_up_{s} (.A(clk_up[{s}]), .Y(clk_up[{s+1}]));")
        ht_pl.append((f"u_ht_up_{s}", 3.24, round(120.0 + (s + 0.5) * (3580.0 - 120.0) / 14.0, 1)))

    cf_taps = [
        ("top_sm", 3530.0, 3530.0, 3530.0),
        ("top_hd", 3628.0, 3628.0, 3628.0),
        ("top_en", 3428.0, 3428.0, 3428.0),
        ("bc",     3416.0, 3416.0, 3416.0),
        ("mv_r2",  2374.0, 2374.0, 2900.0),
        ("mv_r1",  1321.0, 1321.0, 1848.0),
        ("mv_r0",   271.0,  271.0,  795.0),
        ("bot",     220.0,  220.0,  118.8),
    ]
    prev_net, prev_y = "clk_up[14]", 3580.0
    for tname, ytgt, ych, yr1 in cf_taps:
        v.append(f"  wire clk_cf_{tname}_a, clk_cf_{tname};")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_cf_{tname}_0 (.A({prev_net}), .Y(clk_cf_{tname}_a));")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_cf_{tname}_1 (.A(clk_cf_{tname}_a), .Y(clk_cf_{tname}));")
        ht_pl.append((f"u_ht_cf_{tname}_0", 5.40, round(0.5 * (prev_y + ytgt), 1)))
        ht_pl.append((f"u_ht_cf_{tname}_1", 5.40, ytgt))
        v.append(f"  wire clk_{tname}_lp, clk_{tname}_l, clk_{tname}_rp, clk_{tname}_r;")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{tname}_l0 (.A(clk_cf_{tname}), .Y(clk_{tname}_lp));")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{tname}_l1 (.A(clk_{tname}_lp), .Y(clk_{tname}_l));")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{tname}_r0 (.A(clk_cf_{tname}), .Y(clk_{tname}_rp));")
        v.append(f"  INVx13_ASAP7_75t_SL u_ht_lf_{tname}_r1 (.A(clk_{tname}_rp), .Y(clk_{tname}_r));")
        if tname == "top_en":
            ht_pl += [
                (f"u_ht_lf_{tname}_l0", 100.0, ytgt), (f"u_ht_lf_{tname}_l1", 194.0, ytgt),
                (f"u_ht_lf_{tname}_r0", 180.0, ych + 4.0), (f"u_ht_lf_{tname}_r1", 360.0, yr1 + 4.0),
            ]
        elif tname == "top_hd":
            ht_pl += [
                (f"u_ht_lf_{tname}_l0",  70.0, ytgt), (f"u_ht_lf_{tname}_l1", 140.0, ytgt),
                (f"u_ht_lf_{tname}_r0", 250.0, ych),  (f"u_ht_lf_{tname}_r1", 495.0, yr1),
            ]
        elif tname == "top_sm":
            ht_pl += [
                (f"u_ht_lf_{tname}_l0",   8.64, ytgt), (f"u_ht_lf_{tname}_l1",  10.80, ytgt),
                (f"u_ht_lf_{tname}_r0", 260.0, ych),   (f"u_ht_lf_{tname}_r1", 505.0, yr1),
            ]
        elif tname == "mv_r0":
            # u_mv48_0/1 clk pins are at Y=1239.5 (X=15.9, 371.8) -> every hop <= 490um!
            ht_pl += [
                (f"u_ht_lf_{tname}_l0",   8.64,  755.0), (f"u_ht_lf_{tname}_l1",   8.64, 1235.0),
                (f"u_ht_lf_{tname}_r0", 360.0,   271.0), (f"u_ht_lf_{tname}_r1", 360.0,   760.0),
            ]
        elif tname == "mv_r1":
            # u_mv48_2/3 clk pins are at Y=2296.9 (X=15.9, 371.8) -> every hop <= 490um!
            ht_pl += [
                (f"u_ht_lf_{tname}_l0",   8.64, 1810.0), (f"u_ht_lf_{tname}_l1",   8.64, 2292.0),
                (f"u_ht_lf_{tname}_r0", 360.0,  1321.0), (f"u_ht_lf_{tname}_r1", 360.0,  1810.0),
            ]
        elif tname == "mv_r2":
            # u_mv48_4/5 clk pins are at Y=3347.9 (X=15.9, 371.8) -> every hop <= 490um!
            ht_pl += [
                (f"u_ht_lf_{tname}_l0",   8.64, 2860.0), (f"u_ht_lf_{tname}_l1",   8.64, 3343.0),
                (f"u_ht_lf_{tname}_r0", 360.0,  2374.0), (f"u_ht_lf_{tname}_r1", 360.0,  2860.0),
            ]
        else:
            ht_pl += [
                (f"u_ht_lf_{tname}_l0",   8.64, ytgt), (f"u_ht_lf_{tname}_l1",  10.80, ytgt),
                (f"u_ht_lf_{tname}_r0", 180.0, ych),   (f"u_ht_lf_{tname}_r1", 360.0, yr1),
            ]
        prev_net, prev_y = f"clk_cf_{tname}", ytgt

    pipe_groups = [
        ("p_bot",  "clk_cf_bot",    1,  30.0,  220.0),
        # Forward-going UP-trunk ctrl pipeline (bot -> r1 -> r2 -> top) uses even clk_up stages for beneficial skew!
        ("p_cu0",  "clk_up[2]",     1,  30.0,  250.0),
        ("p_cu1",  "clk_up[6]",     1,  30.0, 1320.0),
        ("p_cu2",  "clk_up[10]",    1,  30.0, 2372.0),
        ("p_cu3",  "clk_up[14]",    1, 560.0, 3432.0),
        ("p_mv0l", "clk_cf_mv_r0",  4,  30.0,  275.0),
        ("p_mv0r", "clk_cf_mv_r0",  4, 400.0,  275.0),
        ("p_mv1l", "clk_cf_mv_r1",  4,  30.0, 1325.0),
        ("p_mv1r", "clk_cf_mv_r1",  4, 400.0, 1325.0),
        ("p_mv2l", "clk_cf_mv_r2",  4,  30.0, 2378.0),
        ("p_mv2r", "clk_cf_mv_r2",  4, 400.0, 2378.0),
        ("p_bci",  "clk_cf_bc",     8,  30.0, 3422.0),
        ("p_bcl",  "clk_cf_bc",     6, 200.0, 3422.0),
        ("p_bco",  "clk_cf_bc",     8, 380.0, 3422.0),
        ("p_en01", "clk_cf_top_en", 8,  96.0, 3455.0),
        ("p_en12", "clk_cf_top_en", 8, 200.0, 3455.0),
        ("p_en2h", "clk_cf_top_hd", 8,  30.0, 3536.0),
        ("p_h2sm", "clk_cf_top_sm", 4, 220.0, 3536.0),
        ("p_f0",   "clk_cf_top_sm", 4, 340.0, 3536.0),
        ("p_c0",   "clk_cf_top_sm", 4, 440.0, 3536.0),
        ("p_f1",   "clk_cf_top_sm", 4, 540.0, 3536.0),
        ("p_c1",   "clk_cf_top_sm", 4, 340.0, 3542.0),
        ("p_out",  "clk_cf_top_sm", 1, 620.0, 3542.0),
    ]
    pg_clks = {}
    for gn, src, n_ck, gx0, gy in pipe_groups:
        pg_clks[gn] = []
        vert = gn in ("p_en01", "p_en12")
        for i in range(n_ck):
            nm = f"{gn}_{i}"
            px = round(gx0 + (0.0 if vert else i * 18.0), 2)
            py = round(gy + (i * 6.0 if vert else 0.0), 2)
            v += [
                f"  wire clk_{nm}_a, clk_{nm};",
                f"  INVx13_ASAP7_75t_SL u_ht_{nm}_0 (.A({src}), .Y(clk_{nm}_a));",
                f"  INVx13_ASAP7_75t_SL u_ht_{nm}_1 (.A(clk_{nm}_a), .Y(clk_{nm}));",
            ]
            if gn == "p_cu3":
                ht_pl += [(f"u_ht_{nm}_0", 280.0, round(py - 1.08, 2)), (f"u_ht_{nm}_1", 560.0, py)]
            elif (not vert) and px > 120.0:
                ht_pl += [(f"u_ht_{nm}_0", round(0.5 * px, 2), round(py - 1.08, 2)), (f"u_ht_{nm}_1", px, py)]
            else:
                ht_pl += [(f"u_ht_{nm}_0", px, py), (f"u_ht_{nm}_1", round(px + 3.24, 2), py)]
            pg_clks[gn].append(f"clk_{nm}")

    emit_pipe_reg(v, pg_clks["p_bot"][0],  "rst_n", "lane_in",   "lane_in_q",   16, "u_pipe_in")
    emit_pipe_reg(v, pg_clks["p_bot"][0],  "rst_n", "mode_enc",  "mode_enc_q",   1, "u_pipe_me")
    emit_pipe_reg(v, pg_clks["p_bot"][0],  "rst_n", "stream_id", "stream_id_q",  4, "u_pipe_sid")
    emit_pipe_reg(v, pg_clks["p_cu0"][0],  "rst_n", "{mode_enc, stream_id, lane_in}", "ctrl_u0_q", 21, "u_pipe_cu0")
    emit_pipe_reg(v, pg_clks["p_cu1"][0],  "rst_n", "ctrl_u0_q", "ctrl_r1_q", 21, "u_pipe_cr1")
    emit_pipe_reg(v, pg_clks["p_cu2"][0],  "rst_n", "ctrl_r1_q", "ctrl_r2_q", 21, "u_pipe_cr2")
    emit_pipe_reg(v, pg_clks["p_cu3"][0],  "rst_n", "ctrl_r2_q", "ctrl_top_q", 21, "u_pipe_ctop")

    v += [
        "  wire [63:0] rec_rd, cp_rd; wire [47:0] rom_rd;",
        "  wire [191:0] hfv_conv, hfv_h; wire [79:0] hfv_rd_a, hfv_wr_a; wire [7:0] hfv_v; wire [47:0] hfv_nz;",
        "  sram_rec_80kb_8t  u_rec_sram  (.clk(clk_bot_l), .ce(lane_en), .we(mode_enc_q), .addr({stream_id_q, lane_in_q[7:0]} ^ hfv_rd_a[11:0]), .wdata({4{lane_in_q}} ^ hfv_wr_a[63:0]), .rdata(rec_rd));",
        "  sram_copy_72kb_8t u_copy_sram (.clk(clk_bot_r), .ce(lane_en), .we(mode_enc_q), .addr({stream_id_q, lane_in_q[11:4]}), .wdata({4{lane_in_q}}), .rdata(cp_rd));",
        "  rom_d5_48kb       u_rom       (.clk(clk_bot_l), .ce(lane_en), .addr({stream_id_q, lane_in_q[7:0]}), .rdata(rom_rd));",
        "  blk_hfv3_online_ctrl_d384 u_hfv3_ctrl (.clk(clk_bot_l), .rst_n(rst_n), .x_conv_in({rec_rd, cp_rd, rom_rd, lane_in_q}), .rec_k_in({cp_rd, rom_rd, rec_rd, lane_in_q}), .rec_v_in({rec_rd, rom_rd, cp_rd, lane_in_q}), .q_sign_in({rec_rd, lane_in_q}), .ffn_c32_in({rom_rd, rom_rd, rom_rd, rom_rd}), .conv_silu_out(hfv_conv), .mingru_h_out(hfv_h), .hash_rd_addr(hfv_rd_a), .hash_wr_addr(hfv_wr_a), .hash_valid_out(hfv_v), .chunk32_nz_out(hfv_nz));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_mv0l"], "rst_n", "hfv_conv", "hfv_conv_q", 192)
    emit_pipe_reg_chunked(v, pg_clks["p_mv0r"], "rst_n", "hfv_h",    "hfv_h_q",    192)
    v += [
        "  wire [191:0] mv_y_0, mv_y_1, mv_y_2, mv_y_3, mv_y_4, mv_y_5;",
        "  bitpar_matvec_48x_tile u_mv48_0 (.clk(clk_mv_r0_l), .x_in(hfv_conv_q), .y_out(mv_y_0));",
        "  bitpar_matvec_48x_tile u_mv48_1 (.clk(clk_mv_r0_r), .x_in(hfv_h_q),    .y_out(mv_y_1));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_mv1l"], "rst_n", "mv_y_0", "mv0_r1_q", 192)
    emit_pipe_reg_chunked(v, pg_clks["p_mv1r"], "rst_n", "mv_y_1", "mv1_r1_q", 192)
    v += [
        "  bitpar_matvec_48x_tile u_mv48_2 (.clk(clk_mv_r1_l), .x_in(mv0_r1_q), .y_out(mv_y_2));",
        "  bitpar_matvec_48x_tile u_mv48_3 (.clk(clk_mv_r1_r), .x_in(mv1_r1_q), .y_out(mv_y_3));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_mv2l"], "rst_n", "mv_y_2", "mv2_r2_q", 192)
    emit_pipe_reg_chunked(v, pg_clks["p_mv2r"], "rst_n", "mv_y_3", "mv3_r2_q", 192)
    v += [
        "  bitpar_matvec_48x_tile u_mv48_4 (.clk(clk_mv_r2_l), .x_in(mv2_r2_q), .y_out(mv_y_4));",
        "  bitpar_matvec_48x_tile u_mv48_5 (.clk(clk_mv_r2_r), .x_in(mv3_r2_q), .y_out(mv_y_5));",
    ]

    emit_pipe_reg_chunked(v, pg_clks["p_bci"], "rst_n", "{mv_y_4, mv_y_5}", "mv45_to_bc_q", 384)
    emit_bootclamp_collar_96(v, pg_clks["p_bcl"], "rst_n", "mv45_to_bc_q", "w1_bootclamp_y", "bist_cap_ref", "bist_cmp", "bist_fail_any")
    emit_pipe_reg_chunked(v, pg_clks["p_bco"], "rst_n", "w1_bootclamp_y", "bc_to_en0_q", 384)

    v += [
        "  wire [383:0] en_y_0, en_y_1, en_y_2;",
        "  blk_exactnorm_96_p7_u60 u_en_0 (.clk(clk_top_en_l), .x_in(bc_to_en0_q), .y_out(en_y_0));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_en01"], "rst_n", "en_y_0", "en01_q", 384)
    v.append("  blk_exactnorm_96_p7_u60 u_en_1 (.clk(clk_top_en_l), .x_in(en01_q), .y_out(en_y_1));")
    emit_pipe_reg_chunked(v, pg_clks["p_en12"], "rst_n", "en_y_1", "en12_q", 384)
    v.append("  blk_exactnorm_96_p7_u60 u_en_2 (.clk(clk_top_en_l), .x_in(en12_q), .y_out(en_y_2));")
    emit_pipe_reg_chunked(v, pg_clks["p_en2h"], "rst_n", "en_y_2", "en2_to_hd_q", 384)
    for hi, hnm in enumerate(d5_heads):
        hclk = "clk_top_hd_l" if hi < 4 else "clk_top_hd_r"
        xin = "en2_to_hd_q[287:0]" if hi % 2 == 0 else "en2_to_hd_q[383:96]"
        v.append(f"  wire [311:0] hd_y_{hi};")
        v.append(f"  {hnm} u_head_{hi} (.clk({hclk}), .x_in({xin}), .y_out(hd_y_{hi}));")
    emit_pipe_reg_chunked(v, pg_clks["p_h2sm"], "rst_n",
                          "{(hd_y_1[95:0] ^ hd_y_3[95:0] ^ hd_y_5[95:0] ^ hd_y_7[95:0]), (hd_y_0[95:0] ^ hd_y_2[95:0] ^ hd_y_4[95:0] ^ hd_y_6[95:0])}",
                          "hd_to_sm_q", 192)
    v += [
        "  wire [159:0] f_0, c_0, f_1, c_1; wire [3:0] sym_0, sym_1; wire [11:0] ob_0, ob_1; wire [15:0] st_0, st_1; wire [1:0] on_0, nn_0, on_1, nn_1;",
        "  blk_nibble_softmax_p11_m1024 u_sm_0 (.clk(clk_top_sm_r), .logits_in(hd_to_sm_q[95:0]),   .freq_out(f_0), .cdf_out(c_0));",
        "  blk_nibble_softmax_p11_m1024 u_sm_1 (.clk(clk_top_sm_r), .logits_in(hd_to_sm_q[191:96]), .freq_out(f_1), .cdf_out(c_1));",
    ]
    emit_pipe_reg_chunked(v, pg_clks["p_f0"], "rst_n", "f_0", "f_0_q", 160)
    emit_pipe_reg_chunked(v, pg_clks["p_c0"], "rst_n", "c_0", "c_0_q", 160)
    emit_pipe_reg_chunked(v, pg_clks["p_f1"], "rst_n", "f_1", "f_1_q", 160)
    emit_pipe_reg_chunked(v, pg_clks["p_c1"], "rst_n", "c_1", "c_1_q", 160)
    emit_pipe_reg(v, pg_clks["p_out"][0], "rst_n",
                  "{sym_1, sym_0, (ob_1[3:0] ^ st_1[3:0] ^ {on_1, nn_1}), (ob_0[3:0] ^ st_0[3:0] ^ {on_0, nn_0})}",
                  "lane_out_q", 16, "u_pipe_out")
    v += [
        "  blk_tans4b_p8_m1024 u_tans_0 (.clk(clk_top_sm_r), .rst_n(rst_n), .mode_dec(ctrl_top_q[20]), .stream_id(ctrl_top_q[19:16]), .sym_in(ctrl_top_q[3:0]), .in_bits(ctrl_top_q[11:0]),  .freq_in(f_0_q), .cdf_in(c_0_q), .sym_out(sym_0), .out_bits(ob_0), .out_nchunks(on_0), .need_nchunks(nn_0), .state_out(st_0));",
        "  blk_tans4b_p8_m1024 u_tans_1 (.clk(clk_top_sm_r), .rst_n(rst_n), .mode_dec(ctrl_top_q[20]), .stream_id(ctrl_top_q[19:16]), .sym_in(ctrl_top_q[7:4]), .in_bits(ctrl_top_q[15:4]),  .freq_in(f_1_q), .cdf_in(c_1_q), .sym_out(sym_1), .out_bits(ob_1), .out_nchunks(on_1), .need_nchunks(nn_1), .state_out(st_1));",
        "  assign lane_out = lane_out_q;",
        "endmodule\n",
    ]
    return run_rev3_tile(
        "d5_dense_1l_bp", mod_name, lane_w, lane_h, lefs, real_libs, placements, "\n".join(v),
        threads=threads, period_070_ps=1000.0, period_050_ps=2924.0,
        ht_placements=ht_pl, max_wl=350, tall_mode=True, max_tran=240.0,
        dnt_prefix="u_bclamp_",
    )


def build_d2_quad_rev3_icg(threads: int):
    """Wave 2 Multi-Lane #1: d2_quad_4lane_tile_rev3_icg (371.520 x 3922.560 um = 1.4573 mm2)."""
    wroot = eng.FC_WORK_ROOT / "rev3_lanes/d2_dense_1l_bp_8t"
    clefs = wroot / "clean_lefs"
    lane_master = "d2_dense_1l_bitpar_lane_tile_rev3_icg"
    quad_name = "d2_quad_4lane_tile_rev3_icg"
    lane_lef = clefs / f"{lane_master}.lef"
    assert lane_lef.exists(), f"Missing {lane_lef}"
    lefs = {lane_master: lane_lef}
    quad_w, quad_h = 375.840, 4199.040
    y_step = 1045.440
    placements = [(f"u_l{k}", lane_master, 12.960, round(8.640 + k * y_step, 3), "R0") for k in range(4)]
    m_c = re.search(r"PIN clk\b.*?RECT\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", lane_lef.read_text(), re.S)
    lane_clk_y = 0.5 * (float(m_c.group(2)) + float(m_c.group(4))) if m_c else 480.0
    y_mid = quad_h / 2.0
    half_len = 1720.0
    n_leaf = 6
    ht_pl = [("u_ht_trk_0", 3.24, round(y_mid - 20.0, 3)), ("u_ht_trk_1", 3.24, round(y_mid, 3))]
    v = [
        f"module {quad_name} (",
        "  input wire clk, input wire rst_n, input wire [3:0] lane_en, input wire mode_enc,",
        "  input wire bist_cap_ref, input wire bist_cmp,",
        "  input wire [3:0] stream_id, input wire [63:0] lane_in,",
        "  output wire [63:0] lane_out, output wire bist_fail_any",
        ");",
        "  wire clk_t1, clk_mid; wire [3:0] bf_l;",
        "  INVx13_ASAP7_75t_SL u_ht_trk_0 (.A(clk),    .Y(clk_t1));",
        "  INVx13_ASAP7_75t_SL u_ht_trk_1 (.A(clk_t1), .Y(clk_mid));",
    ]
    for k in range(4):
        ytgt = 8.640 + k * y_step + lane_clk_y
        d_net = ytgt - y_mid
        extra = max(0.0, half_len - abs(d_net)) / 2.0
        y_turn = min(quad_h - 40.0, ytgt + extra) if d_net >= 0 else max(40.0, ytgt - extra)
        leg1, leg2 = abs(y_turn - y_mid), abs(ytgt - y_turn)
        tot_l = max(1.0, leg1 + leg2)
        v.append(f"  wire [0:{n_leaf}] clk_b_{k}; assign clk_b_{k}[0] = clk_mid;")
        bx = round(4.86 + (k % 2) * 1.62, 3)
        for s in range(n_leaf):
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_l{k}_{s} (.A(clk_b_{k}[{s}]), .Y(clk_b_{k}[{s+1}]));")
            dist = ((s + 0.5) / n_leaf) * tot_l
            ys = (y_mid + (y_turn - y_mid) * (dist / max(1.0, leg1))) if dist <= leg1 else (y_turn + (ytgt - y_turn) * ((dist - leg1) / max(1.0, leg2)))
            ht_pl.append((f"u_ht_l{k}_{s}", bx, round(ys, 3)))
        v.append(f"  {lane_master} u_l{k} (.clk(clk_b_{k}[{n_leaf}]), .rst_n(rst_n), .lane_en(lane_en[{k}]), .mode_enc(mode_enc), .bist_cap_ref(bist_cap_ref), .bist_cmp(bist_cmp), .stream_id(stream_id), .lane_in(lane_in[{k*16+15}:{k*16}]), .lane_out(lane_out[{k*16+15}:{k*16}]), .bist_fail_any(bf_l[{k}]));")
    v.append("  assign bist_fail_any = |bf_l;")
    v.append("endmodule\n")
    return run_rev3_tile(
        "d2_dense_1l_bp", quad_name, quad_w, quad_h, lefs, [], placements, "\n".join(v),
        threads=threads, period_070_ps=714.3, period_050_ps=2924.0,
        ht_placements=ht_pl, max_wl=300, tall_mode=True, max_tran=220.0,
    )


def build_d3_dual_rev3_icg(threads: int):
    """Wave 2 Multi-Lane #2: d3_dual_2lane_tile_rev3_icg (717.120 x 3032.640 um = 2.1748 mm2)."""
    wroot = eng.FC_WORK_ROOT / "rev3_lanes/d3_dense_1l_bp_8t"
    clefs = wroot / "clean_lefs"
    lane_master = "d3_dense_1l_bitpar_lane_tile_rev3_icg"
    dual_name = "d3_dual_2lane_tile_rev3_icg"
    lane_lef = clefs / f"{lane_master}.lef"
    assert lane_lef.exists(), f"Missing {lane_lef}"
    lefs = {lane_master: lane_lef}
    dual_w, dual_h = 717.120, 3032.640
    placements = [
        ("u_l0", lane_master,  12.960, 12.960, "R0"),
        ("u_l1", lane_master, 367.200, 12.960, "R0"),
    ]
    m_c = re.search(r"PIN clk\b.*?RECT\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", lane_lef.read_text(), re.S)
    lane_clk_y = 12.960 + (0.5 * (float(m_c.group(2)) + float(m_c.group(4))) if m_c else 1500.0)
    y_bot = 6.480
    ht_pl = [
        ("u_ht_trk_0", 177.12, y_bot), ("u_ht_trk_1", 185.76, y_bot),
        ("u_ht_l0_0",   90.72, y_bot), ("u_ht_l0_1",    6.48, y_bot),
        ("u_ht_l0_2",    6.48, round(y_bot + 0.50 * (lane_clk_y - y_bot), 3)),
        ("u_ht_l0_3",    6.48, round(lane_clk_y, 3)),
        ("u_ht_l1_0",  272.16, y_bot), ("u_ht_l1_1",  362.88, y_bot),
        ("u_ht_l1_2",  362.88, round(y_bot + 0.50 * (lane_clk_y - y_bot), 3)),
        ("u_ht_l1_3",  362.88, round(lane_clk_y, 3)),
    ]
    v = [
        f"module {dual_name} (",
        "  input wire clk, input wire rst_n, input wire [1:0] lane_en, input wire mode_enc,",
        "  input wire bist_cap_ref, input wire bist_cmp,",
        "  input wire [3:0] stream_id, input wire [31:0] lane_in,",
        "  output wire [31:0] lane_out, output wire bist_fail_any",
        ");",
        "  wire clk_t1, clk_mid; wire [1:0] bf_l;",
        "  INVx13_ASAP7_75t_SL u_ht_trk_0 (.A(clk),    .Y(clk_t1));",
        "  INVx13_ASAP7_75t_SL u_ht_trk_1 (.A(clk_t1), .Y(clk_mid));",
    ]
    for k in range(2):
        v.append(f"  wire [0:4] clk_b_{k}; assign clk_b_{k}[0] = clk_mid;")
        for s in range(4):
            v.append(f"  INVx13_ASAP7_75t_SL u_ht_l{k}_{s} (.A(clk_b_{k}[{s}]), .Y(clk_b_{k}[{s+1}]));")
        v.append(f"  {lane_master} u_l{k} (.clk(clk_b_{k}[4]), .rst_n(rst_n), .lane_en(lane_en[{k}]), .mode_enc(mode_enc), .bist_cap_ref(bist_cap_ref), .bist_cmp(bist_cmp), .stream_id(stream_id), .lane_in(lane_in[{k*16+15}:{k*16}]), .lane_out(lane_out[{k*16+15}:{k*16}]), .bist_fail_any(bf_l[{k}]));")
    v.append("  assign bist_fail_any = |bf_l;")
    v.append("endmodule\n")
    return run_rev3_tile(
        "d3_dense_1l_bp", dual_name, dual_w, dual_h, lefs, [], placements, "\n".join(v),
        threads=threads, period_070_ps=769.2, period_050_ps=2924.0,
        ht_placements=ht_pl, max_wl=300, tall_mode=True, max_tran=220.0,
    )


def main():
    ap = argparse.ArgumentParser(description="Build Rev-3 Integrated Silicon Hero Lanes")
    ap.add_argument("--jobs", nargs="+", required=True, choices=[
        "u0_rev3_icg", "d2_rev3_icg", "d3_rev3_icg", "d5_rev3_icg",
        "d2_quad_rev3_icg", "d3_dual_rev3_icg",
    ])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    builders = {
        "u0_rev3_icg": build_u0_rev3_icg,
        "d2_rev3_icg": build_d2_rev3_icg,
        "d3_rev3_icg": build_d3_rev3_icg,
        "d5_rev3_icg": build_d5_rev3_icg,
        "d2_quad_rev3_icg": build_d2_quad_rev3_icg,
        "d3_dual_rev3_icg": build_d3_dual_rev3_icg,
    }
    for j in args.jobs:
        print(f"\n================ REV-3 BUILD: {j} (threads={args.threads}) ================", flush=True)
        builders[j](args.threads)


if __name__ == "__main__":
    main()
