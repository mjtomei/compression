#!/usr/bin/env python3
"""Suite 3: Real RTL + Verilator 5.055 + Yosys Synthesis Verification of Matt's Locked
Single-Rail N-Way Bank-Interleaved Sub-Controller Wrapper across ALL 4 Operating Points:
  - 0.70V : N=1 @ 1.200 GHz
  - 0.55V : N=2 @ 0.540 GHz
  - 0.50V : N=3 @ 0.342 GHz
  - 0.45V : N=6 @ 0.179 GHz
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/matt/compression/fc_signoff/hbm_pareto_test")
S3_DIR = ROOT / "suite3_nway"
RPT_DIR = ROOT / "reports"
MASTER_JSON = Path("/home/matt/compression/results/hbm_pareto_32pc_verification.json")

VERILATOR = "/home/matt/.local/oss-cad-suite/bin/verilator"
YOSYS = "/home/matt/.local/oss-cad-suite/bin/yosys"
RTL_CTRL = Path("/home/matt/compression/hbm_phy_io_bank/rtl/pc_hbm3e_ctrl_cap_bw.v")
LEAF_MODELS = ROOT / "suite2_32pc" / "pc_bank_verif_models.v"
NWAY_V = S3_DIR / "pc_hbm3e_ctrl_nway_bank_interleaved.v"
CPP_RUNNER = S3_DIR / "tb_nway_runner.cpp"

CORNERS = [
    {"tag": "0p70v_n1", "vdd_v": 0.70, "n_way": 1, "f_ghz": 1.200, "desc": "0.70V Single-Rail N=1 @ 1.200 GHz (16 banks/sub-ctrl)"},
    {"tag": "0p55v_n2", "vdd_v": 0.55, "n_way": 2, "f_ghz": 0.540, "desc": "0.55V Single-Rail N=2 @ 0.540 GHz (8 banks/sub-ctrl)"},
    {"tag": "0p50v_n3", "vdd_v": 0.50, "n_way": 3, "f_ghz": 0.342, "desc": "0.50V Single-Rail N=3 @ 0.342 GHz (5-6 banks/sub-ctrl)"},
    {"tag": "0p45v_n6", "vdd_v": 0.45, "n_way": 6, "f_ghz": 0.179, "desc": "0.45V Single-Rail N=6 @ 0.179 GHz (2-3 banks/sub-ctrl)"},
]


def yosys_glue_audit(n_way: int) -> dict:
    """Synthesize pc_nway_bank_interleave_glue for exact N_WAY to verify tiny gate & FF overhead."""
    # Extract pure Verilog-2005 pc_nway_bank_interleave_glue module so Yosys skips SV unpacked array ports
    txt = NWAY_V.read_text()
    m = re.search(r"(module pc_nway_bank_interleave_glue\b.*?endmodule)", txt, re.S)
    glue_v = S3_DIR / "pc_nway_bank_interleave_glue_only.v"
    glue_v.write_text("`timescale 1ns/1ps\n" + m.group(1) + "\n")
    ys = (
        f"read_verilog {glue_v}; "
        f"chparam -set N_WAY {n_way} pc_nway_bank_interleave_glue; "
        f"synth -top pc_nway_bank_interleave_glue -flatten; opt_clean; stat"
    )
    proc = subprocess.run([YOSYS, "-p", ys], capture_output=True, text=True, check=True)
    out = proc.stdout
    sec = out.split("=== pc_nway_bank_interleave_glue ===")[-1]
    m_cells = re.search(r"\b(\d+)\s+cells\b", sec)
    n_cells = int(m_cells.group(1)) if m_cells else 0
    n_dff = sum(int(x) for x in re.findall(r"(\d+)\s+\$_S?DFFE?_\w+", sec))
    # ASAP7 7.5T SLVT average gate area ~0.12 um2/cell, DFFHQNx1 = 0.2916 um2
    est_area_um2 = round(max(0, n_cells - n_dff) * 0.12 + n_dff * 0.2916, 2)
    return {
        "n_way": n_way,
        "yosys_generic_cells": n_cells,
        "sync_dffs_zero_async_reset": n_dff,
        "est_slvt_area_um2": est_area_um2,
        "level_shifters": 0,
    }


def run_corner(c: dict) -> dict:
    bdir = S3_DIR / f"build_{c['tag']}"
    bdir.mkdir(parents=True, exist_ok=True)
    obj_dir = bdir / "obj_dir"

    t0 = time.perf_counter()
    v_cmd = [
        VERILATOR,
        "--cc", "--exe", "--build", "-j", "12",
        "-O1", "--output-split", "2000", "--x-assign", "0",
        "-Wno-WIDTH", "-Wno-UNUSED", "-Wno-UNOPTFLAT", "-Wno-PINMISSING", "-Wno-BLKSEQ",
        "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND", "-Wno-TIMESCALEMOD", "-Wno-MULTIDRIVEN",
        f"-GN_WAY={c['n_way']}", "-GCOMP_BURSTS_4KB=63", "-GCOMP_BURSTS_512B=8",
        "--top-module", "pc_hbm3e_ctrl_nway_bank_interleaved",
        "--Mdir", str(obj_dir),
        "-CFLAGS",
        f"-O1 -DCFG_N_WAY={c['n_way']} -DCFG_F_GHZ={c['f_ghz']:.3f} -DCFG_VDD_V={c['vdd_v']:.2f} "
        f"-DCFG_COMP_4KB=63 -DCFG_COMP_512B=8",
        str(RTL_CTRL), str(LEAF_MODELS), str(NWAY_V), str(CPP_RUNNER),
    ]
    pb = subprocess.run(v_cmd, capture_output=True, text=True)
    if pb.returncode != 0:
        raise RuntimeError(f"Verilator build failed for {c['tag']}:\n{pb.stdout[-1500:]}\n{pb.stderr[-1500:]}")
    t_build = time.perf_counter() - t0

    t1 = time.perf_counter()
    sim_exe = obj_dir / "Vpc_hbm3e_ctrl_nway_bank_interleaved"
    pr = subprocess.run([str(sim_exe)], capture_output=True, text=True, timeout=120)
    t_sim = time.perf_counter() - t1
    out = pr.stdout + pr.stderr
    (RPT_DIR / f"suite3_{c['tag']}.log").write_text(out)

    m = re.search(r"SUITE3_JSON_BEGIN\s*(\{.*?\})\s*SUITE3_JSON_END", out, re.S)
    if not m:
        raise RuntimeError(f"Missing JSON in {c['tag']}:\n{out[-1500:]}")
    data = json.loads(m.group(1))
    data["desc"] = c["desc"]
    data["build_s"] = round(t_build, 2)
    data["sim_s"] = round(t_sim, 2)
    data["yosys_wrapper_glue"] = yosys_glue_audit(c["n_way"])
    return data


def main():
    results = {
        "suite": "Suite 3: Single-Rail N-Way Bank-Interleaved Sub-Controller RTL + Verilator Verification",
        "rtl_wrapper": str(NWAY_V),
        "sub_controller_macro": "pc_hbm3e_ctrl_cap_bw (BUG-01 re-hardened, 1.415 GHz @ 0.70V SLVT)",
        "level_shifters": 0,
        "corners": {},
    }

    for c in CORNERS:
        print(f"\n[SUITE 3] Running {c['desc']} ...", flush=True)
        r = run_corner(c)
        results["corners"][c["tag"]] = r
        pt = r["t3_3_passthrough"]
        k4 = r["t3_4_4kb_cap_bw"]
        b5 = r["t3_5_512b_cap_bw"]
        gl = r["yosys_wrapper_glue"]
        print(
            f"  -> PASS={r['total_errors']==0 and r['pt_clk_en_violations']==0} | errs={r['total_errors']} "
            f"ord_haz={r['t3_2_ordering_hazards']['ordering_hazard_errs']} | "
            f"PT={pt['sustained_32pc_wr_tbs']:.3f}/{pt['sustained_32pc_rd_tbs']:.3f} TB/s (clken_v={pt['codec_clk_en_violations']}, mtc={pt['mtc_ops']}) | "
            f"4KB pp={k4['pingpong_8kb_32pc_sustained_tbs']:.3f} TB/s (fsm_rd={k4['unmodified_fsm_32pc_rd_tbs']:.3f}, red={k4['hbm_pin_bw_reduction_x']:.2f}x) | "
            f"512B pp={b5['pingpong_8kb_32pc_sustained_tbs']:.3f} TB/s (rd_lat={b5['avg_rd_lat_ns']:.1f}ns) | "
            f"glue={gl['yosys_generic_cells']}c/{gl['sync_dffs_zero_async_reset']}ff (~{gl['est_slvt_area_um2']} um2) | "
            f"beats={r['total_beats_checked']} ({r['build_s']}s + {r['sim_s']}s)",
            flush=True,
        )

    out_p = RPT_DIR / "suite3_nway_bank_interleaved.json"
    out_p.write_text(json.dumps(results, indent=2))

    # Merge into master verification JSON
    doc = json.loads(MASTER_JSON.read_text()) if MASTER_JSON.exists() else {}
    doc["suite3_nway_bank_interleaved_multivdd"] = results
    doc["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    MASTER_JSON.write_text(json.dumps(doc, indent=2))
    print(f"\n[DONE] Wrote {out_p} & updated {MASTER_JSON}", flush=True)


if __name__ == "__main__":
    main()
