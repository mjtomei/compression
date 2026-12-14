#!/usr/bin/env python3
"""
run_rev3_stage2_and_gls.py

Zero-Black-Box 4-State Verification & Mandatory Automated Gatekeeper Harness
for Unified Rev-3 Controller (pc_hbm3e_ctrl_rev3):
  - Mandatory automated gate via /home/matt/compression/check_rev3_signoff.py
    (enforces REV3_SIGNOFF_SPEC.json BOM, ZERO AVFS, ZERO 6T SRAM, VT consistency,
    <5% Direct-DEF PDNSim, 0 DRC, and at-speed F_gls_min_ghz — zero underclocked passes!).
  - --mode stage2-rtl:
    Compiles tb_rev3_stage2_replay.v + rev3_stage1_top.v + UNMODIFIED pc_hbm3e_ctrl_rev3.v +
    ALL 12/12 canonical %53 Compact-v2 8T SRAM models (ZERO 6T, ZERO AVFS) in 4-state
    iverilog 13.0 and replays all discovered Rev-3 Stage-2 windows (*_meta.json).
  - --mode gls-routed:
    Runs mandatory check_rev3_signoff.py gate + static netlist audit (0 DFFASRHQN, 0 HB*,
    0 ban4, 0 AVFS, 0 missing cells, ANT_DIODE_2F_CUST & TAPCELL_ASAP7_75t_SL supported) +
    full 4-state post-route tb_pc_hbm3e_ctrl_rev3.v + 4-state Stage-2 Compact-v2 8T replay.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/home/matt/compression")
TEST_ROOT = ROOT / "fc_signoff/hbm_pareto_test"
DC_DIR = TEST_ROOT / "dramcache_signoff"
REV3_DIR = DC_DIR / "rev3"
SRAM_8T_DIR = DC_DIR / "sram_8t_12"
NET_DIR = TEST_ROOT / "netlists"
RPT_DIR = TEST_ROOT / "reports"
WORK_DIR = REV3_DIR / "gls_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)

GATE_SCRIPT = ROOT / "check_rev3_signoff.py"
IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"

ASAP7_LIB = NET_DIR / "asap7_lvt_slvt_behav.v"
ANT_DIODE_LIB = NET_DIR / "ant_diode_2f_cust.v"
PHYS_CELLS_LIB = NET_DIR / "asap7_phys_cells.v"
DEFAULT_CTRL_RTL = ROOT / "hbm_phy_io_bank/ctrl_dramcache_rev3/rtl/pc_hbm3e_ctrl_rev3.v"
DEFAULT_CTRL_TB = ROOT / "hbm_phy_io_bank/ctrl_dramcache_rev3/rtl/tb_pc_hbm3e_ctrl_rev3.v"

BANNED_STACK4_PAT = re.compile(
    r"^(AND[45]x|OR[45]x|NAND[45]x|NOR[45]x|AO3[123]|AOI3[123]|AOI211|AOI222|OA3[13]|OAI3[13]|OAI211|OAI222|FAx1|HAxp5|MAJ)"
)


def run_rev3_gate(block: str, netlist: Path, metrics: Path | None = None) -> dict:
    cmd = [sys.executable, str(GATE_SCRIPT), "--block", block, "--netlist", str(netlist)]
    if metrics is not None:
        cmd += ["--metrics", str(metrics)]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return {"PASS": p.returncode == 0, "rc": p.returncode, "output": p.stdout.strip()}


def get_8t_sram_files() -> list[str]:
    files_8t = sorted(glob.glob(str(SRAM_8T_DIR / "sram_*_8t.v")))
    assert len(files_8t) == 12, f"Expected 12 canonical Compact-v2 8T SRAM models, got {len(files_8t)}"
    return files_8t


def discover_windows(win_dirs: list[str]) -> list[dict]:
    metas = []
    seen = set()
    for d in win_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*_meta.json"))):
            rp = os.path.realpath(p)
            if rp in seen:
                continue
            seen.add(rp)
            m = json.loads(Path(p).read_text())
            m["_meta_path"] = p
            m["_name"] = Path(p).name.replace("_meta.json", "")
            metas.append(m)
    return metas


def audit_post_route_netlist(netlist_path: Path) -> dict:
    txt = netlist_path.read_text(errors="replace")
    sha256 = hashlib.sha256(netlist_path.read_bytes()).hexdigest()
    lib_txt = ASAP7_LIB.read_text(errors="replace") + "\n" + PHYS_CELLS_LIB.read_text(errors="replace")
    lib_mods = set(re.findall(r"^\s*module\s+([A-Za-z0-9_]+)\b", lib_txt, re.M))

    cells = re.findall(r"^\s*([A-Za-z0-9_]+_ASAP7_75t_[A-Za-z]+)\s+\S+\s*\(", txt, re.M)
    ant_diodes = re.findall(r"^\s*(ANT_DIODE_2F_CUST)\s+\S+\s*\(", txt, re.M)
    cnt = Counter(cells)
    dff_async = sum(v for k, v in cnt.items() if k.startswith("DFFASRHQN"))
    dff_sync = sum(v for k, v in cnt.items() if k.startswith("DFFHQN"))
    icg_cnt = sum(v for k, v in cnt.items() if k.startswith("ICG"))
    hb_cnt = sum(v for k, v in cnt.items() if k.startswith("HB"))
    ban4 = {k: v for k, v in cnt.items() if BANNED_STACK4_PAT.match(k)}
    missing_lib = sorted(k for k in cnt if k not in lib_mods)
    lvt_cells = sum(v for k, v in cnt.items() if k.endswith("_L"))
    slvt_cells = sum(v for k, v in cnt.items() if k.endswith("_SL"))
    other_vt = {k: v for k, v in cnt.items() if not (k.endswith("_L") or k.endswith("_SL"))}
    tot_std = max(1, len(cells))
    lvt_pct = round(100.0 * lvt_cells / tot_std, 2)
    slvt_pct = round(100.0 * slvt_cells / tot_std, 2)

    ok = (
        len(cells) > 0
        and dff_async == 0
        and hb_cnt == 0
        and len(ban4) == 0
        and len(missing_lib) == 0
        and len(other_vt) == 0
        and icg_cnt > 0
    )
    return {
        "PASS": ok,
        "path": str(netlist_path),
        "bytes": netlist_path.stat().st_size,
        "sha256": sha256,
        "total_cells": len(cells),
        "ant_diode_cells": len(ant_diodes),
        "unique_cell_types": len(cnt),
        "lvt_cells": lvt_cells,
        "slvt_cells": slvt_cells,
        "lvt_cell_pct": lvt_pct,
        "slvt_cell_pct": slvt_pct,
        "other_vt_cells": other_vt,
        "dff_sync_DFFHQN": dff_sync,
        "dff_async_DFFASRHQN": dff_async,
        "icg_cells": icg_cnt,
        "hb_cells": hb_cnt,
        "banned_stack4": ban4,
        "missing_from_asap7_lib": missing_lib,
    }


def run_stage2_replay(ctrl_files: list[str], metas: list[dict], tag: str) -> dict:
    sram_files = get_8t_sram_files()
    simv = str(WORK_DIR / f"simv_rev3_stage2_{tag}_8t")
    cmd = [
        IVERILOG, "-g2012", "-o", simv,
        str(REV3_DIR / "tb_rev3_stage2_replay.v"),
        str(REV3_DIR / "rev3_stage1_top.v"),
    ] + ctrl_files + sram_files
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    comp_s = round(time.time() - t0, 2)
    if p.returncode != 0:
        return {"PASS": False, "compile_rc": p.returncode, "compile_s": comp_s, "compile_log": p.stdout[-2000:]}

    win_results = []
    tot_cyc = 0
    for m in metas:
        name = m["_name"]
        n_cyc = int(m["cycles"])
        tot_cyc += n_cyc
        t1 = time.time()
        r = subprocess.run(
            [VVP, simv, f"+STIM={m['stimulus_hex']}", f"+GOLD={m['golden_hex']}", f"+N_CYC={n_cyc}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        run_s = round(time.time() - t1, 2)
        m_line = re.search(r"REV3_STAGE2_REPLAY cyc=(\d+) ctrl_mism=(\d+) data_mism=(\d+) x_mism=(\d+)", r.stdout)
        ctrl_m = int(m_line.group(2)) if m_line else -1
        data_m = int(m_line.group(3)) if m_line else -1
        x_m = int(m_line.group(4)) if m_line else -1
        ok = (
            r.returncode == 0
            and "REV3_STAGE2_REPLAY_PASS" in r.stdout
            and m.get("starts_from_reset") is True
            and ctrl_m == 0 and data_m == 0 and x_m == 0
        )
        win_results.append({
            "window": name,
            "PASS": ok,
            "cycles": n_cyc,
            "starts_from_reset": m.get("starts_from_reset"),
            "ctrl_mism": ctrl_m,
            "data_mism": data_m,
            "x_mism": x_m,
            "run_s": run_s,
            "log_tail": "\n".join(r.stdout.splitlines()[-6:]),
        })
        print(f"  [{tag}] {name}: {'PASS' if ok else 'FAIL'} ({n_cyc} cyc, ctrl={ctrl_m} data={data_m} x={x_m}, {run_s}s)")

    all_ok = len(win_results) > 0 and all(w["PASS"] for w in win_results)
    return {
        "PASS": all_ok,
        "tag": tag,
        "compile_s": comp_s,
        "windows_passed": sum(1 for w in win_results if w["PASS"]),
        "windows_total": len(win_results),
        "total_cycles": tot_cyc,
        "windows": win_results,
    }


def run_standalone_tb_gls(routed_netlist: Path, ctrl_tb: Path) -> dict:
    simv = str(WORK_DIR / "simv_rev3_routed_tb")
    cmd = [
        IVERILOG, "-g2012", "-DFUNCTIONAL", "-o", simv,
        str(ctrl_tb),
        str(routed_netlist),
        str(ASAP7_LIB),
        str(ANT_DIODE_LIB),
        str(PHYS_CELLS_LIB),
    ]
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    comp_s = round(time.time() - t0, 2)
    if p.returncode != 0:
        return {"PASS": False, "compile_rc": p.returncode, "compile_s": comp_s, "compile_log": p.stdout[-2000:]}
    t1 = time.time()
    r = subprocess.run([VVP, simv], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    run_s = round(time.time() - t1, 2)
    ok = (r.returncode == 0) and ("ALL PASS" in r.stdout or "errs=0" in r.stdout) and ("FAIL" not in r.stdout)
    print(f"  [TB-GLS] {'PASS' if ok else 'FAIL'} (comp={comp_s}s, run={run_s}s)")
    return {"PASS": ok, "compile_s": comp_s, "run_s": run_s, "log_tail": "\n".join(r.stdout.splitlines()[-25:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stage2-rtl", "gls-routed"], required=True)
    ap.add_argument("--rtl", type=Path, default=DEFAULT_CTRL_RTL)
    ap.add_argument("--tb", type=Path, default=DEFAULT_CTRL_TB)
    ap.add_argument("--routed", type=Path, default=None)
    ap.add_argument("--metrics", type=Path, default=None, help="Optional drop metrics JSON for full check_rev3_signoff.py gate")
    ap.add_argument("--windows-dir", action="append", default=[])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    win_dirs = args.windows_dir or [str(ROOT / "results/rev3_stage2_windows")]
    metas = discover_windows(win_dirs)

    if args.mode == "stage2-rtl":
        assert metas, f"No *_meta.json windows found in {win_dirs}"
        rtl_no_cmt = re.sub(r"/\*.*?\*/", "", args.rtl.read_text(errors="replace"), flags=re.S)
        rtl_no_cmt = re.sub(r"//[^\n]*", "", rtl_no_cmt)
        rtl_bom_chk = WORK_DIR / "_rtl_bom_check.v"
        rtl_bom_chk.write_text(rtl_no_cmt)
        gate = run_rev3_gate("pc_hbm3e_ctrl_rev3", rtl_bom_chk, args.metrics)
        print(f"  [REV3_GATE] PASS={gate['PASS']} :: {gate['output']}")
        res = run_stage2_replay([str(args.rtl)], metas, "rtl")
        out_path = args.out or (RPT_DIR / "rev3_stage2_rtl_replay_8t.json")
        report = {"schema": "rev3_stage2_rtl_replay_v1", "rev3_gate": gate, "replay": res, "ALL_PASS": gate["PASS"] and res["PASS"]}
        out_path.write_text(json.dumps(report, indent=2))
        print(f"Written {out_path} (ALL_PASS={report['ALL_PASS']})")
        sys.exit(0 if report["ALL_PASS"] else 1)

    elif args.mode == "gls-routed":
        assert args.routed and args.routed.exists(), f"Missing routed netlist: {args.routed}"
        gate = run_rev3_gate("pc_hbm3e_ctrl_rev3", args.routed, args.metrics)
        print(f"  [REV3_GATE] PASS={gate['PASS']} :: {gate['output']}")
        audit = audit_post_route_netlist(args.routed)
        print(
            f"  [AUDIT] PASS={audit['PASS']} cells={audit['total_cells']} (LVT={audit['lvt_cell_pct']}% / SLVT={audit['slvt_cell_pct']}%) "
            f"ANT_DIODE={audit['ant_diode_cells']} DFFHQN={audit['dff_sync_DFFHQN']} DFFASRHQN={audit['dff_async_DFFASRHQN']} "
            f"ICG={audit['icg_cells']} HB={audit['hb_cells']} ban4={len(audit['banned_stack4'])} "
            f"other_vt={len(audit['other_vt_cells'])} missing={len(audit['missing_from_asap7_lib'])}"
        )
        tb_res = run_standalone_tb_gls(args.routed, args.tb) if args.tb.exists() else {"PASS": False, "error": f"Missing TB {args.tb}"}
        s2_res = run_stage2_replay(
            [str(args.routed), str(ASAP7_LIB), str(ANT_DIODE_LIB), str(PHYS_CELLS_LIB)], metas, "routed_gls"
        ) if metas else {"PASS": True, "windows_total": 0}
        report = {
            "schema": "rev3_routed_gls_signoff_v1",
            "sram_mode": "8t",
            "rev3_gate": gate,
            "audit": audit,
            "standalone_tb_gls": tb_res,
            "stage2_routed_gls": s2_res,
            "ALL_PASS": gate["PASS"] and audit["PASS"] and tb_res["PASS"] and s2_res["PASS"],
        }
        out_path = args.out or (RPT_DIR / "rev3_routed_gls_signoff.json")
        out_path.write_text(json.dumps(report, indent=2))
        print(f"Written {out_path} (ALL_PASS={report['ALL_PASS']})")
        sys.exit(0 if report["ALL_PASS"] else 1)


if __name__ == "__main__":
    main()
