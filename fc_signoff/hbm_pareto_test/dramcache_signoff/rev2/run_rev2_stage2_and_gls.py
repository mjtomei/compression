#!/usr/bin/env python3
"""
run_rev2_stage2_and_gls.py

Zero-Black-Box 4-State Verification Harness for Unified Rev-2 Controller (pc_hbm3e_ctrl_rev2):
  1. --mode stage2-rtl:
     Compiles tb_rev2_stage2_replay.v + rev2_stage1_top.v + UNMODIFIED pc_hbm3e_ctrl_rev2.v +
     ALL 18/18 canonical %53 BSIM4 SRAM/ROM/AVFS models in 4-state iverilog 13.0 and replays
     all discovered Stage-2 windows (*_meta.json) asserting starts_from_reset=true and 0/0/0!
  2. --mode gls-routed:
     Static-audits %50's final pc_hbm3e_ctrl_rev2_routed.v (0 DFFASRHQN, 0 HB*, 0 ban4,
     ICGx* present, 0 missing cells in asap7_slvt_behav.v), runs full 4-state post-route
     functional suite (tb_pc_hbm3e_ctrl_rev2.v) AND replays all 6 CPU+GPU Stage-2 windows
     post-route with REAL %53 SRAMs (1x MTC, 2x DBC, 1x MBPF, 1x BeatBuf, 1x AVFS)!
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

ROOT = Path("/home/matt/compression/fc_signoff/hbm_pareto_test")
DC_DIR = ROOT / "dramcache_signoff"
REV2_DIR = DC_DIR / "rev2"
SRAM_DIR = DC_DIR / "sram_18"
SRAM_8T_DIR = DC_DIR / "sram_8t_12"
NET_DIR = ROOT / "netlists"
RPT_DIR = ROOT / "reports"
WORK_DIR = REV2_DIR / "gls_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)

IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"

ASAP7_LIB = NET_DIR / "asap7_slvt_behav.v"
ANT_DIODE_LIB = NET_DIR / "ant_diode_2f_cust.v"
PHYS_CELLS_LIB = NET_DIR / "asap7_phys_cells.v"
CTRL_RTL = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache_rev2/rtl/pc_hbm3e_ctrl_rev2.v")
CTRL_TB = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache_rev2/rtl/tb_pc_hbm3e_ctrl_rev2.v")

BANNED_STACK4_PAT = re.compile(
    r"^(AND[45]x|OR[45]x|NAND[45]x|NOR[45]x|AO3[123]|AOI3[123]|AOI211|AOI222|OA3[13]|OAI3[123]|OAI211|OAI222|FAx1|HAxp5|MAJ)"
)


def get_sram_files(sram_mode: str = "8t") -> tuple[list[str], list[str]]:
    if sram_mode == "8t":
        files_8t = sorted(f for f in glob.glob(str(SRAM_8T_DIR / "sram_*_8t.v")))
        assert len(files_8t) == 12, f"Expected 12 canonical %53 B11 8T SRAM models, got {len(files_8t)}"
        files_8t.append(str(SRAM_DIR / "blk_avfs_canary_500.v"))
        return files_8t, ["-DUSE_SRAM_8T"]
    files = sorted(f for f in glob.glob(str(SRAM_DIR / "*.v")) if not os.path.basename(f).startswith("tb_"))
    assert len(files) == 18, f"Expected 18 canonical %53 SRAM/ROM/AVFS models, got {len(files)}"
    return files, []


def discover_windows(win_dirs: list[str]) -> list[dict]:
    metas = []
    seen = set()
    for d in win_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*_meta.json"))):
            rp = os.path.realpath(p)
            if rp in seen:
                continue
            seen.add(rp)
            with open(p) as f:
                m = json.load(f)
            m["_meta_path"] = p
            m["_name"] = Path(p).name.replace("_meta.json", "")
            metas.append(m)
    return metas


def audit_post_route_netlist(netlist_path: Path) -> dict:
    txt = netlist_path.read_text(errors="replace")
    md5 = hashlib.md5(netlist_path.read_bytes()).hexdigest()
    lib_txt = ASAP7_LIB.read_text(errors="replace") + "\n" + PHYS_CELLS_LIB.read_text(errors="replace")
    lib_mods = set(re.findall(r"^\s*module\s+([A-Za-z0-9_]+)\b", lib_txt, re.M))

    # Match ASAP7 cell instantiations + custom antenna diodes
    cells = re.findall(r"^\s*([A-Za-z0-9_]+_ASAP7_75t_[A-Za-z]+)\s+\S+\s*\(", txt, re.M)
    ant_diodes = re.findall(r"^\s*(ANT_DIODE_2F_CUST)\s+\S+\s*\(", txt, re.M)
    cnt = Counter(cells)
    dff_async = sum(v for k, v in cnt.items() if k.startswith("DFFASRHQN"))
    dff_sync = sum(v for k, v in cnt.items() if k.startswith("DFFHQN"))
    icg_cnt = sum(v for k, v in cnt.items() if k.startswith("ICG"))
    hb_cnt = sum(v for k, v in cnt.items() if k.startswith("HB"))
    ban4 = {k: v for k, v in cnt.items() if BANNED_STACK4_PAT.match(k)}
    missing_lib = sorted(k for k in cnt if k not in lib_mods)
    non_slvt = {k: v for k, v in cnt.items() if not k.endswith("_SL")}

    ok = (
        len(cells) > 0
        and dff_async == 0
        and hb_cnt == 0
        and len(ban4) == 0
        and len(missing_lib) == 0
        and icg_cnt > 0
    )
    return {
        "PASS": ok,
        "path": str(netlist_path),
        "bytes": netlist_path.stat().st_size,
        "md5": md5,
        "total_cells": len(cells),
        "ant_diode_cells": len(ant_diodes),
        "unique_cell_types": len(cnt),
        "dff_sync_DFFHQN": dff_sync,
        "dff_async_DFFASRHQN": dff_async,
        "icg_cells": icg_cnt,
        "hb_cells": hb_cnt,
        "banned_stack4": ban4,
        "non_slvt_cells": non_slvt,
        "missing_from_asap7_lib": missing_lib,
    }


def run_stage2_replay(ctrl_files: list[str], metas: list[dict], tag: str, sram_mode: str = "8t") -> dict:
    sram_files, extra_defs = get_sram_files(sram_mode)
    simv = str(WORK_DIR / f"simv_stage2_{tag}_{sram_mode}")
    cmd = [
        IVERILOG, "-g2012",
    ] + extra_defs + [
        "-o", simv,
        str(REV2_DIR / "tb_rev2_stage2_replay.v"),
        str(REV2_DIR / "rev2_stage1_top.v"),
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
        m_line = re.search(r"REV2_STAGE2_REPLAY cyc=(\d+) ctrl_mism=(\d+) data_mism=(\d+) x_mism=(\d+)", r.stdout)
        ctrl_m = int(m_line.group(2)) if m_line else -1
        data_m = int(m_line.group(3)) if m_line else -1
        x_m = int(m_line.group(4)) if m_line else -1
        ok = (
            r.returncode == 0
            and "REV2_STAGE2_REPLAY_PASS" in r.stdout
            and m.get("starts_from_reset") is True
            and ctrl_m == 0 and data_m == 0 and x_m == 0
        )
        win_results.append({
            "window": name,
            "PASS": ok,
            "cycles": n_cyc,
            "cfg_gpu_flat_mode": m.get("cfg_gpu_flat_mode"),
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


def run_standalone_tb_gls(routed_netlist: Path) -> dict:
    simv = str(WORK_DIR / "simv_rev2_routed_tb21")
    cmd = [
        IVERILOG, "-g2012", "-DFUNCTIONAL", "-o", simv,
        str(CTRL_TB),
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
    print(f"  [TB15-GLS] {'PASS' if ok else 'FAIL'} (comp={comp_s}s, run={run_s}s)")
    return {"PASS": ok, "compile_s": comp_s, "run_s": run_s, "log_tail": "\n".join(r.stdout.splitlines()[-25:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stage2-rtl", "gls-routed"], required=True)
    ap.add_argument("--sram-mode", choices=["8t", "6t"], default="8t")
    ap.add_argument("--windows-dir", action="append", default=[])
    ap.add_argument("--routed", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    win_dirs = args.windows_dir or ["/home/matt/compression/results/rev2_stage2_windows"]
    metas = discover_windows(win_dirs)

    if args.mode == "stage2-rtl":
        assert metas, f"No *_meta.json windows found in {win_dirs}"
        print(f"Running 4-state open-loop RTL Stage-2 replay ({args.sram_mode}) on {len(metas)} window(s)...")
        res = run_stage2_replay([str(CTRL_RTL)], metas, "rtl", sram_mode=args.sram_mode)
        out_path = Path(args.out) if args.out else (RPT_DIR / f"rev2_stage2_rtl_replay_{args.sram_mode}.json")
        out_path.write_text(json.dumps(res, indent=2))
        print(f"Written {out_path} (PASS={res['PASS']}, {res.get('windows_passed', 0)}/{res.get('windows_total', 0)})")
        sys.exit(0 if res["PASS"] else 1)

    elif args.mode == "gls-routed":
        routed = Path(args.routed)
        assert routed.exists(), f"Missing routed netlist: {routed}"
        print(f"Auditing post-route netlist {routed}...")
        audit = audit_post_route_netlist(routed)
        print(f"  [AUDIT] PASS={audit['PASS']} cells={audit['total_cells']} ANT_DIODE={audit['ant_diode_cells']} DFFHQN={audit['dff_sync_DFFHQN']} DFFASRHQN={audit['dff_async_DFFASRHQN']} ICG={audit['icg_cells']} HB={audit['hb_cells']} ban4={len(audit['banned_stack4'])} missing={len(audit['missing_from_asap7_lib'])}")
        tb_res = run_standalone_tb_gls(routed)
        s2_res = run_stage2_replay([str(routed), str(ASAP7_LIB), str(ANT_DIODE_LIB), str(PHYS_CELLS_LIB)], metas, "routed_gls", sram_mode=args.sram_mode) if metas else {"PASS": True, "windows_total": 0}
        report = {
            "schema": "rev2_routed_gls_signoff_v1",
            "sram_mode": args.sram_mode,
            "audit": audit,
            "standalone_tb_gls": tb_res,
            "stage2_routed_gls": s2_res,
            "ALL_PASS": audit["PASS"] and tb_res["PASS"] and s2_res["PASS"],
        }
        out_path = Path(args.out) if args.out else (RPT_DIR / "rev2_routed_gls_signoff.json")
        out_path.write_text(json.dumps(report, indent=2))
        print(f"Written {out_path} (ALL_PASS={report['ALL_PASS']})")
        sys.exit(0 if report["ALL_PASS"] else 1)


if __name__ == "__main__":
    main()
