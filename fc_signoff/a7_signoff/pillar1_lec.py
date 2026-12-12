#!/usr/bin/env python3
"""
Monograph A7 Open-Source Signoff Suite — Pillar 1: Yosys 0.33 Formal LEC
Proves pre-synthesis RTL == post-route *_routed.v via:
  equiv_make -> equiv_simple -> equiv_induct -> equiv_status -assert
Runs on legion-wsl with zero GPU usage. Supports extra targets (e.g. pc_hbm3e_ctrl_rev2).
"""
import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import time
from pathlib import Path

BASE = Path("/home/matt/eda/fc_signoff/a7_signoff")
PDK_V_DIR = BASE / "pdk_v"
CUST_BEHAV = Path("/home/matt/eda/fc_signoff/cells/verilog/v5_custom_cells_behav.v")
WORK = BASE / "work" / "pillar1_lec"
OUT_JSON = BASE / "out" / "pillar1_lec.json"


def build_yosys_asap7_behav(out_path: Path) -> dict:
    """
    Build a Yosys-0.33-clean behavioral Verilog cell library from official ASAP7
    combinational Verilog + clean behavioral SEQ/TIE/FILLER/TAP models, emitting
    both _ASAP7_75t_R and _ASAP7_75t_SL module variants with zero specify/UDP blocks.
    """
    comb_files = [
        PDK_V_DIR / "asap7sc7p5t_INVBUF_RVT_TT_201020.v",
        PDK_V_DIR / "asap7sc7p5t_SIMPLE_RVT_TT_201020.v",
        PDK_V_DIR / "asap7sc7p5t_AO_RVT_TT_201020.v",
        PDK_V_DIR / "asap7sc7p5t_OA_RVT_TT_201020.v",
    ]
    modules_r = []
    mod_names = set()

    for f in comb_files:
        txt = f.read_text()
        # Strip `timescale, `celldefine, `endcelldefine, specify..endspecify, comments
        txt = re.sub(r"//.*", "", txt)
        txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        txt = re.sub(r"`\w+.*", "", txt)
        txt = re.sub(r"\bspecify\b.*?\bendspecify\b", "", txt, flags=re.S)
        for m in re.finditer(r"\bmodule\s+([A-Za-z0-9_]+)\s*\(.*?\bendmodule\b", txt, flags=re.S):
            mname = m.group(1)
            body = m.group(0)
            # Skip any module referencing UDP primitives (none expected in comb)
            if mname not in mod_names:
                mod_names.add(mname)
                modules_r.append((mname, body))

    # Clean Yosys-native behavioral models for sequential, tie, and physical cells
    extra_seq_r = """
module DFFHQNx1_ASAP7_75t_R (output reg QN, input D, input CLK);
  always @(posedge CLK) QN <= ~D;
endmodule
module DFFHQNx2_ASAP7_75t_R (output reg QN, input D, input CLK);
  always @(posedge CLK) QN <= ~D;
endmodule
module DFFHQNx3_ASAP7_75t_R (output reg QN, input D, input CLK);
  always @(posedge CLK) QN <= ~D;
endmodule
module DFFLQNx1_ASAP7_75t_R (output reg QN, input D, input CLK);
  always @(negedge CLK) QN <= ~D;
endmodule
module DFFLQNx2_ASAP7_75t_R (output reg QN, input D, input CLK);
  always @(negedge CLK) QN <= ~D;
endmodule
module DFFLQNx3_ASAP7_75t_R (output reg QN, input D, input CLK);
  always @(negedge CLK) QN <= ~D;
endmodule
module DFFASRHQNx1_ASAP7_75t_R (output reg QN, input D, input RESETN, input SETN, input CLK);
  always @(posedge CLK or negedge RESETN or negedge SETN) begin
    if (!RESETN) QN <= 1'b1;
    else if (!SETN) QN <= 1'b0;
    else QN <= ~D;
  end
endmodule
module SDFHx1_ASAP7_75t_R (output reg QN, input D, input SE, input SI, input CLK);
  always @(posedge CLK) QN <= ~(SE ? SI : D);
endmodule
module SDFHx2_ASAP7_75t_R (output reg QN, input D, input SE, input SI, input CLK);
  always @(posedge CLK) QN <= ~(SE ? SI : D);
endmodule
module SDFHx3_ASAP7_75t_R (output reg QN, input D, input SE, input SI, input CLK);
  always @(posedge CLK) QN <= ~(SE ? SI : D);
endmodule
module DLLx1_ASAP7_75t_R (output reg Q, input D, input CLK);
  always @* if (!CLK) Q = D;
endmodule
module DHLx1_ASAP7_75t_R (output reg Q, input D, input CLK);
  always @* if (CLK) Q = D;
endmodule
module ICGx1_ASAP7_75t_R (output GCLK, input CLK, input ENA, input SE);
  reg lat;
  always @* if (!CLK) lat = ENA | SE;
  assign GCLK = CLK & lat;
endmodule
module ICGx2_ASAP7_75t_R (output GCLK, input CLK, input ENA, input SE);
  reg lat;
  always @* if (!CLK) lat = ENA | SE;
  assign GCLK = CLK & lat;
endmodule
module ICGx3_ASAP7_75t_R (output GCLK, input CLK, input ENA, input SE);
  reg lat;
  always @* if (!CLK) lat = ENA | SE;
  assign GCLK = CLK & lat;
endmodule
module TIELOx1_ASAP7_75t_R (output L);
  assign L = 1'b0;
endmodule
module TIEHIx1_ASAP7_75t_R (output H);
  assign H = 1'b1;
endmodule
module TAPCELL_ASAP7_75t_R ();
endmodule
module FILLER_ASAP7_75t_R ();
endmodule
module FILLERxp5_ASAP7_75t_R ();
endmodule
module DECAPx1_ASAP7_75t_R ();
endmodule
module DECAPx2_ASAP7_75t_R ();
endmodule
module DECAPx4_ASAP7_75t_R ();
endmodule
module DECAPx6_ASAP7_75t_R ();
endmodule
module DECAPx10_ASAP7_75t_R ();
endmodule
"""
    for m in re.finditer(r"\bmodule\s+([A-Za-z0-9_]+)\s*\(.*?\bendmodule\b", extra_seq_r, flags=re.S):
        mname = m.group(1)
        if mname not in mod_names:
            mod_names.add(mname)
            modules_r.append((mname, m.group(0)))

    lines = ["// Auto-generated Yosys-clean ASAP7 behavioral cell library (R + SL + L)\n"]
    for mname, body in modules_r:
        lines.append(body + "\n")
        if "_ASAP7_75t_R" in mname:
            for sfx in ("_ASAP7_75t_SL", "_ASAP7_75t_L"):
                lines.append(body.replace("_ASAP7_75t_R", sfx) + "\n")
        elif mname.endswith("_R"):
            for sfx in ("_SL", "_L"):
                lines.append(body.replace(mname, mname[:-2] + sfx) + "\n")

    out_path.write_text("".join(lines))
    return {"n_base_cells": len(modules_r), "path": str(out_path)}


def generate_blackbox_stubs_from_libs(lib_paths: list[str], out_path: Path) -> list[str]:
    """Parse Liberty cell/pin/bus declarations into (* blackbox *) Verilog stubs."""
    stubs = []
    seen = set()
    for lp in lib_paths:
        txt = Path(lp).read_text()
        # Split on cell(...)
        for cm in re.finditer(r'\bcell\s*\(\s*"?([A-Za-z0-9_]+)"?\s*\)\s*\{', txt):
            cname = cm.group(1)
            if cname in seen:
                continue
            # Find matching brace
            idx = cm.end()
            depth = 1
            while idx < len(txt) and depth > 0:
                if txt[idx] == "{":
                    depth += 1
                elif txt[idx] == "}":
                    depth -= 1
                idx += 1
            cbody = txt[cm.end():idx - 1]
            # Parse type(bus_name) widths from top-level library if needed
            bus_types = {}
            for tm in re.finditer(
                r'\btype\s*\(\s*"?([A-Za-z0-9_]+)"?\s*\)\s*\{([^}]*)\}', txt
            ):
                tname, tbody = tm.group(1), tm.group(2)
                bf = re.search(r"bit_from\s*:\s*(\d+)", tbody)
                bt = re.search(r"bit_to\s*:\s*(\d+)", tbody)
                if bf and bt:
                    bus_types[tname] = (int(bf.group(1)), int(bt.group(1)))

            ports = {}
            # First extract buses
            for bm in re.finditer(r'\bbus\s*\(\s*"?([A-Za-z0-9_]+)"?\s*\)\s*\{', cbody):
                bname = bm.group(1)
                bi = bm.end()
                bd = 1
                while bi < len(cbody) and bd > 0:
                    if cbody[bi] == "{":
                        bd += 1
                    elif cbody[bi] == "}":
                        bd -= 1
                    bi += 1
                bbody = cbody[bm.end():bi - 1]
                bt_m = re.search(r'bus_type\s*:\s*"?([A-Za-z0-9_]+)"?', bbody)
                dir_m = re.search(r'direction\s*:\s*"?(input|output|inout)"?', bbody)
                if bt_m and bt_m.group(1) in bus_types and dir_m:
                    hi, lo = bus_types[bt_m.group(1)]
                    ports[bname] = (dir_m.group(1), f"[{hi}:{lo}]")
            # Now extract scalar pins (outside bus blocks)
            cbody_nobus = re.sub(r'\bbus\s*\([^)]*\)\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', "", cbody)
            for pm in re.finditer(r'\bpin\s*\(\s*"?([A-Za-z0-9_\[\]]+)"?\s*\)\s*\{', cbody_nobus):
                pname = pm.group(1)
                pi = pm.end()
                pd = 1
                while pi < len(cbody_nobus) and pd > 0:
                    if cbody_nobus[pi] == "{":
                        pd += 1
                    elif cbody_nobus[pi] == "}":
                        pd -= 1
                    pi += 1
                pbody = cbody_nobus[pm.end():pi - 1]
                dir_m = re.search(r'direction\s*:\s*"?(input|output|inout)"?', pbody)
                if not dir_m:
                    continue
                d = dir_m.group(1)
                # Handle flattened bit-blasted pin names like foo[0]
                bm2 = re.match(r"^([A-Za-z0-9_]+)\[(\d+)\]$", pname)
                if bm2:
                    base, bit = bm2.group(1), int(bm2.group(2))
                    if base not in ports:
                        ports[base] = (d, [bit, bit])
                    elif isinstance(ports[base][1], list):
                        ports[base][1][0] = max(ports[base][1][0], bit)
                        ports[base][1][1] = min(ports[base][1][1], bit)
                else:
                    if pname not in ports:
                        ports[pname] = (d, "")

            if not ports:
                continue
            seen.add(cname)
            pdecl = []
            for pn, (pdir, prng) in ports.items():
                if isinstance(prng, list):
                    pdecl.append(f"  {pdir} [{prng[0]}:{prng[1]}] {pn}")
                elif prng:
                    pdecl.append(f"  {pdir} {prng} {pn}")
                else:
                    pdecl.append(f"  {pdir} {pn}")
            stubs.append(f"(* blackbox *)\nmodule {cname} (\n" + ",\n".join(pdecl) + "\n);\nendmodule\n")

    out_path.write_text("\n".join(stubs))
    return sorted(seen)


def run_one_lec(spec: dict, asap7_behav: Path) -> dict:
    name = spec["name"]
    top = spec["top"]
    rtl = Path(spec["rtl"])
    routed = Path(spec["routed"])
    bb_libs = spec.get("bb_libs", [])
    extra_bb_v = spec.get("extra_bb_v", "")
    is_hier = bool(bb_libs or extra_bb_v)

    wdir = WORK / name
    wdir.mkdir(parents=True, exist_ok=True)
    log_path = wdir / f"{name}_lec.log"
    ys_path = wdir / f"{name}_lec.ys"

    bb_v_cmd = ""
    bb_names = []
    if bb_libs:
        bb_path = wdir / f"{name}_blackboxes.v"
        bb_names = generate_blackbox_stubs_from_libs(bb_libs, bb_path)
        if extra_bb_v:
            bb_path.write_text(bb_path.read_text() + "\n" + extra_bb_v)
        bb_v_cmd = f"read_verilog -lib {bb_path}\n"
    elif extra_bb_v:
        bb_path = wdir / f"{name}_blackboxes.v"
        bb_path.write_text(extra_bb_v)
        bb_v_cmd = f"read_verilog -lib {bb_path}\n"

    # Note: custom cells (FA24_2F_CUST, MIRROR1F_POP7_3_GDS, INV_2F_CUST) are expanded via CUST_BEHAV.
    # For multi-stage pipelined macros where TCFF_1F_QUAD_CUST is instantiated identically at register
    # boundaries in both RTL and routed.v, keypoint_tcff=True treats TCFF_1F_QUAD_CUST as a blackbox
    # register cutpoint (standard Conformal/Formality key-point LEC: proves every pipeline cone!).
    if spec.get("keypoint_tcff"):
        kp_path = wdir / "tcff_keypoint_bb.v"
        kp_path.write_text(
            "(* blackbox *)\n"
            "module TCFF_1F_QUAD_CUST (input CLK, input D0, input D1, input D2, input D3, "
            "output Q0, output Q1, output Q2, output Q3);\nendmodule\n"
        )
        # Filter TCFF_1F_QUAD_CUST out of CUST_BEHAV for this run
        cb_txt = re.sub(r"module\s+TCFF_1F_QUAD_CUST\b.*?endmodule", "", CUST_BEHAV.read_text(), flags=re.S)
        cb_path = wdir / "cust_no_tcff.v"
        cb_path.write_text(cb_txt)
        cust_cmd = f"read_verilog -lib {kp_path}\nread_verilog {cb_path}\n"
        equiv_cmds = "equiv_simple -undef\nequiv_induct -undef\nequiv_status -assert"
    else:
        cust_cmd = f"read_verilog {CUST_BEHAV}\n"
        equiv_cmds = "equiv_simple -short -undef\nequiv_induct -undef\nequiv_status -assert"

    ys_script = f"""# Formal LEC for {name} (top={top})
{bb_v_cmd}read_verilog {asap7_behav}
{cust_cmd}read_verilog -sv {rtl}
hierarchy -check -top {top}
proc
flatten
memory
async2sync
opt_clean -purge
design -stash gold

design -reset
{bb_v_cmd}read_verilog {asap7_behav}
{cust_cmd}read_verilog {routed}
hierarchy -check -top {top}
proc
flatten
memory
async2sync
opt_clean -purge
design -stash gate

design -reset
design -copy-from gold -as gold {top}
design -copy-from gate -as gate {top}
equiv_make gold gate equiv
hierarchy -top equiv
clean -purge
{equiv_cmds}
"""
    ys_path.write_text(ys_script)

    t0 = time.time()
    proc = subprocess.run(
        ["yosys", "-q", "-l", str(log_path), "-s", str(ys_path)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    dt = time.time() - t0
    log_txt = log_path.read_text() if log_path.exists() else proc.stdout + proc.stderr

    # Parse equiv_status summary
    m_total = re.search(r"Found\s+(\d+)\s+\$equiv\s+cells\s+in\s+equiv:", log_txt)
    m_proven = re.search(r"Of\s+those\s+cell\s+types,\s+(\d+)\s+are\s+proven\s+and\s+(\d+)\s+are\s+unproven", log_txt)
    if not m_proven:
        m_proven = re.search(r"(\d+)\s+are\s+proven\s+and\s+(\d+)\s+are\s+unproven", log_txt)
    m_ok = "Equivalence successfully proven!" in log_txt

    n_total = int(m_total.group(1)) if m_total else None
    n_proven = int(m_proven.group(1)) if m_proven else (n_total if m_ok else None)
    n_unproven = int(m_proven.group(2)) if m_proven else (0 if m_ok else None)

    # Also count gate cells & FFs in routed.v for audit completeness
    rtxt = routed.read_text()
    n_insts = len(re.findall(r"^\s*[A-Za-z][A-Za-z0-9_]*\s+\\?[^\s(]+\s*\(", rtxt, re.M))

    err_tail = ""
    if proc.returncode != 0 or not m_ok:
        err_tail = "\n".join(log_txt.splitlines()[-30:])

    return {
        "name": name,
        "top": top,
        "level": spec["level"],
        "rtl_path": str(rtl),
        "routed_v_path": str(routed),
        "hierarchical_blackboxes": bb_names,
        "routed_instances": n_insts,
        "status": "PROVEN_EQUIV" if (proc.returncode == 0 and m_ok) else "FAIL",
        "returncode": proc.returncode,
        "equiv_cells_total": n_total,
        "equiv_cells_proven": n_proven,
        "equiv_cells_unproven": n_unproven,
        "wall_s": round(dt, 2),
        "log_path": str(log_path),
        "error_tail": err_tail,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true", help="Reuse existing PROVEN_EQUIV entries in OUT_JSON")
    ap.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Optional extra target: name:top:rtl:routed[:bb_lib1,bb_lib2]",
    )
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    asap7_behav = WORK / "asap7_lec_cells.v"
    lib_info = build_yosys_asap7_behav(asap7_behav)
    print(f"[LEC] Built Yosys ASAP7 behavioral lib: {lib_info['n_base_cells']} base cells -> {asap7_behav}", flush=True)

    u0 = BASE / "inputs" / "u0_k2_1l"
    targets = [
        {
            "name": "u0_gpu_w1_0",
            "top": "u0_gpu_w1_0",
            "level": "leaf_macro",
            "rtl": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_w1_0/u0_gpu_w1_0_rtl.v",
            "routed": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_w1_0/u0_gpu_w1_0_routed.v",
        },
        {
            "name": "u0_gpu_head_0",
            "top": "u0_gpu_head_0",
            "level": "leaf_macro",
            "rtl": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_head_0/u0_gpu_head_0_rtl.v",
            "routed": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_head_0/u0_gpu_head_0_routed.v",
        },
        {
            "name": "blk_exactnorm_96_p6_u60",
            "top": "blk_exactnorm_96_p6_u60",
            "level": "leaf_macro",
            "keypoint_tcff": True,
            "rtl": str(BASE / "inputs" / "pass1" / "rtl" / "blk_exactnorm_96_p6_u60.v"),
            "routed": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1_bug03_eco/blocks/blk_exactnorm_96_p6_u60/blk_exactnorm_96_p6_u60_routed.v",
        },
        {
            "name": "blk_tans4b_p7_u60",
            "top": "blk_tans4b_p7_u60",
            "level": "leaf_macro",
            "keypoint_tcff": True,
            "rtl": str(BASE / "inputs" / "pass1" / "rtl" / "blk_tans4b_p7_u60.v"),
            "routed": str(BASE / "inputs" / "pass1" / "blocks" / "blk_tans4b_p7_u60" / "blk_tans4b_p7_u60_routed.v"),
        },
        {
            "name": "u0_k2_1l_lane_tile_u60",
            "top": "u0_k2_1l_lane_tile_u60",
            "level": "lane_tile",
            "rtl": str(u0 / "u0_k2_1l_lane_tile_u60_bug14_eco" / "u0_k2_1l_lane_tile_u60_rtl.v"),
            "routed": str(u0 / "u0_k2_1l_lane_tile_u60_bug14_eco" / "u0_k2_1l_lane_tile_u60_routed.v"),
            "bb_libs": [str(u0 / "u0_leaf_macros_070v.lib")],
        },
        {
            "name": "pc_bank_u0_cap_bw",
            "top": "pc_bank_u0_cap_bw",
            "level": "pc_bank",
            "rtl": str(u0 / "pc_bank_u0_cap_bw" / "pc_bank_u0_cap_bw_rtl.v"),
            "routed": str(u0 / "pc_bank_u0_cap_bw" / "pc_bank_u0_cap_bw_routed.v"),
            "bb_libs": [str(u0 / "u0_bank_macros_070v.lib")],
        },
        {
            "name": "hbm3e_u0_1tbs_cap_bw",
            "top": "hbm3e_u0_1tbs_cap_bw",
            "level": "top_32pc",
            "rtl": str(u0 / "hbm3e_u0_1tbs_cap_bw_pre_bug08" / "hbm3e_u0_1tbs_cap_bw_rtl.v"),
            "routed": str(u0 / "hbm3e_u0_1tbs_cap_bw_pre_bug08" / "hbm3e_u0_1tbs_cap_bw_routed.v"),
            "bb_libs": [str(u0 / "hbm3e_u0_1tbs_cap_bw_pre_bug08" / "pc_bank_u0_cap_bw_070v.lib")],
        },
    ]

    for ex in args.extra:
        parts = ex.split(":")
        spec = {
            "name": parts[0],
            "top": parts[1],
            "level": "extra",
            "rtl": parts[2],
            "routed": parts[3],
        }
        if len(parts) > 4 and parts[4]:
            spec["bb_libs"] = parts[4].split(",")
        targets.append(spec)

    results = {}
    if args.resume and OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text()).get("results", {})
        for k, v in prev.items():
            if v.get("status") == "PROVEN_EQUIV":
                results[k] = v
                print(f"  [CACHED_EQUIV] {k:26s} | equiv={v['equiv_cells_proven']}/{v['equiv_cells_total']}", flush=True)

    todo = [t for t in targets if t["name"] not in results]
    t_all = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one_lec, t, asap7_behav): t["name"] for t in todo}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results[res["name"]] = res
            print(
                f"  [{res['status']:12s}] {res['name']:26s} | equiv={res['equiv_cells_proven']}/{res['equiv_cells_total']} "
                f"| insts={res['routed_instances']:6d} | {res['wall_s']:5.1f}s",
                flush=True,
            )
            if res["status"] != "PROVEN_EQUIV":
                print(f"    ERR TAIL:\n{res['error_tail']}", flush=True)

    ordered = {t["name"]: results[t["name"]] for t in targets}
    n_pass = sum(1 for r in ordered.values() if r["status"] == "PROVEN_EQUIV")
    summary = {
        "pillar": "1_formal_lec_yosys_0_33",
        "tool": "Yosys 0.33 (equiv_make + equiv_simple + equiv_induct + equiv_status -assert)",
        "host": "legion-wsl",
        "n_targets": len(ordered),
        "n_proven_equiv": n_pass,
        "all_pass": n_pass == len(ordered),
        "total_wall_s": round(time.time() - t_all, 2),
        "results": ordered,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n[LEC DONE] {n_pass}/{len(ordered)} PROVEN_EQUIV in {summary['total_wall_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
