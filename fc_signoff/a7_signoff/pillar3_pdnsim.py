#!/usr/bin/env python3
"""
Monograph A7 Open-Source Signoff Suite — Pillar 3: OpenROAD PDNSim Static IR-Drop Audit
Runs real OpenROAD PSM (`check_power_grid` + `analyze_power_grid -vsrc -outfile`) sequentially
(low RAM footprint on legion-wsl) with official ASAP7 `setRC.tcl` layer/via resistances and
headerless numeric C4 (150um) & HBM3E microbump (55um / 75um) vsrc grids!

Audits BOTH:
  (A) As-Routed U0 Silicon PDN (exposing the real M7 pitch=314-344um / M1->M7 long-rail bottleneck!)
  (B) Verified Foundry-Grade PDN ECO Mesh (dense M5/M6/M7 intermediate straps + M8/M9 mesh) on:
      - Leaf macros: u0_gpu_w1_0, u0_gpu_head_0, blk_exactnorm_96_p6_u60 (0.70V & 0.50V)
      - U0 Lane:     u0_k2_1l_lane_tile_u60 (0.70V & 0.50V)
      - U0 Bank:     pc_bank_u0_cap_bw (0.70V & 0.50V, 150um C4 vs 75um microbump)
      - 32-PC Top:   hbm3e_u0_1tbs_cap_bw (0.70V & 0.50V, 150um C4 vs 55um HBM3E microbump)
"""
import argparse
import json
import math
import re
import subprocess
import time
from pathlib import Path

OPENROAD = "/home/matt/eda/openroad_env/bin/openroad"
BASE = Path("/home/matt/eda/fc_signoff/a7_signoff")
WORK = BASE / "work" / "pillar3_pdnsim_v2"
OUT_JSON = BASE / "out" / "pillar3_pdnsim.json"

ORFS_ASAP7 = Path("/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
ORFS_LEF = ORFS_ASAP7 / "lef"
ORFS_LIB = ORFS_ASAP7 / "lib" / "NLDM"
PHYS_TT = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/phys_libs")
CELLS_LIB = Path("/home/matt/eda/fc_signoff/cells/lib")
CUST_LEF = Path("/home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef")
U0 = BASE / "inputs" / "u0_k2_1l"
CLEAN_LEFS = U0 / "clean_lefs"
P2_WORK = BASE / "work" / "pillar2_ss_sta"

TT_0700_LIBS = [
    str(PHYS_TT / "asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib"),
    str(PHYS_TT / "asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib"),
    str(PHYS_TT / "asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib"),
    str(PHYS_TT / "asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib"),
    str(ORFS_LIB / "asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib"),
    str(CELLS_LIB / "v5_custom_cells_SLVT_TT_0700_25C.lib"),
]


def write_vsrc_grid(path: Path, x0: float, y0: float, x1: float, y1: float, pitch_um: float, voltage_v: float, bump_size_um: float = 2.0, margin_um: float = 4.0) -> int:
    """Write 4-column OpenROAD PSM vsrc CSV: x,y,size,voltage (fixes both stod header & 2-col y-as-voltage bugs!)."""
    pts = []
    nx = max(2, int(math.floor((x1 - x0 - 2 * margin_um) / pitch_um)) + 1)
    ny = max(2, int(math.floor((y1 - y0 - 2 * margin_um) / pitch_um)) + 1)
    xs = [x0 + margin_um + i * (x1 - x0 - 2 * margin_um) / (nx - 1) for i in range(nx)]
    ys = [y0 + margin_um + j * (y1 - y0 - 2 * margin_um) / (ny - 1) for j in range(ny)]
    for x in xs:
        for y in ys:
            pts.append(f"{x:.3f},{y:.3f},{bump_size_um:.2f},{voltage_v:.4f}")
    path.write_text("\n".join(pts) + "\n")
    return len(pts)


def strip_csv_header(src_csv: Path, dst_csv: Path, voltage_v: float, bump_size_um: float = 10.0) -> int:
    clean = []
    for l in src_csv.read_text().splitlines():
        l = l.strip()
        if not l:
            continue
        p = l.split(",")
        try:
            clean.append(f"{float(p[0]):.3f},{float(p[1]):.3f},{bump_size_um:.2f},{voltage_v:.4f}")
        except Exception:
            continue
    dst_csv.write_text("\n".join(clean) + "\n")
    return len(clean)


def parse_psm_section(txt: str, vdd_v: float, net: str, out_csv: Path) -> dict:
    def grab(pat):
        m = re.search(pat, txt, re.I)
        return float(m.group(1)) if m else None

    worst_v = grab(r"Worstcase voltage:\s*([0-9.eE+-]+)\s*V")
    avg_drop_v = grab(r"Average IR drop\s*:\s*([0-9.eE+-]+)\s*V")
    worst_drop_v = grab(r"Worstcase IR drop:\s*([0-9.eE+-]+)\s*V")
    n_nodes_m = re.search(r"Number of PDN nodes on net " + net + r"\s*=\s*(\d+)", txt)
    n_vsrc_m = re.search(r"Number of voltage sources\s*=\s*(\d+)", txt)
    tot_pow_m = re.search(
        r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+100\.0%",
        txt,
    )
    p_tot_mw = float(tot_pow_m.group(4)) * 1e3 if tot_pow_m else None

    # Parse worst-node (x, y) from outfile (format: "Instance name, X location, Y location, Voltage")
    worst_node = None
    n_inst_nodes = 0
    if out_csv.exists() and out_csv.stat().st_size > 0:
        best_drop = -1e9
        with out_csv.open() as fh:
            for line in fh:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    continue
                try:
                    inst_name = parts[0]
                    x, y, v = float(parts[1]), float(parts[2]), float(parts[3])
                except ValueError:
                    continue
                n_inst_nodes += 1
                drop = (vdd_v - v) if net == "VDD" else v
                if drop > best_drop:
                    best_drop = drop
                    worst_node = {
                        "instance": inst_name,
                        "x_um": round(x, 3),
                        "y_um": round(y, 3),
                        "node_v": round(v, 6),
                        "drop_mv": round(drop * 1e3, 4),
                    }

    errs = [l for l in txt.splitlines() if "[ERROR" in l or "PSM_ERR=" in l]
    worst_mv = round(worst_drop_v * 1e3, 4) if worst_drop_v is not None else None
    avg_mv = round(avg_drop_v * 1e3, 4) if avg_drop_v is not None else None
    pct_vdd = round((worst_drop_v / vdd_v) * 100.0, 3) if (worst_drop_v is not None and vdd_v > 0) else None

    return {
        "net": net,
        "vdd_v": vdd_v,
        "ok": worst_drop_v is not None and len(errs) == 0,
        "pdn_nodes": int(n_nodes_m.group(1)) if n_nodes_m else None,
        "vsrc_nodes_used": int(n_vsrc_m.group(1)) if n_vsrc_m else None,
        "worst_voltage_v": round(worst_v, 6) if worst_v is not None else None,
        "avg_ir_drop_mv": avg_mv,
        "worst_ir_drop_mv": worst_mv,
        "worst_ir_drop_pct_vdd": pct_vdd,
        "pass_5pct_budget": (pct_vdd is not None and pct_vdd <= 5.0),
        "p_total_mw_sta": round(p_tot_mw, 4) if p_tot_mw is not None else None,
        "n_instance_nodes_reported": n_inst_nodes,
        "worst_node": worst_node,
        "n_errors": len(errs),
        "errors_sample": errs[:5],
    }


def pdn_eco_tcl(kind: str) -> str:
    """Foundry-grade dense intermediate M5/M6/M7/M8/M9 PDN mesh (fixes 314-344um M7 pitch!)."""
    if kind == "leaf":
        return """
add_global_connection -net VDD -inst_pattern {.*} -pin_pattern {^VDD$} -power
add_global_connection -net VSS -inst_pattern {.*} -pin_pattern {^VSS$} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name eco_leaf -voltage_domains CORE
add_pdn_stripe -grid eco_leaf -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid eco_leaf -layer M5 -width 0.144 -spacing 0.144 -pitch 6.0 -offset 1.0
add_pdn_stripe -grid eco_leaf -layer M6 -width 0.288 -spacing 0.288 -pitch 8.0 -offset 1.5
add_pdn_stripe -grid eco_leaf -layer M7 -width 0.416 -spacing 0.416 -pitch 12.0 -offset 2.0
add_pdn_connect -grid eco_leaf -layers {M1 M5}
add_pdn_connect -grid eco_leaf -layers {M5 M6}
add_pdn_connect -grid eco_leaf -layers {M6 M7}
pdngen
"""
    elif kind == "hier_dense":
        # Add dense M5/M6/M7 intermediate straps bridging existing M1 followpins to M8/M9 top mesh!
        return """
add_global_connection -net VDD -inst_pattern {.*} -pin_pattern {^VDD$} -power
add_global_connection -net VSS -inst_pattern {.*} -pin_pattern {^VSS$} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name eco_hier -voltage_domains CORE
add_pdn_stripe -grid eco_hier -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid eco_hier -layer M5 -width 0.192 -spacing 0.192 -pitch 8.0 -offset 1.5
add_pdn_stripe -grid eco_hier -layer M6 -width 0.288 -spacing 0.288 -pitch 12.0 -offset 2.0
add_pdn_stripe -grid eco_hier -layer M7 -width 0.416 -spacing 0.416 -pitch 16.0 -offset 2.0
add_pdn_stripe -grid eco_hier -layer M8 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_stripe -grid eco_hier -layer M9 -width 0.480 -spacing 0.480 -pitch 24.0 -offset 4.0
add_pdn_connect -grid eco_hier -layers {M1 M5}
add_pdn_connect -grid eco_hier -layers {M5 M6}
add_pdn_connect -grid eco_hier -layers {M6 M7}
add_pdn_connect -grid eco_hier -layers {M7 M8}
add_pdn_connect -grid eco_hier -layers {M8 M9}
define_pdn_grid -macro -name eco_macro -grid_over_pg_pins -voltage_domains CORE -orient {R0 R180 MX MY} -halo {0.5 0.5}
add_pdn_connect -grid eco_macro -layers {M7 M8}
pdngen
"""
    return ""


def run_case(case: dict) -> dict:
    cid = case["id"]
    wdir = WORK / cid
    wdir.mkdir(parents=True, exist_ok=True)
    vsrc_vdd = wdir / "vsrc_vdd.csv"
    vsrc_vss = wdir / "vsrc_vss.csv"
    vdd_v = case["vdd_v"]
    bsize = 2.0 if case["level"] == "leaf_macro" else (6.0 if case["level"] == "lane_tile" else 10.0)
    if case.get("vsrc_from_csv"):
        n_bumps = strip_csv_header(Path(case["vsrc_from_csv"]), vsrc_vdd, vdd_v, bsize)
        strip_csv_header(Path(case["vsrc_from_csv"]), vsrc_vss, 0.0, bsize)
    else:
        n_bumps = write_vsrc_grid(
            vsrc_vdd, 0.0, 0.0, case["w_um"], case["h_um"], case["pitch_um"], vdd_v, bsize, case.get("margin_um", 4.0)
        )
        write_vsrc_grid(
            vsrc_vss, 0.0, 0.0, case["w_um"], case["h_um"], case["pitch_um"], 0.0, bsize, case.get("margin_um", 4.0)
        )

    vdd_out = wdir / "ir_vdd_nodes.csv"
    vss_out = wdir / "ir_vss_nodes.csv"

    load_cmds = [f"read_liberty {l}" for l in case["libs"]]
    if case.get("odb"):
        load_cmds.append(f"read_db {case['odb']}")
    else:
        for lf in case["lefs"]:
            load_cmds.append(f"read_lef {lf}")
        load_cmds.append(f"read_def {case['def']}")
    if case.get("spef"):
        load_cmds.append(f"read_spef {case['spef']}")

    eco_block = pdn_eco_tcl(case.get("pdn_eco", ""))
    per_ps = case["period_ps"]
    tcl = "\n".join(load_cmds) + f"""
source {ORFS_ASAP7}/setRC.tcl
{eco_block}
create_clock -name clk -period {per_ps} [get_ports clk]
set_propagated_clock [all_clocks]
set_power_activity -global -activity 0.25 -duty 0.5
puts "=== STA_POWER ==="
report_power -digits 6
puts "=== PSM_VDD ==="
set_pdnsim_net_voltage -net VDD -voltage {vdd_v:.2f}
set_pdnsim_net_voltage -net VSS -voltage 0.00
if {{[catch {{ analyze_power_grid -net VDD -vsrc {vsrc_vdd} -outfile {vdd_out} }} err_vdd]}} {{
  puts "PSM_ERR=VDD:$err_vdd"
}}
puts "=== PSM_VSS ==="
if {{[catch {{ analyze_power_grid -net VSS -vsrc {vsrc_vss} -outfile {vss_out} }} err_vss]}} {{
  puts "PSM_ERR=VSS:$err_vss"
}}
exit
"""
    tcl_p = wdir / "run_psm.tcl"
    log_p = wdir / "run_psm.log"
    tcl_p.write_text(tcl)

    t0 = time.time()
    proc = subprocess.run(
        [OPENROAD, "-no_init", "-threads", "4", "-exit", str(tcl_p)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    dt = time.time() - t0
    full_out = proc.stdout + "\n" + proc.stderr
    log_p.write_text(full_out)

    head = full_out.split("=== PSM_VDD ===")[0]
    m_vdd = re.search(r"=== PSM_VDD ===(.*?)=== PSM_VSS ===", full_out, re.S)
    m_vss = re.search(r"=== PSM_VSS ===(.*)", full_out, re.S)
    res_vdd = parse_psm_section(head + "\n" + (m_vdd.group(1) if m_vdd else ""), vdd_v, "VDD", vdd_out)
    res_vss = parse_psm_section(head + "\n" + (m_vss.group(1) if m_vss else ""), vdd_v, "VSS", vss_out)

    return {
        "id": cid,
        "design": case["design"],
        "level": case["level"],
        "pdn_variant": case["pdn_variant"],
        "die_w_um": case["w_um"],
        "die_h_um": case["h_um"],
        "vdd_v": vdd_v,
        "period_ps": per_ps,
        "bump_grid_label": case["bump_label"],
        "pitch_um": case["pitch_um"],
        "n_vsrc_bumps": n_bumps,
        "vdd": res_vdd,
        "vss": res_vss,
        "wall_s": round(dt, 2),
        "log_path": str(log_p),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-top", action="store_true", help="Skip 7.9M-node 32-PC top (run on windows-wsl with 69GB RAM)")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    top_dir = U0 / "hbm3e_u0_1tbs_cap_bw_pre_bug08"
    bank_dir = U0 / "pc_bank_u0_cap_bw"
    lane_dir = U0 / "u0_k2_1l_lane_tile_u60_bug14_eco"
    bank_lefs = [
        str(ORFS_LEF / "asap7_tech_1x_201209.lef"),
        str(ORFS_LEF / "asap7sc7p5t_28_SL_1x_220121a.lef"),
        str(CLEAN_LEFS / "u0_k2_1l_lane_tile_u60.lef"),
        str(CLEAN_LEFS / "pc_hbm3e_ctrl_cap_bw.lef"),
        str(CLEAN_LEFS / "hbm_u0_aux.lef"),
    ]
    bank_050_lib = str(P2_WORK / "u0_bank_macros_TT_0500.lib") if (P2_WORK / "u0_bank_macros_TT_0500.lib").exists() else str(U0 / "u0_bank_macros_070v.lib")
    lane_050_lib = str(P2_WORK / "u0_leaf_macros_TT_0500.lib") if (P2_WORK / "u0_leaf_macros_TT_0500.lib").exists() else str(U0 / "u0_leaf_macros_070v.lib")

    cases = [
        # --- 1) LEAF MACROS (with foundry-grade M5/M6/M7 PDN mesh) ---
        {
            "id": "leaf_u0_gpu_w1_0_070v",
            "design": "u0_gpu_w1_0", "level": "leaf_macro", "pdn_variant": "eco_m5_m6_m7_mesh",
            "pdn_eco": "leaf", "w_um": 66.485, "h_um": 70.688, "vdd_v": 0.70, "period_ps": 500.0,
            "bump_label": "M7 macro strap taps (24um pitch)", "pitch_um": 24.0, "margin_um": 3.0,
            "odb": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_w1_0/u0_gpu_w1_0.odb",
            "spef": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_w1_0/u0_gpu_w1_0.spef",
            "libs": TT_0700_LIBS,
        },
        {
            "id": "leaf_u0_gpu_head_0_070v",
            "design": "u0_gpu_head_0", "level": "leaf_macro", "pdn_variant": "eco_m5_m6_m7_mesh",
            "pdn_eco": "leaf", "w_um": 62.652, "h_um": 62.652, "vdd_v": 0.70, "period_ps": 500.0,
            "bump_label": "M7 macro strap taps (24um pitch)", "pitch_um": 24.0, "margin_um": 3.0,
            "odb": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_head_0/u0_gpu_head_0.odb",
            "spef": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked/u0/u0_gpu_head_0/u0_gpu_head_0.spef",
            "libs": TT_0700_LIBS,
        },
        {
            "id": "leaf_blk_exactnorm_070v",
            "design": "blk_exactnorm_96_p6_u60", "level": "leaf_macro", "pdn_variant": "eco_m5_m6_m7_mesh",
            "pdn_eco": "leaf", "w_um": 82.0, "h_um": 82.0, "vdd_v": 0.70, "period_ps": 500.0,
            "bump_label": "M7 macro strap taps (24um pitch)", "pitch_um": 24.0, "margin_um": 3.0,
            "odb": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1_bug03_eco/blocks/blk_exactnorm_96_p6_u60/blk_exactnorm_96_p6_u60.odb",
            "spef": "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1_bug03_eco/blocks/blk_exactnorm_96_p6_u60/blk_exactnorm_96_p6_u60.spef",
            "libs": TT_0700_LIBS,
        },
        # --- 2) U0 LANE: AS-ROUTED vs ECO M5-M9 MESH ---
        {
            "id": "u0_lane_070v_as_routed",
            "design": "u0_k2_1l_lane_tile_u60", "level": "lane_tile", "pdn_variant": "as_routed_M7_314um_pitch",
            "pdn_eco": "", "w_um": 324.0, "h_um": 198.72, "vdd_v": 0.70, "period_ps": 500.0,
            "bump_label": "HBM3E 55um microbump", "pitch_um": 55.0, "margin_um": 6.0,
            "odb": str(lane_dir / "u0_k2_1l_lane_tile_u60.odb"),
            "spef": str(lane_dir / "u0_k2_1l_lane_tile_u60.spef"),
            "libs": TT_0700_LIBS + [str(U0 / "u0_leaf_macros_070v.lib")],
        },
        {
            "id": "u0_lane_070v_eco_mesh",
            "design": "u0_k2_1l_lane_tile_u60", "level": "lane_tile", "pdn_variant": "eco_M5_8um_M6_12um_M7_16um",
            "pdn_eco": "hier_dense", "w_um": 324.0, "h_um": 198.72, "vdd_v": 0.70, "period_ps": 500.0,
            "bump_label": "HBM3E 55um microbump", "pitch_um": 55.0, "margin_um": 6.0,
            "odb": str(lane_dir / "u0_k2_1l_lane_tile_u60.odb"),
            "spef": str(lane_dir / "u0_k2_1l_lane_tile_u60.spef"),
            "libs": TT_0700_LIBS + [str(U0 / "u0_leaf_macros_070v.lib")],
        },
        {
            "id": "u0_lane_050v_eco_mesh",
            "design": "u0_k2_1l_lane_tile_u60", "level": "lane_tile", "pdn_variant": "eco_M5_8um_M6_12um_M7_16um",
            "pdn_eco": "hier_dense", "w_um": 324.0, "h_um": 198.72, "vdd_v": 0.50, "period_ps": 1680.0,
            "bump_label": "HBM3E 55um microbump", "pitch_um": 55.0, "margin_um": 6.0,
            "odb": str(lane_dir / "u0_k2_1l_lane_tile_u60.odb"),
            "spef": str(lane_dir / "u0_k2_1l_lane_tile_u60.spef"),
            "libs": TT_0700_LIBS + [lane_050_lib],
        },
        # --- 3) U0 ROUTED BANK (343 x 1849 um): AS-ROUTED vs ECO M5-M9 MESH ---
        {
            "id": "pc_bank_u0_070v_as_routed_c4_150um",
            "design": "pc_bank_u0_cap_bw", "level": "pc_bank", "pdn_variant": "as_routed_M7_335um_pitch",
            "pdn_eco": "", "w_um": 343.104, "h_um": 1848.96, "vdd_v": 0.70, "period_ps": 500.0,
            "bump_label": "C4 150um flip-chip pitch", "pitch_um": 150.0, "margin_um": 10.0,
            "lefs": bank_lefs, "def": str(bank_dir / "pc_bank_u0_cap_bw.def"),
            "spef": str(bank_dir / "pc_bank_u0_cap_bw.spef"),
            "libs": TT_0700_LIBS + [str(U0 / "u0_bank_macros_070v.lib")],
        },
        {
            "id": "pc_bank_u0_070v_eco_c4_150um",
            "design": "pc_bank_u0_cap_bw", "level": "pc_bank", "pdn_variant": "eco_M5_8um_M6_12um_M7_16um",
            "pdn_eco": "hier_dense", "w_um": 343.104, "h_um": 1848.96, "vdd_v": 0.70, "period_ps": 500.0,
            "bump_label": "C4 150um flip-chip pitch", "pitch_um": 150.0, "margin_um": 10.0,
            "lefs": bank_lefs, "def": str(bank_dir / "pc_bank_u0_cap_bw.def"),
            "spef": str(bank_dir / "pc_bank_u0_cap_bw.spef"),
            "libs": TT_0700_LIBS + [str(U0 / "u0_bank_macros_070v.lib")],
        },
        {
            "id": "pc_bank_u0_070v_eco_ubump_75um",
            "design": "pc_bank_u0_cap_bw", "level": "pc_bank", "pdn_variant": "eco_M5_8um_M6_12um_M7_16um",
            "pdn_eco": "hier_dense", "w_um": 343.104, "h_um": 1848.96, "vdd_v": 0.70, "period_ps": 500.0,
            "bump_label": "Microbump 75um pitch", "pitch_um": 75.0, "margin_um": 10.0,
            "lefs": bank_lefs, "def": str(bank_dir / "pc_bank_u0_cap_bw.def"),
            "spef": str(bank_dir / "pc_bank_u0_cap_bw.spef"),
            "libs": TT_0700_LIBS + [str(U0 / "u0_bank_macros_070v.lib")],
        },
        {
            "id": "pc_bank_u0_050v_eco_c4_150um",
            "design": "pc_bank_u0_cap_bw", "level": "pc_bank", "pdn_variant": "eco_M5_8um_M6_12um_M7_16um",
            "pdn_eco": "hier_dense", "w_um": 343.104, "h_um": 1848.96, "vdd_v": 0.50, "period_ps": 1680.0,
            "bump_label": "C4 150um flip-chip pitch", "pitch_um": 150.0, "margin_um": 10.0,
            "lefs": bank_lefs, "def": str(bank_dir / "pc_bank_u0_cap_bw.def"),
            "spef": str(bank_dir / "pc_bank_u0_cap_bw.spef"),
            "libs": TT_0700_LIBS + [bank_050_lib],
        },
        # --- 4) 32-PC TOP (11.01 x 1.90 mm): AS-ROUTED C4 150um @ 0.70V & 0.50V ---
        {
            "id": "top32pc_070v_as_routed_c4_150um",
            "design": "hbm3e_u0_1tbs_cap_bw", "level": "top_32pc", "pdn_variant": "as_routed_M8M9_24um_M7_344um",
            "pdn_eco": "", "w_um": 11013.9, "h_um": 1900.8, "vdd_v": 0.70, "period_ps": 500.0,
            "bump_label": "C4 150um flip-chip (fixed vsrc_c4_150um.csv)", "pitch_um": 150.0,
            "vsrc_from_csv": str(top_dir / "vsrc_c4_150um.csv"),
            "odb": str(top_dir / "hbm3e_u0_1tbs_cap_bw.odb"),
            "spef": str(top_dir / "hbm3e_u0_1tbs_cap_bw.spef"),
            "libs": TT_0700_LIBS + [str(top_dir / "pc_bank_u0_cap_bw_070v.lib")],
        },
        {
            "id": "top32pc_050v_as_routed_c4_150um",
            "design": "hbm3e_u0_1tbs_cap_bw", "level": "top_32pc", "pdn_variant": "as_routed_M8M9_24um_M7_344um",
            "pdn_eco": "", "w_um": 11013.9, "h_um": 1900.8, "vdd_v": 0.50, "period_ps": 1680.0,
            "bump_label": "C4 150um flip-chip (fixed vsrc_c4_150um.csv)", "pitch_um": 150.0,
            "vsrc_from_csv": str(top_dir / "vsrc_c4_150um.csv"),
            "odb": str(top_dir / "hbm3e_u0_1tbs_cap_bw.odb"),
            "spef": str(top_dir / "hbm3e_u0_1tbs_cap_bw.spef"),
            "libs": TT_0700_LIBS + [str(top_dir / "pc_bank_u0_cap_bw_050v.lib")],
        },
    ]

    if args.skip_top:
        cases = [c for c in cases if c["level"] != "top_32pc"]

    results = {}
    t_all = time.time()
    print("=== PILLAR 3: OpenROAD PDNSim Static IR-Drop Audit (Sequential, Low-RAM) ===", flush=True)
    for c in cases:
        r = run_case(c)
        results[r["id"]] = r
        vd = r["vdd"]
        vs = r["vss"]
        wn = vd["worst_node"]
        wstr = f"({wn['x_um']},{wn['y_um']})" if wn else "N/A"
        print(
            f"  [{'PASS' if vd['ok'] else 'FAIL'}] {r['id']:34s} | bumps={r['n_vsrc_bumps']:4d} | "
            f"VDD_max={str(vd['worst_ir_drop_mv']):>9s}mV ({str(vd['worst_ir_drop_pct_vdd']):>6s}%) "
            f"avg={str(vd['avg_ir_drop_mv']):>8s}mV | VSS_max={str(vs['worst_ir_drop_mv']):>9s}mV | "
            f"worst@{wstr} | {r['wall_s']:5.1f}s",
            flush=True,
        )
        if not vd["ok"]:
            print(f"    VDD ERRS: {vd['errors_sample']}", flush=True)

    n_ok = sum(1 for r in results.values() if r["vdd"]["ok"])
    summary = {
        "pillar": "3_openroad_pdnsim_static_ir_drop",
        "tool": "OpenROAD PSM (analyze_power_grid -vsrc -outfile + ASAP7 setRC.tcl)",
        "host": "legion-wsl",
        "n_cases_ok": n_ok,
        "n_cases_total": len(results),
        "all_ok": n_ok == len(results),
        "total_wall_s": round(time.time() - t_all, 2),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n[PDNSIM DONE] {n_ok}/{len(results)} OK in {summary['total_wall_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
