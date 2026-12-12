#!/usr/bin/env python3
"""Zero-dependency OpenROAD + TritonRoute (DRC=0) + OpenRCX 3D .spef runner for legion-home WSL!
Runs all 4 full 32x288 V4-Only tiles (w1_v4_e1_1x, w1_v4_e1_2x, w1_v4_e4_1x, w1_v4_e8_1x)
using 2 parallel workers x 8 OpenROAD threads = 16 dedicated cores (~4-5 GB RAM total, well inside 15 GiB!).
"""
import concurrent.futures
import json
import re
import subprocess
import time
from pathlib import Path

EDA = Path("/home/matt/eda")
OR_BIN = EDA / "openroad_env/bin/openroad"
ASAP7_DIR = EDA / "OpenROAD-flow-scripts/flow/platforms/asap7"
ASAP7_TECH_LEF = ASAP7_DIR / "lef/asap7_tech_1x_201209.lef"
ASAP7_SC_LEF = ASAP7_DIR / "lef/asap7sc7p5t_28_R_1x_220121a.lef"
ASAP7_RC = ASAP7_DIR / "setRC.tcl"
RCX_RULES = ASAP7_DIR / "rcx_patterns.rules"
ASAP7_LIB_DIR = ASAP7_DIR / "lib"

V5P_LEF = EDA / "unrolled_v3_2m_v5_gds/phys_libs/v5_phys_gds_ASAP7.lef"
V5P_LIB = EDA / "unrolled_v3_2m_v5_gds/phys_libs/v5_phys_gds_ASAP7.lib"

WORK = EDA / "unrolled_v3_2m_v5_via_waferscale"
VIA_LIB = WORK / "phys_libs"
V4_E1_LEF = VIA_LIB / "v5_via_e1_ASAP7.lef"
V4_E1_LIB = VIA_LIB / "v5_via_e1_ASAP7.lib"
V4_E48_LEF = VIA_LIB / "v5_via_e4_e8_ASAP7.lef"
V4_E48_LIB = VIA_LIB / "v5_via_e4_e8_ASAP7.lib"
TILES = WORK / "tiles_or"
SAFE_TRACKS = TILES / "make_tracks_safe.tcl"


def _find_asap7_libs():
    # Match exact ASAP7 RVT TT_25C NLDM liberty files (AO, INVBUF, OA, SEQ, SIMPLE)!
    nldm = ASAP7_LIB_DIR / "NLDM"
    libs = []
    for grp in ("AO", "INVBUF", "OA", "SEQ", "SIMPLE"):
        matches = sorted(str(p) for p in nldm.glob(f"asap7sc7p5t_{grp}_RVT_TT_nldm_*.lib*"))
        assert matches, f"Missing ASAP7 {grp}_RVT_TT_nldm lib in {nldm}"
        libs.append(matches[-1])
    return libs


def _count_drc(drc_path: Path) -> int:
    if not drc_path.exists():
        return -1
    txt = drc_path.read_text()
    return len(re.findall(r"^\s*violation type:", txt, re.M))


def _parse_timing_power(log: str, t_marker: str, p_marker: str):
    t_sec = log.split(f"=== {t_marker} ===")[-1].split("=== ")[0]
    m_arr = re.search(r"([0-9.]+)\s+data arrival time", t_sec)
    dly = float(m_arr.group(1)) if m_arr else 0.0
    p_sec = log.split(f"=== {p_marker} ===")[-1].split("=== ")[0]
    m_tot = re.search(
        r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)",
        p_sec, re.M,
    )
    if m_tot:
        p_leak = float(m_tot.group(3))
        p_tot = float(m_tot.group(4))
    else:
        p_leak = p_tot = 0.0
    return dly, p_tot, p_leak


def run_one_tile(cfg):
    tag, E, utils, threads = cfg
    rtl_v = TILES / f"{tag}_phys.v"
    rdir = TILES / tag
    rdir.mkdir(parents=True, exist_ok=True)
    asap7_libs = _find_asap7_libs()
    read_libs = "\n".join(f"read_liberty {lb}" for lb in asap7_libs)
    extra_lef = V4_E1_LEF if E == 1 else V4_E48_LEF
    extra_lib = V4_E1_LIB if E == 1 else V4_E48_LIB
    exp_pwr = (
        """
puts "=== SPEF_POWER_REAL_MOE ==="
set_power_activity -global -activity 0.25 -duty 0.5
set_power_activity -input_ports [get_ports exp_sel*] -activity 0.02 -duty 0.125
report_power
"""
        if E > 1
        else ""
    )

    last_res = None
    for util in utils:
        t0 = time.perf_counter()
        udir = rdir / f"u{util}"
        udir.mkdir(exist_ok=True)
        drc_p = udir / f"{tag}.drc"
        spef_p = udir / f"{tag}.spef"
        def_p = udir / f"{tag}.def"
        tcl_p = udir / f"run_{tag}.tcl"
        tcl_p.write_text(f"""
set_thread_count {threads}
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {extra_lef}
{read_libs}
read_liberty {V5P_LIB}
read_liberty {extra_lib}
read_verilog {rtl_v}
link_design {tag}

create_clock -name clk -period 1500.0 [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {min(0.72, util/100.0 + 0.14):.2f} -overflow 0.18 -max_phi_coef 1.03
detailed_placement
set_routing_layers -signal M2-M7 -clock M3-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion -verbose
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 16 -output_drc {drc_p} -verbose 0
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}
write_def {def_p}

puts "=== SPEF_AREA ==="
report_design_area
puts "=== SPEF_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_W_UM=[expr {{double([$dbox dx])/double($dbu)}}]"
puts "DIE_H_UM=[expr {{double([$dbox dy])/double($dbu)}}]"
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
puts "=== SPEF_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
{exp_pwr}
""")
        print(f"  [START] {tag} u={util} ({threads} threads)...", flush=True)
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(udir))
        out = p.stdout + "\n" + p.stderr
        (udir / "openroad.log").write_text(out)
        layer_util = {}
        tot_ovf = 0
        for lm, pct, ovf in re.findall(r"^(M[1-9])\s+\d+\s+\d+\s+([0-9.]+)%\s+(\d+)\s*/", out, re.M):
            layer_util[lm] = float(pct); tot_ovf += int(ovf)
        if p.returncode != 0:
            err_tail = " | ".join(out.splitlines()[-3:])
            print(f"  [FAIL] {tag} u={util}: {err_tail}", flush=True)
            last_res = {"tag": tag, "E": E, "util_tried": util, "status": "OR_FAIL", "grt_overflow": tot_ovf, "err_tail": err_tail}
            continue
        drc = _count_drc(drc_p)
        act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
        die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
        m_wl = re.search(r"Total wirelength:\s+([0-9.]+)\s+um", out)
        wl_um = float(m_wl.group(1)) if m_wl else 0.0
        spef_dly, spef_p_w, spef_lk = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
        spef_e_cyc = (spef_p_w - spef_lk) * 1.5e-9 * 1e12
        tot_w = E * 9216.0
        fj_a25 = (spef_e_cyc * 1e3 * 4.0) / 9216.0
        fj_moe = fj_a25
        if E > 1 and "=== SPEF_POWER_REAL_MOE ===" in out:
            _, p_moe_w, lk_moe = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER_REAL_MOE")
            e_cyc_moe = (p_moe_w - lk_moe) * 1.5e-9 * 1e12
            fj_moe = (e_cyc_moe * 1e3 * 4.0) / 9216.0

        res = {
            "tag": tag, "E": E, "util_used": util,
            "status": "DRC_CLEAN" if drc == 0 else "DRC_REMAIN",
            "tritonroute_drc": drc, "grt_overflow": tot_ovf,
            "layer_util_pct": layer_util,
            "max_layer_util_pct": max(layer_util.values()) if layer_util else 0.0,
            "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1),
            "um2_per_weight": round(die_a / tot_w, 4),
            "wirelength_um": round(wl_um, 1),
            "spef_kb": round(spef_p.stat().st_size / 1024.0, 1),
            "spef_delay_ps": round(spef_dly, 1),
            "spef_e_cyc_pj_a25": round(spef_e_cyc, 4),
            "fj_per_active_mac_a25_070v": round(fj_a25, 3),
            "fj_per_active_mac_moe_070v": round(fj_moe, 3),
            "leakage_uW": round(spef_lk * 1e6, 3),
            "leakage_pW_per_weight": round((spef_lk * 1e12) / tot_w, 3),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        print(
            f"  [DONE] {tag:12s} u={util} DRC={drc} ovf={tot_ovf} | "
            f"die={res['die_area_um2']}um2 ({res['um2_per_weight']} um2/wt) | "
            f"SPEF={res['spef_delay_ps']}ps | E_a25={res['fj_per_active_mac_a25_070v']} / E_moe={res['fj_per_active_mac_moe_070v']} fJ/MAC | "
            f"lk={res['leakage_uW']}uW ({res['leakage_pW_per_weight']}pW/wt) | {res['wall_s']}s",
            flush=True,
        )
        last_res = res
        if drc == 0:
            return tag, res
    return tag, last_res


def main():
    t0 = time.perf_counter()
    print("=== LEGION-WSL DEDICATED OPENROAD + OPENRCX RUNNER (2 workers x 8 threads = 16 cores) ===", flush=True)
    # 2 workers x 8 threads keeps RAM ~4-6 GB (safe on 15 GiB!) and maximizes TritonRoute throughput!
    cfgs = [
        ("w1_v4_e1_1x", 1, (42, 36),     8),
        ("w1_v4_e4_1x", 4, (40, 34, 28), 8),
        ("w1_v4_e8_1x", 8, (34, 28, 22), 8),
        ("w1_v4_e1_2x", 1, (42, 36),     8),
    ]
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_one_tile, c) for c in cfgs]
        for fut in concurrent.futures.as_completed(futs):
            tag, res = fut.result()
            results[tag] = res
    out_p = WORK / "v4_tiles_openroad_results.json"
    out_p.write_text(json.dumps({"v4_tiles_openroad": results, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2))
    print(f"\nSAVED {out_p} (wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
