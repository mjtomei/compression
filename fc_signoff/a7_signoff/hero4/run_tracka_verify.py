#!/usr/bin/env python3
"""
Track A — Unified 4-Pillar Open-Source A7 Verification Engine (arch-home, 16T, zero windows-wsl load).
Supports:
  - pc_hbm3e_ctrl_rev2 (updated %50 controller: R2-B06b FF hold fix, internal M5/M6/M7 PDN <5%, antenna repair)
  - u0_gpu_w1_0 (fixed %49 U0 W1 leaf macro: actual routed DEF PDN <5%)
  - All 9/9 Hero ICGx4 drops across U0, D2, D3, D5:
      u0_lane, u0_bank, u0_top32, d2_lane, d2_quad, d2_bank, d3_lane, d3_dual, d5_lane
All Pillar 3 PDNSim runs execute DIRECTLY ON ACTUAL ROUTED .def (ZERO synthetic in-memory pdngen!).
"""
import argparse
import gzip
import json
import os
import re
import subprocess
import time
from pathlib import Path

BASE = Path("/home/mjtomei/eda/fc_signoff/a7_hero4")
STAGE = BASE / "tracka_stage"
OUT_DIR = BASE / "tracka_out"
REF = BASE / "ref"
ORFS = Path("/home/mjtomei/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
CELLS = Path("/home/mjtomei/eda/fc_signoff/cells")
ANT_KIT = BASE / "antenna_kit"
STA_BIN = "/home/mjtomei/eda/openroad_env/bin/sta"
OR_BIN = "/home/mjtomei/eda/openroad_env/bin/openroad"
OR_ENV = dict(os.environ, PYTHONHOME="/home/mjtomei/eda/openroad_env", LD_LIBRARY_PATH="/home/mjtomei/eda/openroad_env/lib")

def get_orfs_libs(vt="SLVT", corner="TT"):
    ldir = BASE / "trackb_leaves/libs_unzipped"
    ldir.mkdir(parents=True, exist_ok=True)
    files = []
    for pat in (
        f"asap7sc7p5t_INVBUF_{vt}_{corner}_nldm_*.lib.gz",
        f"asap7sc7p5t_SIMPLE_{vt}_{corner}_nldm_*.lib.gz",
        f"asap7sc7p5t_AO_{vt}_{corner}_nldm_*.lib.gz",
        f"asap7sc7p5t_OA_{vt}_{corner}_nldm_*.lib.gz",
    ):
        for gz in sorted((ORFS / "lib/NLDM").glob(pat)):
            dst = ldir / gz.name[:-3]
            if not dst.exists():
                with gzip.open(gz, "rb") as fi, open(dst, "wb") as fo:
                    fo.write(fi.read())
            files.append(str(dst))
    for seq in sorted((ORFS / "lib/NLDM").glob(f"asap7sc7p5t_SEQ_{vt}_{corner}_nldm_*.lib")):
        files.append(str(seq))
    return files

def extract_missing_cells_fallback(needed_r_cells, used71_lib, orfs_slvt_libs, out_lib, vdd_val, delay_scale):
    txt71 = Path(used71_lib).read_text()
    have = set(re.findall(r'cell\s*\(\s*"?([A-Za-z0-9_]+)"?\s*\)', txt71))
    missing = sorted(c for c in needed_r_cells if c.endswith("_ASAP7_75t_R") and c not in have)
    if not missing:
        return None, []
    chunks, found = [], set()
    for lp in orfs_slvt_libs:
        lt = Path(lp).read_text()
        for mc in missing:
            if mc in found: continue
            sl_name = mc.replace("_ASAP7_75t_R", "_ASAP7_75t_SL")
            m = re.search(rf'\bcell\s*\(\s*"?{re.escape(sl_name)}"?\s*\)\s*\{{', lt)
            if not m: continue
            i = m.end() - 1; depth = 0
            while i < len(lt):
                if lt[i] == "{": depth += 1
                elif lt[i] == "}":
                    depth -= 1
                    if depth == 0:
                        blk = lt[m.start():i+1].replace(sl_name, mc)
                        def sv(vm):
                            nums = [float(x) * delay_scale for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", vm.group(1))]
                            return 'values ("' + ", ".join(f"{x:.5g}" for x in nums) + '")'
                        blk = re.sub(r'values\s*\(\s*"([^"]+)"\s*\)', sv, blk)
                        chunks.append(blk); found.add(mc); break
                i += 1
    if not chunks: return None, missing
    hdr = f'''library (fallback_050v_scaled) {{
  delay_model : table_lookup; time_unit : "1ps"; voltage_unit : "1V"; current_unit : "1mA";
  pulling_resistance_unit : "1kohm"; leakage_power_unit : "1pW"; capacitive_load_unit (1, ff);
  nom_process : 1.0; nom_voltage : {vdd_val}; nom_temperature : 85.0;
  slew_lower_threshold_pct_rise : 10; slew_upper_threshold_pct_rise : 90;
  slew_lower_threshold_pct_fall : 10; slew_upper_threshold_pct_fall : 90;
  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;
  lu_table_template (delay_template_7x7) {{ variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 ("5, 10, 20, 40, 80, 160, 320"); index_2 ("0.5, 1, 2, 4, 8, 16, 32"); }}
  power_lut_template (energy_template_7x7) {{ variable_1 : input_transition_time; variable_2 : total_output_net_capacitance; index_1 ("5, 10, 20, 40, 80, 160, 320"); index_2 ("0.5, 1, 2, 4, 8, 16, 32"); }}
'''
    Path(out_lib).write_text(hdr + "\n".join(chunks) + "\n}\n")
    return str(out_lib), sorted(found)

def get_die_bbox(def_path: Path):
    txt = def_path.read_text(errors="ignore")
    mu = re.search(r"UNITS DISTANCE MICRONS (\d+)", txt)
    dbu = float(mu.group(1)) if mu else 1000.0
    md = re.search(r"DIEAREA\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)", txt)
    x0, y0, x1, y1 = [float(md.group(i)) / dbu for i in range(1, 5)]
    return x0, y0, x1, y1

def write_vsrc_grid(path: Path, x0, y0, x1, y1, pitch_um, vval, bsize=10.0):
    w, h = x1 - x0, y1 - y0
    nx = max(2, int(round(w / pitch_um)) + 1)
    ny = max(2, int(round(h / pitch_um)) + 1)
    xs = [x0 + w * (i + 0.5) / nx for i in range(nx)]
    ys = [y0 + h * (j + 0.5) / ny for j in range(ny)]
    lines = [f"{x:.3f},{y:.3f},{bsize:.1f},{vval:.4f}" for x in xs for y in ys]
    path.write_text("\n".join(lines) + "\n")
    return len(lines)

def parse_worst_node(rpt_path: Path, vdd: float, is_vss: bool):
    if not rpt_path.exists(): return None
    best_drop = -1.0; best = None
    for line in rpt_path.read_text().splitlines():
        if not line.strip() or line.startswith("#") or line.lower().startswith("instance"): continue
        parts = re.split(r"[\s,]+", line.strip())
        if len(parts) >= 4:
            try:
                # OpenROAD PSM outfile format varies slightly: "voltage x y layer" or "inst x y voltage"
                vals = [float(x) for x in parts if re.match(r"^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?$", x)]
                if len(vals) >= 3:
                    v = vals[0] if vals[0] <= 1.5 and vals[1] > 1.5 else vals[-1]
                    drop = (v * 1e3) if is_vss else ((vdd - v) * 1e3)
                    if drop > best_drop:
                        best_drop = drop
                        best = {"raw": line.strip()[:80], "drop_mv": round(drop, 3)}
            except Exception:
                pass
    return best

def run_pdnsim_actual_def(cfg: dict, wdir: Path):
    """Run Pillar 3 PDNSim DIRECTLY on actual routed .def (ZERO in-memory pdngen!)."""
    t0 = time.time()
    def_p = Path(cfg["def"])
    spef_p = Path(cfg["spef"]) if cfg.get("spef") and Path(cfg["spef"]).exists() else None
    x0, y0, x1, y1 = get_die_bbox(def_p)
    w_um, h_um = round(x1 - x0, 3), round(y1 - y0, 3)

    # Build SL-named 0.50V TT lib
    sl50 = BASE / "trackb_leaves/libs_unzipped/asap7_used71_SLVT_TT_0500_55C_SL.lib"
    if not sl50.exists():
        sl50.write_text((CELLS / "lib/asap7_used71_SLVT_TT_0500_55C.lib").read_text().replace("_ASAP7_75t_R", "_ASAP7_75t_SL"))

    rv_txt = Path(cfg["routed_v"]).read_text()
    used_sl = set(re.findall(r"\b([A-Za-z0-9_]+_ASAP7_75t_SL)\b", rv_txt))
    used_r = {c.replace("_ASAP7_75t_SL", "_ASAP7_75t_R") for c in used_sl}
    orfs_tt = get_orfs_libs("SLVT", "TT")
    fb50_r, _ = extract_missing_cells_fallback(used_r, str(CELLS / "lib/asap7_used71_SLVT_TT_0500_55C.lib"), orfs_tt, wdir / "fb50_r.lib", 0.50, 2.05)
    libs_050 = [str(sl50), str(CELLS / "lib/v5_custom_cells_SLVT_TT_0500_55C.lib"), str(ANT_KIT / "ant_diode_2f_cust_050v.lib")]
    # Also include SEQ_SLVT_TT scaled for any DFFHQN/ICGx cells at 0.50V
    for seq in sorted((ORFS / "lib/NLDM").glob("asap7sc7p5t_SEQ_SLVT_TT_nldm_*.lib")):
        libs_050.append(str(seq))
    if fb50_r:
        fb50_sl = wdir / "fb50_sl.lib"
        fb50_sl.write_text(Path(fb50_r).read_text().replace("_ASAP7_75t_R", "_ASAP7_75t_SL"))
        libs_050.append(str(fb50_sl))

    libs_070 = orfs_tt + [str(CELLS / "lib/v5_custom_cells_SLVT_TT_0700_25C.lib"), str(ANT_KIT / "ant_diode_2f_cust_070v.lib")]
    extra_libs_070 = cfg.get("macro_libs_070", [])
    extra_libs_050 = cfg.get("macro_libs_050", extra_libs_070)

    bsize = 4.0 if cfg["level"] == "leaf_macro" else 10.0
    cases = {}
    for vtag, vdd, per, lib_list, pitch in [
        ("070v_ubump_55um", 0.70, cfg["period_070"], libs_070 + extra_libs_070, 55.0),
        ("050v_ubump_55um", 0.50, cfg["period_050"], libs_050 + extra_libs_050, 55.0),
    ]:
        cd = wdir / "pdnsim" / vtag
        cd.mkdir(parents=True, exist_ok=True)
        vsrc_vdd = cd / "vsrc_vdd.csv"
        vsrc_vss = cd / "vsrc_vss.csv"
        nbumps = write_vsrc_grid(vsrc_vdd, x0, y0, x1, y1, pitch, vdd, bsize)
        write_vsrc_grid(vsrc_vss, x0, y0, x1, y1, pitch, 0.0, bsize)
        lef_cmds = "\n".join(f'read_lef "{lf}"' for lf in cfg["lefs"])
        lib_cmds = "\n".join(f'read_liberty "{lp}"' for lp in lib_list)
        spef_cmd = f'read_spef "{spef_p}"' if spef_p else ""
        tcl = cd / "pdnsim.tcl"
        tcl.write_text(f"""
{lef_cmds}
{lib_cmds}
read_def "{def_p}"
{spef_cmd}
source "{ORFS / 'setRC.tcl'}"
create_clock -name clk -period {per} [get_ports clk]
set_propagated_clock [all_clocks]
puts "===VDD_PDNSIM==="
analyze_power_grid -net VDD -vsrc "{vsrc_vdd}" -outfile "{cd / 'vdd_ir.rpt'}"
puts "===VSS_PDNSIM==="
analyze_power_grid -net VSS -vsrc "{vsrc_vss}" -outfile "{cd / 'vss_ir.rpt'}"
exit
""")
        ct0 = time.time()
        p = subprocess.run([OR_BIN, "-no_init", "-threads", "2", "-exit", str(tcl)], capture_output=True, text=True, timeout=600, env=OR_ENV)
        log = p.stdout + "\n" + p.stderr
        (cd / "pdnsim.log").write_text(log)
        def parse_psm(sec):
            m_w = re.search(r"Worstcase voltage:\s*([0-9.eE+-]+)\s*V", sec)
            m_a = re.search(r"Average IR drop\s*:\s*([0-9.eE+-]+)\s*V", sec)
            m_m = re.search(r"Worstcase IR drop:\s*([0-9.eE+-]+)\s*V", sec)
            m_n = re.search(r"Number of nodes:\s*(\d+)", sec)
            avg_mv = round(float(m_a.group(1)) * 1e3, 3) if m_a else None
            max_mv = round(float(m_m.group(1)) * 1e3, 3) if m_m else None
            pct = round(100.0 * (max_mv / 1000.0) / vdd, 3) if max_mv is not None else None
            return {
                "ok": (max_mv is not None),
                "pdn_nodes": int(m_n.group(1)) if m_n else 0,
                "worst_voltage_v": float(m_w.group(1)) if m_w else None,
                "avg_ir_drop_mv": avg_mv,
                "worst_ir_drop_mv": max_mv,
                "worst_ir_drop_pct_vdd": pct,
                "pass_5pct_budget": (pct is not None and pct < 5.0),
            }
        svdd = log.split("===VDD_PDNSIM===")[1].split("===VSS_PDNSIM===")[0] if "===VDD_PDNSIM===" in log else ""
        svss = log.split("===VSS_PDNSIM===")[1] if "===VSS_PDNSIM===" in log else ""
        vd = parse_psm(svdd)
        vs = parse_psm(svss)
        cases[vtag] = {
            "pdn_variant": "actual_routed_def",
            "die_um": [w_um, h_um], "vdd_v": vdd, "period_ps": per,
            "pitch_um": pitch, "n_vsrc_bumps": nbumps,
            "vdd": vd, "vss": vs,
            "both_vdd_vss_pass_5pct": bool(vd["pass_5pct_budget"] and vs["pass_5pct_budget"]),
            "wall_s": round(time.time() - ct0, 2),
        }
        print(f"  [P3 {vtag}] VDD: avg={vd['avg_ir_drop_mv']}mV max={vd['worst_ir_drop_mv']}mV ({vd['worst_ir_drop_pct_vdd']}%) | VSS: max={vs['worst_ir_drop_mv']}mV ({vs['worst_ir_drop_pct_vdd']}%) | PASS<5%={cases[vtag]['both_vdd_vss_pass_5pct']} | {cases[vtag]['wall_s']}s", flush=True)
    return {"cases": cases, "wall_s": round(time.time() - t0, 2)}

def run_sta_corners(cfg: dict, wdir: Path):
    t0 = time.time()
    name = cfg["name"]
    routed_v = Path(cfg["routed_v"])
    spef = Path(cfg["spef"])
    sd = wdir / "sta"
    sd.mkdir(parents=True, exist_ok=True)
    rv_txt = routed_v.read_text()
    rv_r = sd / f"{name}_R.v"
    rv_r.write_text(rv_txt.replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
    used_r = set(re.findall(r"\b([A-Za-z0-9_]+_ASAP7_75t_R)\b", rv_r.read_text()))

    orfs_sl_tt = get_orfs_libs("SLVT", "TT")
    orfs_sl_ss = get_orfs_libs("SLVT", "SS")
    orfs_sl_ff = get_orfs_libs("SLVT", "FF")
    ml070 = cfg.get("macro_libs_070", [])
    ml050 = cfg.get("macro_libs_050", ml070)

    corners = [
        ("SLVT_TT_0700_25C",  cfg["period_070"], orfs_sl_tt + [str(CELLS / "lib/v5_custom_cells_SLVT_TT_0700_25C.lib"), str(ANT_KIT / "ant_diode_2f_cust_070v.lib")] + ml070, str(routed_v), None),
        ("SLVT_FF_0770_0C",   cfg["period_070"], orfs_sl_ff + [str(CELLS / "lib/v5_custom_cells_SLVT_FF_0770_0C.lib"), str(ANT_KIT / "ant_diode_2f_cust_070v.lib")] + ml070,  str(routed_v), None),
        ("SLVT_SS_0630_100C", cfg["period_070"], orfs_sl_ss + [str(CELLS / "lib/v5_custom_cells_SLVT_SS_0630_85C.lib"), str(ANT_KIT / "ant_diode_2f_cust_070v.lib")] + ml070, str(routed_v), None),
        ("SLVT_TT_0500_55C",  cfg["period_050"], [str(CELLS / "lib/asap7_used71_SLVT_TT_0500_55C.lib"), str(CELLS / "lib/v5_custom_cells_SLVT_TT_0500_55C.lib"), str(ANT_KIT / "ant_diode_2f_cust_050v.lib")] + ml050, str(rv_r), ("TT", 0.50, 2.05)),
        ("SLVT_SS_0500_85C",  cfg["period_050"], [str(CELLS / "lib/asap7_used71_SLVT_SS_0500_85C.lib"), str(CELLS / "lib/v5_custom_cells_SLVT_SS_0500_85C.lib"), str(ANT_KIT / "ant_diode_2f_cust_050v.lib")] + ml050, str(rv_r), ("SS", 0.50, 2.25)),
    ]
    # Add LVT_SS_0630, RVT_SS_0630, LVT_SS_0500 on controller!
    if cfg["level"] == "controller_macro":
        rv_l = sd / f"{name}_L.v"; rv_l.write_text(rv_txt.replace("_ASAP7_75t_SL", "_ASAP7_75t_L"))
        corners.extend([
            ("LVT_SS_0630_100C", 1500.0, get_orfs_libs("LVT", "SS") + [str(ANT_KIT / "ant_diode_2f_cust_070v.lib")], str(rv_l), None),
            ("RVT_SS_0630_100C", 2000.0, get_orfs_libs("RVT", "SS") + [str(ANT_KIT / "ant_diode_2f_cust_070v.lib")], str(rv_r), None),
            ("LVT_SS_0500_85C",  3650.0, [str(CELLS / "lib/asap7_used71_LVT_SS_0500_85C.lib"), str(ANT_KIT / "ant_diode_2f_cust_050v.lib")], str(rv_r), ("SS", 0.50, 2.65)),
        ])

    res = {}
    for cname, per, libs, vfile, fb in corners:
        use_libs = list(libs)
        fb_cells = []
        if fb is not None:
            fb_p, fb_cells = extract_missing_cells_fallback(used_r, libs[0], get_orfs_libs("SLVT", fb[0]), sd / f"fb_{cname}.lib", fb[1], fb[2])
            if fb_p: use_libs.append(fb_p)
            # Also include SEQ_RVT scaled if DFF/ICG present
            if any(c.startswith(("DFF", "ICG")) for c in used_r):
                fb_seq_p, _ = extract_missing_cells_fallback(
                    {c for c in used_r if c.startswith(("DFF", "ICG"))},
                    libs[0],
                    [str(x) for x in sorted((ORFS / "lib/NLDM").glob(f"asap7sc7p5t_SEQ_SLVT_{fb[0]}_nldm_*.lib"))],
                    sd / f"fb_seq_{cname}.lib", fb[1], fb[2]
                )
                if fb_seq_p: use_libs.append(fb_seq_p)
        lib_cmds = "\n".join(f'read_liberty "{lp}"' for lp in use_libs if os.path.exists(lp))
        tcl = sd / f"sta_{cname}.tcl"
        tcl.write_text(f"""
{lib_cmds}
read_verilog "{vfile}"
link_design {name}
read_spef "{spef}"
create_clock -name clk -period {per} [get_ports clk]
set_propagated_clock [all_clocks]
set _ins [list]; foreach _p [all_inputs] {{ if {{[get_name $_p] ne "clk"}} {{ lappend _ins $_p }} }}
set_input_delay 0.0 -clock clk $_ins
set_output_delay 0.0 -clock clk [all_outputs]
puts "===R2R_SETUP==="
report_checks -path_delay max -from [all_registers] -to [all_registers] -digits 3
puts "===R2R_HOLD==="
report_checks -path_delay min -from [all_registers] -to [all_registers] -digits 3
puts "===ALL_SETUP==="
report_checks -path_delay max -digits 3
puts "===ALL_HOLD==="
report_checks -path_delay min -digits 3
puts "===SKEW==="
report_clock_skew -setup -digits 3
puts "===POWER==="
report_power -digits 4
exit
""")
        ct0 = time.time()
        p = subprocess.run([STA_BIN, "-no_init", "-exit", str(tcl)], capture_output=True, text=True, timeout=600)
        log = p.stdout + "\n" + p.stderr
        (sd / f"sta_{cname}.log").write_text(log)
        def get_sec(a, b=None):
            if a not in log: return ""
            s = log.split(a, 1)[1]
            return s.split(b, 1)[0] if (b and b in s) else s
        def grab_slack(sec):
            m = re.search(r"([-+]?\d+\.\d+)\s+slack\s+\((?:MET|VIOLATED)\)", sec)
            return float(m.group(1)) if m else None
        r2r_s = grab_slack(get_sec("===R2R_SETUP===", "===R2R_HOLD==="))
        r2r_h = grab_slack(get_sec("===R2R_HOLD===", "===ALL_SETUP==="))
        all_s = grab_slack(get_sec("===ALL_SETUP===", "===ALL_HOLD==="))
        all_h = grab_slack(get_sec("===ALL_HOLD===", "===SKEW==="))
        mk = re.search(r"([-+]?\d+\.\d+)\s+clock skew", get_sec("===SKEW===", "===POWER==="))
        mp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", get_sec("===POWER==="), re.M)
        use_s = r2r_s if r2r_s is not None else all_s
        t_min = (per - use_s) if use_s is not None else None
        fmax = round(1000.0 / t_min, 4) if (t_min and t_min > 0) else None
        n_err = len(re.findall(r"Error:", log))
        res[cname] = {
            "ok": (p.returncode == 0 and n_err == 0 and use_s is not None),
            "period_ps": per,
            "r2r_setup_slack_ps": r2r_s, "r2r_hold_slack_ps": r2r_h,
            "all_setup_wns_ps": all_s, "all_hold_wns_ps": all_h,
            "t_min_ps": round(t_min, 2) if t_min else None, "fmax_ghz": fmax,
            "clock_skew_ps": abs(float(mk.group(1))) if mk else None,
            "p_total_mw": round(float(mp.group(4)) * 1e3, 3) if mp else None,
            "p_leakage_uw": round(float(mp.group(3)) * 1e6, 2) if mp else None,
            "n_errors": n_err, "wall_s": round(time.time() - ct0, 2),
        }
        print(f"  [P2 {cname:18s}] Fmax={fmax} GHz | r2r_hold={r2r_h} ps | all_hold={all_h} ps | P={res[cname]['p_total_mw']} mW | errs={n_err} | {res[cname]['wall_s']}s", flush=True)
    return {"corners": res, "wall_s": round(time.time() - t0, 2)}

def run_klayout_p4(cfg: dict, wdir: Path):
    p4_cfg = wdir / "p4_cfg.json"
    p4_out = wdir / "p4_out.json"
    p4_cfg.write_text(json.dumps({
        "name": cfg["name"], "level": cfg["level"],
        "gds": cfg.get("gds"), "def": cfg["def"], "lefs": cfg["lefs"],
        "routed_v": cfg["routed_v"],
        "sc_gds": str(ORFS / "gds/asap7sc7p5t_28_SL_220121a.gds"),
        "cust_gds": str(CELLS / "gds/v5_custom_cells_ASAP7.gds"),
    }, indent=2))
    env = dict(os.environ, TRACKA_P4_CFG=str(p4_cfg), TRACKA_P4_OUT=str(p4_out))
    p = subprocess.run(["klayout", "-b", "-r", str(BASE / "klayout_tracka_p4.py")], capture_output=True, text=True, timeout=2400, env=env)
    print(p.stdout.strip(), flush=True)
    if p.returncode != 0:
        print("KLAYOUT STDERR:", p.stderr[-500:], flush=True)
        return {"error": p.stderr[-500:]}
    return json.loads(p4_out.read_text())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="Path to JSON target descriptor")
    ap.add_argument("--pillars", default="2,3,4", help="Comma-separated pillars to run (1,2,3,4)")
    args = ap.parse_args()
    cfg = json.loads(Path(args.cfg).read_text())
    ant_lef = str(ANT_KIT / "ant_diode_2f_cust.lef")
    if ant_lef not in cfg.get("lefs", []):
        cfg["lefs"] = list(cfg.get("lefs", [])) + [ant_lef]
    name = cfg["name"]
    wdir = OUT_DIR / name
    wdir.mkdir(parents=True, exist_ok=True)
    pillars = set(args.pillars.split(","))
    out_p = wdir / f"{name}_a7.json"
    out = json.loads(out_p.read_text()) if out_p.exists() else {"name": name, "level": cfg["level"], "host": "arch-home"}

    if "2" in pillars:
        print(f"=== [{name}] Pillar 2: Multi-Corner SS + FF OpenSTA ===", flush=True)
        out["pillar2_sta"] = run_sta_corners(cfg, wdir)
    if "3" in pillars:
        print(f"=== [{name}] Pillar 3: PDNSim DIRECTLY on Actual Routed DEF ===", flush=True)
        out["pillar3_pdnsim"] = run_pdnsim_actual_def(cfg, wdir)
    if "4" in pillars:
        print(f"=== [{name}] Pillar 4: KLayout 0.29.0 Hierarchical LVS + M1-M9 3D Antenna ===", flush=True)
        out["pillar4_klayout"] = run_klayout_p4(cfg, wdir)

    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED -> {out_p}", flush=True)

if __name__ == "__main__":
    main()
