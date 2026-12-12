#!/usr/bin/env python3
"""
Track B — Full 4-Pillar Open-Source A7 Signoff on Representative Wave-3 D2,
Wave-4 D3, and Wave-5 D5 Leaf Baked Macros (arch-home, 16T, zero windows-wsl load).
"""
import concurrent.futures
import gzip
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/mjtomei/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked")
WORK = Path("/home/mjtomei/eda/fc_signoff/a7_hero4/trackb_leaves")
REF = Path("/home/mjtomei/eda/fc_signoff/a7_hero4/ref")
ORFS = Path("/home/mjtomei/eda/OpenROAD-flow-scripts/flow/platforms/asap7")
CELLS = Path("/home/mjtomei/eda/fc_signoff/cells")
STA_BIN = "/home/mjtomei/eda/openroad_env/bin/sta"
OR_BIN = "/home/mjtomei/eda/openroad_env/bin/openroad"

TARGETS = [
    {"name": "d2_gpu_head_r0_c0",        "codec": "D2", "wave": "Wave-3", "role": "D2 Head Matvec",          "dir": ROOT / "d2/d2_gpu_head_r0_c0",        "period_070": 500.0, "period_050": 1680.0},
    {"name": "blk_hfv3_online_ctrl_d78", "codec": "D2", "wave": "Wave-3", "role": "D2 HFV3 Online Ctrl",     "dir": ROOT / "d2/blk_hfv3_online_ctrl_d78", "period_070": 500.0, "period_050": 1680.0},
    {"name": "d3_gpu_head_r0_c0",        "codec": "D3", "wave": "Wave-4", "role": "D3 Head Matvec",          "dir": ROOT / "d3/d3_gpu_head_r0_c0",        "period_070": 500.0, "period_050": 1680.0},
    {"name": "blk_hfv3_online_ctrl_d162","codec": "D3", "wave": "Wave-4", "role": "D3 HFV3 Online Ctrl",     "dir": ROOT / "d3/blk_hfv3_online_ctrl_d162","period_070": 500.0, "period_050": 1680.0},
    {"name": "d5_gpu_head_r0_c0",        "codec": "D5", "wave": "Wave-5", "role": "D5 Head Matvec",          "dir": ROOT / "d5/d5_gpu_head_r0_c0",        "period_070": 500.0, "period_050": 1680.0},
    {"name": "blk_hfv3_online_ctrl_d384","codec": "D5", "wave": "Wave-5", "role": "D5 HFV3 Online Ctrl",     "dir": ROOT / "d5/blk_hfv3_online_ctrl_d384","period_070": 500.0, "period_050": 1680.0},
]

# ---------- Helpers ----------
def gunzip_orfs_libs():
    ldir = WORK / "libs_unzipped"
    ldir.mkdir(parents=True, exist_ok=True)
    out = {}
    for corner in ("TT", "SS"):
        files = []
        for pat in (
            f"asap7sc7p5t_INVBUF_SLVT_{corner}_nldm_*.lib.gz",
            f"asap7sc7p5t_SIMPLE_SLVT_{corner}_nldm_*.lib.gz",
            f"asap7sc7p5t_AO_SLVT_{corner}_nldm_*.lib.gz",
            f"asap7sc7p5t_OA_SLVT_{corner}_nldm_*.lib.gz",
        ):
            for gz in sorted((ORFS / "lib/NLDM").glob(pat)):
                dst = ldir / gz.name[:-3]
                if not dst.exists():
                    with gzip.open(gz, "rb") as fi, open(dst, "wb") as fo:
                        fo.write(fi.read())
                files.append(str(dst))
        for seq in sorted((ORFS / "lib/NLDM").glob(f"asap7sc7p5t_SEQ_SLVT_{corner}_nldm_*.lib")):
            files.append(str(seq))
        out[corner] = files
    return out


def extract_missing_cells_fallback(needed_r_cells, used71_lib, orfs_slvt_libs, out_lib, vdd_scale, delay_scale):
    """If a routed netlist uses a cell outside asap7_used71, extract & scale it from official SLVT lib -> _R."""
    txt71 = Path(used71_lib).read_text()
    have = set(re.findall(r"cell\s*\(\s*\"?([A-Za-z0-9_]+)\"?\s*\)", txt71))
    missing = sorted(c for c in needed_r_cells if c.endswith("_ASAP7_75t_R") and c not in have)
    if not missing:
        return None, []
    # Find in official ORFS libs (as _SL)
    chunks = []
    found = set()
    for lp in orfs_slvt_libs:
        lt = Path(lp).read_text()
        for mc in missing:
            if mc in found:
                continue
            sl_name = mc.replace("_ASAP7_75t_R", "_ASAP7_75t_SL")
            m = re.search(rf'\bcell\s*\(\s*"?{re.escape(sl_name)}"?\s*\)\s*\{{', lt)
            if not m:
                continue
            # Balanced brace extraction
            i = m.end() - 1
            depth = 0
            while i < len(lt):
                if lt[i] == "{": depth += 1
                elif lt[i] == "}":
                    depth -= 1
                    if depth == 0:
                        blk = lt[m.start():i+1]
                        blk = blk.replace(sl_name, mc)
                        # Scale table values conservatively
                        def scale_vals(vm):
                            nums = [float(x) * delay_scale for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", vm.group(1))]
                            return 'values ("' + ", ".join(f"{x:.5g}" for x in nums) + '")'
                        blk = re.sub(r'values\s*\(\s*"([^"]+)"\s*\)', scale_vals, blk)
                        chunks.append(blk)
                        found.add(mc)
                        break
                i += 1
    if not chunks:
        return None, missing
    hdr = f'''library (fallback_050v_scaled) {{
  delay_model : table_lookup;
  time_unit : "1ps";
  voltage_unit : "1V";
  current_unit : "1mA";
  pulling_resistance_unit : "1kohm";
  leakage_power_unit : "1pW";
  capacitive_load_unit (1, ff);
  nom_process : 1.0;
  nom_voltage : {vdd_scale};
  nom_temperature : 85.0;
  slew_lower_threshold_pct_rise : 10;
  slew_upper_threshold_pct_rise : 90;
  slew_lower_threshold_pct_fall : 10;
  slew_upper_threshold_pct_fall : 90;
  input_threshold_pct_rise : 50;
  input_threshold_pct_fall : 50;
  output_threshold_pct_rise : 50;
  output_threshold_pct_fall : 50;
  lu_table_template (delay_template_7x7) {{
    variable_1 : input_net_transition;
    variable_2 : total_output_net_capacitance;
    index_1 ("5, 10, 20, 40, 80, 160, 320");
    index_2 ("0.5, 1, 2, 4, 8, 16, 32");
  }}
  power_lut_template (energy_template_7x7) {{
    variable_1 : input_transition_time;
    variable_2 : total_output_net_capacitance;
    index_1 ("5, 10, 20, 40, 80, 160, 320");
    index_2 ("0.5, 1, 2, 4, 8, 16, 32");
  }}
'''
    Path(out_lib).write_text(hdr + "\n".join(chunks) + "\n}\n")
    return str(out_lib), sorted(found)


# ---------- Pillar 1: Formal LEC (Yosys + yosys-abc cec, RTL == routed.v) ----------
def cut_tcff_verilog(in_v: Path, out_v: Path, top_name: str):
    txt = in_v.read_text()
    m_hdr = re.search(rf'(module\s+{re.escape(top_name)}\s*\()(.*?)(\)\s*;)', txt, re.S)
    assert m_hdr, f"module header not found in {in_v}"
    inst_re = re.compile(r'TCFF_1F_QUAD_CUST\s+(?P<inst>\\\S+|\S+)\s*\((?P<pins>[^;]*?)\)\s*;', re.S)
    pin_re = re.compile(r'\.(\w+)\s*\(\s*([^)]*?)\s*\)')
    def fmt_net(n):
        n = n.strip()
        return (n + " ") if n.startswith("\\") else n
    def clean_inst(n):
        n = n.strip()
        if n.startswith("\\"): n = n[1:]
        return re.sub(r'[^A-Za-z0-9_]', '_', n)
    extra_ports, extra_decls, insts = [], [], []
    def repl(m):
        cname = clean_inst(m.group("inst"))
        pins = {k: fmt_net(v) for k, v in pin_re.findall(m.group("pins"))}
        insts.append(cname)
        lines = []
        p_c = f"KP_TCFF_{cname}_CLK"
        extra_ports.append(p_c); extra_decls.append(f"  output {p_c};")
        if "CLK" in pins and pins["CLK"]:
            lines.append(f"  assign {p_c} = {pins['CLK']};")
        for i in range(4):
            pd = f"KP_TCFF_{cname}_D{i}"
            pq = f"KP_TCFF_{cname}_Q{i}"
            extra_ports.extend([pd, pq])
            extra_decls.append(f"  output {pd};")
            extra_decls.append(f"  input {pq};")
            if f"D{i}" in pins and pins[f"D{i}"]:
                lines.append(f"  assign {pd} = {pins[f'D{i}']};")
            else:
                lines.append(f"  assign {pd} = 1'b0;")
            if f"Q{i}" in pins and pins[f"Q{i}"]:
                lines.append(f"  assign {pins[f'Q{i}']} = {pq};")
        return "\n".join(lines)
    body_new = inst_re.sub(repl, txt[m_hdr.end():])
    # Handle ANSI-style ports (input/output inside module header) vs non-ANSI
    hdr_ports = m_hdr.group(2)
    is_ansi = bool(re.search(r'\b(input|output|inout)\b', hdr_ports))
    if is_ansi:
        ansi_extras = []
        for decl in extra_decls:
            ansi_extras.append(decl.strip().rstrip(";"))
        new_hdr = txt[:m_hdr.start(2)] + hdr_ports + ",\n  " + ",\n  ".join(ansi_extras) + m_hdr.group(3) + "\n"
    else:
        new_hdr = txt[:m_hdr.start(2)] + hdr_ports + ",\n  " + ", ".join(extra_ports) + m_hdr.group(3) + "\n" + "\n".join(extra_decls) + "\n"
    out_v.write_text(new_hdr + body_new)
    return set(insts)


def run_lec_one(t):
    t0 = time.time()
    name = t["name"]
    d = WORK / "lec" / name
    d.mkdir(parents=True, exist_ok=True)
    rtl_v = t["dir"] / f"{name}_rtl.v"
    routed_v = t["dir"] / f"{name}_routed.v"
    comb_v = REF / "asap7_comb.v"
    cust_v = REF / "v5_custom_cells_behav.v"
    cust_comb = d / "cust_comb.v"
    cust_comb.write_text(re.sub(r"module\s+TCFF_1F_QUAD_CUST\b.*?endmodule", "", cust_v.read_text(), flags=re.S))

    routed_insts = len(re.findall(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s+\\?\S+\s*\(", routed_v.read_text(), re.M))
    s_rtl = cut_tcff_verilog(rtl_v, d / "rtl_cut.v", name)
    s_rt  = cut_tcff_verilog(routed_v, d / "routed_cut.v", name)

    for tag, vf in [("rtl", d / "rtl_cut.v"), ("routed", d / "routed_cut.v")]:
        blif_p = d / f"{tag}_cut.blif"
        if blif_p.exists() and blif_p.stat().st_size > 1000:
            continue
        ys = d / f"{tag}_blif.ys"
        ys.write_text(f"""
read_verilog {comb_v}
read_verilog {cust_comb}
read_verilog {vf}
hierarchy -check -top {name}
proc; flatten; opt_expr; opt_clean -purge
techmap; aigmap
write_blif {d}/{tag}_cut.blif
""")
        p = subprocess.run(["yosys", "-q", "-l", str(d / f"{tag}_blif.log"), "-s", str(ys)], capture_output=True, text=True, timeout=300)
        if p.returncode != 0:
            return {"name": name, "codec": t["codec"], "wave": t["wave"], "role": t["role"],
                    "status": f"YOSYS_ERR_{tag}", "error": (p.stderr or p.stdout)[-400:], "wall_s": round(time.time()-t0, 2)}

    p_cec = subprocess.run(
        ["yosys-abc", "-c", f"read_blif {d}/rtl_cut.blif; print_stats; cec -v {d}/rtl_cut.blif {d}/routed_cut.blif"],
        capture_output=True, text=True, timeout=300
    )
    log = p_cec.stdout + "\n" + p_cec.stderr
    (d / "abc_cec.log").write_text(log)
    ok = ("Networks are equivalent" in log)
    mio = re.search(r"i/o\s*=\s*(\d+)\s*/\s*(\d+)", log)
    mnd = re.search(r"nd\s*=\s*(\d+)", log)
    mtm = re.search(r"Time\s*=\s*([0-9.]+)\s*sec", log)
    n_po = int(mio.group(2)) if mio else 0
    return {
        "name": name, "codec": t["codec"], "wave": t["wave"], "role": t["role"],
        "status": "PROVEN_EQUIV" if ok else "CHECK_NEEDED",
        "mode": "rtl_vs_routed_tcff_cut_abc_cec",
        "tcff_quads_matched": len(s_rtl & s_rt), "tcff_quads_total": len(s_rt),
        "routed_instances": routed_insts,
        "equiv_cells_proven": n_po if ok else 0, "equiv_cells_total": n_po,
        "abc_pis": int(mio.group(1)) if mio else 0,
        "abc_aig_nodes": int(mnd.group(1)) if mnd else 0,
        "abc_cec_s": float(mtm.group(1)) if mtm else None,
        "wall_s": round(time.time() - t0, 2),
    }


# ---------- Pillar 2: SS Slow-Corner Native-SPEF OpenSTA ----------
def run_sta_one(t, orfs_libs):
    t0 = time.time()
    name = t["name"]
    d = WORK / "sta" / name
    d.mkdir(parents=True, exist_ok=True)
    routed_v = t["dir"] / f"{name}_routed.v"
    spef = t["dir"] / f"{name}.spef"

    # Prepare _R netlist for 0.50V calibrated asap7_used71 libs
    rv_txt = routed_v.read_text()
    rv_r_path = d / f"{name}_routed_R.v"
    rv_r_txt = rv_txt.replace("_ASAP7_75t_SL", "_ASAP7_75t_R")
    rv_r_path.write_text(rv_r_txt)
    used_r_cells = set(re.findall(r"\b([A-Za-z0-9_]+_ASAP7_75t_R)\b", rv_r_txt))

    corners_cfg = [
        ("TT_0700_25C",  t["period_070"], orfs_libs["TT"] + [str(CELLS / "lib/v5_custom_cells_SLVT_TT_0700_25C.lib")], str(routed_v), None, 0.70, 1.0),
        ("SS_0630_100C", t["period_070"], orfs_libs["SS"] + [str(CELLS / "lib/v5_custom_cells_SLVT_SS_0630_85C.lib")], str(routed_v), None, 0.63, 1.0),
        ("TT_0500_55C",  t["period_050"], [str(CELLS / "lib/asap7_used71_SLVT_TT_0500_55C.lib"), str(CELLS / "lib/v5_custom_cells_SLVT_TT_0500_55C.lib")], str(rv_r_path), ("TT", 0.50, 2.05), 0.50, 2.05),
        ("SS_0500_85C",  t["period_050"], [str(CELLS / "lib/asap7_used71_SLVT_SS_0500_85C.lib"), str(CELLS / "lib/v5_custom_cells_SLVT_SS_0500_85C.lib")], str(rv_r_path), ("SS", 0.50, 2.25), 0.50, 2.25),
    ]

    res = {"name": name, "codec": t["codec"], "wave": t["wave"], "role": t["role"], "corners": {}}
    for cname, per, libs, vfile, fb, vdd, dscale in corners_cfg:
        use_libs = list(libs)
        fb_cells = []
        if fb is not None:
            fb_path, fb_cells = extract_missing_cells_fallback(
                used_r_cells, libs[0], orfs_libs[fb[0]], d / f"fb_{cname}.lib", fb[1], fb[2]
            )
            if fb_path:
                use_libs.append(fb_path)
        tcl = d / f"sta_{cname}.tcl"
        lib_cmds = "\n".join(f'read_liberty "{lp}"' for lp in use_libs)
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
puts "===SETUP==="
report_checks -path_delay max -fields {{slew cap input_pins}} -digits 3
puts "===HOLD==="
report_checks -path_delay min -fields {{slew cap input_pins}} -digits 3
puts "===SKEW==="
report_clock_skew -setup -digits 3
puts "===POWER==="
report_power -digits 4
exit
""")
        ct0 = time.time()
        p = subprocess.run([STA_BIN, "-no_init", "-exit", str(tcl)], capture_output=True, text=True, timeout=180)
        log = p.stdout + "\n" + p.stderr
        (d / f"sta_{cname}.log").write_text(log)
        sec_s = log.split("===SETUP===")[1].split("===HOLD===")[0] if "===SETUP===" in log else ""
        sec_h = log.split("===HOLD===")[1].split("===SKEW===")[0] if "===HOLD===" in log else ""
        sec_k = log.split("===SKEW===")[1].split("===POWER===")[0] if "===SKEW===" in log else ""
        sec_p = log.split("===POWER===")[1] if "===POWER===" in log else ""
        ms = re.search(r"([-+]?\d+\.\d+)\s+slack\s+\((?:MET|VIOLATED)\)", sec_s)
        mh = re.search(r"([-+]?\d+\.\d+)\s+slack\s+\((?:MET|VIOLATED)\)", sec_h)
        mk = re.search(r"([-+]?\d+\.\d+)\s+clock skew", sec_k)
        mp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", sec_p, re.M)
        s_wns = float(ms.group(1)) if ms else None
        h_wns = float(mh.group(1)) if mh else None
        skew = abs(float(mk.group(1))) if mk else None
        t_min = (per - s_wns) if s_wns is not None else None
        fmax = round(1000.0 / t_min, 4) if (t_min and t_min > 0) else None
        p_tot_mw = round(float(mp.group(4)) * 1e3, 4) if mp else None
        p_lk_uw = round(float(mp.group(3)) * 1e6, 2) if mp else None
        n_err = len(re.findall(r"Error:", log))
        res["corners"][cname] = {
            "ok": (p.returncode == 0 and s_wns is not None and n_err == 0),
            "period_ps": per, "setup_wns_ps": s_wns, "hold_wns_ps": h_wns,
            "t_min_ps": round(t_min, 2) if t_min else None, "fmax_ghz": fmax,
            "clock_skew_ps": skew, "p_total_mw": p_tot_mw, "p_leakage_uw": p_lk_uw,
            "fallback_cells": fb_cells, "n_errors": n_err, "wall_s": round(time.time() - ct0, 2),
        }
    res["wall_s"] = round(time.time() - t0, 2)
    return res


# ---------- Pillar 3: PDNSim Static IR-Drop (Leaf M5/M6/M7 Mesh @ 55um uBump) ----------
def run_pdnsim_one(t, orfs_libs):
    t0 = time.time()
    name = t["name"]
    d = WORK / "pdnsim" / name
    d.mkdir(parents=True, exist_ok=True)
    def_p = t["dir"] / f"{name}.def"
    spef_p = t["dir"] / f"{name}.spef"

    # Extract die bbox from DEF
    dtxt = def_p.read_text()
    mu = re.search(r"UNITS DISTANCE MICRONS (\d+)", dtxt)
    dbu = float(mu.group(1)) if mu else 1000.0
    md = re.search(r"DIEAREA\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)\s+\(\s*([0-9.-]+)\s+([0-9.-]+)\s*\)", dtxt)
    x0, y0, x1, y1 = [float(md.group(i)) / dbu for i in range(1, 5)]
    w_um, h_um = x1 - x0, y1 - y0

    # Generate 55um HBM3E microbump grid (min 2x2 across die)
    def write_vsrc(path, vval, pitch=55.0):
        nx = max(2, int(round(w_um / pitch)) + 1)
        ny = max(2, int(round(h_um / pitch)) + 1)
        xs = [x0 + w_um * (i + 0.5) / nx for i in range(nx)]
        ys = [y0 + h_um * (j + 0.5) / ny for j in range(ny)]
        lines = [f"{x:.3f},{y:.3f},10.0,{vval:.4f}" for x in xs for y in ys]
        path.write_text("\n".join(lines) + "\n")
        return len(lines)

    cases = {}
    # Build SL-named 0.50V TT lib so PDNSim reads true 0.50V cell power on _ASAP7_75t_SL DEF
    sl50_lib = WORK / "libs_unzipped/asap7_used71_SLVT_TT_0500_55C_SL.lib"
    if not sl50_lib.exists():
        sl50_lib.write_text((CELLS / "lib/asap7_used71_SLVT_TT_0500_55C.lib").read_text().replace("_ASAP7_75t_R", "_ASAP7_75t_SL"))
    # Ensure any fallback cells for 0.50V also have SL names
    used_r = set(re.findall(r"\b([A-Za-z0-9_]+_ASAP7_75t_SL)\b", (t["dir"] / f"{name}_routed.v").read_text()))
    used_r_as_r = {c.replace("_ASAP7_75t_SL", "_ASAP7_75t_R") for c in used_r}
    fb50_r, _ = extract_missing_cells_fallback(used_r_as_r, str(CELLS / "lib/asap7_used71_SLVT_TT_0500_55C.lib"), orfs_libs["TT"], d / "fb50_r.lib", 0.50, 2.05)
    libs_050_sl = [str(sl50_lib), str(CELLS / "lib/v5_custom_cells_SLVT_TT_0500_55C.lib")]
    if fb50_r:
        fb50_sl = d / "fb50_sl.lib"
        fb50_sl.write_text(Path(fb50_r).read_text().replace("_ASAP7_75t_R", "_ASAP7_75t_SL"))
        libs_050_sl.append(str(fb50_sl))

    for vtag, vdd, per, lib_list in [
        ("070v_ubump_55um", 0.70, t["period_070"], orfs_libs["TT"] + [str(CELLS / "lib/v5_custom_cells_SLVT_TT_0700_25C.lib")]),
        ("050v_ubump_55um", 0.50, t["period_050"], libs_050_sl),
    ]:
        cd = d / vtag
        cd.mkdir(parents=True, exist_ok=True)
        vsrc_vdd = cd / "vsrc_vdd.csv"
        vsrc_vss = cd / "vsrc_vss.csv"
        nbumps = write_vsrc(vsrc_vdd, vdd, 55.0)
        write_vsrc(vsrc_vss, 0.0, 55.0)
        tcl = cd / "pdnsim.tcl"
        lib_cmds = "\n".join(f'read_liberty "{lp}"' for lp in lib_list)
        tcl.write_text(f"""
read_lef "{ORFS / 'lef/asap7_tech_1x_201209.lef'}"
read_lef "{ORFS / 'lef/asap7sc7p5t_28_SL_1x_220121a.lef'}"
read_lef "{CELLS / 'lef/v5_custom_cells_ASAP7.lef'}"
{lib_cmds}
read_def "{def_p}"
read_spef "{spef_p}"
source "{ORFS / 'setRC.tcl'}"
create_clock -name clk -period {per} [get_ports clk]
set_propagated_clock [all_clocks]
add_global_connection -net VDD -inst_pattern {{.*}} -pin_pattern {{^VDD$}} -power
add_global_connection -net VSS -inst_pattern {{.*}} -pin_pattern {{^VSS$}} -ground
set_voltage_domain -name CORE -power VDD -ground VSS
define_pdn_grid -name core_grid -voltage_domains CORE
add_pdn_stripe -grid core_grid -layer M1 -width 0.018 -pitch 0.540 -offset 0.000 -followpins
add_pdn_stripe -grid core_grid -layer M5 -width 0.192 -spacing 0.192 -pitch 8.0 -offset 1.5
add_pdn_stripe -grid core_grid -layer M6 -width 0.288 -spacing 0.288 -pitch 12.0 -offset 2.0
add_pdn_stripe -grid core_grid -layer M7 -width 0.416 -spacing 0.416 -pitch 16.0 -offset 2.0
add_pdn_connect -grid core_grid -layers {{M1 M5}}
add_pdn_connect -grid core_grid -layers {{M5 M6}}
add_pdn_connect -grid core_grid -layers {{M6 M7}}
pdngen
puts "===VDD_PDNSIM==="
analyze_power_grid -net VDD -vsrc "{vsrc_vdd}" -outfile "{cd / 'vdd_ir.rpt'}"
puts "===VSS_PDNSIM==="
analyze_power_grid -net VSS -vsrc "{vsrc_vss}" -outfile "{cd / 'vss_ir.rpt'}"
exit
""")
        ct0 = time.time()
        or_env = dict(os.environ, PYTHONHOME="/home/mjtomei/eda/openroad_env", LD_LIBRARY_PATH="/home/mjtomei/eda/openroad_env/lib")
        p = subprocess.run([OR_BIN, "-no_init", "-threads", "2", "-exit", str(tcl)], capture_output=True, text=True, timeout=240, env=or_env)
        log = p.stdout + "\n" + p.stderr
        (cd / "pdnsim.log").write_text(log)

        def parse_psm(sec, is_vss=False):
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
        cases[vtag] = {
            "vdd_v": vdd, "period_ps": per, "pitch_um": 55.0, "n_vsrc_bumps": nbumps,
            "pdn_variant": "leaf_M5_8um_M6_12um_M7_16um",
            "die_um": [round(w_um, 2), round(h_um, 2)],
            "vdd": parse_psm(svdd, False),
            "vss": parse_psm(svss, True),
            "wall_s": round(time.time() - ct0, 2),
        }
    return {"name": name, "codec": t["codec"], "wave": t["wave"], "role": t["role"], "cases": cases, "wall_s": round(time.time() - t0, 2)}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    orfs_libs = gunzip_orfs_libs()

    prev_p = WORK / "trackb_p1_p2_p3.json"
    if prev_p.exists() and all(v.get("status") == "PROVEN_EQUIV" for v in json.loads(prev_p.read_text()).get("pillar1_lec", {}).values()):
        p1 = json.loads(prev_p.read_text())["pillar1_lec"]
        print("=== [Track B] Reusing 6/6 PROVEN_EQUIV Pillar 1 LEC ===", flush=True)
    else:
        print("=== [Track B] Running Pillar 1 (Yosys LEC) across 6 D2/D3/D5 leaf macros ===", flush=True)
        p1 = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for r in ex.map(run_lec_one, TARGETS):
                p1[r["name"]] = r
                print(f"  [P1 {r['status']}] {r['name']:28s} | mode={r.get('mode')} | equiv={r.get('equiv_cells_proven')}/{r.get('equiv_cells_total')} | {r['wall_s']}s", flush=True)

    print("\n=== [Track B] Running Pillar 2 (4-corner SS OpenSTA) across 6 D2/D3/D5 leaf macros ===", flush=True)
    p2 = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_sta_one, t, orfs_libs) for t in TARGETS]
        for f in futs:
            r = f.result()
            p2[r["name"]] = r
            c70 = r["corners"]["TT_0700_25C"]
            c63 = r["corners"]["SS_0630_100C"]
            c50s = r["corners"]["SS_0500_85C"]
            print(f"  [P2] {r['name']:28s} | TT70={c70['fmax_ghz']}G | SS63={c63['fmax_ghz']}G | SS50={c50s['fmax_ghz']}G | err={c70['n_errors']+c63['n_errors']+c50s['n_errors']} | {r['wall_s']}s", flush=True)

    print("\n=== [Track B] Running Pillar 3 (PDNSim 55um uBump @ 0.70V & 0.50V) across 6 D2/D3/D5 leaf macros ===", flush=True)
    p3 = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_pdnsim_one, t, orfs_libs) for t in TARGETS]
        for f in futs:
            r = f.result()
            p3[r["name"]] = r
            v70 = r["cases"]["070v_ubump_55um"]["vdd"]
            v50 = r["cases"]["050v_ubump_55um"]["vdd"]
            print(f"  [P3] {r['name']:28s} | 0.70V: avg={v70['avg_ir_drop_mv']}mV max={v70['worst_ir_drop_mv']}mV ({v70['worst_ir_drop_pct_vdd']}%) | 0.50V: max={v50['worst_ir_drop_mv']}mV ({v50['worst_ir_drop_pct_vdd']}%) | {r['wall_s']}s", flush=True)

    out = {"host": "arch-home", "pillar1_lec": p1, "pillar2_sta": p2, "pillar3_pdnsim": p3}
    (WORK / "trackb_p1_p2_p3.json").write_text(json.dumps(out, indent=2))
    print("\nDONE P1/P2/P3 ->", WORK / "trackb_p1_p2_p3.json", flush=True)

if __name__ == "__main__":
    main()
