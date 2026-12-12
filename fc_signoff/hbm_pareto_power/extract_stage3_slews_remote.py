#!/usr/bin/env python3
"""
Parallel OpenSTA 2.3.1 post-SPEF pin-slew & vectorless-power baseline extractor
designed to run on legion-wsl (/tmp/power_vcd_stage3/) with low priority (nice -n 10,
6 workers) so %33's active OpenROAD P&R is never impacted.

Extracts exact post-SPEF pin slews (actual_rise_transition_max / actual_fall_transition_max
in ps) and OpenSTA -global -activity 0.25 baselines for:
  - %50 FINAL K=32 zsmalloc pc_hbm3e_ctrl_cap_bw (0.70V & 0.50V x SLVT & LVT)
  - %50 FINAL pc_hbm3e_nway_glue_n{2,3,4,6} (0.70V & 0.50V x SLVT & LVT)
  - %33 Waves 1-3 ALL 57 unique GPU-weight-baked macros + 3/3 HFV3 ctrls (0.70V & 0.50V SLVT)
"""
import glob
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

STA = "/home/matt/eda/openroad_env/bin/sta"
ROOT = "/tmp/power_vcd_stage3"
BAKED_ROOT = "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2_baked"
SLEW_DIR = os.path.join(ROOT, "slews")
os.makedirs(SLEW_DIR, exist_ok=True)

LIBS = {
    "070v_SLVT": [
        f"{ROOT}/cache/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        f"{ROOT}/cache/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        f"{ROOT}/cache/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        f"{ROOT}/cache/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
        f"{ROOT}/cache/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
        f"{ROOT}/cache/v5_custom_cells_SLVT_TT_0700_25C.lib",
    ],
    "070v_LVT": [
        f"{ROOT}/stage3_final_cache/stdcell_lvt/asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib",
        f"{ROOT}/stage3_final_cache/stdcell_lvt/asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib",
        f"{ROOT}/stage3_final_cache/stdcell_lvt/asap7sc7p5t_AO_LVT_TT_nldm_211120.lib",
        f"{ROOT}/stage3_final_cache/stdcell_lvt/asap7sc7p5t_OA_LVT_TT_nldm_211120.lib",
        f"{ROOT}/stage3_final_cache/stdcell_lvt/asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib",
        f"{ROOT}/stage3_final_cache/stdcell_lvt/v5_custom_cells_LVT_TT_0700_25C.lib",
    ],
    "050v_SLVT": [
        f"{ROOT}/cache/asap7_used71_SLVT_TT_0500_55C.lib",
        f"{ROOT}/cache/asap7_supp_comb_0500.lib",
        f"{ROOT}/stage3_final_cache/stdcell_lvt/asap7_supp_seq_0500_SLVT.lib",
        f"{ROOT}/cache/v5_custom_cells_SLVT_TT_0500_55C.lib",
    ],
    "050v_LVT": [
        f"{ROOT}/stage3_final_cache/stdcell_lvt/asap7_used71_LVT_TT_0500_55C.lib",
        f"{ROOT}/stage3_final_cache/stdcell_lvt/asap7_supp_comb_0500_LVT.lib",
        f"{ROOT}/stage3_final_cache/stdcell_lvt/asap7_supp_seq_0500_LVT.lib",
        f"{ROOT}/stage3_final_cache/stdcell_lvt/v5_custom_cells_LVT_TT_0500_55C.lib",
    ],
}

# For 0.50V used71 libs that use _ASAP7_75t_R naming on combinational cells, map _SL / _L -> _R on a temp netlist copy
def prepare_netlist_for_sta(v_in, corner, tmp_v):
    if corner == "070v_SLVT":
        return v_in
    # Only cells in asap7_used71 have _ASAP7_75t_R; supp_seq & supp_comb_LVT keep _SL / _L (supp_comb_0500 uses _R!)
    # Inspect which cell names actually exist in LIBS[corner]
    have = set()
    for lp in LIBS[corner]:
        txt = open(lp).read()
        for m in re.finditer(r"cell\s*\(\s*\"?([A-Za-z0-9_]+)\"?\s*\)", txt):
            have.add(m.group(1))
    src = open(v_in).read()
    def repl(m):
        ct = m.group(1)
        if ct in have:
            return ct
        base = re.sub(r"_ASAP7_75t_[A-Z]+$", "", ct)
        for suf in ("_ASAP7_75t_R", "_ASAP7_75t_SL", "_ASAP7_75t_L"):
            if base + suf in have:
                return base + suf
        return ct
    fixed = re.sub(r"\b([A-Za-z0-9_]+_ASAP7_75t_[A-Z]+)\b", repl, src)
    with open(tmp_v, "w") as f:
        f.write(fixed)
    return tmp_v


def detect_top_module_and_clk(v_path):
    txt = open(v_path).read()
    m = re.search(r"\bmodule\s+([A-Za-z0-9_]+)\s*\(([^;]*)\);", txt, re.S)
    mod = m.group(1) if m else os.path.basename(v_path).replace("_routed.v", "")
    ports = m.group(2) if m else ""
    clk_name = None
    for cand in ("clk", "CLK"):
        if re.search(rf"\b{cand}\b", ports):
            clk_name = cand
            break
    return mod, clk_name


def run_one(task):
    key, v_in, spef_in, corner, period_ps = task
    safe_key = key.replace("/", "__")
    slew_out = os.path.join(SLEW_DIR, f"{safe_key}.slew.tsv")
    tcl_path = os.path.join(ROOT, f"run_{safe_key}.tcl")
    tmp_v = os.path.join(ROOT, f"tmp_{safe_key}.v")

    v_use = prepare_netlist_for_sta(v_in, corner, tmp_v)
    mod, clk_name = detect_top_module_and_clk(v_use)

    lib_cmds = "\n".join(f"read_liberty {lp}" for lp in LIBS[corner])
    if clk_name:
        clk_cmds = f"""
create_clock -name clk -period {period_ps} [get_ports {clk_name}]
set_input_transition 20.0 [all_inputs]
set idel [expr {period_ps} * 0.15]
foreach inp [all_inputs] {{
    if {{[get_full_name $inp] ne "{clk_name}"}} {{
        set_input_delay $idel -clock clk $inp
    }}
}}
set_output_delay $idel -clock clk [all_outputs]
set_load 12.0 [all_outputs]
"""
    else:
        clk_cmds = f"""
create_clock -name vclk -period {period_ps}
set_input_transition 20.0 [all_inputs]
set_input_delay 0.0 -clock vclk [all_inputs]
set_output_delay 0.0 -clock vclk [all_outputs]
set_load 12.0 [all_outputs]
"""

    tcl = f"""{lib_cmds}
read_verilog {v_use}
link_design {mod}
read_spef {spef_in}
{clk_cmds}
set wns_max [report_worst_slack -max]
puts "WNS_MAX_DONE"
set_power_activity -global -activity 0.25
report_power
set fp [open "{slew_out}" w]
set n_pins 0
set sum_sr 0.0
set max_sr 0.0
foreach pin [get_pins *] {{
    set sr [get_property $pin actual_rise_transition_max]
    set sf [get_property $pin actual_fall_transition_max]
    if {{[string is double -strict $sr] && [string is double -strict $sf] && $sr > 0.0 && $sf > 0.0}} {{
        puts $fp "[get_full_name $pin] [format %.3f $sr] [format %.3f $sf]"
        incr n_pins
        set sum_sr [expr {{$sum_sr + $sr}}]
        if {{$sr > $max_sr}} {{ set max_sr $sr }}
    }}
}}
close $fp
set avg_sr [expr {{$n_pins > 0 ? $sum_sr / $n_pins : 0.0}}]
puts "SLEW_SUMMARY pins=$n_pins avg_ps=[format %.3f $avg_sr] max_ps=[format %.3f $max_sr]"
exit
"""
    with open(tcl_path, "w") as f:
        f.write(tcl)

    p = subprocess.run(["nice", "-n", "10", STA, "-exit", "-no_init", tcl_path], capture_output=True, text=True)
    # Clean temp files
    for fp in (tcl_path, tmp_v):
        if os.path.exists(fp):
            try:
                os.remove(fp)
            except OSError:
                pass

    out_txt = p.stdout + "\n" + p.stderr
    if p.returncode != 0 or "SLEW_SUMMARY" not in out_txt:
        return key, {"status": "FAIL", "rc": p.returncode, "err": out_txt[-800:]}

    m_wns = re.search(r"worst slack\s+(-?[0-9.eE+-]+)", out_txt)
    wns_ps = float(m_wns.group(1)) if m_wns else 0.0

    m_tot = re.search(
        r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)",
        out_txt,
        re.M,
    )
    p_int_w = float(m_tot.group(1)) if m_tot else 0.0
    p_sw_w = float(m_tot.group(2)) if m_tot else 0.0
    p_leak_w = float(m_tot.group(3)) if m_tot else 0.0
    p_tot_w = float(m_tot.group(4)) if m_tot else 0.0

    m_sl = re.search(r"SLEW_SUMMARY pins=(\d+) avg_ps=([0-9.]+) max_ps=([0-9.]+)", out_txt)
    n_pins = int(m_sl.group(1)) if m_sl else 0
    avg_ps = float(m_sl.group(2)) if m_sl else 0.0
    max_ps = float(m_sl.group(3)) if m_sl else 0.0

    return key, {
        "status": "OK",
        "module": mod,
        "corner": corner,
        "period_ps": period_ps,
        "has_clk": clk_name is not None,
        "wns_ps": round(wns_ps, 3),
        "p_int_mw": round(p_int_w * 1e3, 6),
        "p_sw_mw": round(p_sw_w * 1e3, 6),
        "p_leak_uw": round(p_leak_w * 1e6, 4),
        "p_tot_mw": round(p_tot_w * 1e3, 6),
        "slew_pins": n_pins,
        "slew_avg_ps": avg_ps,
        "slew_max_ps": max_ps,
        "slew_file": f"{safe_key}.slew.tsv",
    }


def main():
    tasks = []
    # 1. %50 FINAL K=32 zsmalloc controller (0.70V @ 1.451 GHz = 689.18 ps; 0.50V @ 0.342 GHz = 2923.98 ps)
    cdir = f"{ROOT}/stage3_final_cache/ctrl_zsmalloc"
    tasks.append(("ctrl_zsmalloc@070v_SLVT", f"{cdir}/pc_hbm3e_ctrl_cap_bw_routed.v", f"{cdir}/pc_hbm3e_ctrl_cap_bw.spef", "070v_SLVT", 689.18))
    tasks.append(("ctrl_zsmalloc@070v_LVT",  f"{cdir}/pc_hbm3e_ctrl_cap_bw_LVT.v",    f"{cdir}/pc_hbm3e_ctrl_cap_bw.spef", "070v_LVT",  689.18))
    tasks.append(("ctrl_zsmalloc@050v_SLVT", f"{cdir}/pc_hbm3e_ctrl_cap_bw_routed.v", f"{cdir}/pc_hbm3e_ctrl_cap_bw.spef", "050v_SLVT", 2923.98))
    tasks.append(("ctrl_zsmalloc@050v_LVT",  f"{cdir}/pc_hbm3e_ctrl_cap_bw_LVT.v",    f"{cdir}/pc_hbm3e_ctrl_cap_bw.spef", "050v_LVT",  2923.98))

    # 2. %50 FINAL N-way glue (N=2,3,4,6)
    for n in (2, 3, 4, 6):
        gdir = f"{ROOT}/stage3_final_cache/nway_glue/pc_hbm3e_nway_glue_n{n}"
        gv = f"{gdir}/pc_hbm3e_nway_glue_n{n}_routed.v"
        gs = f"{gdir}/pc_hbm3e_nway_glue_n{n}.spef"
        tasks.append((f"nway_glue_n{n}@070v_SLVT", gv, gs, "070v_SLVT", 500.0))
        tasks.append((f"nway_glue_n{n}@070v_LVT",  gv, gs, "070v_LVT",  500.0))
        tasks.append((f"nway_glue_n{n}@050v_SLVT", gv, gs, "050v_SLVT", 2000.0))

    # 3. %33 Waves 1-3 ALL 57 unique GPU-weight-baked macros (u0[3], d1[18], d2[34], d3/hfv3[1], d5/hfv3[1])
    baked_list = []
    for dsub in ("u0", "d1", "d2"):
        for sp in sorted(glob.glob(f"{BAKED_ROOT}/{dsub}/*/*.spef")):
            baked_list.append((dsub, sp))
    for dsub, mname in [("d3", "blk_hfv3_online_ctrl_d162"), ("d5", "blk_hfv3_online_ctrl_d384")]:
        sp = f"{BAKED_ROOT}/{dsub}/{mname}/{mname}.spef"
        if os.path.exists(sp):
            baked_list.append((dsub, sp))

    assert len(baked_list) == 57, f"Expected 57 Waves 1-3 baked macros, found {len(baked_list)}"
    for dsub, sp in baked_list:
        mname = os.path.basename(sp)[:-5]
        vp = os.path.join(os.path.dirname(sp), f"{mname}_routed.v")
        tasks.append((f"baked/{dsub}/{mname}@070v_SLVT", vp, sp, "070v_SLVT", 500.0))
        tasks.append((f"baked/{dsub}/{mname}@050v_SLVT", vp, sp, "050v_SLVT", 2000.0))

    print(f"[INFO] Launching {len(tasks)} OpenSTA 2.3.1 runs across 6 workers (nice -n 10)...", flush=True)
    results = {}
    ok = 0
    fail = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for key, res in ex.map(run_one, tasks):
            results[key] = res
            if res["status"] == "OK":
                ok += 1
            else:
                fail += 1
                print(f"[FAIL] {key}: {res.get('err','')[:200]}", flush=True)
            if (ok + fail) % 20 == 0 or (ok + fail) == len(tasks):
                print(f"  progress: {ok+fail}/{len(tasks)} (ok={ok}, fail={fail})", flush=True)

    out_json = os.path.join(ROOT, "stage3_opensta_baselines.json")
    with open(out_json, "w") as f:
        json.dump({"total_tasks": len(tasks), "ok": ok, "fail": fail, "results": results}, f, indent=2)
    print(f"[DONE] {ok}/{len(tasks)} OpenSTA runs succeeded -> {out_json}", flush=True)
    sys.exit(0 if fail == 0 else 1)


if __name__ == "__main__":
    main()
