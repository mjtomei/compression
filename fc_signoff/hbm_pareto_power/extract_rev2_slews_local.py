#!/usr/bin/env python3
"""Local ARM64 OpenSTA 3.2.0 4-corner post-3D-SPEF pin-slew & baseline extractor for pc_hbm3e_ctrl_rev2."""
import json
import math
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

STA = "/home/matt/.local/opensta/bin/sta"
BASE = "/home/matt/compression/fc_signoff/hbm_pareto_power"
CACHE = f"{BASE}/cache"
S3 = f"{BASE}/stage3_final_cache"
R2 = f"{S3}/ctrl_rev2"
SL = f"{S3}/slews"

LIBS = {
    "070v_SLVT": [
        f"{CACHE}/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
        f"{CACHE}/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
        f"{CACHE}/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
        f"{CACHE}/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
        f"{CACHE}/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
        f"{CACHE}/v5_custom_cells_SLVT_TT_0700_25C.lib",
        f"{S3}/antenna_kit/pdn_phys_cells_070v.lib",
    ],
    "070v_LVT": [
        f"{S3}/stdcell_lvt/asap7sc7p5t_INVBUF_LVT_TT_nldm_220122.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_SIMPLE_LVT_TT_nldm_211120.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_AO_LVT_TT_nldm_211120.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_OA_LVT_TT_nldm_211120.lib",
        f"{S3}/stdcell_lvt/asap7sc7p5t_SEQ_LVT_TT_nldm_220123.lib",
        f"{S3}/stdcell_lvt/v5_custom_cells_LVT_TT_0700_25C.lib",
        f"{S3}/antenna_kit/pdn_phys_cells_070v.lib",
    ],
    "050v_SLVT": [
        f"{CACHE}/asap7_used71_SLVT_TT_0500_55C.lib",
        f"{CACHE}/asap7_supp_comb_0500.lib",
        f"{S3}/stdcell_lvt/asap7_supp_seq_0500_SLVT.lib",
        f"{CACHE}/v5_custom_cells_SLVT_TT_0500_55C.lib",
        f"{S3}/antenna_kit/pdn_phys_cells_050v.lib",
    ],
    "050v_LVT": [
        f"{S3}/stdcell_lvt/asap7_used71_LVT_TT_0500_55C.lib",
        f"{S3}/stdcell_lvt/asap7_supp_comb_0500_LVT.lib",
        f"{S3}/stdcell_lvt/asap7_supp_seq_0500_LVT.lib",
        f"{S3}/stdcell_lvt/v5_custom_cells_LVT_TT_0500_55C.lib",
        f"{S3}/antenna_kit/pdn_phys_cells_050v.lib",
    ],
}


def prepare_netlist_for_sta(v_in, corner, tmp_v):
    if corner in ("070v_SLVT", "070v_LVT"):
        return v_in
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


def run_one(task):
    tag, vfile, spef, corner, period_ps = task
    out_tsv = os.path.join(SL, f"{tag}.slew.tsv")
    tmp_v = None
    if corner.startswith("050v"):
        tf_v = tempfile.NamedTemporaryFile("w", suffix=".v", delete=False)
        tf_v.close()
        tmp_v = tf_v.name
        v_use = prepare_netlist_for_sta(vfile, corner, tmp_v)
    else:
        v_use = vfile

    lib_cmds = "\n".join(f'read_liberty "{lp}"' for lp in LIBS[corner])
    tcl = f"""{lib_cmds}
read_verilog "{v_use}"
link_design pc_hbm3e_ctrl_rev2
read_spef "{spef}"
create_clock -name clk -period {period_ps:.2f} [get_ports clk]
set_propagated_clock [all_clocks]
set_input_transition 20.0 [all_inputs]
set_load 2.0 [all_outputs]
foreach inp [all_inputs] {{
  if {{[get_full_name $inp] ne "clk"}} {{
    set_input_delay 50.0 -clock clk $inp
  }}
}}
set_output_delay 50.0 -clock clk [all_outputs]
report_wns
puts "WNS_PS [sta::worst_slack -max]"
puts "HOLD_WNS_PS [sta::worst_slack -min]"
report_power
set fh [open "{out_tsv}" w]
set n_tot 0
set n_clk_dff 0
set n_clk_dff_bad 0
foreach inst [get_cells *] {{
  set ref [get_property $inst ref_name]
  set is_dff [string match "DFF*" $ref]
  foreach pin [get_pins -of_objects $inst] {{
    set pname [get_full_name $pin]
    set sr [get_property $pin slew_max_rise]
    set sf [get_property $pin slew_max_fall]
    if {{$sr eq "" || $sf eq ""}} {{ continue }}
    puts $fh "$pname $sr $sf"
    incr n_tot
    if {{$is_dff && [string match "*/CLK" $pname]}} {{
      incr n_clk_dff
      if {{$sr > 1e6 || $sf > 1e6 || [string match "*inf*" [string tolower $sr]] || [string match "*nan*" [string tolower $sr]]}} {{
        incr n_clk_dff_bad
      }}
    }}
  }}
}}
close $fh
puts "SLEW_DUMP_DONE tot=$n_tot dff_clk=$n_clk_dff dff_clk_bad=$n_clk_dff_bad"
exit
"""
    with tempfile.NamedTemporaryFile("w", suffix=".tcl", delete=False) as tf:
        tf.write(tcl)
        tcl_p = tf.name
    try:
        p = subprocess.run([STA, "-no_init", "-exit", tcl_p], capture_output=True, text=True, timeout=600)
        out = p.stdout + "\n" + p.stderr
    finally:
        os.unlink(tcl_p)
        if tmp_v and os.path.exists(tmp_v):
            os.unlink(tmp_v)

    bb_warns = len(re.findall(r"Creating black box", out))
    mw = re.search(r"WNS_PS\s+([-\deE.+]+)", out)
    mh = re.search(r"HOLD_WNS_PS\s+([-\deE.+]+)", out)
    md = re.search(r"SLEW_DUMP_DONE tot=(\d+) dff_clk=(\d+) dff_clk_bad=(\d+)", out)
    mp = re.search(r"^Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", out, re.MULTILINE)
    if p.returncode != 0 or not md or not mp:
        return tag, {"status": "FAIL", "rc": p.returncode, "bb_warns": bb_warns, "tail": out[-1200:]}

    # Check if OpenSTA 3.2 wrote slews in seconds (e.g. ~3e-11) or ps (~30.0); normalize to ps!
    samples = []
    with open(out_tsv) as fh:
        for ln in fh:
            ps = ln.split()
            if len(ps) == 3:
                sr = float(ps[1])
                if math.isfinite(sr) and 0.0 < sr < 1e6:
                    samples.append(sr)
                    if len(samples) >= 500:
                        break
    med = sorted(samples)[len(samples)//2] if samples else 30.0
    scale_to_ps = 1e12 if med < 1e-6 else 1.0
    if scale_to_ps != 1.0:
        # Rewrite TSV in picoseconds so vcd_timebased_power reads ps directly
        tmp_tsv = out_tsv + ".tmp"
        with open(out_tsv) as fin, open(tmp_tsv, "w") as fout:
            for ln in fin:
                ps = ln.split()
                if len(ps) == 3:
                    sr, sf = float(ps[1]), float(ps[2])
                    sr_o = sr * scale_to_ps if (math.isfinite(sr) and sr < 1e6) else sr
                    sf_o = sf * scale_to_ps if (math.isfinite(sf) and sf < 1e6) else sf
                    fout.write(f"{ps[0]} {sr_o:.3f} {sf_o:.3f}\n")
        os.replace(tmp_tsv, out_tsv)

    n_fin = n_inf = 0
    sm = mx = 0.0
    with open(out_tsv) as fh:
        for ln in fh:
            ps = ln.split()
            if len(ps) == 3:
                sr, sf = float(ps[1]), float(ps[2])
                if math.isfinite(sr) and math.isfinite(sf) and sr < 1e6 and sf < 1e6:
                    n_fin += 1
                    sm += 0.5 * (sr + sf)
                    mx = max(mx, sr, sf)
                else:
                    n_inf += 1

    p_int_mw = round(float(mp.group(1)) * 1e3, 4)
    p_sw_mw  = round(float(mp.group(2)) * 1e3, 4)
    p_leak_uw = round(float(mp.group(3)) * 1e6, 2)
    p_tot_mw = round(float(mp.group(4)) * 1e3, 4)
    wns_raw = float(mw.group(1)) if mw else 0.0
    hld_raw = float(mh.group(1)) if mh else 0.0
    wns_ps = round(wns_raw * 1e12 if abs(wns_raw) < 1e-3 else wns_raw, 2)
    hld_ps = round(hld_raw * 1e12 if abs(hld_raw) < 1e-3 else hld_raw, 2)
    return tag, {
        "status": "OK",
        "module": "pc_hbm3e_ctrl_rev2",
        "corner": corner,
        "period_ps": period_ps,
        "bb_warns": bb_warns,
        "slew_unit_scale": scale_to_ps,
        "wns_ps": wns_ps,
        "hold_wns_ps": hld_ps,
        "p_int_mw": p_int_mw,
        "p_sw_mw": p_sw_mw,
        "p_leak_uw": p_leak_uw,
        "p_tot_mw": p_tot_mw,
        "slew_total_pins": int(md.group(1)),
        "slew_finite_pins": n_fin,
        "slew_inf_pins": n_inf,
        "slew_avg_ps": round(sm / max(1, n_fin), 2),
        "slew_max_ps": round(mx, 2),
        "dff_clk_pins": int(md.group(2)),
        "dff_clk_bad": int(md.group(3)),
        "slew_file": os.path.basename(out_tsv),
    }


def main():
    t0 = time.time()
    tasks = [
        ("ctrl_rev2@070v_SLVT", f"{R2}/pc_hbm3e_ctrl_rev2_routed.v", f"{R2}/pc_hbm3e_ctrl_rev2.spef", "070v_SLVT", 1675.0),
        ("ctrl_rev2@070v_LVT",  f"{R2}/pc_hbm3e_ctrl_rev2_LVT.v",    f"{R2}/pc_hbm3e_ctrl_rev2.spef", "070v_LVT",  1940.0),
        ("ctrl_rev2@050v_SLVT", f"{R2}/pc_hbm3e_ctrl_rev2_routed.v", f"{R2}/pc_hbm3e_ctrl_rev2.spef", "050v_SLVT", 3500.0),
        ("ctrl_rev2@050v_LVT",  f"{R2}/pc_hbm3e_ctrl_rev2_LVT.v",    f"{R2}/pc_hbm3e_ctrl_rev2.spef", "050v_LVT",  4600.0),
    ]
    res = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, r in ex.map(run_one, tasks):
            res[k] = r
            print(f"  [{k}] {r['status']} bb={r.get('bb_warns')} dff_clk={r.get('dff_clk_pins')} bad={r.get('dff_clk_bad')} "
                  f"pins={r.get('slew_finite_pins')}/{r.get('slew_total_pins')} (inf={r.get('slew_inf_pins')}) "
                  f"avg={r.get('slew_avg_ps')}ps max={r.get('slew_max_ps')}ps "
                  f"P_tot={r.get('p_tot_mw')}mW leak={r.get('p_leak_uw')}uW wns={r.get('wns_ps')}ps hld={r.get('hold_wns_ps')}ps", flush=True)
    out_j = f"{S3}/rev2_opensta_baselines.json"
    open(out_j, "w").write(json.dumps(res, indent=2) + "\n")
    print(f"[DONE] 4/4 local OpenSTA 3.2.0 extractions in {time.time()-t0:.1f}s -> {out_j}", flush=True)
    assert all(r["status"] == "OK" and r["bb_warns"] == 0 and r["dff_clk_pins"] == 15365 and r["dff_clk_bad"] == 0 for r in res.values()), f"Check failed: {res}"


if __name__ == "__main__":
    main()
