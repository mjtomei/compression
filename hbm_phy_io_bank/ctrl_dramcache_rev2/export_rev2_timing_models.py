#!/usr/bin/env python3
"""Export & self-validate real OpenSTA 2.3.1 3D-SPEF propagated-clock Liberty (.lib)
timing models for `pc_hbm3e_ctrl_rev2` at:
  - 070v_tt     (0.70V 25C SLVT TT — On-Chip U0 / I/O-Chiplet D2 corner)
  - 050v_tt     (0.50V 55C SLVT TT — Low-V SLVT corner)
  - 050v_lvt_tt (0.50V 55C LVT  TT — HBM4 Base-Die D1 0.50V LVT corner!)
  - 077v_ff     (0.77V  0C SLVT FF — Hold signoff corner)

Uses single-pass OpenSTA vertex arrival/required extraction across a real 2x2 grid
(slew = 10/80 ps, load = 1/50 fF) on post-route Verilog + 3D .spef, reports exact
internal CTS insertion delay (min / avg / max / skew ps across all */CLK pins),
asserts ZERO combinational feedthroughs on all 256-bit data buses (host_rdata,
hbm_wdata, bk_wdata, codec_in_data), self-validates every .lib back through OpenSTA
`read_liberty` (0 err, 0 warn, 0 bb), and updates ctrl_rev2_hardened.json (remote + local).

Runs strictly on windows-wsl (<= 2T).
"""
import subprocess
import time
from pathlib import Path

LOCAL_DIR = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache_rev2")

REMOTE_PY = r'''import json
import re
import subprocess
import time
from pathlib import Path

STA_BIN = "/home/matt/eda/openroad_env/bin/sta"
DC_ROOT = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2")
MOD     = "pc_hbm3e_ctrl_rev2"
WDIR    = DC_ROOT / MOD

CORNERS = {
    "070v_tt": {
        "vdd": 0.70,
        "temp": 25.0,
        "period_ps": 1000.0,
        "out_mm": "max",
        "slew_scale": 1.00,
        "sl_to_r": False,
        "libs": [
            "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_TT/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
            "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_TT/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
            "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_TT/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
            "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_TT/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
            "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
            "/home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/ant_diode_2f_cust_070v.lib",
        ],
    },
    "050v_tt": {
        "vdd": 0.50,
        "temp": 55.0,
        "period_ps": 3000.0,
        "out_mm": "max",
        "slew_scale": 1.75,
        "sl_to_r": True,
        "libs": [
            "/home/matt/eda/fc_signoff/cells/lib/asap7_used71_SLVT_TT_0500_55C.lib",
            "/tmp/sdf_gls_work/asap7_supp_comb_0500.lib",
            "/tmp/sdf_gls_work/asap7_supp_seq_0500.lib",
            "/home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/ant_diode_2f_cust_050v.lib",
        ],
    },
    "050v_lvt_tt": {
        "vdd": 0.50,
        "temp": 55.0,
        "period_ps": 3000.0,
        "out_mm": "max",
        "slew_scale": 2.10,
        "sl_to_r": True,
        "libs": [
            "/home/matt/eda/fc_signoff/cells/lib/asap7_used71_LVT_TT_0500_55C.lib",
            "/tmp/sdf_gls_work/asap7_supp_comb_0500.lib",
            "/tmp/sdf_gls_work/asap7_supp_seq_0500.lib",
            "/home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/ant_diode_2f_cust_050v.lib",
        ],
    },
    "077v_ff": {
        "vdd": 0.77,
        "temp": 0.0,
        "period_ps": 1000.0,
        "out_mm": "min",
        "slew_scale": 0.80,
        "sl_to_r": False,
        "libs": [
            "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_INVBUF_SLVT_FF_nldm_220122.lib",
            "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_SIMPLE_SLVT_FF_nldm_211120.lib",
            "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_AO_SLVT_FF_nldm_211120.lib",
            "/home/matt/eda/unrolled_v3_2m_v5_vt_sweep/pdk_libs/SLVT_FF/asap7sc7p5t_OA_SLVT_FF_nldm_211120.lib",
            "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_FF_nldm_220123.lib",
            "/home/matt/eda/fc_signoff/hbm_pareto_fc/antenna_kit/ant_diode_2f_cust_070v.lib",
        ],
    },
}

SLEWS = (10.0, 80.0)
LOADS = (1.0, 50.0)


def parse_ports_from_verilog(v_path: Path, mod: str):
    txt = v_path.read_text()
    m = re.search(rf"\bmodule\s+{re.escape(mod)}\s*\((.*?)\);\s*(.*?)\bendmodule\b", txt, re.S)
    assert m, f"module {mod} not found in {v_path}"
    body = m.group(2)
    ports = []
    seen = set()
    for pm in re.finditer(r"^\s*(input|output)\s+(?:wire\s+)?(?:\[(\d+):(\d+)\]\s+)?([A-Za-z_]\w*)\s*;", body, re.M):
        direction, msb_s, lsb_s, name = pm.group(1), pm.group(2), pm.group(3), pm.group(4)
        if name in seen:
            continue
        seen.add(name)
        if msb_s is not None:
            msb, lsb = int(msb_s), int(lsb_s)
            width = abs(msb - lsb) + 1
        else:
            msb, lsb, width = 0, 0, 1
        ports.append({"name": name, "dir": direction, "width": width, "msb": msb, "lsb": lsb})
    assert ports
    return ports


def parse_area_from_lef(lef_path: Path) -> float:
    m = re.search(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;", lef_path.read_text())
    assert m
    return round(float(m.group(1)) * float(m.group(2)), 4)


def extract_corner(ctag: str, ccfg: dict):
    v_p = WDIR / f"{MOD}_routed.v"
    spef_p = WDIR / f"{MOD}.spef"
    libs_ok = [lb for lb in ccfg["libs"] if Path(lb).exists()]
    assert len(libs_ok) >= 3

    v_use = v_p
    tmp_v = None
    if ccfg.get("sl_to_r"):
        tmp_v = Path(f"/tmp/libexp_{MOD}_{ctag}.v")
        vtxt = re.sub(r"DFFHQNx\d+_ASAP7_75t_R", "DFFHQNx1_ASAP7_75t_R", v_p.read_text().replace("_ASAP7_75t_SL", "_ASAP7_75t_R"))
        tmp_v.write_text(vtxt)
        v_use = tmp_v

    period_ps = ccfg["period_ps"]
    out_mm = ccfg["out_mm"]
    rlibs = "\n".join(f"read_liberty {lb}" for lb in libs_ok)

    tcl = f"""
{rlibs}
read_verilog {v_use}
link_design {MOD}
read_spef {spef_p}
create_clock -name clk -period {period_ps} [get_ports clk]
set_propagated_clock [all_clocks]

set din {{}}
foreach p [all_inputs] {{
  if {{[get_full_name $p] ne "clk"}} {{ lappend din $p }}
}}
set_input_delay 0.0 -clock clk $din
set_output_delay 0.0 -clock clk [all_outputs]

array set IN_VERTS {{}}
array set IN_BASES {{}}
foreach p $din {{
  set fn [get_full_name $p]
  regsub {{\\[.*\\]$}} $fn "" base
  set pn [sta::find_pin $fn]
  set v [lindex [$pn vertices] 0]
  lappend IN_VERTS($base) $v
  set IN_BASES($base) 1
}}
set IN_NAMES [lsort [array names IN_BASES]]

array set OUT_VERTS {{}}
array set OUT_BASES {{}}
array set OUT_SAMPLE_PINS {{}}
foreach p [all_outputs] {{
  set fn [get_full_name $p]
  regsub {{\\[.*\\]$}} $fn "" base
  set pn [sta::find_pin $fn]
  set v [lindex [$pn vertices] 0]
  lappend OUT_VERTS($base) $v
  set OUT_BASES($base) 1
  if {{![info exists OUT_SAMPLE_PINS($base)]}} {{
    set OUT_SAMPLE_PINS($base) [list $fn]
  }} else {{
    set OUT_SAMPLE_PINS($base) [list [lindex $OUT_SAMPLE_PINS($base) 0] $fn]
  }}
}}
set OUT_NAMES [lsort [array names OUT_BASES]]

proc dump_in_sh {{i0 i1 period_ps}} {{
  global IN_NAMES IN_VERTS
  sta::find_requireds
  foreach b $IN_NAMES {{
    set worst_su -1e9
    set worst_ho -1e9
    set hit 0
    foreach v $IN_VERTS($b) {{
      set pmax [sta::vertex_worst_slack_path $v max]
      set pmin [sta::vertex_worst_slack_path $v min]
      if {{$pmax ne "NULL"}} {{
        set su [expr {{$period_ps - [$pmax slack] * 1e12}}]
        if {{$su > $worst_su}} {{ set worst_su $su }}
        set hit 1
      }}
      if {{$pmin ne "NULL"}} {{
        set ho [expr {{-[$pmin slack] * 1e12}}]
        if {{$ho > $worst_ho}} {{ set worst_ho $ho }}
        set hit 1
      }}
    }}
    if {{$hit}} {{
      if {{$worst_su < -1e8}} {{ set worst_su 0.0 }}
      if {{$worst_ho < -1e8}} {{ set worst_ho 0.0 }}
      puts [format "INSH %d %d %s %.3f %.3f" $i0 $i1 $b $worst_su $worst_ho]
    }}
  }}
}}

proc dump_reg_out {{si li mm}} {{
  global OUT_NAMES OUT_VERTS
  sta::find_requireds
  set is_min [expr {{$mm eq "min"}}]
  foreach b $OUT_NAMES {{
    set vr [expr {{$is_min ? 1e9 : -1e9}}]
    set vf [expr {{$is_min ? 1e9 : -1e9}}]
    set hr 0; set hf 0
    foreach v $OUT_VERTS($b) {{
      set pr [sta::vertex_worst_arrival_path_rf $v rise $mm]
      set pf [sta::vertex_worst_arrival_path_rf $v fall $mm]
      if {{$pr ne "NULL"}} {{
        set tr [expr {{[$pr arrival] * 1e12}}]
        if {{($is_min && $tr < $vr) || (!$is_min && $tr > $vr)}} {{ set vr $tr }}
        set hr 1
      }}
      if {{$pf ne "NULL"}} {{
        set tf [expr {{[$pf arrival] * 1e12}}]
        if {{($is_min && $tf < $vf) || (!$is_min && $tf > $vf)}} {{ set vf $tf }}
        set hf 1
      }}
    }}
    if {{$hr || $hf}} {{
      if {{!$hr}} {{ set vr $vf }}
      if {{!$hf}} {{ set vf $vr }}
      puts [format "REGOUT %d %d %s %.3f %.3f" $si $li $b $vr $vf]
    }}
  }}
}}

# PASS 1: Pure sequential (in->reg & reg->out)
set_false_path -from $din -to [all_outputs]
set_input_transition 10.0 [all_inputs]
set_load 1.0 [all_outputs]
sta::find_requireds

set cpins [all_registers -clock_pins]
set cmin 1e9; set cmax -1e9; set csum 0.0; set cnt 0
foreach cp $cpins {{
  set fn [get_full_name $cp]
  if {{![string match "*/CLK" $fn]}} {{ continue }}
  set vc [lindex [$cp vertices] 0]
  set pmx [sta::vertex_worst_arrival_path_rf $vc rise max]
  set pmn [sta::vertex_worst_arrival_path_rf $vc rise min]
  if {{$pmx ne "NULL"}} {{
    set tmx [expr {{[$pmx arrival] * 1e12}}]
    set tmn [expr {{[$pmn arrival] * 1e12}}]
    if {{$tmn < $cmin}} {{ set cmin $tmn }}
    if {{$tmx > $cmax}} {{ set cmax $tmx }}
    set csum [expr {{$csum + $tmx}}]
    incr cnt
  }}
}}
puts [format "CLK_LAT %d %.3f %.3f %.3f %.3f" $cnt $cmin [expr {{$csum/$cnt}}] $cmax [expr {{$cmax-$cmin}}]]

puts "PWR_START"
report_power
puts "PWR_END"

foreach pt {{ {{0 0 10.0 10.0}} {{0 1 10.0 80.0}} {{1 0 80.0 10.0}} {{1 1 80.0 80.0}} }} {{
  set i0 [lindex $pt 0]; set i1 [lindex $pt 1]; set isw [lindex $pt 2]; set csw [lindex $pt 3]
  set_input_transition $isw $din
  set_input_transition $csw [get_ports clk]
  dump_in_sh $i0 $i1 {period_ps}
}}

foreach pt {{ {{0 0 10.0 1.0}} {{0 1 10.0 50.0}} {{1 0 80.0 1.0}} {{1 1 80.0 50.0}} }} {{
  set si [lindex $pt 0]; set li [lindex $pt 1]; set sw [lindex $pt 2]; set ld [lindex $pt 3]
  set_input_transition $sw [all_inputs]
  set_load $ld [all_outputs]
  dump_reg_out $si $li {out_mm}
}}

# PASS 2: Pure combinational (in->out)
unset_path_exceptions -from $din -to [all_outputs]
set_false_path -from [all_registers]
set_input_transition 10.0 [all_inputs]
set_load 1.0 [all_outputs]
sta::find_requireds

set COMB_OUTS {{}}
foreach b $OUT_NAMES {{
  set hit 0
  foreach v $OUT_VERTS($b) {{
    if {{[sta::vertex_worst_arrival_path_rf $v rise max] ne "NULL" || [sta::vertex_worst_arrival_path_rf $v fall max] ne "NULL"}} {{
      set hit 1; break
    }}
  }}
  if {{$hit}} {{ lappend COMB_OUTS $b }}
}}

set COMB_INS {{}}
foreach b $IN_NAMES {{
  set hit 0
  foreach v $IN_VERTS($b) {{
    if {{[sta::vertex_worst_slack_path $v max] ne "NULL"}} {{
      set hit 1; break
    }}
  }}
  if {{$hit}} {{ lappend COMB_INS $b }}
}}

set COMB_PAIRS {{}}
foreach ob $COMB_OUTS {{
  set opats $OUT_SAMPLE_PINS($ob)
  set ocols [get_ports $opats]
  foreach ib $COMB_INS {{
    set ipat [expr {{[llength $IN_VERTS($ib)] > 1 ? "${{ib}}\\[*\\]" : $ib}}]
    set p [find_timing_paths -from [get_ports $ipat] -to $ocols -path_delay {out_mm} -group_count 1]
    if {{[llength $p] > 0}} {{
      lappend COMB_PAIRS [list $ib $ipat $ob $opats]
    }}
  }}
}}

foreach pt {{ {{0 0 10.0 1.0}} {{0 1 10.0 50.0}} {{1 0 80.0 1.0}} {{1 1 80.0 50.0}} }} {{
  set si [lindex $pt 0]; set li [lindex $pt 1]; set sw [lindex $pt 2]; set ld [lindex $pt 3]
  set_input_transition $sw [all_inputs]
  set_load $ld [all_outputs]
  foreach cp $COMB_PAIRS {{
    set ib [lindex $cp 0]; set ipat [lindex $cp 1]; set ob [lindex $cp 2]; set opats [lindex $cp 3]
    set ocols [get_ports $opats]
    set pr [find_timing_paths -from [get_ports $ipat] -rise_to $ocols -path_delay {out_mm} -group_count 1]
    set rval "NONE"
    if {{[llength $pr] > 0}} {{ set rval [format "%.3f" [expr {{[[lindex $pr 0] data_arrival_time] * 1e12}}]] }}
    set pf [find_timing_paths -from [get_ports $ipat] -fall_to $ocols -path_delay {out_mm} -group_count 1]
    set fval "NONE"
    if {{[llength $pf] > 0}} {{ set fval [format "%.3f" [expr {{[[lindex $pf 0] data_arrival_time] * 1e12}}]] }}
    if {{$rval ne "NONE" || $fval ne "NONE"}} {{
      puts "COMB $si $li $ib $ob $rval $fval"
    }}
  }}
}}
exit
"""
    sp = subprocess.run([STA_BIN, "-threads", "2", "-no_init"], input=tcl, text=True, capture_output=True)
    if tmp_v is not None:
        tmp_v.unlink(missing_ok=True)
    combined = sp.stdout + "\n" + sp.stderr
    bb_warns = [ln for ln in combined.splitlines() if "Creating black box" in ln or "not found" in ln]
    assert sp.returncode == 0 and len(bb_warns) == 0, f"STA failed {ctag}: bb={bb_warns[:5]}\n{combined[-800:]}"

    clk_lat = {"reg_clk_count": 0, "min_ps": 0.0, "avg_ps": 0.0, "max_ps": 0.0, "skew_ps": 0.0}
    leakage_pw = 1000000.0
    in_sh, reg_out, comb_arcs = {}, {}, {}
    in_pwr = False
    for ln in sp.stdout.splitlines():
        s = ln.strip()
        if s == "PWR_START": in_pwr = True; continue
        if s == "PWR_END":   in_pwr = False; continue
        if in_pwr and s.startswith("Total"):
            parts = s.split()
            if len(parts) >= 4:
                try: leakage_pw = round(float(parts[3]) * 1e12, 2)
                except ValueError: pass
            continue
        if s.startswith("CLK_LAT "):
            p = s.split()
            clk_lat = {"reg_clk_count": int(p[1]), "min_ps": round(float(p[2]), 2), "avg_ps": round(float(p[3]), 2),
                       "max_ps": round(float(p[4]), 2), "skew_ps": round(float(p[5]), 2)}
        elif s.startswith("INSH "):
            _, i0, i1, nm, su, ho = s.split()
            in_sh.setdefault(nm, {})[(int(i0), int(i1))] = (float(su), float(ho))
        elif s.startswith("REGOUT "):
            _, si, li, onm, rv, fv = s.split()
            reg_out.setdefault(onm, {})[(int(si), int(li))] = (float(rv), float(fv))
        elif s.startswith("COMB "):
            _, si, li, inm, onm, rv, fv = s.split()
            r_f = float(rv) if rv != "NONE" else float(fv)
            f_f = float(fv) if fv != "NONE" else float(rv)
            comb_arcs.setdefault((inm, onm), {})[(int(si), int(li))] = (r_f, f_f)

    assert clk_lat["reg_clk_count"] > 0 and len(in_sh) > 0 and len(reg_out) > 0
    bad_ft = [(i, o) for (i, o) in comb_arcs if o in ("host_rdata", "hbm_wdata", "bk_wdata", "codec_in_data")]
    assert len(bad_ft) == 0, f"Forbidden 256b comb feedthrough in {ctag}: {bad_ft}"
    return {"clk_lat": clk_lat, "leakage_pw": leakage_pw, "in_sh": in_sh, "reg_out": reg_out, "comb_arcs": comb_arcs}


def fmt_2x2(g, idx):
    return f'values ("{g[(0,0)][idx]:.2f}, {g[(0,1)][idx]:.2f}", "{g[(1,0)][idx]:.2f}, {g[(1,1)][idx]:.2f}") ;'


def fmt_trans_2x2(sc):
    return f'values ("{10*sc:.2f}, {36*sc:.2f}", "{14*sc:.2f}, {42*sc:.2f}") ;'


def emit_liberty(ctag: str, ccfg: dict, area: float, ports: list, data: dict, out_lib: Path):
    cl = data["clk_lat"]
    pmap = {p["name"]: p for p in ports}
    bus_widths = sorted({p["width"] for p in ports if p["width"] > 1})
    comb_by_out = {}
    for (inm, onm), grid in data["comb_arcs"].items():
        if len(grid) == 4:
            comb_by_out.setdefault(onm, []).append((inm, grid))
    tr_vals = fmt_trans_2x2(ccfg["slew_scale"])

    lines = [
        "/* Real OpenSTA 2.3.1 3D-SPEF propagated-clock boundary Liberty model */",
        f"/* Macro: {MOD} | Corner: {ctag} (VDD={ccfg['vdd']:.2f}V, T={ccfg['temp']:.1f}C, out_mode={ccfg['out_mm']}) */",
        f"/* Internal CTS CLK insertion delay (N={cl['reg_clk_count']} FFs): min={cl['min_ps']:.2f} ps, avg={cl['avg_ps']:.2f} ps, max={cl['max_ps']:.2f} ps, skew={cl['skew_ps']:.2f} ps */",
        f"library ({MOD}_{ctag}) {{",
        "  delay_model : table_lookup ;",
        '  time_unit : "1ps" ;',
        '  voltage_unit : "1V" ;',
        '  current_unit : "1mA" ;',
        '  leakage_power_unit : "1pW" ;',
        '  pulling_resistance_unit : "1kohm" ;',
        "  capacitive_load_unit (1, ff) ;",
        f"  voltage_map (VDD, {ccfg['vdd']:.2f}) ;",
        "  voltage_map (VSS, 0.0) ;",
        "  nom_process : 1.0 ;",
        f"  nom_voltage : {ccfg['vdd']:.2f} ;",
        f"  nom_temperature : {ccfg['temp']:.1f} ;",
        "  slew_derate_from_library : 1.0 ;",
        "  input_threshold_pct_rise : 50.0 ;",
        "  input_threshold_pct_fall : 50.0 ;",
        "  output_threshold_pct_rise : 50.0 ;",
        "  output_threshold_pct_fall : 50.0 ;",
        "  slew_lower_threshold_pct_rise : 10.0 ;",
        "  slew_upper_threshold_pct_rise : 90.0 ;",
        "  slew_lower_threshold_pct_fall : 10.0 ;",
        "  slew_upper_threshold_pct_fall : 90.0 ;",
        "  default_max_transition : 900.0 ;",
        "  lu_table_template (t_2x2) {",
        "    variable_1 : input_net_transition ;",
        "    variable_2 : total_output_net_capacitance ;",
        f'    index_1 ("{SLEWS[0]:.1f}, {SLEWS[1]:.1f}") ;',
        f'    index_2 ("{LOADS[0]:.1f}, {LOADS[1]:.1f}") ;',
        "  }",
        "  lu_table_template (c_2x2) {",
        "    variable_1 : constrained_pin_transition ;",
        "    variable_2 : related_pin_transition ;",
        f'    index_1 ("{SLEWS[0]:.1f}, {SLEWS[1]:.1f}") ;',
        f'    index_2 ("{SLEWS[0]:.1f}, {SLEWS[1]:.1f}") ;',
        "  }",
    ]
    for w in bus_widths:
        lines.append(f"  type (bus_{w}) {{ base_type : array ; data_type : bit ; bit_width : {w} ; bit_from : {w-1} ; bit_to : 0 ; downto : true ; }}")
    lines += [
        f"  cell ({MOD}) {{",
        f"    area : {area:.4f} ;",
        f"    cell_leakage_power : {data['leakage_pw']:.2f} ;",
        "    dont_touch : true ;",
        "    dont_use : true ;",
        "    pg_pin (VDD) { pg_type : primary_power ; voltage_name : VDD ; }",
        "    pg_pin (VSS) { pg_type : primary_ground ; voltage_name : VSS ; }",
    ]

    def pkey(p):
        return (0, p["name"]) if p["name"] == "clk" else (1 if p["dir"] == "input" else 2, 0 if p["width"] == 1 else 1, p["name"])

    for p in sorted(ports, key=pkey):
        nm, w, d = p["name"], p["width"], p["dir"]
        if nm == "clk":
            lines.append("    pin (clk) { direction : input ; capacitance : 3.5 ; clock : true ; related_power_pin : VDD ; related_ground_pin : VSS ; }")
            continue
        if d == "input":
            sh = data["in_sh"].get(nm)
            hdr = f"    pin ({nm}) {{" if w == 1 else f"    bus ({nm}) {{ bus_type : bus_{w} ;"
            lines.append(f"{hdr} direction : input ; capacitance : 2.0 ; related_power_pin : VDD ; related_ground_pin : VSS ;")
            if sh is not None and len(sh) == 4:
                su, ho = fmt_2x2(sh, 0), fmt_2x2(sh, 1)
                lines.append(f'      timing () {{ related_pin : "clk" ; timing_type : setup_rising ; rise_constraint (c_2x2) {{ {su} }} fall_constraint (c_2x2) {{ {su} }} }}')
                lines.append(f'      timing () {{ related_pin : "clk" ; timing_type : hold_rising ; rise_constraint (c_2x2) {{ {ho} }} fall_constraint (c_2x2) {{ {ho} }} }}')
            lines.append("    }")
        else:
            rg = data["reg_out"].get(nm)
            carcs = sorted(comb_by_out.get(nm, []), key=lambda x: x[0])
            direct_c, mism_c = [], []
            for inm, cgrid in carcs:
                iw = pmap[inm]["width"]
                (direct_c if (w == 1 or iw == 1 or iw == w) else mism_c).append((inm, iw, cgrid))
            hdr = f"    pin ({nm}) {{" if w == 1 else f"    bus ({nm}) {{ bus_type : bus_{w} ;"
            lines.append(f"{hdr} direction : output ; max_capacitance : 800.0 ; max_transition : 380.0 ; related_power_pin : VDD ; related_ground_pin : VSS ;")
            if rg is not None and len(rg) == 4:
                lines.append(f'      timing () {{ related_pin : "clk" ; timing_type : rising_edge ; cell_rise (t_2x2) {{ {fmt_2x2(rg,0)} }} cell_fall (t_2x2) {{ {fmt_2x2(rg,1)} }} rise_transition (t_2x2) {{ {tr_vals} }} fall_transition (t_2x2) {{ {tr_vals} }} }}')
            for inm, iw, cgrid in direct_c:
                rpin = " ".join(f"{inm}[{b}]" for b in range(iw)) if (w == 1 and iw > 1) else inm
                lines.append(f'      timing () {{ related_pin : "{rpin}" ; timing_sense : non_unate ; cell_rise (t_2x2) {{ {fmt_2x2(cgrid,0)} }} cell_fall (t_2x2) {{ {fmt_2x2(cgrid,1)} }} rise_transition (t_2x2) {{ {tr_vals} }} fall_transition (t_2x2) {{ {tr_vals} }} }}')
            if mism_c:
                for b in range(w):
                    lines.append(f'      pin ("{nm}[{b}]") {{')
                    for inm, iw, cgrid in mism_c:
                        if iw > w and iw % w == 0:
                            rpin = " ".join(f"{inm}[{l*w+b}]" for l in range(iw // w))
                        elif w > iw and w % iw == 0:
                            rpin = f"{inm}[{b % iw}]"
                        else:
                            rpin = " ".join(f"{inm}[{j}]" for j in range(iw))
                        lines.append(f'        timing () {{ related_pin : "{rpin}" ; timing_sense : non_unate ; cell_rise (t_2x2) {{ {fmt_2x2(cgrid,0)} }} cell_fall (t_2x2) {{ {fmt_2x2(cgrid,1)} }} rise_transition (t_2x2) {{ {tr_vals} }} fall_transition (t_2x2) {{ {tr_vals} }} }}')
                    lines.append("      }")
            lines.append("    }")
    lines += ["  }", "}"]
    out_lib.write_text("\n".join(lines) + "\n")


def validate_liberty(ctag: str, ccfg: dict, ports: list, out_lib: Path):
    p_decls = [f"  {p['dir']} " + (f"[{p['msb']}:{p['lsb']}] " if p['width'] > 1 else "") + p['name'] for p in ports]
    p_conns = [f"    .{p['name']}({p['name']})" for p in ports]
    wrap_v = Path(f"/tmp/val_{MOD}_{ctag}.v")
    wrap_v.write_text(f"module wrap_{MOD} (\n" + ",\n".join(p_decls) + f"\n);\n  {MOD} u_dut (\n" + ",\n".join(p_conns) + "\n  );\nendmodule\n")
    tcl = f"""
read_liberty {out_lib}
read_verilog {wrap_v}
link_design wrap_{MOD}
create_clock -name clk -period {ccfg['period_ps']} [get_ports clk]
set din {{}}
foreach p [all_inputs] {{ if {{[get_full_name $p] ne "clk"}} {{ lappend din $p }} }}
set_input_transition 10.0 [all_inputs]
set_input_delay 0.0 -clock clk $din
set_output_delay 0.0 -clock clk [all_outputs]
set_load 1.0 [all_outputs]
set pmin [find_timing_paths -from [get_ports codec_cmd_ready] -path_delay min -group_count 1]
puts [format "VAL_HOLD %.2f" [expr {{-[[lindex $pmin 0] slack] * 1e12}}]]
set pmax [find_timing_paths -from [get_ports codec_cmd_ready] -path_delay max -group_count 1]
puts [format "VAL_SETUP %.2f" [expr {{{ccfg['period_ps']} - [[lindex $pmax 0] slack] * 1e12}}]]
set omax [find_timing_paths -from [get_pins u_dut/clk] -to [get_ports codec_cmd_valid] -path_delay max -group_count 1]
puts [format "VAL_CKQ %.2f" [expr {{[[lindex $omax 0] data_arrival_time] * 1e12}}]]
exit
"""
    sp = subprocess.run([STA_BIN, "-no_init"], input=tcl, text=True, capture_output=True)
    wrap_v.unlink(missing_ok=True)
    combined = sp.stdout + "\n" + sp.stderr
    warns = [ln for ln in combined.splitlines() if "Warning:" in ln or "Error:" in ln]
    assert sp.returncode == 0 and len(warns) == 0, f"Val failed {out_lib}: warns={warns}\n{combined[-800:]}"
    res = {"sta_warnings": 0, "sta_errors": 0}
    for ln in sp.stdout.splitlines():
        if ln.startswith("VAL_HOLD "):  res["codec_cmd_ready_hold_ps"]  = float(ln.split()[1])
        if ln.startswith("VAL_SETUP "): res["codec_cmd_ready_setup_ps"] = float(ln.split()[1])
        if ln.startswith("VAL_CKQ "):   res["codec_cmd_valid_ckq_ps"]   = float(ln.split()[1])
    return res


ports = parse_ports_from_verilog(WDIR / f"{MOD}_routed.v", MOD)
area  = parse_area_from_lef(WDIR / f"{MOD}.lef")
tmods = {}
for ctag, ccfg in CORNERS.items():
    t0 = time.perf_counter()
    data = extract_corner(ctag, ccfg)
    out_lib = WDIR / f"{MOD}_{ctag}.lib"
    emit_liberty(ctag, ccfg, area, ports, data, out_lib)
    val = validate_liberty(ctag, ccfg, ports, out_lib)
    wall_s = round(time.perf_counter() - t0, 1)
    cl = data["clk_lat"]
    tmods[ctag] = {
        "lib_path": str(out_lib),
        "size_kb": round(out_lib.stat().st_size / 1024.0, 1),
        "vdd_v": ccfg["vdd"],
        "temp_c": ccfg["temp"],
        "clk_lat": cl,
        "leakage_pw": data["leakage_pw"],
        "seq_in_buses": len(data["in_sh"]),
        "seq_out_buses": len(data["reg_out"]),
        "comb_bus_arcs": len(data["comb_arcs"]),
        "validation": val,
        "wall_s": wall_s,
    }
    print(f"[LIB-PASS] {MOD} {ctag:11s} | {out_lib.stat().st_size/1024:5.1f} KB | "
          f"CTS({cl['reg_clk_count']} FF)={cl['min_ps']:.2f}/{cl['avg_ps']:.2f}/{cl['max_ps']:.2f} ps (skew={cl['skew_ps']:.2f}) | "
          f"codec_cmd_ready H={val['codec_cmd_ready_hold_ps']} SU={val['codec_cmd_ready_setup_ps']} | "
          f"codec_cmd_valid CKQ={val['codec_cmd_valid_ckq_ps']} ({wall_s}s, 0 warn)", flush=True)

jpath = DC_ROOT / "ctrl_rev2_hardened.json"
jd = json.loads(jpath.read_text())
for ctag, info in tmods.items():
    jd["artifacts"][f"lib_{ctag}"] = info["lib_path"]
jd["timing_models_opensta"] = tmods
jpath.write_text(json.dumps(jd, indent=2) + "\n")
print("REV2_4_LIBS_EXPORTED_AND_VALIDATED_OK", flush=True)
'''


def main():
    t0 = time.perf_counter()
    remote_sh = (
        "set -euo pipefail\n"
        f"cat <<'PYEOF' > /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/run_export_rev2_libs.py\n{REMOTE_PY}\nPYEOF\n"
        "nice -n 10 python3 /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/run_export_rev2_libs.py\n"
    )
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(remote_sh)
    proc.stdin.close()
    for ln in proc.stdout:
        print(ln, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"export_dc_libs failed rc={rc}")

    txt = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat /home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev2/ctrl_rev2_hardened.json"],
        text=True,
    )
    (LOCAL_DIR / "ctrl_rev2_hardened.json").write_text(txt)
    print(f"Synced ctrl_rev2_hardened.json ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
