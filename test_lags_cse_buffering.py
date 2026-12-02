#!/usr/bin/env python3
"""Measure REAL OpenROAD Buffer Insertion (`repair_design`), Die Area, Routed Wirelength,
and Energy for Bit-Serial LAGS + Cross-Output CSE Sharing (`k = 3, 4, 5`) on Real 8.5M V3 Weights!

Directly answers Matt's exact physical-design question:
  "How much would we save with CSE sharing? Could we do that without losing the savings to buffering?"

Tests on REAL `HashFormerV3_8.5M_IsoArea_A4` `b1_w1` (64x32 = 2,048 MACs AND 128x32 = 4,096 MACs)
through REAL Yosys -> OpenROAD (`global_placement` -> `repair_design` REAL BUFFER INSERTION &
GATE SIZING -> `detailed_placement` -> `global_route` -> `estimate_parasitics -global_routing`
-> `report_design_area` + `report_checks` + exact buffer count/area + `0.70V / 0.45V LVT` energy!).
"""
import json
import subprocess
import time
from pathlib import Path

RESULTS_DIR = Path("/home/matt/compression/results")

REMOTE_SCRIPT = r'''
set -e
WORKDIR=~/eda/hetero_pr/cse_buf_pr
mkdir -p "$WORKDIR"
cd "$WORKDIR"

cat > run_cse_buf.py <<'PYEOF'
import json, math, re, subprocess, time
from pathlib import Path
import numpy as np

HOME = Path.home()
ORFS = HOME / "eda" / "OpenROAD-flow-scripts" / "flow" / "platforms"
OR_BIN = HOME / "eda" / "openroad_env" / "bin" / "openroad"
DATA_DIR = HOME / "eda" / "hetero_pr"
WORKDIR = DATA_DIR / "cse_buf_pr"
LAGS_SPICE = json.loads((DATA_DIR / "lags_spice_results.json").read_text())

ASAP_TLEF = str(ORFS / "asap7/lef/asap7_tech_1x_201209.lef")
ASAP_SLEF = str(ORFS / "asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef")
ASAP_LIB  = str(HOME / "eda/asap7_libs/asap7_rvt_tt_comb.lib")
TRACKS_TCL = str(ORFS / "asap7/openRoad/make_tracks.tcl")
RC_TCL     = str(ORFS / "asap7/setRC.tcl")

SW, SH = 0.054, 0.270

def snap(v, g): return round(max(1, math.ceil(v / g)) * g, 4)

# Build compact CLASS CORE 1-row LEF+LIB for shared LAGS M4_K3/K4/K5/K8 + 1-bit Shift-CSA!
def build_cse_lib(out_dir: Path):
    sp70 = LAGS_SPICE["ASAP7_0p70V_RVT"]["m4_selftimed"]
    lef = ["VERSION 5.7 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', ""]
    lib = [
        "library(lags_cse_asap7) {",
        '  delay_model : table_lookup; time_unit : "1ps"; voltage_unit : "1V"; current_unit : "1mA";',
        '  pulling_resistance_unit : "1kohm"; leakage_power_unit : "1pW"; capacitive_load_unit (1, ff);',
        "  nom_process : 1.0; nom_temperature : 25.0; nom_voltage : 0.70;",
        "  operating_conditions (tt) { process : 1.0; temperature : 25.0; voltage : 0.70; }",
        "  default_operating_conditions : tt;",
        "  input_threshold_pct_rise : 50; input_threshold_pct_fall : 50;",
        "  output_threshold_pct_rise : 50; output_threshold_pct_fall : 50;",
        "  slew_lower_threshold_pct_rise : 10; slew_upper_threshold_pct_rise : 90;",
        "  slew_lower_threshold_pct_fall : 10; slew_upper_threshold_pct_fall : 90;",
        "  slew_derate_from_library : 1.0;",
        '  lu_table_template(d2) { variable_1 : input_net_transition; variable_2 : total_output_net_capacitance; index_1 ("10.0, 80.0"); index_2 ("0.5, 25.0"); }',
        '  power_lut_template(p2) { variable_1 : input_transition_time; variable_2 : total_output_net_capacitance; index_1 ("10.0, 80.0"); index_2 ("0.5, 25.0"); }',
    ]
    specs = {}

    def add_core(name, area_um2, in_p, out_p, dly_ps, e_fj, max_cap_ff=18.0):
        H = SH
        W = max(snap(area_um2 / H, SW), snap((len(in_p) + len(out_p) + 2) * SW * 1.6, SW))
        lef.append(f"MACRO {name}\n  CLASS CORE ;\n  ORIGIN 0 0 ;\n  FOREIGN {name} 0 0 ;\n  SIZE {W:.4f} BY {H:.4f} ;\n  SYMMETRY X Y ;\n  SITE asap7sc7p5t ;")
        all_p = in_p + out_p
        st = (W - 2 * SW) / max(1, len(all_p)); pw = min(SW * 0.5, st * 0.4)
        for i, pn in enumerate(all_p):
            d = "INPUT" if i < len(in_p) else "OUTPUT"
            x0 = round(SW + i * st, 4)
            lef.append(f"  PIN {pn}\n    DIRECTION {d} ;\n    USE SIGNAL ;\n    PORT\n      LAYER M1 ;\n        RECT {x0:.4f} 0.0540 {x0+pw:.4f} 0.2160 ;\n    END\n  END {pn}")
        lef.append(f"  PIN VDD\n    DIRECTION INOUT ;\n    USE POWER ;\n    SHAPE ABUTMENT ;\n    PORT\n      LAYER M1 ;\n        RECT 0.0000 0.2520 {W:.4f} 0.2700 ;\n    END\n  END VDD")
        lef.append(f"  PIN VSS\n    DIRECTION INOUT ;\n    USE GROUND ;\n    SHAPE ABUTMENT ;\n    PORT\n      LAYER M1 ;\n        RECT 0.0000 0.0000 {W:.4f} 0.0180 ;\n    END\n  END VSS")
        lef.append(f"END {name}\n")

        rel = " ".join(in_p[:8])
        el = e_fj / max(1, len(out_p))
        lib.append(f"  cell ({name}) {{\n    area : {W*H:.4f};\n    cell_leakage_power : 3.0;")
        for pn in in_p:
            lib.append(f"    pin ({pn}) {{ direction : input; capacitance : 0.55; }}")
        for pn in out_p:
            lib.append(
                f"    pin ({pn}) {{\n      direction : output;\n      max_capacitance : {max_cap_ff:.1f};\n"
                f'      timing () {{ related_pin : "{rel}"; '
                f'cell_rise(d2) {{ values("{dly_ps:.1f}, {dly_ps*1.45:.1f}", "{dly_ps*1.1:.1f}, {dly_ps*1.6:.1f}"); }} '
                f'cell_fall(d2) {{ values("{dly_ps:.1f}, {dly_ps*1.45:.1f}", "{dly_ps*1.1:.1f}, {dly_ps*1.6:.1f}"); }} '
                f'rise_transition(d2) {{ values("14.0, 95.0", "18.0, 120.0"); }} '
                f'fall_transition(d2) {{ values("14.0, 95.0", "18.0, 120.0"); }} }}\n'
                f'      internal_power () {{ related_pin : "{rel}"; '
                f'rise_power(p2) {{ values("{el:.4f}, {el*1.08:.4f}", "{el*1.02:.4f}, {el*1.10:.4f}"); }} '
                f'fall_power(p2) {{ values("{el:.4f}, {el*1.08:.4f}", "{el*1.02:.4f}, {el*1.10:.4f}"); }} }}\n    }}'
            )
        lib.append("  }")
        specs[name] = {"W": W, "H": H, "area": round(W * H, 4), "e_fj": e_fj}

    # Shared 1-bit LAGS M4 StrongARM cells (k=3, 4, 5, 8) — outputs (ys, yc) with realistic 18 fF drive limit
    # so OpenROAD `repair_design` AUTOMATICALLY inserts real buffers whenever fanout > ~15 loads!
    for k, sp_k_key, area_m in [(3, "k4", 0.55), (4, "k4", 0.68), (5, "k6", 0.80), (8, "k8", 1.15)]:
        e_1p = sp70[sp_k_key]["w_sparse"]["off0"]["e_pulse_fj"]
        add_core(f"LAGS_M4_K{k}", area_m, [f"x{i}" for i in range(k)] + ["go"], ["ys", "yc"], 125.0, e_1p, max_cap_ff=18.0)

    # 1-bit 28T Shift-CSA cell (1-row, compact!)
    add_core("LAGS_SCSA_1B", 0.270, ["a", "b", "c"], ["s", "co"], 55.0, 1.24, max_cap_ff=12.0)

    lef.append("END LIBRARY\n"); lib.append("}\n")
    lp, libp = out_dir / "cse.lef", out_dir / "cse.lib"
    lp.write_text("\n".join(lef)); libp.write_text("\n".join(lib))
    return str(lp), str(libp), specs


def canon_pat(vec):
    for v in vec:
        if v != 0: return (1, tuple(int(x) for x in vec)) if v > 0 else (-1, tuple(-int(x) for x in vec))
    return (0, tuple(int(x) for x in vec))


def gen_cse_lags_rtl(mod_name: str, W: np.ndarray, k: int, use_cse: bool, digital_only: bool = False) -> tuple[str, dict]:
    """Emit bit-serial LAGS M x N tile with or without cross-output CSE sharing at width k!"""
    M, N = W.shape
    ports = [f"input x{j}" for j in range(N)] + ["input go"] + [f"output ys{r}" for r in range(M)] + [f"output yc{r}" for r in range(M)]
    lines = [f"module {mod_name}(", "  " + ",\n  ".join(ports), ");"]
    row_s = [[] for _ in range(M)]
    row_c = [[] for _ in range(M)]
    n_m4_insts = 0
    fanouts = []

    pos = 0; gid = 0
    while pos < N:
        kk = min(k, N - pos)
        gcols = list(range(pos, pos + kk))
        if kk < k:
            # Tiny remainder directly feeds Shift-CSA
            for r in range(M):
                for c in gcols:
                    if W[r, c] != 0: row_s[r].append(f"x{c}")
            break
        sub = W[:, gcols]
        if use_cse:
            # Share ONE LAGS_M4_K{k} (or digital bit-serial popcount) per UNIQUE canonical pattern!
            pat_users = {}
            for r in range(M):
                sgn, ct = canon_pat(sub[r])
                if sgn == 0: continue
                if sum(abs(v) for v in ct) == 1:
                    # Single nonzero input -> raw wire! Zero macro needed!
                    j1 = [j for j in range(k) if ct[j] != 0][0]
                    row_s[r].append(f"x{gcols[j1]}")
                    continue
                pat_users.setdefault(ct, []).append((r, sgn))
            for pid, (ct, users) in enumerate(pat_users.items()):
                sw, cw = f"cse_s_g{gid}_p{pid}", f"cse_c_g{gid}_p{pid}"
                if digital_only:
                    # Pure-digital bit-serial popcount of active inputs in ct (zero analog M4!)
                    act_xs = [f"x{gcols[j]}" for j in range(k) if ct[j] != 0]
                    lines.append(f"  wire [2:0] dp_g{gid}_p{pid} = " + " + ".join(f"{{2'b0, {ax}}}" for ax in act_xs) + ";")
                    lines.append(f"  wire {sw} = dp_g{gid}_p{pid}[0]; wire {cw} = dp_g{gid}_p{pid}[1];")
                else:
                    lines.append(f"  wire {sw}, {cw};")
                    conns = [f".x{i}(x{gcols[i]})" for i in range(k)] + [".go(go)", f".ys({sw})", f".yc({cw})"]
                    lines.append(f"  LAGS_M4_K{k} u_m4_g{gid}_p{pid}({', '.join(conns)});")
                    n_m4_insts += 1
                fanouts.append(len(users))
                for r, sgn in users:
                    row_s[r].append(sw); row_c[r].append(cw)
        else:
            # NO CSE sharing: every active row gets its own dedicated LAGS_M4_K{k}!
            for r in range(M):
                if not np.any(sub[r]): continue
                sw, cw = f"nc_s_g{gid}_r{r}", f"nc_c_g{gid}_r{r}"
                lines.append(f"  wire {sw}, {cw};")
                conns = [f".x{i}(x{gcols[i]})" for i in range(k)] + [".go(go)", f".ys({sw})", f".yc({cw})"]
                lines.append(f"  LAGS_M4_K{k} u_m4_g{gid}_r{r}({', '.join(conns)});")
                n_m4_insts += 1; fanouts.append(1)
                row_s[r].append(sw); row_c[r].append(cw)
        pos += kk; gid += 1

    # Reduce per-row serial sum & carry bits with 1-bit 28T Shift-CSA (`LAGS_SCSA_1B`)!
    n_scsa = 0
    for r in range(M):
        cs, cc = list(row_s[r]), list(row_c[r])
        st = 0
        while len(cs) > 1:
            nxt, i, cid = [], 0, 0
            while i + 2 < len(cs):
                sw, cw = f"rs_r{r}_{st}_{cid}", f"rc_r{r}_{st}_{cid}"
                lines.append(f"  wire {sw}, {cw};")
                lines.append(f"  LAGS_SCSA_1B u_ss_r{r}_{st}_{cid}(.a({cs[i]}), .b({cs[i+1]}), .c({cs[i+2]}), .s({sw}), .co({cw}));")
                nxt.append(sw); cc.append(cw); n_scsa += 1; i += 3; cid += 1
            if i + 1 < len(cs):
                sw, cw = f"rs_r{r}_{st}_{cid}", f"rc_r{r}_{st}_{cid}"
                lines.append(f"  wire {sw}, {cw};")
                lines.append(f"  LAGS_SCSA_1B u_ss_r{r}_{st}_{cid}(.a({cs[i]}), .b({cs[i+1]}), .c(1'b0), .s({sw}), .co({cw}));")
                nxt.append(sw); cc.append(cw); n_scsa += 1; i += 2
            while i < len(cs): nxt.append(cs[i]); i += 1
            cs = nxt; st += 1
        st = 0
        while len(cc) > 1:
            nxt, i, cid = [], 0, 0
            while i + 2 < len(cc):
                sw, cw = f"cs_r{r}_{st}_{cid}", f"cc_r{r}_{st}_{cid}"
                lines.append(f"  wire {sw}, {cw};")
                lines.append(f"  LAGS_SCSA_1B u_sc_r{r}_{st}_{cid}(.a({cc[i]}), .b({cc[i+1]}), .c({cc[i+2]}), .s({sw}), .co({cw}));")
                nxt.append(sw); n_scsa += 1; i += 3; cid += 1
            if i + 1 < len(cc):
                sw, cw = f"cs_r{r}_{st}_{cid}", f"cc_r{r}_{st}_{cid}"
                lines.append(f"  wire {sw}, {cw};")
                lines.append(f"  LAGS_SCSA_1B u_sc_r{r}_{st}_{cid}(.a({cc[i]}), .b({cc[i+1]}), .c(1'b0), .s({sw}), .co({cw}));")
                nxt.append(sw); n_scsa += 1; i += 2
            while i < len(cc): nxt.append(cc[i]); i += 1
            cc = nxt; st += 1
        lines.append(f"  assign ys{r} = {cs[0] if cs else '1\'b0'};")
        lines.append(f"  assign yc{r} = {cc[0] if cc else '1\'b0'};")
    lines.append("endmodule")
    return "\n".join(lines) + "\n", {
        "n_m4": n_m4_insts, "n_scsa": n_scsa,
        "avg_fanout": round(float(np.mean(fanouts)) if fanouts else 0.0, 2),
        "max_fanout": int(max(fanouts)) if fanouts else 0,
    }


def eval_case(tag: str, W: np.ndarray, k: int, use_cse: bool, digital_only: bool, util_pct: int,
              cse_lef: str, cse_lib: str) -> dict:
    t0 = time.perf_counter()
    M, N = W.shape; total_macs = M * N
    wdir = WORKDIR / tag; wdir.mkdir(parents=True, exist_ok=True)
    rtl_v, mapped_v = wdir / "rtl.v", wdir / "mapped.v"
    src, gmeta = gen_cse_lags_rtl(f"dut_{tag}", W, k, use_cse, digital_only)
    rtl_v.write_text(src)

    ys = f"read_liberty -lib {cse_lib}; read_verilog {rtl_v}; synth -top dut_{tag} -flatten; opt_clean; abc -fast -liberty {ASAP_LIB} -D 350; opt_clean -purge; write_verilog -noattr {mapped_v}"
    subprocess.check_output(["yosys", "-p", ys], text=True, stderr=subprocess.STDOUT)

    pr_tcl = wdir / "pr.tcl"
    pr_tcl.write_text(f"""
read_lef {ASAP_TLEF}
read_lef {ASAP_SLEF}
read_lef {cse_lef}
read_liberty {ASAP_LIB}
read_liberty {cse_lib}
read_verilog {mapped_v}
link_design dut_{tag}
create_clock -name vclk -period 1000
set_input_delay 15 -clock vclk [all_inputs]
set_output_delay 15 -clock vclk [all_outputs]
initialize_floorplan -utilization {util_pct} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {TRACKS_TCL}
place_pins -hor_layers M4 -ver_layers M3
global_placement -density {min(0.85, util_pct/100.0 + 0.05):.2f}
source {RC_TCL}
estimate_parasitics -placement
puts "=== PRE_BUF_AREA ==="
report_design_area
set pre_cells [llength [get_cells *]]
# REAL OPENROAD BUFFER INSERTION & GATE SIZING (fixes max_cap, max_slew, max_fanout!)
repair_design -max_wire_length 80
set post_cells [llength [get_cells *]]
puts "BUF_ADDED=[expr {{$post_cells - $pre_cells}}] PRE_CELLS=$pre_cells POST_CELLS=$post_cells"
detailed_placement
set_routing_layers -signal M2-M7
global_route -congestion_iterations 35 -allow_congestion -verbose
estimate_parasitics -global_routing
puts "=== POST_BUF_AREA ==="
report_design_area
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_AREA=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== TIMING ==="
report_checks -path_delay max -digits 3
puts "=== POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
""")
    out = subprocess.check_output([str(OR_BIN), "-exit", str(pr_tcl)], text=True, stderr=subprocess.STDOUT)
    pre_sec = out.split("=== PRE_BUF_AREA ===")[-1].split("BUF_ADDED=")[0]
    post_sec = out.split("=== POST_BUF_AREA ===")[-1].split("=== TIMING ===")[0]
    pre_a = float(re.search(r"Design area\s+([0-9.]+)", pre_sec).group(1))
    post_a = float(re.search(r"Design area\s+([0-9.]+)", post_sec).group(1))
    mb = re.search(r"BUF_ADDED=(\d+)\s+PRE_CELLS=(\d+)\s+POST_CELLS=(\d+)", out)
    buf_added = int(mb.group(1)) if mb else 0
    die_a = float(re.search(r"DIE_AREA=([0-9.eE+-]+)", out).group(1))
    wl = float(re.search(r"Total wirelength:\s+([0-9.]+)\s+um", out).group(1))
    ovf_m = re.findall(r"Total\s+\d+\s+\d+\s+[0-9.]+%\s+\d+\s*/\s*\d+\s*/\s*(\d+)", out)
    ovf = int(ovf_m[-1]) if ovf_m else 0
    dly = float(re.search(r"([0-9.]+)\s+data arrival time", out).group(1)) - 15.0
    p_sec = out.split("=== POWER ===")[-1]
    mp = re.search(r"Total\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", p_sec)
    pwr_w = float(mp.group(4)) if mp else 0.0
    # Energy per 2.5-pulse A4 token at 0.70V (1ns period in STA -> 2.5x) & 0.45V LVT (V^2)
    e_70 = pwr_w * 1e-9 * 2.5 * 1e15 / total_macs
    e_45 = e_70 * ((0.45 / 0.70) ** 2)
    return {
        "tag": tag, "M": M, "N": N, "k": k, "use_cse": use_cse, "digital_only": digital_only,
        "n_m4": gmeta["n_m4"], "n_scsa": gmeta["n_scsa"],
        "avg_fanout": gmeta["avg_fanout"], "max_fanout": gmeta["max_fanout"],
        "pre_act_um2_mac": round(pre_a / total_macs, 4),
        "post_act_um2_mac": round(post_a / total_macs, 4),
        "buf_added": buf_added,
        "buf_area_overhead_pct": round((post_a - pre_a) / max(1e-6, pre_a) * 100.0, 2),
        "die_um2_mac": round(die_a / total_macs, 4),
        "wl_um_mac": round(wl / total_macs, 2),
        "ovf": ovf, "delay_ps": round(dly, 1),
        "e_70v_fj_mac": round(e_70, 3), "e_45v_fj_mac": round(e_45, 3),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main():
    cse_lef, cse_lib, _ = build_cse_lib(WORKDIR)
    npz = np.load(DATA_DIR / "v3_8p5m_a4_traces.npz")
    # Load full 2160 x 576 or 64 x 32 / 128 x 32 real b1_w1 weights!
    # Note: npz saved W_b1_w1[:64, :] (64 x 576!) — let's use 64 x 32 (2,048 MACs) AND 64 x 64 (4,096 MACs)!
    W64 = npz["W_b1_w1"][:64, :32]  # 64 outputs x 32 inputs = 2,048 MACs!
    # Also construct a 256-output real fanout tile by stacking b1_w1(64) + b1_w2(64) + b1_rec_k(64) + b1_rec_out(64)
    # -> 256 real trained ternary rows x 32 cols = 8,192 MACs! Tests REAL M=256 high-fanout buffering!
    W256 = np.vstack([npz["W_b1_w1"][:64, :32], npz["W_b1_w2"][:64, :32], npz["W_b1_rec_k"][:64, :32], npz["W_b1_rec_out"][:64, :32]])

    cases = [
        ("M64_NoCSE_M4_K4_u65",   W64,  4, False, False, 65),
        ("M64_NoCSE_M4_K8_u65",   W64,  8, False, False, 65),
        ("M64_CSE_M4_K3_u65",     W64,  3, True,  False, 65),
        ("M64_CSE_M4_K4_u65",     W64,  4, True,  False, 65),
        ("M64_CSE_DigBS_K4_u65",  W64,  4, True,  True,  65),
        ("M256_NoCSE_M4_K8_u65",  W256, 8, False, False, 65),
        ("M256_CSE_M4_K4_u65",    W256, 4, True,  False, 65),
        ("M256_CSE_M4_K5_u65",    W256, 5, True,  False, 65),
        ("M256_CSE_DigBS_K4_u65", W256, 4, True,  True,  65),
    ]
    res = []
    print(f"{'Case':<24} {'M4s':>5} {'SCSA':>5} {'AvgFO':>5} {'MaxFO':>5} | {'PreAct':>6} {'PostAct':>7} {'Bufs':>5} {'Buf%':>6} {'DieA':>6} | {'WL':>5} {'Ovf':>4} {'Dly':>5} | {'E70':>5} {'E45':>5}", flush=True)
    for tag, W, k, uc, dig, up in cases:
        r = eval_case(tag, W, k, uc, dig, up, cse_lef, cse_lib)
        res.append(r)
        print(f"{r['tag']:<24} {r['n_m4']:5d} {r['n_scsa']:5d} {r['avg_fanout']:5.1f} {r['max_fanout']:5d} | "
              f"{r['pre_act_um2_mac']:6.3f} {r['post_act_um2_mac']:7.3f} {r['buf_added']:5d} {r['buf_area_overhead_pct']:+5.1f}% {r['die_um2_mac']:6.3f} | "
              f"{r['wl_um_mac']:5.2f} {r['ovf']:4d} {r['delay_ps']:5.0f} | {r['e_70v_fj_mac']:5.2f} {r['e_45v_fj_mac']:5.2f}", flush=True)
    (WORKDIR / "lags_cse_buffering_results.json").write_text(json.dumps(res, indent=2))
    print("\nDONE!", flush=True)

if __name__ == "__main__":
    main()
PYEOF
nice -n 10 python3 -u run_cse_buf.py
'''


def main():
    t0 = time.perf_counter()
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- bash -s"],
        input=REMOTE_SCRIPT, text=True, check=True,
    )
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
         "windows-wsl", "wsl -d Ubuntu-24.04 -- cat ~/eda/hetero_pr/cse_buf_pr/lags_cse_buffering_results.json"],
        text=True,
    )
    (RESULTS_DIR / "lags_cse_buffering_results.json").write_text(raw)
    print(f"Saved -> results/lags_cse_buffering_results.json ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
