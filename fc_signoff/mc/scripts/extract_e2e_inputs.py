import json, re, subprocess, statistics
from pathlib import Path
from collections import defaultdict

OUT_DIR = Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_e2e/spice")

def parse_spef_all_nets(spef_path: Path) -> dict:
    nmap = {}
    res = {}
    in_map = False
    cur_net = None
    cur_cap = 0.0
    cur_r = 0.0
    in_res = False
    with open(spef_path) as f:
        for line in f:
            ls = line.strip()
            if not ls: continue
            if ls.startswith("*NAME_MAP"): in_map = True; continue
            if ls.startswith("*PORTS") or ls.startswith("*D_NET"): in_map = False
            if in_map:
                parts = ls.split(None, 1)
                if len(parts) == 2 and parts[0].startswith("*"):
                    nmap[parts[0]] = parts[1].replace("\\[", "[").replace("\\]", "]")
                continue
            if ls.startswith("*D_NET"):
                if cur_net is not None:
                    res[cur_net] = (cur_cap * 1000.0, cur_r)  # (fF, ohm)
                p = ls.split()
                cur_net = nmap.get(p[1], p[1])
                cur_cap = float(p[2])
                cur_r = 0.0
                in_res = False
                continue
            if cur_net is not None:
                if ls.startswith("*END"):
                    res[cur_net] = (cur_cap * 1000.0, cur_r)
                    cur_net = None; in_res = False
                elif ls.startswith("*RES"): in_res = True
                elif ls.startswith("*CAP") or ls.startswith("*CONN"): in_res = False
                elif in_res:
                    p = ls.split()
                    if len(p) >= 4:
                        try: cur_r += float(p[3])
                        except ValueError: pass
    return res

def summarize_rc(vals):
    if not vals: return None
    cs = sorted(v[0] for v in vals)
    rs = sorted(v[1] for v in vals)
    n = len(vals)
    return {
        "n_nets": n,
        "total_cap_pf": round(sum(cs) / 1000.0, 3),
        "cap_ff_median": round(cs[n//2], 3),
        "cap_ff_p90": round(cs[int(0.90*(n-1))], 3),
        "cap_ff_p95": round(cs[int(0.95*(n-1))], 3),
        "cap_ff_max": round(cs[-1], 3),
        "r_ohm_median": round(rs[n//2], 1),
        "r_ohm_p90": round(rs[int(0.90*(n-1))], 1),
        "r_ohm_p95": round(rs[int(0.95*(n-1))], 1),
        "r_ohm_max": round(rs[-1], 1),
    }

lane_spefs = {
    "u0_k2_1l_lane_tile_u60": Path("/home/matt/eda/fc_signoff/hbm_pareto_fc/u0_k2_1l/u0_k2_1l_lane_tile_u60/u0_k2_1l_lane_tile_u60.spef"),
    "d1_k2_2l_lane_tile":     Path("/home/matt/eda/fc_signoff/hbm_pareto_fc/d1_k2_2l/d1_k2_2l_lane_tile/d1_k2_2l_lane_tile.spef"),
    "d2_dense_1l_lane_tile":  Path("/home/matt/eda/fc_signoff/hbm_pareto_fc/d2_dense_1l/d2_dense_1l_lane_tile/d2_dense_1l_lane_tile.spef"),
}

inter_macro = {}
for lname, sp in lane_spefs.items():
    if not sp.exists(): continue
    nets = parse_spef_all_nets(sp)
    sig_nets = {k: v for k, v in nets.items() if k not in ("clk", "rst_n", "VDD", "VSS", "vdd", "vss") and not k.startswith("clk")}
    groups = defaultdict(list)
    for k, v in sig_nets.items():
        if k.startswith("cp_rd"): groups["sram_to_w1"].append(v)
        elif k.startswith("w1_y"): groups["w1_to_exactnorm"].append(v)
        elif k.startswith("en_y"): groups["exactnorm_to_head"].append(v)
        elif k.startswith(("h0_y", "h1_y")): groups["head_to_softmax"].append(v)
        elif k.startswith(("f0", "f1", "f2", "f3", "c0", "c1", "c2", "c3")): groups["softmax_to_tans"].append(v)
        elif k.startswith(("lane_in", "cp_addr", "cp_wd", "rm_addr", "st0", "st1", "st2", "st3")): groups["ctrl_to_sram_lane"].append(v)
        elif k.startswith(("sym", "ob", "lane_out")): groups["tans_to_out"].append(v)
    inter_macro[lname] = {
        "all_signal_nets": summarize_rc(list(sig_nets.values())),
        "by_boundary": {g: summarize_rc(vs) for g, vs in sorted(groups.items())},
    }
    print(f"\n=== Lane SPEF: {lname} (total sig nets={len(sig_nets)}, total_C={inter_macro[lname]['all_signal_nets']['total_cap_pf']} pF) ===")
    print("  ALL:", inter_macro[lname]["all_signal_nets"])
    for g, st in inter_macro[lname]["by_boundary"].items():
        print(f"  {g:20s}: n={st['n_nets']:4d} | C med/p95/max = {st['cap_ff_median']:6.2f}/{st['cap_ff_p95']:6.2f}/{st['cap_ff_max']:6.2f} fF | R med/p95/max = {st['r_ohm_median']:6.1f}/{st['r_ohm_p95']:6.1f}/{st['r_ohm_max']:6.1f} O")

(OUT_DIR / "inter_macro_spef_rc.json").write_text(json.dumps(inter_macro, indent=2))

# Extract wg_w1_bitpar_p4_48x96_u60 max & min paths via OpenSTA!
import sys
sys.path.insert(0, "/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_v2/sta")
import extract_hbm_v2_paths as ex2

nm = "wg_w1_bitpar_p4_48x96_u60"
vp = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/blocks/wg_w1_bitpar_p4_48x96_u60/wg_w1_bitpar_p4_48x96_u60_routed.v")
sp = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2/pass1/blocks/wg_w1_bitpar_p4_48x96_u60/wg_w1_bitpar_p4_48x96_u60.spef")
tcl = Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_e2e/sta/sta_w1_u60.tcl")
lef_cmds = "\n".join(f"read_lef {l}" for l in ex2.LEFS)
lib_cmds = "\n".join(f"read_liberty {l}" for l in ex2.LIBS)
tcl.write_text(f"""
set_thread_count 1
{lef_cmds}
{lib_cmds}
read_verilog {vp}
link_design {nm}
create_clock -name clk -period 1000.0 [get_ports clk]
set_input_delay 15.0 -clock clk [all_inputs]
set_output_delay 15.0 -clock clk [all_outputs]
read_spef {sp}
puts "=== SEC_MAX_INTERNAL ==="
catch {{ report_checks -path_delay max -from [all_registers] -to [all_registers -data_pins] -group_count 5 -endpoint_count 1 -fields {{slew cap input_pins nets fanout}} -digits 4 }}
puts "=== SEC_MIN_INTERNAL ==="
catch {{ report_checks -path_delay min -from [all_registers] -to [all_registers -data_pins] -group_count 5 -endpoint_count 1 -fields {{slew cap input_pins nets fanout}} -digits 4 }}
exit
""")
p = subprocess.run(["nice", "-n", "15", "/home/matt/eda/openroad_env/bin/openroad", "-exit", str(tcl)], capture_output=True, text=True, timeout=180)
binfo = {
    "max_internal": ex2.parse_section(p.stdout, "SEC_MAX_INTERNAL")[:5],
    "min_internal": ex2.parse_section(p.stdout, "SEC_MIN_INTERNAL")[:5],
}
nets = set()
for pl in binfo.values():
    for pt in pl:
        for s in pt["stages"]:
            for nk in ("in_net", "out_net"):
                if s.get(nk) and s[nk].get("net"): nets.add(s[nk]["net"])
spef_rc = ex2.extract_spef_nets(sp, nets)
for pl in binfo.values():
    for pt in pl:
        for s in pt["stages"]:
            for nk in ("in_net", "out_net"):
                nd = s.get(nk)
                if nd and nd.get("net") in spef_rc: nd.update(spef_rc[nd["net"]])

# Merge with v2 paths for all 6 logic macros in the 7-stage chain!
v2_paths = json.loads(Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_v2/spice/block_spef_paths_hbm_v2.json").read_text())
e2e_paths = {
    "pc_hbm3e_ctrl_cap_bw":        v2_paths["pc_hbm3e_ctrl_cap_bw"],
    "wg_w1_bitpar_p4_48x96_u60":   binfo,
    "blk_exactnorm_96_p6_u60":     v2_paths["blk_exactnorm_96_p6_u60"],
    "wg_head_bitpar_p4_96x52_u60": v2_paths["wg_head_bitpar_p4_96x52_u60"],
    "blk_nibble_softmax_p10_u60":  v2_paths["blk_nibble_softmax_p10_u60"],
    "blk_tans4b_p7_u60":           v2_paths["blk_tans4b_p7_u60"],
}
(OUT_DIR / "e2e_7stage_paths.json").write_text(json.dumps(e2e_paths, indent=2))
pmax = binfo["max_internal"][0]; pmin = binfo["min_internal"][0]
print(f"\nExtracted wg_w1_bitpar_p4_48x96_u60: max_int={pmax['dp_total_ps']:.1f}ps ({pmax['n_stages']}st) | min_int={pmin['dp_total_ps']:.1f}ps ({pmin['n_stages']}st) | spef={len(spef_rc)}/{len(nets)}")
for i, s in enumerate(pmax["stages"]):
    nt = s.get("out_net") or {}
    print(f"  st{i:02d}: {s['cell']:24s} {s['in_pin']}->{s['out_pin']} ({s['in_dir']}->{s['out_dir']}) cell={s['cell_delay_ps']:6.1f} w={s['wire_delay_ps']:4.1f} cap={nt.get('spef_cap_ff',0):.2f}fF R={nt.get('spef_r_ohm',0):.0f}O")
