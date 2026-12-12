import subprocess, json, re
from pathlib import Path
from collections import Counter

STA_DIR = Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_v2/sta")
V2 = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_macros_v2")
IO = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_both")

BLOCKS = [
    ("blk_exactnorm_96_p6_u60",
     V2 / "pass1/blocks/blk_exactnorm_96_p6_u60/blk_exactnorm_96_p6_u60_routed.v",
     V2 / "pass1/blocks/blk_exactnorm_96_p6_u60/blk_exactnorm_96_p6_u60.spef",
     15.0),
    ("blk_nibble_softmax_p10_u60",
     V2 / "pass1/blocks/blk_nibble_softmax_p10_u60/blk_nibble_softmax_p10_u60_routed.v",
     V2 / "pass1/blocks/blk_nibble_softmax_p10_u60/blk_nibble_softmax_p10_u60.spef",
     15.0),
    ("blk_tans4b_p7_u60",
     V2 / "pass1/blocks/blk_tans4b_p7_u60/blk_tans4b_p7_u60_routed.v",
     V2 / "pass1/blocks/blk_tans4b_p7_u60/blk_tans4b_p7_u60.spef",
     15.0),
    ("wg_head_bitpar_p4_96x52_u60",
     V2 / "pass1/blocks/wg_head_bitpar_p4_96x52_u60/wg_head_bitpar_p4_96x52_u60_routed.v",
     V2 / "pass1/blocks/wg_head_bitpar_p4_96x52_u60/wg_head_bitpar_p4_96x52_u60.spef",
     15.0),
    ("d1_w1_bitser_cse_96x192_p4",
     V2 / "pass2_bal/blocks/d1_w1_bitser_cse_96x192_p4/d1_w1_bitser_cse_96x192_p4_routed.v",
     V2 / "pass2_bal/blocks/d1_w1_bitser_cse_96x192_p4/d1_w1_bitser_cse_96x192_p4.spef",
     15.0),
    ("d2_w2_c32_bitser_cse_256x80_p4",
     V2 / "pass2_fast/blocks/d2_w2_c32_bitser_cse_256x80_p4/d2_w2_c32_bitser_cse_256x80_p4_routed.v",
     V2 / "pass2_fast/blocks/d2_w2_c32_bitser_cse_256x80_p4/d2_w2_c32_bitser_cse_256x80_p4.spef",
     15.0),
    ("d3_w2_c32_bitser_cse_256x162_p4",
     V2 / "pass2_fast/blocks/d3_w2_c32_bitser_cse_256x162_p4/d3_w2_c32_bitser_cse_256x162_p4_routed.v",
     V2 / "pass2_fast/blocks/d3_w2_c32_bitser_cse_256x162_p4/d3_w2_c32_bitser_cse_256x162_p4.spef",
     15.0),
    ("pc_hbm3e_ctrl_cap_bw",
     IO / "pc_hbm3e_ctrl_cap_bw/pc_hbm3e_ctrl_cap_bw_routed.v",
     IO / "pc_hbm3e_ctrl_cap_bw/pc_hbm3e_ctrl_cap_bw.spef",
     40.0),
]

LEFS = [
    "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef",
    "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7sc7p5t_28_SL_1x_220121a.lef",
    "/home/matt/eda/fc_signoff/cells/lef/v5_custom_cells_ASAP7.lef",
    "/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/v6_pipe_cells_ASAP7.lef",
    "/home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/phys_libs/v6_tcff_quad_ASAP7.lef",
]

LIBS = [
    "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_INVBUF_SLVT_TT_nldm_220122.lib",
    "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_SIMPLE_SLVT_TT_nldm_211120.lib",
    "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_AO_SLVT_TT_nldm_211120.lib",
    "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/asap7sc7p5t_OA_SLVT_TT_nldm_211120.lib",
    "/home/matt/eda/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_SLVT_TT_nldm_220123.lib",
    "/home/matt/eda/fc_signoff/cells/lib/v5_custom_cells_SLVT_TT_0700_25C.lib",
    "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/v6_pipe_cells_SLVT_TT_0700.lib",
    "/home/matt/eda/hetero_pr/hbm_phy_7nm_macros/phys_libs/v6_tcff_quad_SLVT_TT_0700.lib",
]

def parse_section(txt, sec_name):
    m = re.search(rf"=== {sec_name} ===\n(.*?)(?=\n=== |\Z)", txt, re.S)
    if not m:
        return []
    paths = []
    for chunk in re.split(r"(?=Startpoint:)", m.group(1)):
        if not chunk.startswith("Startpoint:"):
            continue
        sp = re.search(r"Startpoint:\s+(.+)", chunk)
        ep = re.search(r"Endpoint:\s+(.+)", chunk)
        ar = re.search(r"^\s*([0-9.]+)\s+data arrival time", chunk, re.M)
        if not (sp and ep and ar):
            continue
        stages = []
        last_net = None
        for ln in chunk.splitlines():
            mn = re.match(r"^\s*(\d+)\s+([0-9.]+)\s+(\S+)\s+\(net\)", ln)
            if mn:
                last_net = {"fanout": int(mn.group(1)), "cap_ff": float(mn.group(2)), "net": mn.group(3)}
                continue
            mp = re.match(r"^\s*([0-9.]+)\s+([-0-9.]+)\s+([0-9.]+)\s+([v^])\s+(\S+)\s+\((\S+)\)", ln)
            if mp:
                pin_full, cell = mp.group(5), mp.group(6)
                inst, pin = (pin_full.rsplit("/", 1) if "/" in pin_full else (pin_full, ""))
                stages.append({
                    "slew_ps": float(mp.group(1)), "incr_ps": float(mp.group(2)),
                    "time_ps": float(mp.group(3)), "dir": mp.group(4),
                    "inst": inst, "pin": pin, "cell": cell, "in_net": last_net,
                })
                last_net = None
        grouped = []
        i = 0
        while i < len(stages):
            cur = stages[i]
            if i + 1 < len(stages) and stages[i+1]["inst"] == cur["inst"] and stages[i+1]["cell"] == cur["cell"]:
                nxt = stages[i+1]
                grouped.append({
                    "inst": cur["inst"], "cell": cur["cell"],
                    "in_pin": cur["pin"], "out_pin": nxt["pin"],
                    "in_dir": cur["dir"], "out_dir": nxt["dir"],
                    "wire_delay_ps": cur["incr_ps"], "cell_delay_ps": nxt["incr_ps"],
                    "in_slew_ps": cur["slew_ps"], "out_slew_ps": nxt["slew_ps"],
                    "time_ps": nxt["time_ps"], "in_net": cur["in_net"],
                })
                i += 2
            else:
                grouped.append({
                    "inst": cur["inst"], "cell": cur["cell"],
                    "in_pin": cur["pin"], "out_pin": cur["pin"],
                    "in_dir": cur["dir"], "out_dir": cur["dir"],
                    "wire_delay_ps": 0.0, "cell_delay_ps": cur["incr_ps"],
                    "in_slew_ps": cur["slew_ps"], "out_slew_ps": cur["slew_ps"],
                    "time_ps": cur["time_ps"], "in_net": cur["in_net"],
                })
                i += 1
        seq_idxs = [idx for idx, g in enumerate(grouped) if any(k in g["cell"] for k in ("TCFF", "LAT_H", "LAT_L", "DFF"))]
        start_idx = 0
        if seq_idxs and seq_idxs[0] < len(grouped) - 1:
            if "input port" not in sp.group(1):
                start_idx = seq_idxs[0]
        grouped = grouped[start_idx:]
        for j in range(len(grouped) - 1):
            grouped[j]["out_net"] = grouped[j+1]["in_net"]
        if grouped:
            grouped[-1]["out_net"] = None
        tot_dp_ps = sum(g["cell_delay_ps"] + g["wire_delay_ps"] for g in grouped)
        paths.append({
            "startpoint": sp.group(1).strip(), "endpoint": ep.group(1).strip(),
            "arrival_ps": float(ar.group(1)),
            "dp_total_ps": round(tot_dp_ps, 3),
            "n_stages": len(grouped),
            "stages": grouped,
        })
    return paths

def extract_spef_nets(spef_path, target_nets):
    nmap = {}
    rev_target = set(target_nets)
    res = {}
    in_map = False
    cur_net = None
    cur_cap = 0.0
    cur_r = 0.0
    cur_rcnt = 0
    in_res = False
    with open(spef_path) as f:
        for line in f:
            ls = line.strip()
            if not ls:
                continue
            if ls.startswith("*NAME_MAP"):
                in_map = True
                continue
            if ls.startswith("*PORTS") or ls.startswith("*D_NET"):
                in_map = False
            if in_map:
                parts = ls.split(None, 1)
                if len(parts) == 2 and parts[0].startswith("*"):
                    raw_nm = parts[1].replace("\\[", "[").replace("\\]", "]")
                    if parts[1] in rev_target:
                        nmap[parts[0]] = parts[1]
                    elif raw_nm in rev_target:
                        nmap[parts[0]] = raw_nm
                continue
            if ls.startswith("*D_NET"):
                if cur_net is not None:
                    res[cur_net] = {"spef_cap_ff": round(cur_cap * 1000.0, 4), "spef_r_ohm": round(cur_r, 3), "spef_rcnt": cur_rcnt}
                parts = ls.split()
                tok = parts[1]
                cand = nmap.get(tok, tok)
                if cand in rev_target:
                    cur_net = cand
                    cur_cap = float(parts[2])
                    cur_r = 0.0
                    cur_rcnt = 0
                    in_res = False
                else:
                    cur_net = None
                continue
            if cur_net is not None:
                if ls.startswith("*END"):
                    res[cur_net] = {"spef_cap_ff": round(cur_cap * 1000.0, 4), "spef_r_ohm": round(cur_r, 3), "spef_rcnt": cur_rcnt}
                    cur_net = None
                    in_res = False
                elif ls.startswith("*RES"):
                    in_res = True
                elif ls.startswith("*CAP") or ls.startswith("*CONN"):
                    in_res = False
                elif in_res:
                    p = ls.split()
                    if len(p) >= 4:
                        try:
                            cur_r += float(p[3]); cur_rcnt += 1
                        except ValueError:
                            pass
    return res

all_cells = Counter()
summary = {}
lef_cmds = "\n".join(f"read_lef {l}" for l in LEFS)
lib_cmds = "\n".join(f"read_liberty {l}" for l in LIBS)

for nm, vp, sp_path, io_dly in BLOCKS:
    tcl = STA_DIR / f"sta_v2_{nm}.tcl"
    tcl.write_text(f"""
set_thread_count 1
{lef_cmds}
{lib_cmds}
read_verilog {vp}
link_design {nm}
create_clock -name clk -period 1000.0 [get_ports clk]
set_input_delay {io_dly} -clock clk [all_inputs]
set_output_delay {io_dly} -clock clk [all_outputs]
read_spef {sp_path}

puts "=== SEC_MAX_INTERNAL ==="
catch {{ report_checks -path_delay max -from [all_registers] -to [all_registers -data_pins] -group_count 5 -endpoint_count 1 -fields {{slew cap input_pins nets fanout}} -digits 4 }}

puts "=== SEC_MAX_ALL ==="
catch {{ report_checks -path_delay max -group_count 5 -endpoint_count 1 -fields {{slew cap input_pins nets fanout}} -digits 4 }}

puts "=== SEC_MIN_INTERNAL ==="
catch {{ report_checks -path_delay min -from [all_registers] -to [all_registers -data_pins] -group_count 5 -endpoint_count 1 -fields {{slew cap input_pins nets fanout}} -digits 4 }}

puts "=== SEC_MIN_TO_REG ==="
catch {{ report_checks -path_delay min -to [all_registers -data_pins] -group_count 5 -endpoint_count 1 -fields {{slew cap input_pins nets fanout}} -digits 4 }}

exit
""")
    p = subprocess.run(["nice", "-n", "15", "/home/matt/eda/openroad_env/bin/openroad", "-exit", str(tcl)], capture_output=True, text=True, timeout=300)
    (STA_DIR / f"sta_v2_{nm}.rpt").write_text(p.stdout + "\nSTDERR:\n" + p.stderr)
    binfo = {
        "max_internal": parse_section(p.stdout, "SEC_MAX_INTERNAL")[:5],
        "max_all": parse_section(p.stdout, "SEC_MAX_ALL")[:5],
        "min_internal": parse_section(p.stdout, "SEC_MIN_INTERNAL")[:5],
        "min_to_reg": parse_section(p.stdout, "SEC_MIN_TO_REG")[:5],
    }
    nets = set()
    for k, pl in binfo.items():
        for pt in pl:
            for s in pt["stages"]:
                all_cells[s["cell"]] += 1
                for nk in ("in_net", "out_net"):
                    if s.get(nk) and s[nk].get("net"):
                        nets.add(s[nk]["net"])
    spef_rc = extract_spef_nets(sp_path, nets)
    for k, pl in binfo.items():
        for pt in pl:
            for s in pt["stages"]:
                for nk in ("in_net", "out_net"):
                    nd = s.get(nk)
                    if nd and nd.get("net") in spef_rc:
                        nd.update(spef_rc[nd["net"]])
    summary[nm] = binfo
    p_max = binfo["max_internal"][0] if binfo["max_internal"] else (binfo["max_all"][0] if binfo["max_all"] else None)
    p_all = binfo["max_all"][0] if binfo["max_all"] else None
    p_min = binfo["min_internal"][0] if binfo["min_internal"] else (binfo["min_to_reg"][0] if binfo["min_to_reg"] else None)
    max_s = f"{p_max['dp_total_ps']:6.1f}ps({p_max['n_stages']:2d}st)" if p_max else "NONE"
    all_s = f"{p_all['dp_total_ps']:6.1f}ps({p_all['n_stages']:2d}st)" if p_all else "NONE"
    min_s = f"{p_min['dp_total_ps']:5.1f}ps({p_min['n_stages']:2d}st)" if p_min else "NONE"
    print(f"  {nm:32s} (rc={p.returncode}) | max_int={max_s} | max_all={all_s} | min_int={min_s} | spef={len(spef_rc)}/{len(nets)}", flush=True)

print("\n=== ALL UNIQUE CELL MASTERS ON v2.0 EXTRACTED PATHS ===")
for c, cnt in all_cells.most_common():
    print(f"  {c:34s}: {cnt}")

out_p = Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_v2/spice/block_spef_paths_hbm_v2.json")
out_p.write_text(json.dumps(summary, indent=2))
print(f"Saved -> {out_p}")
