import json, re
from pathlib import Path

STA_JSON = Path("/home/matt/eda/fc_signoff/mc/sta/extracted_paths_all6.json")
OUT_JSON = Path("/home/matt/eda/fc_signoff/mc/spice/block_spef_paths.json")

SPEF_MAP = {
    "w1_v5_lags_trim_32x288": "/home/matt/eda/hetero_pr/v5_lags_opt_final/blocks/w1_v5_lags_trim_32x288/w1_v5_lags_trim_32x288.spef",
    "w2_v5_lags_chunk32_skip": "/home/matt/eda/hetero_pr/v5_lags_opt_final/blocks/w2_v5_lags_chunk32_skip/w2_v5_lags_chunk32_skip.spef",
    "blk_relu2_lags": "/home/matt/eda/hetero_pr/v5_lags_opt_final/blocks/blk_relu2_lags/blk_relu2_lags.spef",
    "blk_row_rescale_lags": "/home/matt/eda/hetero_pr/v5_lags_islands/blocks/blk_row_rescale_lags/blk_row_rescale_lags.spef",
    "blk_rmsnorm_lags": "/home/matt/eda/fc_signoff/mc/spef/blk_rmsnorm_lags.spef",
    "blk_conv_mingru_lags": "/home/matt/eda/hetero_pr/v5_lags_islands/blocks/blk_conv_mingru_lags/blk_conv_mingru_lags.spef",
}

def extract_spef_nets(spef_path: Path, target_nets: set[str]) -> dict:
    """Parse *NAME_MAP and *D_NET sections for target_nets to get exact wire C (fF) & effective R (ohm)."""
    name_to_id = {}
    id_to_name = {}
    c_unit_ff = 1.0   # default PF -> 1000 fF, FF -> 1 fF
    r_unit_ohm = 1.0  # default OHM -> 1, KOHM -> 1000
    in_namemap = False
    target_ids = set()
    res = {}

    # Normalize target net names (SPEF may escape brackets \[ \])
    def norm(s):
        return s.replace("\\[", "[").replace("\\]", "]").replace("\\", "")

    norm_targets = {norm(n): n for n in target_nets}

    cur_net = None
    cur_c_tot = 0.0
    cur_r_sum = 0.0
    cur_r_cnt = 0
    in_res = False

    with spef_path.open("r", errors="ignore") as f:
        for line in f:
            ls = line.strip()
            if not ls:
                continue
            if ls.startswith("*C_UNIT"):
                parts = ls.split()
                val = float(parts[1])
                unit = parts[2].upper()
                c_unit_ff = val * (1000.0 if unit == "PF" else (1.0 if unit == "FF" else 1e15))
                continue
            if ls.startswith("*R_UNIT"):
                parts = ls.split()
                val = float(parts[1])
                unit = parts[2].upper()
                r_unit_ohm = val * (1000.0 if unit == "KOHM" else 1.0)
                continue
            if ls.startswith("*NAME_MAP"):
                in_namemap = True
                continue
            if in_namemap:
                if ls.startswith("*"):
                    parts = ls.split(None, 1)
                    if len(parts) == 2 and parts[0].startswith("*") and parts[0][1:].isdigit():
                        nid, nname = parts[0], parts[1].strip()
                        nn = norm(nname)
                        if nn in norm_targets:
                            id_to_name[nid] = norm_targets[nn]
                            target_ids.add(nid)
                        continue
                    else:
                        in_namemap = False
                else:
                    continue
            if ls.startswith("*D_NET"):
                parts = ls.split()
                nid = parts[1]
                net_name = id_to_name.get(nid)
                if net_name is None:
                    nn = norm(nid)
                    if nn in norm_targets:
                        net_name = norm_targets[nn]
                if net_name is not None:
                    cur_net = net_name
                    cur_c_tot = float(parts[2]) * c_unit_ff
                    cur_r_sum = 0.0
                    cur_r_cnt = 0
                    in_res = False
                else:
                    cur_net = None
                continue
            if cur_net is not None:
                if ls.startswith("*END"):
                    # Effective driver-to-sink path resistance ~ R_total / max(1, sqrt(fanout)) or R_total * 0.5 for tree
                    # Store raw total wire R and total wire C; stage builder scales by 1/sqrt(fanout) for tree!
                    res[cur_net] = {
                        "spef_c_wire_ff": round(cur_c_tot, 4),
                        "spef_r_total_ohm": round(cur_r_sum * r_unit_ohm, 2),
                        "spef_r_segs": cur_r_cnt,
                    }
                    cur_net = None
                    in_res = False
                elif ls.startswith("*RES"):
                    in_res = True
                elif ls.startswith("*CAP") or ls.startswith("*CONN"):
                    in_res = False
                elif in_res:
                    parts = ls.split()
                    if len(parts) >= 4:
                        try:
                            cur_r_sum += float(parts[3])
                            cur_r_cnt += 1
                        except ValueError:
                            pass
    return res

data = json.loads(STA_JSON.read_text())
out = {}
for nm, binfo in data.items():
    nets = set()
    for k in ("max_internal", "max_lags_ctrl", "min_internal", "min_to_reg"):
        for p in binfo.get(k, []):
            for s in p["stages"]:
                if s.get("in_net") and s["in_net"].get("net"):
                    nets.add(s["in_net"]["net"])
                if s.get("out_net") and s["out_net"].get("net"):
                    nets.add(s["out_net"]["net"])
    spef_rc = extract_spef_nets(Path(SPEF_MAP[nm]), nets)
    # Annotate every stage with exact SPEF wire R/C
    for k in ("max_internal", "max_lags_ctrl", "min_internal", "min_to_reg"):
        for p in binfo.get(k, []):
            for s in p["stages"]:
                for nk in ("in_net", "out_net"):
                    nd = s.get(nk)
                    if nd and nd.get("net") in spef_rc:
                        nd.update(spef_rc[nd["net"]])
    out[nm] = binfo
    matched = len(spef_rc)
    print(f"  {nm:26s}: matched {matched:3d}/{len(nets):3d} path nets in .spef", flush=True)
    # Print top-1 max_internal SPEF wire stats
    p0 = binfo["max_internal"][0]
    w_cs = [s["out_net"].get("spef_c_wire_ff", 0.0) for s in p0["stages"] if s.get("out_net")]
    w_rs = [s["out_net"].get("spef_r_total_ohm", 0.0) for s in p0["stages"] if s.get("out_net")]
    print(f"    max_internal #1: sum_Cwire={sum(w_cs):.1f}fF, max_Cwire={max(w_cs, default=0):.1f}fF, max_Rtot={max(w_rs, default=0):.0f}ohm", flush=True)

OUT_JSON.write_text(json.dumps(out, indent=2))
print(f"Saved -> {OUT_JSON}")
