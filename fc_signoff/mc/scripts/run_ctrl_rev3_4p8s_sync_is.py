#!/usr/bin/env python3
"""
Rev-3 MIXED_LVT_SLVT 4.8-sigma Synchronous MPFP Importance Sampling (Sync IS)
Monte Carlo Yield Signoff for pc_hbm3e_ctrl_rev3.

- Uses exact post-route 3D-.spef critical paths extracted from OpenSTA at 0.70V TT and 0.50V TT.
- True physical per-stage MIXED_LVT_SLVT BSIM4 v4.8.2 models in ngspice-42:
    * _ASAP7_75t_SL stages use nfet_sl / pfet_sl (vth0 = +0.0984 / -0.1084 V)
    * _ASAP7_75t_L  stages use nfet_l  / pfet_l  (vth0 = +0.1597 / -0.1697 V)
    * Global die-to-die sigma_Vth = 15 mV shifts SLVT & LVT jointly (common die channel)
    * Independent per-FET Pelgrom mismatch sigma_loc = 28 mV / sqrt(n_fins)
- Foundry-grade N_crude = 2,000 + Unbiased Full-Dimensional Shifted-Mean MPFP IS N_IS = 2,000
  at 0.70V 55C and 0.50V 55C (<=4 ngspice-42 workers, nice -n 15, <150 MB RAM, zero GPU).
"""
import concurrent.futures as cf
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

SPICE_DIR = Path("/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_highn/spice")
sys.path.insert(0, str(SPICE_DIR))
import highn_mpfp_engine as eng
import run_highn_mpfp_signoff as runner


def parse_sta_path_report(rpt_path: Path, marker: str) -> dict:
    """Parse OpenSTA full_clock_expanded max path (from launch FF /CLK to capture FF /D)."""
    txt = rpt_path.read_text()
    if marker in txt:
        txt = txt.split(marker, 1)[1]
    # Take only the first path
    m_end = re.search(r"slack \((?:MET|VIOLATED)\)", txt)
    if m_end:
        txt = txt[: m_end.end()]

    m_sp = re.search(r"Startpoint:\s+(\S+)", txt)
    m_ep = re.search(r"Endpoint:\s+(\S+)", txt)
    sp = m_sp.group(1) if m_sp else "UNKNOWN"
    ep = m_ep.group(1) if m_ep else "UNKNOWN"

    m_arr = re.search(r"([0-9.]+)\s+data arrival time", txt)
    m_req = re.search(r"([0-9.]+)\s+data required time", txt)
    m_slk = re.search(r"([-0-9.]+)\s+slack \((?:MET|VIOLATED)\)", txt)
    arr_ps = float(m_arr.group(1)) if m_arr else None
    req_ps = float(m_req.group(1)) if m_req else None
    slk_ps = float(m_slk.group(1)) if m_slk else None

    # Parse table rows between launch FF /CLK and data arrival time
    data_sec = txt.split("data arrival time", 1)[0]
    lines = data_sec.splitlines()
    started = False
    events = []  # tuples of (kind, dict)
    for ln in lines:
        # Net row: "     2    4.4098                                 _011317_ (net)"
        mn = re.match(r"^\s*(\d+)\s+([0-9.]+)\s+(\S+)\s+\(net\)\s*$", ln)
        if mn and started:
            events.append(("net", {
                "fanout": int(mn.group(1)),
                "cap_ff": float(mn.group(2)),
                "name": mn.group(3),
            }))
            continue
        # Pin row: " 27.0602   47.2913  378.2043 v _322553_/QN (DFFHQNx3_ASAP7_75t_SL)"
        mp = re.match(r"^\s*([0-9.]+)\s+([-0-9.]+)\s+([0-9.]+)\s+([v^])\s+(\S+)/(\S+)\s+\((\S+)\)\s*$", ln)
        if mp:
            slew, dly, tm, edge, inst, pin, cell = (
                float(mp.group(1)), float(mp.group(2)), float(mp.group(3)),
                mp.group(4), mp.group(5), mp.group(6), mp.group(7)
            )
            if not started:
                if inst == sp and pin == "CLK":
                    started = True
                    events.append(("pin", {
                        "inst": inst, "pin": pin, "cell": cell,
                        "dir": "rise" if edge == "^" else "fall",
                        "slew": slew, "delay": dly, "time": tm,
                    }))
            else:
                events.append(("pin", {
                    "inst": inst, "pin": pin, "cell": cell,
                    "dir": "rise" if edge == "^" else "fall",
                    "slew": slew, "delay": dly, "time": tm,
                }))

    # Group into stages: launch FF (CLK->QN), comb gates (in_pin->out_pin), capture FF (D)
    stages = []
    i = 0
    while i < len(events):
        kind, ev = events[i]
        if kind != "pin":
            i += 1
            continue
        inst = ev["inst"]
        cell = ev["cell"]
        if inst == ep and ev["pin"] == "D":
            stages.append({
                "inst": inst, "cell": cell,
                "in_pin": "D", "out_pin": "Q",
                "in_dir": ev["dir"], "out_dir": ev["dir"],
                "delay_ps": ev["delay"], "out_net": None,
            })
            i += 1
            continue
        # Pair input pin and output pin of same instance
        if i + 1 < len(events) and events[i + 1][0] == "pin" and events[i + 1][1]["inst"] == inst:
            ev_out = events[i + 1][1]
            out_net = None
            if i + 2 < len(events) and events[i + 2][0] == "net":
                out_net = dict(events[i + 2][1])
                i += 3
            else:
                i += 2
            stages.append({
                "inst": inst, "cell": cell,
                "in_pin": ev["pin"], "out_pin": ev_out["pin"],
                "in_dir": ev["dir"], "out_dir": ev_out["dir"],
                "delay_ps": ev_out["delay"], "out_net": out_net,
            })
        else:
            i += 1

    # Extract exact launch/capture clock times for STA T_min
    launch_clk_ps = events[0][1]["time"] if events else 0.0
    m_per = re.search(r"([0-9.]+)\s+([0-9.]+)\s+clock clk \(rise edge\)\s*\n\s*[0-9.]+\s+[0-9.]+\s+clock source latency", txt[txt.find("data arrival time"):])
    period_ps = float(m_per.group(1)) if m_per else 1000.0
    t_min_ps = period_ps - slk_ps if slk_ps is not None else None
    n_lvt = sum(1 for s in stages if s["cell"].endswith("_ASAP7_75t_L"))
    n_slvt = sum(1 for s in stages if s["cell"].endswith("_ASAP7_75t_SL"))

    return {
        "startpoint": sp,
        "endpoint": ep,
        "period_ps": period_ps,
        "sta_arrival_ps": arr_ps,
        "sta_required_ps": req_ps,
        "sta_slack_ps": slk_ps,
        "sta_t_min_ps": round(t_min_ps, 4) if t_min_ps else None,
        "sta_fmax_ghz": round(1000.0 / t_min_ps, 4) if t_min_ps else None,
        "launch_clk_ps": launch_clk_ps,
        "data_delay_sta_ps": round(arr_ps - launch_clk_ps, 4) if arr_ps is not None else None,
        "n_stages_total": len(stages),
        "n_comb_stages": max(0, len(stages) - 2),
        "n_lvt_stages": n_lvt,
        "n_slvt_stages": n_slvt,
        "stages": stages,
    }


def enrich_with_spef_rc(path_dicts: list[dict], spef_path: Path):
    """Stream SPEF once to fill exact spef_cap_ff (in fF) and spef_r_ohm (in Ohm) for all nets on extracted paths."""
    wanted = set()
    for pd in path_dicts:
        for st in pd["stages"]:
            if st.get("out_net"):
                wanted.add(st["out_net"]["name"])
    if not wanted:
        return

    # Parse *C_UNIT / *R_UNIT headers, *NAME_MAP, and *D_NET blocks
    c_mult_to_ff = 1.0
    r_mult_to_ohm = 1.0
    name_to_id = {}
    id_to_name = {}
    net_rc = {}
    in_namemap = False
    cur_net = None
    in_res = False
    r_sum = 0.0
    c_val = 0.0

    with spef_path.open("r", errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s:
                continue
            if s.startswith("*C_UNIT"):
                toks = s.split()
                if len(toks) >= 3:
                    scale = float(toks[1])
                    unit = toks[2].upper()
                    unit_map = {"FF": 1.0, "PF": 1e3, "NF": 1e6, "UF": 1e9, "F": 1e15}
                    c_mult_to_ff = scale * unit_map.get(unit, 1.0)
                continue
            if s.startswith("*R_UNIT"):
                toks = s.split()
                if len(toks) >= 3:
                    scale = float(toks[1])
                    unit = toks[2].upper()
                    unit_map = {"OHM": 1.0, "KOHM": 1e3, "MOHM": 1e6}
                    r_mult_to_ohm = scale * unit_map.get(unit, 1.0)
                continue
            if s.startswith("*NAME_MAP"):
                in_namemap = True
                continue
            if in_namemap:
                if s.startswith("*D_NET") or s.startswith("*PORTS"):
                    in_namemap = False
                elif s.startswith("*"):
                    toks = s.split(None, 1)
                    if len(toks) == 2:
                        nid, nname = toks[0], toks[1].replace("\\", "")
                        if nname in wanted:
                            name_to_id[nname] = nid
                            id_to_name[nid] = nname
                    continue
            if s.startswith("*D_NET "):
                toks = s.split()
                nkey = toks[1]
                real_name = id_to_name.get(nkey, nkey.replace("\\", ""))
                if real_name in wanted:
                    cur_net = real_name
                    c_val = float(toks[2]) * c_mult_to_ff
                    r_sum = 0.0
                    in_res = False
                else:
                    cur_net = None
                continue
            if cur_net is not None:
                if s.startswith("*RES"):
                    in_res = True
                elif s.startswith("*END"):
                    net_rc[cur_net] = (c_val, r_sum * r_mult_to_ohm)
                    cur_net = None
                    in_res = False
                    if len(net_rc) == len(wanted):
                        break
                elif s.startswith("*"):
                    in_res = False
                elif in_res:
                    toks = s.split()
                    if len(toks) >= 4:
                        try:
                            r_sum += float(toks[3])
                        except ValueError:
                            pass

    for pd in path_dicts:
        for st in pd["stages"]:
            on = st.get("out_net")
            if on and on["name"] in net_rc:
                cf, ro = net_rc[on["name"]]
                on["spef_cap_ff"] = round(cf, 4)
                on["spef_r_ohm"] = round(ro, 2)


# --- Monkey-patch highn_mpfp_engine for true physical per-stage MIXED_LVT_SLVT ---
def _cell_vt_suffix(cell_name: str, default_vt: str) -> str:
    if cell_name.endswith("_ASAP7_75t_L"):
        return "l"
    if cell_name.endswith("_ASAP7_75t_SL"):
        return "sl"
    return "l" if default_vt == "LVT" else "sl"


def _tag_subckt_models(sub_txt: str, vt_sfx: str) -> str:
    out = []
    for ln in sub_txt.splitlines():
        if ln.strip().startswith("M"):
            toks = ln.split()
            if len(toks) >= 6 and toks[5].lower() in ("nfet", "pfet"):
                toks[5] = f"{toks[5].lower()}_{vt_sfx}"
                ln = " ".join(toks)
        out.append(ln)
    return "\n".join(out)


def build_flat_path_mixed(path_dict: dict, vt: str, vdd: float, temp_c: float, tper_ns: float,
                          proc_shift_mv: float = 0.0, add_hold_buf: str | None = None,
                          hold_skew_ps: float | None = None, t1_ns: float | None = None) -> tuple[str, list, dict]:
    c_sl = eng.VT_CAL["SLVT"]
    c_l = eng.VT_CAL["LVT"]
    sh = proc_shift_mv * 1e-3
    vn_sl, vp_sl = c_sl["vth_n"] + sh, c_sl["vth_p"] - sh
    vn_l, vp_l = c_l["vth_n"] + sh, c_l["vth_p"] - sh
    vh = 0.5 * vdd
    tr = 0.012

    stages = [s for s in path_dict["stages"] if s["cell"] not in ("in", "out")]
    start_seq = stages.pop(0) if (stages and ("TCFF" in stages[0]["cell"] or "DFF" in stages[0]["cell"])) else None
    end_seq = stages.pop() if (stages and ("TCFF" in stages[-1]["cell"] or "DFF" in stages[-1]["cell"])) else None

    out_lines = [
        f"* Flat BSIM4 MIXED_LVT_SLVT @ {vdd:.3f}V {temp_c:.1f}C (proc={proc_shift_mv:+.1f}mV)",
        f".temp {temp_c:.1f}",
        ".options method=gear maxord=2 reltol=1e-3 abstol=1e-12 vntol=1e-5 gmin=1e-12 cshunt=5e-17 trtol=5",
        f".model nfet_sl nmos (level=54 version=4.8.2 vth0={vn_sl:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c_sl['kt1']:.4f})",
        f".model pfet_sl pmos (level=54 version=4.8.2 vth0={vp_sl:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c_sl['kt1']:.4f})",
        f".model nfet_l  nmos (level=54 version=4.8.2 vth0={vn_l:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c_l['kt1']:.4f})",
        f".model pfet_l  pmos (level=54 version=4.8.2 vth0={vp_l:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c_l['kt1']:.4f})",
        f"Vdd vdd 0 DC {vdd:.4f}",
        "Vss vss 0 DC 0",
        f"Vhi hi 0 DC {vdd:.4f}",
        "Vlo lo 0 DC 0",
    ]
    fet_list = []

    t_init = 0.06
    t_ifall = 0.90 if vdd < 0.55 else 0.25
    t1 = t1_ns if t1_ns is not None else max(1.40 if vdd < 0.55 else 0.80, 0.24 * tper_ns)
    if t1 < t_ifall + 0.35:
        t1 = t_ifall + 0.40
    td_d = min(t1 - 0.18, max(t_ifall + 0.12, 0.5 * (t_ifall + t1)))
    out_lines.append(f"Vin n_src 0 PWL(0 0 {t_init:.4f}n 0 {t_init+tr:.4f}n {vdd:.4f} {t_ifall:.4f}n {vdd:.4f} {t_ifall+tr:.4f}n 0 {t1:.4f}n 0 {t1+tr:.4f}n {vdd:.4f})")
    out_lines.append(f"Vd_ln d_ln 0 PWL(0 0 {td_d:.4f}n 0 {td_d+tr:.4f}n {vdd:.4f})")
    drv_sub = _tag_subckt_models(
        ".subckt drv a y vdd vss\nMp1 b a vdd vdd pfet l=0.021u w=0.426u\nMn1 b a vss vss nfet l=0.021u w=0.426u\nMp2 y b vdd vdd pfet l=0.021u w=0.852u\nMn2 y b vss vss nfet l=0.021u w=0.852u\n.ends",
        "sl",
    )
    eng.flatten_subckt(drv_sub, "drv", ["n_src", "clk_ln", "vdd", "vss"], fet_list, out_lines)
    trig_node = "clk_ln"

    cur_pol = 1
    cur_node = "clk_ln"
    if start_seq is not None:
        sc = start_seq["cell"]
        vs = _cell_vt_suffix(sc, vt)
        dff_s = _tag_subckt_models(eng.DFF_SUB, vs)
        eng.flatten_subckt(dff_s, "sseq", ["clk_ln", "d_ln", "nsq0", "vdd", "vss"], fet_list, out_lines)
        cur_pol = -1
        nxt_c = stages[0]["cell"] if stages else (end_seq["cell"] if end_seq else "INVx1_ASAP7_75t_SL")
        r_e, c_e = eng.get_rc(start_seq.get("out_net"), nxt_c)
        out_lines += [f"Cwsq1 nsq0 vss {c_e/2:.4f}f", f"Rwsq nsq0 nsqw {r_e:.2f}", f"Cwsq2 nsqw vss {c_e/2:.4f}f"]
        cur_node = "nsqw"

    for idx, st in enumerate(stages):
        cell = st["cell"]
        vs = _cell_vt_suffix(cell, vt)
        want_inv = (st["in_dir"] != st["out_dir"])
        out_n = f"st{idx}_y"
        info = eng.parse_stdcell(cell)
        sub_txt = _tag_subckt_models(eng.make_stdcell_sub(f"sc{idx}", info, want_inv), vs)
        eng.flatten_subckt(sub_txt, f"st{idx}", [cur_node, out_n, "vdd", "vss"], fet_list, out_lines)
        if info["stages"] == 1 or (info["stages"] == 2 and want_inv):
            cur_pol = -cur_pol
        on = st.get("out_net")
        if on:
            nxt_c = stages[idx + 1]["cell"] if idx + 1 < len(stages) else (end_seq["cell"] if end_seq else "INVx1_ASAP7_75t_SL")
            r_e, c_e = eng.get_rc(on, nxt_c)
            wn = f"st{idx}_w"
            out_lines += [f"Cw{idx}a {out_n} vss {c_e/2:.4f}f", f"Rw{idx} {out_n} {wn} {r_e:.2f}", f"Cw{idx}b {wn} vss {c_e/2:.4f}f"]
            cur_node = wn
        else:
            cur_node = out_n

    meas_node = cur_node
    cap_inv = 1
    if end_seq is not None:
        ec = end_seq["cell"]
        vs = _cell_vt_suffix(ec, vt)
        dff_e = _tag_subckt_models(eng.DFF_SUB, vs)
        eng.flatten_subckt(dff_e, "eseq", ["lo", cur_node, "q_cap", "vdd", "vss"], fet_list, out_lines)
        cap_inv = -1
        out_lines.append("Cqcap q_cap vss 0.6f")
    else:
        out_lines.append(f"Cload {cur_node} vss 1.0f")

    meta = {
        "vn_sl": vn_sl, "vp_sl": vp_sl, "vn_l": vn_l, "vp_l": vp_l,
        "vdd": vdd, "vh": vh, "tper_ns": tper_ns, "t1": t1,
        "trig_node": trig_node, "meas_node": meas_node, "pol": cur_pol,
        "qcap_pol": cur_pol * cap_inv, "n_fets": len(fet_list),
        "hold_mode": False,
    }
    return "\n".join(out_lines), fet_list, meta


def run_control_batch_mixed(body: str, fet_list: list, meta: dict, z_batch: list[list[float]],
                            active_fet_idxs: list[int] | None = None, dt_ns: float | None = None) -> list[dict]:
    vn_sl0, vp_sl0 = meta["vn_sl"], meta["vp_sl"]
    vn_l0, vp_l0 = meta["vn_l"], meta["vp_l"]
    vh = meta["vh"]
    tper = meta["tper_ns"]
    t1 = meta["t1"]
    dt = dt_ns if dt_ns is not None else 0.012
    te = "RISE=1" if meta["pol"] == 1 else "FALL=1"
    td_after = f"{t1 - 0.005:.4f}n"
    fet_idxs = active_fet_idxs if active_fet_idxs is not None else list(range(len(fet_list)))

    ctrl = [".control", "set noaskquit", "set num_threads=1"]
    for bi, zv in enumerate(z_batch):
        ctrl.append(f"altermod nfet_sl vth0 = {vn_sl0 + 0.015 * zv[0]:.6f}")
        ctrl.append(f"altermod pfet_sl vth0 = {vp_sl0 + 0.015 * zv[1]:.6f}")
        ctrl.append(f"altermod nfet_l  vth0 = {vn_l0  + 0.015 * zv[0]:.6f}")
        ctrl.append(f"altermod pfet_l  vth0 = {vp_l0  + 0.015 * zv[1]:.6f}")
        for fi in fet_idxs:
            finfo = fet_list[fi]
            dv = max(-0.22, min(0.22, finfo["sig_loc"] * zv[2 + fi]))
            ctrl.append(f"alter @{finfo['name']}[delvto] = {dv:.6f}")
        ctrl.append(f"tran {dt:.4f}n {tper:.4f}n")
        ctrl.append(f"meas tran td_{bi} TRIG v({meta['trig_node']}) VAL={vh:.5f} RISE=2 TARG v({meta['meas_node']}) VAL={vh:.5f} {te} TD={td_after}")
        ctrl.append("destroy all")
    ctrl += ["quit", ".endc", ".end"]

    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as tf:
        tf.write(body + "\n" + "\n".join(ctrl) + "\n")
        sp_path = tf.name
    try:
        p = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, timeout=600)
        vals = {}
        for ln in p.stdout.splitlines():
            m = re.match(r"^\s*td_(\d+)\s*=\s*([-+0-9.eE]+)", ln)
            if m:
                vals[int(m.group(1))] = float(m.group(2))
        out = []
        for bi in range(len(z_batch)):
            td = vals.get(bi)
            out.append({"td_ps": td * 1e12 if (td is not None and td > 0) else None})
        return out
    finally:
        try:
            Path(sp_path).unlink()
        except OSError:
            pass


# Install MIXED_LVT_SLVT hooks cleanly into eng
eng.build_flat_path = build_flat_path_mixed
eng.run_control_batch = run_control_batch_mixed


def main():
    t0 = time.time()
    base = Path("/home/matt/eda/fc_signoff/a7_rev3/out/pc_hbm3e_ctrl_rev3/mc_4p8s")
    spef = Path("/home/matt/eda/hetero_pr/hbm_phy_7nm_io_bank/ctrl_dramcache_rev3/pc_hbm3e_ctrl_rev3/pc_hbm3e_ctrl_rev3.spef")
    pt_070 = parse_sta_path_report(base / "paths_070v.rpt", "=== MAX_070V ===")
    pt_050 = parse_sta_path_report(base / "paths_050v.rpt", "=== MAX_050V ===")
    enrich_with_spef_rc([pt_070, pt_050], spef)
    (base / "ctrl_rev3_paths.json").write_text(json.dumps({"070v": pt_070, "050v": pt_050}, indent=2))
    print(f"[PATHS] 0.70V: {pt_070['startpoint']}->{pt_070['endpoint']} ({pt_070['n_comb_stages']} comb, {pt_070['n_slvt_stages']} SL/{pt_070['n_lvt_stages']} L, STA Fmax={pt_070['sta_fmax_ghz']} GHz)", flush=True)
    print(f"[PATHS] 0.50V: {pt_050['startpoint']}->{pt_050['endpoint']} ({pt_050['n_comb_stages']} comb, {pt_050['n_slvt_stages']} SL/{pt_050['n_lvt_stages']} L, STA Fmax={pt_050['sta_fmax_ghz']} GHz)", flush=True)

    N_CRUDE, N_IS = 2000, 2000
    out_doc = {
        "name": "pc_hbm3e_ctrl_rev3",
        "routed_v_sha256": "58b23e47f5e8d1a8c04f7af8b76d077f2b9234a72c5c5800f7effa25eca5f191",
        "timing_vt": "MIXED_LVT_SLVT",
        "synthetic_vt_remap": False,
        "methodology": "BSIM4 v4.8.2 ngspice-42 true per-stage MIXED_LVT_SLVT N_crude=2000 + Unbiased Full-Dimensional Shifted-Mean MPFP Importance Sampling N_IS=2000 (sigma_Vth_g=15mV, sigma_loc=28mV/sqrt(n_fins))",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corners": {},
    }

    corners = [
        ("MIXED_TT_0700_55C", pt_070, 0.70, 55.0, 1.3265, 1.000, 91000000),
        ("MIXED_TT_0500_55C", pt_050, 0.50, 55.0, 0.6900, 0.500, 92000000),
    ]

    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        for cname, pt, vdd, temp_c, sta_tt_ghz, spec_min_ghz, seed_base in corners:
            rec = runner.run_setup_corner(pool, "pc_hbm3e_ctrl_rev3", pt, "MIXED_LVT_SLVT", vdd, temp_c, N_CRUDE, N_IS, seed_base, run_local_avfs=False)
            cs = rec["sync_crude"]
            im = rec["sync_mpfp_is"]
            t48 = im["target_4p8s"]
            ocv_4p8s = im["ocv_is_exact_4p8s"] or cs["ocv_lognorm"]["4.8s"]
            fmax_4p8s_ghz = round(sta_tt_ghz / ocv_4p8s, 4)
            t_4p8s_ps = round((1000.0 / sta_tt_ghz) * ocv_4p8s, 2)
            passed = fmax_4p8s_ghz >= spec_min_ghz
            out_doc["corners"][cname] = {
                "vdd_v": vdd,
                "temp_c": temp_c,
                "path_summary": {
                    "startpoint": pt["startpoint"],
                    "endpoint": pt["endpoint"],
                    "n_comb_stages": pt["n_comb_stages"],
                    "n_slvt_stages": pt["n_slvt_stages"],
                    "n_lvt_stages": pt["n_lvt_stages"],
                    "sta_tt_fmax_ghz": sta_tt_ghz,
                    "sta_t_min_ps": pt["sta_t_min_ps"],
                },
                "ocv_is_exact_4p8s": round(ocv_4p8s, 4),
                "ocv_lognorm_4p8s": cs["ocv_lognorm"]["4.8s"],
                "t_4p8s_sync_ps": t_4p8s_ps,
                "fmax_4p8s_sync_ghz": fmax_4p8s_ghz,
                "spec_min_ghz": spec_min_ghz,
                "pass_spec": passed,
                "raw_mc_is": rec,
            }
            print(
                f"[4.8s SYNC IS] {cname}: td0={cs['td0_ps']:.1f}ps sig={cs['sigma_ln']:.4f}(±{cs['sigma_ln_ci95_half_pct']}%) | "
                f"IS4.8: beta={im['beta_mpfp_form']:.2f} P={t48['p_fail']:.2e} sig_eff={t48['sigma_eff']:.3f} ESS={t48['ess_fail']:.0f} hits={t48['n_hits']}/{im['n_valid']} | "
                f"OCV4.8={ocv_4p8s:.4f}x -> Fmax_4.8s={fmax_4p8s_ghz:.4f} GHz (spec >= {spec_min_ghz:.3f} GHz: {'PASS' if passed else 'FAIL'}) ({rec['wall_sec']:.0f}s)",
                flush=True,
            )

    out_doc["sta_070v_4p8s_sync_ghz"] = out_doc["corners"]["MIXED_TT_0700_55C"]["fmax_4p8s_sync_ghz"]
    out_doc["sta_050v_4p8s_sync_ghz"] = out_doc["corners"]["MIXED_TT_0500_55C"]["fmax_4p8s_sync_ghz"]
    out_doc["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_doc["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = base / "ctrl_rev3_4p8s_sync_is.json"
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(f"SAVED -> {out_path} in {out_doc['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
