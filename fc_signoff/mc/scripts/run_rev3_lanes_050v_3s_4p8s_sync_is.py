#!/usr/bin/env python3
"""
Rev-3 MIXED_LVT_SLVT BSIM4 v4.8.2 (ngspice-42) 3.0-sigma & 4.8-sigma Sync IS
Audit at 0.50V 55C across:
  - 4 Sealed Rev-3 Hero Lanes (U0 first, then D2, D3, D5 [overall + FF2FF])
  - 4 Core Rev-3 Leaf Macros (exactnorm_p7, softmax_p11_m1024, tans4b_p8_m1024, u0_gpu_w1_r0_c0_bootclamp)

Runs 100% locally on spark-424d (0% load on windows-wsl) using:
  - Exact post-route 3D-.spef (*C_UNIT/*R_UNIT dynamically parsed to fF/Ohm)
  - True physical per-stage MIXED_LVT_SLVT BSIM4 v4.8.2 models + real TCFF_1F_QUAD_CUST PEX
  - N_crude = 2,000 (direct empirical + lognorm 3.0s) + Full-Dimensional MPFP IS N_IS = 2,000 (4.8s)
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
if Path("/home/matt/.local/ngspice42/usr/bin/ngspice").exists():
    os.environ["PATH"] = "/home/matt/.local/ngspice42/usr/bin:" + os.environ.get("PATH", "")
    os.environ["SPICE_SCRIPTS"] = "/home/matt/.local/ngspice42/usr/share/ngspice/scripts"

STAGE = Path("/home/matt/.gemini/antigravity-cli/brain/4eeab4d9-a7e8-421d-9ab2-c7f2c5796f1b/scratch/rev3_mc_stage")
SPICE_DIR = STAGE / "fc_signoff/mc/hbm_phy_7nm_highn/spice"
STA_DIR = STAGE / "sta_rpts"
OUT_JSON = Path("/home/matt/compression/fc_signoff/mc/rev3_lanes_050v_3s_4p8s_sync_is.json")

# Patch PEX paths BEFORE importing highn_mpfp_engine (it reads PEX_PATHS at module import)
sys.path.insert(0, str(SPICE_DIR))
_eng_src = (SPICE_DIR / "highn_mpfp_engine.py").read_text()
_eng_patched = _eng_src.replace("/home/matt/eda/", str(STAGE) + "/")
_local_eng_path = STAGE / "highn_mpfp_engine_local.py"
_local_eng_path.write_text(_eng_patched)
_run_src = (SPICE_DIR / "run_highn_mpfp_signoff.py").read_text()
_run_patched = _run_src.replace(
    'sys.path.insert(0, "/home/matt/eda/fc_signoff/mc/hbm_phy_7nm_highn/spice")',
    f'sys.path.insert(0, "{STAGE}")',
).replace("import highn_mpfp_engine as eng", "import highn_mpfp_engine_local as eng")
(STAGE / "run_highn_mpfp_signoff_local.py").write_text(_run_patched)

sys.path.insert(0, str(STAGE))
import highn_mpfp_engine_local as eng
import run_highn_mpfp_signoff_local as runner


def parse_opensta32_path(rpt_path: Path, marker: str, default_period_ps: float = 2923.977) -> dict | None:
    """Parse OpenSTA 3.2.0 full_clock_expanded report with {slew cap input_pins fanout nets}."""
    txt = rpt_path.read_text()
    if marker not in txt:
        return None
    sec = txt.split(marker, 1)[1]
    if "===" in sec:
        sec = sec.split("===", 1)[0]
    m_end = re.search(r"slack \((?:MET|VIOLATED)\)", sec)
    if not m_end:
        return None
    sec = sec[: m_end.end()]

    m_sp = re.search(r"Startpoint:\s+(\S+)", sec)
    m_ep = re.search(r"Endpoint:\s+(\S+)", sec)
    sp = m_sp.group(1) if m_sp else "UNKNOWN"
    ep = m_ep.group(1) if m_ep else "UNKNOWN"

    m_arr = re.search(r"([0-9.]+)\s+data arrival time", sec)
    m_req = re.search(r"([0-9.]+)\s+data required time", sec)
    m_slk = re.search(r"([-0-9.]+)\s+slack \((?:MET|VIOLATED)\)", sec)
    arr_ps = float(m_arr.group(1)) if m_arr else None
    req_ps = float(m_req.group(1)) if m_req else None
    slk_ps = float(m_slk.group(1)) if m_slk else None

    m_per = re.search(r"([0-9.]+)\s+[0-9.]+\s+clock clk \(rise edge\)", sec[sec.find("data arrival time"):])
    period_ps = float(m_per.group(1)) if m_per else default_period_ps
    t_min_ps = period_ps - slk_ps if slk_ps is not None else None

    data_sec = sec.split("data arrival time", 1)[0]
    events = []
    started = False
    for ln in data_sec.splitlines():
        # Net line: "                                                   _net_name_ (net)" or " 2 4.4 _net_ (net)"
        mn_simple = re.match(r"^\s*(?:(\d+)\s+([0-9.]+)\s+)?(\S+)\s+\(net\)\s*$", ln)
        if mn_simple and started:
            events.append(("net", {
                "fanout": int(mn_simple.group(1)) if mn_simple.group(1) else None,
                "cap_ff": float(mn_simple.group(2)) if mn_simple.group(2) else None,
                "name": mn_simple.group(3),
            }))
            continue
        # Pin line with optional Fanout & Cap prefix (OpenSTA 3.2.0 puts Fanout Cap on output pins)
        mp = re.match(
            r"^\s*(?:(\d+)\s+([0-9.]+)\s+)?([0-9.]+)\s+([-0-9.]+)\s+([0-9.]+)\s+([v^])\s+(\S+)/(\S+)\s+\((\S+)\)\s*$",
            ln,
        )
        if mp:
            fo_s, cap_s, slew, dly, tm, edge, inst, pin, cell = mp.groups()
            ev = {
                "inst": inst, "pin": pin, "cell": cell,
                "dir": "rise" if edge == "^" else "fall",
                "slew": float(slew), "delay": float(dly), "time": float(tm),
                "fanout": int(fo_s) if fo_s else None,
                "cap_ff": float(cap_s) if cap_s else None,
            }
            if not started:
                if inst == sp and pin.lower() in ("clk", "ck"):
                    started = True
                    events.append(("pin", ev))
            else:
                events.append(("pin", ev))

    # Pair events into stages
    stages = []
    i = 0
    while i < len(events):
        kind, ev = events[i]
        if kind != "pin":
            i += 1
            continue
        inst, cell = ev["inst"], ev["cell"]
        if inst == ep and (i == len(events) - 1 or events[i + 1][0] != "pin" or events[i + 1][1]["inst"] != inst):
            stages.append({
                "inst": inst, "cell": cell,
                "in_pin": ev["pin"], "out_pin": "Q",
                "in_dir": ev["dir"], "out_dir": ev["dir"],
                "delay_ps": ev["delay"], "out_net": None,
                "is_endpoint": True,
            })
            i += 1
            continue
        if i + 1 < len(events) and events[i + 1][0] == "pin" and events[i + 1][1]["inst"] == inst:
            ev_out = events[i + 1][1]
            out_net = None
            if i + 2 < len(events) and events[i + 2][0] == "net":
                nd = dict(events[i + 2][1])
                if nd.get("fanout") is None:
                    nd["fanout"] = ev_out.get("fanout") or 1
                if nd.get("cap_ff") is None:
                    nd["cap_ff"] = ev_out.get("cap_ff") or 0.5
                out_net = nd
                i += 3
            else:
                if ev_out.get("cap_ff") is not None:
                    out_net = {"name": "", "fanout": ev_out.get("fanout") or 1, "cap_ff": ev_out["cap_ff"]}
                i += 2
            stages.append({
                "inst": inst, "cell": cell,
                "in_pin": ev["pin"], "out_pin": ev_out["pin"],
                "in_dir": ev["dir"], "out_dir": ev_out["dir"],
                "delay_ps": ev_out["delay"], "out_net": out_net,
                "is_startpoint": (inst == sp),
            })
        else:
            i += 1

    launch_clk_ps = events[0][1]["time"] if events else 0.0
    n_lvt = sum(1 for s in stages if s["cell"].endswith("_ASAP7_75t_L"))
    n_slvt = sum(1 for s in stages if s["cell"].endswith("_ASAP7_75t_SL") or s["cell"].endswith("_CUST"))
    lvt_gates = [
        {"inst": s["inst"], "cell": s["cell"], "delay_ps": round(s["delay_ps"], 2)}
        for s in stages if s["cell"].endswith("_ASAP7_75t_L")
    ]
    return {
        "startpoint": sp,
        "endpoint": ep,
        "period_ps": round(period_ps, 4),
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
        "lvt_gates": lvt_gates,
        "stages": stages,
    }


def enrich_with_spef_rc(path_dicts: list[dict], spef_path: Path):
    """Stream SPEF once with dynamic *C_UNIT / *R_UNIT conversion to fF and Ohm."""
    wanted = set()
    for pd in path_dicts:
        if not pd:
            continue
        for st in pd["stages"]:
            on = st.get("out_net")
            if on and on.get("name"):
                wanted.add(on["name"].replace("\\", ""))
    if not wanted:
        return

    c_mult_to_ff = 1.0
    r_mult_to_ohm = 1.0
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
                    c_mult_to_ff = float(toks[1]) * {"FF": 1.0, "PF": 1e3, "NF": 1e6, "UF": 1e9, "F": 1e15}.get(toks[2].upper(), 1.0)
                continue
            if s.startswith("*R_UNIT"):
                toks = s.split()
                if len(toks) >= 3:
                    r_mult_to_ohm = float(toks[1]) * {"OHM": 1.0, "KOHM": 1e3, "MOHM": 1e6}.get(toks[2].upper(), 1.0)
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
        if not pd:
            continue
        for st in pd["stages"]:
            on = st.get("out_net")
            if on:
                nm = on.get("name", "").replace("\\", "")
                if nm in net_rc:
                    cf, ro = net_rc[nm]
                    on["spef_cap_ff"] = round(cf, 4)
                    on["spef_r_ohm"] = round(ro, 2)


def _cell_vt_suffix(cell_name: str, default_vt: str) -> str:
    if cell_name.endswith("_ASAP7_75t_L"):
        return "l"
    if cell_name.endswith("_ASAP7_75t_SL") or cell_name.endswith("_CUST"):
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


def _is_stdcell_or_pex(cell: str) -> bool:
    return (
        cell.endswith("_ASAP7_75t_L")
        or cell.endswith("_ASAP7_75t_SL")
        or cell.endswith("_ASAP7_75t_R")
        or cell in eng.PEX_CACHE
    )


def _get_rc_mixed(nd: dict | None, nxt_cell: str | None) -> tuple[float, float]:
    if not nd:
        return 5.0, 0.03
    if nxt_cell is None or not _is_stdcell_or_pex(nxt_cell):
        # Driving a macro pin (not modeled with BSIM4 MOSFETs): keep full OpenSTA net cap_ff + SPEF wire R!
        fo = max(1, nd.get("fanout", 1))
        r_tot = nd.get("spef_r_ohm", 50.0)
        r_eff = max(5.0, min(r_tot, r_tot / (fo ** 0.65)))
        c_ext = max(0.03, nd.get("cap_ff", nd.get("spef_cap_ff", 1.0)))
        return r_eff, c_ext
    # Standard cell or PEX receiver: use exact OpenSTA total cap minus modeled receiver pin cap (prevents fanout cap inflation)
    fo = max(1, nd.get("fanout", 1))
    c_wire = nd.get("spef_cap_ff")
    c_sta = nd.get("cap_ff")
    r_tot = nd.get("spef_r_ohm", 50.0)
    r_eff = max(5.0, min(r_tot, r_tot / (fo ** 0.65)))
    if c_wire is not None and c_sta is not None:
        # Exact off-path pin cap = (c_sta - c_wire) * (fo-1)/fo, plus exact SPEF wire cap c_wire
        c_pins_all = max(0.0, c_sta - c_wire)
        c_ext = max(0.03, c_wire + c_pins_all * (fo - 1) / fo)
        return r_eff, c_ext
    return eng.get_rc(nd, nxt_cell)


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
    start_seq = stages.pop(0) if (stages and (stages[0].get("is_startpoint") or "TCFF" in stages[0]["cell"] or "DFF" in stages[0]["cell"])) else None
    end_seq = stages.pop() if (stages and (stages[-1].get("is_endpoint") or "TCFF" in stages[-1]["cell"] or "DFF" in stages[-1]["cell"])) else None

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
        if "DFF" in sc:
            dff_s = _tag_subckt_models(eng.DFF_SUB, vs)
            eng.flatten_subckt(dff_s, "sseq", ["clk_ln", "d_ln", "nsq0", "vdd", "vss"], fet_list, out_lines)
            cur_pol = -1
        elif sc in eng.PEX_CACHE:
            pex_s = _tag_subckt_models(eng.PEX_CACHE[sc], "sl")
            eng.flatten_subckt(pex_s, "sseq", ["clk_ln", "d_ln", "lo", "lo", "lo", "nsq0", "sq1", "sq2", "sq3", "vdd", "vss"], fet_list, out_lines)
            out_lines += ["Csq1 sq1 vss 0.5f", "Csq2 sq2 vss 0.5f", "Csq3 sq3 vss 0.5f"]
            cur_pol = 1
        else:
            # Macro launch (e.g., 8T SRAM output driver): SLVT strong output buffer stage
            mac_drv = _tag_subckt_models(eng.make_stdcell_sub("mac_sseq", {"func": "BUF", "fins": 12, "n_stack": 1, "p_stack": 1, "stages": 2}, False), "sl")
            eng.flatten_subckt(mac_drv, "sseq", ["clk_ln", "nsq0", "vdd", "vss"], fet_list, out_lines)
            cur_pol = 1
        nxt_c = stages[0]["cell"] if stages else (end_seq["cell"] if end_seq else None)
        r_e, c_e = _get_rc_mixed(start_seq.get("out_net"), nxt_c)
        out_lines += [f"Cwsq1 nsq0 vss {c_e/2:.4f}f", f"Rwsq nsq0 nsqw {r_e:.2f}", f"Cwsq2 nsqw vss {c_e/2:.4f}f"]
        cur_node = "nsqw"

    for idx, st in enumerate(stages):
        cell = st["cell"]
        vs = _cell_vt_suffix(cell, vt)
        want_inv = (st["in_dir"] != st["out_dir"])
        out_n = f"st{idx}_y"
        if cell in eng.PEX_CACHE:
            pex_c = _tag_subckt_models(eng.PEX_CACHE[cell], "sl")
            if cell in ("FA24_1F_CUST", "FA24_2F_CUST"):
                ip = st["in_pin"].upper()
                op = st["out_pin"].upper()
                in3 = [cur_node, "hi", "lo"] if ip == "A" else (["hi", cur_node, "lo"] if ip == "B" else ["hi", "lo", cur_node])
                if op == "SN":
                    eng.flatten_subckt(pex_c, f"st{idx}", in3 + [out_n, f"st{idx}_uc", "vdd", "vss"], fet_list, out_lines)
                    out_lines.append(f"Cu{idx}c st{idx}_uc vss 0.6f")
                else:
                    eng.flatten_subckt(pex_c, f"st{idx}", in3 + [f"st{idx}_us", out_n, "vdd", "vss"], fet_list, out_lines)
                    out_lines.append(f"Cu{idx}s st{idx}_us vss 0.6f")
                    cur_pol = -cur_pol
            else:
                eng.flatten_subckt(pex_c, f"st{idx}", [cur_node, out_n, "vdd", "vss"], fet_list, out_lines)
                cur_pol = -cur_pol
        else:
            info = eng.parse_stdcell(cell)
            sub_txt = _tag_subckt_models(eng.make_stdcell_sub(f"sc{idx}", info, want_inv), vs)
            eng.flatten_subckt(sub_txt, f"st{idx}", [cur_node, out_n, "vdd", "vss"], fet_list, out_lines)
            if info["stages"] == 1 or (info["stages"] == 2 and want_inv):
                cur_pol = -cur_pol
        on = st.get("out_net")
        if on:
            nxt_c = stages[idx + 1]["cell"] if idx + 1 < len(stages) else (end_seq["cell"] if end_seq else None)
            r_e, c_e = _get_rc_mixed(on, nxt_c)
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
        if "DFF" in ec:
            dff_e = _tag_subckt_models(eng.DFF_SUB, vs)
            eng.flatten_subckt(dff_e, "eseq", ["lo", cur_node, "q_cap", "vdd", "vss"], fet_list, out_lines)
            cap_inv = -1
            out_lines.append("Cqcap q_cap vss 0.6f")
        elif ec in eng.PEX_CACHE:
            pex_e = _tag_subckt_models(eng.PEX_CACHE[ec], "sl")
            eng.flatten_subckt(pex_e, "eseq", ["lo", cur_node, "lo", "lo", "lo", "q_cap", "eq1", "eq2", "eq3", "vdd", "vss"], fet_list, out_lines)
            out_lines += ["Ceq1 eq1 vss 0.5f", "Ceq2 eq2 vss 0.5f", "Ceq3 eq3 vss 0.5f", "Cqcap q_cap vss 0.6f"]
        else:
            # Macro input pin: full load cap is already on cur_node via _get_rc_mixed!
            out_lines.append(f"Cload {cur_node} vss 0.1f")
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


# Install MIXED_LVT_SLVT hooks cleanly into local eng
eng.build_flat_path = build_flat_path_mixed
eng.run_control_batch = run_control_batch_mixed


TARGETS = [
    # 4 Sealed Rev-3 Hero Lanes (U0 FIRST!) — POST-0.50V-4.8s ZERO-DRC SWAPMASTER + DFF_L->DFF_SL POLISH
    {
        "key": "u0_k2_1l_lane_tile_rev3_icg",
        "kind": "hero_lane",
        "routed_v_sha256": "f7d744c4",
        "spef": STAGE / "fc_signoff/hbm_pareto_fc/rev3_lanes/u0_k2_1l_8t/u0_k2_1l_lane_tile_rev3_icg/u0_k2_1l_lane_tile_rev3_icg.spef",
        "rpt": STA_DIR / "u0_k2_1l_lane_tile_rev3_icg_050v_nets.rpt",
        "spec_min_ghz": 0.342,
        "arch2_target_ghz": 0.4311,
        "markers": ["=== MAX_050V_OVERALL ===", "=== MAX_050V_LVT_ANY ==="],
        "seed": 31000000,
    },
    {
        "key": "d2_dense_1l_bitpar_lane_tile_rev3_icg",
        "kind": "hero_lane",
        "routed_v_sha256": "6868349d",
        "spef": STAGE / "fc_signoff/hbm_pareto_fc/rev3_lanes/d2_dense_1l_bp_8t/d2_dense_1l_bitpar_lane_tile_rev3_icg/d2_dense_1l_bitpar_lane_tile_rev3_icg.spef",
        "rpt": STA_DIR / "d2_dense_1l_bitpar_lane_tile_rev3_icg_050v_nets.rpt",
        "spec_min_ghz": 0.342,
        "markers": ["=== MAX_050V_OVERALL ===", "=== MAX_050V_LVT_ANY ==="],
        "seed": 32000000,
    },
    {
        "key": "d3_dense_1l_bitpar_lane_tile_rev3_icg",
        "kind": "hero_lane",
        "routed_v_sha256": "30a3b70c",
        "spef": STAGE / "fc_signoff/hbm_pareto_fc/rev3_lanes/d3_dense_1l_bp_8t/d3_dense_1l_bitpar_lane_tile_rev3_icg/d3_dense_1l_bitpar_lane_tile_rev3_icg.spef",
        "rpt": STA_DIR / "d3_dense_1l_bitpar_lane_tile_rev3_icg_050v_nets.rpt",
        "spec_min_ghz": 0.342,
        "markers": ["=== MAX_050V_OVERALL ===", "=== MAX_050V_LVT_ANY ==="],
        "seed": 33000000,
    },
    {
        "key": "d5_dense_1l_bitpar_lane_tile_rev3_icg",
        "kind": "hero_lane",
        "routed_v_sha256": "d512ec06",
        "spef": STAGE / "fc_signoff/hbm_pareto_fc/rev3_lanes/d5_dense_1l_bp_8t/d5_dense_1l_bitpar_lane_tile_rev3_icg/d5_dense_1l_bitpar_lane_tile_rev3_icg.spef",
        "rpt": STA_DIR / "d5_dense_1l_bitpar_lane_tile_rev3_icg_050v_nets.rpt",
        "spec_min_ghz": 0.342,
        "markers": ["=== MAX_050V_OVERALL ===", "=== MAX_050V_LVT_ANY ===", "=== MAX_050V_FF2FF ===", "=== MAX_050V_FF2FF_LVT ==="],
        "seed": 24000000,
    },
    # 4 Core Rev-3 Leaves — POST-0.50V-4.8s ZERO-DRC SWAPMASTER ECO
    {
        "key": "blk_exactnorm_96_p7_u60",
        "kind": "core_leaf",
        "routed_v_sha256": "0d7928f4",
        "spef": STAGE / "hetero_pr/hbm_phy_7nm_macros_v2_baked/rev3_macros/blk_exactnorm_96_p7_u60/blk_exactnorm_96_p7_u60.spef",
        "rpt": STA_DIR / "blk_exactnorm_96_p7_u60_050v_nets.rpt",
        "spec_min_ghz": 0.342,
        "markers": ["=== MAX_050V_OVERALL ===", "=== MAX_050V_LVT_ANY ==="],
        "seed": 25000000,
    },
    {
        "key": "blk_nibble_softmax_p11_m1024",
        "kind": "core_leaf",
        "routed_v_sha256": "971b5284",
        "spef": STAGE / "hetero_pr/hbm_phy_7nm_macros_v2_baked/rev3_macros/blk_nibble_softmax_p11_m1024/blk_nibble_softmax_p11_m1024.spef",
        "rpt": STA_DIR / "blk_nibble_softmax_p11_m1024_050v_nets.rpt",
        "spec_min_ghz": 0.342,
        "markers": ["=== MAX_050V_OVERALL ===", "=== MAX_050V_LVT_ANY ==="],
        "seed": 26000000,
    },
    {
        "key": "blk_tans4b_p8_m1024",
        "kind": "core_leaf",
        "routed_v_sha256": "ed8135c5",
        "spef": STAGE / "hetero_pr/hbm_phy_7nm_macros_v2_baked/rev3_macros/blk_tans4b_p8_m1024/blk_tans4b_p8_m1024.spef",
        "rpt": STA_DIR / "blk_tans4b_p8_m1024_050v_nets.rpt",
        "spec_min_ghz": 0.342,
        "markers": ["=== MAX_050V_OVERALL ===", "=== MAX_050V_LVT_ANY ==="],
        "seed": 27000000,
    },
    {
        "key": "u0_gpu_w1_r0_c0_bootclamp",
        "kind": "core_leaf",
        "routed_v_sha256": "bc8a7fe7",
        "spef": STAGE / "hetero_pr/hbm_phy_7nm_macros_v2_baked/rev3_macros/u0_gpu_w1_r0_c0_bootclamp/u0_gpu_w1_r0_c0_bootclamp.spef",
        "rpt": STA_DIR / "u0_gpu_w1_r0_c0_bootclamp_050v_nets.rpt",
        "spec_min_ghz": 0.342,
        "markers": ["=== MAX_050V_OVERALL ===", "=== MAX_050V_LVT_ANY ==="],
        "seed": 28000000,
    },
]


def main():
    dry_run = ("--dry-run" in sys.argv)
    only_keys = None
    for a in sys.argv[1:]:
        if a.startswith("--only="):
            only_keys = set(a.split("=", 1)[1].split(","))
    t_all = time.time()
    if only_keys and OUT_JSON.exists() and not dry_run:
        out_doc = json.loads(OUT_JSON.read_text())
    else:
        out_doc = {
            "audit": "Rev-3 MIXED_LVT_SLVT 0.50V 55C 3.0-sigma & 4.8-sigma Sync IS Audit (4 Hero Lanes + 4 Core Leaves)",
            "host": "spark-424d (0% windows-wsl compute)",
            "methodology": "BSIM4 v4.8.2 ngspice-42 true per-stage MIXED_LVT_SLVT + TCFF_1F_QUAD_CUST PEX + unit-verified SPEF RC; N_crude=2,000 + Unbiased Full-Dimensional MPFP IS N_IS=2,000 (sigma_Vth_g=15mV, sigma_loc=28mV/sqrt(n_fins))",
            "vdd_v": 0.50,
            "temp_c": 55.0,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "blocks": {},
        }

    N_CRUDE, N_IS = 2000, 2000
    workers = 12

    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        for tgt in TARGETS:
            bkey = tgt["key"]
            if only_keys and bkey not in only_keys:
                continue
            parsed = {}
            for mk in tgt["markers"]:
                tag = mk.strip("= ").lower()
                pt = parse_opensta32_path(tgt["rpt"], mk)
                if pt:
                    parsed[tag] = pt
            enrich_with_spef_rc(list(parsed.values()), tgt["spef"])

            # Deduplicate identical paths (e.g., max_050v_overall == max_050v_lvt_any)
            uniq_order = []
            sig_to_tag = {}
            alias_map = {}
            for tag, pt in parsed.items():
                sig = (pt["startpoint"], pt["endpoint"], pt["sta_t_min_ps"], pt["n_lvt_stages"], pt["n_slvt_stages"])
                if sig in sig_to_tag:
                    alias_map[tag] = sig_to_tag[sig]
                else:
                    sig_to_tag[sig] = tag
                    uniq_order.append(tag)

            if dry_run:
                for tag in uniq_order:
                    pt = parsed[tag]
                    body, fets, meta = build_flat_path_mixed(pt, "MIXED_LVT_SLVT", 0.50, 55.0, 6.0)
                    r0 = run_control_batch_mixed(body, fets, meta, [[0.0] * (2 + len(fets))])[0]
                    td0 = r0["td_ps"]
                    ratio = (td0 / pt["data_delay_sta_ps"]) if (td0 and pt["data_delay_sta_ps"]) else 0.0
                    print(
                        f"[DRY] {bkey:38s} | {tag:16s} | {pt['startpoint']}->{pt['endpoint']} | "
                        f"{pt['n_slvt_stages']:2d}SL/{pt['n_lvt_stages']:2d}L | STA_Tmin={pt['sta_t_min_ps']:7.2f}ps ({pt['sta_fmax_ghz']:.4f}G) "
                        f"STA_data={pt['data_delay_sta_ps']:7.2f}ps | SPICE_td0={td0}ps ({ratio:.2f}x) n_fets={len(fets)}",
                        flush=True,
                    )
                continue

            blk_rec = {
                "kind": tgt["kind"],
                "routed_v_sha256": tgt["routed_v_sha256"],
                "spec_min_ghz": tgt["spec_min_ghz"],
                "arch2_target_ghz": tgt.get("arch2_target_ghz"),
                "overall_equals_worst_lvt": ("max_050v_lvt_any" in alias_map and alias_map["max_050v_lvt_any"] == "max_050v_overall"),
                "paths": {},
            }

            for ui, tag in enumerate(uniq_order):
                pt = parsed[tag]
                sta_tt_ghz = pt["sta_fmax_ghz"]
                rec = runner.run_setup_corner(
                    pool, f"{bkey}_{tag}", pt, "MIXED_LVT_SLVT", 0.50, 55.0,
                    N_CRUDE, N_IS, tgt["seed"] + ui * 100000, run_local_avfs=False,
                )
                cs = rec["sync_crude"]
                im = rec["sync_mpfp_is"]
                t48 = im["target_4p8s"]
                ocv_3p0_ln = cs["ocv_lognorm"]["3.0s"]
                ocv_3p0_emp = cs["ocv_empirical_3p0s"]
                ocv_3p0 = max(ocv_3p0_ln, ocv_3p0_emp)
                ocv_4p8 = im["ocv_is_exact_4p8s"] or cs["ocv_lognorm"]["4.8s"]

                fmax_3p0_ln = round(sta_tt_ghz / ocv_3p0_ln, 4)
                fmax_3p0_emp = round(sta_tt_ghz / ocv_3p0_emp, 4)
                fmax_4p8 = round(sta_tt_ghz / ocv_4p8, 4)
                pass_3p0 = fmax_3p0_ln >= tgt["spec_min_ghz"]
                pass_4p8 = fmax_4p8 >= tgt["spec_min_ghz"]
                pass_arch2_4p8 = (fmax_4p8 >= tgt["arch2_target_ghz"]) if tgt.get("arch2_target_ghz") else None

                blk_rec["paths"][tag] = {
                    "startpoint": pt["startpoint"],
                    "endpoint": pt["endpoint"],
                    "sta_t_min_ps": pt["sta_t_min_ps"],
                    "sta_tt_fmax_ghz": sta_tt_ghz,
                    "data_delay_sta_ps": pt["data_delay_sta_ps"],
                    "spice_td0_ps": cs["td0_ps"],
                    "n_stages_total": pt["n_stages_total"],
                    "n_comb_stages": pt["n_comb_stages"],
                    "n_slvt_stages": pt["n_slvt_stages"],
                    "n_lvt_stages": pt["n_lvt_stages"],
                    "lvt_gates_on_path": pt["lvt_gates"],
                    "sigma_ln": cs["sigma_ln"],
                    "sigma_ln_ci95_half_pct": cs["sigma_ln_ci95_half_pct"],
                    "ocv_3p0s_lognorm": ocv_3p0_ln,
                    "ocv_3p0s_empirical": ocv_3p0_emp,
                    "fmax_3p0s_lognorm_ghz": fmax_3p0_ln,
                    "fmax_3p0s_empirical_ghz": fmax_3p0_emp,
                    "ocv_4p8s_sync_is": round(ocv_4p8, 4),
                    "ocv_4p8s_lognorm": cs["ocv_lognorm"]["4.8s"],
                    "fmax_4p8s_sync_ghz": fmax_4p8,
                    "is_4p8s_diagnostics": {
                        "beta_mpfp": im["beta_mpfp_form"],
                        "p_fail": t48["p_fail"],
                        "sigma_eff": t48["sigma_eff"],
                        "ess_fail": t48["ess_fail"],
                        "n_hits": t48["n_hits"],
                        "n_is": im["n_valid"],
                    },
                    "pass_3p0s_vs_0p342g": pass_3p0,
                    "pass_4p8s_vs_0p342g": pass_4p8,
                    "pass_4p8s_vs_arch2_0p4311g": pass_arch2_4p8,
                    "wall_s": round(rec["wall_sec"], 1),
                }
                print(
                    f"[DONE] {bkey:38s} | {tag:16s} | {pt['n_slvt_stages']:2d}SL/{pt['n_lvt_stages']:2d}L | "
                    f"TT={sta_tt_ghz:.4f}G | td0={cs['td0_ps']:.1f}ps sig={cs['sigma_ln']:.4f} | "
                    f"3.0s: OCV={ocv_3p0_ln:.3f}x(emp {ocv_3p0_emp:.3f}x) -> F3s={fmax_3p0_ln:.4f}G | "
                    f"4.8s IS: OCV={ocv_4p8:.3f}x (ESS={t48['ess_fail']:.0f} hits={t48['n_hits']}) -> F4.8s={fmax_4p8:.4f}G "
                    f"[{'PASS' if pass_4p8 else 'FAIL'} vs {tgt['spec_min_ghz']}G] ({rec['wall_sec']:.0f}s)",
                    flush=True,
                )

            for alias_tag, canon_tag in alias_map.items():
                blk_rec["paths"][alias_tag] = {"identical_to": canon_tag}

            # Conservative block summary across all evaluated paths
            eval_recs = [v for v in blk_rec["paths"].values() if "fmax_4p8s_sync_ghz" in v]
            blk_rec["summary"] = {
                "worst_sta_tt_ghz": min(r["sta_tt_fmax_ghz"] for r in eval_recs),
                "worst_fmax_3p0s_ghz": min(r["fmax_3p0s_lognorm_ghz"] for r in eval_recs),
                "worst_fmax_3p0s_emp_ghz": min(r["fmax_3p0s_empirical_ghz"] for r in eval_recs),
                "worst_fmax_4p8s_sync_ghz": min(r["fmax_4p8s_sync_ghz"] for r in eval_recs),
                "pass_3p0s_0p342g": all(r["pass_3p0s_vs_0p342g"] for r in eval_recs),
                "pass_4p8s_0p342g": all(r["pass_4p8s_vs_0p342g"] for r in eval_recs),
                "pass_4p8s_arch2_0p4311g": (min(r["fmax_4p8s_sync_ghz"] for r in eval_recs) >= tgt["arch2_target_ghz"]) if tgt.get("arch2_target_ghz") else None,
            }
            out_doc["blocks"][bkey] = blk_rec
            out_doc["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            out_doc["elapsed_sec"] = round(time.time() - t_all, 1)
            OUT_JSON.write_text(json.dumps(out_doc, indent=2) + "\n")

    if not dry_run:
        out_doc["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        out_doc["elapsed_sec"] = round(time.time() - t_all, 1)
        OUT_JSON.write_text(json.dumps(out_doc, indent=2) + "\n")
        print(f"ALL DONE -> {OUT_JSON} in {out_doc['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
