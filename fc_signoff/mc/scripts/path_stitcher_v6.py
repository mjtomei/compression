#!/usr/bin/env python3
"""Real-.SPEF + Post-Layout PEX + Exact-Stack ASAP7 FinFET SPICE Path Stitcher for v6-ECO Macros.
Supports all 17 v5 custom cells PLUS v6-ECO quad sequential cells & LVT PG header:
  TCFF_1F_QUAD_CUST, LAT_H_1F_QUAD_CUST, LAT_L_1F_QUAD_CUST, PG_HDR_16F_LVT_CUST,
  plus ASAP7 HB1/HB4 hold buffers, BUFx*f, CKINVDCx*, and fractional drive strengths (x1p5).
"""
import math
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path

PEX_PATHS = {
    "INV_1F_CUST":         Path("/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/INV_1F_CUST_pex.sp"),
    "INV_2F_CUST":         Path("/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/INV_2F_CUST_pex.sp"),
    "FA24_1F_CUST":        Path("/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/FA24_1F_CUST_pex.sp"),
    "FA24_2F_CUST":        Path("/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/FA24_2F_CUST_pex.sp"),
    "B4_PPGEN_16T_CUST":   Path("/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/B4_PPGEN_16T_CUST_pex.sp"),
    "TCFF_1F_DUAL_CUST":   Path("/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/TCFF_1F_DUAL_CUST_pex.sp"),
    "LAT_H_1F_DUAL_CUST":  Path("/home/matt/eda/unrolled_v3_2m_v5_gds/latch_cells/LAT_H_1F_DUAL_CUST_pex.sp"),
    "LAT_L_1F_DUAL_CUST":  Path("/home/matt/eda/unrolled_v3_2m_v5_gds/latch_cells/LAT_L_1F_DUAL_CUST_pex.sp"),
    "TCFF_1F_QUAD_CUST":   Path("/home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/cells/TCFF_1F_QUAD_CUST_pex.sp"),
    "LAT_H_1F_QUAD_CUST":  Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/LAT_H_1F_QUAD_CUST_pex.sp"),
    "LAT_L_1F_QUAD_CUST":  Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/LAT_L_1F_QUAD_CUST_pex.sp"),
    "MIRROR1F_COMP42_GDS": Path("/home/matt/eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_COMP42_GDS_pex.sp"),
    "MIRROR1F_POP7_3_GDS": Path("/home/matt/eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_POP7_3_GDS_pex.sp"),
    "MIRROR1F_POP15_4_GDS":Path("/home/matt/eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_POP15_4_GDS_pex.sp"),
    "CSA_ACC_1F_TCFF_GDS": Path("/home/matt/eda/unrolled_v3_2m_v5_gds/macros/CSA_ACC_1F_TCFF_GDS_pex.sp"),
    "LAGS_CELEM_1F_CUST":  Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/cells/LAGS_CELEM_1F_CUST_pex.sp"),
    "CCA_BIT_1F_CUST":     Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/cells/CCA_BIT_1F_CUST_pex.sp"),
    "CCA_BIT_RTZ_1F_CUST": Path("/home/matt/eda/hetero_pr/v5_lags_islands/gds_rtz/cells/CCA_BIT_RTZ_1F_CUST_pex.sp"),
    "SRAM8T_1F_BIT_CUST":  Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/cells/SRAM8T_1F_BIT_CUST_pex.sp"),
    "PG_HDR_16F_CUST":     Path("/home/matt/eda/hetero_pr/v5_lags_opt_final/gds_pg/cells/PG_HDR_16F_CUST_pex.sp"),
    "PG_HDR_16F_LVT_CUST": Path("/home/matt/eda/hetero_pr/v6_lags_eco_freeze/mc_eco/cells/PG_HDR_16F_LVT_CUST_pex.sp"),
}

PEX_CACHE = {k: p.read_text() for k, p in PEX_PATHS.items()}

VT_CAL = {
    "RVT":  {"vth_n": 0.2200, "vth_p": -0.2300, "kt1": -0.1067},
    "LVT":  {"vth_n": 0.1597, "vth_p": -0.1697, "kt1": -0.1067},
    "SLVT": {"vth_n": 0.0984, "vth_p": -0.1084, "kt1": -0.1067},
}

SEQ_CELLS = {
    "TCFF_1F_DUAL_CUST", "LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST",
    "TCFF_1F_QUAD_CUST", "LAT_H_1F_QUAD_CUST", "LAT_L_1F_QUAD_CUST",
}

def bsim_header(vt: str, temp_c: float, add_hdr_vt: str | None = None, proc_shift_mv: float = 0.0) -> str:
    c = VT_CAL[vt]
    vn = c["vth_n"] + proc_shift_mv * 1e-3
    vp = c["vth_p"] - proc_shift_mv * 1e-3
    s = f"""* BSIM4 {vt} @ {temp_c:.1f}C (proc_shift={proc_shift_mv:+.1f}mV)
.temp {temp_c:.1f}
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-12 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0={vn:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
.model pfet pmos (level=54 version=4.8.2 vth0={vp:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
"""
    if add_hdr_vt:
        r = VT_CAL[add_hdr_vt]
        s += f".model pfet_hdr pmos (level=54 version=4.8.2 vth0={r['vth_p'] - proc_shift_mv*1e-3:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={r['kt1']:.4f})\n"
    return s

def inject_pelgrom(sub_txt: str, rng: random.Random | None, dv_gn: float = 0.0, dv_gp: float = 0.0,
                   sigma_loc: float = 0.028, loc_bias_sigma: float = 0.0) -> str:
    if rng is None and dv_gn == 0.0 and dv_gp == 0.0 and loc_bias_sigma == 0.0:
        return sub_txt
    out = []
    for line in sub_txt.splitlines():
        ls = line.strip()
        if ls.startswith("M") and ("nfet" in ls or "pfet" in ls):
            mw = re.search(r"w=([0-9.]+)u", ls, re.I)
            w_um = float(mw.group(1)) if mw else 0.071
            n_fins = max(1.0, round(w_um / 0.071))
            sig = sigma_loc / math.sqrt(n_fins)
            z_loc = rng.gauss(0.0, 1.0) if rng is not None else 0.0
            if "pfet" in ls:
                dv = dv_gp + (z_loc - loc_bias_sigma) * sig
            else:
                dv = dv_gn + (z_loc + loc_bias_sigma) * sig
            dv = max(-0.22, min(0.22, dv))
            line = f"{line} delvto={dv:+.5f}"
        out.append(line)
    return "\n".join(out) + "\n"

def parse_asap7_stdcell(cell_name: str) -> dict:
    base = cell_name.split("_ASAP7")[0]
    m = re.match(r"^([A-Z0-9]+?)x(\d*p\d+|\d+)[fF]?$", base)
    if not m:
        return {"func": "INV", "fins": 3, "n_stack": 1, "p_stack": 1, "stages": 1, "inverting": True}
    func, drv = m.group(1), m.group(2)
    if "p" in drv:
        a, b = drv.split("p", 1)
        drv_val = float((a or "0") + "." + b)
    else:
        drv_val = float(drv)
    fins = max(1, int(round(drv_val * 3.0)))

    if func in ("INV", "CKINVDC"):
        return {"func": func, "fins": fins, "n_stack": 1, "p_stack": 1, "stages": 1, "inverting": True}
    if func == "BUF":
        return {"func": func, "fins": fins, "n_stack": 1, "p_stack": 1, "stages": 2, "inverting": False}
    if func == "HB1":
        # ASAP7 HB1xp67 hold buffer: 2-stage long-channel/low-drive buffer
        return {"func": func, "fins": max(1, fins), "n_stack": 2, "p_stack": 2, "stages": 2, "inverting": False}
    if func == "HB4":
        # ASAP7 HB4xp67 hold buffer: 4-stage delay buffer chain (~65ps at 0.70V RVT!)
        return {"func": func, "fins": max(1, fins), "n_stack": 2, "p_stack": 2, "stages": 4, "inverting": False}
    if func.startswith("NAND"):
        k = int(func[4:])
        return {"func": func, "fins": fins, "n_stack": k, "p_stack": 1, "stages": 1, "inverting": True}
    if func.startswith("NOR"):
        k = int(func[3:])
        return {"func": func, "fins": fins, "n_stack": 1, "p_stack": k, "stages": 1, "inverting": True}
    if func.startswith("AND"):
        k = int(func[3:])
        return {"func": func, "fins": fins, "n_stack": k, "p_stack": 1, "stages": 2, "inverting": False}
    if func.startswith("OR"):
        k = int(func[2:])
        return {"func": func, "fins": fins, "n_stack": 1, "p_stack": k, "stages": 2, "inverting": False}
    if func in ("XOR2", "XNOR2"):
        return {"func": func, "fins": fins, "n_stack": 2, "p_stack": 2, "stages": 2, "inverting": False}
    if func.startswith("AOI"):
        digits = [int(c) for c in func[3:] if c.isdigit()]
        return {"func": func, "fins": fins, "n_stack": max(digits), "p_stack": len(digits), "stages": 1, "inverting": True}
    if func.startswith("OAI"):
        digits = [int(c) for c in func[3:] if c.isdigit()]
        return {"func": func, "fins": fins, "n_stack": len(digits), "p_stack": max(digits), "stages": 1, "inverting": True}
    if func.startswith("AO") or func.startswith("OA"):
        digits = [int(c) for c in func[2:] if c.isdigit()]
        is_ao = func.startswith("AO")
        return {
            "func": func, "fins": fins,
            "n_stack": max(digits) if is_ao else len(digits),
            "p_stack": len(digits) if is_ao else max(digits),
            "stages": 2, "inverting": False,
        }
    if func.endswith("I"):
        return {"func": func, "fins": fins, "n_stack": 3, "p_stack": 3, "stages": 1, "inverting": True}
    return {"func": func, "fins": fins, "n_stack": 2, "p_stack": 2, "stages": 1, "inverting": True}

def make_stdcell_subckt(sub_name: str, info: dict, want_invert: bool) -> str:
    fins = info["fins"]
    w_um = fins * 0.071
    ns, ps, stg = info["n_stack"], info["p_stack"], info["stages"]
    lines = [f".subckt {sub_name} in out vdd vss"]
    if stg == 4:
        # HB4xp67: 4 cascaded stacked-inverter delay stages (non-inverting, ~65ps at 0.70V RVT!)
        w_hb = max(1, fins) * 0.071
        for k in range(4):
            ni = "in" if k == 0 else f"m{k-1}"
            no = "out" if k == 3 else f"m{k}"
            lines.append(f"Mn{k}a {no} {ni} nd{k} vss nfet l=0.021u w={w_hb:.4f}u")
            lines.append(f"Mn{k}b nd{k} vdd vss vss nfet l=0.021u w={w_hb:.4f}u")
            lines.append(f"Mp{k}a {no} {ni} pd{k} vdd pfet l=0.021u w={w_hb:.4f}u")
            lines.append(f"Mp{k}b pd{k} vss vdd vdd pfet l=0.021u w={w_hb:.4f}u")
            lines.append(f"Cm{k} {no} vss 0.35f")
    elif stg == 1 or (stg == 2 and want_invert):
        prev = "out"
        for k in range(ns):
            nxt = "vss" if k == ns - 1 else f"nd_{k}"
            gate = "in" if k == 0 else "vdd"
            lines.append(f"Mn{k} {prev} {gate} {nxt} vss nfet l=0.021u w={w_um:.4f}u")
            prev = nxt
        prev = "out"
        for k in range(ps):
            nxt = "vdd" if k == ps - 1 else f"pd_{k}"
            gate = "in" if k == 0 else "vss"
            lines.append(f"Mp{k} {prev} {gate} {nxt} vdd pfet l=0.021u w={w_um:.4f}u")
            prev = nxt
        lines.append(f"Cint out vss {0.06*fins + 0.04*(ns+ps):.4f}f")
    else:
        f1 = max(1, fins // 2)
        w1 = f1 * 0.071
        prev = "mid"
        for k in range(ns):
            nxt = "vss" if k == ns - 1 else f"nd_{k}"
            gate = "in" if k == 0 else "vdd"
            lines.append(f"Mn1_{k} {prev} {gate} {nxt} vss nfet l=0.021u w={w1:.4f}u")
            prev = nxt
        prev = "mid"
        for k in range(ps):
            nxt = "vdd" if k == ps - 1 else f"pd_{k}"
            gate = "in" if k == 0 else "vss"
            lines.append(f"Mp1_{k} {prev} {gate} {nxt} vdd pfet l=0.021u w={w1:.4f}u")
            prev = nxt
        lines.append(f"Cmid mid vss {0.08*f1 + 0.05*(ns+ps):.4f}f")
        lines.append(f"Mn2 out mid vss vss nfet l=0.021u w={w_um:.4f}u")
        lines.append(f"Mp2 out mid vdd vdd pfet l=0.021u w={w_um:.4f}u")
        lines.append(f"Cint out vss {0.07*fins + 0.05:.4f}f")
    lines.append(".ends\n")
    return "\n".join(lines)

def estimate_input_pin_cap_ff(cell: str) -> float:
    if cell in PEX_CACHE:
        return 0.35
    info = parse_asap7_stdcell(cell)
    return 0.14 * info["fins"]

def _inst_seq(cell: str, tag: str, clk_tie: str, d_node: str, q_node: str, sname: str) -> list[str]:
    if "QUAD" in cell:
        return [
            f"X{tag} {clk_tie} {d_node} lo lo lo {q_node} {tag}_q1 {tag}_q2 {tag}_q3 vdd vss {sname}",
            f"C{tag}_1 {tag}_q1 vss 0.5f\nC{tag}_2 {tag}_q2 vss 0.5f\nC{tag}_3 {tag}_q3 vss 0.5f",
        ]
    return [
        f"X{tag} {clk_tie} {d_node} lo {q_node} {tag}_q1 vdd vss {sname}",
        f"C{tag}_1 {tag}_q1 vss 0.5f",
    ]

def stitch_path_netlist(
    path_dict: dict,
    vt: str,
    vdd: float,
    temp_c: float,
    tper_ns: float,
    rng: random.Random | None = None,
    dv_gn: float = 0.0,
    dv_gp: float = 0.0,
    sigma_loc: float = 0.028,
    loc_bias_sigma: float = 0.0,
    proc_shift_mv: float = 0.0,
    vdd_droop_frac: float = 0.0,
    measure_both_edges: bool = True,
) -> tuple[str, dict]:
    v_eff = vdd * (1.0 - vdd_droop_frac)
    tr = max(0.010, 0.006 * tper_ns)
    dt = max(0.002, tper_ns / 200.0)
    vh = 0.5 * v_eff

    stages = [s for s in path_dict["stages"] if s["cell"] not in ("in", "out")]
    end_seq = None
    if stages and stages[-1]["cell"] in SEQ_CELLS and stages[-1]["in_pin"] == stages[-1]["out_pin"]:
        end_seq = stages.pop()

    start_seq = None
    if stages and stages[0]["cell"] in SEQ_CELLS and stages[0]["in_pin"] in ("CLK", "G", "GN"):
        start_seq = stages.pop(0)

    hdr = bsim_header(vt, temp_c, proc_shift_mv=proc_shift_mv)
    sub_defs = [
        ".subckt wire_pi a b vss rval=100 cval=1f\nC1 a vss 'cval/2'\nRw a b 'rval'\nC2 b vss 'cval/2'\n.ends\n"
    ]
    inst_lines = []
    cur_pol = 1

    is_tcff_start = (start_seq is not None and "TCFF" in start_seq["cell"])
    if is_tcff_start:
        # Pulse 1 at 0.04*tper clocks D=0 -> Q=0; then D goes HI at 0.14*tper; Pulse 2 at 0.25*tper launches Q: 0->VDD!
        t_init = 0.04 * tper_ns
        t_ifall = 0.10 * tper_ns
        t1 = 0.25 * tper_ns
        t2 = 0.70 * tper_ns
        inst_lines.append(f"Vin n_src 0 PWL(0 0 {t_init:.4f}n 0 {t_init+tr:.4f}n {v_eff:.4f} {t_ifall:.4f}n {v_eff:.4f} {t_ifall+tr:.4f}n 0 {t1:.4f}n 0 {t1+tr:.4f}n {v_eff:.4f})")
        measure_both_edges = False
    else:
        t1 = 0.08 * tper_ns
        t2 = 0.54 * tper_ns
        if measure_both_edges:
            inst_lines.append(f"Vin n_src 0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {v_eff:.4f} {t2:.4f}n {v_eff:.4f} {t2+tr:.4f}n 0)")
        else:
            inst_lines.append(f"Vin n_src 0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {v_eff:.4f})")

    drv_sub = """.subckt drv_buf a y vdd vss
Mp1 b a vdd vdd pfet l=0.021u w=0.426u
Mn1 b a vss vss nfet l=0.021u w=0.426u
Mp2 y b vdd vdd pfet l=0.021u w=0.852u
Mn2 y b vss vss nfet l=0.021u w=0.852u
.ends
"""
    sub_defs.append(inject_pelgrom(drv_sub, rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
    inst_lines.append("Xindrv n_src n_0 vdd vss drv_buf")

    first_in_net = (path_dict["stages"][0].get("out_net") if path_dict["stages"] and path_dict["stages"][0]["cell"] == "in" else None)
    cur_node = "n_0"
    if first_in_net:
        fo = max(1, first_in_net.get("fanout", 1))
        c_tot = max(0.2, first_in_net.get("cap_ff", 1.0))
        r_tot = first_in_net.get("spef_r_total_ohm", 100.0)
        r_eff = max(5.0, min(r_tot, r_tot / (fo ** 0.65)))
        c_ext = max(0.1, c_tot - (estimate_input_pin_cap_ff(stages[0]["cell"]) if stages else 0.3))
        inst_lines.append(f"Xw_in {cur_node} n_0w vss wire_pi rval={r_eff:.1f} cval={c_ext:.3f}f")
        cur_node = "n_0w"

    if start_seq is not None:
        sc = start_seq["cell"]
        raw = PEX_CACHE[sc]
        orig_name = re.search(r"^\.subckt\s+(\S+)", raw, re.M).group(1)
        sname = f"sseq_{orig_name}"
        sub_defs.append(inject_pelgrom(raw.replace(orig_name, sname), rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
        if "TCFF" in sc:
            # Edge-triggered FF launch: pre-clear at 0.02*tper with D=0, then launch CLK rising at t1 with D=hi!
            # Measure single rising edge CLK->Q->end cleanly (use n_0 as CLK and pulse D=hi before t1!)
            inst_lines.append(f"Vd_sseq sseq_d0 0 PWL(0 0 {0.14*tper_ns:.4f}n 0 {0.15*tper_ns:.4f}n {v_eff:.4f})")
            inst_lines.extend(_inst_seq(sc, "sseq", cur_node, "sseq_d0", "n_sq0", sname))
        else:
            clk_tie = "lo" if "LAT_L" in sc else "hi"
            inst_lines.extend(_inst_seq(sc, "sseq", clk_tie, cur_node, "n_sq0", sname))
        on = start_seq.get("out_net") or {}
        fo = max(1, on.get("fanout", 1))
        c_tot = max(0.2, on.get("cap_ff", 0.6))
        r_tot = on.get("spef_r_total_ohm", 80.0)
        r_eff = max(5.0, min(r_tot, r_tot / (fo ** 0.65)))
        c_ext = max(0.05, c_tot - (estimate_input_pin_cap_ff(stages[0]["cell"]) if stages else 0.3))
        inst_lines.append(f"Xw_sq n_sq0 n_sqw vss wire_pi rval={r_eff:.1f} cval={c_ext:.3f}f")
        cur_node = "n_sqw"

    for idx, st in enumerate(stages):
        cell = st["cell"]
        want_inv = (st["in_dir"] != st["out_dir"])
        out_node = f"st_{idx}_y"

        if cell in PEX_CACHE:
            raw = PEX_CACHE[cell]
            orig_name = re.search(r"^\.subckt\s+(\S+)", raw, re.M).group(1)
            sname = f"u{idx}_{orig_name}"
            sub_defs.append(inject_pelgrom(raw.replace(orig_name, sname), rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))

            if cell == "MIRROR1F_POP15_4_GDS":
                op = st["out_pin"].upper()
                n_hi = 7 if op == "B3" else (3 if op == "B2" else (1 if op == "B1" else 0))
                ties = ["hi"] * n_hi + ["lo"] * (14 - n_hi)
                b_idx = {"B0": 0, "B1": 1, "B2": 2, "B3": 3}.get(op, 3)
                o_nodes = [out_node if j == b_idx else f"st_{idx}_u{j}" for j in range(4)]
                inst_lines.append(f"Xst_{idx} {cur_node} {' '.join(ties)} {' '.join(o_nodes)} vdd vss {sname}")
                for j in range(4):
                    if j != b_idx:
                        inst_lines.append(f"Cu_{idx}_{j} {o_nodes[j]} vss 1.2f")
            elif cell == "MIRROR1F_POP7_3_GDS":
                op = st["out_pin"].upper()
                n_hi = 3 if op == "C2" else (1 if op == "C1" else 0)
                ties = ["hi"] * n_hi + ["lo"] * (6 - n_hi)
                b_idx = {"C0": 0, "C1": 1, "C2": 2}.get(op, 2)
                o_nodes = [out_node if j == b_idx else f"st_{idx}_u{j}" for j in range(3)]
                inst_lines.append(f"Xst_{idx} {cur_node} {' '.join(ties)} {' '.join(o_nodes)} vdd vss {sname}")
                for j in range(3):
                    if j != b_idx:
                        inst_lines.append(f"Cu_{idx}_{j} {o_nodes[j]} vss 1.0f")
            elif cell == "MIRROR1F_COMP42_GDS":
                op = st["out_pin"].upper()
                if op == "S":
                    inst_lines.append(f"Xst_{idx} lo lo lo lo {cur_node} {out_node} st_{idx}_uc st_{idx}_uco vdd vss {sname}")
                    inst_lines.append(f"Cu_{idx}_c st_{idx}_uc vss 1.0f\nCu_{idx}_co st_{idx}_uco vss 1.0f")
                elif op == "C":
                    inst_lines.append(f"Xst_{idx} lo lo lo {cur_node} hi st_{idx}_us {out_node} st_{idx}_uco vdd vss {sname}")
                    inst_lines.append(f"Cu_{idx}_s st_{idx}_us vss 1.0f\nCu_{idx}_co st_{idx}_uco vss 1.0f")
                else:
                    inst_lines.append(f"Xst_{idx} {cur_node} hi lo lo lo st_{idx}_us st_{idx}_uc {out_node} vdd vss {sname}")
                    inst_lines.append(f"Cu_{idx}_s st_{idx}_us vss 1.0f\nCu_{idx}_c st_{idx}_uc vss 1.0f")
            elif cell in ("FA24_1F_CUST", "FA24_2F_CUST"):
                op = st["out_pin"].upper()
                if op == "SN":
                    # A=hi, B=lo -> SN follows CI (non-inverting)
                    inst_lines.append(f"Xst_{idx} hi lo {cur_node} {out_node} st_{idx}_uc vdd vss {sname}")
                    inst_lines.append(f"Cu_{idx}_c st_{idx}_uc vss 1.0f")
                else:
                    inst_lines.append(f"Xst_{idx} hi lo {cur_node} st_{idx}_us {out_node} vdd vss {sname}")
                    inst_lines.append(f"Cu_{idx}_s st_{idx}_us vss 1.0f")
                    cur_pol = -cur_pol
            elif cell in ("INV_1F_CUST", "INV_2F_CUST"):
                inst_lines.append(f"Xst_{idx} {cur_node} {out_node} vdd vss {sname}")
                cur_pol = -cur_pol
            elif cell == "LAGS_CELEM_1F_CUST":
                inst_lines.append(f"Xst_{idx} {cur_node} {cur_node} {out_node} vdd vss {sname}")
            elif cell == "CCA_BIT_RTZ_1F_CUST":
                inv_cib = f"cib_inv_{idx}"
                sub_defs.append(inject_pelgrom(
                    f".subckt {inv_cib} a y vdd vss\nMp y a vdd vdd pfet l=0.021u w=0.071u\nMn y a vss vss nfet l=0.021u w=0.071u\n.ends\n",
                    rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma
                ))
                inst_lines.append(f"Xcib_{idx} {cur_node} st_{idx}_cib vdd vss {inv_cib}")
                op = st["out_pin"].upper()
                if op == "DONE":
                    if cur_pol == 1:
                        inst_lines.append(f"Xst_{idx} st_{idx}_cib hi hi hi lo st_{idx}_co st_{idx}_cob {out_node} vdd vss {sname}")
                    else:
                        inst_lines.append(f"Xst_{idx} {cur_node} hi hi hi lo st_{idx}_co st_{idx}_cob {out_node} vdd vss {sname}")
                        cur_pol = -cur_pol
                    inst_lines.append(f"Cu_{idx}_co st_{idx}_co vss 0.6f\nCu_{idx}_cob st_{idx}_cob vss 0.6f")
                else:
                    inst_lines.append(f"Xst_{idx} lo hi lo {cur_node} st_{idx}_cib {out_node} st_{idx}_cob st_{idx}_dn vdd vss {sname}")
                    inst_lines.append(f"Cu_{idx}_cob st_{idx}_cob vss 0.6f\nCu_{idx}_dn st_{idx}_dn vss 0.6f")
            elif cell in SEQ_CELLS:
                clk_tie = "lo" if "LAT_L" in cell else "hi"
                inst_lines.extend(_inst_seq(cell, f"st_{idx}", clk_tie, cur_node, out_node, sname))
            elif cell == "B4_PPGEN_16T_CUST":
                # B4_PPGEN: net_xi net_xm1 net_one net_two net_neg net_negb net_pp
                # With xm1=lo, one=hi, two=lo, neg=lo, negb=hi -> pp follows xi (non-inv)!
                inst_lines.append(f"Xst_{idx} {cur_node} lo hi lo lo hi {out_node} vdd vss {sname}")
            else:
                inst_lines.append(f"Xst_{idx} {cur_node} {out_node} vdd vss {sname}")
        else:
            info = parse_asap7_stdcell(cell)
            sname = f"sc_{idx}_{info['func'].lower()}"
            sub_txt = make_stdcell_subckt(sname, info, want_invert=want_inv)
            sub_defs.append(inject_pelgrom(sub_txt, rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
            inst_lines.append(f"Xst_{idx} {cur_node} {out_node} vdd vss {sname}")
            if info["stages"] == 1 or (info["stages"] == 2 and want_inv):
                cur_pol = -cur_pol

        on = st.get("out_net")
        if on:
            fo = max(1, on.get("fanout", 1))
            c_tot = max(0.15, on.get("cap_ff", 0.5))
            r_tot = on.get("spef_r_total_ohm", 50.0)
            r_eff = max(5.0, min(r_tot, r_tot / (fo ** 0.65)))
            nxt_cell = stages[idx + 1]["cell"] if idx + 1 < len(stages) else (end_seq["cell"] if end_seq else "INVx1_ASAP7_75t_R")
            c_ext = max(0.05, c_tot - estimate_input_pin_cap_ff(nxt_cell))
            w_node = f"st_{idx}_w"
            inst_lines.append(f"Xw_{idx} {out_node} {w_node} vss wire_pi rval={r_eff:.1f} cval={c_ext:.3f}f")
            cur_node = w_node
        else:
            cur_node = out_node

    meas_node = cur_node
    has_q = False
    if end_seq is not None:
        ec = end_seq["cell"]
        raw = PEX_CACHE[ec]
        orig_name = re.search(r"^\.subckt\s+(\S+)", raw, re.M).group(1)
        sname = f"eseq_{orig_name}"
        sub_defs.append(inject_pelgrom(raw.replace(orig_name, sname), rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
        clk_tie = "lo" if "LAT_L" in ec else "hi"
        inst_lines.extend(_inst_seq(ec, "eseq", clk_tie, cur_node, "q_end", sname))
        inst_lines.append("Cqend q_end vss 1.2f")
        has_q = ("LAT_" in ec)
    else:
        inst_lines.append(f"Cout {cur_node} vss 1.5f")

    if start_seq is not None and "TCFF" in start_seq["cell"]:
        measure_both_edges = False
    edge1 = "rise" if cur_pol == 1 else "fall"
    edge2 = "fall" if cur_pol == 1 else "rise"
    t_end = (0.98 if measure_both_edges else 0.96) * tper_ns
    t_chk1 = (0.50 if measure_both_edges else 0.92) * tper_ns
    t_chk2 = 0.95 * tper_ns

    meas = [
        f".measure tran td_e1 trig v(n_0) val={vh:.4f} rise=1 td={(0.20 if is_tcff_start else 0.05)*tper_ns:.4f}n targ v({meas_node}) val={vh:.4f} {edge1}=1 td={(0.20 if is_tcff_start else 0.05)*tper_ns:.4f}n",
        f".measure tran v_e1 find v({meas_node}) at={t_chk1:.4f}n",
    ]
    if has_q:
        meas.append(f".measure tran v_q1 find v(q_end) at={t_chk1:.4f}n")
    if measure_both_edges:
        meas.append(f".measure tran td_e2 trig v(n_0) val={vh:.4f} fall=1 td={0.51*tper_ns:.4f}n targ v({meas_node}) val={vh:.4f} {edge2}=1 td={0.51*tper_ns:.4f}n")
        meas.append(f".measure tran v_e2 find v({meas_node}) at={t_chk2:.4f}n")
        if has_q:
            meas.append(f".measure tran v_q2 find v(q_end) at={t_chk2:.4f}n")

    net = (
        hdr + "\n".join(sub_defs)
        + f"\nVdd vdd 0 {v_eff:.4f}\nVss vss 0 0\nVhi hi 0 {v_eff:.4f}\nVlo lo 0 0\n"
        + "\n".join(inst_lines)
        + f"\n.tran {dt:.4f}n {t_end:.4f}n\n"
        + "\n".join(meas) + "\n.end\n"
    )
    return net, {"cur_pol": cur_pol, "has_q": has_q, "v_eff": v_eff}

def run_ngspice(net: str, timeout_s: int = 90) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as tf:
        tf.write(net)
        sp_path = Path(tf.name)
    try:
        p = subprocess.run(["ngspice", "-b", str(sp_path)], capture_output=True, text=True, timeout=timeout_s)
        return {
            m.group(1): float(m.group(2))
            for m in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", p.stdout, re.M)
        }
    finally:
        sp_path.unlink(missing_ok=True)

if __name__ == "__main__":
    import json
    data = json.loads(Path("/home/matt/eda/fc_signoff/mc/v6_eco/spice/block_spef_paths_v6_eco.json").read_text())
    print("=== v6-ECO NOMINAL VALIDATION (RVT 0.70V 25C, ALL 9 BLOCKS) ===")
    tot_ok = 0; tot_n = 0
    for nm, binfo in data.items():
        for key in ("max_internal", "max_lags_ctrl", "min_internal", "min_to_reg"):
            pl = binfo.get(key, [])
            if not pl:
                continue
            p0 = pl[0]
            sta_comb = sum(s["cell_delay_ps"] + s["wire_delay_ps"] for s in p0["stages"])
            tper_ns = max(5.0, sta_comb * 5.0 / 1000.0)
            t0 = time.perf_counter()
            net, meta = stitch_path_netlist(p0, "RVT", 0.70, 25.0, tper_ns, measure_both_edges=True)
            m = run_ngspice(net)
            dt_s = time.perf_counter() - t0
            td1 = m.get("td_e1", -1) * 1e12; td2 = m.get("td_e2", -1) * 1e12
            v1 = m.get("v_e1", -1); v2 = m.get("v_e2", -1)
            ok1 = (td1 > 0) and ((v1 > 0.85*0.70) if meta["cur_pol"] == 1 else (v1 < 0.15*0.70))
            ok2 = (td2 > 0) and ((v2 < 0.15*0.70) if meta["cur_pol"] == 1 else (v2 > 0.85*0.70))
            ok = ok1 and ok2
            tot_n += 1; tot_ok += int(ok)
            print(f"  {nm:32s} {key:14s} | STA={sta_comb:6.1f}ps | SPICE(e1={td1:6.1f}, e2={td2:6.1f})ps | ok={ok} | {dt_s:.2f}s", flush=True)
    print(f"TOTAL v6-ECO VALIDATED: {tot_ok}/{tot_n}")
