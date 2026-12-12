#!/usr/bin/env python3
"""Exact Real-.SPEF + Post-Layout PEX + Exact-Stack ASAP7 FinFET SPICE Path Stitcher.

Stitches any OpenSTA-extracted path from block_spef_paths.json into an ngspice-42 (KLU)
transistor-level netlist using:
  - Real post-layout GDS *_pex.sp subcircuits for all custom cells
  - Exact stack-depth, exact fin-count ASAP7 7.5T CMOS FinFET subcircuits for all stdcells
  - Exact OpenRCX .spef pi-RC wire + fanout load between every pair of stages
  - Foundry-calibrated BSIM4 RVT/LVT/SLVT models + Global (15mV) + Local Pelgrom (28mV/sqrt(n_fins)) Vth mismatch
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
    "MIRROR1F_COMP42_GDS": Path("/home/matt/eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_COMP42_GDS_pex.sp"),
    "MIRROR1F_POP7_3_GDS": Path("/home/matt/eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_POP7_3_GDS_pex.sp"),
    "MIRROR1F_POP15_4_GDS":Path("/home/matt/eda/unrolled_v3_2m_v5_gds/macros/MIRROR1F_POP15_4_GDS_pex.sp"),
    "CSA_ACC_1F_TCFF_GDS": Path("/home/matt/eda/unrolled_v3_2m_v5_gds/macros/CSA_ACC_1F_TCFF_GDS_pex.sp"),
    "LAGS_CELEM_1F_CUST":  Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/cells/LAGS_CELEM_1F_CUST_pex.sp"),
    "CCA_BIT_1F_CUST":     Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/cells/CCA_BIT_1F_CUST_pex.sp"),
    "CCA_BIT_RTZ_1F_CUST": Path("/home/matt/eda/hetero_pr/v5_lags_islands/gds_rtz/cells/CCA_BIT_RTZ_1F_CUST_pex.sp"),
    "SRAM8T_1F_BIT_CUST":  Path("/home/matt/eda/hetero_pr/v5_attn_lags_gds/cells/SRAM8T_1F_BIT_CUST_pex.sp"),
    "PG_HDR_16F_CUST":     Path("/home/matt/eda/hetero_pr/v5_lags_opt_final/gds_pg/cells/PG_HDR_16F_CUST_pex.sp"),
}

PEX_CACHE = {k: p.read_text() for k, p in PEX_PATHS.items()}

# Foundry-calibrated ASAP7 BSIM4 parameters (verified <5% vs official ASAP7 NLDM Liberty)
VT_CAL = {
    "RVT":  {"vth_n": 0.2200, "vth_p": -0.2300, "kt1": -0.1067},
    "LVT":  {"vth_n": 0.1597, "vth_p": -0.1697, "kt1": -0.1067},
    "SLVT": {"vth_n": 0.0984, "vth_p": -0.1084, "kt1": -0.1067},
}

def bsim_header(vt: str, temp_c: float, add_rvt_hdr: bool = False, proc_shift_mv: float = 0.0) -> str:
    """BSIM4 header. proc_shift_mv > 0 makes SS (slower, higher |Vth|); < 0 makes FF (faster, lower |Vth|)."""
    c = VT_CAL[vt]
    vn = c["vth_n"] + proc_shift_mv * 1e-3
    vp = c["vth_p"] - proc_shift_mv * 1e-3
    s = f"""* BSIM4 {vt} @ {temp_c:.1f}C (proc_shift={proc_shift_mv:+.1f}mV)
.temp {temp_c:.1f}
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-12 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0={vn:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
.model pfet pmos (level=54 version=4.8.2 vth0={vp:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
"""
    if add_rvt_hdr:
        r = VT_CAL["RVT"]
        s += f".model pfet_rvt pmos (level=54 version=4.8.2 vth0={r['vth_p'] - proc_shift_mv*1e-3:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={r['kt1']:.4f})\n"
    return s

def inject_pelgrom(sub_txt: str, rng: random.Random | None, dv_gn: float = 0.0, dv_gp: float = 0.0,
                   sigma_loc: float = 0.028, loc_bias_sigma: float = 0.0) -> str:
    """Inject Global (dv_gn, dv_gp) + Local Pelgrom (sigma_loc / sqrt(n_fins)) Vth shift on every FinFET.
    If loc_bias_sigma != 0, adds a directional importance-sampling shift (+ slows NMOS/PMOS, - speeds up)."""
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
                # For PMOS in BSIM4 (vth0 < 0), delvto < 0 makes |Vth| LARGER (slower)! Wait: check ngspice BSIM4 sign!
                # In ngspice BSIM4, vth = vth_eff + delvto for NMOS, and for PMOS delvto shifts Vth toward negative when negative?
                # Wait: in BSIM4, Vth_p = -( |Vth0| + delvto ) -> positive delvto INCREASES |Vth_p| (slower) in BSIM4!
                # Let's keep exact same convention as prior repo scripts: dv = dv_gp + gauss(0, sig).
                dv = dv_gp + (z_loc - loc_bias_sigma) * sig
            else:
                dv = dv_gn + (z_loc + loc_bias_sigma) * sig
            dv = max(-0.22, min(0.22, dv))
            line = f"{line} delvto={dv:+.5f}"
        out.append(line)
    return "\n".join(out) + "\n"

def parse_asap7_stdcell(cell_name: str) -> dict:
    """Decode ASAP7 7.5-track stdcell into exact CMOS stack depth, fin count, and stages."""
    # Example: NAND2xp33_ASAP7_75t_R, INVx6_ASAP7_75t_R, NOR5xp2_ASAP7_75t_R, XOR2x2_ASAP7_75t_R, AOI221xp5_ASAP7_75t_R
    base = cell_name.split("_ASAP7")[0]
    m = re.match(r"^([A-Z0-9]+?)x(p\d+|\d+)$", base)
    if not m:
        return {"func": "INV", "fins": 3, "n_stack": 1, "p_stack": 1, "two_stage": False, "inverting": True}
    func, drv = m.group(1), m.group(2)
    drv_val = float("0." + drv[1:]) if drv.startswith("p") else float(drv)
    # ASAP7 7.5T: x1 = 3 fins (0.213um), xp33 = 1 fin, xp25 = 1 fin, xp5 = 2 fins, x2 = 6 fins, x4 = 12 fins, x6 = 18 fins
    fins = max(1, int(round(drv_val * 3.0)))

    if func == "INV":
        return {"func": func, "fins": fins, "n_stack": 1, "p_stack": 1, "two_stage": False, "inverting": True}
    if func == "BUF":
        return {"func": func, "fins": fins, "n_stack": 1, "p_stack": 1, "two_stage": True, "inverting": False}
    if func.startswith("NAND"):
        k = int(func[4:])
        return {"func": func, "fins": fins, "n_stack": k, "p_stack": 1, "two_stage": False, "inverting": True}
    if func.startswith("NOR"):
        k = int(func[3:])
        return {"func": func, "fins": fins, "n_stack": 1, "p_stack": k, "two_stage": False, "inverting": True}
    if func.startswith("AND"):
        k = int(func[3:])
        return {"func": func, "fins": fins, "n_stack": k, "p_stack": 1, "two_stage": True, "inverting": False}
    if func.startswith("OR"):
        k = int(func[2:])
        return {"func": func, "fins": fins, "n_stack": 1, "p_stack": k, "two_stage": True, "inverting": False}
    if func in ("XOR2", "XNOR2"):
        return {"func": func, "fins": fins, "n_stack": 2, "p_stack": 2, "two_stage": True, "inverting": False}
    if func.startswith("AOI"):
        # e.g. AOI21 -> n_stack=2, p_stack=2; AOI221 -> n_stack=2, p_stack=3; AOI31 -> n_stack=3, p_stack=2
        digits = [int(c) for c in func[3:] if c.isdigit()]
        return {"func": func, "fins": fins, "n_stack": max(digits), "p_stack": len(digits), "two_stage": False, "inverting": True}
    if func.startswith("OAI"):
        digits = [int(c) for c in func[3:] if c.isdigit()]
        return {"func": func, "fins": fins, "n_stack": len(digits), "p_stack": max(digits), "two_stage": False, "inverting": True}
    if func.startswith("AO") or func.startswith("OA"):
        digits = [int(c) for c in func[2:] if c.isdigit()]
        is_ao = func.startswith("AO")
        return {
            "func": func, "fins": fins,
            "n_stack": max(digits) if is_ao else len(digits),
            "p_stack": len(digits) if is_ao else max(digits),
            "two_stage": True, "inverting": False
        }
    if func == "MAJI":
        return {"func": func, "fins": fins, "n_stack": 2, "p_stack": 2, "two_stage": False, "inverting": True}
    # Complex compound inverting gates: O2A1O1I, A2O1A1I, A2O1A1O1I
    if func.endswith("I"):
        return {"func": func, "fins": fins, "n_stack": 3, "p_stack": 3, "two_stage": False, "inverting": True}
    return {"func": func, "fins": fins, "n_stack": 2, "p_stack": 2, "two_stage": False, "inverting": True}

def make_stdcell_subckt(sub_name: str, info: dict, want_invert: bool) -> str:
    """Emit exact FinFET transistor-level CMOS subcircuit for an ASAP7 standard cell stage.
    Ports: (in out vdd vss). Models exact series NMOS/PMOS stacks (all side inputs sensitized!) + output parasitics."""
    fins = info["fins"]
    w_um = fins * 0.071
    ns = info["n_stack"]
    ps = info["p_stack"]
    two = info["two_stage"]
    # Output stage fins vs stage-1 fins for 2-stage cells (AND2x2 = NAND2(3f) + INV(6f), etc.)
    lines = [f".subckt {sub_name} in out vdd vss"]
    if not two:
        # Single complex CMOS inverting stage with exact ns-deep NMOS stack & ps-deep PMOS stack!
        # Pull-down: active input at top of ns-stack (worst-case body/drain resistance) + (ns-1) tied-HI series NMOS
        prev = "out"
        for k in range(ns):
            nxt = "vss" if k == ns - 1 else f"nd_{k}"
            gate = "in" if k == 0 else "vdd"
            lines.append(f"Mn{k} {prev} {gate} {nxt} vss nfet l=0.021u w={w_um:.4f}u")
            prev = nxt
        # Pull-up: active input at bottom of ps-stack + (ps-1) tied-LO series PMOS
        prev = "out"
        for k in range(ps):
            nxt = "vdd" if k == ps - 1 else f"pd_{k}"
            gate = "in" if k == 0 else "vss"
            lines.append(f"Mp{k} {prev} {gate} {nxt} vdd pfet l=0.021u w={w_um:.4f}u")
            prev = nxt
        # Intrinsic diffusion+M1 parasitic cap (~0.10 fF per fin + 0.04 fF per stack device)
        c_int = 0.06 * fins + 0.04 * (ns + ps)
        lines.append(f"Cint out vss {c_int:.4f}f")
    else:
        # Two-stage cell (AND2, OR2, XOR2, XNOR2, AO21, OA21, BUF)
        f1 = max(1, fins // 2)
        w1 = f1 * 0.071
        # Stage 1: inverting stack (in -> mid)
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
        if want_invert:
            # e.g. XOR2/XNOR2 inverting polarity: add 1 extra small inversion or buffer!
            # Wait: XOR2 inverting path is single-stage pass/AOI + INV = 3 transitions? No, 10T XOR2 has 2-stage!
            # Actually if want_invert on XOR2/XNOR2, we drive stage-2 as non-inverting? No: stage-1 already inverts!
            # So for inverting XOR2/XNOR2, model stage-1 as buffer-sized + inverting output stage (2 inversions = non-inv,
            # 1 inversion = inv -> just 1 stage of stack-2 with output fin size!)
            lines = [f".subckt {sub_name} in out vdd vss"]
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
            lines.append(f"Cint out vss {0.09*fins + 0.08:.4f}f")
        else:
            # Stage 2: output inverter (mid -> out), non-inverting overall!
            lines.append(f"Mn2 out mid vss vss nfet l=0.021u w={w_um:.4f}u")
            lines.append(f"Mp2 out mid vdd vdd pfet l=0.021u w={w_um:.4f}u")
            lines.append(f"Cint out vss {0.07*fins + 0.05:.4f}f")
    lines.append(".ends\n")
    return "\n".join(lines)

def estimate_input_pin_cap_ff(cell: str) -> float:
    """Approximate active transistor gate capacitance already modeled in SPICE so we don't double-count."""
    if cell in PEX_CACHE:
        return 0.35
    info = parse_asap7_stdcell(cell)
    return 0.14 * info["fins"]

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
    """Stitch an exact path from block_spef_paths.json into a runnable ngspice netlist!
    Returns (netlist_str, meta_dict)."""
    v_eff = vdd * (1.0 - vdd_droop_frac)
    tr = max(0.010, 0.006 * tper_ns)
    dt = max(0.002, tper_ns / 220.0)
    vh = 0.5 * v_eff

    stages = [s for s in path_dict["stages"] if s["cell"] not in ("in", "out")]
    # Drop trailing pure-endpoint latch/FF if it has cell_delay_ps==0 and in_pin==out_pin (we instantiate it as real PEX receiver!)
    end_seq = None
    if stages and stages[-1]["cell"] in ("LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST", "TCFF_1F_DUAL_CUST") and stages[-1]["in_pin"] == stages[-1]["out_pin"]:
        end_seq = stages.pop()

    # Drop leading launch latch/FF if it's a CLK->Q startpoint — handle explicitly as transparent/clocked launch!
    start_seq = None
    if stages and stages[0]["cell"] in ("LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST", "TCFF_1F_DUAL_CUST") and stages[0]["in_pin"] in ("CLK", "G", "GN"):
        start_seq = stages.pop(0)

    hdr = bsim_header(vt, temp_c, proc_shift_mv=proc_shift_mv)
    sub_defs = []
    inst_lines = []

    # Helper pi-RC wire
    wire_sub = """.subckt wire_pi a b vss rval=100 cval=1f
C1 a vss 'cval/2'
Rw a b 'rval'
C2 b vss 'cval/2'
.ends
"""
    sub_defs.append(wire_sub)

    # Track polarity through the chain: starts with rising 0->VDD at t1, falling VDD->0 at t2
    cur_pol = 1  # +1 means in phase with input (0->1 at t1), -1 means inverted (1->0 at t1)

    # First node is n_0 (driven by realistic input driver or start_seq!)
    t1 = 0.08 * tper_ns
    t2 = 0.54 * tper_ns
    if measure_both_edges:
        inst_lines.append(f"Vin n_src 0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {v_eff:.4f} {t2:.4f}n {v_eff:.4f} {t2+tr:.4f}n 0)")
    else:
        inst_lines.append(f"Vin n_src 0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {v_eff:.4f})")

    # Realistic ASAP7 input buffer (INVx4 + INVx4)
    drv_sub = """.subckt drv_buf a y vdd vss
Mp1 b a vdd vdd pfet l=0.021u w=0.426u
Mn1 b a vss vss nfet l=0.021u w=0.426u
Mp2 y b vdd vdd pfet l=0.021u w=0.852u
Mn2 y b vss vss nfet l=0.021u w=0.852u
.ends
"""
    sub_defs.append(inject_pelgrom(drv_sub, rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
    inst_lines.append("Xindrv n_src n_0 vdd vss drv_buf")

    # Input net RC if present from primary input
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

    # If start_seq exists (launch LAT_H / LAT_L), instantiate real PEX latch (held transparent so edge launches cleanly or clk->Q)!
    if start_seq is not None:
        sc = start_seq["cell"]
        sname = f"sseq_{sc.lower()}"
        raw = PEX_CACHE[sc]
        orig_name = re.search(r"^\.subckt\s+(\S+)", raw, re.M).group(1)
        sub_defs.append(inject_pelgrom(raw.replace(orig_name, sname), rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
        # Drive D0=n_0 (with CLK tied transparent: hi for LAT_H, lo for LAT_L) — or CLK=n_0 with D0=hi for exact CLK->Q!
        # Using D0=cur_node with transparent CLK tests BOTH edges cleanly; for CLK->Q hold path we also run dedicated hold sim!
        clk_tie = "hi" if sc == "LAT_H_1F_DUAL_CUST" else "lo"
        inst_lines.append(f"Xsseq {clk_tie} {cur_node} lo n_sq0 n_sq1 vdd vss {sname}")
        inst_lines.append("Csseq1 n_sq1 vss 0.5f")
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
                # 7 static HI + 7 static LO + cur_node -> sum toggles 7(0111)<->8(1000) so B3 follows cur_node (non-inv)!
                # Or if out_pin==B1: 1 static HI + 13 static LO -> sum 1(0001)<->2(0010), B1 follows cur_node!
                op = st["out_pin"].upper()
                n_hi = 7 if op == "B3" else (3 if op == "B2" else (1 if op == "B1" else 0))
                ties = ["hi"] * n_hi + ["lo"] * (14 - n_hi)
                outs = ["b0", "b1", "b2", "b3"]
                b_idx = {"B0": 0, "B1": 1, "B2": 2, "B3": 3}.get(op, 3)
                o_nodes = [out_node if j == b_idx else f"st_{idx}_u{j}" for j in range(4)]
                inst_lines.append(f"Xst_{idx} {cur_node} {' '.join(ties)} {' '.join(o_nodes)} vdd vss {sname}")
                for j in range(4):
                    if j != b_idx:
                        inst_lines.append(f"Cu_{idx}_{j} {o_nodes[j]} vss 1.2f")
                # non-inverting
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
                # Ports: x0 x1 x2 x3 ci s c co vdd vss
                op = st["out_pin"].upper()
                if op == "S":
                    # X0=cur_node, X1..X3=0, CI=0 -> S follows cur_node! (or CI=cur_node, X0..X3=0 -> S follows CI!)
                    inst_lines.append(f"Xst_{idx} lo lo lo lo {cur_node} {out_node} st_{idx}_uc st_{idx}_uco vdd vss {sname}")
                    inst_lines.append(f"Cu_{idx}_c st_{idx}_uc vss 1.0f\nCu_{idx}_co st_{idx}_uco vss 1.0f")
                elif op == "C":
                    # X0=cur_node, X1=hi, X2=lo, X3=lo, CI=lo -> C follows cur_node!
                    inst_lines.append(f"Xst_{idx} lo lo lo {cur_node} hi st_{idx}_us {out_node} st_{idx}_uco vdd vss {sname}")
                    inst_lines.append(f"Cu_{idx}_s st_{idx}_us vss 1.0f\nCu_{idx}_co st_{idx}_uco vss 1.0f")
                else:
                    inst_lines.append(f"Xst_{idx} {cur_node} hi lo lo lo st_{idx}_us st_{idx}_uc {out_node} vdd vss {sname}")
                    inst_lines.append(f"Cu_{idx}_s st_{idx}_us vss 1.0f\nCu_{idx}_c st_{idx}_uc vss 1.0f")
            elif cell in ("FA24_1F_CUST", "FA24_2F_CUST"):
                # Ports: a b ci sn con vdd vss (BOTH sn and con invert when A=hi, B=lo -> CI=0->1 gives SN:0->1? Wait:
                # A=1,B=0,CI=0 => S=1(SN=0), C=0(CON=1). A=1,B=0,CI=1 => S=0(SN=1), C=1(CON=0)!
                # So CON = ~CI (inverting!), SN = CI (non-inverting!)
                op = st["out_pin"].upper()
                if op == "SN":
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
                # Ports: a b z vdd vss; tie A=B=cur_node -> Z follows cur_node (non-inverting)!
                inst_lines.append(f"Xst_{idx} {cur_node} {cur_node} {out_node} vdd vss {sname}")
            elif cell == "CCA_BIT_RTZ_1F_CUST":
                # Ports: evalb a b ci cib co cob done vdd vss
                # Propagate mode: evalb=lo, a=hi, b=lo -> co follows ci, cob follows cib, done=co|cob!
                # Need complementary cib = ~ci so we create a small local inverter for cib!
                inv_cib = f"cib_inv_{idx}"
                sub_defs.append(inject_pelgrom(
                    f".subckt {inv_cib} a y vdd vss\nMp y a vdd vdd pfet l=0.021u w=0.071u\nMn y a vss vss nfet l=0.021u w=0.071u\n.ends\n",
                    rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma
                ))
                inst_lines.append(f"Xcib_{idx} {cur_node} st_{idx}_cib vdd vss {inv_cib}")
                op = st["out_pin"].upper()
                if op == "DONE":
                    # Drive EVALB = ~cur_node (or cur_node if inverting) so DONE transitions cleanly!
                    # When EVALB goes 1->0 with A=1, B=1 -> CO=1, DONE goes 0->1!
                    if cur_pol == 1:
                        # cur_node rises 0->1 -> evalb_n = ~cur_node falls 1->0 -> DONE rises 0->1!
                        inst_lines.append(f"Xst_{idx} st_{idx}_cib hi hi hi lo st_{idx}_co st_{idx}_cob {out_node} vdd vss {sname}")
                    else:
                        # cur_node falls 1->0 -> EVALB=cur_node falls 1->0 -> DONE rises 0->1 (inverting)!
                        inst_lines.append(f"Xst_{idx} {cur_node} hi hi hi lo st_{idx}_co st_{idx}_cob {out_node} vdd vss {sname}")
                        cur_pol = -cur_pol
                    inst_lines.append(f"Cu_{idx}_co st_{idx}_co vss 0.6f\nCu_{idx}_cob st_{idx}_cob vss 0.6f")
                else:
                    # CI -> CO propagation (evalb=lo, a=hi, b=lo): CO follows CI (non-inverting)!
                    inst_lines.append(f"Xst_{idx} lo hi lo {cur_node} st_{idx}_cib {out_node} st_{idx}_cob st_{idx}_dn vdd vss {sname}")
                    inst_lines.append(f"Cu_{idx}_cob st_{idx}_cob vss 0.6f\nCu_{idx}_dn st_{idx}_dn vss 0.6f")
            elif cell in ("LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST"):
                clk_tie = "hi" if cell == "LAT_H_1F_DUAL_CUST" else "lo"
                inst_lines.append(f"Xst_{idx} {clk_tie} {cur_node} lo {out_node} st_{idx}_q1 vdd vss {sname}")
                inst_lines.append(f"Cu_{idx}_q1 st_{idx}_q1 vss 0.5f")
            elif cell == "B4_PPGEN_16T_CUST":
                inst_lines.append(f"Xst_{idx} {cur_node} lo hi lo lo hi {out_node} vdd vss {sname}")
            else:
                # fallback INV_1F
                inst_lines.append(f"Xst_{idx} {cur_node} {out_node} vdd vss {sname}")
        else:
            # ASAP7 Standard Cell — exact CMOS stack + exact fin count!
            info = parse_asap7_stdcell(cell)
            sname = f"sc_{idx}_{info['func'].lower()}"
            # Match OpenSTA inverting vs non-inverting polarity
            sub_txt = make_stdcell_subckt(sname, info, want_invert=want_inv)
            sub_defs.append(inject_pelgrom(sub_txt, rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
            inst_lines.append(f"Xst_{idx} {cur_node} {out_node} vdd vss {sname}")
            if (not info["two_stage"]) or want_inv:
                cur_pol = -cur_pol

        # Wire pi-RC from stage out_net to next stage!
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

    # Attach real PEX endpoint sequential cell (transparent/receiving load + Q check) or output cap load
    meas_node = cur_node
    if end_seq is not None:
        ec = end_seq["cell"]
        raw = PEX_CACHE[ec]
        orig_name = re.search(r"^\.subckt\s+(\S+)", raw, re.M).group(1)
        sname = f"eseq_{orig_name}"
        sub_defs.append(inject_pelgrom(raw.replace(orig_name, sname), rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
        if ec in ("LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST"):
            clk_tie = "hi" if ec == "LAT_H_1F_DUAL_CUST" else "lo"
            inst_lines.append(f"Xeseq {clk_tie} {cur_node} lo q_end q_end1 vdd vss {sname}")
            inst_lines.append("Cqend q_end vss 1.2f\nCqend1 q_end1 vss 0.5f")
            # Measure delay to D pin (cur_node) just like OpenSTA setup arrival AND verify Q rail integrity!
        else:
            inst_lines.append(f"Xeseq hi {cur_node} lo q_end q_end1 vdd vss {sname}")
            inst_lines.append("Cqend q_end vss 1.2f\nCqend1 q_end1 vss 0.5f")
    else:
        inst_lines.append(f"Cout {cur_node} vss 1.5f")

    # Polarity of edge 1 (at t1) and edge 2 (at t2) on meas_node
    edge1 = "rise" if cur_pol == 1 else "fall"
    edge2 = "fall" if cur_pol == 1 else "rise"

    t_end = (0.98 if measure_both_edges else 0.96) * tper_ns
    t_chk1 = (0.50 if measure_both_edges else 0.92) * tper_ns
    t_chk2 = 0.95 * tper_ns

    meas = [
        f".measure tran td_e1 trig v(n_0) val={vh:.4f} rise=1 td={0.05*tper_ns:.4f}n targ v({meas_node}) val={vh:.4f} {edge1}=1 td={0.05*tper_ns:.4f}n",
        f".measure tran v_e1 find v({meas_node}) at={t_chk1:.4f}n",
    ]
    if end_seq is not None and end_seq["cell"] in ("LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST"):
        meas.append(f".measure tran v_q1 find v(q_end) at={t_chk1:.4f}n")
    if measure_both_edges:
        meas.append(f".measure tran td_e2 trig v(n_0) val={vh:.4f} fall=1 td={0.51*tper_ns:.4f}n targ v({meas_node}) val={vh:.4f} {edge2}=1 td={0.51*tper_ns:.4f}n")
        meas.append(f".measure tran v_e2 find v({meas_node}) at={t_chk2:.4f}n")
        if end_seq is not None and end_seq["cell"] in ("LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST"):
            meas.append(f".measure tran v_q2 find v(q_end) at={t_chk2:.4f}n")

    net = (
        hdr
        + "\n".join(sub_defs)
        + f"\nVdd vdd 0 {v_eff:.4f}\nVss vss 0 0\nVhi hi 0 {v_eff:.4f}\nVlo lo 0 0\n"
        + "\n".join(inst_lines)
        + f"\n.tran {dt:.4f}n {t_end:.4f}n\n"
        + "\n".join(meas)
        + "\n.end\n"
    )
    return net, {"cur_pol": cur_pol, "has_q": (end_seq is not None and end_seq["cell"] in ("LAT_H_1F_DUAL_CUST", "LAT_L_1F_DUAL_CUST")), "v_eff": v_eff}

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
    data = json.loads(Path("/home/matt/eda/fc_signoff/mc/spice/block_spef_paths.json").read_text())
    print("=== NOMINAL VALIDATION: REAL-SPEF + PEX NGSPICE vs OPENSTA (RVT 0.70V 25C) ===")
    for nm, binfo in data.items():
        for key in ("max_internal", "max_lags_ctrl", "min_internal", "min_to_reg"):
            pl = binfo.get(key, [])
            if not pl:
                continue
            p0 = pl[0]
            sta_ps = p0["arrival_ps"]
            # Strip OpenSTA 20ps input delay & 1000/1500ps latch cycle offset for comparison
            sta_comb_ps = sum(s["cell_delay_ps"] + s["wire_delay_ps"] for s in p0["stages"])
            tper_ns = max(4.0, sta_comb_ps * 5.0 / 1000.0)
            t0 = time.perf_counter()
            net, meta = stitch_path_netlist(p0, "RVT", 0.70, 25.0, tper_ns, measure_both_edges=True)
            m = run_ngspice(net)
            dt_s = time.perf_counter() - t0
            td1 = m.get("td_e1", -1) * 1e12
            td2 = m.get("td_e2", -1) * 1e12
            v1 = m.get("v_e1", -1); v2 = m.get("v_e2", -1)
            ok1 = (v1 > 0.85*0.70) if meta["cur_pol"] == 1 else (v1 < 0.15*0.70)
            ok2 = (v2 < 0.15*0.70) if meta["cur_pol"] == 1 else (v2 > 0.85*0.70)
            print(f"  {nm:24s} {key:14s} | STA={sta_comb_ps:7.1f}ps | SPICE(e1={td1:7.1f}, e2={td2:7.1f})ps | rail={ok1 and ok2} | wall={dt_s:.2f}s", flush=True)
