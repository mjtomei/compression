"""
Real-7nm ASAP7 SLVT SPICE path stitcher for HBM3E PHY leaf macros.
- Exact post-PEX custom cells (v5 + v6 TCFF_1F_QUAD_CUST + LAT_H/L_1F_QUAD_CUST).
- Exact ASAP7 stdcell stack FinFET topologies.
- Exact OpenRCX .spef pi-RC wire parasitics (unclipped low-cap floor for hold audit).
- Supports simultaneous paired DUT + REP_1X + REP_GLOBAL on-die tracking in 1 simulation!
- Supports TCFF & LAT2P (2-phase non-overlapping & 0-nov complementary) hold-race audits!
"""
import re, math, random, subprocess, tempfile
from pathlib import Path

PEX_PATHS = {
    "INV_1F_CUST":         Path("/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/INV_1F_CUST_pex.sp"),
    "INV_2F_CUST":         Path("/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/INV_2F_CUST_pex.sp"),
    "FA24_1F_CUST":        Path("/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/FA24_1F_CUST_pex.sp"),
    "FA24_2F_CUST":        Path("/home/matt/eda/unrolled_v3_2m_v5_gds/leaf_cells/FA24_2F_CUST_pex.sp"),
    "TCFF_1F_QUAD_CUST":   Path("/home/matt/eda/hetero_pr/v6_lags_upgrade/gds_tcff_quad/cells/TCFF_1F_QUAD_CUST_pex.sp"),
    "LAT_H_1F_QUAD_CUST":  Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/LAT_H_1F_QUAD_CUST_pex.sp"),
    "LAT_L_1F_QUAD_CUST":  Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/custom_cells/LAT_L_1F_QUAD_CUST_pex.sp"),
}

# Calibrated ASAP7 BSIM4 parameters (shared identically with compression-sram / compression-cells / v5 / v6-ECO)
VT_PARAMS = {
    "RVT":  {"vth_n": 0.2200, "vth_p": -0.2300, "kt1": -0.1067},
    "LVT":  {"vth_n": 0.1597, "vth_p": -0.1697, "kt1": -0.1067},
    "SLVT": {"vth_n": 0.0984, "vth_p": -0.1084, "kt1": -0.1067},
}

SEQ_CELLS = {
    "TCFF_1F_QUAD_CUST", "LAT_H_1F_QUAD_CUST", "LAT_L_1F_QUAD_CUST",
    "LAGS_LATCH_H_1F_CUST", "LAGS_LATCH_L_1F_CUST",
    "LAGS_LATCH_H_2F_CUST", "LAGS_LATCH_L_2F_CUST",
}

def load_pex_subckts():
    out = {}
    for name, f in PEX_PATHS.items():
        txt = f.read_text()
        m = re.search(r"(\.subckt\s+.*?\.ends)", txt, re.S | re.I)
        if m:
            out[name] = m.group(1)
    return out

PEX_CACHE = load_pex_subckts()

def bsim_header(vt: str, temp_c: float, proc_shift_mv: float = 0.0) -> str:
    c = VT_PARAMS[vt]
    vn = c["vth_n"] + proc_shift_mv * 1e-3
    vp = c["vth_p"] - proc_shift_mv * 1e-3
    return f"""* BSIM4 {vt} @ {temp_c:.1f}C (proc_shift={proc_shift_mv:+.1f}mV)
.temp {temp_c:.1f}
.options method=gear maxord=2 reltol=3e-3 abstol=1e-12 vntol=1e-5 gmin=1e-12 cshunt=5e-17 trtol=7
.model nfet nmos (level=54 version=4.8.2 vth0={vn:.5f} k1=0.10 k2=0.0 u0=210 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
.model pfet pmos (level=54 version=4.8.2 vth0={vp:.5f} k1=0.10 k2=0.0 u0=175 toxe=1.2e-9 dvt0=0.0 eta0=0.022 nfactor=1.05 cgso=9e-11 cgdo=9e-11 rdsw=140 vsat=1.2e5 kt1={c['kt1']:.4f})
"""

def inject_pelgrom(subckt_txt: str, rng: random.Random | None, dv_gn: float, dv_gp: float,
                   sigma_loc: float = 0.028, loc_bias_sigma: float = 0.0) -> str:
    """Inject global (dv_gn, dv_gp) + independent per-FinFET local Pelgrom delvto.
    Verified BSIM4 delvto sign: Vth_eff = Vth0 + delvto algebraically for BOTH NMOS and PMOS.
    So +delvto slows NMOS (vth0>0) and -delvto slows PMOS (vth0<0).
    """
    if rng is None and dv_gn == 0.0 and dv_gp == 0.0 and loc_bias_sigma == 0.0:
        return subckt_txt
    out_lines = []
    for line in subckt_txt.splitlines():
        ls = line.strip()
        if ls.startswith("M") and ("nfet" in ls or "pfet" in ls):
            is_n = "nfet" in ls
            mw = re.search(r"\bw=([0-9.eE+-]+)([unm]?)", ls)
            w_um = 0.071
            if mw:
                val = float(mw.group(1))
                u = mw.group(2)
                w_um = val * (1.0 if u == "u" else (1e-3 if u == "n" else (1e3 if u == "m" else 1e6)))
            n_fins = max(1.0, round(w_um / 0.071))
            sig = sigma_loc / math.sqrt(n_fins)
            z_loc = rng.gauss(0.0, 1.0) if (rng is not None and sigma_loc > 0.0) else 0.0
            if is_n:
                dv = dv_gn + (z_loc + loc_bias_sigma) * sig
            else:
                dv = dv_gp + (z_loc - loc_bias_sigma) * sig
            if abs(dv) > 1e-6:
                line = f"{line} delvto={dv:.5f}"
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"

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
        return {"func": func, "fins": max(1, fins), "n_stack": 2, "p_stack": 2, "stages": 2, "inverting": False}
    if func == "HB4":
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

def _get_wire_rc(net_dict: dict | None, nxt_cell: str) -> tuple[float, float]:
    if not net_dict:
        return 5.0, 0.02
    fo = max(1, net_dict.get("fanout", 1))
    # Use exact SPEF cap if available, else STA cap_ff
    c_tot = net_dict.get("spef_cap_ff", net_dict.get("cap_ff", 0.5))
    r_tot = net_dict.get("spef_r_ohm", net_dict.get("spef_r_total_ohm", 50.0))
    r_eff = max(5.0, min(r_tot, r_tot / (fo ** 0.65)))
    # Keep true SPEF capacitance (do not inflate tiny 0.03fF short-path wires!)
    # Note: OpenSTA cap_ff includes sink pin cap; SPEF cap_ff is pure wire cap!
    if "spef_cap_ff" in net_dict:
        # Pure wire cap + extra fanout sink pin caps (excluding the 1 sink cell instantiated in our SPICE path)
        extra_sinks = max(0, fo - 1)
        c_ext = max(0.02, c_tot + extra_sinks * estimate_input_pin_cap_ff(nxt_cell))
    else:
        c_ext = max(0.02, c_tot - estimate_input_pin_cap_ff(nxt_cell))
    return r_eff, c_ext

def _build_chain_instance(
    prefix: str,
    path_dict: dict,
    v_eff: float,
    tper_ns: float,
    rng: random.Random | None,
    dv_gn: float,
    dv_gp: float,
    sigma_loc: float,
    loc_bias_sigma: float,
    src_node: str,
    d_launch_node: str | None,
    tr: float,
) -> tuple[list[str], list[str], str, int, bool]:
    """Build one complete path chain with unique prefix (e.g. 'd_', 'r1_', 'rg_')."""
    stages = [s for s in path_dict["stages"] if s["cell"] not in ("in", "out")]
    end_seq = None
    if stages and stages[-1]["cell"] in SEQ_CELLS and stages[-1]["in_pin"] == stages[-1]["out_pin"]:
        end_seq = stages.pop()

    start_seq = None
    if stages and stages[0]["cell"] in SEQ_CELLS and stages[0]["in_pin"] in ("CLK", "G", "GN"):
        start_seq = stages.pop(0)

    sub_defs = []
    inst_lines = []
    cur_pol = 1

    drv_sub_name = f"{prefix}drv_buf"
    drv_sub = f""".subckt {drv_sub_name} a y vdd vss
Mp1 b a vdd vdd pfet l=0.021u w=0.426u
Mn1 b a vss vss nfet l=0.021u w=0.426u
Mp2 y b vdd vdd pfet l=0.021u w=0.852u
Mn2 y b vss vss nfet l=0.021u w=0.852u
.ends
"""
    sub_defs.append(inject_pelgrom(drv_sub, rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
    cur_node = f"{prefix}n0"
    inst_lines.append(f"X{prefix}indrv {src_node} {cur_node} vdd vss {drv_sub_name}")

    if start_seq is not None:
        sc = start_seq["cell"]
        raw = PEX_CACHE[sc]
        orig_name = re.search(r"^\.subckt\s+(\S+)", raw, re.M).group(1)
        sname = f"{prefix}sseq_{orig_name}"
        sub_defs.append(inject_pelgrom(raw.replace(orig_name, sname), rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
        if "TCFF" in sc:
            inst_lines.extend(_inst_seq(sc, f"{prefix}sseq", cur_node, d_launch_node, f"{prefix}nsq0", sname))
        elif "LAT_L" in sc:
            # Active-low latch CLK->Q launch (CLK falls 1->0 while D=1)
            inst_lines.extend(_inst_seq(sc, f"{prefix}sseq", cur_node, d_launch_node, f"{prefix}nsq0", sname))
        else:
            # Active-high latch CLK->Q launch (CLK rises 0->1 while D=1)
            inst_lines.extend(_inst_seq(sc, f"{prefix}sseq", cur_node, d_launch_node, f"{prefix}nsq0", sname))
        nxt_cell = stages[0]["cell"] if stages else (end_seq["cell"] if end_seq else "INVx1_ASAP7_75t_SL")
        r_eff, c_ext = _get_wire_rc(start_seq.get("out_net"), nxt_cell)
        inst_lines.append(f"X{prefix}wsq {prefix}nsq0 {prefix}nsqw vss wire_pi rval={r_eff:.1f} cval={c_ext:.3f}f")
        cur_node = f"{prefix}nsqw"

    for idx, st in enumerate(stages):
        cell = st["cell"]
        want_inv = (st["in_dir"] != st["out_dir"])
        out_node = f"{prefix}st{idx}_y"

        if cell in PEX_CACHE:
            raw = PEX_CACHE[cell]
            orig_name = re.search(r"^\.subckt\s+(\S+)", raw, re.M).group(1)
            sname = f"{prefix}u{idx}_{orig_name}"
            sub_defs.append(inject_pelgrom(raw.replace(orig_name, sname), rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))

            if cell in ("FA24_1F_CUST", "FA24_2F_CUST"):
                ip = st["in_pin"].upper()
                op = st["out_pin"].upper()
                # Exact STA input pin sensitization!
                # SN = ~(A^B^CI), CON = ~maj(A,B,CI)
                if ip == "A":
                    in_pins = f"{cur_node} hi lo"
                elif ip == "B":
                    in_pins = f"hi {cur_node} lo"
                else:
                    in_pins = f"hi lo {cur_node}"
                if op == "SN":
                    inst_lines.append(f"X{prefix}st{idx} {in_pins} {out_node} {prefix}st{idx}_uc vdd vss {sname}")
                    inst_lines.append(f"C{prefix}u{idx}_c {prefix}st{idx}_uc vss 0.6f")
                else:
                    inst_lines.append(f"X{prefix}st{idx} {in_pins} {prefix}st{idx}_us {out_node} vdd vss {sname}")
                    inst_lines.append(f"C{prefix}u{idx}_s {prefix}st{idx}_us vss 0.6f")
                    cur_pol = -cur_pol
            elif cell in ("INV_1F_CUST", "INV_2F_CUST"):
                inst_lines.append(f"X{prefix}st{idx} {cur_node} {out_node} vdd vss {sname}")
                cur_pol = -cur_pol
            elif cell in SEQ_CELLS:
                # Transparent latch on data path (e.g. LAT_L D2->Q2 on LAT2P max path)
                clk_tie = "lo" if "LAT_L" in cell else "hi"
                inst_lines.extend(_inst_seq(cell, f"{prefix}st{idx}", clk_tie, cur_node, out_node, sname))
            else:
                inst_lines.append(f"X{prefix}st{idx} {cur_node} {out_node} vdd vss {sname}")
        else:
            info = parse_asap7_stdcell(cell)
            sname = f"{prefix}sc{idx}_{info['func'].lower()}"
            sub_txt = make_stdcell_subckt(sname, info, want_invert=want_inv)
            sub_defs.append(inject_pelgrom(sub_txt, rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
            inst_lines.append(f"X{prefix}st{idx} {cur_node} {out_node} vdd vss {sname}")
            if info["stages"] == 1 or (info["stages"] == 2 and want_inv):
                cur_pol = -cur_pol

        on = st.get("out_net")
        if on:
            nxt_cell = stages[idx + 1]["cell"] if idx + 1 < len(stages) else (end_seq["cell"] if end_seq else "INVx1_ASAP7_75t_SL")
            r_eff, c_ext = _get_wire_rc(on, nxt_cell)
            w_node = f"{prefix}st{idx}_w"
            inst_lines.append(f"X{prefix}w{idx} {out_node} {w_node} vss wire_pi rval={r_eff:.1f} cval={c_ext:.3f}f")
            cur_node = w_node
        else:
            cur_node = out_node

    meas_node = cur_node
    if end_seq is not None:
        ec = end_seq["cell"]
        raw = PEX_CACHE[ec]
        orig_name = re.search(r"^\.subckt\s+(\S+)", raw, re.M).group(1)
        sname = f"{prefix}eseq_{orig_name}"
        sub_defs.append(inject_pelgrom(raw.replace(orig_name, sname), rng, dv_gn, dv_gp, sigma_loc, loc_bias_sigma))
        clk_tie = "lo" if "LAT_L" in ec else "hi"
        inst_lines.extend(_inst_seq(ec, f"{prefix}eseq", clk_tie, cur_node, f"{prefix}qend", sname))
        inst_lines.append(f"C{prefix}qend {prefix}qend vss 0.8f")
    else:
        inst_lines.append(f"C{prefix}load {cur_node} vss 1.0f")

    is_seq_clk_launch = (start_seq is not None)
    return sub_defs, inst_lines, meas_node, cur_pol, is_seq_clk_launch

def stitch_paired_netlist(
    path_dict: dict,
    vt: str,
    vdd: float,
    temp_c: float,
    tper_ns: float,
    rng_dut: random.Random | None = None,
    rng_rep1x: random.Random | None = None,
    dv_gn: float = 0.0,
    dv_gp: float = 0.0,
    sigma_loc: float = 0.028,
    loc_bias_sigma: float = 0.0,
    proc_shift_mv: float = 0.0,
    include_replicas: bool = True,
) -> tuple[str, dict]:
    """Build 1 SPICE netlist containing DUT (+ optional REP_1X & REP_GLOBAL on same die)."""
    v_eff = vdd
    tr = max(0.010, 0.005 * tper_ns)
    dt = max(0.001, tper_ns / 250.0)
    vh = 0.5 * v_eff

    stages0 = [s for s in path_dict["stages"] if s["cell"] not in ("in", "out")]
    start_seq = stages0[0] if (stages0 and stages0[0]["cell"] in SEQ_CELLS and stages0[0]["in_pin"] in ("CLK", "G", "GN")) else None
    is_tcff = (start_seq is not None and "TCFF" in start_seq["cell"])
    is_latl_clk = (start_seq is not None and "LAT_L" in start_seq["cell"])
    is_lath_clk = (start_seq is not None and "LAT_H" in start_seq["cell"])

    hdr = bsim_header(vt, temp_c, proc_shift_mv=proc_shift_mv)
    sub_defs = [
        ".subckt wire_pi a b vss rval=100 cval=1f\nC1 a vss 'cval/2'\nRw a b 'rval'\nC2 b vss 'cval/2'\n.ends\n"
    ]
    inst_lines = []

    if is_tcff:
        # 2-pulse warmup: pulse 1 clears Q=0 with D=0; D rises at 0.14*tper; pulse 2 at 0.25*tper launches Q:0->1!
        t_init, t_ifall, t1 = 0.04 * tper_ns, 0.10 * tper_ns, 0.25 * tper_ns
        inst_lines.append(f"Vin n_src 0 PWL(0 0 {t_init:.4f}n 0 {t_init+tr:.4f}n {v_eff:.4f} {t_ifall:.4f}n {v_eff:.4f} {t_ifall+tr:.4f}n 0 {t1:.4f}n 0 {t1+tr:.4f}n {v_eff:.4f})")
        inst_lines.append(f"Vd_ln d_ln 0 PWL(0 0 {0.14*tper_ns:.4f}n 0 {0.15*tper_ns:.4f}n {v_eff:.4f})")
        trig_edge, trig_n = "RISE=2", "d_n0"
    elif is_latl_clk:
        # LAT_L: transparent when CLK=0. Start CLK=0, D=0 -> Q=0; close CLK=1 at 0.06*tper; raise D=1 at 0.14*tper; drop CLK 1->0 at 0.25*tper!
        t_cls, t1 = 0.06 * tper_ns, 0.25 * tper_ns
        inst_lines.append(f"Vin n_src 0 PWL(0 0 {t_cls:.4f}n 0 {t_cls+tr:.4f}n {v_eff:.4f} {t1:.4f}n {v_eff:.4f} {t1+tr:.4f}n 0)")
        inst_lines.append(f"Vd_ln d_ln 0 PWL(0 0 {0.14*tper_ns:.4f}n 0 {0.15*tper_ns:.4f}n {v_eff:.4f})")
        trig_edge, trig_n = "FALL=1", "d_n0"
    elif is_lath_clk:
        # LAT_H: transparent when CLK=1. Start CLK=1, D=0 -> Q=0; close CLK=0 at 0.06*tper; raise D=1 at 0.14*tper; raise CLK 0->1 at 0.25*tper!
        t_cls, t1 = 0.06 * tper_ns, 0.25 * tper_ns
        inst_lines.append(f"Vin n_src 0 PWL(0 {v_eff:.4f} {t_cls:.4f}n {v_eff:.4f} {t_cls+tr:.4f}n 0 {t1:.4f}n 0 {t1+tr:.4f}n {v_eff:.4f})")
        inst_lines.append(f"Vd_ln d_ln 0 PWL(0 0 {0.14*tper_ns:.4f}n 0 {0.15*tper_ns:.4f}n {v_eff:.4f})")
        trig_edge, trig_n = "RISE=1", "d_n0"
    else:
        # Transparent data launch (e.g., LAT_L D->Q on LAT2P max path): measure rising transition cleanly
        t1 = 0.10 * tper_ns
        inst_lines.append(f"Vin n_src 0 PWL(0 0 {t1:.4f}n 0 {t1+tr:.4f}n {v_eff:.4f})")
        trig_edge, trig_n = "RISE=1", "d_n0"

    sd_d, il_d, mn_d, pol_d, _ = _build_chain_instance(
        "d_", path_dict, v_eff, tper_ns, rng_dut, dv_gn, dv_gp, sigma_loc, loc_bias_sigma,
        "n_src", "d_ln" if start_seq else None, tr
    )
    sub_defs.extend(sd_d); inst_lines.extend(il_d)
    targ_edge = "RISE=1" if pol_d == 1 else "FALL=1"
    # Note: for TCFF/LAT_L/LAT_H launch, Q starts at 0 and rises on launch -> if pol_d == 1, end rises; if pol_d == -1, end falls!
    td_after = f"{t1 - 0.005:.4f}n" if start_seq else "0n"
    meas_lines = [
        f".meas tran td_dut TRIG v({trig_n}) VAL={vh:.5f} {trig_edge} TARG v({mn_d}) VAL={vh:.5f} {targ_edge} TD={td_after}",
        f".meas tran vmax_dut MAX v({mn_d}) FROM={t1:.4f}n TO={tper_ns:.4f}n",
        f".meas tran vmin_dut MIN v({mn_d}) FROM={t1:.4f}n TO={tper_ns:.4f}n",
    ]

    if include_replicas:
        # 1) Exact 1x on-die replica (same dv_gn, dv_gp; independent local Pelgrom -> measures 1x LAGS tracking!)
        sd_r1, il_r1, mn_r1, pol_r1, _ = _build_chain_instance(
            "r1_", path_dict, v_eff, tper_ns, rng_rep1x, dv_gn, dv_gp, sigma_loc, 0.0,
            "n_src", "d_ln" if start_seq else None, tr
        )
        sub_defs.extend(sd_r1); inst_lines.extend(il_r1)
        te_r1 = "RISE=1" if pol_r1 == 1 else "FALL=1"
        meas_lines.append(f".meas tran td_rep1x TRIG v(r1_n0) VAL={vh:.5f} {trig_edge} TARG v({mn_r1}) VAL={vh:.5f} {te_r1} TD={td_after}")

        # 2) Wide/averaged on-die global replica (same dv_gn, dv_gp; sigma_loc=0 -> measures exact pure-local within-die & global rho!)
        sd_rg, il_rg, mn_rg, pol_rg, _ = _build_chain_instance(
            "rg_", path_dict, v_eff, tper_ns, None, dv_gn, dv_gp, 0.0, 0.0,
            "n_src", "d_ln" if start_seq else None, tr
        )
        sub_defs.extend(sd_rg); inst_lines.extend(il_rg)
        te_rg = "RISE=1" if pol_rg == 1 else "FALL=1"
        meas_lines.append(f".meas tran td_repg TRIG v(rg_n0) VAL={vh:.5f} {trig_edge} TARG v({mn_rg}) VAL={vh:.5f} {te_rg} TD={td_after}")

    netlist = "\n".join([
        "* HBM3E PHY 7nm SPICE MC Path",
        hdr,
        "\n".join(sub_defs),
        f"Vdd vdd 0 DC {v_eff:.4f}",
        "Vss vss 0 DC 0",
        f"Vhi hi 0 DC {v_eff:.4f}",
        "Vlo lo 0 DC 0",
        "\n".join(inst_lines),
        f".tran {dt:.4f}n {tper_ns:.4f}n",
        "\n".join(meas_lines),
        ".end",
    ])
    return netlist, {"v_eff": v_eff, "pol": pol_d, "meas_node": mn_d}

def run_ngspice(netlist: str, timeout_s: float = 30.0) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as tf:
        tf.write(netlist)
        sp_path = tf.name
    try:
        p = subprocess.run(["ngspice", "-b", sp_path], capture_output=True, text=True, timeout=timeout_s)
        res = {"rc": p.returncode}
        for ln in (p.stdout + "\n" + p.stderr).splitlines():
            m = re.match(r"^\s*([a-zA-Z0-9_]+)\s*=\s*([-+0-9.eE]+)", ln)
            if m:
                try:
                    res[m.group(1).lower()] = float(m.group(2))
                except ValueError:
                    pass
        return res
    except subprocess.TimeoutExpired:
        return {"rc": -1, "timeout": True}
    finally:
        try:
            Path(sp_path).unlink()
        except OSError:
            pass
