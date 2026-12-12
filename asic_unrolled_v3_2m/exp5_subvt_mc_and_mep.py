#!/usr/bin/env python3
"""Experiment 5 (Mission #5): Real Post-PEX ngspice Sub-VT Monte Carlo (0.24..0.70V) +
Complete Full-Chip Power-Bound MEP Comparison Across Pipeline Depths, Adders, Custom GDS Cells, & Mixed-VT!

Part A — Real Post-PEX ngspice Monte Carlo (RVT/LVT/SLVT x 25/55/85C, N=20 MC @ 55C, polite 4 workers):
  1. adder_fa24_rca6_lat : 6-bit self-dual FA24_1F bit-skewed RCA chunk (LAT_L_QUAD -> 5x FA24_1F -> FA24_LATH_1F)
  2. adder_ks_pg_lat     : Kogge-Stone parallel-prefix critical path (3-stack AOI21/OAI21/NOR3 + long prefix wire RC -> LAT_H)
  3. v6_custom_stag_p1   : Custom-macro staggered P1 matrix stage (INVx6 -> p90 RC -> POP15_4 -> COMP42_LATL_GDS)
  4. v6_cslow2_acc_fa    : Ultra-shallow C=2 C-slowed 1-FA24 acc stage (FA24_LATH_1F -> p75 RC -> FA24_LATL_1F)

Part B — Complete Full-Chip Real 3D .SPEF Energy/Area/Delay & Mixed-VT + Pure-VT MEP Curves (0.24..0.70V):
  Combines ALL verified DRC=0 3D .spef results from Exp 1, Exp 2, Exp 3, Exp 4A + post-PEX MC grids
  (reusing verified matrix_488t, P2_mat_320t, P3_fine_98t + our 4 brand-new v6 post-PEX MC grids!)
  across:
    - V5_baseline_latch       (old 4.550 nJ/B @ 0.70V, 1274 ps worst macro)
    - V6_P1_macro_stag_tcff   (w1_v6_macro_stag_p1_tcff + v6 CS rmsnorm + v6 quad_66 row_rescale + v6 CS conv_mingru!)
    - V6_P1_custom_lat2p      (w1_v6_custom_stag_p1_lat2p [ZERO TCFFs!] + v6 CS non-matmul!)
    - V6_P2_stag_tcff         (w1_stag_p2_tcff [567 ps] + v6 deep non-matmul!)
    - V6_P2_custom_lat2p      (w1_v6_custom_p2_lat2p [ZERO TCFFs!] + v6 deep non-matmul!)
    - V6_P3_cslow2_tcff       (w1_cslow2_p3_tcff [412.5 ps, C=2 2-stream!] + v6 deep non-matmul!)
    - V6_P3_cslow2_lat4p      (w1_cslow2_p3_lat4p [4-phase LAT, C=2 2-stream!] + v6 deep non-matmul!)
  across RVT, LVT, SLVT, Mix_LVT15_RVT85, Mix_SLVT15_LVT85, Mix_SLVT15_Mix x (25C, 55C, 85C)!
"""
import concurrent.futures
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/unrolled_v3_2m_v5_pipe_iter")
sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from run_v5_macro_mc_vt_cooling import (
    bsim_header,
    inject_mc_delvto,
    load_pex_subckts,
    parse_dc_ivdd,
)
from run_v5_pipeline_mep_opt import choose_tper

ITER_ROOT = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter")
CUSTOM_DIR = ITER_ROOT / "custom_cells"
WORK = ITER_ROOT / "exp5_mc_mep"
WORK.mkdir(parents=True, exist_ok=True)

OPT_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_phys_opt/asap7_v5_phys_rcx_opt_results.json")
LAT_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_phys_latch/asap7_v5_phys_latch_results.json")
DEEP_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_deep_subvt/asap7_v5_deep_subvt_mc.json")
PIPE_MC_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_mep/asap7_v5_pipeline_mep_results.json")
PREV_MC_JSON = Path("/home/matt/eda/unrolled_v3_2m_v5_macro_mc/asap7_v5_macro_mc_vt_cooling.json")


def load_all_v6_subckts() -> dict[str, str]:
    subs = load_pex_subckts()
    for k, fname in [
        ("latq_h", "LAT_H_1F_QUAD_CUST_pex.sp"),
        ("latq_l", "LAT_L_1F_QUAD_CUST_pex.sp"),
        ("fa_lh",  "FA24_LATH_1F_CUST_pex.sp"),
        ("fa_ll",  "FA24_LATL_1F_CUST_pex.sp"),
        ("c42_ll", "COMP42_LATL_GDS_pex.sp"),
    ]:
        subs[k] = (CUSTOM_DIR / fname).read_text()
    # Add realistic 1-fin ASAP7 AOI21 / OAI21 / NAND3 subckts (matching ASAP7 7.5T 3-stack prefix gates) for Kogge-Stone MC!
    subs["ks_gates"] = """
.subckt aoi21_1f a1 a2 b y vdd vss
Mp1 p1 a1 vdd vdd pfet l=0.021u w=0.071u
Mp2 p1 a2 vdd vdd pfet l=0.021u w=0.071u
Mp3 y  b  p1  vdd pfet l=0.021u w=0.071u
Mn1 y  b  vss vss nfet l=0.021u w=0.071u
Mn2 y  a1 n1  vss nfet l=0.021u w=0.071u
Mn3 n1 a2 vss vss nfet l=0.021u w=0.071u
Cp1 p1 vss 0.25f
Cy  y  vss 0.35f
.ends
.subckt oai21_1f a1 a2 b y vdd vss
Mp1 y  b  vdd vdd pfet l=0.021u w=0.071u
Mp2 p1 a1 vdd vdd pfet l=0.021u w=0.071u
Mp3 y  a2 p1  vdd pfet l=0.021u w=0.071u
Mn1 y  b  n1  vss nfet l=0.021u w=0.071u
Mn2 n1 a1 vss vss nfet l=0.021u w=0.071u
Mn3 n1 a2 vss vss nfet l=0.021u w=0.071u
Cn1 n1 vss 0.25f
Cy  y  vss 0.35f
.ends
.subckt nand3_1f a b c y vdd vss
Mp1 y a vdd vdd pfet l=0.021u w=0.071u
Mp2 y b vdd vdd pfet l=0.021u w=0.071u
Mp3 y c vdd vdd pfet l=0.021u w=0.071u
Mn1 y a n1  vss nfet l=0.021u w=0.071u
Mn2 n1 b n2 vss nfet l=0.021u w=0.071u
Mn3 n2 c vss vss nfet l=0.021u w=0.071u
Cn1 n1 vss 0.22f
Cn2 n2 vss 0.22f
Cy  y  vss 0.38f
.ends
"""
    return subs


def sim_v6_circuit(
    kind: str, vdd: float, temp_c: float, vth_n: float, vth_p: float, kt1: float,
    subckts: dict, seed: int | None = None, sigma_1f: float = 0.028
) -> dict:
    rng = random.Random(seed) if seed is not None else None
    sig = sigma_1f if seed is not None else 0.0
    base_ns = {"adder_fa24_rca6": 2.0, "adder_ks_pg": 1.8, "v6_stag_p1_lat": 2.2, "v6_cslow2_acc": 1.2}[kind]
    tper = choose_tper(vdd, vth_n, base_ns)
    trf = max(0.015, 0.010 * tper)
    vh = 0.5 * vdd
    dt = max(0.004, tper / 160.0)

    hdr = bsim_header(vdd, temp_c, vth_n, vth_p, kt1)
    dv_gn = rng.gauss(0.0, 0.015) if rng else 0.0
    dv_gp = rng.gauss(0.0, 0.015) if rng else 0.0

    def get_subs(keys):
        return "\n".join(inject_mc_delvto(subckts[k], rng, sig, dv_gn, dv_gp) if rng else subckts[k] for k in keys)

    if kind == "adder_fa24_rca6":
        # 6-bit self-dual FA24_1F bit-skewed RCA chunk: LAT_L_QUAD -> 5x FA24_1F (alternating pol!) -> FA24_LATH_1F!
        subs = get_subs(["inv2", "latq_l", "fa1", "fa_lh"])
        net_tran = hdr + subs + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vhi hi_s 0 {vdd:.4f}
Vlo lo_s 0 0
Xthi lo_s hi vdd vss inv_2f_cust_pex
Xtlo hi_s lo vdd vss inv_2f_cust_pex
Vx0 d_raw 0 PWL(0 0 {1.06*tper:.4f}n 0 {1.06*tper+trf:.4f}n {vdd:.4f} {2.06*tper:.4f}n {vdd:.4f} {2.06*tper+trf:.4f}n 0)
Xd1 d_raw d_b vdd vss inv_2f_cust_pex
Xd2 d_b d_drv vdd vss inv_2f_cust_pex
Xlatl lo d_drv lo lo lo c0 q1 q2 q3 vdd vss lat_l_1f_quad_cust_pex
* Alternating polarity carry chain (ZERO carry-chain inverters!):
* bit0 (c0 pos -> c1n neg): A=1, B=0 -> CO = c0, CON = ~c0!
Xfa0 hi lo c0  s0n c1n vdd vss fa24_1f_cust_pex
Xw1 c1n c1n_w vss wire_pi rval=180 cval=0.35f
* bit1 (c1n neg -> c2p pos): A=0, B=1 -> ~CON = c1p = c0 -> CON = c0!
Xfa1 lo hi c1n_w s1p c2p vdd vss fa24_1f_cust_pex
Xw2 c2p c2p_w vss wire_pi rval=180 cval=0.35f
Xfa2 hi lo c2p_w s2n c3n vdd vss fa24_1f_cust_pex
Xw3 c3n c3n_w vss wire_pi rval=180 cval=0.35f
Xfa3 lo hi c3n_w s3p c4p vdd vss fa24_1f_cust_pex
Xw4 c4p c4p_w vss wire_pi rval=180 cval=0.35f
Xfa4 hi lo c4p_w s4n c5n vdd vss fa24_1f_cust_pex
Xw5 c5n c5n_w vss wire_pi rval=180 cval=0.35f
* bit5: fused FA24_LATH_1F (note c5n is inverted, A=0, B=1 -> CQ = ~c5n = c0, non-inverting!)
Vclk clk_s 0 PWL(0 {vdd:.4f} {1.90*tper:.4f}n {vdd:.4f} {1.90*tper+trf:.4f}n 0 {2.03*tper:.4f}n 0 {2.03*tper+trf:.4f}n {vdd:.4f} {2.90*tper:.4f}n {vdd:.4f} {2.90*tper+trf:.4f}n 0)
Xc1 clk_s clk_b vdd vss inv_2f_cust_pex
Xc2 clk_b clk_in vdd vss inv_2f_cust_pex
Xfa5 clk_in lo hi c5n_w s5q c6q vdd vss fa24_lath_1f_cust_pex
* Note c5n=~c0 -> FA(0,1,~c0): CO = ~c0! So c6q = ~c0 (falling when d_drv rises)! Invert once to observe positive q_out:
Xinv_o c6q q_out vdd vss inv_2f_cust_pex
Clo q_out vss 1.2f
Cls s5q vss 1.0f
.tran {dt:.4f}n {3.15*tper:.4f}n uic
.measure tran td_r trig v(d_drv) val={vh:.4f} rise=1 td={1.02*tper:.4f}n targ v(q_out) val={vh:.4f} rise=1 td={1.02*tper:.4f}n
.measure tran td_f trig v(d_drv) val={vh:.4f} fall=1 td={2.02*tper:.4f}n targ v(q_out) val={vh:.4f} fall=1 td={2.02*tper:.4f}n
.measure tran q_pre  find v(q_out) at={0.95*tper:.4f}n
.measure tran q_hi   find v(q_out) at={1.88*tper:.4f}n
.measure tran q_hold find v(q_out) at={2.00*tper:.4f}n
.measure tran q_lo   find v(q_out) at={3.00*tper:.4f}n
.end
"""
        net_lk = hdr + "\n".join(subckts[k] for k in ("latq_l", "fa1", "fa_lh")) + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
Vhi hi 0 {vdd:.4f}
Vlo lo 0 0
Xlatl lo lo lo lo lo c0 q1 q2 q3 vdd vss lat_l_1f_quad_cust_pex
Xfa0 hi lo c0 s0n c1n vdd vss fa24_1f_cust_pex
Xfa1 lo hi c1n s1p c2p vdd vss fa24_1f_cust_pex
Xfa2 hi lo c2p s2n c3n vdd vss fa24_1f_cust_pex
Xfa3 lo hi c3n s3p c4p vdd vss fa24_1f_cust_pex
Xfa4 hi lo c4p s4n c5n vdd vss fa24_1f_cust_pex
Xfa5 hi lo hi c5n s5q c6q vdd vss fa24_lath_1f_cust_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
    elif kind == "adder_ks_pg":
        # Kogge-Stone parallel-prefix 12-bit critical path: 3-stack NAND3 + 4 prefix AOI21/OAI21 stages with fanout-4 wire loads -> LAT_H!
        subs = get_subs(["inv2", "latq_l", "latq_h", "ks_gates"])
        net_tran = hdr + subs + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vhi hi_s 0 {vdd:.4f}
Vlo lo_s 0 0
Xthi lo_s hi vdd vss inv_2f_cust_pex
Xtlo hi_s lo vdd vss inv_2f_cust_pex
Vx0 d_raw 0 PWL(0 0 {1.06*tper:.4f}n 0 {1.06*tper+trf:.4f}n {vdd:.4f} {2.06*tper:.4f}n {vdd:.4f} {2.06*tper+trf:.4f}n 0)
Xd1 d_raw d_b vdd vss inv_2f_cust_pex
Xd2 d_b d_drv vdd vss inv_2f_cust_pex
Xlatl lo d_drv lo lo lo p0 q1 q2 q3 vdd vss lat_l_1f_quad_cust_pex
* Prefix stage 0 (3-stack NAND3 + FO3 long prefix wire): p0 rises -> n1 falls!
Xn0 p0 hi hi n1 vdd vss nand3_1f
Xw1 n1 n1w vss wire_pi rval=350 cval=1.6f
* Prefix stage 1 (OAI21 + FO4 wire): n1w falls -> n2 rises! (OAI21(a1,0,1)=~a1)
Xo1 n1w lo hi n2 vdd vss oai21_1f
Xw2 n2 n2w vss wire_pi rval=480 cval=2.2f
* Prefix stage 2 (AOI21 + FO4 long prefix wire): n2w rises -> n3 falls! (AOI21(a1,1,0)=~a1)
Xa2 n2w hi lo n3 vdd vss aoi21_1f
Xw3 n3 n3w vss wire_pi rval=620 cval=2.8f
* Prefix stage 3 (OAI21 -> sum XOR/OAI): n3w falls -> n4 rises! (OAI21(a1,0,1)=~a1)
Xo3 n3w lo hi n4 vdd vss oai21_1f
Xw4 n4 n4w vss wire_pi rval=350 cval=1.4f
Vclk clk_s 0 PWL(0 {vdd:.4f} {1.90*tper:.4f}n {vdd:.4f} {1.90*tper+trf:.4f}n 0 {2.03*tper:.4f}n 0 {2.03*tper+trf:.4f}n {vdd:.4f} {2.90*tper:.4f}n {vdd:.4f} {2.90*tper+trf:.4f}n 0)
Xc1 clk_s clk_b vdd vss inv_2f_cust_pex
Xc2 clk_b clk_in vdd vss inv_2f_cust_pex
Xlath clk_in n4w lo lo lo q_out qh1 qh2 qh3 vdd vss lat_h_1f_quad_cust_pex
Clo q_out vss 1.2f
.tran {dt:.4f}n {3.15*tper:.4f}n uic
.measure tran td_r trig v(d_drv) val={vh:.4f} rise=1 td={1.02*tper:.4f}n targ v(q_out) val={vh:.4f} rise=1 td={1.02*tper:.4f}n
.measure tran td_f trig v(d_drv) val={vh:.4f} fall=1 td={2.02*tper:.4f}n targ v(q_out) val={vh:.4f} fall=1 td={2.02*tper:.4f}n
.measure tran q_pre  find v(q_out) at={0.95*tper:.4f}n
.measure tran q_hi   find v(q_out) at={1.88*tper:.4f}n
.measure tran q_hold find v(q_out) at={2.00*tper:.4f}n
.measure tran q_lo   find v(q_out) at={3.00*tper:.4f}n
.end
"""
        net_lk = hdr + "\n".join(subckts[k] for k in ("latq_l", "latq_h", "ks_gates")) + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
Vhi hi 0 {vdd:.4f}
Vlo lo 0 0
Xlatl lo lo lo lo lo p0 q1 q2 q3 vdd vss lat_l_1f_quad_cust_pex
Xn0 p0 hi hi n1 vdd vss nand3_1f
Xo1 n1 lo hi n2 vdd vss oai21_1f
Xa2 n2 hi lo n3 vdd vss aoi21_1f
Xo3 n3 lo hi n4 vdd vss oai21_1f
Xlath hi n4 lo lo lo q_out qh1 qh2 qh3 vdd vss lat_h_1f_quad_cust_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
    elif kind == "v6_stag_p1_lat":
        # Custom-macro staggered P1 stage: INVx6 -> p90 RC -> POP15_4 -> p75 RC -> COMP42_LATL_GDS!
        subs = get_subs(["inv2", "pop15", "c42_ll"])
        p15_ties = ["hi" if i <= 7 else "lo" for i in range(1, 15)]
        net_tran = hdr + subs + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vhi hi_s 0 {vdd:.4f}
Vlo lo_s 0 0
Xthi lo_s hi vdd vss inv_2f_cust_pex
Xtlo hi_s lo vdd vss inv_2f_cust_pex
Vx0 x0_raw 0 PWL(0 0 {1.06*tper:.4f}n 0 {1.06*tper+trf:.4f}n {vdd:.4f} {2.06*tper:.4f}n {vdd:.4f} {2.06*tper+trf:.4f}n 0)
Xd0a x0_raw x0_b vdd vss drv_inv6
Xd0b x0_b x0_drv vdd vss drv_inv6
Xw0  x0_drv x0_in vss wire_pi rval=909 cval=7.64f
Xp15 x0_in {' '.join(p15_ties)} b0 b1 b2 b3 vdd vss mirror1f_pop15_4_gds_pex
Cl0 b0 vss 1.5f
Cl1 b1 vss 1.5f
Cl2 b2 vss 1.5f
Xw3 b3 c42_x0 vss wire_pi rval=312 cval=1.43f
* COMP42_LATL_GDS is active-LOW transparent (CLK=0 transparent, closes on rising edge at 1.90T!):
Vclk clk_s 0 PWL(0 0 {1.90*tper:.4f}n 0 {1.90*tper+trf:.4f}n {vdd:.4f} {2.04*tper:.4f}n {vdd:.4f} {2.04*tper+trf:.4f}n 0 {2.90*tper:.4f}n 0 {2.90*tper+trf:.4f}n {vdd:.4f})
Xc1 clk_s clk_b vdd vss drv_inv6
Xc2 clk_b clk_in vdd vss drv_inv6
Xc42 clk_in c42_x0 lo lo lo lo q_out cq_o co_o vdd vss comp42_latl_gds_pex
Clq q_out vss 1.4f
Clc cq_o vss 1.0f
Clo co_o vss 1.0f
.tran {dt:.4f}n {3.15*tper:.4f}n uic
.measure tran td_r trig v(x0_drv) val={vh:.4f} rise=1 td={1.02*tper:.4f}n targ v(q_out) val={vh:.4f} rise=1 td={1.02*tper:.4f}n
.measure tran td_f trig v(x0_drv) val={vh:.4f} fall=1 td={2.02*tper:.4f}n targ v(q_out) val={vh:.4f} fall=1 td={2.02*tper:.4f}n
.measure tran q_pre  find v(q_out) at={0.95*tper:.4f}n
.measure tran q_hi   find v(q_out) at={1.88*tper:.4f}n
.measure tran q_hold find v(q_out) at={2.00*tper:.4f}n
.measure tran q_lo   find v(q_out) at={3.00*tper:.4f}n
.end
"""
        net_lk = hdr + "\n".join(subckts[k] for k in ("pop15", "c42_ll")) + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
Vhi hi 0 {vdd:.4f}
Vlo lo 0 0
Xp15 lo {' '.join(p15_ties)} b0 b1 b2 b3 vdd vss mirror1f_pop15_4_gds_pex
Xc42 lo b3 lo lo lo lo q_out cq_o co_o vdd vss comp42_latl_gds_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""
    else:  # v6_cslow2_acc: ultra-shallow C=2 C-slowed 1-FA24 acc stage: FA24_LATL -> p75 RC -> FA24_LATH!
        subs = get_subs(["inv2", "fa_ll", "fa_lh"])
        net_tran = hdr + subs + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vhi hi_s 0 {vdd:.4f}
Vlo lo_s 0 0
Xthi lo_s hi vdd vss inv_2f_cust_pex
Xtlo hi_s lo vdd vss inv_2f_cust_pex
Vx0 d_raw 0 PWL(0 0 {1.06*tper:.4f}n 0 {1.06*tper+trf:.4f}n {vdd:.4f} {2.06*tper:.4f}n {vdd:.4f} {2.06*tper+trf:.4f}n 0)
Xd1 d_raw d_b vdd vss inv_2f_cust_pex
Xd2 d_b d_drv vdd vss inv_2f_cust_pex
Xfa_a lo d_drv lo lo s1 c1 vdd vss fa24_latl_1f_cust_pex
Xw1 s1 s1w vss wire_pi rval=229 cval=0.35f
Vclk clk_s 0 PWL(0 {vdd:.4f} {1.90*tper:.4f}n {vdd:.4f} {1.90*tper+trf:.4f}n 0 {2.03*tper:.4f}n 0 {2.03*tper+trf:.4f}n {vdd:.4f} {2.90*tper:.4f}n {vdd:.4f} {2.90*tper+trf:.4f}n 0)
Xc1 clk_s clk_b vdd vss inv_2f_cust_pex
Xc2 clk_b clk_in vdd vss inv_2f_cust_pex
Xfa_b clk_in s1w lo lo q_out c2 vdd vss fa24_lath_1f_cust_pex
Clq q_out vss 1.2f
Clc c2 vss 1.0f
.tran {dt:.4f}n {3.15*tper:.4f}n uic
.measure tran td_r trig v(d_drv) val={vh:.4f} rise=1 td={1.02*tper:.4f}n targ v(q_out) val={vh:.4f} rise=1 td={1.02*tper:.4f}n
.measure tran td_f trig v(d_drv) val={vh:.4f} fall=1 td={2.02*tper:.4f}n targ v(q_out) val={vh:.4f} fall=1 td={2.02*tper:.4f}n
.measure tran q_pre  find v(q_out) at={0.95*tper:.4f}n
.measure tran q_hi   find v(q_out) at={1.88*tper:.4f}n
.measure tran q_hold find v(q_out) at={2.00*tper:.4f}n
.measure tran q_lo   find v(q_out) at={3.00*tper:.4f}n
.end
"""
        net_lk = hdr + "\n".join(subckts[k] for k in ("fa_ll", "fa_lh")) + f"""
Vdd vdd 0 {vdd:.4f}
Vss vss 0 0
Vsw sw 0 {vdd:.4f}
Vlo lo 0 0
Vhi hi 0 {vdd:.4f}
Xfa_a lo lo lo lo s1 c1 vdd vss fa24_latl_1f_cust_pex
Xfa_b hi s1 lo lo q_out c2 vdd vss fa24_lath_1f_cust_pex
.dc Vsw {vdd:.4f} {vdd:.4f} 0.1
.print dc i(Vdd)
.end
"""

    p_lk_pw = 0.0
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "t.sp"; p1.write_text(net_tran)
        r1 = subprocess.run(["ngspice", "-b", str(p1)], capture_output=True, text=True, timeout=90)
        if seed is None:
            p2 = Path(td) / "l.sp"; p2.write_text(net_lk)
            r2 = subprocess.run(["ngspice", "-b", str(p2)], capture_output=True, text=True, timeout=30)
            p_lk_pw = parse_dc_ivdd(r2.stdout) * vdd * 1e12

    m = {mm.group(1): float(mm.group(2)) for mm in re.finditer(r"^\s*([a-z0-9_]+)\s*=\s*([-+]?[0-9.eE+-]+)", r1.stdout, re.M)}
    td_r = m.get("td_r", -1.0) * 1e12
    td_f = m.get("td_f", -1.0) * 1e12
    ok = (
        td_r > 0 and td_f > 0 and
        m.get("q_pre", 9) < 0.22 * vdd and
        m.get("q_hi", 0) > 0.78 * vdd and
        m.get("q_hold", 0) > 0.78 * vdd and
        m.get("q_lo", 9) < 0.22 * vdd
    )
    return {"ok": ok, "td_ps": round(max(td_r, td_f), 2) if ok else -1.0, "p_leak_pw": round(p_lk_pw, 3)}


def run_mc_pt(args):
    kind, vt, tc, vdd, vn, vp, kt1, n_mc, subckts = args
    nom = sim_v6_circuit(kind, vdd, tc, vn, vp, kt1, subckts, seed=None)
    mc_d = []; mc_pass = 0
    for k in range(n_mc):
        r = sim_v6_circuit(kind, vdd, tc, vn, vp, kt1, subckts, seed=70000 + k * 61 + int(vdd * 1000))
        if r["ok"]:
            mc_pass += 1
            mc_d.append(r["td_ps"])
    if len(mc_d) >= 2:
        mu, sd = statistics.mean(mc_d), statistics.stdev(mc_d)
        mu3s = mu + 3.0 * sd
    elif len(mc_d) == 1:
        mu, sd, mu3s = mc_d[0], 0.0, mc_d[0]
    else:
        mu, sd, mu3s = -1.0, 0.0, -1.0
    return (kind, vt, tc, vdd), {
        "nom": nom, "mc_n": n_mc, "mc_pass": mc_pass,
        "mc_yield_pct": round(100.0 * mc_pass / max(1, n_mc), 1),
        "mc_mu_ps": round(mu, 1), "mc_sigma_ps": round(sd, 1), "mc_mu3s_ps": round(mu3s, 1),
    }


def main():
    t0 = time.perf_counter()
    prev = json.loads(PREV_MC_JSON.read_text())
    cal = prev["bsim4_pdk_calibration"]
    subckts = load_all_v6_subckts()

    vdds = [0.24, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.45, 0.50, 0.55, 0.63, 0.70]
    temps = [25.0, 55.0, 85.0]
    vts = ["RVT", "LVT", "SLVT"]
    kinds = ["adder_fa24_rca6", "adder_ks_pg", "v6_stag_p1_lat", "v6_cslow2_acc"]

    mc_cache_p = WORK / "exp5a_mc_grid.json"
    mc_only = ("--mc-only" in sys.argv)
    fix_ks = ("--fix-ks" in sys.argv)
    if fix_ks and mc_cache_p.exists():
        raw_mc = json.loads(mc_cache_p.read_text())
        mc_new = {}
        for kstr, val in raw_mc.items():
            k, vt, tc, v = kstr.split("|")
            mc_new[(k, vt, float(tc), float(v))] = val
        print("=== EXP 5A: RE-RUNNING ONLY adder_ks_pg (10 WORKERS) ===", flush=True)
        jobs = []
        for vt in vts:
            vn, vp, kt1 = cal[vt]["vth_n"], cal[vt]["vth_p"], cal[vt]["kt1"]
            for tc in temps:
                for v in vdds:
                    n_mc = 20 if tc == 55.0 else 0
                    jobs.append(("adder_ks_pg", vt, tc, v, vn, vp, kt1, n_mc, subckts))
        with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
            for k, val in ex.map(run_mc_pt, jobs):
                mc_new[k] = val
        mc_cache_p.write_text(json.dumps({f"{k[0]}|{k[1]}|{int(k[2])}|{k[3]:.2f}": v for k, v in mc_new.items()}, indent=2))
        print(f"  UPDATED {mc_cache_p} ({time.perf_counter()-t0:.1f}s)", flush=True)
        mc_only = True
    elif mc_cache_p.exists() and not mc_only:
        raw_mc = json.loads(mc_cache_p.read_text())
        mc_new = {}
        for kstr, val in raw_mc.items():
            k, vt, tc, v = kstr.split("|")
            mc_new[(k, vt, float(tc), float(v))] = val
        print(f"=== EXP 5A: REUSED {len(mc_new)} CACHED POST-PEX MC POINTS FROM {mc_cache_p} ===", flush=True)
    else:
        print("=== EXP 5A: POST-PEX NGSPICE SUB-VT MC (4 NEW V6 CIRCUITS, 10 WORKERS) ===", flush=True)
        jobs = []
        for kind in kinds:
            for vt in vts:
                vn, vp, kt1 = cal[vt]["vth_n"], cal[vt]["vth_p"], cal[vt]["kt1"]
                for tc in temps:
                    for v in vdds:
                        n_mc = 20 if tc == 55.0 else 0
                        jobs.append((kind, vt, tc, v, vn, vp, kt1, n_mc, subckts))

        mc_new = {}
        done = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
            for k, val in ex.map(run_mc_pt, jobs):
                mc_new[k] = val
                done += 1
                if done % 63 == 0 or done == len(jobs):
                    print(f"  MC progress: {done}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        mc_cache_p.write_text(json.dumps({f"{k[0]}|{k[1]}|{int(k[2])}|{k[3]:.2f}": v for k, v in mc_new.items()}, indent=2))
        print(f"  SAVED {mc_cache_p} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print("\n=== SUB-VT MC FUNCTIONAL YIELD & V_MIN (55C, N=20/pt) ===", flush=True)
    for kind in kinds:
        print(f"\n--- {kind} ---", flush=True)
        for vt in vts:
            parts = []
            for v in vdds:
                r = mc_new[(kind, vt, 55.0, v)]
                parts.append(f"{v:.2f}V:{r['mc_yield_pct']:3.0f}%({r['mc_mu3s_ps']/1000:.2f}ns)" if r["mc_yield_pct"] > 0 else f"{v:.2f}V:0%")
            print(f"  {vt:4s}: " + " | ".join(parts), flush=True)

    if mc_only:
        return

    # =========================================================================
    # PART B: COMPLETE FULL-CHIP POWER-BOUND MEP COMPARISON (REAL 3D .SPEF!)
    # =========================================================================
    opt = json.loads(OPT_JSON.read_text())
    w1_ref = next(m for m in opt["matrix_v5_phys_rcx_opt"] if m["name"] == "w1_v5_phys")
    lat_data = json.loads(LAT_JSON.read_text())
    fc_v5 = lat_data["fullchip_v5_phys_latch_real_2m"]
    deep = json.loads(DEEP_JSON.read_text())
    pmc = json.loads(PIPE_MC_JSON.read_text())

    e1 = json.loads((ITER_ROOT / "exp1_w1/exp1_w1_results.json").read_text())["w1_variants"]
    e3 = json.loads((ITER_ROOT / "exp3_rmsnorm_conv/exp3_rmsnorm_conv_results.json").read_text())["nonmatmul_v6"]
    e4 = json.loads((ITER_ROOT / "exp4a_custom_v6/exp4a_custom_v6_results.json").read_text())
    e4b_p = ITER_ROOT / "exp4b_polish/exp4b_polish_results.json"
    e4b = json.loads(e4b_p.read_text()) if e4b_p.exists() else {}
    nm3 = {r["name"]: r for r in e3}
    rr4 = {r["name"]: r for r in e4["row_rescale_v6_custom"]}
    w1_4 = e4["w1_v6_custom"]

    # Exact baseline full-chip energy breakdown @ 0.70V (from asap7_v5_phys_latch_results.json):
    #   Total = 4.550 nJ/B:
    #     unrolled_mirror1f (matrix) = 1.4312 nJ/B (raw SPEF; w1_v5_phys = 0.9591 pJ/cyc raw, 1.3127 pJ/cyc clk_eq!)
    #     row_rescale (167x)         = 0.8676 nJ/B (v5pl=862.32 pJ/B + 5.3 pJ/B misc)
    #     rmsnorm (132x)             = 0.9290 nJ/B (v5pl=914.35 pJ/B + 14.6 pJ/B subln)
    #     conv_mingru (36x)          = 0.5879 nJ/B
    #     other fixed blocks (relu2 0.0285, hash 0.0041, emb 0.0504, copy_gate 0.3317, exp 0.0026, sram 0.0032, rom 0.0003, top_wire 0.3138)
    #                                = 0.7346 nJ/B
    e_other_fixed = 0.7346
    a_other_fixed = fc_v5["die_area_mm2"] - (0.779 + 0.277 + 0.297 + 0.132)  # 0.881 mm2 (relu2+sram+copy+halos)
    plk0_w = fc_v5["leakage_mw_070v"] * 1e-3
    w1_ref_clkeq = w1_ref["spef_e_cyc_pj"] + 680 * 0.52e-3  # 1.3127 pJ/cyc (adds 0.52 fJ/TCFF idle clk!)

    # Helper to compute exact full-chip real-3D-SPEF parameters for any (w1, row_rescale, rmsnorm, conv_mingru) combo!
    def compose_chip(label, w1_r, rr_r, rn_r, cm_r, top_wire_ps, mc_stg, mc_grid_src, extra_e_nj=0.0):
        mat_e = 1.4312 * (w1_r["spef_e_cyc_pj"] / w1_ref["spef_e_cyc_pj"])
        w1_clkeq = w1_r.get("spef_e_cyc_clk_eq_pj", w1_ref_clkeq if w1_r is w1_ref else w1_r["spef_e_cyc_pj"])
        mat_e_clkeq = 1.4312 * (w1_clkeq / w1_ref["spef_e_cyc_pj"])
        mat_a = 0.779 * (w1_r["die_area_um2"] / w1_ref["die_area_um2"])
        rr_e = rr_r["total_chip_e_tok_pj_spef"] / 1000.0 + 0.0053
        rr_a = rr_r["total_chip_die_mm2_spef"] + 0.0016
        rn_e = rn_r["total_chip_e_tok_pj_spef"] / 1000.0 + 0.0146
        rn_a = rn_r["total_chip_die_mm2_spef"] + 0.0122
        cm_e = cm_r["total_chip_e_tok_pj_spef"] / 1000.0
        cm_a = cm_r["total_chip_die_mm2_spef"]
        e_070 = mat_e + rr_e + rn_e + cm_e + e_other_fixed + extra_e_nj
        e_070_clkeq = mat_e_clkeq + rr_e + rn_e + cm_e + e_other_fixed + extra_e_nj
        die_mm2 = mat_a + rr_a + rn_a + cm_a + a_other_fixed
        lk_mult = die_mm2 / fc_v5["die_area_mm2"]
        max_mac_ps = max(w1_r["spef_delay_ps"], rr_r["spef_delay_ps"], rn_r["spef_delay_ps"], cm_r["spef_delay_ps"])
        clk0_ps = max_mac_ps + top_wire_ps
        return {
            "label": label, "e_070_nj": round(e_070, 4), "e_070_clkeq_nj": round(e_070_clkeq, 4),
            "die_mm2": round(die_mm2, 3), "lk_mult": round(lk_mult, 3),
            "max_mac_ps": round(max_mac_ps, 1), "clk0_ps": round(clk0_ps, 1),
            "breakdown_nj": {
                "matrix_raw": round(mat_e, 4), "matrix_clkeq": round(mat_e_clkeq, 4),
                "row_rescale": round(rr_e, 4), "rmsnorm": round(rn_e, 4),
                "conv_mingru": round(cm_e, 4), "other_wire": round(e_other_fixed + extra_e_nj, 4),
            },
            "macro_delays_ps": {
                "w1": w1_r["spef_delay_ps"], "row_rescale": rr_r["spef_delay_ps"],
                "rmsnorm": rn_r["spef_delay_ps"], "conv_mingru": cm_r["spef_delay_ps"],
            },
            "mc_stg": mc_stg, "mc_grid_src": mc_grid_src,
        }

    # Build unified MC lookup grid (string keys `stg|vt|tc|vdd`)
    unified_grid = {}
    unified_grid.update(deep["mc_grid"])
    unified_grid.update(pmc["mc_grid"])
    for (k, vt, tc, v), val in mc_new.items():
        unified_grid[f"{k}|{vt}|{int(tc)}|{v:.2f}"] = val

    # Baseline v5_phys_latch blocks for reference row
    v5_nm = {r["name"]: r for r in lat_data["nonmatmul_v5_phys_latch"]}
    rr_q66 = rr4["blk_row_rescale_v6_quad_66"]
    rn_cs = nm3["blk_rmsnorm_v6_cs_lat2p"]
    rn_qf = e4["rmsnorm_v6_custom"]
    cm_cs = e4b.get("blk_conv_mingru_v6_quad_cs", nm3["blk_conv_mingru_v6_cs_lat2p"])
    cm_dp = nm3["blk_conv_mingru_v6_deep_p2"]
    w1_tight = e4b.get("w1_v6_tight_stag_tcff", w1_4["w1_v6_macro_stag_p1_tcff"])

    chips = [
        compose_chip("V5_baseline_latch",     w1_ref, v5_nm["blk_row_rescale_32_v5pl"], v5_nm["blk_rmsnorm_lane32_v5pl"], v5_nm["blk_conv_mingru_ch16_v5pl"], 380.0, "matrix_488t",    "deep"),
        compose_chip("V6_P0_minE_v5w1_v6nm",  w1_ref, rr_q66, rn_cs, cm_cs, 300.0, "matrix_488t",    "deep"),
        compose_chip("V6_P1_tight_stag_tcff", w1_tight, rr_q66, rn_qf, cm_cs, 280.0, "matrix_488t",    "deep"),
        compose_chip("V6_P1_stag_fa24_tcff",  e1["w1_stag_p1_tcff"], rr_q66, rn_qf, cm_cs, 280.0, "matrix_488t", "deep"),
        compose_chip("V6_P1_custom_lat2p",    w1_4["w1_v6_custom_stag_p1_lat2p"], rr_q66, rn_qf, cm_cs, 280.0, "v6_stag_p1_lat", "new"),
        compose_chip("V6_P2_stag_tcff",       e1["w1_stag_p2_tcff"],              rr_q66, rn_qf, cm_dp, 220.0, "P2_mat_320t",    "pmc"),
        compose_chip("V6_P2_custom_lat2p",    w1_4["w1_v6_custom_p2_lat2p"],      rr_q66, rn_qf, cm_dp, 220.0, "P2_mat_320t",    "pmc"),
        compose_chip("V6_P3_cslow2_tcff",     e1["w1_cslow2_p3_tcff"],            rr_q66, rn_qf, cm_dp, 180.0, "v6_cslow2_acc",  "new"),
        compose_chip("V6_P3_cslow2_lat4p",    e1["w1_cslow2_p3_lat4p"],           rr_q66, rn_qf, cm_dp, 180.0, "v6_cslow2_acc",  "new", extra_e_nj=0.10),
    ]

    vt_flavors = [
        ("RVT",              "RVT",  [(1.00, "RVT")]),
        ("LVT",              "LVT",  [(1.00, "LVT")]),
        ("SLVT",             "SLVT", [(1.00, "SLVT")]),
        ("Mix_LVT15_RVT85",  "LVT",  [(0.15, "LVT"),  (0.85, "RVT")]),
        ("Mix_SLVT15_LVT85", "SLVT", [(0.15, "SLVT"), (0.85, "LVT")]),
        ("Mix_SLVT15_Mix",   "SLVT", [(0.15, "SLVT"), (0.30, "LVT"), (0.55, "RVT")]),
    ]

    print("\n=== EXP 5B: FULL-CHIP REAL 3D .SPEF SUMMARY @ 0.70V ===", flush=True)
    for ch in chips:
        print(
            f"  {ch['label']:22s}: E_raw={ch['e_070_nj']:.3f} (clk_eq={ch['e_070_clkeq_nj']:.3f}) nJ/B | die={ch['die_mm2']:.3f} mm2 | "
            f"max_mac={ch['max_mac_ps']:6.1f}ps -> clk0={ch['clk0_ps']:6.1f}ps ({1e6/ch['clk0_ps']/4:5.1f} MB/s) | "
            f"bkdn={ch['breakdown_nj']}",
            flush=True,
        )

    mep_table = {}
    for ch in chips:
        stg = ch["mc_stg"]
        ref_s = unified_grid[f"{stg}|RVT|25|0.70"]["nom"]
        mep_table[ch["label"]] = {
            **{k: ch[k] for k in ("e_070_nj", "e_070_clkeq_nj", "die_mm2", "max_mac_ps", "clk0_ps", "breakdown_nj", "macro_delays_ps", "mc_stg")},
            "meps": {},
            "meps_clkeq": {},
        }
        for vlabel, spd_vt, lk_mix in vt_flavors:
            mep_table[ch["label"]]["meps"][vlabel] = {}
            mep_table[ch["label"]]["meps_clkeq"][vlabel] = {}
            for tc in (25, 55, 85):
                cands_raw, cands_eq = [], []
                for v in vdds:
                    k_spd = f"{stg}|{spd_vt}|{tc}|{v:.2f}"
                    k_55 = f"{stg}|{spd_vt}|55|{v:.2f}"
                    if k_spd not in unified_grid or k_55 not in unified_grid:
                        continue
                    rn = unified_grid[k_spd]["nom"]
                    r55 = unified_grid[k_55]
                    ok_all = rn["ok"] and r55["mc_yield_pct"] >= 95.0 and r55["mc_mu3s_ps"] > 0
                    min_y = r55["mc_yield_pct"]
                    for frac, lvt in lk_mix:
                        lk55 = f"{stg}|{lvt}|55|{v:.2f}"
                        if lk55 not in unified_grid or unified_grid[lk55]["mc_yield_pct"] < 95.0:
                            ok_all = False
                        else:
                            min_y = min(min_y, unified_grid[lk55]["mc_yield_pct"])
                    if not ok_all:
                        continue
                    mcm = r55["mc_mu3s_ps"] / max(1.0, r55["nom"]["td_ps"])
                    clk_nom = ch["clk0_ps"] * (rn["td_ps"] / ref_s["td_ps"])
                    tput_mc = ((1e6 / clk_nom) / 4.0) / mcm
                    lk_ratio = sum(frac * (unified_grid[f"{stg}|{lvt}|{tc}|{v:.2f}"]["nom"]["p_leak_pw"] / ref_s["p_leak_pw"]) for frac, lvt in lk_mix)
                    p_lk = plk0_w * ch["lk_mult"] * lk_ratio
                    e_lk = (p_lk / (tput_mc * 1e6)) * 1e9
                    for e0_base, bucket in ((ch["e_070_nj"], cands_raw), (ch["e_070_clkeq_nj"], cands_eq)):
                        e_dyn = e0_base * ((v / 0.70) ** 2) * (1.03 if v < 0.45 else 1.0)
                        e_tot = e_dyn + e_lk
                        p_mw = (e_dyn * 1e-9 * tput_mc * 1e6 + p_lk) * 1e3
                        bucket.append({
                            "vdd": v, "yield": min_y, "e_tot_nj": round(e_tot, 3),
                            "e_dyn_nj": round(e_dyn, 3), "e_lk_nj": round(e_lk, 3),
                            "lk_pct": round(100.0 * e_lk / e_tot, 1),
                            "tput_mc_mbs": round(tput_mc, 1), "p_mw": round(p_mw, 1),
                        })
                if cands_raw:
                    mep_table[ch["label"]]["meps"][vlabel][str(tc)] = min(cands_raw, key=lambda x: x["e_tot_nj"])
                    mep_table[ch["label"]]["meps_clkeq"][vlabel][str(tc)] = min(cands_eq, key=lambda x: x["e_tot_nj"])

    print("\n=== EXP 5C: COMPLETE POWER-BOUND MEP COMPARISON (RAW SPEF + CLK-EQ, POST-PEX MC mu+3sigma) ===", flush=True)
    for vlabel, _, _ in vt_flavors:
        print(f"\n--- {vlabel} ---", flush=True)
        for tk in ("25", "55", "85"):
            rows = []
            for ch in chips:
                m = mep_table[ch["label"]]["meps"][vlabel].get(tk)
                meq = mep_table[ch["label"]]["meps_clkeq"][vlabel].get(tk)
                if m:
                    rows.append(
                        f"{ch['label']:22s}: V={m['vdd']:.2f}V E_raw={m['e_tot_nj']:.3f} (clk_eq={meq['e_tot_nj']:.3f}@{meq['vdd']:.2f}V) nJ/B "
                        f"[dyn={m['e_dyn_nj']:.2f}+lk={m['e_lk_nj']:.2f}, lk{m['lk_pct']:2.0f}%] "
                        f"Tput={m['tput_mc_mbs']:5.1f}MB/s P={m['p_mw']:5.1f}mW"
                    )
            print(f"  [{tk}C]\n    " + "\n    ".join(rows), flush=True)

    out = {
        "mc_new_v6_grid": {f"{k[0]}|{k[1]}|{int(k[2])}|{k[3]:.2f}": v for k, v in mc_new.items()},
        "fullchip_mep_comparison": mep_table,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    out_p = WORK / "exp5_subvt_mc_and_mep_results.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED {out_p} (wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
