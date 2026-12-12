#!/usr/bin/env python3
"""Experiment 3 (Missions #2 & #4): Carry-Save sum_sq Recurrence + Cross-Token Overlap in blk_rmsnorm,
AND Carry-Save 8-Tap Conv + Fused (1-z)h Recurrence + Deep Pipelining in blk_conv_mingru!

All 4 blocks verified 100% bit-exact (0/200 errors in iverilog vs original v4 behavioral RTL),
hardened through OpenROAD TritonRoute (DRC=0) + OpenRCX 3D .spef:
  1. blk_rmsnorm_v6_cs_lat2p    : Carry-Save SQ12 (4-bit carry gen, ZERO 24-bit CPAs!) + unified FA24_1F Dadda +
                                  Carry-Save sum_sq recurrence (sq_S_acc, sq_C_acc, ~240ps loop!) +
                                  external single 26b CPA overlapped with Token t+1 + shared fs11 Booth-4 quant!
  2. blk_rmsnorm_v6_deep_p2     : Deeper 2.5-cycle 2-phase latch rmsnorm matching ~500ps w1_stag_p2!
  3. blk_conv_mingru_v6_cs_lat2p: 12-bit truncated Carry-Save 8-tap conv FA24_1F Dadda (eliminates 28x 19b CPAs!) +
                                  Carry-Save fused hp + BOOTH4(dv12, z12) (eliminates 4x 24b CPAs!) + 2-phase latches!
  4. blk_conv_mingru_v6_deep_p2 : Deeper 2.5-cycle 2-phase latch conv_mingru (4 balanced half-stages, TDM-4 interleaved
                                  (1-z)h loop) targeting ~480-520ps!
"""
import collections
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/matt/eda/unrolled_v3_2m_v5_pipe_iter")
sys.path.insert(0, "/home/matt/compression/asic_unrolled_v3_2m")
from sweep_wallace_cse_sparsity_asap7 import (
    ASAP7_ALL_LIBS,
    ASAP7_COMB_LIB,
    ASAP7_RC,
    ASAP7_SC_LEF,
    ASAP7_SEQ_LIB,
    ASAP7_TECH_LEF,
    OR_BIN,
    SIM_COMB_V,
)
from gen_and_harden_nonmatmul_tdm4 import (
    MEM_DIR,
    emit_rom_case,
    read_mem_signed,
    read_mem_unsigned,
    sv_lit_signed,
)
from run_v4_cellonly_full import gen_v4_cellonly_nm_rtl
from run_v5_transistor_fullchip import SIM_SEQ_BEHAV
from run_v5_phys_tritonroute_rcx import (
    RCX_RULES,
    SAFE_TRACKS_TCL,
    V5P_LEF,
    V5P_LIB,
    _count_drc,
    _parse_timing_power,
)
from run_v5_phys_timing_area_opt import _emit_fa24_1f_dadda
from exp2_lowv_adders_fusion import emit_latch_bus, _emit_booth4_dadda_split

PHYS_LIB_DIR = Path("/home/matt/eda/unrolled_v3_2m_v5_gds/phys_libs")
V5P_BEHAV = PHYS_LIB_DIR / "v5_phys_gds_ASAP7_behav.v"
LAT_LEF = PHYS_LIB_DIR / "v5_phys_latch_ASAP7.lef"
LAT_LIB = PHYS_LIB_DIR / "v5_phys_latch_ASAP7.lib"
LAT_BEHAV = PHYS_LIB_DIR / "v5_phys_latch_ASAP7_behav.v"

WORK = Path("/home/matt/eda/unrolled_v3_2m_v5_pipe_iter/exp3_rmsnorm_conv")
SAFE_TRACKS = WORK / "make_tracks_safe.tcl"


# =============================================================================
# 1. CARRY-SAVE SQ12 (ZERO 24-BIT CPA! ONLY 4-BIT CARRY OUT -> 100% BIT-EXACT!)
# =============================================================================
def _emit_sq12_cs(lines: list[str], prefix: str, a_sig: str) -> tuple[str, str, str]:
    """Emit folded 12-bit squarer in Carry-Save: returns (wa20[19:0], wb20[19:0], c4_out)
    such that wa20 + wb20 + c4_out == (a * a)[23:4] BIT-EXACTLY with ZERO 24-bit CPA!
    """
    sq_cols = collections.defaultdict(list)
    for i in range(12):
        sq_cols[2 * i].append(f"{a_sig}[{i}]")
        for j in range(i + 1, 12):
            pn = f"{prefix}_pp_{i}_{j}"
            lines.append(f"  wire {pn} = {a_sig}[{i}] & {a_sig}[{j}];")
            sq_cols[i + j + 1].append(pn)
    wl, a_ex, b_ex, _ = _emit_fa24_1f_dadda(sq_cols, 24, f"{prefix}_d")
    wa, wb, c4 = f"{prefix}_wa", f"{prefix}_wb", f"{prefix}_c4"
    lines += wl + [
        f"  wire [23:0] {wa} = {a_ex};",
        f"  wire [23:0] {wb} = {b_ex};",
        f"  wire [4:0] {prefix}_lo = {{1'b0, {wa}[3:0]}} + {{1'b0, {wb}[3:0]}};",
        f"  wire {c4} = {prefix}_lo[4];",
    ]
    return f"{wa}[23:4]", f"{wb}[23:4]", c4


def _emit_cs_2level_fa24_acc(
    lines: list[str], prefix: str, nbits: int, a_sig: str, b_sig: str, s_fb: str, c_fb: str
) -> tuple[str, str]:
    """2-level self-dual FA24_1F Carry-Save 4:2 accumulator (182 ps vs 346 ps COMP42!):
    Computes (ns[nbits-1:0], nc[nbits-1:0]) such that ns + (nc<<1) == a + b + s_fb + c_fb (mod 2^nbits)!
    """
    lines += [
        f"  wire [{nbits-1}:0] {prefix}_s1n, {prefix}_co1n, {prefix}_ns, {prefix}_nc;",
    ]
    for b in range(nbits):
        lines.append(
            f"  FA24_1F_CUST u_{prefix}_f1_{b} (.A({a_sig}[{b}]), .B({b_sig}[{b}]), .CI({s_fb}[{b}]), "
            f".SN({prefix}_s1n[{b}]), .CON({prefix}_co1n[{b}]));"
        )
    for b in range(nbits):
        co_prev = "1'b1" if b == 0 else f"{prefix}_co1n[{b-1}]"
        cf_n = f"{prefix}_cfn_{b}"
        lines.append(f"  wire {cf_n}; INV_1F_CUST u_{prefix}_ci_{b} (.A({c_fb}[{b}]), .Y({cf_n}));")
        lines.append(
            f"  FA24_1F_CUST u_{prefix}_f2_{b} (.A({prefix}_s1n[{b}]), .B({co_prev}), .CI({cf_n}), "
            f".SN({prefix}_ns[{b}]), .CON({prefix}_nc[{b}]));"
        )
    lines.append(f"  wire [{nbits-1}:0] {prefix}_nc_sh = {{{prefix}_nc[{nbits-2}:0], 1'b0}};")
    return f"{prefix}_ns", f"{prefix}_nc_sh"


# =============================================================================
# 2. GENERATE blk_rmsnorm_v6 (CARRY-SAVE sum_sq LOOP + CROSS-TOKEN OVERLAP!)
# =============================================================================
def gen_rmsnorm_v6_variants(rtl_dir: Path) -> list[dict]:
    rtl_dir.mkdir(parents=True, exist_ok=True)
    rmsw = read_mem_signed(MEM_DIR / "rmsnorm_q5_11.mem", 16)
    specs = []

    for variant_nm, deep in [("blk_rmsnorm_v6_cs_lat2p", False), ("blk_rmsnorm_v6_deep_p2", True)]:
        lines = [
            "`timescale 1ns/1ps",
            f"module {variant_nm} (",
            "  input wire clk, input wire rst_n, input wire [1:0] phase,",
            "  input wire [11:0] fused_scale_q, input wire [8*10-1:0] x_in_8,",
            "  output wire [25:0] sq_sum_acc, output wire [8*4-1:0] a4_out_8, output wire [15:0] amax_acc",
            ");",
            "  wire [15:0] ax [0:7]; wire [7:0] xw_sgn;",
        ]
        # Stage 1: 8x Carry-Save SQ12 (ZERO 24-bit CPAs!) + 8x xi*w!
        sq_all_cols = collections.defaultdict(list)
        for i in range(8):
            w = [max(-128, min(127, (rmsw[i + 8 * p] + 128) >> 8)) for p in range(4)]
            lines += [
                f"  reg signed [7:0] w_{i};",
                "  always @(*) case (phase)",
                f"    2'd0: w_{i} = {sv_lit_signed(w[0], 8)}; 2'd1: w_{i} = {sv_lit_signed(w[1], 8)}; "
                f"2'd2: w_{i} = {sv_lit_signed(w[2], 8)}; default: w_{i} = {sv_lit_signed(w[3], 8)};",
                "  endcase",
                f"  wire signed [9:0] xi_{i} = x_in_8[{i*10+9}:{i*10}];",
                f"  wire [11:0] xabs_{i} = {{2'b0, xi_{i}[9] ? (-xi_{i}) : xi_{i}}};",
            ]
            wa20, wb20, c4 = _emit_sq12_cs(lines, f"sq{i}", f"xabs_{i}")
            lines += [
                f"  wire [19:0] sqa_{i} = {wa20}; wire [19:0] sqb_{i} = {wb20};",
                f"  wire signed [17:0] xw_{i} = xi_{i} * w_{i};",
                f"  assign xw_sgn[{i}] = xw_{i}[17];",
                f"  assign ax[{i}] = xw_{i}[17] ? (-xw_{i}[17:2]) : xw_{i}[17:2];",
            ]
            for b in range(20):
                sq_all_cols[b].append(f"sqa_{i}[{b}]")
                sq_all_cols[b].append(f"sqb_{i}[{b}]")
            sq_all_cols[0].append(c4)

        if not deep:
            # --- 2.0-cycle 2-phase latch architecture (blk_rmsnorm_v6_cs_lat2p) ---
            # Stage 1 (clk=0 -> LAT_L):
            #   - 8x SQ12_CS -> unified 23-bit FA24_1F Dadda tree -> JUST 2 vectors (sq_ts[22:0], sq_tc[22:0])!
            #     (46 bits latched instead of 84 bits of sq01..sq67 -> almost HALF the pipeline latches AND ZERO CPAs!)
            #   - 4x pairwise maxes (mx01..mx67)
            wl, sa_ex, sb_ex, _ = _emit_fa24_1f_dadda(sq_all_cols, 23, "sqtot")
            lines += wl + [
                f"  wire [22:0] sq_ts = {sa_ex};",
                f"  wire [22:0] sq_tc = {sb_ex};",
                "  wire [15:0] mx01 = (ax[0] > ax[1]) ? ax[0] : ax[1];",
                "  wire [15:0] mx23 = (ax[2] > ax[3]) ? ax[2] : ax[3];",
                "  wire [15:0] mx45 = (ax[4] > ax[5]) ? ax[4] : ax[5];",
                "  wire [15:0] mx67 = (ax[6] > ax[7]) ? ax[6] : ax[7];",
                "  wire [22:0] sq_ts_l, sq_tc_l;",
                "  wire [15:0] mx01_l, mx23_l, mx45_l, mx67_l;",
                "  wire [7:0] xw_sgn_l; wire [10:0] fs11_l; wire [1:0] phase_l;",
            ]
            d1, q1 = [], []
            for b in range(23):
                d1.append(f"sq_ts[{b}]"); q1.append(f"sq_ts_l[{b}]")
                d1.append(f"sq_tc[{b}]"); q1.append(f"sq_tc_l[{b}]")
            for nm in ("mx01", "mx23", "mx45", "mx67"):
                for b in range(16):
                    d1.append(f"{nm}[{b}]"); q1.append(f"{nm}_l[{b}]")
            for i in range(8):
                lines.append(f"  wire [9:0] ax10_{i} = ax[{i}][11:2]; wire [9:0] ax10_l_{i};")
                for b in range(10):
                    d1.append(f"ax10_{i}[{b}]"); q1.append(f"ax10_l_{i}[{b}]")
            for b in range(8):
                d1.append(f"xw_sgn[{b}]"); q1.append(f"xw_sgn_l[{b}]")
            for b in range(11):
                d1.append(f"fused_scale_q[{b+1}]"); q1.append(f"fs11_l[{b}]")
            for b in range(2):
                d1.append(f"phase[{b}]"); q1.append(f"phase_l[{b}]")
            emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "rn_l1", d1, q1)

            # Stage 2 (clk=1 -> LAT_H):
            #   A. Carry-Save sum_sq recurrence loop (~240 ps!): (sq_ts_l, sq_tc_l) + (sq_S_fb, sq_C_fb) -> (sq_S_h, sq_C_h)
            #      -> feeds LAT_L_fb for next cycle! (ZERO CPA IN THE RECURRENCE LOOP!!)
            #   B. amax tree -> am_h -> LAT_L_fb!
            #   C. Shared fs11_l Booth-4 recoding (ONCE for all 8 lanes!) + 8x BOOTH4 Dadda -> (wa, wb) latched on LAT_H!
            lines += [
                "  wire [25:0] sq_s_h, sq_c_h, sq_s_fb, sq_c_fb;",
                "  wire [15:0] am_h, am_fb;",
                "  wire ph_z = (phase_l == 2'd0);",
                "  wire [25:0] sfb_m = ph_z ? 26'd0 : sq_s_fb;",
                "  wire [25:0] cfb_m = ph_z ? 26'd0 : sq_c_fb;",
                "  wire [25:0] ts26 = {3'd0, sq_ts_l}; wire [25:0] tc26 = {3'd0, sq_tc_l};",
            ]
            ns_sig, nc_sig = _emit_cs_2level_fa24_acc(lines, "sqacc", 26, "ts26", "tc26", "sfb_m", "cfb_m")
            lines += [
                "  wire [15:0] mx03 = (mx01_l > mx23_l) ? mx01_l : mx23_l;",
                "  wire [15:0] mx47 = (mx45_l > mx67_l) ? mx45_l : mx67_l;",
                "  wire [15:0] mx_all = (mx03 > mx47) ? mx03 : mx47;",
                "  wire [15:0] m_base = ph_z ? 16'd0 : am_fb;",
                "  wire [15:0] m_c = (mx_all > m_base) ? mx_all : m_base;",
            ]
            # Shared fs11_l Booth-4 encoder (ONCE across all 8 lanes -> 8x lower fanout & saves 7 encoders!)
            lines.append("  wire [11:0] fs12_sh = {1'b0, fs11_l};")
            for k in range(6):
                bm1 = "1'b0" if k == 0 else f"fs12_sh[{2*k-1}]"
                b0, b1 = f"fs12_sh[{2*k}]", f"fs12_sh[{2*k+1}]"
                lines += [
                    f"  wire fsh_neg_{k} = {b1};",
                    f"  wire fsh_negb_{k}; INV_2F_CUST u_fsh_nb_{k} (.A(fsh_neg_{k}), .Y(fsh_negb_{k}));",
                    f"  wire fsh_one_{k} = {b0} ^ {bm1};",
                    f"  wire fsh_two_{k} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
                ]
            d2, q2 = [], []
            for i in range(8):
                lines.append(f"  wire signed [11:0] ax12_l_{i} = {{2'b0, ax10_l_{i}}};")
                wa, wb = _emit_booth4_dadda_split(lines, f"qm{i}", f"ax12_l_{i}", "fs12_sh", b_shared_prefix="fsh")
                lines.append(f"  wire [20:0] qwa_h_{i}, qwb_h_{i};")
                # Only bits [20:0] affect qm[20:13] (throws away unused top 3 bits!)
                for b in range(21):
                    d2.append(f"{wa}[{b}]"); q2.append(f"qwa_h_{i}[{b}]")
                    d2.append(f"{wb}[{b}]"); q2.append(f"qwb_h_{i}[{b}]")
            lines.append("  wire [7:0] xw_sgn_h;")
            for b in range(8):
                d2.append(f"xw_sgn_l[{b}]"); q2.append(f"xw_sgn_h[{b}]")
            for b in range(26):
                d2.append(f"{ns_sig}[{b}]"); q2.append(f"sq_s_h[{b}]")
                d2.append(f"{nc_sig}[{b}]"); q2.append(f"sq_c_h[{b}]")
            for b in range(16):
                d2.append(f"m_c[{b}]"); q2.append(f"am_h[{b}]")
            emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "rn_h2", d2, q2)

            # Fast 2-phase feedback latches (LAT_L_fb) for Carry-Save (sq_S, sq_C) & amax!
            d_fb = [f"sq_s_h[{b}]" for b in range(26)] + [f"sq_c_h[{b}]" for b in range(26)] + [f"am_h[{b}]" for b in range(16)]
            q_fb = [f"sq_s_fb[{b}]" for b in range(26)] + [f"sq_c_fb[{b}]" for b in range(26)] + [f"am_fb[{b}]" for b in range(16)]
            emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "rn_lfb", d_fb, q_fb)

            # Stage 3 (clk=0 -> LAT_L_out): OUTSIDE THE LOOP!
            #   - Single external 26-bit CPA: sq_sum_c = sq_s_h + sq_c_h (overlapped with Token t+1's SQ12!)
            #   - 8x 21-bit CPA + quantize -> a4_out_8!
            d3, q3 = [], []
            lines.append("  wire [25:0] sq_sum_ext = sq_s_h + sq_c_h;")
            for b in range(26):
                d3.append(f"sq_sum_ext[{b}]"); q3.append(f"sq_sum_acc[{b}]")
            for b in range(16):
                d3.append(f"am_h[{b}]"); q3.append(f"amax_acc[{b}]")
            for i in range(8):
                lines += [
                    f"  wire [20:0] qm_f_{i} = qwa_h_{i} + qwb_h_{i};",
                    f"  wire [2:0] qmag_{i} = (qm_f_{i}[20:13] > 8'd7) ? 3'd7 : qm_f_{i}[15:13];",
                    f"  wire signed [3:0] q4_{i} = xw_sgn_h[{i}] ? (-$signed({{1'b0, qmag_{i}}})) : $signed({{1'b0, qmag_{i}}});",
                ]
                for b in range(4):
                    d3.append(f"q4_{i}[{b}]"); q3.append(f"a4_out_8[{i*4+b}]")
            emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "rn_l3", d3, q3)
            lat_mode = "2.0cyc"
        else:
            # --- Deeper 2.5-cycle 2-phase latch architecture (blk_rmsnorm_v6_deep_p2, ~500ps target!) ---
            # Split Stage 1 into:
            #   Stage 1a (LAT_L): 8x SQ12_CS (in Carry-Save!) + 8x xi*w!
            #   Stage 1b (LAT_H): Unified 23-bit SQ Dadda + 4x pairwise maxes + shared fs11 Booth-4 recoding!
            #   Stage 2a (LAT_L): Carry-Save sum_sq loop (sq_S, sq_C -> LAT_L_acc -> LAT_H_fb!) + amax + BOOTH4 Dadda!
            #   Stage 2b (LAT_H): External single 26-bit CPA + 8x 21-bit quant CPA -> outputs!
            # Wait: reduce each PAIR of SQ12_CS to 2 vectors (4 pairs instead of 8 -> half latches!) in Stage 1a?
            # Actually latching 8x20x2 = 320 bits is only 160 dual latches, and keeps Stage 1a super fast (~380ps)!
            d1, q1 = [], []
            for i in range(8):
                lines.append(f"  wire [19:0] sqa_l_{i}, sqb_l_{i}; wire c4_l_{i}; wire [15:0] ax_l_{i};")
                for b in range(20):
                    d1.append(f"sqa_{i}[{b}]"); q1.append(f"sqa_l_{i}[{b}]")
                    d1.append(f"sqb_{i}[{b}]"); q1.append(f"sqb_l_{i}[{b}]")
                d1.append(f"sq{i}_c4"); q1.append(f"c4_l_{i}")
                for b in range(16):
                    d1.append(f"ax[{i}][{b}]"); q1.append(f"ax_l_{i}[{b}]")
            lines.append("  wire [7:0] xw_sgn_l1; wire [10:0] fs11_l1; wire [1:0] phase_l1;")
            for b in range(8):
                d1.append(f"xw_sgn[{b}]"); q1.append(f"xw_sgn_l1[{b}]")
            for b in range(11):
                d1.append(f"fused_scale_q[{b+1}]"); q1.append(f"fs11_l1[{b}]")
            for b in range(2):
                d1.append(f"phase[{b}]"); q1.append(f"phase_l1[{b}]")
            emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "dp_l1", d1, q1)

            # Stage 1b (LAT_H): Unified 23-bit SQ Dadda + 8-way max tree!
            sq_l_cols = collections.defaultdict(list)
            for i in range(8):
                for b in range(20):
                    sq_l_cols[b].append(f"sqa_l_{i}[{b}]")
                    sq_l_cols[b].append(f"sqb_l_{i}[{b}]")
                sq_l_cols[0].append(f"c4_l_{i}")
            wl, sa_ex, sb_ex, _ = _emit_fa24_1f_dadda(sq_l_cols, 23, "dsqtot")
            lines += wl + [
                f"  wire [22:0] sq_ts = {sa_ex}; wire [22:0] sq_tc = {sb_ex};",
                "  wire [15:0] mx01 = (ax_l_0 > ax_l_1) ? ax_l_0 : ax_l_1;",
                "  wire [15:0] mx23 = (ax_l_2 > ax_l_3) ? ax_l_2 : ax_l_3;",
                "  wire [15:0] mx45 = (ax_l_4 > ax_l_5) ? ax_l_4 : ax_l_5;",
                "  wire [15:0] mx67 = (ax_l_6 > ax_l_7) ? ax_l_6 : ax_l_7;",
                "  wire [15:0] mx03 = (mx01 > mx23) ? mx01 : mx23;",
                "  wire [15:0] mx47 = (mx45 > mx67) ? mx45 : mx67;",
                "  wire [15:0] mx_all = (mx03 > mx47) ? mx03 : mx47;",
                "  wire [22:0] sq_ts_h, sq_tc_h; wire [15:0] mx_all_h;",
                "  wire [7:0] xw_sgn_h2; wire [10:0] fs11_h2; wire [1:0] phase_h2;",
            ]
            d2, q2 = [], []
            for b in range(23):
                d2.append(f"sq_ts[{b}]"); q2.append(f"sq_ts_h[{b}]")
                d2.append(f"sq_tc[{b}]"); q2.append(f"sq_tc_h[{b}]")
            for b in range(16):
                d2.append(f"mx_all[{b}]"); q2.append(f"mx_all_h[{b}]")
            for i in range(8):
                lines.append(f"  wire [9:0] ax10_h2_{i};")
                for b in range(10):
                    d2.append(f"ax_l_{i}[{b+2}]"); q2.append(f"ax10_h2_{i}[{b}]")
            for b in range(8):
                d2.append(f"xw_sgn_l1[{b}]"); q2.append(f"xw_sgn_h2[{b}]")
            for b in range(11):
                d2.append(f"fs11_l1[{b}]"); q2.append(f"fs11_h2[{b}]")
            for b in range(2):
                d2.append(f"phase_l1[{b}]"); q2.append(f"phase_h2[{b}]")
            emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "dp_h2", d2, q2)

            # Stage 2a (LAT_L): Carry-Save sum_sq recurrence (LAT_L -> LAT_H_fb) + amax + shared BOOTH4 Dadda!
            lines += [
                "  wire [25:0] sq_s_l3, sq_c_l3, sq_s_fb, sq_c_fb;",
                "  wire [15:0] am_l3, am_fb;",
                "  wire ph_z = (phase_h2 == 2'd0);",
                "  wire [25:0] sfb_m = ph_z ? 26'd0 : sq_s_fb;",
                "  wire [25:0] cfb_m = ph_z ? 26'd0 : sq_c_fb;",
                "  wire [25:0] ts26 = {3'd0, sq_ts_h}; wire [25:0] tc26 = {3'd0, sq_tc_h};",
            ]
            ns_sig, nc_sig = _emit_cs_2level_fa24_acc(lines, "sqacc", 26, "ts26", "tc26", "sfb_m", "cfb_m")
            lines += [
                "  wire [15:0] m_base = ph_z ? 16'd0 : am_fb;",
                "  wire [15:0] m_c = (mx_all_h > m_base) ? mx_all_h : m_base;",
                "  wire [11:0] fs12_sh = {1'b0, fs11_h2};",
            ]
            for k in range(6):
                bm1 = "1'b0" if k == 0 else f"fs12_sh[{2*k-1}]"
                b0, b1 = f"fs12_sh[{2*k}]", f"fs12_sh[{2*k+1}]"
                lines += [
                    f"  wire fsh_neg_{k} = {b1};",
                    f"  wire fsh_negb_{k}; INV_2F_CUST u_fsh_nb_{k} (.A(fsh_neg_{k}), .Y(fsh_negb_{k}));",
                    f"  wire fsh_one_{k} = {b0} ^ {bm1};",
                    f"  wire fsh_two_{k} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
                ]
            d3, q3 = [], []
            for i in range(8):
                lines.append(f"  wire signed [11:0] ax12_h_{i} = {{2'b0, ax10_h2_{i}}};")
                wa, wb = _emit_booth4_dadda_split(lines, f"qm{i}", f"ax12_h_{i}", "fs12_sh", b_shared_prefix="fsh")
                lines.append(f"  wire [20:0] qwa_l3_{i}, qwb_l3_{i};")
                for b in range(21):
                    d3.append(f"{wa}[{b}]"); q3.append(f"qwa_l3_{i}[{b}]")
                    d3.append(f"{wb}[{b}]"); q3.append(f"qwb_l3_{i}[{b}]")
            lines.append("  wire [7:0] xw_sgn_l3;")
            for b in range(8):
                d3.append(f"xw_sgn_h2[{b}]"); q3.append(f"xw_sgn_l3[{b}]")
            for b in range(26):
                d3.append(f"{ns_sig}[{b}]"); q3.append(f"sq_s_l3[{b}]")
                d3.append(f"{nc_sig}[{b}]"); q3.append(f"sq_c_l3[{b}]")
            for b in range(16):
                d3.append(f"m_c[{b}]"); q3.append(f"am_l3[{b}]")
            emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "dp_l3", d3, q3)

            d_fb = [f"sq_s_l3[{b}]" for b in range(26)] + [f"sq_c_l3[{b}]" for b in range(26)] + [f"am_l3[{b}]" for b in range(16)]
            q_fb = [f"sq_s_fb[{b}]" for b in range(26)] + [f"sq_c_fb[{b}]" for b in range(26)] + [f"am_fb[{b}]" for b in range(16)]
            emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "dp_hfb", d_fb, q_fb)

            # Stage 2b (LAT_H_out): External single 26b CPA + 8x 21b quant CPA!
            d4, q4 = [], []
            lines.append("  wire [25:0] sq_sum_ext = sq_s_l3 + sq_c_l3;")
            for b in range(26):
                d4.append(f"sq_sum_ext[{b}]"); q4.append(f"sq_sum_acc[{b}]")
            for b in range(16):
                d4.append(f"am_l3[{b}]"); q4.append(f"amax_acc[{b}]")
            for i in range(8):
                lines += [
                    f"  wire [20:0] qm_f_{i} = qwa_l3_{i} + qwb_l3_{i};",
                    f"  wire [2:0] qmag_{i} = (qm_f_{i}[20:13] > 8'd7) ? 3'd7 : qm_f_{i}[15:13];",
                    f"  wire signed [3:0] q4_{i} = xw_sgn_l3[{i}] ? (-$signed({{1'b0, qmag_{i}}})) : $signed({{1'b0, qmag_{i}}});",
                ]
                for b in range(4):
                    d4.append(f"q4_{i}[{b}]"); q4.append(f"a4_out_8[{i*4+b}]")
            emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "dp_h4", d4, q4)
            lat_mode = "2.5cyc"

        lines.append("endmodule")
        p = rtl_dir / f"{variant_nm}.v"
        p.write_text("\n".join(lines) + "\n")
        specs.append({
            "name": variant_nm, "orig_name": "blk_rmsnorm_lane32_v4", "kind": "rmsnorm",
            "file": p, "n_inst": 132, "tdm": 4, "lat_mode": lat_mode, "clk_ps": 700.0 if deep else 850.0,
        })
    return specs


# =============================================================================
# 3. GENERATE blk_conv_mingru_v6 (12-BIT CS CONV + FUSED hp+BOOTH4 + DEEP PIPE!)
# =============================================================================
def _emit_booth4_fused_add_dadda(lines: list[str], prefix: str, a_sig: str, b_sig: str, add_sig: str) -> tuple[str, str]:
    """Radix-4 Booth 12x12 signed multiply FUSED with 24-bit addend `add_sig` (`hp + dv12 * z12`)!
    Folds `add_sig[23:0]` directly into the FA24_1F Dadda tree -> ELIMINATES an entire 24-bit CPA!
    """
    b4_cols = collections.defaultdict(list)
    lines += [
        f"  wire [12:0] {prefix}_ae = {{{a_sig}[11], {a_sig}}};",
        f"  wire [12:0] {prefix}_am1 = {{{a_sig}, 1'b0}};",
    ]
    for k in range(6):
        bm1 = "1'b0" if k == 0 else f"{b_sig}[{2*k-1}]"
        b0, b1 = f"{b_sig}[{2*k}]", f"{b_sig}[{2*k+1}]"
        neg_s, negb_s, one_s, two_s = f"{prefix}_neg_{k}", f"{prefix}_negb_{k}", f"{prefix}_one_{k}", f"{prefix}_two_{k}"
        lines += [
            f"  wire {neg_s} = {b1};",
            f"  wire {negb_s}; INV_2F_CUST u_{prefix}_nb_{k} (.A({neg_s}), .Y({negb_s}));",
            f"  wire {one_s} = {b0} ^ {bm1};",
            f"  wire {two_s} = (~{b1} & {b0} & {bm1}) | ({b1} & ~{b0} & ~{bm1});",
            f"  wire [12:0] {prefix}_pp_{k};",
        ]
        for j in range(13):
            lines.append(
                f"  B4_PPGEN_16T_CUST u_{prefix}_pp_{k}_{j} (.XI({prefix}_ae[{j}]), .XM1({prefix}_am1[{j}]), "
                f".ONE({one_s}), .TWO({two_s}), .NEG({neg_s}), .NEGB({negb_s}), .PP({prefix}_pp_{k}[{j}]));"
            )
            if 2 * k + j < 24 and j < 12:
                b4_cols[2 * k + j].append(f"{prefix}_pp_{k}[{j}]")
        lines.append(f"  wire {prefix}_s_{k} = {prefix}_pp_{k}[12];")
        lines.append(f"  wire {prefix}_sn_{k}; INV_1F_CUST u_{prefix}_sn_{k} (.A({prefix}_s_{k}), .Y({prefix}_sn_{k}));")
        if k == 0:
            b4_cols[12].append(f"{prefix}_s_0")
            b4_cols[13].append(f"{prefix}_s_0")
            b4_cols[14].append(f"{prefix}_sn_0")
        else:
            if 2 * k + 12 < 24:
                b4_cols[2 * k + 12].append(f"{prefix}_sn_{k}")
        b4_cols[2 * k].append(neg_s)
    for cb in (15, 17, 19, 21, 23):
        b4_cols[cb].append("1'b1")
    # FUSE 24-bit h_prev directly into Dadda columns!
    for b in range(24):
        b4_cols[b].append(f"{add_sig}[{b}]")
    wl, a_ex, b_ex, _ = _emit_fa24_1f_dadda(b4_cols, 24, f"{prefix}_d")
    wa, wb = f"{prefix}_wa", f"{prefix}_wb"
    lines += wl + [f"  wire [23:0] {wa} = {a_ex};", f"  wire [23:0] {wb} = {b_ex};"]
    return wa, wb


def gen_conv_mingru_v6_variants(rtl_dir: Path) -> list[dict]:
    rtl_dir.mkdir(parents=True, exist_ok=True)
    convw = read_mem_signed(MEM_DIR / "conv_w_int8.mem", 8)
    silu_l = read_mem_unsigned(MEM_DIR / "lut_silu_257x16b.mem")
    sig_l = read_mem_unsigned(MEM_DIR / "lut_sigmoid_257x18b.mem")
    sp_l = read_mem_unsigned(MEM_DIR / "lut_softplus_257x24b.mem")
    silu_fn = emit_rom_case("silu_rom", silu_l[:256], 8, 16)
    sig_fn = emit_rom_case("sig_rom", sig_l[:256], 8, 18)
    sp_fn = emit_rom_case("sp_rom", sp_l[:256], 8, 24)
    specs = []

    for variant_nm, deep in [("blk_conv_mingru_v6_cs_lat2p", False), ("blk_conv_mingru_v6_deep_p2", True)]:
        lines = [
            "`timescale 1ns/1ps",
            f"module {variant_nm} (",
            "  input wire clk, input wire rst_n, input wire [1:0] phase,",
            "  input wire [4*8*8-1:0] taps_in_4, input wire [4*16-1:0] rk_in_4, input wire [4*16-1:0] rv_in_4,",
            "  input wire [4*24-1:0] h_prev_in_4, output wire [4*16-1:0] hc_out_4, output wire [4*24-1:0] h_next_out_4",
            ");",
            silu_fn, sig_fn, sp_fn,
        ]
        # Per-channel local phase buffer (eliminates 325ps giant repeater chain!)
        for c in range(4):
            lines += [
                f"  wire [1:0] ph_c{c};",
                f"  BUFx4_ASAP7_75t_R u_pb0_{c} (.A(phase[0]), .Y(ph_c{c}[0]));",
                f"  BUFx4_ASAP7_75t_R u_pb1_{c} (.A(phase[1]), .Y(ph_c{c}[1]));",
            ]
            for t in range(8):
                wvals = [convw[384 + (c + 4 * p) * 8 + t] for p in range(4)]
                lines += [
                    f"  reg signed [7:0] cw_{c}_{t};",
                    f"  always @(*) case (ph_c{c})",
                    f"    2'd0: cw_{c}_{t} = {sv_lit_signed(wvals[0], 8)}; 2'd1: cw_{c}_{t} = {sv_lit_signed(wvals[1], 8)}; "
                    f"2'd2: cw_{c}_{t} = {sv_lit_signed(wvals[2], 8)}; default: cw_{c}_{t} = {sv_lit_signed(wvals[3], 8)};",
                    "  endcase",
                    # Only bits [11:0] affect cv[11:4]! (Truncating 8x8 -> 12b drops unused top 7 bits of all 8 taps!)
                    f"  wire signed [15:0] pf_{c}_{t} = $signed(taps_in_4[{(c*8+t)*8+7}:{(c*8+t)*8}]) * cw_{c}_{t};",
                    f"  wire [11:0] p12_{c}_{t} = pf_{c}_{t}[11:0];",
                ]

        if not deep:
            # --- 2.0-cycle 2-phase latches (blk_conv_mingru_v6_cs_lat2p) ---
            # Stage 1 (LAT_L): 8x 12-bit tap products -> 12-bit FA24_1F Dadda -> (cv_sa, cv_sb) [ZERO 19b CPAs!]
            #                  + sig_rom + sp_rom + dv12!
            d1, q1 = [], []
            for c in range(4):
                c_cols = collections.defaultdict(list)
                for t in range(8):
                    for b in range(12):
                        c_cols[b].append(f"p12_{c}_{t}[{b}]")
                wl, sa_ex, sb_ex, _ = _emit_fa24_1f_dadda(c_cols, 12, f"cvd{c}")
                lines += wl + [
                    f"  wire [11:0] cv_a_{c} = {sa_ex}; wire [11:0] cv_b_{c} = {sb_ex};",
                    f"  wire [15:0] rk_{c} = rk_in_4[{c*16+15}:{c*16}];",
                    f"  wire [15:0] rv_{c} = rv_in_4[{c*16+15}:{c*16}];",
                    f"  wire [16:0] z_{c} = sig_rom(rk_{c}[12:5]);",
                    f"  wire [23:0] v_{c} = sp_rom(rv_{c}[11:4]);",
                    f"  wire [23:0] hp_{c} = h_prev_in_4[{c*24+23}:{c*24}];",
                    f"  wire signed [11:0] dv12_{c} = $signed({{1'b0, v_{c}[23:13]}}) - $signed({{1'b0, hp_{c}[23:13]}});",
                    f"  wire [10:0] z11_{c} = z_{c}[16:6];",
                    f"  wire [11:0] cva_l_{c}, cvb_l_{c}; wire signed [11:0] dv12_l_{c}; wire [10:0] z11_l_{c}; wire [23:0] hp_l_{c};",
                ]
                for b in range(12):
                    d1.append(f"cv_a_{c}[{b}]"); q1.append(f"cva_l_{c}[{b}]")
                    d1.append(f"cv_b_{c}[{b}]"); q1.append(f"cvb_l_{c}[{b}]")
                    d1.append(f"dv12_{c}[{b}]"); q1.append(f"dv12_l_{c}[{b}]")
                for b in range(11):
                    d1.append(f"z11_{c}[{b}]"); q1.append(f"z11_l_{c}[{b}]")
                for b in range(24):
                    d1.append(f"hp_{c}[{b}]"); q1.append(f"hp_l_{c}[{b}]")
            emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "cm_l1", d1, q1)

            # Stage 2 (LAT_H): 12-bit conv CPA -> cv_idx + Carry-Save FUSED (hp_l + BOOTH4(dv12_l, z12_l)) Dadda!
            d2, q2 = [], []
            for c in range(4):
                lines += [
                    f"  wire [11:0] cv12_{c} = cva_l_{c} + cvb_l_{c};",
                    f"  wire [7:0] cv_idx_{c} = cv12_{c}[11:4];",
                    f"  wire signed [11:0] z12_l_{c} = {{1'b0, z11_l_{c}}};",
                ]
                wa, wb = _emit_booth4_fused_add_dadda(lines, f"mg{c}", f"dv12_l_{c}", f"z12_l_{c}", f"hp_l_{c}")
                lines.append(f"  wire [7:0] cv_idx_h_{c}; wire [23:0] hwa_h_{c}, hwb_h_{c};")
                for b in range(8):
                    d2.append(f"cv_idx_{c}[{b}]"); q2.append(f"cv_idx_h_{c}[{b}]")
                for b in range(24):
                    d2.append(f"{wa}[{b}]"); q2.append(f"hwa_h_{c}[{b}]")
                    d2.append(f"{wb}[{b}]"); q2.append(f"hwb_h_{c}[{b}]")
            emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "cm_h2", d2, q2)

            # Stage 3 (LAT_L_out): silu_rom(cv_idx_h) + single 24-bit CPA (hwa_h + hwb_h) -> outputs!
            d3, q3 = [], []
            for c in range(4):
                lines += [
                    f"  wire [15:0] silu_{c} = silu_rom(cv_idx_h_{c});",
                    f"  wire [23:0] hn_{c} = hwa_h_{c} + hwb_h_{c};",
                ]
                for b in range(16):
                    d3.append(f"silu_{c}[{b}]"); q3.append(f"hc_out_4[{c*16+b}]")
                for b in range(24):
                    d3.append(f"hn_{c}[{b}]"); q3.append(f"h_next_out_4[{c*24+b}]")
            emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "cm_l3", d3, q3)
            lat_mode = "2.0cyc"
        else:
            # --- Deeper 2.5-cycle 2-phase latches (blk_conv_mingru_v6_deep_p2, 4 balanced half-stages!) ---
            # Stage 1 (LAT_L): 8x 12-bit tap products (split into 2x 4-tap Dadda pairs -> 4x 12b vectors) + sig/sp ROMs!
            # Stage 2 (LAT_H): final 4->2 Dadda + 12-bit conv CPA + dv12 sub!
            # Stage 3 (LAT_L): silu_rom + Carry-Save FUSED (hp + BOOTH4) Dadda!
            # Stage 4 (LAT_H): single 24-bit CPA -> outputs!
            d1, q1 = [], []
            for c in range(4):
                for grp, rng_t in (("g0", range(0, 4)), ("g1", range(4, 8))):
                    gcols = collections.defaultdict(list)
                    for t in rng_t:
                        for b in range(12):
                            gcols[b].append(f"p12_{c}_{t}[{b}]")
                    wl, sa, sb, _ = _emit_fa24_1f_dadda(gcols, 12, f"cv{grp}_{c}")
                    lines += wl + [
                        f"  wire [11:0] {grp}a_{c} = {sa}; wire [11:0] {grp}b_{c} = {sb};",
                        f"  wire [11:0] {grp}a_l_{c}, {grp}b_l_{c};",
                    ]
                    for b in range(12):
                        d1.append(f"{grp}a_{c}[{b}]"); q1.append(f"{grp}a_l_{c}[{b}]")
                        d1.append(f"{grp}b_{c}[{b}]"); q1.append(f"{grp}b_l_{c}[{b}]")
                lines += [
                    f"  wire [15:0] rk_{c} = rk_in_4[{c*16+15}:{c*16}];",
                    f"  wire [15:0] rv_{c} = rv_in_4[{c*16+15}:{c*16}];",
                    f"  wire [16:0] z_{c} = sig_rom(rk_{c}[12:5]);",
                    f"  wire [23:0] v_{c} = sp_rom(rv_{c}[11:4]);",
                    f"  wire [23:0] hp_{c} = h_prev_in_4[{c*24+23}:{c*24}];",
                    f"  wire [10:0] v11_l_{c}, z11_l_{c}; wire [23:0] hp_l_{c};",
                ]
                for b in range(11):
                    d1.append(f"v_{c}[{13+b}]"); q1.append(f"v11_l_{c}[{b}]")
                    d1.append(f"z_{c}[{6+b}]"); q1.append(f"z11_l_{c}[{b}]")
                for b in range(24):
                    d1.append(f"hp_{c}[{b}]"); q1.append(f"hp_l_{c}[{b}]")
            emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "cmd_l1", d1, q1)

            d2, q2 = [], []
            for c in range(4):
                mcols = collections.defaultdict(list)
                for b in range(12):
                    for nm in (f"g0a_l_{c}", f"g0b_l_{c}", f"g1a_l_{c}", f"g1b_l_{c}"):
                        mcols[b].append(f"{nm}[{b}]")
                wl, sa, sb, _ = _emit_fa24_1f_dadda(mcols, 12, f"cvm_{c}")
                lines += wl + [
                    f"  wire [11:0] cv12_{c} = ({sa}) + ({sb});",
                    f"  wire signed [11:0] dv12_{c} = $signed({{1'b0, v11_l_{c}}}) - $signed({{1'b0, hp_l_{c}[23:13]}});",
                    f"  wire [7:0] cv_idx_h2_{c}; wire signed [11:0] dv12_h2_{c}; wire [10:0] z11_h2_{c}; wire [23:0] hp_h2_{c};",
                ]
                for b in range(8):
                    d2.append(f"cv12_{c}[{4+b}]"); q2.append(f"cv_idx_h2_{c}[{b}]")
                for b in range(12):
                    d2.append(f"dv12_{c}[{b}]"); q2.append(f"dv12_h2_{c}[{b}]")
                for b in range(11):
                    d2.append(f"z11_l_{c}[{b}]"); q2.append(f"z11_h2_{c}[{b}]")
                for b in range(24):
                    d2.append(f"hp_l_{c}[{b}]"); q2.append(f"hp_h2_{c}[{b}]")
            emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "cmd_h2", d2, q2)

            d3, q3 = [], []
            for c in range(4):
                lines += [
                    f"  wire [15:0] silu_{c} = silu_rom(cv_idx_h2_{c});",
                    f"  wire signed [11:0] z12_h2_{c} = {{1'b0, z11_h2_{c}}};",
                ]
                wa, wb = _emit_booth4_fused_add_dadda(lines, f"mg{c}", f"dv12_h2_{c}", f"z12_h2_{c}", f"hp_h2_{c}")
                lines.append(f"  wire [15:0] silu_l3_{c}; wire [23:0] hwa_l3_{c}, hwb_l3_{c};")
                for b in range(16):
                    d3.append(f"silu_{c}[{b}]"); q3.append(f"silu_l3_{c}[{b}]")
                for b in range(24):
                    d3.append(f"{wa}[{b}]"); q3.append(f"hwa_l3_{c}[{b}]")
                    d3.append(f"{wb}[{b}]"); q3.append(f"hwb_l3_{c}[{b}]")
            emit_latch_bus(lines, "LAT_L_1F_DUAL_CUST", "cmd_l3", d3, q3)

            d4, q4 = [], []
            for c in range(4):
                lines.append(f"  wire [23:0] hn_{c} = hwa_l3_{c} + hwb_l3_{c};")
                for b in range(16):
                    d4.append(f"silu_l3_{c}[{b}]"); q4.append(f"hc_out_4[{c*16+b}]")
                for b in range(24):
                    d4.append(f"hn_{c}[{b}]"); q4.append(f"h_next_out_4[{c*24+b}]")
            emit_latch_bus(lines, "LAT_H_1F_DUAL_CUST", "cmd_h4", d4, q4)
            lat_mode = "2.5cyc"

        lines.append("endmodule")
        p = rtl_dir / f"{variant_nm}.v"
        p.write_text("\n".join(lines) + "\n")
        specs.append({
            "name": variant_nm, "orig_name": "blk_conv_mingru_ch16_v4", "kind": "conv_mingru",
            "file": p, "n_inst": 36, "tdm": 4, "lat_mode": lat_mode, "clk_ps": 700.0 if deep else 850.0,
        })
    return specs


# =============================================================================
# 4. BIT-EXACT VERIFICATION & OPENROAD TRITONROUTE DRC=0 + OPENRCX 3D .SPEF
# =============================================================================
def run_block_v6(sp: dict, orig_dir: Path, sim_seq: Path) -> dict:
    t0 = time.perf_counter()
    name = sp["name"]
    orig = sp["orig_name"]
    kind = sp["kind"]
    is_25 = (sp["lat_mode"] == "2.5cyc")
    clk_ps = sp["clk_ps"]

    wdir = WORK / kind / name
    wdir.mkdir(parents=True, exist_ok=True)
    mapped_v = wdir / f"{name}_mapped.v"

    ys_cmds = [
        f"read_liberty -lib {ASAP7_COMB_LIB}",
        f"read_liberty -lib {ASAP7_SEQ_LIB}",
        f"read_liberty -lib {V5P_LIB}",
        f"read_liberty -lib {LAT_LIB}",
        f"read_verilog -sv {sp['file']}",
        f"synth -top {name} -flatten",
        "opt_clean",
        f"dfflibmap -liberty {ASAP7_SEQ_LIB}",
        f"abc -fast -liberty {ASAP7_COMB_LIB} -D 250",
        "setundef -zero",
        "hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        "opt_clean -purge",
        f"stat -liberty {ASAP7_COMB_LIB} -liberty {V5P_LIB} -liberty {LAT_LIB}",
        f"write_verilog -noattr {mapped_v}",
    ]
    ys_out = subprocess.check_output(["yosys", "-p", "; ".join(ys_cmds)], text=True, stderr=subprocess.STDOUT)
    n_cells = int(re.findall(r"Number of cells:\s+(\d+)", ys_out)[-1])

    ref_muls = wdir / "ref_muls.v"
    ref_muls.write_text("""`timescale 1ns/1ps
module SQ12_HARD (input wire [11:0] a, output wire [19:0] y);
  wire [23:0] sq = a * a; assign y = sq[23:4];
endmodule
module BOOTH4_MUL12_HARD (input wire signed [11:0] a, input wire signed [11:0] b, output wire signed [23:0] p);
  assign p = a * b;
endmodule
""")
    rng = random.Random(777)
    N_CYC = 200
    if kind == "rmsnorm":
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, rst_n=0; reg [1:0] phase=0; reg [11:0] fused_scale_q=0; reg [79:0] x_in_8=0;",
            "  wire [25:0] sq_ref, sq_opt; reg [25:0] sq_ref_d1=0;",
            "  wire [31:0] a4_ref, a4_opt; reg [31:0] a4_ref_d1=0;",
            "  wire [15:0] am_ref, am_opt; reg [15:0] am_ref_d1=0; integer errs=0; integer checks=0;",
            f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.fused_scale_q(fused_scale_q),.x_in_8(x_in_8),.sq_sum_acc(sq_ref),.a4_out_8(a4_ref),.amax_acc(am_ref));",
            f"  {name} u_opt(.clk(clk),.rst_n(rst_n),.phase(phase),.fused_scale_q(fused_scale_q),.x_in_8(x_in_8),.sq_sum_acc(sq_opt),.a4_out_8(a4_opt),.amax_acc(am_opt));",
            "  initial begin #50000; rst_n=1; #50000;",
        ]
        for cyc in range(N_CYC):
            ph = cyc & 3; fs = rng.getrandbits(12); xi = rng.getrandbits(80)
            tb.append("    sq_ref_d1=sq_ref; a4_ref_d1=a4_ref; am_ref_d1=am_ref; clk=1; #2000;")
            if (not is_25) and cyc >= 10:
                tb.append("    checks=checks+1; if (sq_opt !== sq_ref_d1 || a4_opt !== a4_ref_d1 || am_opt !== am_ref_d1) errs=errs+1;")
            tb.append("    #3000;")
            tb.append(f"    phase=2'd{ph}; fused_scale_q=12'h{fs:03x}; x_in_8=80'h{xi:020x};")
            tb.append("    #45000; clk=0; #2000;")
            if is_25 and cyc >= 10:
                tb.append("    checks=checks+1; if (sq_opt !== sq_ref_d1 || a4_opt !== a4_ref_d1 || am_opt !== am_ref_d1) errs=errs+1;")
            tb.append("    #48000;")
    else:
        tb = [
            "`timescale 1ps/1ps", "module tb;",
            "  reg clk=0, rst_n=0; reg [1:0] phase=0; reg [255:0] taps=0; reg [63:0] rk=0, rv=0; reg [95:0] hp=0;",
            "  wire [63:0] hc_ref, hc_opt; reg [63:0] hc_ref_d1=0;",
            "  wire [95:0] hn_ref, hn_opt; reg [95:0] hn_ref_d1=0; integer errs=0; integer checks=0;",
            f"  {orig} u_ref(.clk(clk),.rst_n(rst_n),.phase(phase),.taps_in_4(taps),.rk_in_4(rk),.rv_in_4(rv),.h_prev_in_4(hp),.hc_out_4(hc_ref),.h_next_out_4(hn_ref));",
            f"  {name} u_opt(.clk(clk),.rst_n(rst_n),.phase(phase),.taps_in_4(taps),.rk_in_4(rk),.rv_in_4(rv),.h_prev_in_4(hp),.hc_out_4(hc_opt),.h_next_out_4(hn_opt));",
            "  initial begin #50000; rst_n=1; #50000;",
        ]
        for cyc in range(N_CYC):
            ph = cyc & 3; tp = rng.getrandbits(256); rkv = rng.getrandbits(64); rvv = rng.getrandbits(64); hpv = rng.getrandbits(96)
            tb.append("    hc_ref_d1=hc_ref; hn_ref_d1=hn_ref; clk=1; #2000;")
            if (not is_25) and cyc >= 5:
                tb.append("    checks=checks+1; if (hc_opt !== hc_ref_d1 || hn_opt !== hn_ref_d1) errs=errs+1;")
            tb.append("    #3000;")
            tb.append(f"    phase=2'd{ph}; taps=256'h{tp:064x}; rk=64'h{rkv:016x}; rv=64'h{rvv:016x}; hp=96'h{hpv:024x};")
            tb.append("    #45000; clk=0; #2000;")
            if is_25 and cyc >= 5:
                tb.append("    checks=checks+1; if (hc_opt !== hc_ref_d1 || hn_opt !== hn_ref_d1) errs=errs+1;")
            tb.append("    #48000;")

    tb += ['    $display("EQUIV_ERRS=%0d CHECKS=%0d", errs, checks); $finish; end endmodule']
    tb_p = wdir / "tb_equiv.v"
    tb_p.write_text("\n".join(tb) + "\n")
    sim_bin = wdir / "sim_equiv"
    subprocess.check_output(
        ["iverilog", "-g2012", "-o", str(sim_bin), str(SIM_COMB_V), str(sim_seq), str(V5P_BEHAV), str(LAT_BEHAV),
         str(ref_muls), str(orig_dir / f"{orig}.v"), str(mapped_v), str(tb_p)],
        text=True, stderr=subprocess.STDOUT,
    )
    sout = subprocess.check_output(["vvp", str(sim_bin)], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"EQUIV_ERRS=(\d+)\s+CHECKS=(\d+)", sout)
    errs, checks = int(m.group(1)), int(m.group(2))
    assert errs == 0 and checks >= 185, f"EQUIV FAILED {name}: {sout}"
    print(f"    [VERIFIED 0/{checks} errs] {name}: cells={n_cells}", flush=True)

    # OpenROAD TritonRoute DRC=0 + OpenRCX 3D .spef!
    read_libs = "\n".join(f"read_liberty {lb}" for lb in ASAP7_ALL_LIBS)
    drc_p = wdir / f"{name}.drc"
    spef_p = wdir / f"{name}.spef"
    loop_probe_tcl = ""
    if kind == "rmsnorm":
        fb_pat = "u_dp_hfb_*" if is_25 else "u_rn_lfb_*"
        acc_pat = "u_dp_l3_*" if is_25 else "u_rn_h2_*"
        loop_probe_tcl = f"""
puts "=== CS_SUMSQ_LOOP_TIMING ==="
report_checks -from [get_cells {fb_pat}] -to [get_cells {acc_pat}] -path_delay max -digits 3
"""

    used_util = 55
    tried = []
    out = ""
    for util in [55, 52, 49, 46]:
        used_util = util
        gp_dens = min(0.80, round(util / 100.0 + 0.14, 2))
        if drc_p.exists(): drc_p.unlink()
        if spef_p.exists(): spef_p.unlink()
        tcl_p = wdir / f"run_u{util}.tcl"
        tcl_p.write_text(f"""
set_thread_count 2
read_lef {ASAP7_TECH_LEF}
read_lef {ASAP7_SC_LEF}
read_lef {V5P_LEF}
read_lef {LAT_LEF}
{read_libs}
read_liberty {V5P_LIB}
read_liberty {LAT_LIB}
read_verilog {mapped_v}
link_design {name}

create_clock -name clk -period {clk_ps:.1f} [get_ports clk]
set non_clk_in [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]

initialize_floorplan -utilization {util} -aspect_ratio 1.0 -core_space 1.08 -site asap7sc7p5t
source {SAFE_TRACKS}
place_pins -hor_layers M4 -ver_layers M5
global_placement -density {gp_dens}
source {ASAP7_RC}
estimate_parasitics -placement
repair_design
repair_timing -setup
detailed_placement
set_routing_layers -signal M2-M7 -clock M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
pin_access -bottom_routing_layer M1 -top_routing_layer M9
global_route -congestion_iterations 40 -allow_congestion
detailed_route -bottom_routing_layer M1 -top_routing_layer M9 -droute_end_iter 25 -output_drc {drc_p} -verbose 0
extract_parasitics -ext_model_file {RCX_RULES}
write_spef {spef_p}
read_spef {spef_p}

puts "=== SPEF_AREA ==="
report_design_area
puts "=== SPEF_DIE ==="
set db [ord::get_db]
set blk [[$db getChip] getBlock]
set dbu [$blk getDbUnitsPerMicron]
set dbox [$blk getDieArea]
puts "DIE_AREA_UM2=[expr {{double([$dbox dx])*double([$dbox dy])/(double($dbu)*double($dbu))}}]"
puts "=== SPEF_POWER ==="
set_power_activity -global -activity 0.25 -duty 0.5
report_power
{loop_probe_tcl}

set lo 350.0; set hi 1600.0; set best 1600.0
for {{set it 0}} {{$it < 13}} {{incr it}} {{
    set mid [expr {{0.5 * ($lo + $hi)}}]
    create_clock -name clk -period $mid [get_ports clk]
    set_input_delay 20.0 -clock clk $non_clk_in
    set_output_delay 20.0 -clock clk [all_outputs]
    set ws [sta::worst_slack -max]
    if {{$ws >= 0.0}} {{ set best $mid; set hi $mid }} else {{ set lo $mid }}
}}
create_clock -name clk -period $best [get_ports clk]
set_input_delay 20.0 -clock clk $non_clk_in
set_output_delay 20.0 -clock clk [all_outputs]
puts "T_MIN_SPEF_PS=$best"
puts "HOLD_WNS_PS=[sta::worst_slack -min]"
puts "=== SPEF_TIMING ==="
report_checks -path_delay max -digits 3
""")
        p = subprocess.run([str(OR_BIN), "-exit", str(tcl_p)], capture_output=True, text=True, cwd=str(wdir))
        out = p.stdout + "\n" + p.stderr
        (wdir / f"openroad_u{util}.log").write_text(out)
        drc = _count_drc(drc_p)
        tried.append({"util": util, "rc": p.returncode, "drc": drc})
        print(f"    -> {name} u={util}: rc={p.returncode} DRC={drc}", flush=True)
        if p.returncode == 0 and drc == 0 and spef_p.exists():
            break
    else:
        raise RuntimeError(f"{name} failed DRC=0: {tried}")

    act = float(re.search(r"Design area\s+([0-9.]+)\s+u\^2", out.split("=== SPEF_AREA ===")[-1]).group(1))
    die_a = float(re.search(r"DIE_AREA_UM2=([0-9.]+)", out).group(1))
    t_min = float(re.search(r"T_MIN_SPEF_PS=([0-9.]+)", out).group(1))
    hold_w = float(re.search(r"HOLD_WNS_PS=([-0-9.]+)", out).group(1))
    _, p_w, lk_w = _parse_timing_power(out, "SPEF_TIMING", "SPEF_POWER")
    e_tok_pj = (p_w - lk_w) * (clk_ps * 1e-12) * 1e12 * sp["tdm"]

    loop_dly_ps = None
    if "=== CS_SUMSQ_LOOP_TIMING ===" in out:
        lsec = out.split("=== CS_SUMSQ_LOOP_TIMING ===")[-1].split("T_MIN_SPEF_PS")[0]
        # Pure path delay = arrival_time - launch_edge_time
        m_arr = re.search(r"([0-9.]+)\s+data arrival time", lsec)
        m_lch = re.search(r"([0-9.]+)\s+clock clk \((?:rise|fall) edge\)", lsec)
        if m_arr and m_lch:
            loop_dly_ps = round(float(m_arr.group(1)) - float(m_lch.group(1)), 1)

    return {
        "name": name, "kind": kind, "lat_mode": sp["lat_mode"], "n_cells": n_cells, "equiv_errs": errs,
        "util_used": used_util, "tritonroute_drc": _count_drc(drc_p),
        "active_area_um2": round(act, 1), "die_area_um2": round(die_a, 1),
        "total_chip_die_mm2_spef": round(die_a * sp["n_inst"] / 1e6, 4),
        "spef_delay_ps": round(t_min, 1), "hold_wns_ps": round(hold_w, 1),
        "cs_loop_delay_ps": loop_dly_ps,
        "e_tok_pj_spef": round(e_tok_pj, 3),
        "total_chip_e_tok_pj_spef": round(e_tok_pj * sp["n_inst"], 2),
        "leakage_uW": round(lk_w * 1e6, 3),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main():
    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    SAFE_TRACKS.write_text(SAFE_TRACKS_TCL)
    sim_seq = WORK / "asap7_seq_behav.v"
    sim_seq.write_text(SIM_SEQ_BEHAV)
    orig_dir = WORK / "orig_v4"
    orig_dir.mkdir(parents=True, exist_ok=True)
    gen_v4_cellonly_nm_rtl(orig_dir)

    rn_specs = gen_rmsnorm_v6_variants(WORK / "rtl_rn")
    cm_specs = gen_conv_mingru_v6_variants(WORK / "rtl_cm")
    all_specs = rn_specs + cm_specs

    print("=== EXP 3: CARRY-SAVE RMSNORM + FUSED CONV_MINGRU (BIT-EXACT + DRC=0 + 3D .SPEF) ===", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_block_v6, sp, orig_dir, sim_seq) for sp in all_specs]
        for fut in futs:
            r = fut.result()
            results.append(r)
            lp = f" | CS_loop={r['cs_loop_delay_ps']}ps" if r["cs_loop_delay_ps"] else ""
            print(
                f"  [NM v6] {r['name']:28s}: u={r['util_used']} DRC={r['tritonroute_drc']} eq={r['equiv_errs']} | "
                f"Tmin={r['spef_delay_ps']:6.1f}ps (hold={r['hold_wns_ps']:+.0f}ps){lp} | "
                f"E_chip={r['total_chip_e_tok_pj_spef']:6.1f} pJ/B | die_chip={r['total_chip_die_mm2_spef']:.4f}mm2 ({r['wall_s']}s)",
                flush=True,
            )

    out_p = WORK / "exp3_rmsnorm_conv_results.json"
    out_p.write_text(json.dumps({"nonmatmul_v6": results, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2))
    print(f"\nSAVED {out_p} (wall={time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
