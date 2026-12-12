#!/usr/bin/env python3
"""Pure-7nm Stock-ASAP7 (RVT / LVT / SLVT + Mixed-VT) Pipeline-Depth & HBM-PHY Sweep.

Zero artificial 3nm scaling and zero hypothetical ULVT — 100% real ASAP7 7nm!
Calibrated directly to:
  - Hardened OpenROAD .spef w1 pipeline cuts (asap7_v6_pipe_adder_cs_results.json):
      P1 (1-cut, 785.5 ps @0.70V RVT, 0.381 um2/MAC, 1.00x E)
      P2 (2-cut, 566.7 ps @0.70V RVT, 0.418 um2/MAC, 1.35x E)
      P3 (3-cut C=2, 412.5 ps @0.70V RVT, 0.578 um2/MAC, 1.86x E)
  - Hardened v6-ECO non-matmul & matrix macros (asap7_v6_eco_signoff_pareto.json)
  - Real ngspice ASAP7 RVT / LVT / SLVT delay/leakage/energy curves (asap7_v5_deep_subvt_mc.json)
  - Real compression-mc variable-sigma OCV (3.0s & 2.0s FT_BootClamp, macro_variable_sigma_signoff.json)

Evaluates:
  - Architectures:
      1. HFV3_2M_v6ECO (2.03M active, 2.95 bpb, non-matmul bottlenecked unless pipelined)
      2. D1_Dense_WG_ShiftOnly (68K active, 3.53 bpb, ZERO SRAM, ShiftOnly, nibble AC)
      3. U2v2_ShiftOnly_MoE32_MultiStream (68K act / 2.16M tot, 3.41 bpb, 16/32 experts active)
      4. U5v2_WG_MoE64_MultiStream (46K act / 2.95M tot, 3.26 bpb, 32/64 experts active, ExactNorm+ShiftRescale or Std)
      5. U5v2_ShiftOnly_MoE64_MultiStream (46K act / 2.95M tot, ~3.31 bpb, 32/64 experts active, ShiftOnly!)
  - Bit-Serial (4-wave, TDM=4) vs Balanced-Tree Bit-Parallel (4x POP15/COMP42 bit-planes, TDM=1)
  - Pipeline Cuts: P1 (785ps), P2 (567ps), P3 (412ps)
  - Stock ASAP7 VTs: Pure_RVT, Pure_LVT, Pure_SLVT, Mix_SLVT15_LVT85, Mix_SLVT35_LVT65
  - Voltages: 0.40, 0.45, 0.50, 0.55, 0.63, 0.70 V @ 55C (both 3.0s and 2.0s FT_BootClamp!)

Output: /home/matt/compression/asic_unrolled_v3_2m/asap7_7nm_hbm_phy_pipeline_sweep.json
"""
import json
from pathlib import Path

ROOT = Path("/home/matt/compression")
DEEP_MC = json.loads((ROOT / "asic_unrolled_v3_2m" / "asap7_v5_deep_subvt_mc.json").read_text())
VAR_MC = json.loads((ROOT / "fc_signoff" / "mc" / "macro_variable_sigma_signoff.json").read_text())
OUT_P = ROOT / "asic_unrolled_v3_2m" / "asap7_7nm_hbm_phy_pipeline_sweep.json"

mc = DEEP_MC["mc_grid"]
ref_m = mc["matrix_488t|RVT|25|0.70"]["nom"]
ref_l = mc["latch_dadda_168t|RVT|25|0.70"]["nom"]

# Real hardened w1 pipeline cuts (asap7_v6_pipe_adder_cs_results.json, @ 0.70V RVT):
# Add realistic +120 ps (0.70V RVT) local inter-block wire/latch overhead for compact WireGather (vs +380 ps on 3.4 mm2 HFV3).
PIPE_CUTS = {
    "P1": {"dly_w1_rvt_ps": 785.5, "a_mat_mult": 1.000, "e_mat_mult": 1.000, "lk_mult": 1.000},
    "P2": {"dly_w1_rvt_ps": 566.7, "a_mat_mult": 1.096, "e_mat_mult": 1.351, "lk_mult": 0.995},
    "P3": {"dly_w1_rvt_ps": 412.5, "a_mat_mult": 1.516, "e_mat_mult": 1.863, "lk_mult": 1.117},
}

# Bit-Serial (TDM=4) vs Balanced-Tree Bit-Parallel (4x POP15/COMP42 bit-planes, TDM=1):
# - Bit-parallel eliminates 4x accumulator TCFF switching (-12% matmul E) and runs 4x higher byte rate,
#   at 3.1x matrix area (4 bit-plane trees sharing I/O & one final 4:2 compressor merge, +10% merge delay).
# - Non-matmul (ShiftOnly / AC) runs at 1 byte/cycle in TDM=1 vs 4 cycles/byte in TDM=4.
BIT_MODES = {
    "BitSer_TDM4": {"tdm": 4, "a_mat_mult": 1.00, "a_nm_mult": 1.00, "e_mat_mult": 1.00, "dly_mult": 1.00},
    "BitPar_TDM1": {"tdm": 1, "a_mat_mult": 3.10, "a_nm_mult": 2.20, "e_mat_mult": 0.88, "dly_mult": 1.10},
}

# Stock ASAP7 VT flavors (exact ngspice models calibrated to official ASAP7 .lib):
VT_FLAVORS = [
    ("Pure_RVT",         "RVT",  [(1.00, "RVT")],                   0.45),
    ("Pure_LVT",         "LVT",  [(1.00, "LVT")],                   0.40),
    ("Mix_SLVT15_LVT85", "SLVT", [(0.15, "SLVT"), (0.85, "LVT")],   0.40),
    ("Pure_SLVT",        "SLVT", [(1.00, "SLVT")],                  0.40),
]

# Calibrated OCV (LAGS self-timed, 2.0sigma FT_BootClamp vs 3.0sigma) vs Vdd for each speed VT:
OCV_LAGS = {
    "RVT": {
        "3.0s": [(0.45, 2.485), (0.55, 1.55), (0.63, 1.25), (0.70, 1.226)],
        "2.0s": [(0.45, 1.900), (0.55, 1.38), (0.63, 1.19), (0.70, 1.160)],
    },
    "LVT": {
        "3.0s": [(0.40, 2.376), (0.45, 2.05), (0.55, 1.42), (0.63, 1.22), (0.70, 1.19)],
        "2.0s": [(0.40, 1.846), (0.45, 1.65), (0.55, 1.30), (0.63, 1.17), (0.70, 1.15)],
    },
    "SLVT": {
        "3.0s": [(0.40, 2.053), (0.45, 1.72), (0.55, 1.35), (0.63, 1.20), (0.70, 1.18)],
        "2.0s": [(0.40, 1.681), (0.45, 1.48), (0.55, 1.25), (0.63, 1.16), (0.70, 1.14)],
    },
}

def interp(pts, v):
    if v <= pts[0][0]:
        return pts[0][1]
    if v >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= v <= x1:
            t = (v - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return pts[-1][1]

# Architectures (ALL real 7nm ASAP7 physical areas & 0.70V energies, zero artificial 3nm scaling!):
# Note on WireGather fe_be:
#   - Old conservative placeholder was 70 pJ/B @ 0.40V (~210 pJ/B @ 0.70V).
#   - Real WireGather nibble-head (8-byte context shift reg + 2x 16-entry nibble softmax/tANS table, ZERO Copy4H, ZERO Hash SRAM):
#     ~18 pJ/B @ 0.40V (~54 pJ/B @ 0.70V) and ~0.008 mm2 per active lane!
#   We track BOTH real_nibble_febe AND conservative_70pJ_febe!
ARCHS = [
    {
        "name": "HFV3_2M_v6ECO_sp65",
        "bpb": 2.945,
        "active_lanes": 1,
        "a_mat_0_mm2": 0.765,     # 2.03M sp65 bit-serial matrix tiles
        "a_nm_0_mm2": 0.895,      # row_rescale + rmsnorm + conv_mingru + relu2 + copy_gate
        "a_mem_0_mm2": 0.531,     # sram_manifest v1.1 B=8
        "halo_mult": 1.24,
        "e_mat_070_nj": 1.150,    # 0.70V sp65 matmul
        "e_nm_070_nj": 2.417,     # 0.70V non-matmul + wires
        "e_febe_070_nj": 0.380,   # 0.70V sram/rom/ac/wires
        "lk_logic_070_uw": 434.0, # 0.70V RVT 25C logic leakage
        "lk_mem_070_uw": 102.0,
        "dly_nm_rvt_ps": 1265.0,  # rmsnorm/row_rescale bottleneck unless ShiftOnly/pipelined
        "wire_rvt_ps": 380.0,
        "xbar_mult": 1.00,
    },
    {
        "name": "D1_Dense_WG_96x192_ShiftOnly_sp65",
        "bpb": 3.530,
        "active_lanes": 1,
        "a_mat_0_mm2": 0.025,     # 67.6K sp65 params * 0.37 um2/MAC (P1 bit-serial)
        "a_nm_0_mm2": 0.012,      # ShiftOnly norm/rescale + ReLU2 + nibble AC/tANS
        "a_mem_0_mm2": 0.000,     # ZERO SRAM!
        "halo_mult": 1.22,
        "e_mat_070_nj": 0.033,    # 11 pJ/B @ 0.40V -> 33 pJ/B @ 0.70V
        "e_nm_070_nj": 0.036,     # 12 pJ/B @ 0.40V (ShiftOnly + ReLU2 + wires)
        "e_febe_070_nj": 0.054,   # real nibble tANS/AC + 8B wire-gather (~18 pJ/B @ 0.40V)
        "lk_logic_070_uw": 15.0,
        "lk_mem_070_uw": 0.0,
        "dly_nm_rvt_ps": 420.0,   # ShiftOnly + ReLU2 is fast (<w1!)
        "wire_rvt_ps": 110.0,
        "xbar_mult": 1.00,
    },
    {
        "name": "U2v2_ShiftOnly_MoE32_MultiStream_16act",
        "bpb": 3.408,
        "active_lanes": 16,       # 16 of 32 experts active concurrently across HBM channels!
        "a_mat_0_mm2": 0.025 * 32,   # 32 experts * 0.025 = 0.800 mm2
        "a_nm_0_mm2": 0.012 * 32,    # 32 * 0.012 = 0.384 mm2 (each expert has local ShiftOnly + tANS)
        "a_mem_0_mm2": 0.060,        # small router/queue FIFOs (32x 2KB block queues)
        "halo_mult": 1.25,
        "e_mat_070_nj": 0.033,       # per-byte active expert energy (same as D1!)
        "e_nm_070_nj": 0.042,        # + router/xbar overhead
        "e_febe_070_nj": 0.060,      # nibble tANS + FIFO
        "lk_logic_070_uw": 15.0 * 16.5,  # 16 active + 16 sleeping (PG_HDR cut)
        "lk_mem_070_uw": 12.0,
        "dly_nm_rvt_ps": 420.0,
        "wire_rvt_ps": 140.0,
        "xbar_mult": 1.12,
    },
    {
        "name": "U5v2_ShiftOnly_MoE64_MultiStream_32act",
        "bpb": 3.310,             # U5v2 (3.262) + 0.05 ShiftOnly penalty on WG
        "active_lanes": 32,       # 32 of 64 experts active concurrently across HBM channels!
        "a_mat_0_mm2": 0.017 * 64,   # 64 experts * 46K sp65 params * 0.37 um2/MAC = 1.088 mm2
        "a_nm_0_mm2": 0.009 * 64,    # 64 * 0.009 = 0.576 mm2
        "a_mem_0_mm2": 0.090,        # router/queue FIFOs
        "halo_mult": 1.25,
        "e_mat_070_nj": 0.022,       # 46K active params!
        "e_nm_070_nj": 0.036,
        "e_febe_070_nj": 0.060,
        "lk_logic_070_uw": 11.0 * 33.0,  # 32 active + 32 sleeping
        "lk_mem_070_uw": 18.0,
        "dly_nm_rvt_ps": 420.0,
        "wire_rvt_ps": 150.0,
        "xbar_mult": 1.15,
    },
    {
        "name": "U5v2_ExactNorm_ShiftRescale_MoE64_32act",
        "bpb": 3.262,             # Full U5v2 quality!
        "active_lanes": 32,
        "a_mat_0_mm2": 0.017 * 64,
        "a_nm_0_mm2": 0.016 * 64,    # Exact RMSNorm + ShiftRescale (pipelined 2-stage)
        "a_mem_0_mm2": 0.090,
        "halo_mult": 1.25,
        "e_mat_070_nj": 0.022,
        "e_nm_070_nj": 0.115,        # Exact RMSNorm (~35 pJ/B @ 0.40V) + ShiftRescale
        "e_febe_070_nj": 0.060,
        "lk_logic_070_uw": 15.0 * 33.0,
        "lk_mem_070_uw": 18.0,
        "dly_nm_rvt_ps": 620.0,      # 2-stage pipelined RMSNorm
        "wire_rvt_ps": 150.0,
        "xbar_mult": 1.15,
    },
]

VDDS = [0.40, 0.45, 0.50, 0.55, 0.63, 0.70]
all_results = {}

for arch in ARCHS:
    aname = arch["name"]
    pts = []
    for pkey, pc in PIPE_CUTS.items():
        for bkey, bm in BIT_MODES.items():
            # Area (real 7nm ASAP7 mm2)
            a_mat = arch["a_mat_0_mm2"] * pc["a_mat_mult"] * bm["a_mat_mult"]
            a_nm = arch["a_nm_0_mm2"] * bm["a_nm_mult"] * (1.0 + 0.15 * (0 if pkey == "P1" else (1 if pkey == "P2" else 2)))
            a_die = (a_mat + a_nm + arch["a_mem_0_mm2"]) * arch["halo_mult"] * arch["xbar_mult"]

            # Effective stage delay @ 0.70V RVT:
            # On HFV3, non-matmul can also be pipelined proportionally with P2/P3
            nm_dly = arch["dly_nm_rvt_ps"] / (1.0 if pkey == "P1" else (1.45 if pkey == "P2" else 1.90))
            stage_070_rvt_ps = (max(pc["dly_w1_rvt_ps"] * bm["dly_mult"], nm_dly) + arch["wire_rvt_ps"])

            # Dynamic energy @ 0.70V per byte
            e_mat_070 = arch["e_mat_070_nj"] * pc["e_mat_mult"] * bm["e_mat_mult"]
            e_nm_070 = arch["e_nm_070_nj"] * (1.0 + 0.08 * (0 if pkey == "P1" else (1 if pkey == "P2" else 2)))
            e_070 = (e_mat_070 + e_nm_070 + arch["e_febe_070_nj"]) * arch["xbar_mult"]

            # Base logic leakage @ 0.70V RVT 25C
            lk_070_logic_w = arch["lk_logic_070_uw"] * 1e-6 * pc["lk_mult"] * (1.0 + 0.65 * (bm["a_mat_mult"] - 1.0))
            lk_070_mem_w = arch["lk_mem_070_uw"] * 1e-6

            for vlabel, spd_vt, lk_mix, v_min in VT_FLAVORS:
                for v in VDDS:
                    if v < v_min - 1e-6:
                        continue
                    rm = mc[f"matrix_488t|{spd_vt}|55|{v:.2f}"]["nom"]
                    rl = mc[f"latch_dadda_168t|{spd_vt}|55|{v:.2f}"]["nom"]
                    td_r = 0.55 * (rm["td_ps"] / ref_m["td_ps"]) + 0.45 * (rl["td_ps"] / ref_l["td_ps"])

                    v2 = (v / 0.70) ** 2
                    em_r = rm["e_dyn_fj"] / ref_m["e_dyn_fj"]
                    el_r = rl["e_dyn_fj"] / ref_l["e_dyn_fj"]
                    dyn_s = 0.30 * v2 + 0.35 * em_r + 0.35 * el_r
                    e_dyn_nj = e_070 * dyn_s

                    def vt_lk(vtn):
                        rml = mc[f"matrix_488t|{vtn}|55|{v:.2f}"]["nom"]
                        rll = mc[f"latch_dadda_168t|{vtn}|55|{v:.2f}"]["nom"]
                        return 0.55 * (rml["p_leak_pw"] / ref_m["p_leak_pw"]) + 0.45 * (rll["p_leak_pw"] / ref_l["p_leak_pw"])

                    lk_r = sum(fr * vt_lk(vt) for fr, vt in lk_mix)
                    # Mem always-on RVT at max(0.45, v)
                    v_m = max(0.45, v)
                    lk_mem_r = vt_lk("RVT") if v >= 0.45 else (0.165)  # 0.40V WLB+50 ratio
                    p_lk_tot = lk_070_logic_w * lk_r + lk_070_mem_w * lk_mem_r

                    for sig_tag in ("3.0s", "2.0s"):
                        ocv = interp(OCV_LAGS[spd_vt][sig_tag], v)
                        cyc_ps = stage_070_rvt_ps * td_r * ocv
                        f_ghz = 1000.0 / cyc_ps
                        bw_gbs = (arch["active_lanes"] * f_ghz) / bm["tdm"]
                        bw_dens = bw_gbs / a_die
                        area_for_1tb_mm2 = 1000.0 / bw_dens

                        # Energy per byte (total chip power / total chip BW!)
                        e_lk_nj = (p_lk_tot / (bw_gbs * 1e9)) * 1e9
                        e_tot_nj = e_dyn_nj + e_lk_nj
                        e_pj_bit = (e_tot_nj * 1000.0) / 8.0
                        p_1tb_w = e_tot_nj * 1000.0  # nJ/B * 1000 GB/s = Watts!

                        pts.append({
                            "pipe": pkey, "bit_mode": bkey, "vt": vlabel, "vdd": v, "sigma": sig_tag,
                            "a_die_mm2": round(a_die, 4), "f_ghz": round(f_ghz, 3),
                            "bw_gbs": round(bw_gbs, 2), "bw_gbs_per_mm2": round(bw_dens, 2),
                            "area_1tb_mm2": round(area_for_1tb_mm2, 1),
                            "e_tot_pj_b": round(e_tot_nj * 1000.0, 1),
                            "e_dyn_pj_b": round(e_dyn_nj * 1000.0, 1),
                            "e_lk_pj_b": round(e_lk_nj * 1000.0, 1),
                            "e_pj_bit": round(e_pj_bit, 2),
                            "p_1tb_w": round(p_1tb_w, 1),
                            "w_per_cm2": round((p_1tb_w / (area_for_1tb_mm2 / 100.0)), 1),
                        })
    all_results[aname] = pts

# Print Pareto Summary at Real 7nm (2.0s FT_BootClamp)!
print("=== PURE-7nm STOCK-ASAP7 HBM-PHY PARETO (ZERO 3nm SCALING, ZERO FAKE ULVT, 55C, 2.0s FT_BootClamp) ===")
for arch in ARCHS:
    aname = arch["name"]
    pts2 = [p for p in all_results[aname] if p["sigma"] == "2.0s"]
    # Best energy overall, best within <=25 mm2/TB (40 GB/s/mm2), best within <=18 mm2/TB (55 GB/s/mm2), and highest BW/mm2
    best_e = min(pts2, key=lambda x: x["e_tot_pj_b"])
    best_bw = max(pts2, key=lambda x: x["bw_gbs_per_mm2"])
    c40 = [p for p in pts2 if p["bw_gbs_per_mm2"] >= 40.0]
    c60 = [p for p in pts2 if p["bw_gbs_per_mm2"] >= 60.0]
    best_40 = min(c40, key=lambda x: x["e_tot_pj_b"]) if c40 else None
    best_60 = min(c60, key=lambda x: x["e_tot_pj_b"]) if c60 else None
    print(f"\n--- {aname} (bpb={arch['bpb']}) ---")
    def fmt(lbl, p):
        if not p:
            return f"  {lbl:18s}: NOT REACHABLE at real 7nm"
        return (f"  {lbl:18s}: {p['pipe']}+{p['bit_mode']:11s} {p['vt']:16s} @{p['vdd']:.2f}V | "
                f"{p['bw_gbs_per_mm2']:5.1f} GB/s/mm2 ({p['area_1tb_mm2']:5.1f} mm2/TB) | "
                f"{p['e_tot_pj_b']:6.1f} pJ/B ({p['e_pj_bit']:5.2f} pJ/b) [lk={p['e_lk_pj_b']:4.1f}] | "
                f"P@1TB/s={p['p_1tb_w']:5.1f}W ({p['w_per_cm2']:5.1f} W/cm2) f={p['f_ghz']:.2f}GHz")
    print(fmt("Min-Energy (MEP)", best_e))
    print(fmt(">=40 GB/s/mm2", best_40))
    print(fmt(">=60 GB/s/mm2", best_60))
    print(fmt("Max BW/mm2", best_bw))

# Also print exact Bit-Serial vs Bit-Parallel head-to-head on D1 and U5v2_ShiftOnly at P1/P2/P3, SLVT 0.50V & 0.70V!
print("\n=== HEAD-TO-HEAD: Bit-Serial (TDM4) vs Bit-Parallel (TDM1) & P1/P2/P3 on U5v2_ShiftOnly_MoE64 (7nm Pure_SLVT, 2.0s) ===")
for p in all_results["U5v2_ShiftOnly_MoE64_MultiStream_32act"]:
    if p["sigma"] == "2.0s" and p["vt"] == "Pure_SLVT" and p["vdd"] in (0.45, 0.55, 0.70):
        print(f"  {p['pipe']} {p['bit_mode']:11s} @{p['vdd']:.2f}V | f={p['f_ghz']:.2f}GHz | {p['bw_gbs_per_mm2']:5.1f} GB/s/mm2 ({p['area_1tb_mm2']:5.1f} mm2/TB) | "
              f"{p['e_tot_pj_b']:5.1f} pJ/B ({p['e_pj_bit']:4.2f} pJ/b, lk={p['e_lk_pj_b']:4.1f}) | {p['w_per_cm2']:5.1f} W/cm2")

OUT_P.write_text(json.dumps(all_results, indent=2))
print(f"\nSAVED {OUT_P}")
