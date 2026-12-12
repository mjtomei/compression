#!/usr/bin/env python3
"""Canonical Stage-4 Final Holistic Arch Regeneration Realism Config & Loader.

Implements Stage 4 of /home/matt/compression/POST_SIGNOFF_COSIM_SPEC.md (locked by Matt)
for BOTH CPU/CXL (%56) and GPU/LLM (%42) final post-signoff table regeneration once
%49 (final Stage-3 32x1 + GPU 32x2 layouts) & %57 (final 4-level SDF-VCD power across U0-D5) close.

DO NOT execute final table overwrites until all 5 Stage-3 signoff JSONs are verified complete!
Prior Step 1/2 GPU, Pass 1/2 CPU, Stage 1/2 co-sim, and baseline reports stay 100% untouched.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

RESULTS_DIR = Path("/home/matt/compression/results")

# Expected %57 Stage-3 full-chip SDF-VCD power JSONs (U0 already landed!)
STAGE3_POWER_FILES: Dict[str, Path] = {
    "U0": RESULTS_DIR / "stage3_u0_fullchip_sdf_vcd_power.json",
    "D1": RESULTS_DIR / "stage3_d1_fullchip_sdf_vcd_power.json",
    "D2": RESULTS_DIR / "stage3_d2_fullchip_sdf_vcd_power.json",
    "D3": RESULTS_DIR / "stage3_d3_fullchip_sdf_vcd_power.json",
    "D5": RESULTS_DIR / "stage3_d5_fullchip_sdf_vcd_power.json",
}
SIGNEDOFF_MASTER_TABLE = RESULTS_DIR / "silicon_signedoff_perf_power_table.json"
B10_HIGHN_OCV_JSON = RESULTS_DIR / "hbm_phy_7nm_mc_highn_is_signoff.json"
B10_OPT_050V_AVFS_SENSITIVITY_JSON = RESULTS_DIR / "hbm_phy_7nm_mc_050v_avfs_direct_is.json"  # Sensitivity/Appendix ONLY (AVFS dropped from primary!)
B2_A8_SIGNOFF_JSON = RESULTS_DIR / "b2_a8_bootclamp_exactnorm_signoff.json"  # %33 3/3 SEALED: exactnorm_p7=2.6893, tans4b_p8=2.7006, softmax_p11=2.7554, u0_w1_bootclamp=2.7923 GHz
B11_SRAM_8T_JSON = RESULTS_DIR / "hbm_pareto_compiled_srams_8t_signoff.json"
B11_SRAM_8T_DIR = Path("/home/matt/compression/hbm_pareto_srams_8t")
# Stage-1 Locked Rev-2 Verilator Co-Sim Anchors (D11/D12/D15 closed!)
CPU_REV2_UNIFIED_ALL21_JSON = RESULTS_DIR / "cpu_rev2_4561851b_unified_all21_matrix.json"
CPU_REV2_SCALED_DBC_2X_JSON = RESULTS_DIR / "cpu_rev2_9ea53754_scaled_dbc_all21_2x.json"
GPU_REV2_STAGE1_JSON = RESULTS_DIR / "gpu_rev2_stage1_verilator_cosim.json"
GPU_REV2_ZEROSHOT_LOO19_JSON = RESULTS_DIR / "gpu_rev2_verilator_zeroshot_loo19.json"
# Monograph E1 Hardware-Accurate Encode->Decode Round-Trip BPB (27.66M blocks, 0 mismatches!)
E1_HW_CODER_EXACT_JSON = RESULTS_DIR / "e1_hw_coder_exact_eval.json"
E1_M1024_SILICON_JSON = RESULTS_DIR / "e1_m1024_coder_silicon_signoff.json"  # %33 0-DRC M=1024 softmax_p11=2.7601 & tans4b_p8=2.7361 GHz!
E1_LOCKED_CODER_M = 1024  # Locked 10-bit M=1024 rANS coder silicon (0 extra lanes, +2,343.3 um2/lane 7nm!)
# End-to-End Silicon-to-Arch BIST-Clamped M=1024 Pipeline (%52 -> %31 -> %56/%42/%39)
# Matt-approved single conservative worst_op_point_envelope[codec] valid across ALL voltages (0.70/0.55/0.50V) & R1/R2!
B2_BIST_SAMPLED_CHIPS_JSON = RESULTS_DIR / "b2_bist_sampled_chip_clamps.json"
E1_M1024_BIST_CLAMPED_EVAL_JSON = RESULTS_DIR / "e1_m1024_bist_clamped_eval.json"
WHOLE_BANK_M1024_BIST_PROOF_JSON = RESULTS_DIR / "whole_bank_m1024_bist_verilator_proof.json"  # %54 98,304/98,304 bits 0 mism, 0.00 HBM burst penalty!
B2_BPB_AREA_YIELD_TRADEOFF_JSON = RESULTS_DIR / "bpb_vs_area_vs_yield_tradeoff_curves.json"  # %52 2D (Y_IP x z_loc) BSIM4 tradeoff grid (0.00 mm2 parity!)
CTRL_REV2_HARDENED_JSON = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache_rev2/ctrl_rev2_hardened.json")  # %50 0-DRC e8afff89 15,365-FF Rev-2 ctrl (0.597G TT / 0.453G 4.8s Sync)
CTRL_REV2_ROUTED_GLS_JSON = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/reports/rev2_routed_gls_signoff.json")  # %54 independent post-route 8T GLS (c4b8a090/e8afff89, 21/21 TB + 7/7 13,617-cyc 0 mism)
FULLCHIP_SDF_GLS_JSON = RESULTS_DIR / "hbm_pareto_fullchip_sdf_gls.json"  # %55 975,226-cell 4-level zero-blackbox pc_bank_u0_rev2 SDF-GLS (Sec 15, 7/7 GREEN, 6/6 128b bit-exact CRCs, V=0/0/0!)
STAGE3_REV2_VCD_POWER_AUDIT_JSON = RESULTS_DIR / "stage3_rev2_vcd_power_audit.json"  # %57 48/48 unified Rev-2 CPU+GPU + 6x B11 8T SDF-VCD power (100% cov, 0 NaNs)
ALL5_REV2_8T_FULLCHIP_POWER_JSON = RESULTS_DIR / "all5_rev2_8t_baked_fullchip_power_rollup.json"  # %57 ALL-5 (U0-D5) v3.0 99.95% Global-Safe 4-level Unified Rev-2 + 8T + 587-baked SDF-VCD rollup (180 replays, 0 NaNs!)
GPU_REV2_E1_M1024_BIST_JSON = RESULTS_DIR / "gpu_rev2_e1_m1024_bist_clamped.json"  # %42 608-run/2,240-pt ZERO-PROXY e8afff89 (0.4535G, N_sub=3) GPU Stage-4 Verilator regen (0 timeouts, 0 <0.95x!)
CPU_REV2_E1_M1024_BIST_JSON = RESULTS_DIR / "cpu_rev2_e1_m1024_bist_clamped.json"  # %56 ZERO-PROXY e8afff89 (0.4535G, N_sub=3) CPU Scaled-DBC Stage-4 Verilator regen
ALL37_APP_VCD_SDF_POWER_JSON = RESULTS_DIR / "all37_app_hero4_vcd_sdf_power.json"  # %55/%57 all-37-app (21 CPU + 16 GPU) real 3D-.spef VCD+SDF power audit across all 4 Hero Architectures x 5 Codecs
HERO4_ALL5_RIGHTSIZED_SPEC_JSON = RESULTS_DIR / "hero4_all5_rightsized_silicon_spec.json"  # Canonical 4-Hero (+384/512GBs fallback) x All-5-Codec (U0..D5) x 3-Rail silicon spec (0.0000 match to v3.0 & %57)
GPU_BW_LIMITER_AUDIT_JSON = RESULTS_DIR / "gpu_rev2_verilator_rightsized_bw_limiter_audit.json"  # %42 live Verilator 1.0/1.5 TB/s/stk codec-lane rate-limiter audit (584 runs, 0 timeouts, max drop -0.02%!)
CPU_BW_LIMITER_AUDIT_JSON = RESULTS_DIR / "cpu_rev2_rightsized_bw_limiter_audit.json"  # %56 cycle-by-cycle 256 GB/s DDR5 & 128 GB/s CXL rate-limiter audit across 21 CPU apps x 5 Codecs
PER_LANE_ICGX4_POWER_JSON = RESULTS_DIR / "per_lane_icgx4_silicon_vcd_power.json"  # %57 physical 3D-.spef Per-Lane ICGx4 SDF-VCD proof (9/9 ALL SEALED!)
FULLCHIP_LAYOUTS_JSON = RESULTS_DIR / "hbm_pareto_fullchip_layouts.json"  # %49 master 27/27 0-DRC silicon layout rollup (incl. 9/9 Hero ICGx4 & 394.34MB 32-PC GDS!)
PDN_CLOSURE_POWER_DELTA_JSON = RESULTS_DIR / "pdn_closure_vcd_power_delta.json"  # %57 honest pre-vs-post-PDN+antenna 3D-.spef SDF-VCD power delta (Wave 0 u0_gpu_w1_0: +1.3% @0.70V / +2.0% @0.50V!)
BIST_CLAMP_ENVELOPE_KEY = "worst_op_point_envelope"
SIGNOFF_QUANTILE_DIES: Tuple[str, ...] = (
    "die_p99_95_ip_avg",  # Primary P99.95 whole-chip die (z_g=3.29s, 3.1-3.9% clamped, closes B5!)
    "die_p99_99_ip_avg",  # P99.99 slow wafer die (z_g=3.72s, graceful degradation beyond 99.95%)
    "die_p4p0s",          # 4.0-sigma slow wafer die (z_g=4.0s)
    "die_p4p8s",          # 4.8-sigma extreme slow wafer die (z_g=4.8s)
)
WORST_CASE_STRESS_DIES: Tuple[str, ...] = ("wc_spatial_hotspot",)
# Matt-locked whole-chip wafer sensitivity curve (drops single-lane die_p99_95_worst_lane whole-chip striping!):
DIE_CORNER_ORDER: Tuple[str, ...] = (
    "nominal",
    "median",
    "p95",
    "die_p99_95_ip_avg",
    "die_p99_99_ip_avg",
    "die_p4p0s",
    "die_p4p8s",
)

# LOCKED MATT DIRECTIVE (Dec 7 Night): DROP AVFS COMPLETELY!
# 100% pure Single-Rail Fixed-Voltage WORST-CASE SYNC across 0.70V / 0.55V / 0.50V:
#   - Non-clampable logic (%33 3/3 SEALED A8: exactnorm_p7=2.6893, tans4b_p8=2.7006, softmax_p11=2.7554 GHz + ctrl=1.415 GHz):
#       DIRECT 4.8-sigma Sync MPFP IS from results/hbm_phy_7nm_mc_highn_is_signoff.json
#   - Clampable matvec tiles:
#       Primary = real physical B2 FT_BootClamp (u0_gpu_w1_r0_c0_bootclamp=2.7923 GHz, DIRECT 3.0-sigma Sync N=2,000)
#       Companion = Pure 4.8-sigma Zero-Clamp Sync (DIRECT 4.8-sigma Sync MPFP IS everywhere)
#   - SRAMs: Compact v2 8T SRAMs (1.262x 6T weighted, copy_24kb_8t = 1.162x -> +2.23% on U0)
OCV_BASIS_MODE = "NO_AVFS_FIXED_VOLTAGE_SYNC_GLOBAL_SAFE_99P95_IP_YIELD_ZERO_PROXY"
AVFS_ENABLED = False
NONCLAMP_REPIPELINED_070V_GHZ = 2.6893  # %33 3/3 SEALED min(exactnorm_p7=2.6893, tans4b_p8_m1024=2.7361, softmax_p11_m1024=2.7601)
# REAL HARDENED %50 pc_hbm3e_ctrl_rev2 (e8afff89, 15,365 FFs, 0 DRC) — ZERO PROXY CLOCKS!
CTRL_REV2_FMAX_070V_TT_GHZ = 0.597
CTRL_REV2_FMAX_070V_4P8S_SYNC_GHZ = 0.4535  # 2.205 ns/cycle per-request controller latency!
CTRL_REV2_NS_PER_CYC_070V_4P8S = 2.205
CTRL_REV2_FMAX_050V_TT_GHZ = 0.286
CTRL_REV2_FMAX_050V_4P8S_SYNC_GHZ = 0.1419  # 7.05 ns/cycle
SYNC_NSUB_BY_VDD = {0.70: 3, 0.55: 6, 0.50: 8}  # Real e8afff89 4.8s Sync IS: 0.4535 / 0.1961 / 0.1419 GHz (TT ref N=2/4/4)
SYNC_NSUB_TT_REF_BY_VDD = {0.70: 2, 0.55: 4, 0.50: 4}
LOCKED_GLOBAL_SAFE_TABLE_JSON = RESULTS_DIR / "no_avfs_sync_b2_a8_b10_signoff_table.json"

# Locked GPU LLM Capacity Realism Reserves (Matt)
GPU_KV_SAFETY_BUFFER_FRAC = 0.05          # Explicit 5% KV-cache dynamic safety margin
GPU_TRAINING_MUTABLE_RESERVE_FRAC = 0.10  # Explicit 10% mutable training-state reserve

# HBM4 Base Die Physical Envelope (Rule 4)
HBM4_BASE_DIE_TOTAL_MM2 = 110.0
HBM4_BASE_DIE_USABLE_MM2 = 65.0
HBM4_BASE_DIE_THERMAL_CEILING_W = 15.0

# 7nm ASAP7 -> 3nm N3 Scaling Factors (consistent with GPU_REGIME2_PACKAGE_LAYOUT.md)
SCALE_7NM_TO_3NM_AREA = 0.45  # Combined logic+SRAM effective area scaling (refined by %49 final macro mix)
SCALE_7NM_TO_3NM_POWER = 0.55 # Dynamic energy scaling at matched Vdd


@dataclass(frozen=True)
class Stage4DesignPoint:
    key: str
    codec: str               # U0, D1, D2, D3, D5
    regime: str              # R1 (32x1), R2 (32x2), CXL_2x2
    node: str                # 3nm, 7nm
    placement: str           # on_chip_gpu_hero, on_chip_edge_1_2stack, io_chiplet_2stack_iod, hbm4_base_die, cxl_aic_ceiling
    vdd_v: float
    vt_corner: str           # SLVT_55C, LVT_90C
    n_subctrl: int           # N=1 (0.70V), N=2 (0.55V), N=3 (0.50V)
    stacks_per_module: int   # 1 (per-stack), 2 (per IOD), 6 (H200), 8 (B200)
    est_3nm_area_per_stack_mm2: float
    est_3nm_area_6stack_mm2: Optional[float]
    est_3nm_area_8stack_mm2: Optional[float]
    allowed_targets: Tuple[str, ...]
    label: str
    scope_note: str


# Locked Matt Final 5-Architecture Hero Set (Dec 9 Lock — Zero-Proxy e8afff89 + Live Verilator BW-Limiter + Real All-37-App 3D-.spef VCD+SDF)
HERO_ARCHITECTURES: List[Dict[str, object]] = [
    {
        "hero_id": "ARCH_1_GPU_ONCHIP_U0",
        "name": "Arch 1 — GPU On-Chip (3nm @ 0.70V, 0 ns UCIe, Monolithic Compute Die)",
        "simulated_end_to_end": True,
        "codec": "U0",
        "regime": "R1_1p0_and_R2_1p5",
        "host_bw_gbs_per_unit": 1500.0,
        "mem_bw_gbs_per_unit": 1000.0,
        "placement": "on_chip_gpu_die",
        "by_vdd": {
            "0.70V_R1": {"lanes_per_pc": 9,  "lanes_total": 288, "n_sub": 3, "area_3nm_mm2_per_stk": 8.8,  "area_3nm_6stk_mm2": 52.8, "mean_3nm_w": 3.49, "wc_avg_3nm_w": 15.61, "wc_pk_3nm_w": 25.18},
            "0.70V_R2": {"lanes_per_pc": 14, "lanes_total": 448, "n_sub": 3, "area_3nm_mm2_per_stk": 12.5, "area_3nm_6stk_mm2": 75.0, "mean_3nm_w": 3.84, "wc_avg_3nm_w": 17.25, "wc_pk_3nm_w": 37.70},
        },
        "proof": "6.5-9.2% of 814 mm2 H200 die, 0 ns UCIe; %42 live Verilator R2 sm90__gemv=1.1538x Seen&HO, -0.02% worst cap drop @ 1.50 TB/s/stk!",
    },
    {
        "hero_id": "ARCH_2_GPU_HBM4_BASEDIE_U0",
        "name": "Arch 2 — GPU HBM4 Base Die (3nm @ 0.50V / 0.55V, <=65 mm2, <=15 W/stk, 0 Compute-Die Area)",
        "simulated_end_to_end": True,
        "codec": "U0",
        "regime": "R1_1p0",
        "host_bw_gbs_per_unit": 1000.0,
        "mem_bw_gbs_per_unit": 1000.0,
        "placement": "hbm4_base_die",
        "by_vdd": {
            "0.50V": {"lanes_per_pc": 37, "lanes_total": 1184, "n_sub": 8, "area_3nm_mm2_per_stk": 32.7, "mean_3nm_w": 2.36, "wc_avg_3nm_w": 8.38, "wc_pk_3nm_w": 13.03},
            "0.55V": {"lanes_per_pc": 20, "lanes_total": 640,  "n_sub": 6, "area_3nm_mm2_per_stk": 18.8, "mean_3nm_w": 2.39, "wc_avg_3nm_w": 9.52, "wc_pk_3nm_w": 15.09},
        },
        "proof": "SOLE codec closing BOTH <=65 mm2 AND <=15 W Base Die even at Peak-Cycle (13.03 W < 15 W @ 0.50V; D1=27.1 W OVER)!",
    },
    {
        "hero_id": "ARCH_3_GPU_UCIE_2STK_IOD_U0",
        "name": "Arch 3 — GPU UCIe-A 2-Stack I/O Chiplet (3nm @ 0.55V / 0.50V, <=40 W/stk, 0 Compute-Die Area)",
        "simulated_end_to_end": True,
        "codec": "U0",
        "regime": "R2_1p5",
        "host_bw_gbs_per_unit": 1500.0,
        "mem_bw_gbs_per_unit": 1000.0,
        "placement": "ucie_a_2stack_iod",
        "by_vdd": {
            "0.55V": {"lanes_per_pc": 30, "lanes_total": 960,  "n_sub": 6, "area_3nm_mm2_per_stk": 26.3, "mean_3nm_w": 2.63, "wc_avg_3nm_w": 10.18, "wc_pk_3nm_w": 21.64},
            "0.50V": {"lanes_per_pc": 55, "lanes_total": 1760, "n_sub": 8, "area_3nm_mm2_per_stk": 46.1, "mean_3nm_w": 2.66, "wc_avg_3nm_w": 8.95,  "wc_pk_3nm_w": 18.42},
        },
        "proof": "~2x lower power than On-Chip + 0 GPU die area; %42 live Verilator clean_closure_at_1p50tbs=True (-0.02% max drop, R2 gemv=1.1538x Seen&HO, 4/6 Seen & 3/6 HO cliffs)!",
    },
    {
        "hero_id": "ARCH_4_CPU_ONPKG_HBM_CACHE_D2",
        "name": "Arch 4 — CPU On-Package HBM DRAM-Cache (On-Chip 0.70V or cIOD 0.55V, DDR5 100ns / CXL 300ns, <=35 W)",
        "simulated_end_to_end": True,
        "codec": "D2 (primary; D3 high-CR & U0 lean options)",
        "regime": "CPU_512GBs_strict_or_256GBs_gmean",
        "host_bw_gbs_per_unit": 512.0,
        "mem_bw_gbs_per_unit": 1000.0,
        "placement": "cpu_onchip_or_ciod",
        "by_vdd": {
            "D2_512G_0.70V": {"lanes_total": 339, "area_3nm_mm2": 27.8, "mean_3nm_w": 5.07, "wc_avg_3nm_w": 7.82, "wc_pk_3nm_w": 166.49},
            "D2_512G_0.55V": {"lanes_total": 731, "area_3nm_mm2": 59.9, "mean_3nm_w": 3.80, "wc_avg_3nm_w": 5.40, "wc_pk_3nm_w": 97.31},
            "D2_256G_0.70V": {"lanes_total": 170, "area_3nm_mm2": 13.9, "mean_3nm_w": 4.14, "wc_avg_3nm_w": 6.89, "wc_pk_3nm_w": 83.36},
            "D2_256G_0.55V": {"lanes_total": 366, "area_3nm_mm2": 30.0, "mean_3nm_w": 2.82, "wc_avg_3nm_w": 4.42, "wc_pk_3nm_w": 48.61},
            "D3_256G_0.55V": {"lanes_total": 387, "area_3nm_mm2": 95.3, "mean_3nm_w": 9.29, "wc_avg_3nm_w": 13.50, "wc_pk_3nm_w": 142.00},
            "U0_512G_0.70V": {"lanes_total": 147, "area_3nm_mm2": 4.2,  "mean_3nm_w": 0.88, "wc_avg_3nm_w": 1.13, "wc_pk_3nm_w": 13.67},
        },
        "proof": "%56 live Verilator (1,304 runs, 0 timeouts): 128G stalls 211-279ns; 256G cuts wait <=4.1ns (-0.5%..+2.3% gmean); 512G closes strict <=1% worst-app on D2 (2.63x Seen / 1.93x HO)!",
    },
    {
        "hero_id": "ARCH_5_OFFPKG_CXL3_AIC_D5_D3",
        "name": "Arch 5 — Off-Package CXL 3.0 Type-3 Add-In Card / AIC (3nm @ 0.55V / 0.50V, <=150 W avg / 300 W TDP, NO HBM)",
        "simulated_end_to_end": False,
        "scope_disclosure": "Silicon + M=1024 Capacity + Real 21-App 3D-.spef VCD+SDF Power Closure (no separate HBM-less CXL card CPU IPC Verilator sim).",
        "codec": "D5 (max-cap) / D3 (<75 W passive slot)",
        "regime": "CXL3_AIC_128GBs",
        "host_bw_gbs_per_unit": 128.0,
        "mem_bw_gbs_per_unit": 128.0,
        "placement": "offpkg_cxl3_aic",
        "by_vdd": {
            "D5_0.55V": {"lanes_total": 193, "area_3nm_mm2": 139.3, "mean_3nm_w": 27.85, "wc_avg_3nm_w": 45.00, "wc_pk_3nm_w": 268.54},
            "D5_0.50V": {"lanes_total": 334, "area_3nm_mm2": 240.8, "mean_3nm_w": 26.34, "wc_avg_3nm_w": 40.32, "wc_pk_3nm_w": 222.37},
            "D3_0.55V": {"lanes_total": 194, "area_3nm_mm2": 47.8,  "mean_3nm_w": 7.34,  "wc_avg_3nm_w": 11.99, "wc_pk_3nm_w": 70.72},
            "D3_0.50V": {"lanes_total": 335, "area_3nm_mm2": 82.4,  "mean_3nm_w": 6.93,  "wc_avg_3nm_w": 10.72, "wc_pk_3nm_w": 58.46},
        },
        "proof": "ONLY product where D5 (3.15x Seen / 1.92x HO) closes single-reticle + <300 W TDP; D3 fits a <75 W passive PCIe slot!",
    },
]

# Locked Stage-4 Design Point Registry (Aligned to Matt's 4 Hero Architectures + Honest SDF-VCD Thermal Placement)
STAGE4_DESIGN_POINTS: List[Stage4DesignPoint] = [
    # HERO 1 (GPU + CPU R1 Base Die & On-Chip)
    Stage4DesignPoint(
        key="U0_3nm_050V_LVT90_N8_R1_BaseDie",
        codec="U0", regime="R1", node="3nm", placement="hbm4_base_die",
        vdd_v=0.50, vt_corner="LVT_90C", n_subctrl=8, stacks_per_module=1,
        est_3nm_area_per_stack_mm2=32.7, est_3nm_area_6stack_mm2=196.2, est_3nm_area_8stack_mm2=261.6,
        allowed_targets=("gpu_6stack_h200", "gpu_8stack_b200", "cpu_dram_cache"),
        label="[HERO 1] 3nm HBM4 Base Die U0 @ 0.50V R1 (1.0 TB/s, 37L/PC, 32.7 mm², 11.92 W <= 15 W)",
        scope_note="HEADLINE GPU R1 BASE DIE HERO: Closes BOTH <=65 mm² & <=15 W Base Die (11.92 W, 1.46 pJ/b, -0.58 pJ/b net CPU saving, 1.20 W PT).",
    ),
    Stage4DesignPoint(
        key="U0_3nm_055V_LVT90_N6_R1_BaseDie",
        codec="U0", regime="R1", node="3nm", placement="hbm4_base_die",
        vdd_v=0.55, vt_corner="LVT_90C", n_subctrl=6, stacks_per_module=1,
        est_3nm_area_per_stack_mm2=18.8, est_3nm_area_6stack_mm2=112.8, est_3nm_area_8stack_mm2=150.4,
        allowed_targets=("gpu_6stack_h200", "gpu_8stack_b200", "cpu_dram_cache"),
        label="[HERO 1b] 3nm HBM4 Base Die U0 @ 0.55V R1 (1.0 TB/s, 20L/PC, 18.8 mm², 13.72 W <= 15 W)",
        scope_note="Compact 3nm Base Die Hero: 46.2 mm² area margin inside 65 mm² & 13.72 W <= 15 W ceiling (1.71 pJ/b, 1.11 W PT).",
    ),
    Stage4DesignPoint(
        key="U0_7nm_055V_SLVT_N6_R1_BaseDie",
        codec="U0", regime="R1", node="7nm", placement="hbm4_base_die",
        vdd_v=0.55, vt_corner="SLVT_55C", n_subctrl=6, stacks_per_module=1,
        est_3nm_area_per_stack_mm2=60.4, est_3nm_area_6stack_mm2=362.4, est_3nm_area_8stack_mm2=483.2,
        allowed_targets=("cpu_dram_cache", "gpu_6stack_h200", "gpu_8stack_b200"),
        label="[HERO 1c] 7nm HBM4 Base Die U0 @ 0.55V R1 (20L/PC, 60.4 mm² vs 69.5 mm² ZC overflow)",
        scope_note="Global-Safe FT_BootClamp ENABLES 7nm U0 Base Die area closure (<65 mm², -13.2% vs ZC); 24.87 W GPU / 3.77 W CPU W1 @ 7nm.",
    ),
    Stage4DesignPoint(
        key="U0_3nm_070V_N3_R1_OnChip",
        codec="U0", regime="R1", node="3nm", placement="on_chip_gpu_hero",
        vdd_v=0.70, vt_corner="SLVT_55C", n_subctrl=3, stacks_per_module=6,
        est_3nm_area_per_stack_mm2=8.8, est_3nm_area_6stack_mm2=52.8, est_3nm_area_8stack_mm2=70.4,
        allowed_targets=("gpu_6stack_h200", "gpu_8stack_b200", "cpu_dram_cache"),
        label="[HERO 1d] 3nm On-Chip U0 @ 0.70V R1 (9L/PC, 8.8 mm²/stk = 52.8 mm²/6-stk, 22.74 W/stk)",
        scope_note="Compact on-chip R1 hero (8.8 mm²/stk; routed 9.57 mm²/stk; 3.11 W CPU W1, 1.42 W PT).",
    ),
    # HERO 2 (GPU R2 Right-Sized 1.50 TB/s/stk UCIe-A 2-Stack I/O Chiplet — REPLACES D2 on sustained GPU GEMV!)
    Stage4DesignPoint(
        key="U0_3nm_050V_R2_1p5x_UCIe_IOD",
        codec="U0", regime="R2_1p5x", node="3nm", placement="io_chiplet_2stack_iod",
        vdd_v=0.50, vt_corner="LVT_90C", n_subctrl=8, stacks_per_module=2,
        est_3nm_area_per_stack_mm2=46.1, est_3nm_area_6stack_mm2=276.7, est_3nm_area_8stack_mm2=368.9,
        allowed_targets=("gpu_6stack_h200_iod", "gpu_8stack_b200_iod"),
        label="[HERO 2] 3nm UCIe-A 2-Stack IOD U0 @ 0.50V R2 (1.50 TB/s/stk, 55L/PC, 46.1 mm²/stk, ~9.2 W/stk GEMV)",
        scope_note="HEADLINE GPU R2 IOD HERO: Right-sized 1.50 TB/s/stk (~2x over 731 GB/s sm90__gemv, +15% over 1.30 TB/s ceiling); R2 sm90__gemv=1.1538x Seen&HO!",
    ),
    Stage4DesignPoint(
        key="U0_3nm_055V_R2_1p5x_UCIe_IOD",
        codec="U0", regime="R2_1p5x", node="3nm", placement="io_chiplet_2stack_iod",
        vdd_v=0.55, vt_corner="LVT_90C", n_subctrl=6, stacks_per_module=2,
        est_3nm_area_per_stack_mm2=26.3, est_3nm_area_6stack_mm2=157.6, est_3nm_area_8stack_mm2=210.2,
        allowed_targets=("gpu_6stack_h200_iod", "gpu_8stack_b200_iod"),
        label="[HERO 2b] 3nm UCIe-A 2-Stack IOD U0 @ 0.55V R2 (1.50 TB/s/stk, 30L/PC, 26.3 mm²/stk, ~10.4 W/stk GEMV)",
        scope_note="Compact 3nm UCIe-A 2-stack IOD (52.5 mm²/IOD for 2 stacks, ~10.4 W/stk on sm90__gemv, 0 compute-die area!).",
    ),
    # HERO 3 (D2 HONEST PLACEMENT: Re-scoped OFF sustained 8-stack GPU GEMV -> CPU DDR5 IOD 256 GB/s, CXL 128 GB/s, GPU Training Cold-Tier!)
    Stage4DesignPoint(
        key="D2_3nm_055V_CPU_DDR5_IOD_256GBs",
        codec="D2", regime="DDR5_256GBs", node="3nm", placement="cpu_ddr5_iod",
        vdd_v=0.55, vt_corner="LVT_90C", n_subctrl=2, stacks_per_module=1,
        est_3nm_area_per_stack_mm2=30.1, est_3nm_area_6stack_mm2=None, est_3nm_area_8stack_mm2=None,
        allowed_targets=("cpu_ddr5_iod", "gpu_training_cold_tier"),
        label="[HERO 3] 3nm CPU DDR5 IOD D2 @ 0.55V (256 GB/s = 2.3x peak, 366L, 30.1 mm², 18.5 W @ 112GB/s / 4.05 W W1)",
        scope_note="HONEST D2 PLACEMENT: Re-scoped off sustained 8-stk GPU GEMV (~840W thermal wall) to 256 GB/s CPU DDR5 IOD + optional 70B AdamW Act-Ckpt cold-tier.",
    ),
    Stage4DesignPoint(
        key="D2_3nm_050V_CPU_DDR5_IOD_256GBs",
        codec="D2", regime="DDR5_256GBs", node="3nm", placement="cpu_ddr5_iod",
        vdd_v=0.50, vt_corner="LVT_90C", n_subctrl=2, stacks_per_module=1,
        est_3nm_area_per_stack_mm2=51.6, est_3nm_area_6stack_mm2=None, est_3nm_area_8stack_mm2=None,
        allowed_targets=("cpu_ddr5_iod", "gpu_training_cold_tier"),
        label="[HERO 3b] 3nm CPU DDR5 IOD D2 @ 0.50V (256 GB/s, 632L, 51.6 mm², 15.2 W @ 112GB/s / 3.77 W W1)",
        scope_note="Ultra-low-power 0.50V CPU DDR5 IOD (15.2 W @ 112 GB/s peak llm_fp32_infer, 3.77 W CPU W1; 25.8 mm² / 1.89 W W1 at 128 GB/s CXL AIC).",
    ),
    # HERO 4 (D3 & D5 Dedicated CXL 3.0 AIC 128 GB/s Guardbanded)
    Stage4DesignPoint(
        key="D3_3nm_055V_CXL3_AIC_128GBs",
        codec="D3", regime="CXL_128GBs", node="3nm", placement="cxl3_aic_128gbs",
        vdd_v=0.55, vt_corner="LVT_90C", n_subctrl=1, stacks_per_module=1,
        est_3nm_area_per_stack_mm2=47.9, est_3nm_area_6stack_mm2=None, est_3nm_area_8stack_mm2=None,
        allowed_targets=("cxl_aic_128gbs",),
        label="[HERO 4a] 3nm CXL 3.0 AIC D3 @ 0.55V (128 GB/s, 194L, 47.9 mm², 7.2 W CPU W1 / 75.3 W sat)",
        scope_note="Dedicated 128 GB/s CXL 3.0 AIC (2.94x CPU Seen / 1.94x HO net; CXL3 Dense-8 1.001x vs Q4U, 1.94x vs DM; 82.4 mm² / 6.8 W W1 @ 0.50V).",
    ),
    Stage4DesignPoint(
        key="D5_3nm_050V_CXL3_AIC_128GBs",
        codec="D5", regime="CXL_128GBs", node="3nm", placement="cxl3_aic_128gbs",
        vdd_v=0.50, vt_corner="LVT_90C", n_subctrl=1, stacks_per_module=1,
        est_3nm_area_per_stack_mm2=240.9, est_3nm_area_6stack_mm2=None, est_3nm_area_8stack_mm2=None,
        allowed_targets=("cxl_aic_128gbs",),
        label="[HERO 4b] 3nm CXL 3.0 AIC D5 @ 0.50V (128 GB/s, 334L, 240.9 mm², 24.9 W CPU W1 / 229.2 W sat < 300 W TDP)",
        scope_note="Maximum-capacity 128 GB/s CXL 3.0 AIC ceiling (3.15x CPU Seen / 1.92x HO net; CXL3 Dense-8 1.013x vs Q4U, 1.96x vs DM; 139.3 mm² @ 0.55V).",
    ),
]


def check_stage3_readiness() -> Dict[str, bool]:
    status = {k: p.exists() for k, p in STAGE3_POWER_FILES.items()}
    status["master_table"] = SIGNEDOFF_MASTER_TABLE.exists()
    status["b10_highn_ocv_sync"] = B10_HIGHN_OCV_JSON.exists()
    status["b2_a8_closed_macros"] = B2_A8_SIGNOFF_JSON.exists()
    status["b11_compact_8t_sram_json"] = B11_SRAM_8T_JSON.exists()
    status["b11_sram_8t_dir"] = B11_SRAM_8T_DIR.exists()
    status["cpu_rev2_all21_1008"] = CPU_REV2_UNIFIED_ALL21_JSON.exists()
    status["cpu_rev2_scaled_dbc_252"] = CPU_REV2_SCALED_DBC_2X_JSON.exists()
    status["gpu_rev2_stage1"] = GPU_REV2_STAGE1_JSON.exists()
    status["gpu_rev2_zeroshot_loo19"] = GPU_REV2_ZEROSHOT_LOO19_JSON.exists()
    status["e1_hw_coder_exact"] = E1_HW_CODER_EXACT_JSON.exists()
    status["e1_m1024_silicon"] = E1_M1024_SILICON_JSON.exists()
    status["b2_bist_sampled_chips"] = B2_BIST_SAMPLED_CHIPS_JSON.exists()
    status["e1_m1024_bist_clamped_eval"] = E1_M1024_BIST_CLAMPED_EVAL_JSON.exists()
    status["whole_bank_m1024_bist_proof"] = WHOLE_BANK_M1024_BIST_PROOF_JSON.exists()
    status["b2_bpb_area_yield_tradeoff"] = B2_BPB_AREA_YIELD_TRADEOFF_JSON.exists()
    status["ctrl_rev2_hardened"] = CTRL_REV2_HARDENED_JSON.exists()
    status["ctrl_rev2_routed_gls"] = CTRL_REV2_ROUTED_GLS_JSON.exists()
    status["fullchip_4level_sdf_gls"] = FULLCHIP_SDF_GLS_JSON.exists()
    status["stage3_rev2_ctrl_vcd_power"] = STAGE3_REV2_VCD_POWER_AUDIT_JSON.exists()
    status["all5_rev2_8t_fullchip_power"] = ALL5_REV2_8T_FULLCHIP_POWER_JSON.exists()
    status["gpu_rev2_e1_m1024_bist"] = GPU_REV2_E1_M1024_BIST_JSON.exists()
    status["cpu_rev2_e1_m1024_bist"] = CPU_REV2_E1_M1024_BIST_JSON.exists()
    status["all37_app_hero4_vcd_sdf_power"] = ALL37_APP_VCD_SDF_POWER_JSON.exists()
    status["hero4_all5_rightsized_spec"] = HERO4_ALL5_RIGHTSIZED_SPEC_JSON.exists()
    status["gpu_bw_limiter_audit"] = GPU_BW_LIMITER_AUDIT_JSON.exists()
    status["cpu_bw_limiter_audit"] = CPU_BW_LIMITER_AUDIT_JSON.exists()
    status["per_lane_icgx4_power"] = PER_LANE_ICGX4_POWER_JSON.exists()
    status["fullchip_layouts_27of27"] = FULLCHIP_LAYOUTS_JSON.exists()
    status["pdn_closure_power_delta"] = PDN_CLOSURE_POWER_DELTA_JSON.exists()
    return status


def load_b10_no_avfs_sync_ocv_multipliers() -> Optional[dict]:
    """Load 100% DIRECT NO-AVFS Fixed-Voltage Sync OCV multipliers across 0.70V / 0.55V / 0.50V.

    ZERO AVFS assumed anywhere (locked Matt directive):
      - Non-clampable logic (blk_exactnorm, blk_tans4b, ctrl): DIRECT 4.8s Sync MPFP IS (ocv_sync_4p8s_is)
      - Clampable matvec tiles (wg_w1, wg_head):
          * Primary (B2 FT_BootClamp): DIRECT 3.0s Sync High-N MC (ocv_sync_3p0s_cons = max(emp, ln))
          * Transparent Companion (Zero-Clamp): DIRECT 4.8s Sync MPFP IS (ocv_sync_4p8s_is)
    """
    if not B10_HIGHN_OCV_JSON.exists():
        return None
    with open(B10_HIGHN_OCV_JSON, "r") as f:
        raw = json.load(f)
    out = {
        "basis": OCV_BASIS_MODE,
        "avfs_enabled": AVFS_ENABLED,
        "nonclamp_070v_ghz": NONCLAMP_REPIPELINED_070V_GHZ,
        "sync_070v": {},
        "sync_055v": {},
        "sync_050v": {},
    }
    setup = raw.get("setup_highn_and_mpfp", {})
    td0_070 = {}
    for k, v in setup.items():
        if abs(float(v.get("vdd", 0.0)) - 0.70) < 1e-3:
            td0_070[v.get("macro", k)] = float(v["linear_sensitivity"]["td0_ps"])
    for k, v in setup.items():
        macro = v.get("macro", k)
        vdd = float(v.get("vdd", 0.0))
        if abs(vdd - 0.70) < 1e-3:
            bucket = "sync_070v"
        elif abs(vdd - 0.55) < 1e-3:
            bucket = "sync_055v"
        elif abs(vdd - 0.50) < 1e-3:
            bucket = "sync_050v"
        else:
            continue
        sc = v["sync_crude"]
        sm = v["sync_mpfp_is"]
        td0 = float(v["linear_sensitivity"]["td0_ps"])
        ocv_3p0s_ln = float(sc["ocv_lognorm"]["3.0s"])
        ocv_3p0s_emp = float(sc["ocv_empirical_3p0s"])
        out[bucket][macro] = {
            "v_delay_ratio_vs_070v": round(td0 / td0_070[macro], 4) if macro in td0_070 else 1.0,
            "ocv_sync_4p8s_is": float(sm["ocv_is_exact_4p8s"]),
            "ocv_sync_4p8s_ln": float(sc["ocv_lognorm"]["4.8s"]),
            "tail_4p8s_is_vs_ln": float(sm["tail_4p8s_is_vs_lognorm_ratio"]),
            "ocv_sync_3p0s_ln": ocv_3p0s_ln,
            "ocv_sync_3p0s_emp": ocv_3p0s_emp,
            "ocv_sync_3p0s_cons": max(ocv_3p0s_ln, ocv_3p0s_emp),
        }
    return out


# Backward-compatible alias pointing strictly to NO-AVFS Sync loader
load_b10_highn_ocv_multipliers = load_b10_no_avfs_sync_ocv_multipliers


def load_b11_compact_8t_sram_deltas() -> Optional[dict]:
    """Load Compact v2 8T SRAM signoff metrics (%53 B11 closure: 1.262x 6T weighted, +2.23% on U0)."""
    if not B11_SRAM_8T_JSON.exists():
        return None
    with open(B11_SRAM_8T_JSON, "r") as f:
        raw = json.load(f)
    sm = raw.get("summary", {})
    macros_out = {}
    for mk, mv in raw.get("macros", {}).items():
        ph = mv.get("physical", {})
        a8 = float(ph.get("area_um2", 0.0))
        a6 = float(ph.get("area_6t_um2", 0.0))
        macros_out[mk] = {
            "area_8t_um2": a8,
            "area_6t_um2": a6,
            "delta_um2": round(a8 - a6, 2),
            "ratio_vs_6t": round(a8 / a6, 4) if a6 > 0 else 1.0,
        }
    rev2_delta_32pc_mm2 = (
        (float(sm.get("unified_rev2_5macros_area_8t_um2", 0.0))
         - float(sm.get("unified_rev2_5macros_area_6t_um2", 0.0))) * 32.0 / 1e6
    )
    return {
        "schema_version": raw.get("schema_version"),
        "weighted_area_ratio_vs_6t": float(sm.get("weighted_area_ratio_vs_6t", 1.262)),
        "mc_050v_min_sigma_eff": float(sm.get("mc_050v_min_sigma_eff", 6.093)),
        "rev2_5macros_area_32pc_8t_mm2": float(sm.get("unified_rev2_5macros_area_32pc_mm2", 0.8044)),
        "rev2_5macros_delta_32pc_mm2": round(rev2_delta_32pc_mm2, 4),
        "copy_24kb_8t_ratio": macros_out.get("sram_copy_24kb_8t", {}).get("ratio_vs_6t", 1.162),
        "macros": macros_out,
    }


def load_e1_hw_coder_exact() -> Optional[dict]:
    """Load %31 Monograph E1 bit-exact HW encode->decode round-trip bpb tables (M=64/256/1024, Seen & Held-Out)."""
    if not E1_HW_CODER_EXACT_JSON.exists():
        return None
    with open(E1_HW_CODER_EXACT_JSON, "r") as f:
        return json.load(f)


def load_locked_global_safe_signoff_table() -> Optional[dict]:
    """Load locked apples-to-apples 99.95% full-IP yield Global-Safe vs True 99.95% Zero-Clamp table."""
    if not LOCKED_GLOBAL_SAFE_TABLE_JSON.exists():
        return None
    with open(LOCKED_GLOBAL_SAFE_TABLE_JSON, "r") as f:
        return json.load(f)


def load_b2_bist_sampled_chips() -> Optional[dict]:
    """Load %52 real BSIM4 Dual-Speed BIST K=20 sampled chip clamp bitmaps (0.70V / 0.55V / 0.50V)."""
    if not B2_BIST_SAMPLED_CHIPS_JSON.exists():
        return None
    with open(B2_BIST_SAMPLED_CHIPS_JSON, "r") as f:
        return json.load(f)


def load_e1_m1024_bist_clamped_eval() -> Optional[dict]:
    """Load %31 real repaired M=1024 BIST-clamped eval across U0..D5 x {Seen, Held-Out} x {CPU-21, GPU-19} x {Nom, Med, P95, Worst}."""
    if not E1_M1024_BIST_CLAMPED_EVAL_JSON.exists():
        return None
    with open(E1_M1024_BIST_CLAMPED_EVAL_JSON, "r") as f:
        return json.load(f)


def bpb_to_512b_bursts_exact(bpb: float, hdr_bytes: int = 2) -> int:
    """Convert 512B block bpb to quantized 32B HBM3E burst count [1..16] with hardware header."""
    if bpb <= 0.0:
        return 1
    comp_bytes = int((bpb * 512.0) / 8.0 + 0.999999) + hdr_bytes
    if comp_bytes >= 512:
        return 16
    return max(1, min(16, (comp_bytes + 31) // 32))


def load_stage3_power(codec: str) -> Optional[dict]:
    p = STAGE3_POWER_FILES.get(codec)
    if p is None or not p.exists():
        return None
    with open(p, "r") as f:
        return json.load(f)


def format_area_columns(area_1stack_mm2: float, is_cxl_aic_only: bool = False) -> str:
    """Rule 1: Always emit BOTH per-stack (1 TB/s) AND full 6-stack H200 / 8-stack B200 area."""
    if is_cxl_aic_only:
        return f"`{area_1stack_mm2:.1f} mm²` (128 GB/s CXL AIC; N/A 6/8-stack)"
    return (
        f"`{area_1stack_mm2:.1f} mm²/stack` | "
        f"`{area_1stack_mm2 * 6.0:.1f} mm²` (6-stk H200) | "
        f"`{area_1stack_mm2 * 8.0:.1f} mm²` (8-stk B200)"
    )


if __name__ == "__main__":
    st = check_stage3_readiness()
    print("Stage-3 SDF-VCD Power Readiness:", st)
    b10 = load_b10_no_avfs_sync_ocv_multipliers()
    if b10:
        print(
            f"B10 NO-AVFS Sync Basis ({b10['basis']}, AVFS={b10['avfs_enabled']}, A8_nonclamp={b10['nonclamp_070v_ghz']} GHz): "
            f"exactnorm 4.8s_IS={b10['sync_070v']['blk_exactnorm_96_p6_u60']['ocv_sync_4p8s_is']:.4f}/"
            f"{b10['sync_055v']['blk_exactnorm_96_p6_u60']['ocv_sync_4p8s_is']:.4f}/"
            f"{b10['sync_050v']['blk_exactnorm_96_p6_u60']['ocv_sync_4p8s_is']:.4f}, "
            f"wg_w1 3.0s_FT={b10['sync_070v']['wg_w1_bitpar_p4_48x96_u60']['ocv_sync_3p0s_cons']:.4f}/"
            f"{b10['sync_055v']['wg_w1_bitpar_p4_48x96_u60']['ocv_sync_3p0s_cons']:.4f}/"
            f"{b10['sync_050v']['wg_w1_bitpar_p4_48x96_u60']['ocv_sync_3p0s_cons']:.4f}"
        )
    b11 = load_b11_compact_8t_sram_deltas()
    if b11:
        print(
            f"B11 Compact v2 8T SRAMs ({b11['schema_version']}): weighted={b11['weighted_area_ratio_vs_6t']:.3f}x, "
            f"copy_24kb={b11['copy_24kb_8t_ratio']:.3f}x, rev2_5bank_32pc_delta=+{b11['rev2_5macros_delta_32pc_mm2']:.4f} mm², "
            f"min_sigma_050v={b11['mc_050v_min_sigma_eff']:.3f}s"
        )
    e1 = load_e1_hw_coder_exact()
    if e1:
        vf = e1.get("verification", {})
        print(
            f"E1 HW-Accurate Coder ({e1.get('schema')}): "
            f"{vf.get('total_roundtrip_blocks_verified', 0):,} blocks, "
            f"{vf.get('total_roundtrip_mismatches', -1)} mismatches"
        )
    u0 = load_stage3_power("U0")
    if u0:
        r = u0["fullchip_32pc_1tbs_rollup"]["050v_0p489ghz"]["scenarios"]
        print(
            f"Loaded U0 0.50V LVT_90C: GPU={r['gpu_gemv_bf16_active']['LVT_90C']['pj_per_bit']:.3f} pJ/b, "
            f"CPU={r['cpu_duckdb_active']['LVT_90C']['pj_per_bit']:.3f} pJ/b, "
            f"PT={r['mode00_passthrough']['LVT_90C']['p_tot_w']:.2f} W"
        )
    for dp in STAGE4_DESIGN_POINTS:
        if dp.placement == "cpu_ddr5_iod":
            print(f"  {dp.key:36s} -> `{dp.est_3nm_area_per_stack_mm2:.1f} mm²` (256 GB/s CPU DDR5 IOD; N/A 6/8-stack GPU)")
        elif dp.placement == "cxl3_aic_128gbs":
            print(f"  {dp.key:36s} -> `{dp.est_3nm_area_per_stack_mm2:.1f} mm²` (128 GB/s CXL 3.0 AIC; N/A 6/8-stack GPU)")
        else:
            print(f"  {dp.key:36s} -> {format_area_columns(dp.est_3nm_area_per_stack_mm2, False)}")
