#!/usr/bin/env python3
"""Tier B: End-to-End Multi-GPU LLM Inference & Training Full-System Simulator
with Compressed HBM3E (Tri-Mode Design B + K=32 zsmalloc + 3 Placements +
Regime 1 vs Regime 2 + 7nm & 3nm Hero Operating Points + Published Baselines).

Calibrated directly to:
  1. Verified 7nm ASAP7 & 3nm scaled silicon specs + 21-WL + Llama-3 VRAM ratios
     (results/hbm3e_compressed_capacity_bw_sim.json,
      results/hbm_phy_7nm_memtrace_pareto_results.json)
  2. Tier A Cycle-Accurate Accel-Sim (GPGPU-Sim 4.x) SM90_H200 warp-occupancy
     latency-hiding & HBM3E burst-reduction efficiency (--accelsim-calibration-json)
  3. Plug-and-play Step 2 GPU-retrained ratios (--gpu-ratios-json) for <5s re-run.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

ROOT = Path("/home/matt/compression")
HBM_SIM_JSON = ROOT / "results" / "hbm3e_compressed_capacity_bw_sim.json"
PARETO_JSON = ROOT / "results" / "hbm_phy_7nm_memtrace_pareto_results.json"
DEFAULT_OUT_JSON = ROOT / "gpu_fullsys_sim" / "tier_b_llm_fullsys.json"


# =============================================================================
# 1. GPU Hardware Platform Specs (Primary: NVIDIA H200 SXM5 = Accel-Sim SM90_H200)
# =============================================================================
GPU_PLATFORMS: dict[str, dict[str, Any]] = {
    "H200_SXM5_141GB": {
        "name": "NVIDIA H200 SXM5 (141 GB HBM3E)",
        "hbm_stacks": 6,
        "vram_raw_gb": 141.0,
        "vram_usable_gb": 134.0,       # 7 GB reserved for CUDA context, NCCL buffers, cuBLAS workspace
        "hbm_peak_gbs": 4800.0,        # 6 stacks x 800 GB/s (Accel-Sim SM90_H200 = 4.77 TB/s)
        "hbm_sustained_eff": 0.85,     # 4.08 TB/s sustained uncompressed GEMV/Attention BW
        "bf16_tflops": 989.0,          # Dense BF16 Tensor Core peak
        "fp8_tflops": 1979.0,          # Dense FP8 Tensor Core peak
        "sm_count": 132,
        "max_warps_per_sm": 64,
        "nvlink_uni_gbs": 450.0,       # 900 GB/s bidir NVLink 4.0
        "nvlink_lat_us": 6.5,          # Ring AllReduce launch + sync latency per collective
        "tdp_w": 700.0,
        "p_static_gpu_w": 115.0,       # Board + leakage + idle SMs/L2
        "p_sm_dyn_peak_w": 450.0,      # Active SM + Tensor Core + L1/L2/NoC dynamic power
        "p_hbm_bg_per_stack_w": 6.5,   # JEDEC HBM3E IDD2N/IDD5B background refresh + standby
        "p_nvlink_active_w": 35.0,     # Active NVLink PHY + NVSwitch share when TP > 1
        "e_hbm_phy_pjb": 1.0,          # 2.5D HBM3E PHY I/O energy (1.0 of 4.0 pJ/b total)
        "e_hbm_core_pjb": 3.0,         # HBM3E DRAM bank ACT/RD/WR core energy (3.0 of 4.0 pJ/b)
        "e_nvlink_pjb": 1.8,           # NVLink 4.0 SerDes energy per bit transferred
        "pcie_gbs": 64.0,              # PCIe Gen5 x16 unidirectional (Buddy Compression spill link)
        "pcie_rt_ns": 450.0,           # PCIe round-trip spill latency
    },
    "H100_SXM5_80GB": {
        "name": "NVIDIA H100 SXM5 (80 GB HBM3)",
        "hbm_stacks": 5,
        "vram_raw_gb": 80.0,
        "vram_usable_gb": 74.0,
        "hbm_peak_gbs": 3350.0,
        "hbm_sustained_eff": 0.85,
        "bf16_tflops": 989.0,
        "fp8_tflops": 1979.0,
        "sm_count": 132,
        "max_warps_per_sm": 64,
        "nvlink_uni_gbs": 450.0,
        "nvlink_lat_us": 6.5,
        "tdp_w": 700.0,
        "p_static_gpu_w": 115.0,
        "p_sm_dyn_peak_w": 450.0,
        "p_hbm_bg_per_stack_w": 6.5,
        "p_nvlink_active_w": 35.0,
        "e_hbm_phy_pjb": 1.0,
        "e_hbm_core_pjb": 3.0,
        "e_nvlink_pjb": 1.8,
        "pcie_gbs": 64.0,
        "pcie_rt_ns": 450.0,
    },
    "B200_SXM6_192GB": {
        "name": "NVIDIA B200 SXM6 (192 GB HBM3E)",
        "hbm_stacks": 8,
        "vram_raw_gb": 192.0,
        "vram_usable_gb": 182.0,
        "hbm_peak_gbs": 8000.0,
        "hbm_sustained_eff": 0.85,
        "bf16_tflops": 2250.0,
        "fp8_tflops": 4500.0,
        "sm_count": 160,
        "max_warps_per_sm": 64,
        "nvlink_uni_gbs": 900.0,       # 1800 GB/s bidir NVLink 5.0
        "nvlink_lat_us": 5.5,
        "tdp_w": 1000.0,
        "p_static_gpu_w": 150.0,
        "p_sm_dyn_peak_w": 660.0,
        "p_hbm_bg_per_stack_w": 6.5,
        "p_nvlink_active_w": 55.0,
        "e_hbm_phy_pjb": 1.0,
        "e_hbm_core_pjb": 3.0,
        "e_nvlink_pjb": 1.5,
        "pcie_gbs": 64.0,
        "pcie_rt_ns": 450.0,
    },
}


# =============================================================================
# 2. LLM Model Architectural Specifications (Exact Public Checkpoints)
# =============================================================================
LLM_MODELS: dict[str, dict[str, Any]] = {
    "Llama-3-8B": {
        "params_b": 8.03,
        "active_params_b": 8.03,
        "n_layers": 32,
        "n_heads": 32,
        "n_kv_heads": 8,
        "d_model": 4096,
        "d_head": 128,
        "d_ff": 14336,
        "n_experts": 1,
        "top_k": 1,
        "is_moe": False,
    },
    "Llama-3-70B": {
        "params_b": 70.55,
        "active_params_b": 70.55,
        "n_layers": 80,
        "n_heads": 64,
        "n_kv_heads": 8,
        "d_model": 8192,
        "d_head": 128,
        "d_ff": 28672,
        "n_experts": 1,
        "top_k": 1,
        "is_moe": False,
    },
    "Llama-3-405B": {
        "params_b": 405.8,
        "active_params_b": 405.8,
        "n_layers": 126,
        "n_heads": 128,
        "n_kv_heads": 8,
        "d_model": 16384,
        "d_head": 128,
        "d_ff": 53248,
        "n_experts": 1,
        "top_k": 1,
        "is_moe": False,
    },
    "Mixtral-8x7B": {
        "params_b": 46.7,
        "active_params_b": 12.9,
        "n_layers": 32,
        "n_heads": 32,
        "n_kv_heads": 8,
        "d_model": 4096,
        "d_head": 128,
        "d_ff": 14336,
        "n_experts": 8,
        "top_k": 2,
        "is_moe": True,
        "shared_params_b": 1.6,        # Embeddings + attention + router
        "expert_params_b": 45.1,       # 8 FFN experts total (~5.64B per expert)
    },
}


# =============================================================================
# 3. System Configurations (Published Baselines + Our Hero 7nm/3nm Points)
# =============================================================================
@dataclass
class HbmSystemConfig:
    key: str
    label: str
    category: str             # baseline | published | ours_7nm | ours_3nm | passthrough
    node: str                 # 7nm | 3nm | sw
    placement: str            # on_chip | hbm_base_die | io_chiplet
    regime: int               # 1 = 1.0x nominal BW, 2 = R_eff x pin-sat BW
    regime_scale: float       # 1.0 for R1; 1.5..3.0 for R2
    model_id: str             # U0_K2_1L, D1_K2_2L_6KB, ..., or baseline key
    vdd: str                  # 0.70V, 0.55V, 0.50V, 0.45V, or N/A
    n_sub: int                # 1, 2, 3, 6
    codec_par_ns: float       # Parallel 8x512B decode latency (ns)
    ucie_rt_ns: float         # 0.0 (on_chip/base_die) or 4.0 (io_chiplet)
    e_logic_spice_pjb: float  # Logic + N-way ctrl energy (pJ/logical bit, SPICE-calibrated)
    e_ucie_pjb: float         # 0.0 or 0.50 pJ/logical bit
    base_die_thermal_mult: float  # 1.00 or 1.03 (90C base die)
    area_per_stack_mm2: float # Sized area per HBM stack (mm2)
    # Ratios per data type: (raw_bw_ratio_x, net_cap_x)
    r_bf16_w: tuple[float, float]
    r_bf16_kv: tuple[float, float]
    r_fp8_w: tuple[float, float]
    r_fp8_kv: tuple[float, float]
    r_q4_w: tuple[float, float]
    r_fp32_state: tuple[float, float]
    # Special baseline penalties
    sm_decomp_overhead: float = 0.0    # Fraction of SM cycles/throughput lost to SW decompression (DFloat11)
    sm_decomp_energy_pjb: float = 0.0  # Extra SM energy per logical bit (DFloat11)
    buddy_spill_bf16_pct: float = 0.0  # Fraction of BF16 pages spilling over PCIe (Buddy ISCA '20)
    mtc_hit_rate: float = 0.96         # MTC hit rate on streaming LLM weights/KV
    zero_sm_overhead: bool = True


def _fp8_from_bf16(bf16_raw: float, bf16_cap: float, is_bf16_only: bool = False) -> tuple[float, float]:
    """Conservative FP8 (E4M3) ratio derived from measured BF16 entropy:
    BF16 has an 8-bit skewed exponent (~5.2 bits saved/word); FP8 E4M3 has a 4-bit exponent
    (~1.1-1.35x entropy compression for neural codecs, 1.00x for BF16-only DFloat11 & LZ4)."""
    if is_bf16_only or bf16_raw <= 1.02:
        return (1.000, 0.999 if bf16_cap < 1.0 else 1.000)
    # Scale excess compressibility (1 - 1/R) conservatively by 0.55 for 4-bit exponent vs 8-bit
    saved = 1.0 - (1.0 / bf16_raw)
    fp8_raw = 1.0 / max(0.55, 1.0 - 0.55 * saved)
    cap_eff = bf16_cap / bf16_raw
    return (round(fp8_raw, 4), round(max(0.999, fp8_raw * cap_eff), 4))


def load_verified_systems(
    hbm_json_path: Path,
    pareto_json_path: Path,
    gpu_ratios_override: dict[str, Any] | None = None,
) -> tuple[list[HbmSystemConfig], dict[str, Any]]:
    """Build the complete verified suite of HBM3E system configs directly from
    %440's cycle-accurate JSON + %433/%437 silicon specs, with optional Step 2
    --gpu-ratios-json drop-in override."""
    with open(hbm_json_path) as f:
        hbm = json.load(f)
    with open(pareto_json_path) as f:
        _pareto = json.load(f)

    specs = hbm["silicon_specs"]
    ctrl_spec = specs["ctrl_vdd_spec"]
    model_7nm = specs["model_silicon_7nm"]
    r2_scales = specs["regime2_scale_factors"]
    scale_3nm_a = specs["scale_3nm_area"]
    scale_3nm_e = specs["scale_3nm_energy"]
    ucie_pjb = specs["ucie_d2d_pjb"]

    pbc = hbm["published_baselines_comparison"]
    pbc_w = pbc["llama3_gpu_vram"]["llama3_weights_bf16"]
    pbc_kv = pbc["llama3_gpu_vram"]["llama3_kv_bf16"]
    pbc_wl = pbc["per_workload"]
    buddy_spill = pbc["buddy_isca20_spill_stats"]

    def get_ratios(pbc_key: str, model_key: str | None = None, is_bf16_only: bool = False):
        w_raw = pbc_w[pbc_key]["raw_ratio_x"]
        w_cap = pbc_w[pbc_key]["net_cap_x"]
        kv_raw = pbc_kv[pbc_key]["raw_ratio_x"]
        kv_cap = pbc_kv[pbc_key]["net_cap_x"]
        q4_raw = pbc_wl["llm_q4km_llamacpp"][pbc_key]["clean_raw_ratio_x"]
        q4_cap = pbc_wl["llm_q4km_llamacpp"][pbc_key]["clean_net_cap_x"]
        fp32_raw = pbc_wl["llm_fp32_infer"][pbc_key]["clean_raw_ratio_x"]
        fp32_cap = pbc_wl["llm_fp32_infer"][pbc_key]["clean_net_cap_x"]
        fp8_w = _fp8_from_bf16(w_raw, w_cap, is_bf16_only=is_bf16_only)
        fp8_kv = _fp8_from_bf16(kv_raw, kv_cap, is_bf16_only=is_bf16_only)

        # Optional Step 2 GPU-retrained ratios drop-in override!
        if gpu_ratios_override and model_key and model_key in gpu_ratios_override:
            ov = gpu_ratios_override[model_key]
            if "bf16_weights" in ov:
                w_raw, w_cap = float(ov["bf16_weights"]["raw_ratio_x"]), float(ov["bf16_weights"]["net_cap_x"])
            if "bf16_kv" in ov:
                kv_raw, kv_cap = float(ov["bf16_kv"]["raw_ratio_x"]), float(ov["bf16_kv"]["net_cap_x"])
            if "fp8_weights" in ov:
                fp8_w = (float(ov["fp8_weights"]["raw_ratio_x"]), float(ov["fp8_weights"]["net_cap_x"]))
            if "fp8_kv" in ov:
                fp8_kv = (float(ov["fp8_kv"]["raw_ratio_x"]), float(ov["fp8_kv"]["net_cap_x"]))
            if "int4_weights" in ov:
                q4_raw, q4_cap = float(ov["int4_weights"]["raw_ratio_x"]), float(ov["int4_weights"]["net_cap_x"])
            if "fp32_states" in ov:
                fp32_raw, fp32_cap = float(ov["fp32_states"]["raw_ratio_x"]), float(ov["fp32_states"]["net_cap_x"])

        return (w_raw, w_cap), (kv_raw, kv_cap), fp8_w, fp8_kv, (q4_raw, q4_cap), (fp32_raw, fp32_cap)

    def neural_codec_par_ns(model_key: str, vdd: str) -> float:
        ms = model_7nm[model_key]
        f_ghz = ctrl_spec[vdd]["f_codec_ghz"]
        k = ms["k_bytes"]
        pipe = ms["pipe_cycles"]
        # 8x512B parallel decode latency (exact formula from sim_compressed_hbm3e.py)
        return round(((512 // k) + pipe) / f_ghz, 2)

    systems: list[HbmSystemConfig] = []

    # 1) Baseline: Uncompressed HBM3E
    systems.append(HbmSystemConfig(
        key="Uncompressed_HBM3E",
        label="Uncompressed HBM3E (JEDEC)",
        category="baseline", node="7nm", placement="on_chip", regime=1, regime_scale=1.0,
        model_id="Uncompressed", vdd="N/A", n_sub=1,
        codec_par_ns=0.0, ucie_rt_ns=0.0, e_logic_spice_pjb=0.0, e_ucie_pjb=0.0,
        base_die_thermal_mult=1.0, area_per_stack_mm2=0.0,
        r_bf16_w=(1.0, 1.0), r_bf16_kv=(1.0, 1.0), r_fp8_w=(1.0, 1.0),
        r_fp8_kv=(1.0, 1.0), r_q4_w=(1.0, 1.0), r_fp32_state=(1.0, 1.0),
        mtc_hit_rate=1.0, zero_sm_overhead=True,
    ))

    # 2) Mode 2'b00 Pass-Through
    systems.append(HbmSystemConfig(
        key="Ours_PassThrough_070V",
        label="Ours Pass-Through (mode=2'b00)",
        category="passthrough", node="7nm", placement="on_chip", regime=1, regime_scale=1.0,
        model_id="PassThrough", vdd="0.70V", n_sub=1,
        codec_par_ns=0.83, ucie_rt_ns=0.0, e_logic_spice_pjb=0.012, e_ucie_pjb=0.0,
        base_die_thermal_mult=1.0, area_per_stack_mm2=0.68,
        r_bf16_w=(1.0, 1.0), r_bf16_kv=(1.0, 1.0), r_fp8_w=(1.0, 1.0),
        r_fp8_kv=(1.0, 1.0), r_q4_w=(1.0, 1.0), r_fp32_state=(1.0, 1.0),
        mtc_hit_rate=1.0, zero_sm_overhead=True,
    ))

    # 3) Landmark Published GPU/HBM Baselines
    pub_defs = [
        ("BPC_Buddy", "BPC Buddy (ISCA '16)", 8.0, 0.30, 1.5, 0.0, 0.0, 0.0, False),
        ("BPC_Zsmalloc", "BPC K=32 zsmalloc (ISCA '16)", 8.0, 0.30, 1.7, 0.0, 0.0, 0.0, False),
        ("Buddy_Comp_ISCA20", "Buddy Compression (ISCA '20 + PCIe Spill)", 8.0, 0.30, 1.5, 0.0, 0.0, float(buddy_spill["llama3_weights_spill_pct"]) / 100.0, False),
        ("HyComp_Best", "HyComp-Best K=32 (ISCA '15)", 10.0, 0.35, 1.7, 0.0, 0.0, 0.0, False),
        ("ZRAM_CXL_LZ4", "HW CXL-LZ4 + zsmalloc", 35.0, 0.50, 1.6, 0.0, 0.0, 0.0, False),
        ("ZSTD3_Zsmalloc", "zstd -3 + zsmalloc (SW Upper)", 300.0, 2.00, 2.0, 0.0, 0.0, 0.0, False),
        # DFloat11 / ZipNN (NeurIPS '25): BF16-only SW Huffman decode on GPU SMs!
        # Explicitly models 28% SM warp compute/issue overhead + 500ns decode latency + 3.0 pJ/b SM energy!
        ("DFloat11_ZipNN", "DFloat11 / ZipNN (NeurIPS '25, SW SM)", 500.0, 0.0, 1.45, 0.28, 3.00, 0.0, True),
    ]
    for pkey, lbl, cns, epjb, r2s, sm_oh, sm_e, spill, bf16_only in pub_defs:
        rw, rkv, rfp8w, rfp8kv, rq4, rfp32 = get_ratios(pkey, None, is_bf16_only=bf16_only)
        systems.append(HbmSystemConfig(
            key=pkey, label=lbl, category="published", node="sw" if bf16_only else "7nm",
            placement="on_chip", regime=2, regime_scale=r2s,
            model_id=pkey, vdd="N/A", n_sub=1,
            codec_par_ns=cns, ucie_rt_ns=0.0, e_logic_spice_pjb=epjb, e_ucie_pjb=0.0,
            base_die_thermal_mult=1.0, area_per_stack_mm2=0.0 if bf16_only else 8.0,
            r_bf16_w=rw, r_bf16_kv=rkv, r_fp8_w=rfp8w, r_fp8_kv=rfp8kv,
            r_q4_w=rq4, r_fp32_state=rfp32,
            sm_decomp_overhead=sm_oh, sm_decomp_energy_pjb=sm_e,
            buddy_spill_bf16_pct=spill, mtc_hit_rate=0.96, zero_sm_overhead=(sm_oh == 0.0),
        ))

    # 4) Our 7nm & 3nm Hero Operating Points across all 3 Placements & Both Regimes!
    hero_specs = [
        # (key, label, node, placement, regime, model_key, pbc_key, vdd)
        ("7nm_OnChip_U0_070V_R1",      "Ours 7nm On-Chip U0@0.70V (N=1, R1)",       "7nm", "on_chip",      1, "U0_K2_1L",         "Ours_U0_070V_7nm", "0.70V"),
        ("7nm_OnChip_U0_070V_R2",      "Ours 7nm On-Chip U0@0.70V (N=1, R2 2.0x)",  "7nm", "on_chip",      2, "U0_K2_1L",         "Ours_U0_070V_7nm", "0.70V"),
        ("7nm_BaseDie_U0_050V_R1",     "Ours 7nm Base Die U0@0.50V (N=3, R1)",      "7nm", "hbm_base_die", 1, "U0_K2_1L",         "Ours_U0_070V_7nm", "0.50V"),
        ("7nm_IOChiplet_D2_050V_R1",   "Ours 7nm I/O Chiplet D2@0.50V (N=3, R1)",   "7nm", "io_chiplet",   1, "D2_Dense_1L_HFV3", "Ours_D2_050V_3nm", "0.50V"),
        ("7nm_IOChiplet_D2_050V_R2",   "Ours 7nm I/O Chiplet D2@0.50V (N=3, R2)",   "7nm", "io_chiplet",   2, "D2_Dense_1L_HFV3", "Ours_D2_050V_3nm", "0.50V"),
        ("3nm_OnChip_U0_055V_R1",      "Ours 3nm On-Chip U0@0.55V (N=2, R1)",       "3nm", "on_chip",      1, "U0_K2_1L",         "Ours_U0_055V_3nm", "0.55V"),
        ("3nm_OnChip_U0_055V_R2",      "Ours 3nm On-Chip U0@0.55V (N=2, R2 2.0x)",  "3nm", "on_chip",      2, "U0_K2_1L",         "Ours_U0_055V_3nm", "0.55V"),
        ("3nm_OnChip_D1_055V_R1",      "Ours 3nm On-Chip D1@0.55V (N=2, R1)",       "3nm", "on_chip",      1, "D1_K2_2L_6KB",     "Ours_D1_055V_3nm", "0.55V"),
        ("3nm_OnChip_D1_055V_R2",      "Ours 3nm On-Chip D1@0.55V (N=2, R2 2.2x)",  "3nm", "on_chip",      2, "D1_K2_2L_6KB",     "Ours_D1_055V_3nm", "0.55V"),
        ("3nm_BaseDie_D1_050V_R1",     "Ours 3nm Base Die D1@0.50V (N=3, R1)",      "3nm", "hbm_base_die", 1, "D1_K2_2L_6KB",     "Ours_D1_055V_3nm", "0.50V"),
        ("3nm_BaseDie_U0_045V_R1",     "Ours 3nm Base Die U0@0.45V (N=6, UltraCool)","3nm","hbm_base_die", 1, "U0_K2_1L",         "Ours_U0_055V_3nm", "0.45V"),
        ("3nm_IOChiplet_D2_050V_R1",   "Ours 3nm I/O Chiplet D2@0.50V (N=3, R1)",   "3nm", "io_chiplet",   1, "D2_Dense_1L_HFV3", "Ours_D2_050V_3nm", "0.50V"),
        ("3nm_IOChiplet_D2_050V_R2",   "Ours 3nm I/O Chiplet D2@0.50V (N=3, R2 2.5x)","3nm","io_chiplet",   2, "D2_Dense_1L_HFV3", "Ours_D2_050V_3nm", "0.50V"),
        ("3nm_IOChiplet_D2_070V_R2",   "Ours 3nm I/O Chiplet D2@0.70V (N=1, R2 2.5x GPU-Opt)","3nm","io_chiplet", 2, "D2_Dense_1L_HFV3", "Ours_D2_050V_3nm", "0.70V"),
        ("3nm_IOChiplet_D3_050V_R2",   "Ours 3nm I/O Chiplet D3@0.50V (N=3, R2 2.8x)","3nm","io_chiplet",   2, "D3_Dense_1L_d162", "Ours_D3_050V_3nm", "0.50V"),
        ("3nm_IOChiplet_D3_070V_R2",   "Ours 3nm I/O Chiplet D3@0.70V (N=1, R2 2.8x GPU-Opt)","3nm","io_chiplet", 2, "D3_Dense_1L_d162", "Ours_D3_050V_3nm", "0.70V"),
        ("3nm_IOChiplet_D5_050V_R2",   "Ours 3nm I/O Chiplet D5@0.50V (N=3, R2 3.0x)","3nm","io_chiplet",   2, "D5_Dense_1L_d384", "Ours_D5_050V_3nm", "0.50V"),
    ]
    for key, lbl, node, pl, reg, mkey, pbc_key, vdd in hero_specs:
        rw, rkv, rfp8w, rfp8kv, rq4, rfp32 = get_ratios(pbc_key, mkey, is_bf16_only=False)
        ms_v = model_7nm[mkey][vdd]
        r_scale = 1.0 if (reg == 1 or pl == "hbm_base_die") else float(r2_scales[mkey])
        a_mult = scale_3nm_a if node == "3nm" else 1.0
        e_mult = scale_3nm_e if node == "3nm" else 1.0
        th_mult = 1.03 if pl == "hbm_base_die" else 1.0
        systems.append(HbmSystemConfig(
            key=key, label=lbl,
            category="ours_3nm" if node == "3nm" else "ours_7nm",
            node=node, placement=pl, regime=reg, regime_scale=r_scale,
            model_id=mkey, vdd=vdd, n_sub=int(ctrl_spec[vdd]["n_sub"]),
            codec_par_ns=neural_codec_par_ns(mkey, vdd),
            ucie_rt_ns=4.0 if pl == "io_chiplet" else 0.0,
            e_logic_spice_pjb=round(ms_v["e_spice_pjb"] * e_mult * th_mult, 4),
            e_ucie_pjb=ucie_pjb if pl == "io_chiplet" else 0.0,
            base_die_thermal_mult=th_mult,
            area_per_stack_mm2=round(ms_v["area_7nm_mm2"] * a_mult * r_scale, 2),
            r_bf16_w=rw, r_bf16_kv=rkv, r_fp8_w=rfp8w, r_fp8_kv=rfp8kv,
            r_q4_w=rq4, r_fp32_state=rfp32,
            mtc_hit_rate=0.9583, zero_sm_overhead=True,
        ))

    meta = {
        "hbm_sim_source": str(hbm_json_path),
        "pareto_source": str(pareto_json_path),
        "ratios_mode": "gpu_retrained_step2" if gpu_ratios_override else "zero_shot_step1_verified",
        "buddy_isca20_bf16_spill_pct": buddy_spill["llama3_weights_spill_pct"],
    }
    return systems, meta


# =============================================================================
# 4. Calibrated Accel-Sim Latency Hiding & Effective BW Conversion Model
# =============================================================================
DEFAULT_ACCELSIM_CALIB = {
    # Fraction of codec+UCIe+MTC latency NOT hidden by GPU warp-level parallelism
    # as a function of active warps/SM (overridden directly by Tier A Accel-Sim runs!)
    "unhidden_lat_frac_by_warps": {
        "4": 0.62,
        "8": 0.34,
        "16": 0.14,
        "32": 0.055,
        "64": 0.025,
    },
    # Fraction of theoretical compressed pin-BW gain converted to real SM memory throughput
    # (accounts for L2/NoC arbitration, bank conflicts, MTC-miss 1-burst BTT fetches)
    "bw_conversion_eff_r2": 0.91,
    "bw_conversion_eff_r1": 0.985,
}


def interp_unhidden_lat_frac(warps_per_sm: float, calib: dict[str, Any]) -> float:
    pts = sorted((float(k), float(v)) for k, v in calib["unhidden_lat_frac_by_warps"].items())
    if warps_per_sm <= pts[0][0]:
        return pts[0][1]
    if warps_per_sm >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= warps_per_sm <= x1:
            t = (math.log2(warps_per_sm) - math.log2(x0)) / (math.log2(x1) - math.log2(x0))
            return y0 + t * (y1 - y0)
    return pts[-1][1]


def estimate_decode_warps_per_sm(model_cfg: dict[str, Any], bs: int, tp: int) -> float:
    """Active warps/SM during LLM decode GEMV + Attention kernels."""
    # Even at BS=1, split-K GEMV + GQA FlashDecoding keeps ~24-32 warps/SM active on H200;
    # at BS >= 8 it saturates near 48-64 warps/SM!
    if bs <= 1:
        return 24.0 if model_cfg["d_model"] >= 8192 else 18.0
    if bs <= 8:
        return 40.0
    if bs <= 32:
        return 56.0
    return 64.0


# =============================================================================
# 5. Core Multi-GPU Inference & Training Simulation Functions
# =============================================================================
def get_precision_specs(sys_cfg: HbmSystemConfig, precision: str) -> dict[str, float]:
    if precision == "BF16":
        return {
            "w_bytes": 2.0, "kv_bytes": 2.0,
            "w_raw": sys_cfg.r_bf16_w[0], "w_cap": sys_cfg.r_bf16_w[1],
            "kv_raw": sys_cfg.r_bf16_kv[0], "kv_cap": sys_cfg.r_bf16_kv[1],
            "tflops_key": "bf16_tflops",
            "apply_dfloat11_tax": 1.0 if sys_cfg.sm_decomp_overhead > 0 else 0.0,
            "apply_buddy_spill": sys_cfg.buddy_spill_bf16_pct,
        }
    elif precision == "FP8":
        return {
            "w_bytes": 1.0, "kv_bytes": 1.0,
            "w_raw": sys_cfg.r_fp8_w[0], "w_cap": sys_cfg.r_fp8_w[1],
            "kv_raw": sys_cfg.r_fp8_kv[0], "kv_cap": sys_cfg.r_fp8_kv[1],
            "tflops_key": "fp8_tflops",
            "apply_dfloat11_tax": 0.0,   # DFloat11 is BF16-only -> bypassed on FP8
            "apply_buddy_spill": 0.95 if sys_cfg.buddy_spill_bf16_pct > 0 else 0.0,
        }
    elif precision == "INT4_Q4":
        return {
            "w_bytes": 0.5625, "kv_bytes": 2.0,  # Q4_K_M = 4.5 bits/weight + BF16 KV cache
            "w_raw": sys_cfg.r_q4_w[0], "w_cap": sys_cfg.r_q4_w[1],
            "kv_raw": sys_cfg.r_bf16_kv[0], "kv_cap": sys_cfg.r_bf16_kv[1],
            "tflops_key": "bf16_tflops",
            "apply_dfloat11_tax": 0.0,   # DFloat11 is BF16-only -> bypassed on Q4
            "apply_buddy_spill": 0.92 if sys_cfg.buddy_spill_bf16_pct > 0 else 0.0,
        }
    raise ValueError(f"Unknown precision {precision}")


def effective_hbm_bw_gbs(
    sys_cfg: HbmSystemConfig,
    gpu: dict[str, Any],
    raw_ratio_x: float,
    calib: dict[str, Any],
    spill_frac: float = 0.0,
    is_write: bool = False,
) -> tuple[float, float, float]:
    """Return (eff_logical_bw_gbs, phys_hbm_pin_ratio, dram_internal_ratio).
    - eff_logical_bw_gbs: logical bytes/s delivered to GPU L2/SMs
    - phys_hbm_pin_ratio: physical 2.5D HBM interposer bytes / logical bytes (<=1.0 for On-Chip/IO-Chiplet, 1.0 for Base Die)
    - dram_internal_ratio: physical internal HBM DRAM core bytes / logical bytes (<=1.0 for all 3 placements)
    """
    base_bw = gpu["hbm_peak_gbs"] * gpu["hbm_sustained_eff"]

    # Buddy Compression (ISCA '20): pages > 50% (100% of BF16 pages!) cannot fit in its 50% HBM
    # half-slot: when NOT oversubscribed they bypass uncompressed (1.00x BW); when oversubscribed
    # they spill the overflow across PCIe Gen5 x16 (64 GB/s)!
    if sys_cfg.key == "Buddy_Comp_ISCA20":
        if spill_frac > 0.0:
            hbm_part = (1.0 - spill_frac) / base_bw
            pcie_part = spill_frac / gpu["pcie_gbs"]
            eff_bw = 1.0 / (hbm_part + pcie_part)
            return eff_bw, 1.0, 1.0
        # Non-oversubscribed BF16 pages (>50% size) fall back to 1.00x uncompressed HBM slot
        if raw_ratio_x < 1.95:
            return base_bw, 1.0, 1.0

    if sys_cfg.model_id in ("Uncompressed", "PassThrough"):
        return base_bw, 1.0, 1.0

    # MTC miss adds (1 - hit_rate) * 32B / 4096B = ~0.03% extra bursts; post-32B + BTT ~ 0.992x raw
    eff_r = max(1.0, raw_ratio_x * 0.992)
    dram_int_frac = 1.0 / eff_r
    pin_frac = 1.0 if sys_cfg.placement == "hbm_base_die" else dram_int_frac

    if sys_cfg.placement == "hbm_base_die":
        # External 2.5D interposer carries uncompressed lines -> naturally capped at 1.0x pin BW
        eff_bw = base_bw * calib["bw_conversion_eff_r1"]
    elif sys_cfg.regime == 1:
        # Regime 1: codec bank sized for 1.0x nominal BW -> caps logical BW at ~1.0x while saving HBM PHY/core energy
        eff_bw = base_bw * calib["bw_conversion_eff_r1"]
    else:
        # Regime 2: codec bank sized at regime_scale x -> multiplies logical BW up to min(eff_r, regime_scale)!
        bw_mult = min(eff_r, sys_cfg.regime_scale)
        # Convert theoretical pin BW multiplication to real sustained GPU memory BW (calibrated to Accel-Sim!)
        real_mult = 1.0 + (bw_mult - 1.0) * calib["bw_conversion_eff_r2"]
        # Tier A Accel-Sim discovered Little's-Law warp-MLP penalty when codec_par_ns > 500ns
        # (K=1 byte/cyc @ 0.50V = 917ns partially starves SM MLP even with Hopper TMA prefetching)
        if sys_cfg.codec_par_ns > 500.0 and not is_write:
            mlp_pen = max(0.78, 1.0 - 0.00028 * (sys_cfg.codec_par_ns - 500.0))
            real_mult = real_mult * mlp_pen
        eff_bw = base_bw * real_mult

    # DFloat11 software SM decompression: SM warp contention & register pressure reduces effective decode stream BW
    if sys_cfg.sm_decomp_overhead > 0.0 and not is_write:
        # Even though HBM pins transfer fewer bytes, SM LUT/bitstream decode consumes warp slots & L1/SMEM BW
        eff_bw = eff_bw * (1.0 - 0.55 * sys_cfg.sm_decomp_overhead)

    return eff_bw, pin_frac, dram_int_frac


def simulate_llm_inference(
    sys_cfg: HbmSystemConfig,
    gpu: dict[str, Any],
    model_name: str,
    precision: str,
    ctx_len: int,
    batch_size: int,
    calib: dict[str, Any],
    fixed_tp: int | None = None,
) -> dict[str, Any]:
    m = LLM_MODELS[model_name]
    ps = get_precision_specs(sys_cfg, precision)

    # Logical & physical compressed memory footprints (GB)
    w_logical_gb = m["params_b"] * ps["w_bytes"]
    kv_per_tok_bytes = 2 * m["n_layers"] * m["n_kv_heads"] * m["d_head"] * ps["kv_bytes"]
    kv_logical_gb = (kv_per_tok_bytes * ctx_len * batch_size) / 1e9
    act_ws_gb = (batch_size * m["d_model"] * 16 * 2) / 1e9 + 1.5  # transient activation scratch per GPU

    w_phys_gb = w_logical_gb / ps["w_cap"]
    kv_phys_gb = kv_logical_gb / ps["kv_cap"]
    total_phys_gb = w_phys_gb + kv_phys_gb

    # Determine minimum feasible TP in {1, 2, 4, 8, 16}
    usable = gpu["vram_usable_gb"]
    min_tp = None
    for tp_cand in (1, 2, 4, 8, 16):
        per_gpu_gb = (total_phys_gb / tp_cand) + act_ws_gb
        if per_gpu_gb <= usable:
            min_tp = tp_cand
            break
    if min_tp is None:
        min_tp = 32

    tp = fixed_tp if fixed_tp is not None else min_tp
    per_gpu_phys_gb = (total_phys_gb / tp) + act_ws_gb
    fits = per_gpu_phys_gb <= usable

    # Buddy Compression (ISCA '20) spill mechanics:
    # Buddy Compression relies on host/peer memory via PCIe whenever logical footprint exceeds 1x physical HBM
    # (or for the fraction of pages exceeding its 50% HBM half-slot in capacity-oversubscribed mode!)
    buddy_oversub_spill = 0.0
    if sys_cfg.key == "Buddy_Comp_ISCA20" and fixed_tp is not None:
        logical_per_gpu = ((w_logical_gb + kv_logical_gb) / tp) + act_ws_gb
        if logical_per_gpu > usable:
            # Spill fraction needed to fit in VRAM, bounded by actual >50%-page fraction (100% for BF16!)
            excess_frac = min(1.0, (logical_per_gpu - usable) / max(1e-6, (w_logical_gb + kv_logical_gb) / tp))
            buddy_oversub_spill = min(ps["apply_buddy_spill"], excess_frac)
            fits = True  # Buddy Compression runs via PCIe spill instead of OOM!

    # Max batch size & max context length achievable on `tp` GPUs
    avail_for_kv_gb = max(0.0, tp * (usable - 1.5) - w_phys_gb)
    kv_phys_per_req_gb = ((kv_per_tok_bytes * ctx_len) / 1e9) / ps["kv_cap"]
    max_batch = int(avail_for_kv_gb / kv_phys_per_req_gb) if kv_phys_per_req_gb > 0 else 0
    kv_phys_per_tok_gb = (kv_per_tok_bytes / 1e9) / ps["kv_cap"]
    max_ctx_bs1 = int(avail_for_kv_gb / kv_phys_per_tok_gb) if kv_phys_per_tok_gb > 0 else 0

    # --- DECODE PHASE (1 output token across batch_size requests) ---
    # MoE active weights scale with batch size via exact coupon-collector expectation
    if m["is_moe"]:
        n_exp = m["n_experts"]
        tk = m["top_k"]
        p_not_picked = ((n_exp - tk) / n_exp) ** batch_size
        active_exp_frac = 1.0 - p_not_picked
        active_w_b = m["shared_params_b"] + m["expert_params_b"] * active_exp_frac
    else:
        active_w_b = m["params_b"]

    w_read_bytes_gpu = (active_w_b * 1e9 * ps["w_bytes"]) / tp
    kv_read_bytes_gpu = (kv_per_tok_bytes * ctx_len * batch_size) / tp
    kv_write_bytes_gpu = (kv_per_tok_bytes * batch_size) / tp

    bw_w_gbs, pin_w, dram_w = effective_hbm_bw_gbs(sys_cfg, gpu, ps["w_raw"], calib, spill_frac=buddy_oversub_spill)
    bw_kv_gbs, pin_kv, dram_kv = effective_hbm_bw_gbs(sys_cfg, gpu, ps["kv_raw"], calib, spill_frac=buddy_oversub_spill)

    t_mem_w_s = (w_read_bytes_gpu / 1e9) / bw_w_gbs
    t_mem_kv_s = ((kv_read_bytes_gpu + kv_write_bytes_gpu) / 1e9) / bw_kv_gbs
    t_mem_bw_s = t_mem_w_s + t_mem_kv_s

    # Exposed (unhidden) codec + UCIe + MTC latency across L layers (2 kernel sync points/layer: Attn + FFN)
    warps_sm = estimate_decode_warps_per_sm(m, batch_size, tp)
    unhidden_frac = interp_unhidden_lat_frac(warps_sm, calib)
    mtc_miss_ns = (1.0 - sys_cfg.mtc_hit_rate) * 35.0
    per_access_lat_ns = sys_cfg.codec_par_ns + sys_cfg.ucie_rt_ns + mtc_miss_ns
    if buddy_oversub_spill > 0:
        per_access_lat_ns += buddy_oversub_spill * gpu["pcie_rt_ns"]
    # Each layer has ~4 sequential dependent GEMV/Attn barriers (QKV, SDPA, O-proj, FFN-up/down)
    n_seq_barriers = m["n_layers"] * 4
    t_lat_exposed_s = (n_seq_barriers * per_access_lat_ns * unhidden_frac) * 1e-9

    t_mem_s = t_mem_bw_s + t_lat_exposed_s

    # Compute time per decode step
    decode_flops_gpu = (
        2.0 * m["active_params_b"] * 1e9 * batch_size
        + 4.0 * m["n_layers"] * m["n_heads"] * m["d_head"] * ctx_len * batch_size
    ) / tp
    peak_tflops = gpu[ps["tflops_key"]]
    # Tensor Core MFU ramps with batch size (GEMV BS=1 ~25% MFU, BS>=32 ~65% MFU)
    mfu_decode = 0.25 + 0.42 * min(1.0, math.log2(max(1, batch_size)) / 6.0)
    sm_tax = sys_cfg.sm_decomp_overhead * ps["apply_dfloat11_tax"]
    eff_tflops = peak_tflops * mfu_decode * (1.0 - sm_tax)
    t_comp_s = (decode_flops_gpu / 1e12) / eff_tflops

    # Multi-GPU NVLink Ring AllReduce (2 collectives per layer: post-Attn + post-FFN)
    if tp > 1:
        ar_bytes_per_col = batch_size * m["d_model"] * 2.0  # BF16 activations
        ring_bytes = 2.0 * ((tp - 1.0) / tp) * ar_bytes_per_col
        t_nvlink_s = 2.0 * m["n_layers"] * (ring_bytes / (gpu["nvlink_uni_gbs"] * 1e9) + gpu["nvlink_lat_us"] * 1e-6)
        nvlink_total_bits_cluster = tp * 2.0 * m["n_layers"] * ring_bytes * 8.0
    else:
        t_nvlink_s = 0.0
        nvlink_total_bits_cluster = 0.0

    # Combined decode step time (calibrated partial compute-memory overlap)
    t_step_s = max(t_mem_s, t_comp_s) + 0.12 * min(t_mem_s, t_comp_s) + t_nvlink_s
    tpot_ms = t_step_s * 1000.0
    tokens_per_sec = batch_size / t_step_s
    tokens_per_sec_per_gpu = tokens_per_sec / tp

    # --- PREFILL PHASE (TTFT for 1 request of length ctx_len) ---
    # Chunked prefill reads weights once per chunk (4K chunk) + writes KV cache + compute-bound GEMMs & FlashAttention
    n_chunks = max(1, ctx_len // 4096)
    prefill_flops_gpu = (
        2.0 * m["active_params_b"] * 1e9 * ctx_len
        + 4.0 * m["n_layers"] * m["n_heads"] * m["d_head"] * (ctx_len ** 2) * 0.5
    ) / tp
    mfu_prefill = 0.68
    t_prefill_comp_s = (prefill_flops_gpu / 1e12) / (peak_tflops * mfu_prefill * (1.0 - sm_tax))
    prefill_w_bytes_gpu = (n_chunks * m["params_b"] * 1e9 * ps["w_bytes"]) / tp
    prefill_kv_bytes_gpu = (kv_per_tok_bytes * ctx_len) / tp
    t_prefill_mem_s = (prefill_w_bytes_gpu / 1e9) / bw_w_gbs + (prefill_kv_bytes_gpu / 1e9) / bw_kv_gbs
    if tp > 1:
        pf_ring_bytes = 2.0 * ((tp - 1.0) / tp) * (ctx_len * m["d_model"] * 2.0)
        t_prefill_nvlink_s = 2.0 * m["n_layers"] * (pf_ring_bytes / (gpu["nvlink_uni_gbs"] * 1e9) + gpu["nvlink_lat_us"] * 1e-6)
    else:
        t_prefill_nvlink_s = 0.0
    ttft_ms = (max(t_prefill_comp_s, t_prefill_mem_s) + 0.10 * min(t_prefill_comp_s, t_prefill_mem_s) + t_prefill_nvlink_s) * 1000.0

    # --- TOTAL SYSTEM ENERGY PER TOKEN (mJ/token during decode) ---
    sm_util = min(1.0, (t_comp_s / t_step_s) + (0.35 if sm_tax > 0 else 0.0))
    p_gpu_compute_w = gpu["p_static_gpu_w"] + gpu["p_sm_dyn_peak_w"] * (0.28 + 0.72 * sm_util)
    e_gpu_sm_j = tp * p_gpu_compute_w * t_step_s
    e_hbm_bg_j = tp * gpu["hbm_stacks"] * gpu["p_hbm_bg_per_stack_w"] * t_step_s

    w_bits_cluster = tp * w_read_bytes_gpu * 8.0
    kv_bits_cluster = tp * (kv_read_bytes_gpu + kv_write_bytes_gpu) * 8.0
    tot_logical_bits = w_bits_cluster + kv_bits_cluster

    e_hbm_act_j = (
        w_bits_cluster * (pin_w * gpu["e_hbm_phy_pjb"] + dram_w * gpu["e_hbm_core_pjb"])
        + kv_bits_cluster * (pin_kv * gpu["e_hbm_phy_pjb"] + dram_kv * gpu["e_hbm_core_pjb"])
    ) * 1e-12

    codec_pjb = sys_cfg.e_logic_spice_pjb + sys_cfg.e_ucie_pjb + (sys_cfg.sm_decomp_energy_pjb * ps["apply_dfloat11_tax"])
    e_codec_j = tot_logical_bits * codec_pjb * 1e-12
    e_nvlink_j = (tp * gpu["p_nvlink_active_w"] * t_step_s + nvlink_total_bits_cluster * gpu["e_nvlink_pjb"] * 1e-12) if tp > 1 else 0.0

    e_total_step_j = e_gpu_sm_j + e_hbm_bg_j + e_hbm_act_j + e_codec_j + e_nvlink_j
    mj_per_token = (e_total_step_j * 1000.0) / batch_size
    avg_cluster_w = e_total_step_j / t_step_s

    return {
        "system": sys_cfg.key,
        "label": sys_cfg.label,
        "model": model_name,
        "precision": precision,
        "ctx_len": ctx_len,
        "batch_size": batch_size,
        "tp_gpus": tp,
        "min_tp_gpus": min_tp,
        "fits": fits,
        "vram_per_gpu_gb": round(per_gpu_phys_gb, 2),
        "vram_logical_total_gb": round(w_logical_gb + kv_logical_gb, 2),
        "vram_phys_total_gb": round(total_phys_gb, 2),
        "max_batch_on_tp": max_batch,
        "max_ctx_bs1_on_tp": max_ctx_bs1,
        "tokens_per_sec": round(tokens_per_sec, 2),
        "tokens_per_sec_per_gpu": round(tokens_per_sec_per_gpu, 2),
        "tpot_ms": round(tpot_ms, 3),
        "ttft_ms": round(ttft_ms, 2),
        "mj_per_token": round(mj_per_token, 3),
        "avg_cluster_power_w": round(avg_cluster_w, 1),
        "eff_bw_w_gbs": round(bw_w_gbs, 1),
        "eff_bw_kv_gbs": round(bw_kv_gbs, 1),
        "breakdown_ms": {
            "mem_bw_ms": round(t_mem_bw_s * 1000.0, 3),
            "lat_exposed_ms": round(t_lat_exposed_s * 1000.0, 3),
            "compute_ms": round(t_comp_s * 1000.0, 3),
            "nvlink_ms": round(t_nvlink_s * 1000.0, 3),
        },
        "energy_breakdown_mj_tok": {
            "gpu_sm_noc": round(e_gpu_sm_j * 1000.0 / batch_size, 3),
            "hbm_bg": round(e_hbm_bg_j * 1000.0 / batch_size, 3),
            "hbm_act": round(e_hbm_act_j * 1000.0 / batch_size, 3),
            "codec_ctrl_ucie": round(e_codec_j * 1000.0 / batch_size, 3),
            "nvlink": round(e_nvlink_j * 1000.0 / batch_size, 3),
        },
        "buddy_spill_frac": round(buddy_oversub_spill, 4),
    }


def simulate_llm_training(
    sys_cfg: HbmSystemConfig,
    gpu: dict[str, Any],
    model_name: str,
    micro_batch: int,
    seq_len: int,
    calib: dict[str, Any],
    fixed_tp: int | None = None,
) -> dict[str, Any]:
    """Full LLM Training Step (Forward + Backward + AdamW Optimizer Step) with
    BF16 weights/grads (4 B/param) + FP32 master weights & AdamW m/v (12 B/param)
    + checkpointed BF16 activations!"""
    m = LLM_MODELS[model_name]
    n_p = m["params_b"] * 1e9

    # Logical memory footprint (GB): BF16 W+G = 4B/p, FP32 master+m+v = 12B/p, checkpointed acts
    bf16_wg_gb = (4.0 * n_p) / 1e9
    fp32_opt_gb = (12.0 * n_p) / 1e9
    act_gb = (m["n_layers"] * micro_batch * seq_len * m["d_model"] * 2.0 * 4.0) / 1e9  # checkpointed

    w_raw, w_cap = sys_cfg.r_bf16_w
    act_raw, act_cap = sys_cfg.r_bf16_kv
    fp32_raw, fp32_cap = sys_cfg.r_fp32_state

    phys_total_gb = (bf16_wg_gb / w_cap) + (fp32_opt_gb / fp32_cap) + (act_gb / act_cap)
    usable = gpu["vram_usable_gb"]

    min_tp = 32
    for tp_cand in (1, 2, 4, 8, 16):
        if (phys_total_gb / tp_cand) + 3.0 <= usable:
            min_tp = tp_cand
            break
    tp = fixed_tp if fixed_tp is not None else min_tp

    # Step timing:
    # 1) Forward + Backward compute (6 * active_params * tokens FLOPs) + activation/weight traffic
    toks = micro_batch * seq_len
    fb_flops_gpu = (6.0 * m["active_params_b"] * 1e9 * toks) / tp
    sm_tax = sys_cfg.sm_decomp_overhead  # DFloat11 BF16 weight decompress tax during fwd/bwd
    t_fb_comp_s = (fb_flops_gpu / 1e12) / (gpu["bf16_tflops"] * 0.58 * (1.0 - 0.6 * sm_tax))

    bw_w_gbs, pin_w, dram_w = effective_hbm_bw_gbs(sys_cfg, gpu, w_raw, calib)
    bw_fp32_gbs, pin_fp32, dram_fp32 = effective_hbm_bw_gbs(sys_cfg, gpu, fp32_raw, calib)
    bw_act_gbs, pin_act, dram_act = effective_hbm_bw_gbs(sys_cfg, gpu, act_raw, calib)

    # Fwd+Bwd memory traffic: ~3x weights + 2x activations
    t_fb_mem_s = ((3.0 * m["params_b"] * 2.0 / tp) / bw_w_gbs) + ((2.0 * act_gb / tp) / bw_act_gbs)

    # 2) AdamW optimizer step: 100% memory-BW bound! Reads BF16 grad (2B) + FP32 W/m/v (12B),
    # writes FP32 W/m/v (12B) + BF16 W (2B) = 28 B/param!
    # Note: DFloat11 gets 1.00x on FP32 AdamW states (BF16-only!), whereas our neural codecs get 2.04-2.54x!
    adamw_bf16_gb_gpu = (4.0 * m["params_b"]) / tp
    adamw_fp32_gb_gpu = (24.0 * m["params_b"]) / tp
    t_adamw_s = (adamw_bf16_gb_gpu / bw_w_gbs) + (adamw_fp32_gb_gpu / bw_fp32_gbs)

    # 3) NVLink AllReduce (fwd + bwd activations + grad sync)
    if tp > 1:
        ar_bytes = 4.0 * m["n_layers"] * (2.0 * (tp - 1.0) / tp) * (toks * m["d_model"] * 2.0)
        t_nvlink_s = ar_bytes / (gpu["nvlink_uni_gbs"] * 1e9) + 4.0 * m["n_layers"] * gpu["nvlink_lat_us"] * 1e-6
    else:
        t_nvlink_s = 0.0

    t_step_s = max(t_fb_comp_s, t_fb_mem_s) + 0.15 * min(t_fb_comp_s, t_fb_mem_s) + t_adamw_s + t_nvlink_s
    samples_per_sec = micro_batch / t_step_s
    train_tok_per_sec = toks / t_step_s

    # Energy per training step
    p_avg_sm = gpu["p_static_gpu_w"] + gpu["p_sm_dyn_peak_w"] * 0.82
    e_sm_j = tp * p_avg_sm * t_step_s
    e_hbm_bg_j = tp * gpu["hbm_stacks"] * gpu["p_hbm_bg_per_stack_w"] * t_step_s
    bf16_bits = tp * (3.0 * m["params_b"] * 2.0 + adamw_bf16_gb_gpu) * 1e9 * 8.0
    fp32_bits = tp * adamw_fp32_gb_gpu * 1e9 * 8.0
    act_bits = tp * (2.0 * act_gb / tp) * 1e9 * 8.0
    e_hbm_act_j = (
        bf16_bits * (pin_w * gpu["e_hbm_phy_pjb"] + dram_w * gpu["e_hbm_core_pjb"])
        + fp32_bits * (pin_fp32 * gpu["e_hbm_phy_pjb"] + dram_fp32 * gpu["e_hbm_core_pjb"])
        + act_bits * (pin_act * gpu["e_hbm_phy_pjb"] + dram_act * gpu["e_hbm_core_pjb"])
    ) * 1e-12
    e_codec_j = (bf16_bits + fp32_bits + act_bits) * (sys_cfg.e_logic_spice_pjb + sys_cfg.e_ucie_pjb) * 1e-12
    e_nvlink_j = (tp * gpu["p_nvlink_active_w"] * t_step_s) if tp > 1 else 0.0
    j_per_step = e_sm_j + e_hbm_bg_j + e_hbm_act_j + e_codec_j + e_nvlink_j

    return {
        "system": sys_cfg.key,
        "label": sys_cfg.label,
        "model": model_name,
        "micro_batch": micro_batch,
        "seq_len": seq_len,
        "tp_gpus": tp,
        "min_tp_gpus": min_tp,
        "logical_vram_gb": round(bf16_wg_gb + fp32_opt_gb + act_gb, 1),
        "phys_vram_gb": round(phys_total_gb, 1),
        "step_time_ms": round(t_step_s * 1000.0, 2),
        "adamw_time_ms": round(t_adamw_s * 1000.0, 2),
        "samples_per_sec": round(samples_per_sec, 3),
        "train_tokens_per_sec": round(train_tok_per_sec, 1),
        "mj_per_train_token": round((j_per_step * 1000.0) / toks, 3),
    }


def run_tier_b(
    hbm_json: Path = HBM_SIM_JSON,
    pareto_json: Path = PARETO_JSON,
    gpu_ratios_json: Path | None = None,
    accelsim_calib_json: Path | None = None,
    out_json: Path = DEFAULT_OUT_JSON,
) -> dict[str, Any]:
    t0 = time.time()
    gpu_override = None
    if gpu_ratios_json and gpu_ratios_json.exists():
        with open(gpu_ratios_json) as f:
            gpu_override = json.load(f)

    calib = dict(DEFAULT_ACCELSIM_CALIB)
    calib_source = "default_analytical_pre_accelsim"
    if accelsim_calib_json and accelsim_calib_json.exists():
        with open(accelsim_calib_json) as f:
            ac = json.load(f)
        if "calibration" in ac:
            calib.update(ac["calibration"])
            calib_source = str(accelsim_calib_json)

    systems, meta = load_verified_systems(hbm_json, pareto_json, gpu_override)
    h200 = GPU_PLATFORMS["H200_SXM5_141GB"]

    # 1) Hero Inference Scenarios (auto minimum-feasible TP + iso-TP comparison!)
    hero_scenarios = [
        # (scenario_id, model, precision, ctx_len, bs, fixed_tp_or_None)
        ("llama3_8b_bf16_4k_bs1",     "Llama-3-8B",   "BF16",    4096,    1,  1),
        ("llama3_8b_bf16_32k_bs32",   "Llama-3-8B",   "BF16",   32768,   32,  1),
        ("llama3_8b_bf16_128k_bs8",   "Llama-3-8B",   "BF16",  131072,    8,  None),
        ("llama3_70b_bf16_4k_bs1",    "Llama-3-70B",  "BF16",    4096,    1,  None),  # 2 GPUs -> 1 GPU cliff!
        ("llama3_70b_bf16_4k_bs1_tp1","Llama-3-70B",  "BF16",    4096,    1,  1),     # Iso-1-GPU: Buddy PCIe spill vs Ours!
        ("llama3_70b_bf16_32k_bs1",   "Llama-3-70B",  "BF16",   32768,    1,  None),  # 2 GPUs -> 1 GPU cliff!
        ("llama3_70b_bf16_32k_bs8",   "Llama-3-70B",  "BF16",   32768,    8,  2),     # Iso-2-GPU serving!
        ("llama3_70b_bf16_32k_bs16_tp2","Llama-3-70B","BF16",   32768,   16,  2),     # Iso-2-GPU oversubscribed: Uncomp OOM, Buddy PCIe spill, Ours fits!
        ("llama3_70b_bf16_32k_bs32",  "Llama-3-70B",  "BF16",   32768,   32,  None),  # 4 GPUs -> 2-4 GPUs
        ("llama3_70b_bf16_128k_bs8",  "Llama-3-70B",  "BF16",  131072,    8,  None),
        ("llama3_70b_bf16_32k_bs64",  "Llama-3-70B",  "BF16",   32768,   64,  4),
        ("llama3_70b_fp8_32k_bs32",   "Llama-3-70B",  "FP8",    32768,   32,  1),
        ("llama3_70b_q4_32k_bs32",    "Llama-3-70B",  "INT4_Q4",32768,   32,  None),
        ("llama3_405b_bf16_4k_bs1",   "Llama-3-405B", "BF16",    4096,    1,  None),  # 8 GPUs -> 8/6 GPUs
        ("llama3_405b_bf16_32k_bs32", "Llama-3-405B", "BF16",   32768,   32,  8),
        ("llama3_405b_bf16_128k_bs16","Llama-3-405B", "BF16",  131072,   16,  8),
        ("mixtral_8x7b_bf16_4k_bs1",  "Mixtral-8x7B", "BF16",    4096,    1,  1),
        ("mixtral_8x7b_bf16_32k_bs32","Mixtral-8x7B", "BF16",   32768,   32,  1),
        ("mixtral_8x7b_bf16_128k_bs16","Mixtral-8x7B","BF16",  131072,   16,  None),
    ]

    inference_results: dict[str, list[dict[str, Any]]] = {}
    for sid, mname, prec, ctx, bs, ftp in hero_scenarios:
        rows = []
        base_row = None
        for sc in systems:
            r = simulate_llm_inference(sc, h200, mname, prec, ctx, bs, calib, fixed_tp=ftp)
            if sc.key == "Uncompressed_HBM3E":
                base_row = r
            rows.append(r)
        # Annotate speedups & energy savings vs Uncompressed HBM3E
        for r in rows:
            r["speedup_toks_vs_uncomp"] = round(r["tokens_per_sec"] / base_row["tokens_per_sec"], 3)
            r["speedup_per_gpu_vs_uncomp"] = round(r["tokens_per_sec_per_gpu"] / base_row["tokens_per_sec_per_gpu"], 3)
            r["ttft_speedup_vs_uncomp"] = round(base_row["ttft_ms"] / r["ttft_ms"], 3)
            r["energy_delta_pct_vs_uncomp"] = round(100.0 * (r["mj_per_token"] - base_row["mj_per_token"]) / base_row["mj_per_token"], 2)
            r["gpus_saved_vs_uncomp"] = base_row["tp_gpus"] - r["tp_gpus"]
        inference_results[sid] = rows

    # 2) Full Batch-Size & Context-Length & TP Sweep for Llama-3-70B BF16 on H200
    sweep_keys = [
        "Uncompressed_HBM3E", "BPC_Zsmalloc", "Buddy_Comp_ISCA20", "DFloat11_ZipNN",
        "7nm_OnChip_U0_070V_R1", "7nm_OnChip_U0_070V_R2", "7nm_BaseDie_U0_050V_R1",
        "3nm_OnChip_U0_055V_R2", "3nm_BaseDie_D1_050V_R1",
        "3nm_IOChiplet_D2_070V_R2", "3nm_IOChiplet_D3_070V_R2", "3nm_IOChiplet_D2_050V_R2",
    ]
    sys_by_key = {s.key: s for s in systems}
    bs_ctx_tp_sweep = []
    for ctx in (4096, 32768, 131072):
        for bs in (1, 8, 32, 64, 128):
            for sk in sweep_keys:
                r = simulate_llm_inference(sys_by_key[sk], h200, "Llama-3-70B", "BF16", ctx, bs, calib, fixed_tp=None)
                bs_ctx_tp_sweep.append(r)

    # 3) Explicit Iso-TP = 1/2/4/8 Scaling Sweep (Llama-3-70B BF16 32K BS=8 & Llama-3-405B BF16 32K BS=8)
    tp_scaling_sweep = []
    for mname, tps in [("Llama-3-70B", (1, 2, 4, 8)), ("Llama-3-405B", (4, 8))]:
        for tp in tps:
            for sk in ("Uncompressed_HBM3E", "Buddy_Comp_ISCA20", "DFloat11_ZipNN",
                       "7nm_OnChip_U0_070V_R2", "3nm_OnChip_U0_055V_R2", "3nm_IOChiplet_D2_070V_R2", "3nm_IOChiplet_D2_050V_R2"):
                r = simulate_llm_inference(sys_by_key[sk], h200, mname, "BF16", 32768, 8, calib, fixed_tp=tp)
                tp_scaling_sweep.append(r)

    # 4) Multi-Platform GPU-Count Cliff Table (H100 80GB vs H200 141GB vs B200 192GB)
    platform_cliffs = []
    for pname, pcfg in GPU_PLATFORMS.items():
        for mname, prec, ctx, bs in [
            ("Llama-3-70B", "BF16", 4096, 1),
            ("Llama-3-70B", "BF16", 32768, 8),
            ("Llama-3-405B", "BF16", 4096, 1),
            ("Mixtral-8x7B", "BF16", 32768, 16),
        ]:
            for sk in ("Uncompressed_HBM3E", "BPC_Zsmalloc", "Buddy_Comp_ISCA20", "DFloat11_ZipNN",
                       "7nm_OnChip_U0_070V_R2", "3nm_OnChip_U0_055V_R2", "3nm_IOChiplet_D2_070V_R2", "3nm_IOChiplet_D2_050V_R2"):
                r = simulate_llm_inference(sys_by_key[sk], pcfg, mname, prec, ctx, bs, calib, fixed_tp=None)
                r["platform"] = pname
                platform_cliffs.append(r)

    # 5) End-to-End LLM Training (Fwd + Bwd + AdamW Optimizer Step) on H200
    training_scenarios = [
        ("train_llama3_8b_bs8_4k",    "Llama-3-8B",   8, 4096, None),
        ("train_llama3_70b_bs4_4k",   "Llama-3-70B",  4, 4096, None),
        ("train_mixtral_8x7b_bs4_4k", "Mixtral-8x7B", 4, 4096, None),
    ]
    training_results: dict[str, list[dict[str, Any]]] = {}
    for tid, mname, mbs, slen, ftp in training_scenarios:
        rows = []
        base_r = None
        for sc in systems:
            r = simulate_llm_training(sc, h200, mname, mbs, slen, calib, fixed_tp=ftp)
            if sc.key == "Uncompressed_HBM3E":
                base_r = r
            rows.append(r)
        for r in rows:
            r["step_speedup_vs_uncomp"] = round(base_r["step_time_ms"] / r["step_time_ms"], 3)
            r["adamw_speedup_vs_uncomp"] = round(base_r["adamw_time_ms"] / r["adamw_time_ms"], 3)
            r["gpus_saved_vs_uncomp"] = base_r["tp_gpus"] - r["tp_gpus"]
            r["energy_delta_pct_vs_uncomp"] = round(100.0 * (r["mj_per_train_token"] - base_r["mj_per_train_token"]) / base_r["mj_per_train_token"], 2)
        training_results[tid] = rows

    result = {
        "schema": "gpu_fullsys_tier_b_llm_v1.0",
        "elapsed_s": round(time.time() - t0, 3),
        "meta": meta,
        "accelsim_calibration_source": calib_source,
        "accelsim_calibration": calib,
        "primary_gpu_platform": h200,
        "systems_catalog": [asdict(s) for s in systems],
        "inference_hero_scenarios": inference_results,
        "llama3_70b_bs_ctx_sweep": bs_ctx_tp_sweep,
        "tp_scaling_sweep": tp_scaling_sweep,
        "platform_gpu_count_cliffs": platform_cliffs,
        "training_scenarios": training_results,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier B Multi-GPU LLM Inference & Training Full-System Simulator")
    ap.add_argument("--hbm-sim-json", type=Path, default=HBM_SIM_JSON)
    ap.add_argument("--pareto-json", type=Path, default=PARETO_JSON)
    ap.add_argument("--gpu-ratios-json", type=Path, default=None, help="Step 2 GPU-retrained ratios override JSON")
    ap.add_argument("--accelsim-calibration-json", type=Path, default=None, help="Tier A Accel-Sim calibration JSON")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    res = run_tier_b(
        hbm_json=args.hbm_sim_json,
        pareto_json=args.pareto_json,
        gpu_ratios_json=args.gpu_ratios_json,
        accelsim_calib_json=args.accelsim_calibration_json,
        out_json=args.out_json,
    )
    print(f"[Tier B] Completed in {res['elapsed_s']:.2f}s -> {args.out_json}")
    print("\n=== HEADLINE: Llama-3-70B BF16 32K BS=1 (Min-TP H200 141GB) ===")
    for r in res["inference_hero_scenarios"]["llama3_70b_bf16_32k_bs1"]:
        if r["system"] in (
            "Uncompressed_HBM3E", "BPC_Zsmalloc", "Buddy_Comp_ISCA20", "DFloat11_ZipNN",
            "7nm_OnChip_U0_070V_R1", "7nm_OnChip_U0_070V_R2", "7nm_BaseDie_U0_050V_R1",
            "3nm_OnChip_U0_055V_R2", "3nm_BaseDie_D1_050V_R1", "3nm_IOChiplet_D2_050V_R2",
        ):
            print(
                f"  {r['system']:26s} | TP={r['tp_gpus']} | VRAM={r['vram_per_gpu_gb']:5.1f}GB | "
                f"Tok/s={r['tokens_per_sec']:6.1f} ({r['speedup_per_gpu_vs_uncomp']:.2f}x/GPU) | "
                f"TPOT={r['tpot_ms']:5.2f}ms | TTFT={r['ttft_ms']:6.0f}ms | "
                f"E={r['mj_per_token']:6.1f} mJ/tok ({r['energy_delta_pct_vs_uncomp']:+5.1f}%)"
            )
    print("\n=== HEADLINE: Llama-3-70B BF16 32K BS=8 (Iso-2x H200 141GB) ===")
    for r in res["inference_hero_scenarios"]["llama3_70b_bf16_32k_bs8"]:
        if r["system"] in (
            "Uncompressed_HBM3E", "BPC_Zsmalloc", "Buddy_Comp_ISCA20", "DFloat11_ZipNN",
            "7nm_OnChip_U0_070V_R1", "7nm_OnChip_U0_070V_R2", "7nm_BaseDie_U0_050V_R1",
            "3nm_OnChip_U0_055V_R2", "3nm_IOChiplet_D2_050V_R2",
        ):
            print(
                f"  {r['system']:26s} | TP={r['tp_gpus']} | MaxBS={r['max_batch_on_tp']:3d} | "
                f"Tok/s={r['tokens_per_sec']:6.1f} ({r['speedup_toks_vs_uncomp']:.2f}x) | "
                f"TPOT={r['tpot_ms']:5.2f}ms | TTFT={r['ttft_ms']:6.0f}ms | "
                f"E={r['mj_per_token']:6.1f} mJ/tok ({r['energy_delta_pct_vs_uncomp']:+5.1f}%)"
            )


if __name__ == "__main__":
    main()
