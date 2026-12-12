#!/usr/bin/env python3
"""Re-evaluate Tier-B Multi-GPU LLM Inference (tok/s, MaxBS, GPU-count cuts, mJ/tok)
using the FINAL locked v5.0 Hero GPU architectures (Arch 1 On-Chip 0.70V 1.0T/1.5T,
Arch 2 HBM4 Base Die 0.50V 1.0T, Arch 3 UCIe-A IOD 0.55V 1.5T) and exact Dec 9
M=1024 P99.95 BIST-clamped per-tensor compression ratios + 3D-.spef VCD+SDF power.

Imports simulate_llm_inference directly from sim_gpu_llm_system.py and evaluates both:
  1. Verilator-calibrated (bw_conversion_eff_r2 = 0.425, matching live Verilator
     sm90__gemv_bf16 = 1.1537x at 1.50 TB/s/stk for NC-1 P99.95)
  2. Tier-A Accel-Sim calibrated (bw_conversion_eff_r2 = 0.6181, direct continuity
     with Step-2 GPU_FULLSYS_COMPRESSED_HBM3E_STEP2_REPORT.md)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/home/matt/compression")
sys.path.insert(0, str(ROOT / "gpu_fullsys_sim"))

import sim_gpu_llm_system as sim  # noqa: E402


def main() -> None:
    hol = json.load(open(ROOT / "results" / "stage4_e1_m1024_bist_holistic_regen.json"))
    calib_accelsim = json.load(open(ROOT / "gpu_fullsys_sim" / "tier_a_step2_calibration.json"))["calibration"]

    # Verilator-anchored calibration: NC-1 seen P99.95 weights_bf16 = 5.8274 bpb -> 1.3728x raw -> 1.3618x eff_r.
    # Live Verilator sm90__gemv_bf16 @ 1.50 TB/s/stk = 1.1537x -> (1.1537 - 1.0) / (1.3618 - 1.0) = 0.4248.
    calib_verilator = {
        "unhidden_lat_frac_by_warps": dict(calib_accelsim["unhidden_lat_frac_by_warps"]),
        "bw_conversion_eff_r2": 0.4248,
        "bw_conversion_eff_r1": 1.0,
    }

    # Exact Dec 9 P99.95 M=1024 per-tensor ratios with -4% ISO metadata and +5% KV safety buffer
    iso_net = float(hol.get("iso_meta_net_factor", 0.96))
    kv_buf = 1.0 + float(hol.get("kv_safety_buffer_frac", 0.05))

    def ratios_from_tensor_bpb(split: str, codec: str):
        t = hol["gpu_llm_tensor_bpb"][split][codec]["die_p99_95_ip_avg"]
        w_raw = 8.0 / float(t["weights_bf16"])
        kv_raw = 8.0 / float(t["kv_bf16"])
        fp32_raw = 8.0 / float(t["fp32_master_wt"])
        w_cap = max(1.0, w_raw * iso_net)
        kv_cap = max(1.0, (kv_raw * iso_net) / kv_buf)
        fp32_cap = max(1.0, fp32_raw * iso_net)
        fp8_w = sim._fp8_from_bf16(w_raw, w_cap, is_bf16_only=False)
        fp8_kv = sim._fp8_from_bf16(kv_raw, kv_cap, is_bf16_only=False)
        return (w_raw, w_cap), (kv_raw, kv_cap), fp8_w, fp8_kv, (1.12, 1.08), (fp32_raw, fp32_cap)

    # Active 3nm projected energy (pJ/logical bit) from Table 3 / all-37-app 3D-.spef VCD+SDF signoff:
    #   Arch 1 On-Chip 0.70V NC-1: 2.83 pJ/b (0 ns UCIe, 146.7 ns parallel 512B decode)
    #   Arch 2 Base Die 0.50V NC-1: 1.46 pJ/b (0 ns UCIe, 595 ns decode, 1.0 TB/s/stk pin-limited)
    #   Arch 3 UCIe-A IOD 0.55V NC-1: 1.71 pJ/b + 0.50 pJ/b UCIe = 2.21 pJ/b (4 ns UCIe, 325 ns decode, 1.5 TB/s/stk)
    #   Ref NC-3 IOD 0.55V: 6.39 pJ/b + 0.50 pJ/b UCIe (exceeds 40W/stk @ 1.5T; shown as capacity ref)
    def build_systems(split: str):
        u0_r = ratios_from_tensor_bpb(split, "U0")
        d2_r = ratios_from_tensor_bpb(split, "D2")
        return [
            sim.HbmSystemConfig(
                key="Uncompressed_HBM3E", label="Uncompressed HBM3E (JEDEC)",
                category="baseline", node="3nm", placement="on_chip", regime=1, regime_scale=1.0,
                model_id="Uncompressed", vdd="N/A", n_sub=1,
                codec_par_ns=0.0, ucie_rt_ns=0.0, e_logic_spice_pjb=0.0, e_ucie_pjb=0.0,
                base_die_thermal_mult=1.0, area_per_stack_mm2=0.0,
                r_bf16_w=(1.0, 1.0), r_bf16_kv=(1.0, 1.0), r_fp8_w=(1.0, 1.0),
                r_fp8_kv=(1.0, 1.0), r_q4_w=(1.0, 1.0), r_fp32_state=(1.0, 1.0),
                mtc_hit_rate=1.0, zero_sm_overhead=True,
            ),
            sim.HbmSystemConfig(
                key="DFloat11_ZipNN", label="DFloat11 (NeurIPS '25, SW SM)",
                category="published", node="sw", placement="on_chip", regime=2, regime_scale=1.45,
                model_id="DFloat11_ZipNN", vdd="N/A", n_sub=1,
                codec_par_ns=500.0, ucie_rt_ns=0.0, e_logic_spice_pjb=0.0, e_ucie_pjb=0.0,
                base_die_thermal_mult=1.0, area_per_stack_mm2=0.0,
                r_bf16_w=(1.460, 1.402), r_bf16_kv=(1.384, 1.265), r_fp8_w=(1.0, 1.0),
                r_fp8_kv=(1.0, 1.0), r_q4_w=(1.0, 1.0), r_fp32_state=(1.0, 1.0),
                sm_decomp_overhead=0.28, sm_decomp_energy_pjb=3.00, mtc_hit_rate=0.96, zero_sm_overhead=False,
            ),
            sim.HbmSystemConfig(
                key="Arch1_OnChip_NC1_1p0T", label="Arch 1: On-Chip NC-1 (0.70V, 1.0 TB/s/stk)",
                category="ours_3nm", node="3nm", placement="on_chip", regime=1, regime_scale=1.0,
                model_id="U0_K2_1L", vdd="0.70V", n_sub=3,
                codec_par_ns=146.7, ucie_rt_ns=0.0, e_logic_spice_pjb=2.83, e_ucie_pjb=0.0,
                base_die_thermal_mult=1.0, area_per_stack_mm2=8.8,
                r_bf16_w=u0_r[0], r_bf16_kv=u0_r[1], r_fp8_w=u0_r[2],
                r_fp8_kv=u0_r[3], r_q4_w=u0_r[4], r_fp32_state=u0_r[5],
                mtc_hit_rate=0.9583, zero_sm_overhead=True,
            ),
            sim.HbmSystemConfig(
                key="Arch1_OnChip_NC1_1p5T", label="Arch 1: On-Chip NC-1 (0.70V, 1.5 TB/s/stk)",
                category="ours_3nm", node="3nm", placement="on_chip", regime=2, regime_scale=1.5,
                model_id="U0_K2_1L", vdd="0.70V", n_sub=3,
                codec_par_ns=146.7, ucie_rt_ns=0.0, e_logic_spice_pjb=2.83, e_ucie_pjb=0.0,
                base_die_thermal_mult=1.0, area_per_stack_mm2=12.5,
                r_bf16_w=u0_r[0], r_bf16_kv=u0_r[1], r_fp8_w=u0_r[2],
                r_fp8_kv=u0_r[3], r_q4_w=u0_r[4], r_fp32_state=u0_r[5],
                mtc_hit_rate=0.9583, zero_sm_overhead=True,
            ),
            sim.HbmSystemConfig(
                key="Arch2_BaseDie_NC1_1p0T", label="Arch 2: HBM4 Base Die NC-1 (0.50V, 1.0 TB/s/stk)",
                category="ours_3nm", node="3nm", placement="hbm_base_die", regime=1, regime_scale=1.0,
                model_id="U0_K2_1L", vdd="0.50V", n_sub=8,
                codec_par_ns=595.4, ucie_rt_ns=0.0, e_logic_spice_pjb=1.46, e_ucie_pjb=0.0,
                base_die_thermal_mult=1.0, area_per_stack_mm2=32.7,
                r_bf16_w=u0_r[0], r_bf16_kv=u0_r[1], r_fp8_w=u0_r[2],
                r_fp8_kv=u0_r[3], r_q4_w=u0_r[4], r_fp32_state=u0_r[5],
                mtc_hit_rate=0.9583, zero_sm_overhead=True,
            ),
            sim.HbmSystemConfig(
                key="Arch3_IOD_NC1_1p5T", label="Arch 3: UCIe-A IOD NC-1 (0.55V, 1.5 TB/s/stk)",
                category="ours_3nm", node="3nm", placement="io_chiplet", regime=2, regime_scale=1.5,
                model_id="U0_K2_1L", vdd="0.55V", n_sub=6,
                codec_par_ns=325.7, ucie_rt_ns=4.0, e_logic_spice_pjb=1.71, e_ucie_pjb=0.50,
                base_die_thermal_mult=1.0, area_per_stack_mm2=26.3,
                r_bf16_w=u0_r[0], r_bf16_kv=u0_r[1], r_fp8_w=u0_r[2],
                r_fp8_kv=u0_r[3], r_q4_w=u0_r[4], r_fp32_state=u0_r[5],
                mtc_hit_rate=0.9583, zero_sm_overhead=True,
            ),
            sim.HbmSystemConfig(
                key="Ref_IOD_NC3_1p5T", label="Cap. Ref: NC-3 (0.55V, 1.5 TB/s/stk)",
                category="ours_3nm", node="3nm", placement="io_chiplet", regime=2, regime_scale=1.5,
                model_id="D2_Dense_1L_HFV3", vdd="0.55V", n_sub=6,
                codec_par_ns=731.4, ucie_rt_ns=4.0, e_logic_spice_pjb=6.39, e_ucie_pjb=0.50,
                base_die_thermal_mult=1.0, area_per_stack_mm2=118.5,
                r_bf16_w=d2_r[0], r_bf16_kv=d2_r[1], r_fp8_w=d2_r[2],
                r_fp8_kv=d2_r[3], r_q4_w=d2_r[4], r_fp32_state=d2_r[5],
                mtc_hit_rate=0.9583, zero_sm_overhead=True,
            ),
        ]

    scenarios = [
        ("70b_32k_bs1_h200_min",   "H200_SXM5_141GB", "Llama-3-70B",  "BF16", 32768,  1, None),
        ("70b_32k_bs8_h200_tp2",   "H200_SXM5_141GB", "Llama-3-70B",  "BF16", 32768,  8, 2),
        ("70b_32k_bs16_h200_min",  "H200_SXM5_141GB", "Llama-3-70B",  "BF16", 32768, 16, None),
        ("70b_32k_bs8_b200_min",   "B200_SXM6_192GB", "Llama-3-70B",  "BF16", 32768,  8, None),
        ("405b_4k_bs1_b200_min",   "B200_SXM6_192GB", "Llama-3-405B", "BF16",  4096,  1, None),
        ("405b_32k_bs32_h200_tp8", "H200_SXM5_141GB", "Llama-3-405B", "BF16", 32768, 32, 8),
    ]

    out = {"schema": "tier_b_v5_locked_hero_llm_v1", "calibrations": {}}
    for cname, calib in [("verilator_live_1p5T", calib_verilator), ("accelsim_step2", calib_accelsim)]:
        out["calibrations"][cname] = {}
        for split in ["seen", "heldout"]:
            systems = build_systems(split)
            res_split = {}
            for sid, plat, model, prec, ctx, bs, ftp in scenarios:
                gpu = sim.GPU_PLATFORMS[plat]
                rows = {}
                for sc in systems:
                    r = sim.simulate_llm_inference(sc, gpu, model, prec, ctx, bs, calib, fixed_tp=ftp)
                    rows[sc.key] = r
                # Add relative metrics vs Uncompressed_HBM3E
                u = rows["Uncompressed_HBM3E"]
                for k, r in rows.items():
                    r["toks_per_gpu_vs_uncomp"] = round(r["tokens_per_sec_per_gpu"] / u["tokens_per_sec_per_gpu"], 4)
                    r["toks_total_vs_uncomp"] = round(r["tokens_per_sec"] / u["tokens_per_sec"], 4)
                    r["energy_delta_pct_vs_uncomp"] = round(100.0 * (r["mj_per_token"] - u["mj_per_token"]) / u["mj_per_token"], 2)
                res_split[sid] = rows
            out["calibrations"][cname][split] = res_split

    out_path = ROOT / "results" / "tier_b_v5_locked_hero_llm.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")

    # Pretty print key summary tables
    for cname in ["verilator_live_1p5T", "accelsim_step2"]:
        print(f"\n================ {cname} (SEEN P99.95) ================")
        for sid in ["70b_32k_bs1_h200_min", "70b_32k_bs8_h200_tp2", "70b_32k_bs16_h200_min", "405b_4k_bs1_b200_min"]:
            print(f"--- {sid} ---")
            for k, r in out["calibrations"][cname]["seen"][sid].items():
                print(f"  {k:24s}: TP={r['tp_gpus']} fits={str(r['fits']):5s} MaxBS={r['max_batch_on_tp']:2d} "
                      f"tok/s={r['tokens_per_sec']:6.1f} tok/s/G={r['tokens_per_sec_per_gpu']:5.1f} ({r['toks_per_gpu_vs_uncomp']:.2f}x/G) "
                      f"mJ/tok={r['mj_per_token']:7.0f} ({r['energy_delta_pct_vs_uncomp']:+6.1f}%)")
        print(f"--- 70b_32k_bs1_h200_min (HELDOUT ZERO-SHOT P99.95) ---")
        for k, r in out["calibrations"][cname]["heldout"]["70b_32k_bs1_h200_min"].items():
            if k in ("Uncompressed_HBM3E", "Arch2_BaseDie_NC1_1p0T", "Arch3_IOD_NC1_1p5T", "Arch1_OnChip_NC1_1p5T"):
                print(f"  {k:24s}: TP={r['tp_gpus']} tok/s/G={r['tokens_per_sec_per_gpu']:5.1f} ({r['toks_per_gpu_vs_uncomp']:.2f}x/G) mJ/tok={r['mj_per_token']:7.0f} ({r['energy_delta_pct_vs_uncomp']:+6.1f}%)")


if __name__ == "__main__":
    main()
