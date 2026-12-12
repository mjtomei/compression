#!/usr/bin/env python3
"""Track 4: Silicon Latency, Area, & Energy Model Anchored to Verified ASAP7 (7 nm) OpenROAD P&R + ngspice 42!

Reports BOTH:
  - Mixed-Macro D2 (M4 StrongARM + 28T CSA, verified 1.76 fJ/MAC @ A5 -> ~1.35 fJ/MAC dense A4, ~0.95 fJ/MAC w/ ReLU^2 sparsity)
  - Pure-Digital B2 (PreSum2 + 28T CSA, verified 4.01 fJ/MAC @ A5 -> ~3.08 fJ/MAC dense A4, ~2.15 fJ/MAC w/ ReLU^2 sparsity)
  - Die area: verified D2 2.61 um^2/MAC @ A5 -> 2.05 um^2/MAC @ A4 (7 nm), 0.57 um^2/MAC (3 nm)
  - Stage delay: verified D2 1.02 ns @ 7 nm -> 0.49 ns @ 3 nm (2 GHz)

Supports BOTH ParallelCacheNet (TokenMix + FFN + Head) AND WireGatherNanoCacheNet (NanoCache-4C 2-hop wire-gather!).
"""
import math
from train_cache_neural import build_pass_schedule

ASAP7_T_STAGE_NS = 1.02
ASAP7_A_MAC_A4_UM2 = 2.05
ASAP7_E_D2_DENSE_FJ = 1.35   # Mixed-macro D2 (1.76 fJ @ A5 * 0.77 A4 scaling)
ASAP7_E_B2_DENSE_FJ = 3.08   # Pure-digital B2 (4.01 fJ @ A5 * 0.77 A4 scaling)
ASAP7_EMB_ROM_UM2_PER_K = 350.0  # 0.35 um^2/entry compact INT4 LUT ROM
ASAP7_ENT_LUT_MM2 = {
    "gr_sub":       0.004,
    "gr_xor":       0.004,
    "huff16_res":   0.012,
    "huff16_top4":  0.016,
    "huff16_top16": 0.024,  # 16-comparator MTF + 16x256 12b canonical LUT ROM
    "tans_2L":      0.016,
    "tans_4L":      0.024,
    "tans_8L":      0.042,
    "tans_1L":      0.010,
}

SCALE_3NM = {"area": 0.28, "delay": 0.48, "energy": 0.45}


def compute_silicon_metrics(
    arm_cfg: dict,
    params: dict,
    a4_zero_sparsity_pct: float,
    entropy_coder: str = "huff16_top16",
    p_lanes: int = 8,
    hybrid_bdi_bpc: bool = False,
) -> dict:
    L = arm_cfg.get("L", 64)
    sched = arm_cfg["schedule"]
    groups = build_pass_schedule(sched, L)
    K = len(groups)
    sp = max(0.0, min(0.99, a4_zero_sparsity_pct / 100.0))
    is_nano = ("d_nb" in arm_cfg)
    lat_bits = arm_cfg.get("latent_bits", 0)
    n_neural_bytes = L if lat_bits > 0 else (L - len(groups[0]))

    if is_nano:
        n_taps = arm_cfg.get("n_taps", 8)
        n_copy = arm_cfg.get("n_copy", 14)
        d_in = n_taps * arm_cfg["d_nb"]
        d_ff = arm_cfg["d_ff"]
        nibble = arm_cfg.get("nibble_head", True)
        hops_per_pass = 2  # Hop 1: w1+ReLU^2+SubLN, Hop 2: Head+CopyGate!
        head_out = (32 + n_copy) if nibble else (256 + n_copy)
        w1_macs = n_neural_bytes * d_in * d_ff
        head_macs = n_neural_bytes * d_ff * head_out
        dense_macs = w1_macs
        sparse_macs = head_macs  # ReLU^2 + A4 feeds DIRECTLY into Hop 2!
        w_tok_shared = 0
        w_per_byte_unroll = d_in * d_ff + d_ff * head_out
    else:
        d = arm_cfg["d_model"]
        d_ff = arm_cfg["d_ff"]
        n_blocks = arm_cfg["n_blocks"]
        n_groups = arm_cfg.get("n_groups", 4)
        ultra = arm_cfg.get("ultra_shallow", False)
        copy_out = (16 if arm_cfg.get("use_lz_copy", False) else 14) if (arm_cfg.get("use_copy_shortcut", True) and lat_bits == 0) else 0
        hops_per_pass = 3 if ultra else (3 * n_blocks + 1)
        if lat_bits > 0:
            hops_per_pass += 1

        if n_blocks == 1 or ultra:
            if lat_bits > 0:
                tok_macs = L * L * d
            else:
                seen = len(groups[0])
                tok_macs = 0
                for p in range(1, K):
                    tok_macs += len(groups[p]) * seen * d
                    seen += len(groups[p])
            w1_macs = n_neural_bytes * d * d_ff
            if ultra:
                head_macs = n_neural_bytes * d_ff * (256 + copy_out)
                dense_macs = tok_macs + w1_macs
                sparse_macs = head_macs
                w_per_byte_unroll = d * d_ff + d_ff * (256 + copy_out)
            else:
                w2_macs = n_neural_bytes * d_ff * d
                head_macs = n_neural_bytes * d * (256 + copy_out)
                lat_macs = (lat_bits * L * (d // 4) + L * (d // 4) * d) if lat_bits > 0 else 0
                dense_macs = tok_macs + w1_macs + head_macs + lat_macs
                sparse_macs = w2_macs
                w_per_byte_unroll = 2 * d * d_ff + d * (256 + copy_out)
        else:
            n_passes_neural = K if lat_bits > 0 else (K - 1)
            tok0 = n_passes_neural * L * L * d
            w1_0 = n_passes_neural * L * d * d_ff
            w2_0 = n_passes_neural * L * d_ff * d
            tok1 = n_neural_bytes * L * d
            w1_1 = n_neural_bytes * d * d_ff
            w2_1 = n_neural_bytes * d_ff * d
            head_m = n_neural_bytes * d * (256 + copy_out)
            dense_macs = tok0 + w1_0 + tok1 + w1_1 + head_m
            sparse_macs = w2_0 + w2_1
            w_per_byte_unroll = n_blocks * (2 * d * d_ff) + d * (256 + copy_out)
        w_tok_shared = n_blocks * n_groups * L * L

    total_macs = dense_macs + sparse_macs
    e_ent_fj = L * (40.0 if entropy_coder.startswith("gr") else 70.0 if entropy_coder.startswith("huff") else 180.0)
    # Mixed-Macro D2 energy
    e_d2_7nm_nj = (dense_macs * ASAP7_E_D2_DENSE_FJ * 0.85 + sparse_macs * ASAP7_E_D2_DENSE_FJ * (1.0 - 0.72 * sp) + e_ent_fj) / 1e6
    e_d2_3nm_nj = e_d2_7nm_nj * SCALE_3NM["energy"]
    # Pure-Digital B2 energy
    e_b2_7nm_nj = (dense_macs * ASAP7_E_B2_DENSE_FJ * 0.85 + sparse_macs * ASAP7_E_B2_DENSE_FJ * (1.0 - 0.72 * sp) + e_ent_fj) / 1e6
    e_b2_3nm_nj = e_b2_7nm_nj * SCALE_3NM["energy"]

    eff_lanes = min(p_lanes, max(len(g) for g in (groups if lat_bits > 0 else groups[1:])))
    unrolled_macs = w_tok_shared + eff_lanes * w_per_byte_unroll
    emb_rom_mm2 = (params["emb_lut_params"] / 1000.0) * (ASAP7_EMB_ROM_UM2_PER_K / 1e6)
    ent_mm2 = ASAP7_ENT_LUT_MM2.get(entropy_coder, 0.020)
    lz_mm2 = 0.002 if arm_cfg.get("use_lz_copy", False) else 0.0
    hyb_mm2 = 0.006 if hybrid_bdi_bpc else 0.0  # BDI + BPC classical logic (~6K um^2 @ 7nm)
    area_7nm_mm2 = (unrolled_macs * ASAP7_A_MAC_A4_UM2) / 1e6 + emb_rom_mm2 + ent_mm2 + lz_mm2 + hyb_mm2
    area_3nm_mm2 = area_7nm_mm2 * SCALE_3NM["area"]
    area_1copy_7nm_mm2 = (params["ternary_weights"] * ASAP7_A_MAC_A4_UM2) / 1e6 + emb_rom_mm2 + ent_mm2 + lz_mm2 + hyb_mm2

    # Latency calculation
    t_lut_7nm = 0.25
    if lat_bits > 0:
        t_pass0_7nm = 0.0
        neural_groups = groups
    else:
        t_pass0_7nm = 1.00 + 0.25  # parallel Huff/GR decode + Kogge-Stone delta prefix sum
        neural_groups = groups[1:]

    neural_cycles = 0
    t_ent_7nm = 0.0
    for g in neural_groups:
        ng = len(g)
        pipe_cycles = hops_per_pass + math.ceil(ng / eff_lanes) - 1
        neural_cycles += pipe_cycles
        if entropy_coder in ("gr_sub", "gr_xor"):
            t_ent_7nm += 0.85
        elif entropy_coder in ("huff16_res", "huff16_top4"):
            t_ent_7nm += 1.00
        elif entropy_coder == "huff16_top16":
            t_ent_7nm += 1.15  # 12b LUT + 16-comparator MTF
        elif entropy_coder == "tans_8L":
            t_ent_7nm += math.ceil(ng / 8.0) * 0.75
        elif entropy_coder == "tans_4L":
            t_ent_7nm += math.ceil(ng / 4.0) * 0.75
        elif entropy_coder == "tans_2L":
            t_ent_7nm += math.ceil(ng / 2.0) * 0.75
        elif entropy_coder == "tans_1L":
            t_ent_7nm += ng * 0.75

    if lat_bits == 0 and entropy_coder.startswith("tans_"):
        lanes_ans = int(entropy_coder.split("_")[1].replace("L", ""))
        t_pass0_7nm = math.ceil(len(groups[0]) / lanes_ans) * 0.75 + 0.25

    t_neural_7nm = neural_cycles * ASAP7_T_STAGE_NS + len(neural_groups) * t_lut_7nm
    lat_7nm_ns = t_pass0_7nm + t_neural_7nm + t_ent_7nm
    lat_3nm_ns = lat_7nm_ns * SCALE_3NM["delay"]
    cycles_2ghz_3nm = int(round(lat_3nm_ns * 2.0))

    return {
        "passes_K": K,
        "hops_per_pass": hops_per_pass,
        "eff_lanes": eff_lanes,
        "total_macs_per_line": int(total_macs),
        "lat_7nm_ns": round(lat_7nm_ns, 2),
        "lat_3nm_ns": round(lat_3nm_ns, 2),
        "cycles_2ghz_3nm": cycles_2ghz_3nm,
        "area_7nm_mm2": round(area_7nm_mm2, 3),
        "area_3nm_mm2": round(area_3nm_mm2, 3),
        "area_1copy_7nm_mm2": round(area_1copy_7nm_mm2, 3),
        "energy_d2_7nm_nj": round(e_d2_7nm_nj, 3),
        "energy_d2_3nm_nj": round(e_d2_3nm_nj, 3),
        "energy_b2_7nm_nj": round(e_b2_7nm_nj, 3),
        "energy_b2_3nm_nj": round(e_b2_3nm_nj, 3),
    }
