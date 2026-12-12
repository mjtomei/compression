#!/usr/bin/env python3
"""Track 4 Master Assembler: Combine ALL Verified Track 1-4 Results into
results/cache_line_compression_pareto.json!

Includes:
  - All 12 Classical & Hybrid Hardware/Software Baselines (BDI, FPC, C-Pack, BPC, EBPC, FP-XOR,
    LZ4-Block, SC^2-Byte-Univ, SC^2-Byte-Adapt, SC^2-Word32 ISCA'14, HyComp-ZeroProf, HyComp-ISCA15,
    zstd -19 Plain / Univ-112KB / Spec-112KB) across 64 B, 128 B, and 256 B
  - HashFormerV2 6.7M AR Ceiling across 64 B, 128 B, and 256 B (incl. MemTrace-6!)
  - All 34+ Verified Parallel W1.58 x A4 (ReLU^2 + SubLN) Neural & Hybrid (BDI+BPC+Neural) Codecs
    across 1/2/4/8 passes, 18K-522K ternary params, 64 B / 128 B / 256 B, Huff16-Top16 & tANS-4L/1L
  - Exact {1x, 2x, 4x} Hardware Quantized LLC Capacity (Q24-Cap, % 4x, % 2x, Total >= 2x)
  - Exact Silicon Latency (7 nm & 3 nm ns + cycles @ 2 GHz), Area (mm^2), & Energy (nJ/line, BOTH
    mixed-macro D2 1.76 fJ/MAC and pure-digital B2 4.01 fJ/MAC!) anchored to ASAP7 OpenROAD P&R!
  - Clean 3-Way Annealed {1x, 2x, 4x} Standalone vs Hybrid-Miss Ablation Results
"""
import json
from pathlib import Path
from cache_silicon_model import compute_silicon_metrics

RESULTS_DIR = Path("/home/matt/compression/results")


def main():
    cl = json.loads((RESULTS_DIR / "cache_classical_baselines.json").read_text())
    hyb = json.loads((RESULTS_DIR / "cache_hybrid_verified_results.json").read_text())
    p1 = json.loads((RESULTS_DIR / "cache_neural_phase1_results.json").read_text())
    p2 = json.loads((RESULTS_DIR / "cache_neural_phase2_results.json").read_text())
    mm = json.loads((RESULTS_DIR / "cache_neural_memmix_results.json").read_text())
    hf_mem = json.loads((RESULTS_DIR / "hashformer_6.7m_memtrace6.json").read_text())
    sb = json.loads((RESULTS_DIR / "subblock_parallelism_6.7M_2L_SubLN.json").read_text())

    ann_p = RESULTS_DIR / "cache_annealed_q24_results.json"
    ann = json.loads(ann_p.read_text()) if ann_p.exists() else {}
    hcn_p = RESULTS_DIR / "cache_hycomp_neural_results.json"
    hcn = json.loads(hcn_p.read_text()) if hcn_p.exists() else {}
    hcp_p = RESULTS_DIR / "cache_hycomp_cpack_neural_results.json"
    hcp = json.loads(hcp_p.read_text()) if hcp_p.exists() else {}

    # Combine raw training stats (for GR-Sub, HuffRes, HuffTop4, CE, train_sec)
    raw_meta = {}
    for src in (p1, p2, mm):
        raw_meta.update(src)

    # Curated Pareto Frontier entries with full silicon metrics (7 nm & 3 nm, D2 & B2 energy!)
    pareto_specs = [
        # (ckpt_key, display_label, entropy_coder, p_lanes, hybrid)
        ("01_1P_Latent32_150K",          "1P-Latent32 (150K, 1-Pass)",       "huff16_top16", 16, True),
        ("N1_Nano4C_2PEvenOdd_Nib",      "Nano4C-2P-EvenOdd (18K Nib, 4c)",  "huff16_top16", 32, True),
        ("N2_Nano4C_2PMSB16_256",        "Nano4C-2P-MSB16 (59K, 4-5c)",      "huff16_top16", 48, True),
        ("R2_Nano4C_2PMSB16_Thresh16B",  "Nano4C-2P-MSB16 (59K ThreshQ24)",  "huff16_top16", 48, True),
        ("M1_64B_Nano4C_2PMSB16_Mem",    "Nano4C-2P-MSB16 (59K MemMix)",     "huff16_top16", 48, True),
        ("N3_Nano4C_4PWordLane_Nib",     "Nano4C-4P-WordLane (18K Nib)",     "huff16_top16", 16, True),
        ("07_4P_WordLane_150K",          "4P-WordLane (149K, 1-Blk 4-Hop)",  "huff16_top16", 16, True),
        ("S3_4PWordLaneLE_50K_3Hop",     "4P-WordLaneLE (59K, 3-Hop)",       "huff16_top16", 16, True),
        ("S4_8PStride8_50K_3Hop",        "8P-Stride8 (59K, 3-Hop)",          "huff16_top16",  8, True),
        ("N5_Nano4C_8PStride8_256",      "Nano4C-8P-Stride8 (76K, 2-Hop)",   "huff16_top16",  8, True),
        ("08_8P_Stride8_150K",           "8P-Stride8 (149K, 1-Blk 4-Hop)",   "huff16_top16",  8, True),
        ("S5_4PWordLaneLE_500K_2Blk",    "4P-WordLaneLE (474K, 2-Blk+LZ)",   "huff16_top16", 16, True),
        ("S5_4PWordLaneLE_500K_2Blk",    "4P-WordLaneLE (474K, tANS-1L)",    "tans_1L",      16, True),
        ("M3_64B_4PWL_500K_2Blk_Mem",    "4P-WordLaneLE (474K MemMix)",      "huff16_top16", 16, True),
        ("S6_8PStride8_500K_2Blk",       "8P-Stride8 (474K, 2-Blk+LZ, H16)", "huff16_top16",  8, True),
        ("S6_8PStride8_500K_2Blk",       "8P-Stride8 (474K, 2-Blk+LZ, tANS)","tans_1L",       8, True),
        ("M4_64B_8PStr8_500K_2Blk_Mem",  "8P-Stride8 (474K MemMix, H16)",    "huff16_top16",  8, True),
        ("M4_64B_8PStr8_500K_2Blk_Mem",  "8P-Stride8 (474K MemMix, tANS)",   "tans_1L",       8, True),
        # 128 B
        ("B1_128B_2PMSB16_Nano256",      "128B Nano4C-2P-MSB16 (76K)",       "huff16_top16", 32, True),
        ("B3_128B_4PWordLaneLE_500K",    "128B 4P-WordLaneLE (461K, H16)",   "huff16_top16", 16, True),
        ("B4_128B_8PStride8_500K",       "128B 8P-Stride8 (461K, H16)",      "huff16_top16", 16, True),
        ("B4_128B_8PStride8_500K",       "128B 8P-Stride8 (461K, tANS-4L)",  "tans_4L",      16, True),
        ("B4_128B_8PStride8_500K",       "128B 8P-Stride8 (461K, tANS-1L)",  "tans_1L",      16, True),
        # 256 B LLC Superline
        ("C1_256B_2PMSB16_Nano256",      "256B Nano4C-2P-MSB16 (76K)",       "huff16_top16", 32, True),
        ("C2_256B_4PWordLaneLE_300K",    "256B 4P-WordLaneLE (264K, H16)",   "huff16_top16", 16, True),
        ("C3_256B_8PStride8_500K",       "256B 8P-Stride8 (522K, H16)",      "huff16_top16", 16, True),
        ("C3_256B_8PStride8_500K",       "256B 8P-Stride8 (522K, tANS-4L)",  "tans_4L",      16, True),
        ("C3_256B_8PStride8_500K",       "256B 8P-Stride8 (522K, tANS-1L)",  "tans_1L",      16, True),
        ("M5_256B_8PStr8_500K_2Blk_Mem", "256B 8P-Stride8 (522K MemMix,H16)","huff16_top16", 16, True),
        ("M5_256B_8PStr8_500K_2Blk_Mem", "256B 8P-Stride8 (522K MemMix,t1L)","tans_1L",      16, True),
    ]

    neural_pareto = []
    for key, label, ent, p_lanes, use_hyb in pareto_specs:
        if key not in hyb:
            continue
        r = hyb[key]
        hw = compute_silicon_metrics(r["arm"], r["params"], r["a4_zero_sparsity_pct"], entropy_coder=ent, p_lanes=p_lanes, hybrid_bdi_bpc=use_hyb)
        entry = {
            "label": label,
            "checkpoint": key,
            "L": r["L"],
            "entropy_coder": ent,
            "ternary_params": r["params"]["ternary_weights"],
            "total_params": r["params"]["total"],
            "a4_zero_sparsity_pct": r["a4_zero_sparsity_pct"],
            "pure_avg29_bpb": r["pure"][ent]["avg29"],
            "pure_avg29_ratio": r["pure"][ent]["avg29_ratio"],
            "pure_q24_cap": r["pure_q24_cap"][ent]["avg29"],
            "pure_memtrace6_bpb": r["pure"][ent]["memtrace6"],
            "hybrid_avg29_bpb": r["hybrid_bdi_bpc"][ent]["avg29"],
            "hybrid_avg29_ratio": r["hybrid_bdi_bpc"][ent]["avg29_ratio"],
            "hybrid_q24_cap": r["hybrid_q24_cap"][ent]["avg29"],
            "hybrid_4x_pct": r["hybrid_4x_pct"][ent]["avg29"],
            "hybrid_2x_pct": r["hybrid_2x_pct"][ent]["avg29"],
            "hybrid_ge2x_pct": round(r["hybrid_4x_pct"][ent]["avg29"] + r["hybrid_2x_pct"][ent]["avg29"], 2),
            "hybrid_memtrace6_bpb": r["hybrid_bdi_bpc"][ent]["memtrace6"],
            "hybrid_memtrace6_q24_cap": r["hybrid_q24_cap"][ent]["memtrace6"],
            "hybrid_mode_pct": r["hybrid_mode_pct"][ent],
            "silicon": hw,
        }
        if key in raw_meta:
            rm = raw_meta[key]
            entry["ce_avg29_bpb"] = rm["ce"]["avg29"]
            entry["gr_sub_avg29_bpb"] = rm["gr_sub"]["avg29"]
        neural_pareto.append(entry)

    final_doc = {
        "meta": {
            "description": "Ultra-Low-Latency Neural Cache-Line (64B/128B/256B) Compression Pareto — 100% Bit-Exact Lossless Round-Trip Verified",
            "hardware_anchors": {
                "asap7_7nm_d2_mixed_macro": "1.76 fJ/MAC @ A5 (~1.35 fJ dense A4, ~0.95 fJ w/ ReLU^2 sparsity), 2.61 um^2/MAC @ A5 (~2.05 um^2 @ A4), 1.02 ns/stage",
                "asap7_7nm_b2_pure_digital": "4.01 fJ/MAC @ A5 (~3.08 fJ dense A4, ~2.15 fJ w/ ReLU^2 sparsity)",
                "3nm_scaling": "0.28x area, 0.48x delay (~0.49 ns/stage @ 2 GHz), 0.45x energy",
            },
            "quantization_levels": "{1x (>50%), 2x (<=50%), 4x (<=25%)} hardware LLC slot quantization (Q24-Cap)",
        },
        "hashformer_6.7m_ar_ceiling": {
            "64":  {"avg29_bpb": 3.894, "avg29_ratio": 2.054, "memtrace6_bpb": hf_mem["64"]["_mean"], "memtrace6_ratio": round(8.0 / hf_mem["64"]["_mean"], 3), "decode_ns_7nm": "~150-300"},
            "128": {"avg29_bpb": 3.543, "avg29_ratio": 2.258, "memtrace6_bpb": hf_mem["128"]["_mean"], "memtrace6_ratio": round(8.0 / hf_mem["128"]["_mean"], 3), "decode_ns_7nm": "~300-600"},
            "256": {"avg29_bpb": sb["256"]["avg29_total_bpb"], "avg29_ratio": round(8.0 / sb["256"]["avg29_total_bpb"], 3), "decode_ns_7nm": "~600-1200"},
        },
        "classical_baselines": cl["sizes"],
        "neural_pareto": neural_pareto,
        "hycomp_neural_showdown": hcn,
        "hycomp_cpack_neural_showdown": hcp,
        "annealed_q24_ablation": ann,
    }

    out_p = RESULTS_DIR / "cache_line_compression_pareto.json"
    out_p.write_text(json.dumps(final_doc, indent=2))
    print(f"Saved master Pareto JSON -> {out_p} ({len(neural_pareto)} neural entries + all classical baselines!)")

    # Print crisp summary table
    print("\n=== MASTER SILICON PARETO SUMMARY (64 B / 128 B / 256 B) ===")
    print(f"{'Model':36s} | {'L':>3s} | {'Tern':>6s} | {'Pure':>5s} | {'Hyb':>5s} | {'Q24':>6s} | {'ge2x':>5s} | {'7nm ns':>6s} | {'3nm cyc':>7s} | {'3nm mm2':>7s} | {'3nm D2/B2 nJ':>12s}")
    for e in neural_pareto:
        hw = e["silicon"]
        print(
            f"{e['label']:36s} | {e['L']:3d} | {e['ternary_params']/1e3:5.1f}K | "
            f"{e['pure_avg29_bpb']:5.2f} | {e['hybrid_avg29_bpb']:5.2f} | {e['hybrid_q24_cap']:5.3f}x | "
            f"{e['hybrid_ge2x_pct']:4.1f}% | {hw['lat_7nm_ns']:6.1f} | {hw['cycles_2ghz_3nm']:5d} c | "
            f"{hw['area_3nm_mm2']:7.3f} | {hw['energy_d2_3nm_nj']:5.2f}/{hw['energy_b2_3nm_nj']:5.2f}"
        )


if __name__ == "__main__":
    main()
