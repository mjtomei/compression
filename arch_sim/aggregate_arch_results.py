#!/usr/bin/env python3
"""Aggregate all 22 per-workload C++ architectural simulation outputs into the two
final headline deliverables:
  1. results/arch_sim_real_traces_compression.json
  2. results/arch_sim_llc_performance.json
And print crisp publication-ready summary tables!"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

CATEGORIES = {
    # Classic Competing-Work Benchmarks (BDI/FPC/BPC/SC2/HyComp equivalents)
    "gapbs_bfs": "classic_graph",
    "gapbs_pr": "classic_graph",
    "gapbs_cc": "classic_graph",
    "npb_cg": "classic_fp",
    "npb_mg": "classic_fp",
    "gcc_compile": "classic_int",
    "zstd_compress": "classic_int",
    # Modern AI / LLM / RAG
    "llm_bf16_infer": "modern_ai",
    "llm_fp32_infer": "modern_ai",
    "llm_q4km_llamacpp": "modern_ai",
    "vector_hnsw_rag": "modern_ai",
    # Modern DB / Analytics / Cloud RPC / Managed Runtime
    "sqlite_olap": "modern_db_cloud",
    "columnar_duckdb": "modern_db_cloud",
    "json_kv_parse": "modern_db_cloud",
    "rpc_protobuf_lpm": "modern_db_cloud",
    "runtime_py_gc_heap": "modern_db_cloud",
    # Modern Media / Video / Audio / 3D Graphics / Genomics
    "media_img_proc": "modern_media_bio",
    "video_x264_yuv": "modern_media_bio",
    "audio_whisper_cpp": "modern_media_bio",
    "graphics_bvh_raytrace": "modern_media_bio",
    "genomics_minimap2": "modern_media_bio",
    # Adversarial High-Entropy Stress Test
    "crypto_aes_sha256": "adversarial_crypto",
}


def gmean(vals: list[float]) -> float:
    clean = [v for v in vals if v > 0]
    if not clean:
        return 0.0
    return math.exp(sum(math.log(v) for v in clean) / len(clean))


def amean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim_dir", default="/home/matt/arch_sim/sim_out")
    ap.add_argument("--out_comp", default="/home/matt/arch_sim/export/arch_sim_real_traces_compression.json")
    ap.add_argument("--out_perf", default="/home/matt/arch_sim/export/arch_sim_llc_performance.json")
    args = ap.parse_args()

    sim_dir = Path(args.sim_dir)
    files = sorted(sim_dir.glob("*.json"))
    all_wls = {}
    for f in files:
        d = json.loads(f.read_text())
        all_wls[d["workload"]] = d

    wl_names = sorted(all_wls.keys())
    non_crypto = [w for w in wl_names if w != "crypto_aes_sha256"]
    print(f"Loaded {len(wl_names)} simulated real workloads ({len(non_crypto)} regular + crypto stress test)")

    # 1. Build arch_sim_real_traces_compression.json
    # Deduplicate per (workload, L, codec) from the 8MB Q24_Cap tag_mult=2 (or 4) entries
    comp_per_wl = defaultdict(lambda: defaultdict(dict))
    codecs_by_L = defaultdict(set)
    for w, d in all_wls.items():
        for r in d["results"]:
            if r["arch"] != "Q24_Cap" or r["llc_mb"] != 8:
                continue
            L = r["L"]
            c = r["codec"]
            if c not in comp_per_wl[str(L)][w]:
                comp_per_wl[str(L)][w][c] = {
                    "mean_bpb": r["mean_bpb"],
                    "comp_ratio": r["comp_ratio"],
                    "q24_ratio": r["q24_ratio"],
                    "q248_ratio": r.get("q248_ratio", r["q24_ratio"]),
                    "sec8_ratio": r["sec8_ratio"],
                    "q24_bucket_pct": r["q24_bucket_pct"],
                    "q248_bucket_pct": r.get("q248_bucket_pct", {}),
                    "mode_pct": r["mode_pct"],
                }
                codecs_by_L[L].add(c)

    comp_summary = {}
    for L in (64, 128, 256):
        sL = str(L)
        comp_summary[sL] = {}
        for c in sorted(codecs_by_L[L]):
            def _agg(wlist):
                rows = [comp_per_wl[sL][w][c] for w in wlist if c in comp_per_wl[sL].get(w, {})]
                if not rows:
                    return None
                mbpb = amean([x["mean_bpb"] for x in rows])
                return {
                    "n_workloads": len(rows),
                    "mean_bpb": round(mbpb, 4),
                    "ratio_from_mean_bpb": round(8.0 / max(mbpb, 0.01), 4),
                    "gmean_comp_ratio": round(gmean([x["comp_ratio"] for x in rows]), 4),
                    "gmean_q24_ratio": round(gmean([x["q24_ratio"] for x in rows]), 4),
                    "gmean_q248_ratio": round(gmean([x["q248_ratio"] for x in rows]), 4),
                    "gmean_sec8_ratio": round(gmean([x["sec8_ratio"] for x in rows]), 4),
                    "mean_q24_x1_pct": round(amean([x["q24_bucket_pct"]["x1"] for x in rows]), 1),
                    "mean_q24_x2_pct": round(amean([x["q24_bucket_pct"]["x2"] for x in rows]), 1),
                    "mean_q24_x4_pct": round(amean([x["q24_bucket_pct"]["x4"] for x in rows]), 1),
                }
            cat_agg = {}
            for cat in sorted(set(CATEGORIES.values())):
                cw = [w for w in wl_names if CATEGORIES.get(w) == cat]
                cat_agg[cat] = _agg(cw)
            comp_summary[sL][c] = {
                "avg_21_non_crypto": _agg(non_crypto),
                "avg_22_all": _agg(wl_names),
                "by_category": cat_agg,
            }

    comp_out = {
        "workloads": wl_names,
        "categories": CATEGORIES,
        "summary_by_L": comp_summary,
        "per_workload": comp_per_wl,
    }
    Path(args.out_comp).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_comp).write_text(json.dumps(comp_out, indent=2))

    # 2. Build arch_sim_llc_performance.json
    # Index baseline Uncompressed (L=64, same llc_mb) AND iso-L Uncompressed for exact speedup / MPKI reduction!
    base64 = {}
    base_isoL = {}
    for w, d in all_wls.items():
        for r in d["results"]:
            if r["codec"] == "Uncompressed" and r["arch"] == "Q24_Cap":
                base_isoL[(w, r["L"], r["llc_mb"])] = r
                if r["L"] == 64:
                    base64[(w, r["llc_mb"])] = r

    # Group all configs by (arch, L, llc_mb, tag_mult, codec)
    cfg_rows = defaultdict(list)
    per_wl_perf = defaultdict(list)
    for w, d in all_wls.items():
        for r in d["results"]:
            b64 = base64.get((w, r["llc_mb"]))
            biso = base_isoL.get((w, r["L"], r["llc_mb"]))
            if not b64 or not biso:
                continue
            rec = dict(r)
            rec["workload"] = w
            rec["category"] = CATEGORIES.get(w, "other")
            rec["ipc_speedup_ddr5_vs_64B_pct"] = round(100.0 * (b64["cpi_ddr5"] / max(r["cpi_ddr5"], 1e-6) - 1.0), 3)
            rec["ipc_speedup_cxl_vs_64B_pct"]  = round(100.0 * (b64["cpi_cxl"]  / max(r["cpi_cxl"],  1e-6) - 1.0), 3)
            rec["ipc_speedup_ddr5_vs_isoL_pct"] = round(100.0 * (biso["cpi_ddr5"] / max(r["cpi_ddr5"], 1e-6) - 1.0), 3)
            rec["ipc_speedup_cxl_vs_isoL_pct"]  = round(100.0 * (biso["cpi_cxl"]  / max(r["cpi_cxl"],  1e-6) - 1.0), 3)
            rec["mpki_red_vs_64B_pct"] = round(100.0 * (1.0 - r["llc_mpki"] / max(b64["llc_mpki"], 1e-9)), 2) if b64["llc_mpki"] > 1e-6 else 0.0
            rec["mpki_red_vs_isoL_pct"] = round(100.0 * (1.0 - r["llc_mpki"] / max(biso["llc_mpki"], 1e-9)), 2) if biso["llc_mpki"] > 1e-6 else 0.0
            rec["bw_uncomp_red_vs_64B_pct"] = round(100.0 * (1.0 - r["dram_uncomp_b_per_ki"] / max(b64["dram_uncomp_b_per_ki"], 1e-9)), 2) if b64["dram_uncomp_b_per_ki"] > 1e-6 else 0.0
            rec["bw_comp_red_vs_64B_pct"]   = round(100.0 * (1.0 - r["dram_comp_b_per_ki"] / max(b64["dram_uncomp_b_per_ki"], 1e-9)), 2) if b64["dram_uncomp_b_per_ki"] > 1e-6 else 0.0
            rec["energy_ddr5_d2_red_vs_64B_pct"] = round(100.0 * (1.0 - r["energy_ddr5_d2_nj_ki"] / max(b64["energy_ddr5_d2_nj_ki"], 1e-9)), 2)
            rec["energy_ddr5_b2_red_vs_64B_pct"] = round(100.0 * (1.0 - r["energy_ddr5_b2_nj_ki"] / max(b64["energy_ddr5_b2_nj_ki"], 1e-9)), 2)
            rec["energy_cxl_d2_red_vs_64B_pct"]  = round(100.0 * (1.0 - r["energy_cxl_d2_nj_ki"]  / max(b64["energy_cxl_d2_nj_ki"],  1e-9)), 2)
            rec["energy_cxl_comp_d2_red_vs_64B_pct"] = round(100.0 * (1.0 - r["energy_cxl_comp_d2_nj_ki"] / max(b64["energy_cxl_d2_nj_ki"], 1e-9)), 2)
            rec["energy_cxl_comp_b2_red_vs_64B_pct"] = round(100.0 * (1.0 - r["energy_cxl_comp_b2_nj_ki"] / max(b64["energy_cxl_b2_nj_ki"], 1e-9)), 2)

            key = (r["arch"], r["L"], r["llc_mb"], r["tag_mult"], r["codec"])
            cfg_rows[key].append(rec)
            if r["llc_mb"] == 8 and r["arch"] == "Q24_Cap" and ((r["L"] == 64 and r["tag_mult"] in (1, 2)) or (r["L"] > 64 and r["tag_mult"] in (1, 4))):
                per_wl_perf[w].append(rec)

    perf_summary = []
    for (arch, L, mb, tm, codec), rows in sorted(cfg_rows.items()):
        r21 = [x for x in rows if x["workload"] != "crypto_aes_sha256"]
        # Also compute memory-intensive subset (where 8MB Uncompressed 64B LLC MPKI >= 2.0!)
        mem_heavy = [x for x in r21 if base64[(x["workload"], mb)]["llc_mpki"] >= 2.0]
        def _pack(sub):
            if not sub:
                return None
            return {
                "n": len(sub),
                "mean_bpb": round(amean([x["mean_bpb"] for x in sub]), 4),
                "gmean_q24_ratio": round(gmean([x["q24_ratio"] for x in sub]), 4),
                "gmean_eff_cap_x": round(gmean([x["eff_capacity_x"] for x in sub]), 4),
                "mean_llc_mpki": round(amean([x["llc_mpki"] for x in sub]), 3),
                "mean_mpki_red_vs_64B_pct": round(amean([x["mpki_red_vs_64B_pct"] for x in sub]), 2),
                "mean_mpki_red_vs_isoL_pct": round(amean([x["mpki_red_vs_isoL_pct"] for x in sub]), 2),
                "mean_hit_decode_cyc": round(amean([x["avg_hit_decode_cyc"] for x in sub]), 2),
                "mean_bw_uncomp_red_vs_64B_pct": round(amean([x["bw_uncomp_red_vs_64B_pct"] for x in sub]), 2),
                "mean_bw_comp_red_vs_64B_pct": round(amean([x["bw_comp_red_vs_64B_pct"] for x in sub]), 2),
                "gmean_ipc_ddr5_vs_64B_pct": round(100.0 * (gmean([1.0 + x["ipc_speedup_ddr5_vs_64B_pct"]/100.0 for x in sub]) - 1.0), 2),
                "gmean_ipc_cxl_vs_64B_pct":  round(100.0 * (gmean([1.0 + x["ipc_speedup_cxl_vs_64B_pct"]/100.0  for x in sub]) - 1.0), 2),
                "gmean_ipc_ddr5_vs_isoL_pct": round(100.0 * (gmean([1.0 + x["ipc_speedup_ddr5_vs_isoL_pct"]/100.0 for x in sub]) - 1.0), 2),
                "gmean_ipc_cxl_vs_isoL_pct":  round(100.0 * (gmean([1.0 + x["ipc_speedup_cxl_vs_isoL_pct"]/100.0  for x in sub]) - 1.0), 2),
                "mean_energy_ddr5_d2_red_pct": round(amean([x["energy_ddr5_d2_red_vs_64B_pct"] for x in sub]), 2),
                "mean_energy_ddr5_b2_red_pct": round(amean([x["energy_ddr5_b2_red_vs_64B_pct"] for x in sub]), 2),
                "mean_energy_cxl_d2_red_pct":  round(amean([x["energy_cxl_d2_red_vs_64B_pct"]  for x in sub]), 2),
                "mean_energy_cxl_comp_d2_red_pct": round(amean([x["energy_cxl_comp_d2_red_vs_64B_pct"] for x in sub]), 2),
                "mean_energy_cxl_comp_b2_red_pct": round(amean([x["energy_cxl_comp_b2_red_vs_64B_pct"] for x in sub]), 2),
            }
        perf_summary.append({
            "arch": arch, "L": L, "llc_mb": mb, "tag_mult": tm, "codec": codec,
            "avg_21_non_crypto": _pack(r21),
            "avg_mem_heavy": _pack(mem_heavy),
            "avg_22_all": _pack(rows),
        })

    perf_out = {
        "workloads": wl_names,
        "categories": CATEGORIES,
        "summary": perf_summary,
        "per_workload_8MB_Q24": per_wl_perf,
    }
    Path(args.out_perf).write_text(json.dumps(perf_out, indent=2))
    print(f"SAVED -> {args.out_comp} & {args.out_perf}")

    # Print crisp headline console table (8 MB Q24-Cap + Tier3 Adaptive!)
    for L in (64, 128, 256):
        tm_show = 2 if L == 64 else 4
        print(f"\n=== 8 MB LLC | Q24-Cap ({{1x,2x,4x}}) + Tier3 Adaptive | L = {L} B | tag_mult = {tm_show}x (21 real workloads) ===")
        print(f"{'Arch/Codec':38s} | {'bpb':>5s} | {'Q24x':>5s} | {'EffC':>5s} | {'MPKI':>6s} | {'dMPKI':>6s} | {'DecC':>4s} | {'IPC-DDR5':>8s} | {'IPC-CXL':>8s} | {'E-CXL(D2)':>9s}")
        print("-" * 124)
        rows = [s for s in perf_summary if s["arch"] in ("Q24_Cap", "Tier3_Adaptive_Q24") and s["L"] == L and s["llc_mb"] == 8 and (s["tag_mult"] == tm_show or s["codec"] == "Uncompressed")]
        rows.sort(key=lambda x: -x["avg_21_non_crypto"]["gmean_ipc_cxl_vs_64B_pct"])
        for s in rows:
            a = s["avg_21_non_crypto"]
            lbl = s["codec"] if s["arch"] == "Q24_Cap" else f"[T3] {s['codec']}"
            print(f"{lbl:38s} | {a['mean_bpb']:5.3f} | {a['gmean_q24_ratio']:4.2f}x | {a['gmean_eff_cap_x']:4.2f}x | "
                  f"{a['mean_llc_mpki']:6.2f} | {a['mean_mpki_red_vs_64B_pct']:+5.1f}% | {a['mean_hit_decode_cyc']:4.1f} | "
                  f"{a['gmean_ipc_ddr5_vs_64B_pct']:+7.2f}% | {a['gmean_ipc_cxl_vs_64B_pct']:+7.2f}% | {a['mean_energy_cxl_comp_d2_red_pct']:+8.1f}%")


if __name__ == "__main__":
    main()
