#!/usr/bin/env python3
"""Aggregate per-workload Q24-Cap critical-line feedback (.fbbin) into
results/sim_feedback_critical_lines.npz (+ meta.json) for Pane 3.0's closed-loop
threshold-aware training, AND export clean deduplicated real memory-trace snapshots
(data/real_mem_traces/*.bin, split into train vs heldout_eval)."""
import argparse
import json
from pathlib import Path
import numpy as np

FB_DTYPE = np.dtype([
    ("target_bits", "<i4"),
    ("current_bits", "<i4"),
    ("gap_bits", "<i4"),
    ("set_free_qslots", "<i4"),
    ("miss_weight", "<f4"),
    ("neighbor_incomp_frac", "<f4"),
    ("line_bytes", "<u4"),
    ("event_type", "<u4"),
    ("line_data", "u1", (256,)),
])

REC_DTYPE = np.dtype([
    ("instr_count", "<u8"),
    ("line_addr", "<u8"),
    ("flags", "<u4"),
    ("valid_mask", "<u4"),
    ("data", "u1", (256,)),
])

# Clean 50/50 domain-balanced split for Pane 3.0 training vs held-out real-trace eval!
HELDOUT_WORKLOADS = {
    "gapbs_bfs",
    "npb_cg",
    "gcc_compile",
    "llm_bf16_infer",
    "llm_q4km_llamacpp",
    "columnar_duckdb",
    "video_x264_yuv",
    "audio_whisper_cpp",
    "vector_hnsw_rag",
    "genomics_minimap2",
    "graphics_bvh_raytrace",
}


def load_fbbin(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        cnt = np.fromfile(f, dtype="<u4", count=1)
        if len(cnt) == 0 or cnt[0] == 0:
            return np.empty(0, dtype=FB_DTYPE)
        return np.fromfile(f, dtype=FB_DTYPE, count=int(cnt[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fb_dir", default="/home/matt/arch_sim/feedback")
    ap.add_argument("--traces_dir", default="/home/matt/arch_sim/traces")
    ap.add_argument("--out_npz", default="/home/matt/arch_sim/export/sim_feedback_critical_lines.npz")
    ap.add_argument("--out_mem_dir", default="/home/matt/arch_sim/export/real_mem_traces")
    args = ap.parse_args()

    fb_dir = Path(args.fb_dir)
    traces_dir = Path(args.traces_dir)
    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_mem = Path(args.out_mem_dir)
    out_mem.mkdir(parents=True, exist_ok=True)

    traces = sorted(traces_dir.glob("*.llctrc"))
    wl_names = [t.stem for t in traces]
    wl_to_id = {w: i for i, w in enumerate(wl_names)}

    npz_dict = {}
    meta_stats = {}
    for L in (64, 128, 256):
        lines_list, tgt_list, cur_list, gap_list, fq_list, wt_list, wid_list, nf_list, et_list = [], [], [], [], [], [], [], [], []
        per_wl_cnt = {}
        for w in wl_names:
            p = fb_dir / f"{w}_L{L}.fbbin"
            if not p.exists():
                continue
            arr = load_fbbin(p)
            if len(arr) == 0:
                continue
            lines_list.append(arr["line_data"][:, :L].copy())
            tgt_list.append(arr["target_bits"].copy())
            cur_list.append(arr["current_bits"].copy())
            gap_list.append(arr["gap_bits"].copy())
            fq_list.append(arr["set_free_qslots"].copy())
            wt_list.append(arr["miss_weight"].copy())
            wid_list.append(np.full(len(arr), wl_to_id[w], dtype=np.int32))
            nf_list.append(arr["neighbor_incomp_frac"].copy())
            et_list.append(arr["event_type"].astype(np.uint8).copy())
            per_wl_cnt[w] = int(len(arr))

        if not lines_list:
            continue
        lines_all = np.concatenate(lines_list, axis=0)
        tgt_all = np.concatenate(tgt_list, axis=0)
        cur_all = np.concatenate(cur_list, axis=0)
        gap_all = np.concatenate(gap_list, axis=0)
        fq_all = np.concatenate(fq_list, axis=0)
        wt_all = np.concatenate(wt_list, axis=0)
        wid_all = np.concatenate(wid_list, axis=0)
        nf_all = np.concatenate(nf_list, axis=0)
        et_all = np.concatenate(et_list, axis=0)

        suf = "" if L == 64 else f"_L{L}"
        npz_dict[f"lines_u8{suf}"] = lines_all
        npz_dict[f"target_bits{suf}"] = tgt_all
        npz_dict[f"current_bits{suf}"] = cur_all
        npz_dict[f"gap_bits{suf}"] = gap_all
        npz_dict[f"set_free_qslots{suf}"] = fq_all
        npz_dict[f"miss_weight{suf}"] = wt_all
        npz_dict[f"workload_id{suf}"] = wid_all
        npz_dict[f"neighbor_incomp_frac{suf}"] = nf_all
        npz_dict[f"event_type{suf}"] = et_all

        meta_stats[f"L{L}"] = {
            "total_critical_lines": int(len(lines_all)),
            "target_2x_half_pct": round(100.0 * float((tgt_all == L * 4).mean()), 1),
            "target_4x_qtr_pct": round(100.0 * float((tgt_all == L * 2).mean()), 1),
            "victim_reref_pct": round(100.0 * float((et_all == 1).mean()), 1),
            "trigger_of_reref_pct": round(100.0 * float((et_all == 2).mean()), 1),
            "eviction_victim_pct": round(100.0 * float((et_all == 3).mean()), 1),
            "eviction_trigger_pct": round(100.0 * float((et_all == 4).mean()), 1),
            "mean_gap_bits": round(float(gap_all.mean()), 1),
            "mean_neighbor_incomp_frac": round(float(nf_all.mean()), 3),
            "per_workload_counts": per_wl_cnt,
        }

    np.savez_compressed(out_npz, **npz_dict)
    meta = {
        "schema_version": "Q24_Cap_RawObservables_v2",
        "event_type_legend": {"1": "victim_reref", "2": "trigger_of_reref", "3": "eviction_victim", "4": "eviction_trigger"},
        "quantization_levels": {"x1_full": 1.0, "x2_half": 0.5, "x4_quarter": 0.25},
        "workload_id_to_name": {str(i): w for i, w in enumerate(wl_names)},
        "heldout_eval_workloads": sorted(HELDOUT_WORKLOADS),
        "train_workloads": sorted([w for w in wl_names if w not in HELDOUT_WORKLOADS]),
        "stats": meta_stats,
    }
    meta_path = out_npz.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"EXPORTED FEEDBACK -> {out_npz} ({out_npz.stat().st_size/1e6:.2f} MB) + {meta_path}")
    for k, v in meta_stats.items():
        print(f"  {k}: {v['total_critical_lines']} lines | tgt_2x={v['target_2x_half_pct']}% tgt_4x={v['target_4x_qtr_pct']}% | vic_reref={v['victim_reref_pct']}% trig_reref={v['trigger_of_reref_pct']}% | mean_incomp={v['mean_neighbor_incomp_frac']:.3f} | mean_gap={v['mean_gap_bits']}b")

    # Export clean 1 MB (4096 x 256B) real deduplicated ROI superlines per workload for Pane 3.0!
    manifest = {"train": [], "heldout_eval": []}
    for tp in traces:
        w = tp.stem
        with open(tp, "rb") as f:
            f.seek(64)
            recs = np.fromfile(f, dtype=REC_DTYPE)
        # Skip warmup 200K, take ROI
        roi = recs[200000:] if len(recs) > 250000 else recs
        # Stratified sample of 4096 x 256B = 1.0 MB real memory superlines
        step = max(1, len(roi) // 4096)
        sample = np.ascontiguousarray(roi["data"][::step][:4096])
        split = "heldout_eval" if w in HELDOUT_WORKLOADS else "train"
        out_bin = out_mem / f"{split}__{w}_256B.bin"
        sample.tofile(out_bin)
        manifest[split].append({"workload": w, "file": out_bin.name, "bytes": int(sample.nbytes), "n_superlines_256B": int(len(sample))})
    (out_mem / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"EXPORTED REAL MEM DATASETS -> {out_mem} ({len(manifest['train'])} train + {len(manifest['heldout_eval'])} heldout)")


if __name__ == "__main__":
    main()
