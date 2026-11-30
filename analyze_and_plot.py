#!/usr/bin/env python3
"""Analyze offline compression & filesystem block-size sweep results and generate plots."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("/home/matt/compression/results")


def load_json(name):
    p = RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def compute_amortization_table(baselines, llm_results):
    """Compute two-part codelengths (FP8 = 1 byte/param, matching Ryan Greene)
    and break-even corpus sizes vs zstd-19.
    """
    print("\n================ OFFLINE COMPRESSION (BITSTREAM-ONLY BPB) ================")
    runs = llm_results["runs"]
    run_keys = list(runs.keys())
    short_names = [k.split("|")[0].replace("Qwen/", "") for k in run_keys]

    header = f"{'Dataset':<22} {'Size(KB)':>8} {'gzip-9':>8} {'zstd-19':>8} {'xz-9':>8}"
    for sn in short_names:
        header += f" {sn:>12}"
    print(header)
    print("-" * len(header))

    for ds, meta in baselines.items():
        row = f"{ds:<22} {meta['raw_bytes']/1024:>8.1f} {meta['gzip_9_bpb']:>8.4f} {meta['zstd_19_bpb']:>8.4f} {meta['xz_9_bpb']:>8.4f}"
        for rk in run_keys:
            r = runs[rk]["datasets"].get(ds)
            row += f" {r['ac_bpb']:>12.4f}" if r else f" {'-':>12}"
        print(row)

    print("\n================ TWO-PART BREAK-EVEN CORPUS SIZE VS ZSTD-19 (FP8 WEIGHTS) ================")
    print("(Break-even bytes N* = 8 * weight_bytes / (zstd_bpb - llm_bpb); FP8 = 1 byte/param)")
    header2 = f"{'Dataset':<22}"
    for sn in short_names:
        header2 += f" {sn:>14}"
    print(header2)
    print("-" * len(header2))
    for ds, meta in baselines.items():
        row = f"{ds:<22}"
        for rk in run_keys:
            r = runs[rk]["datasets"].get(ds)
            n_params = runs[rk]["n_params"]
            if not r:
                row += f" {'-':>14}"
                continue
            delta = meta["zstd_19_bpb"] - r["ac_bpb"]
            if delta <= 0:
                row += f" {'never (zstd)':>14}"
            else:
                breakeven_gb = (8.0 * n_params) / delta / 1e9
                row += f" {breakeven_gb:>11.2f} GB"
        print(row)


def plot_amortization(baselines, llm_results):
    """Replicate Ryan Greene's two-part amortization plot for session transcripts vs news."""
    runs = llm_results["runs"]
    # Pick Qwen3-0.6B-Base, Qwen3-1.7B-Base, Qwen3-8B-Base if present
    target_models = ["Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-8B-Base"]
    selected = []
    for tm in target_models:
        for rk, rv in runs.items():
            if rv["model_id"] == tm:
                selected.append((tm.replace("Qwen/", ""), rv))
                break
    if not selected:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    sizes_gb = np.logspace(-3, 2.5, 400)  # 1 MB to 316 GB
    sizes_bytes = sizes_gb * 1e9

    for ax, ds, title in [
        (axes[0], "claude_transcript", "Claude Extracted Transcript"),
        (axes[1], "agy_transcript", "Antigravity Extracted Transcript"),
    ]:
        if ds not in baselines:
            continue
        zstd_bpb = baselines[ds]["zstd_19_bpb"]
        gzip_bpb = baselines[ds]["gzip_9_bpb"]
        ax.axhline(gzip_bpb, color="#888888", ls=":", lw=1.5, label=f"gzip -9 ({gzip_bpb:.2f} bpb)")
        ax.axhline(zstd_bpb, color="#333333", ls="--", lw=2.0, label=f"zstd -19 ({zstd_bpb:.2f} bpb)")

        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        for (name, rv), col in zip(selected, colors):
            if ds not in rv["datasets"]:
                continue
            bpb0 = rv["datasets"][ds]["ac_bpb"]
            weight_bits = 8.0 * rv["n_params"]  # FP8 = 1 byte/param
            two_part_bpb = bpb0 + weight_bits / sizes_bytes
            ax.plot(sizes_gb, two_part_bpb, color=col, lw=2.2, label=f"{name} ({bpb0:.2f} bpb floor)")
            delta = zstd_bpb - bpb0
            if delta > 0:
                be_gb = weight_bits / delta / 1e9
                ax.axvline(be_gb, color=col, ls="-.", alpha=0.45, lw=1.2)
                ax.scatter([be_gb], [zstd_bpb], color=col, zorder=5, s=40)

        # Mark Matt's actual local session archive (~21 GB)
        ax.axvline(21.2, color="#d62728", ls="-", alpha=0.5, lw=1.5, label="Your local archive (~21 GB)")
        ax.set_xscale("log")
        ax.set_ylim(0.4, 4.0)
        ax.set_xlabel("Corpus Size (GB, log scale)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper right")

    axes[0].set_ylabel("Two-Part Codelength (bits per byte, FP8 weights)")
    fig.suptitle("Offline Two-Part Compression Amortization on Session Transcripts", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png = RESULTS_DIR / "amortization_curves.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


def plot_block_sweep(block_data):
    """Plot per-block compression efficiency across filesystem block sizes (1 KB -> full file)."""
    classical = block_data["classical"]
    llm = block_data["llm"]
    ds_names = list(classical.keys())
    n = len(ds_names)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.6), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, ds in zip(axes, ds_names):
        c_blocks = classical[ds]["blocks"]
        labels = [k for k in c_blocks.keys() if k != "full"]
        xs = [c_blocks[k]["block_size"] / 1024.0 for k in labels]

        gz = [c_blocks[k]["gzip_9_bpb"] for k in labels]
        zst = [c_blocks[k]["zstd_19_bpb"] for k in labels]
        ax.plot(xs, gz, "o:", color="#7f7f7f", lw=1.6, ms=5, label="gzip -9 (per-block)")
        ax.plot(xs, zst, "s--", color="#222222", lw=2.0, ms=5, label="zstd -19 (per-block)")

        if "zstd_19_dict_bpb" in c_blocks[labels[0]]:
            zd = [c_blocks[k]["zstd_19_dict_bpb"] for k in labels]
            ax.plot(xs, zd, "^--", color="#9467bd", lw=2.0, ms=5, label="zstd -19 + trained dict")

        # Full-file zstd reference line
        if "full" in c_blocks:
            ax.axhline(c_blocks["full"]["zstd_19_bpb"], color="#222222", ls=":", alpha=0.45, lw=1.2,
                       label=f"zstd -19 full-file ({c_blocks['full']['zstd_19_bpb']:.2f})")

        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        for idx, (m_id, m_res) in enumerate(llm.items()):
            ds_m = m_res["datasets"].get(ds, {})
            m_xs, m_ys = [], []
            for k, x in zip(labels, xs):
                if k in ds_m:
                    m_xs.append(x)
                    m_ys.append(ds_m[k]["ac_bpb"])
            if m_xs:
                ax.plot(m_xs, m_ys, "D-", color=colors[idx % len(colors)], lw=2.4, ms=6,
                        label=m_id.replace("Qwen/", ""))

        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{int(x)}K" for x in xs], fontsize=8.5)
        ax.set_xlabel("Independent Block Size")
        ax.set_title(ds)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper right")

    axes[0].set_ylabel("Compressed Size (bits per byte, incl. per-block headers)")
    fig.suptitle("Transparent Filesystem Block-Size Sweep: Independent Per-Block Compression", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png = RESULTS_DIR / "block_size_sweep.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


def main():
    baselines = load_json("datasets_and_baselines.json")
    llm_results = load_json("llm_results.json")
    block_data = load_json("block_benchmark.json")

    if baselines and llm_results:
        compute_amortization_table(baselines, llm_results)
        plot_amortization(baselines, llm_results)

    if block_data:
        print("\n================ SMALL-BLOCK FILESYSTEM SWEEP (BPB) ================")
        for ds, c_info in block_data["classical"].items():
            print(f"\n--- {ds} ({c_info['raw_bytes']/1024:.1f} KB evaluated) ---")
            llm_models = list(block_data["llm"].keys())
            hdr = f"{'Block':<8} {'gzip-9':>8} {'zstd-19':>8} {'zstd+D':>8}"
            for m in llm_models:
                hdr += f" {m.replace('Qwen/',''):>14}"
            print(hdr)
            for lbl, e in c_info["blocks"].items():
                zd = f"{e['zstd_19_dict_bpb']:.4f}" if "zstd_19_dict_bpb" in e else "     -"
                row = f"{lbl:<8} {e['gzip_9_bpb']:>8.4f} {e['zstd_19_bpb']:>8.4f} {zd:>8}"
                for m in llm_models:
                    me = block_data["llm"][m]["datasets"].get(ds, {}).get(lbl)
                    row += f" {me['ac_bpb']:>14.4f}" if me else f" {'-':>14}"
                print(row)
        plot_block_sweep(block_data)


if __name__ == "__main__":
    main()
