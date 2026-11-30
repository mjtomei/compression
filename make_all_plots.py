#!/usr/bin/env python3
"""Generate all final summary tables and publication-quality plots from measured results."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("/home/matt/compression/results")
ART_DIR = Path("/home/matt/.gemini/antigravity-cli/brain/d5daa29e-4849-4656-97d4-5612e1b1e6fc")
ART_DIR.mkdir(parents=True, exist_ok=True)


def load(name):
    return json.loads((RESULTS_DIR / name).read_text())


def plot_1_amortization(baselines, llm_res, llama_res, inkling_res):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    sizes_gb = np.logspace(-3, 2.5, 500)
    sizes_bytes = sizes_gb * 1e9

    # Models with approximate weight footprint in bytes (FP8/Q8/NVFP4 storage cost)
    # Qwen3-0.6B-Base: 0.596B params -> 0.596 GB in FP8
    # Qwen3.5-0.8B-Base: ~0.78B params -> 0.78 GB in FP8
    # Qwen3.5-9B-Base: ~9.0B params -> 9.53 GB in Q8_0
    # Inkling-2-Mini NVFP4: 19.5 GB checkpoint
    q3_06 = llm_res["runs"]["Qwen/Qwen3-0.6B-Base|ctx=2048|stride=2048|bf16"]["datasets"]
    q35_08 = llama_res["Qwen3.5-0.8B-Base-BF16"]["datasets"]
    q35_9b = llama_res["Qwen3.5-9B-Base-Q8_0"]["datasets"]
    ink = inkling_res["datasets"]

    panels = [
        (axes[0], "claude_transcript", "Claude Extracted Transcript (ctx=2K)", baselines["claude_transcript"]["zstd_19_bpb"], baselines["claude_transcript"]["gzip_9_bpb"]),
        (axes[1], "source_code", "Local Source Code (ctx=2K)", load("extra_datasets_baselines.json")["source_code"]["full"]["zstd_19_bpb"], load("extra_datasets_baselines.json")["source_code"]["full"]["gzip_9_bpb"]),
    ]
    sc_q3 = load("source_code_qwen3_0.6b.json")

    for ax, ds, title, zstd_bpb, gzip_bpb in panels:
        ax.axhline(gzip_bpb, color="#999999", ls=":", lw=1.5, label=f"gzip -9 ({gzip_bpb:.2f} bpb)")
        ax.axhline(zstd_bpb, color="#222222", ls="--", lw=2.0, label=f"zstd -19 full-file ({zstd_bpb:.2f} bpb)")

        entries = [
            ("Qwen3-0.6B-Base (FP8 0.6 GB)", 0.596e9, q3_06[ds]["ac_bpb"] if ds in q3_06 else sc_q3["ctx2048"]["ac_bpb"], "#1f77b4"),
            ("Qwen3.5-0.8B-Base (FP8 0.8 GB)", 0.78e9, q35_08[ds]["bpb"], "#ff7f0e"),
            ("Qwen3.5-9B-Base (Q8 9.5 GB)", 9.53e9, q35_9b[ds]["bpb"], "#2ca02c"),
            ("Inkling-2-Mini (NVFP4 19.5 GB)", 19.5e9, ink[ds]["6KB_ctx2k"]["est_ac_bpb"], "#d62728"),
        ]
        for label, w_bytes, bpb0, col in entries:
            two_part = bpb0 + (8.0 * w_bytes) / sizes_bytes
            ax.plot(sizes_gb, two_part, color=col, lw=2.2, label=f"{label} → {bpb0:.2f}")
            delta = zstd_bpb - bpb0
            if delta > 0:
                be_gb = (8.0 * w_bytes) / delta / 1e9
                ax.scatter([be_gb], [zstd_bpb], color=col, zorder=6, s=42)

        ax.axvline(21.2, color="#6a3d9a", ls="-.", alpha=0.65, lw=1.6, label="Your local session archive (~21.2 GB)")
        ax.set_xscale("log")
        ax.set_ylim(0.3, 4.0)
        ax.set_xlabel("Corpus Size (GB, log scale)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.8, loc="upper right")

    axes[0].set_ylabel("Two-Part Codelength (bits per byte)")
    fig.suptitle("Offline Two-Part Compression Amortization (Following Ryan Greene, 2026)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = RESULTS_DIR / "amortization_curves.png"
    fig.savefig(out, dpi=150)
    shutil.copyfile(out, ART_DIR / out.name)
    plt.close(fig)


def plot_2_block_sweep(block_data, full_win_data, inkling_res):
    ds_list = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "magnifica_humanitas"]
    titles = ["Claude Raw JSONL", "Claude Transcript", "Antigravity Raw JSONL", "Magnifica humanitas"]
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.7), sharey=True)

    c128 = full_win_data.get("classical_128kb", {})
    fw_q3 = full_win_data["full_blocks"]["Qwen/Qwen3-0.6B-Base"]

    for ax, ds, title in zip(axes, ds_list, titles):
        cb = block_data["classical"][ds]["blocks"]
        q3b = block_data["llm"]["Qwen/Qwen3-0.6B-Base"]["datasets"][ds]

        # Build classical curves (1, 2, 4, 8, 16, 32, 64, and 128 KB if available)
        c_keys = ["1KB", "2KB", "4KB", "8KB", "16KB", "32KB", "64KB"]
        c_xs = [cb[k]["block_size"] / 1024.0 for k in c_keys]
        gz = [cb[k]["gzip_9_bpb"] for k in c_keys]
        zs = [cb[k]["zstd_19_bpb"] for k in c_keys]
        has_d = "zstd_19_dict_bpb" in cb["1KB"]
        zd = [cb[k]["zstd_19_dict_bpb"] for k in c_keys] if has_d else None

        if ds in c128:
            c_xs.append(128.0)
            gz.append(c128[ds]["gzip_9_bpb"])
            zs.append(c128[ds]["zstd_19_bpb"])
            if has_d and c128[ds].get("zstd_19_dict_bpb") is not None:
                zd.append(c128[ds]["zstd_19_dict_bpb"])

        ax.plot(c_xs, gz, "o:", color="#999999", lw=1.4, ms=4, label="gzip -9 (per-block)")
        ax.plot(c_xs, zs, "s--", color="#222222", lw=2.0, ms=4.5, label="zstd -19 (per-block)")
        if has_d and len(zd) == len(c_xs):
            ax.plot(c_xs, zd, "^--", color="#9467bd", lw=2.0, ms=4.5, label="zstd -19 + 112KB Dict")

        # Full-file zstd horizontal reference
        ax.axhline(cb["full"]["zstd_19_bpb"], color="#222222", ls=":", alpha=0.4, lw=1.2,
                   label=f"zstd -19 full-file ({cb['full']['zstd_19_bpb']:.2f})")

        # Qwen3-0.6B-Base curve: 1, 2, 4, 16 KB from block_benchmark + 32, 64, 128 KB full-window where available
        q_xs = [1.0, 2.0, 4.0, 16.0]
        q_ys = [q3b[k]["ac_bpb"] for k in ["1KB", "2KB", "4KB", "16KB"]]
        if ds in fw_q3:
            for sz_kb, k in [(32.0, "32KB_fullwin"), (64.0, "64KB_fullwin"), (128.0, "128KB_fullwin")]:
                if k in fw_q3[ds]:
                    q_xs.append(sz_kb)
                    q_ys.append(fw_q3[ds][k]["ac_bpb"])
        else:
            q_xs.append(64.0)
            q_ys.append(q3b["64KB"]["ac_bpb"])

        ax.plot(q_xs, q_ys, "D-", color="#1f77b4", lw=2.5, ms=5.5, label="Qwen3-0.6B-Base (full-block win)")

        # Mark Inkling-2-Mini NVFP4 at 4 KB
        if ds in inkling_res["datasets"]:
            ink4 = inkling_res["datasets"][ds]["4KB"]["est_ac_bpb"]
            ax.scatter([4.0], [ink4], marker="*", s=160, color="#d62728", zorder=7,
                       label=f"Inkling-2-Mini NVFP4 @ 4KB ({ink4:.2f})")

        ax.set_xscale("log", base=2)
        ticks = [1, 2, 4, 16, 64, 128] if ds in c128 else [1, 2, 4, 16, 64]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t}K" for t in ticks], fontsize=8.5)
        ax.set_ylim(0.5, 4.9)
        ax.set_xlabel("Independent Block Size")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.0, loc="upper right")

    axes[0].set_ylabel("Compressed Size (bits per byte, incl. headers)")
    fig.suptitle("Transparent Filesystem Block-Size Sweep (Independent Random-Access Blocks)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = RESULTS_DIR / "block_size_sweep.png"
    fig.savefig(out, dpi=150)
    shutil.copyfile(out, ART_DIR / out.name)
    plt.close(fig)


def plot_3_models_and_binary(baselines, extra_b, llm_res, llama_res, inkling_res, sc_q3, bin_res):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4))

    # Left panel: Model comparison across 5 text/code/session datasets
    ds_keys = ["source_code", "magnifica_humanitas", "claude_transcript", "claude_raw_jsonl", "agy_raw_jsonl"]
    ds_labels = ["Source\nCode", "Magnifica\n(Prose)", "Claude\nTranscript", "Claude\nRaw JSONL", "Antigravity\nRaw JSONL"]
    q3_06 = llm_res["runs"]["Qwen/Qwen3-0.6B-Base|ctx=2048|stride=2048|bf16"]["datasets"]

    zstd_vals = [
        extra_b["source_code"]["full"]["zstd_19_bpb"],
        baselines["magnifica_humanitas"]["zstd_19_bpb"],
        baselines["claude_transcript"]["zstd_19_bpb"],
        baselines["claude_raw_jsonl"]["zstd_19_bpb"],
        baselines["agy_raw_jsonl"]["zstd_19_bpb"],
    ]
    q3_vals = [
        sc_q3["ctx2048"]["ac_bpb"],
        q3_06["magnifica_humanitas"]["ac_bpb"],
        q3_06["claude_transcript"]["ac_bpb"],
        q3_06["claude_raw_jsonl"]["ac_bpb"],
        q3_06["agy_raw_jsonl"]["ac_bpb"],
    ]
    q35_08_vals = [llama_res["Qwen3.5-0.8B-Base-BF16"]["datasets"][k]["bpb"] for k in ds_keys]
    q35_9b_vals = [llama_res["Qwen3.5-9B-Base-Q8_0"]["datasets"][k]["bpb"] for k in ds_keys]
    ink_vals = [inkling_res["datasets"][k]["6KB_ctx2k"]["est_ac_bpb"] for k in ds_keys]

    x = np.arange(len(ds_keys))
    w = 0.16
    ax1.bar(x - 2 * w, zstd_vals, w, label="zstd -19 (full file)", color="#444444")
    ax1.bar(x - 1 * w, q3_vals, w, label="Qwen3-0.6B-Base (ctx 2K)", color="#1f77b4")
    ax1.bar(x + 0 * w, q35_08_vals, w, label="Qwen3.5-0.8B-Base (ctx 2K)", color="#ff7f0e")
    ax1.bar(x + 1 * w, q35_9b_vals, w, label="Qwen3.5-9B-Base Q8 (ctx 2K)", color="#2ca02c")
    ax1.bar(x + 2 * w, ink_vals, w, label="Inkling-2-Mini NVFP4 (6KB)", color="#d62728")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_labels, fontsize=9)
    ax1.set_ylabel("Bits per Byte (lower is better)")
    ax1.set_title("Text, Code & Session Compression Across Models", fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=8, loc="upper left")

    # Right panel: Raw Binary 4 KB Blocks (Zero-Shot vs 10M ELF LoRA)
    b_keys = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights", "high_entropy_zst"]
    b_labels = ["ELF\ntar*", "ELF\nsqlite3*", "SQLite\nDB (OOD)", "8-bit Raw\nImage (OOD)", "BF16\nWeights (OOD)", "zstd\nControl"]
    bz = [bin_res["classical"][k]["4KB"]["zstd_19_bpb"] for k in b_keys]
    bzd = [bin_res["classical"][k]["4KB"]["zstd_19_dict_bpb"] for k in b_keys]
    b0 = [bin_res["zero_shot"][k]["4KB"]["ac_bpb"] for k in b_keys]
    bft = [bin_res["lora_adapted"][k]["4KB"]["ac_bpb"] for k in b_keys]

    xb = np.arange(len(b_keys))
    wb = 0.20
    ax2.bar(xb - 1.5 * wb, bz, wb, label="zstd -19 (4 KB)", color="#444444")
    ax2.bar(xb - 0.5 * wb, bzd, wb, label="zstd -19 + ELF Dict (4 KB)", color="#9467bd")
    ax2.bar(xb + 0.5 * wb, b0, wb, label="Qwen3-0.6B Zero-Shot (256-byte)", color="#aec7e8")
    ax2.bar(xb + 1.5 * wb, bft, wb, label="Qwen3-0.6B + 10M ELF LoRA", color="#1f77b4")
    ax2.axhline(8.0, color="#d62728", ls="--", lw=1.2, alpha=0.7, label="Uncompressed raw limit (8.0 bpb)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_labels, fontsize=8.5)
    ax2.set_ylabel("Bits per Byte (4 KB blocks, lower is better)")
    ax2.set_title("Raw Binary 4 KB Blocks: Zero-Shot vs. 6-Min ELF LoRA", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    out = RESULTS_DIR / "binary_and_models_comparison.png"
    fig.savefig(out, dpi=150)
    shutil.copyfile(out, ART_DIR / out.name)
    plt.close(fig)
    print("Generated all 3 plots in results/ and artifact dir!")


def main():
    baselines = load("datasets_and_baselines.json")
    extra_b = load("extra_datasets_baselines.json")
    llm_res = load("llm_results.json")
    block_data = load("block_benchmark.json")
    full_win_data = load("full_block_and_scale.json")
    llama_res = load("llama_ppl_results.json")
    inkling_res = load("inkling_vllm_results.json")
    sc_q3 = load("source_code_qwen3_0.6b.json")
    bin_res = load("binary_finetune.json")

    plot_1_amortization(baselines, llm_res, llama_res, inkling_res)
    plot_2_block_sweep(block_data, full_win_data, inkling_res)
    plot_3_models_and_binary(baselines, extra_b, llm_res, llama_res, inkling_res, sc_q3, bin_res)

    # Also print exact two-part break-even corpus sizes for the report
    print("\n=== TWO-PART BREAK-EVEN CORPUS SIZES VS FULL-FILE ZSTD-19 ===")
    q3_06 = llm_res["runs"]["Qwen/Qwen3-0.6B-Base|ctx=2048|stride=2048|bf16"]["datasets"]
    models_info = [
        ("Qwen3-0.6B-Base (FP8 0.60GB)", 0.596e9, lambda ds: q3_06[ds]["ac_bpb"] if ds in q3_06 else sc_q3["ctx2048"]["ac_bpb"]),
        ("Qwen3.5-0.8B-Base (FP8 0.78GB)", 0.78e9, lambda ds: llama_res["Qwen3.5-0.8B-Base-BF16"]["datasets"][ds]["bpb"]),
        ("Qwen3.5-9B-Base (Q8 9.53GB)", 9.53e9, lambda ds: llama_res["Qwen3.5-9B-Base-Q8_0"]["datasets"][ds]["bpb"]),
        ("Inkling-2-Mini (NVFP4 19.5GB)", 19.5e9, lambda ds: inkling_res["datasets"][ds]["6KB_ctx2k"]["est_ac_bpb"]),
    ]
    ds_zstd = {
        "magnifica_humanitas": baselines["magnifica_humanitas"]["zstd_19_bpb"],
        "claude_transcript": baselines["claude_transcript"]["zstd_19_bpb"],
        "source_code": extra_b["source_code"]["full"]["zstd_19_bpb"],
        "agy_raw_jsonl": baselines["agy_raw_jsonl"]["zstd_19_bpb"],
    }
    for ds, zb in ds_zstd.items():
        print(f"\n  {ds} (zstd-19 full-file = {zb:.4f} bpb):")
        for mname, w_b, fn in models_info:
            mb = fn(ds)
            delta = zb - mb
            if delta > 0:
                be_gb = (8.0 * w_b) / delta / 1e9
                print(f"    {mname:<34}: {mb:.4f} bpb -> break-even = {be_gb:6.2f} GB")
            else:
                print(f"    {mname:<34}: {mb:.4f} bpb -> zstd wins")


if __name__ == "__main__":
    main()
