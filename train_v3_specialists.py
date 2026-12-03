#!/usr/bin/env python3
"""All-8 Per-Domain Specialist Suite for HashFormerV3 (6.7M_V3_A4: W1.58 x A4 + ReLU^2).

Trains dedicated single-domain HashFormerV3 specialists on strictly disjoint domain slices
reconstructed bit-for-bit from `_corpus_v2_real_22gb.bin` + `_corpus_v2_real_22gb_manifest.json`
(deterministic seed=20261129 shuffle, zero extra disk copies), and evaluates with:
  - Bit-Exact O(1) 1-Slot 4 KB Binary Arithmetic Coding (16 blocks/file, +4B header)
  - Aligned multi-block-size (4096 / 2048 / 1024 / 512 / 256 / 128 B)
against the exact official held-out benchmarks & `zstd -19 -D` (112 KB per-domain dicts)
and our previous `6.7M A5` specialists (`results/all8_specialists_6.7M_A5_verified.json`).
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_v3_canonical import (
    BENCH_V2_DIR,
    DATA_DIR,
    PRESETS_V3,
    RESULTS_DIR,
    SILESIA_DIR,
    HashFormerV3,
    HSWrapV3,
    binary_ac_encode_block,
    byte_probs_to_bit_probs,
    compute_copy_lru,
)

# Exact 1-to-1 domain definitions matching all8_specialists_6.7M_A5_verified.json & bench_zstd_dict_v2.py
DOMAIN_SPECS = {
    "sdrbench_fp": {
        "parts": ["12_sdrbench_fp"],
        "eval": {"sdrbench_fp": BENCH_V2_DIR / "heldout_sdrbench_fp.bin"},
        "zstd19_spec_112KB": 5.4021,
        "old_6.7M_A5_spec": 2.5154,
    },
    "audio_pcm16": {
        "parts": ["14_librispeech_pcm"],
        "eval": {"audio_pcm16": BENCH_V2_DIR / "heldout_audio_pcm16.bin"},
        "zstd19_spec_112KB": 6.3275,
        "old_6.7M_A5_spec": 4.5126,
    },
    "highres_img": {
        "parts": ["11_images_highres"],
        "eval": {
            "highres_img": BENCH_V2_DIR / "heldout_highres_img.bin",
            "raw_image_512": DATA_DIR / "raw_image_512x512.bin",
        },
        "zstd19_spec_112KB": 5.6378,
        "old_6.7M_A5_spec": 4.2129,
    },
    "elf_x86_64": {
        "parts": ["04_elf_x86_64"],
        "eval": {
            "elf_x86_64": BENCH_V2_DIR / "heldout_elf_x86_64.bin",
            "elf_tar": DATA_DIR / "elf_tar.bin",
            "elf_sqlite3": DATA_DIR / "elf_sqlite3_arm64_64k.bin",
        },
        "zstd19_spec_112KB": 4.1182,
        "old_6.7M_A5_spec": 3.5973,
    },
    "real_bf16_w": {
        "parts": ["13_real_bf16_w"],
        "eval": {"real_bf16_w": DATA_DIR / "raw_bf16_weights.bin"},
        "zstd19_spec_112KB": 6.3871,
        "old_6.7M_A5_spec": 5.2218,
    },
    "loghub": {
        "parts": ["10_loghub_real"],
        "eval": {"loghub": BENCH_V2_DIR / "heldout_loghub.bin"},
        "zstd19_spec_112KB": 0.3752,
        "old_6.7M_A5_spec": 0.1775,
    },
    "code": {
        "parts": ["03_code_multilang"],
        "eval": {
            "code": DATA_DIR / "source_code.txt",
            "samba": SILESIA_DIR / "samba",
        },
        "zstd19_spec_112KB": 2.7388,
        "old_6.7M_A5_spec": 2.2133,
    },
    "prose": {
        "parts": ["01_fineweb_edu", "02_wikipedia"],
        "eval": {
            "prose": SILESIA_DIR / "dickens",
            "webster": SILESIA_DIR / "webster",
            "magnifica": DATA_DIR / "magnifica_humanitas.txt",
        },
        "zstd19_spec_112KB": 3.1553,
        "old_6.7M_A5_spec": 2.5503,
    },
}


def build_domain_index_map(manifest_path: Path) -> tuple[int, dict[str, np.ndarray]]:
    """Reconstruct exact 4 KB block indices for each of the 14 domains inside _corpus_v2_real_22gb.bin."""
    man = json.loads(manifest_path.read_text())
    parts = man["parts"]
    tot_blocks = sum(int(p["blocks"]) for p in parts)
    part_ids = np.concatenate([np.full(int(p["blocks"]), pi, dtype=np.uint8) for pi, p in enumerate(parts)])
    perm = np.random.default_rng(20261129).permutation(tot_blocks)
    part_ids = part_ids[perm]
    idx_map = {}
    for pi, p in enumerate(parts):
        idx_map[p["name"]] = np.flatnonzero(part_ids == pi).astype(np.int64)
    return tot_blocks, idx_map


@torch.inference_mode()
def eval_specialist_files(model: HashFormerV3, eval_files: dict[str, Path], n_blocks_4k: int = 16) -> dict:
    """Bit-exact O(1) 1-Slot 4 KB Binary AC (+4B hdr) + aligned sub-block evaluation."""
    model.eval()
    block_sizes = (4096, 2048, 1024, 512, 256, 128)
    ac_ds = {}
    sub_ds = {str(b): {} for b in block_sizes}
    hits_all, buks_all, fz_all = [], [], []

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for fname, path in eval_files.items():
            if not path.exists():
                print(f"  WARNING: missing eval file {path}", flush=True)
                continue
            raw = np.frombuffer(path.read_bytes()[: n_blocks_4k * 4096], dtype=np.uint8)
            nb4 = min(len(raw) // 4096, n_blocks_4k)
            if nb4 == 0:
                continue
            data = raw[: nb4 * 4096]
            raw4 = data.reshape(nb4, 4096)
            xin4 = np.empty((nb4, 4096), dtype=np.int64)
            xin4[:, 0] = 256
            xin4[:, 1:] = raw4[:, :-1]
            tot_ac = tot_hdr = 0
            ce4_sum = 0.0
            for bi in range(nb4):
                xt = torch.from_numpy(xin4[bi : bi + 1]).cuda()
                yt = torch.from_numpy(raw4[bi : bi + 1].astype(np.int64)).cuda()
                logits, _, sts = model(xt, exact_sram=True)
                ce4_sum += F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item()
                for st in sts:
                    hits_all.append(st["hit_pct"])
                    buks_all.append(st["buckets"])
                    if "ffn_zero_pct" in st:
                        fz_all.append(st["ffn_zero_pct"])
                probs = torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
                ac_b, _ = binary_ac_encode_block(raw4[bi], byte_probs_to_bit_probs(probs, raw4[bi]))
                tot_ac += ac_b
                tot_hdr += 4
            ac_ds[fname] = round((tot_ac + tot_hdr) * 8.0 / (nb4 * 4096), 4)
            sub_ds["4096"][fname] = round((ce4_sum / nb4) / math.log(2.0) + 32.0 / 4096.0, 4)

            nb_s = min(nb4, 8)
            data_s = data[: nb_s * 4096]
            for bsz in (2048, 1024, 512, 256, 128):
                P = 4096 // bsz
                chunks = data_s.reshape(nb_s * P, bsz)
                xin_s = np.empty((nb_s * P, bsz), dtype=np.int64)
                xin_s[:, 0] = 256
                xin_s[:, 1:] = chunks[:, :-1]
                ce_acc = 0.0
                n_tot = len(chunks)
                for i in range(0, n_tot, 64):
                    xt = torch.from_numpy(xin_s[i : i + 64]).cuda()
                    yt = torch.from_numpy(chunks[i : i + 64].astype(np.int64)).cuda()
                    logits, _, _ = model(xt, exact_sram=True)
                    ce_acc += F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1)).item() * len(xt)
                hdr_b = P if bsz <= 128 else 2 * P
                sub_ds[str(bsz)][fname] = round((ce_acc / n_tot) / math.log(2.0) + (hdr_b * 8.0) / 4096.0, 4)

    return {
        "datasets": ac_ds,
        "aligned_subblocks_8blk": sub_ds,
        "avg_hit_pct": round(float(np.mean(hits_all)), 1) if hits_all else 0.0,
        "avg_buckets": round(float(np.mean(buks_all)), 1) if buks_all else 0.0,
        "avg_ffn_zero_pct": round(float(np.mean(fz_all)), 1) if fz_all else 0.0,
    }


def train_one_specialist(
    task: str,
    corp_mm: np.memmap,
    block_indices: np.ndarray,
    preset: str,
    steps: int,
    lr: float,
    soft_frac: float,
    bs: int,
    ga: int,
    use_compile: bool,
    out_dir: Path,
) -> dict:
    t0 = time.perf_counter()
    spec = DOMAIN_SPECS[task]
    cfg = PRESETS_V3[preset]
    torch.manual_seed(42)
    np.random.seed(42)

    model = HashFormerV3(**cfg).cuda()
    hw0 = model.hw_stats()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    L = 512
    soft_steps = int(steps * soft_frac)
    fn_hard = torch.compile(HSWrapV3(model, True, False)) if use_compile else HSWrapV3(model, True, False)
    fn_soft = (torch.compile(HSWrapV3(model, False, False)) if use_compile else HSWrapV3(model, False, False)) if soft_steps > 0 else None

    tau_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    nl_t = torch.tensor(float(model.key_bits) - 0.4, device="cuda", dtype=torch.float32)
    rng = np.random.default_rng(20261203 + abs(hash(task)) % 100000)
    n_dom = len(block_indices)

    print(
        f"\n=== [V3-SPEC:{task}] preset={preset} | HW={hw0} | domain={n_dom:,} blks ({n_dom*4096/1e6:.0f} MB) | "
        f"{steps} steps ({steps*bs*ga*L/1e6:.0f} MB, L={L}, bs={bs}, ga={ga}, soft={soft_steps}) ===",
        flush=True,
    )

    model.train()
    ema = None
    warmup = min(400, max(1, steps // 20))
    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if step <= soft_steps:
            tau_t.fill_(1.00 - 0.55 * (step / max(1, soft_steps)))
            fn = fn_soft
            hs_i = 0
        else:
            p_h = (step - soft_steps) / max(1, steps - soft_steps)
            t0_v = 0.45 if soft_steps > 0 else 0.80
            t1_v = 0.20 if soft_steps > 0 else 0.25
            tau_t.fill_(t0_v - (t0_v - t1_v) * p_h)
            fn = fn_hard
            hs_i = 1

        opt.zero_grad(set_to_none=True)
        sl = sb = 0.0
        for _ in range(ga):
            # Sample domain-only 4 KB blocks; 50% cold-start offset=0, 50% uniform body offset 0..4096-L
            b_sel = block_indices[rng.integers(0, n_dom, size=bs)]
            offs = rng.integers(0, 4096 - L + 1, size=bs)
            offs[: bs // 2] = 0
            raw = np.stack([corp_mm[b, o : o + L] for b, o in zip(b_sel, offs)], axis=0)
            xin = np.empty((bs, L), dtype=np.int64)
            xin[:, 0] = 256
            xin[:, 1:] = raw[:, :-1]
            xt = torch.from_numpy(xin).cuda(non_blocking=True)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
            c_pre = compute_copy_lru(xt, model.copy_ngrams, model.copy_key_bits, model.copy_ways)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, bal, _ = fn(xt, tau=tau_t, null_thresh=nl_t, copy_precomp=c_pre)
                ce = F.cross_entropy(logits.float().reshape(-1, 256), yt.reshape(-1))
                loss = (ce + 0.10 * bal) / ga
            loss.backward()
            sl += ce.item() / ga
            sb += bal.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        bpb_s = sl / math.log(2.0)
        ema = bpb_s if ema is None else 0.96 * ema + 0.04 * bpb_s

        if step % 1000 == 0 or step == soft_steps or step == steps:
            el = time.perf_counter() - t0
            sps = step / max(1e-3, el)
            eta_m = (steps - step) / max(1e-3, sps) / 60.0
            print(
                f"  [{task:12s}] {step:5d}/{steps} | hs={hs_i} | ema={ema:.4f} bal={sb:.3f} | {sps:.2f} step/s | ETA {eta_m:.1f}m",
                flush=True,
            )

    del fn_hard, fn_soft
    if use_compile:
        torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()

    hw_final = model.hw_stats()
    ckpt_path = out_dir / f"HashFormerV3_{preset}_spec_{task}.pt"
    torch.save({"model": model.state_dict(), "cfg": model.cfg, "hw_stats": hw_final, "task": task}, ckpt_path)

    ev = eval_specialist_files(model, spec["eval"], n_blocks_4k=16)
    primary_bpb = ev["datasets"][task]
    zstd_b = spec["zstd19_spec_112KB"]
    old_a5 = spec["old_6.7M_A5_spec"]
    sub128 = ev["aligned_subblocks_8blk"]["128"].get(task)
    sub512 = ev["aligned_subblocks_8blk"]["512"].get(task)
    el_tot = round(time.perf_counter() - t0, 1)

    print(
        f"==> [V3-SPEC:{task}] EXACT 1-Slot 4KB AC = {primary_bpb:.4f} bpb "
        f"({primary_bpb - zstd_b:+.4f} vs zstd_spec {zstd_b:.4f}, {zstd_b/primary_bpb:.2f}x smaller! | "
        f"{primary_bpb - old_a5:+.4f} vs old 6.7M A5 {old_a5:.4f})\n"
        f"    all={ev['datasets']} | 512B={sub512} 128B={sub128} | "
        f"hit={ev['avg_hit_pct']}% buckets={ev['avg_buckets']}/512 FFN_A4==0={ev['avg_ffn_zero_pct']}% | {el_tot:.0f}s",
        flush=True,
    )

    row = {
        "task": task,
        "preset": preset,
        "steps": steps,
        "train_mb": round(steps * bs * ga * L / 1e6, 1),
        "hw_stats": hw_final,
        "primary_bpb": primary_bpb,
        "zstd19_spec_112KB": zstd_b,
        "delta_vs_zstd_spec": round(primary_bpb - zstd_b, 4),
        "ratio_vs_zstd_spec": round(zstd_b / primary_bpb, 3),
        "old_6.7M_A5_spec": old_a5,
        "delta_vs_old_6.7M_A5": round(primary_bpb - old_a5, 4),
        **ev,
        "elapsed_sec": el_tot,
    }
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="6.7M_V3_A4", choices=list(PRESETS_V3.keys()))
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--soft_frac", type=float, default=0.60)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument(
        "--tasks",
        default="sdrbench_fp,audio_pcm16,highres_img,elf_x86_64,real_bf16_w,loghub,code,prose",
    )
    ap.add_argument("--out_json", default=str(RESULTS_DIR / "all8_specialists_6.7M_V3_A4_results.json"))
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    corpus_path = DATA_DIR / "_corpus_v2_real_22gb.bin"
    manifest_path = DATA_DIR / "_corpus_v2_real_22gb_manifest.json"
    print(f"Reconstructing exact per-domain block map from {manifest_path} ...", flush=True)
    tot_blocks, idx_map = build_domain_index_map(manifest_path)
    corp_mm = np.memmap(corpus_path, dtype=np.uint8, mode="r").reshape(tot_blocks, 4096)

    out_dir = RESULTS_DIR / "specialists_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json)

    results = []
    if out_json.exists():
        try:
            results = json.loads(out_json.read_text()).get("results", [])
        except Exception:
            results = []
    done = {r["task"] for r in results}

    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"GPU: {gpu_name} | preset={args.preset} | steps={args.steps} | bs={args.bs} ga={args.ga} | "
        f"compile={args.compile} | already_done={sorted(done)}",
        flush=True,
    )

    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        if task in done:
            print(f"Skipping already completed task: {task}", flush=True)
            continue
        spec = DOMAIN_SPECS[task]
        b_idx = np.concatenate([idx_map[p] for p in spec["parts"]])
        row = train_one_specialist(
            task=task,
            corp_mm=corp_mm,
            block_indices=b_idx,
            preset=args.preset,
            steps=args.steps,
            lr=args.lr,
            soft_frac=args.soft_frac,
            bs=args.bs,
            ga=args.ga,
            use_compile=args.compile,
            out_dir=out_dir,
        )
        results.append(row)
        payload = {
            "model": f"HashFormerV3 {args.preset} (W1.58 Ternary x A4 + ReLU^2, 1.34 MB ROM, 81 KB SRAM)",
            "gpu": gpu_name,
            "steps_per_task": args.steps,
            "train_mb_per_task": round(args.steps * args.bs * args.ga * 512 / 1e6, 1),
            "results": results,
        }
        out_json.write_text(json.dumps(payload, indent=2))
        print(f"Saved incremental scoreboard ({len(results)}/8) -> {out_json}", flush=True)

    print(f"\n=== ALL 8 HASHFORMERV3 ({args.preset}) SPECIALISTS COMPLETE ===", flush=True)
    for r in results:
        print(
            f"  {r['task']:12s}: {r['primary_bpb']:.4f} vs zstd_spec {r['zstd19_spec_112KB']:.4f} "
            f"({r['ratio_vs_zstd_spec']:.2f}x) | vs old A5 {r['old_6.7M_A5_spec']:.4f} ({r['delta_vs_old_6.7M_A5']:+.4f}) | "
            f"FFN_A4==0 {r['avg_ffn_zero_pct']}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
