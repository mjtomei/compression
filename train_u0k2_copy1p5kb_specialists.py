#!/usr/bin/env python3
"""All-8 Dataset-Specific Specialists for `U0_K2_Copy1p5KB_1way3ng` (Real-7nm HBM3E PHY ~7.0-7.5 mm2/TB, ~1.58 pJ/b).

Architecture (exact match to Copy-Pareto Arm 4):
  - Pure In-Order Dense (`E=1`), `K=2` parallel (2B/pass), 1-layer `48x96 -> 2x51` (`14,400` params = `7,200/B`)
  - Strict-Lean front-end (`4.75 KB` 4b ROM: `nb_emb` + factored `256x16` `hi_to_lo_lut` + 16 zero-SRAM local preds)
  - `3ng` Copy Cache: 3 independent 1-way direct-mapped hash tables (`ngrams=(2,3,4)`, `256` slots each, zero LRU!)
  - `sp65` ternary weights, `ShiftOnly`, `c32_lambda=0.0`, `lr=1.5e-3`, `300 MB` per domain (`9,155` steps)

Evaluates every specialist + the universal `U0_K2_Copy1p5KB_1way3ng` baseline on all 8 official held-out domain
benchmarks (bit-exact 4 KB Binary AC + `512B/256B/128B`) vs `zstd -19 + 112 KB specialist dict`!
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

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from hbm_moe_models import nibble_probs_to_bit_probs, set_weight_sparsity
from run_nand_evo import binary_ac_encode_block
from train_hbm_phy_7nm_lean_dense import LeanWireGatherDense
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2
from train_v3_canonical import BENCH_V2_DIR, SILESIA_DIR


ARCH_CFG = dict(
    n_taps=8, d_nb=6, hidden_dims=(96,), k_bytes=2,
    use_tiny_copy=True, copy_ngrams=(2, 4), copy_key_bits=7, copy_ways=2,
    shift_only=True,
)
ARCH_TAG = "U0_K2_Copy1p5KB_2way"

DOMAINS_V2_DIR = DATA_DIR / "domains_v2"

SPECIALIST_SPECS = [
    {
        "task": "sdrbench_fp",
        "train_files": ["12_sdrbench_fp.bin"],
        "eval_primary": BENCH_V2_DIR / "heldout_sdrbench_fp.bin",
        "zstd19_spec_112KB": 5.4021,
    },
    {
        "task": "real_bf16_w",
        "train_files": ["13_real_bf16_w.bin"],
        "eval_primary": DATA_DIR / "raw_bf16_weights.bin",
        "zstd19_spec_112KB": 6.3871,
    },
    {
        "task": "audio_pcm16",
        "train_files": ["14_librispeech_pcm.bin"],
        "eval_primary": BENCH_V2_DIR / "heldout_audio_pcm16.bin",
        "zstd19_spec_112KB": 6.3275,
    },
    {
        "task": "highres_img",
        "train_files": ["11_images_highres.bin"],
        "eval_primary": BENCH_V2_DIR / "heldout_highres_img.bin",
        "zstd19_spec_112KB": 5.6378,
    },
    {
        "task": "elf_x86_64",
        "train_files": ["04_elf_x86_64.bin"],
        "eval_primary": BENCH_V2_DIR / "heldout_elf_x86_64.bin",
        "zstd19_spec_112KB": 4.1182,
    },
    {
        "task": "loghub",
        "train_files": ["10_loghub_real.bin"],
        "eval_primary": BENCH_V2_DIR / "heldout_loghub.bin",
        "zstd19_spec_112KB": 0.3752,
    },
    {
        "task": "code",
        "train_files": ["03_code_multilang.bin"],
        "eval_primary": DATA_DIR / "source_code.txt",
        "zstd19_spec_112KB": 2.7388,
    },
    {
        "task": "prose",
        "train_files": ["01_fineweb_edu.bin", "02_wikipedia.bin"],
        "eval_primary": SILESIA_DIR / "dickens",
        "zstd19_spec_112KB": 3.1553,
    },
]


@torch.inference_mode()
def eval_single_file_k2(model: LeanWireGatherDense, path: Path, n_blocks_4k: int = 16) -> dict:
    model.eval()
    raw = np.frombuffer(path.read_bytes()[: n_blocks_4k * 4096], dtype=np.uint8)
    nb4 = min(len(raw) // 4096, n_blocks_4k)
    data = raw[: nb4 * 4096]
    raw4 = data.reshape(nb4, 4096)

    tot_ac = tot_ac_byp = tot_hdr = 0
    z_all, h_all = [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for bi in range(nb4):
            yt = torch.from_numpy(raw4[bi : bi + 1].astype(np.int64)).cuda()
            (l0_hi, l0_lo, l1_hi, l1_lo), st = model(yt, collect_stats=True)
            z_all.append(st["act_zeros_pct"][0])
            h_all.append(st["copy_hit_pct"])
            p_hi = np.empty((4096, 16), dtype=np.float32)
            p_lo = np.empty((4096, 16), dtype=np.float32)
            p_hi[0::2] = torch.softmax(l0_hi[0].float(), dim=-1).cpu().numpy()
            p_hi[1::2] = torch.softmax(l1_hi[0].float(), dim=-1).cpu().numpy()
            p_lo[0::2] = torch.softmax(l0_lo[0].float(), dim=-1).cpu().numpy()
            p_lo[1::2] = torch.softmax(l1_lo[0].float(), dim=-1).cpu().numpy()
            bp = nibble_probs_to_bit_probs(p_hi, p_lo, raw4[bi])
            ac_b, _ = binary_ac_encode_block(raw4[bi], bp)
            tot_ac += ac_b
            tot_ac_byp += min(ac_b, 4096)
            tot_hdr += 32

        sub_res = {}
        nb_s = min(nb4, 8)
        data_s = data[: nb_s * 4096]
        for bsz in (512, 256, 128):
            P = 4096 // bsz
            chunks = data_s.reshape(nb_s * P, bsz)
            ce_acc = 0.0
            for i in range(0, len(chunks), 64):
                yt = torch.from_numpy(chunks[i : i + 64].astype(np.int64)).cuda()
                (l0_hi, l0_lo, l1_hi, l1_lo), _ = model(yt)
                y0, y1 = yt[:, 0::2], yt[:, 1::2]
                ce0 = (
                    F.cross_entropy(l0_hi.float().transpose(1, 2), (y0 >> 4), reduction="none").mean(dim=1)
                    + F.cross_entropy(l0_lo.float().transpose(1, 2), (y0 & 0xF), reduction="none").mean(dim=1)
                )
                ce1 = (
                    F.cross_entropy(l1_hi.float().transpose(1, 2), (y1 >> 4), reduction="none").mean(dim=1)
                    + F.cross_entropy(l1_lo.float().transpose(1, 2), (y1 & 0xF), reduction="none").mean(dim=1)
                )
                hdr_bits = 8.0 if bsz <= 128 else 16.0
                bpb_b = torch.clamp((0.5 * (ce0 + ce1)) / math.log(2.0), max=8.0) + hdr_bits / bsz
                ce_acc += float(bpb_b.sum().item())
            sub_res[f"sub_{bsz}b"] = round(ce_acc / len(chunks), 4)

    return {
        "ac_4kb_raw": round((tot_ac * 8.0 + tot_hdr) / (nb4 * 4096), 4),
        "ac_4kb_byp": round((tot_ac_byp * 8.0 + tot_hdr) / (nb4 * 4096), 4),
        **sub_res,
        "act_zero_pct": round(float(np.mean(z_all)), 1),
        "copy_hit_pct": round(float(np.mean(h_all)), 1),
        "n_blocks_4k": nb4,
    }


def train_domain_specialist(spec: dict, use_compile: bool, train_mb: float, lr_max: float, ckpt_dir: Path, npz_dir: Path) -> dict:
    t0 = time.perf_counter()
    task = spec["task"]
    mms = [np.memmap(DOMAINS_V2_DIR / fn, dtype=np.uint8, mode="r") for fn in spec["train_files"] if (DOMAINS_V2_DIR / fn).exists()]
    assert len(mms) > 0, f"No training files found in {DOMAINS_V2_DIR} for {task}: {spec['train_files']}"
    n_blks_list = [len(mm) // 4096 for mm in mms]

    bs, L = 64, 512
    steps = int(round(train_mb * 1e6 / (bs * L)))
    warmup = min(400, max(50, steps // 15))
    log_every = max(1, steps // 5)

    torch.manual_seed(42)
    np.random.seed(42)
    model = LeanWireGatherDense(**ARCH_CFG).cuda()
    set_weight_sparsity(model, 0.65)

    fn = None
    if use_compile:
        class _W2C(torch.nn.Module):
            def __init__(self, m): super().__init__(); self.m = m
            def forward(self, y, cp):
                preds, _ = self.m(y, copy_precomp=cp, collect_stats=False)
                return preds[0], preds[1], preds[2], preds[3]
        fn = torch.compile(_W2C(model))

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    rng = np.random.default_rng(20261230 + abs(hash(task)) % 10000)

    print(f"\n=== [{ARCH_TAG} SPEC:{task}] {steps} steps ({train_mb:.0f} MB, lr={lr_max:.1e}, {len(mms)} files) ===", flush=True)
    model.train()
    ema = None
    t_tr = time.perf_counter()

    for step in range(1, steps + 1):
        cur_lr = (
            lr_max * step / warmup
            if step <= warmup
            else lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Sample bs aligned chunks from the domain training file(s)
        mm_idx = int(rng.integers(0, len(mms)))
        mm = mms[mm_idx]
        nb = n_blks_list[mm_idx]
        b_sel = rng.integers(0, nb, size=bs)
        offs = rng.integers(0, (4096 - L) // 2 + 1, size=bs) * 2
        offs[: bs // 2] = 0
        raw = np.stack([mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
        yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)
        cp = compute_copy_lru_k2(
            yt, ngrams=ARCH_CFG["copy_ngrams"], copy_key_bits=ARCH_CFG["copy_key_bits"], copy_ways=ARCH_CFG["copy_ways"],
        )
        y0, y1 = yt[:, 0::2], yt[:, 1::2]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l0_hi, l0_lo, l1_hi, l1_lo = fn(yt, cp) if use_compile else model(yt, copy_precomp=cp, collect_stats=False)[0]
            ce0 = (
                F.cross_entropy(l0_hi.float().reshape(-1, 16), (y0 >> 4).reshape(-1))
                + F.cross_entropy(l0_lo.float().reshape(-1, 16), (y0 & 0xF).reshape(-1))
            )
            ce1 = (
                F.cross_entropy(l1_hi.float().reshape(-1, 16), (y1 >> 4).reshape(-1))
                + F.cross_entropy(l1_lo.float().reshape(-1, 16), (y1 & 0xF).reshape(-1))
            )
            ce = 0.5 * (ce0 + ce1)
        ce.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb = ce.item() / math.log(2.0)
        ema = bpb if ema is None else (0.98 * ema + 0.02 * bpb)
        if step % log_every == 0 or step == steps:
            dt = time.perf_counter() - t_tr
            sps = step / max(dt, 1e-6)
            eta = (steps - step) / max(sps, 1e-6) / 60.0
            print(f"  [{task:12s}] {step:5d}/{steps} | ema={ema:.4f} | {sps:.1f} step/s | ETA {eta:.1f}m", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"task": task, "cfg": ARCH_CFG, "target_sp": 0.65, "state_dict": model.state_dict()}, ckpt_dir / f"{ARCH_TAG}_{task}.pt")
    model.export_w158_npz(npz_dir / f"{ARCH_TAG}_{task}_sp65.npz")

    ev = eval_single_file_k2(model, spec["eval_primary"], n_blocks_4k=16)
    zstd_b = spec["zstd19_spec_112KB"]
    el = round(time.perf_counter() - t0, 1)
    print(
        f"==> [{task:12s}] SPEC 4KB AC={ev['ac_4kb_byp']:.4f} ({8.0/ev['ac_4kb_byp']:.2f}x) "
        f"vs zstd19_spec={zstd_b:.4f} ({zstd_b/ev['ac_4kb_byp']:.2f}x vs zstd) | "
        f"512B={ev['sub_512b']:.4f} 256B={ev['sub_256b']:.4f} ({8.0/ev['sub_256b']:.2f}x) 128B={ev['sub_128b']:.4f} | "
        f"hit={ev['copy_hit_pct']}% | {el}s",
        flush=True,
    )

    del model, fn, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "task": task,
        "zstd19_spec_112KB": zstd_b,
        "eval_specialist": ev,
        "ratio_vs_zstd_spec": round(zstd_b / ev["ac_4kb_byp"], 3),
        "elapsed_s": el,
    }


def eval_universal_on_8_domains(univ_ckpt: Path) -> dict:
    ck = torch.load(univ_ckpt, map_location="cuda", weights_only=False)
    model = LeanWireGatherDense(**ck["cfg"]).cuda()
    model.load_state_dict(ck["state_dict"], strict=True)
    set_weight_sparsity(model, float(ck.get("target_sp", 0.65)))
    out = {}
    for spec in SPECIALIST_SPECS:
        ev = eval_single_file_k2(model, spec["eval_primary"], n_blocks_4k=16)
        out[spec["task"]] = ev
        print(f"  [UNIV zero-shot:{spec['task']:12s}] 4KB AC={ev['ac_4kb_byp']:.4f} 256B={ev['sub_256b']:.4f}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--train-mb", type=float, default=300.0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--eval-universal", action="store_true")
    ap.add_argument("--merge", type=str, default="")
    args = ap.parse_args()

    final_out = RESULTS_DIR / "u0k2_copy1p5kb_2way_specialists_results.json"
    if args.merge:
        merged = {}
        univ = {}
        gpus = []
        for p_str in [s.strip() for s in args.merge.split(",") if s.strip()]:
            d = json.loads(Path(p_str).read_text())
            if d.get("gpu") and d["gpu"] not in gpus:
                gpus.append(d["gpu"])
            if d.get("universal_zero_shot"):
                univ.update(d["universal_zero_shot"])
            for r in d.get("specialists", []):
                merged[r["task"]] = r
        ordered = [merged[s["task"]] for s in SPECIALIST_SPECS if s["task"] in merged]
        for r in ordered:
            if r["task"] in univ:
                r["eval_universal"] = univ[r["task"]]
                r["delta_spec_vs_univ_4kb"] = round(r["eval_specialist"]["ac_4kb_byp"] - univ[r["task"]]["ac_4kb_byp"], 4)
        final_out.write_text(json.dumps({
            "schema_version": "u0k2_copy1p5kb_2way_specialists_1.0",
            "arch_tag": ARCH_TAG,
            "arch_cfg": ARCH_CFG,
            "gpus": gpus,
            "specialists": ordered,
            "universal_zero_shot": univ,
        }, indent=2))
        print(f"MERGED {len(ordered)}/8 specialists -> {final_out}", flush=True)
        return

    out_path = Path(args.out) if args.out else final_out
    ckpt_dir = RESULTS_DIR / "u0k2_copy1p5kb_2way_spec_ckpts"
    npz_dir = RESULTS_DIR / "u0k2_copy1p5kb_2way_spec_npz"
    print(f"GPU: {torch.cuda.get_device_name(0)} | arch={ARCH_TAG} | train_mb={args.train_mb} | compile={args.compile} | out={out_path.name}", flush=True)

    univ = {}
    if args.eval_universal:
        univ_p = RESULTS_DIR / "hbm_phy_7nm_copy_pareto_ckpts" / f"{ARCH_TAG}.pt"
        if univ_p.exists():
            print(f"\n=== Evaluating Universal {ARCH_TAG} Zero-Shot on All 8 Specialist Domains ===", flush=True)
            univ = eval_universal_on_8_domains(univ_p)

    existing = {}
    sel = [s.strip() for s in args.only.split(",") if s.strip()]
    for spec in SPECIALIST_SPECS:
        if sel and spec["task"] not in sel:
            continue
        res = train_domain_specialist(spec, args.compile, args.train_mb, args.lr, ckpt_dir, npz_dir)
        existing[spec["task"]] = res
        out_path.write_text(json.dumps({
            "schema_version": "u0k2_copy1p5kb_1way3ng_specialists_1.0",
            "gpu": torch.cuda.get_device_name(0),
            "specialists": list(existing.values()),
            "universal_zero_shot": univ,
        }, indent=2))

    print("\n=== SPECIALIST SHARD COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
