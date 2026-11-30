#!/usr/bin/env python3
"""Raw binary compression & LoRA adaptation experiment on Qwen3-0.6B-Base.

Tests zero-shot vs. LoRA-adapted Qwen3-0.6B-Base on arbitrary raw binary data
(ARM64 ELF executables), using Qwen3's 256 native byte-level token IDs with a
restricted 256-way byte head (100% lossless for arbitrary 0x00..0xFF streams).

Strict train/test split:
  - Train binaries: /usr/bin/git, /usr/bin/python3.12 (also used to train zstd dict)
  - Held-out test binaries: /usr/bin/tar (462 KB), /usr/bin/sqlite3 (324 KB)
"""
import argparse
import gc
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from llm_compress import TOTAL_FREQ, encode_intervals

RESULTS_DIR = Path("/home/matt/compression/results")
TRAIN_BINS = ["/usr/bin/git", "/usr/bin/python3.12"]
TEST_BINS = {
    "elf_tar": "/home/matt/compression/data/elf_tar.bin",
    "elf_sqlite3": "/usr/bin/sqlite3",
    "sqlite_db": "/home/matt/compression/data/sqlite_db.bin",
    "raw_image_512": "/home/matt/compression/data/raw_image_512x512.bin",
    "raw_bf16_weights": "/home/matt/compression/data/raw_bf16_weights.bin",
    "high_entropy_zst": "/home/matt/compression/data/high_entropy_zst.bin",
}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.bfloat16))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (F.linear(F.linear(x, self.A), self.B)) * self.scale


def inject_lora(model, r: int = 16, alpha: float = 32.0, target_names=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha))
                replaced += 1
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return replaced, trainable


def get_byte_token_ids(tokenizer) -> list[int]:
    b2u = bytes_to_unicode()
    ids = [tokenizer.convert_tokens_to_ids(b2u[b]) for b in range(256)]
    assert all(isinstance(i, int) and i >= 0 for i in ids)
    return ids


def classical_binary_baselines(test_data: dict[str, bytes], train_bytes_list: list[bytes]):
    # Train a 112KB zstd dict on held-out train ELF binaries (4KB chunks)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        idx = 0
        for raw in train_bytes_list:
            step = max(4096, len(raw) // 250)
            for off in range(0, len(raw) - 4096, step):
                (td / f"s_{idx:05d}.bin").write_bytes(raw[off : off + 4096])
                idx += 1
        zdict = td / "elf.dict"
        subprocess.run(
            ["zstd", "--train", "--maxdict=112640", "-q", "-o", str(zdict)]
            + [str(p) for p in sorted(td.glob("s_*.bin"))],
            check=True,
        )

        out = {}
        for name, raw in test_data.items():
            raw_len = len(raw)
            entry = {"raw_bytes": raw_len}
            for bsz, lbl in [(4096, "4KB"), (raw_len, "full")]:
                blks = [raw[i : i + bsz] for i in range(0, raw_len, bsz)] if bsz < raw_len else [raw]
                gz = sum(len(subprocess.check_output(["gzip", "-9", "-c"], input=b)) for b in blks)
                zs = sum(len(subprocess.check_output(["zstd", "-19", "-c", "-q"], input=b)) for b in blks)
                zd = sum(
                    len(subprocess.check_output(["zstd", "-19", "-D", str(zdict), "-c", "-q"], input=b))
                    for b in blks
                )
                entry[lbl] = {
                    "gzip_9_bpb": gz * 8.0 / raw_len,
                    "zstd_19_bpb": zs * 8.0 / raw_len,
                    "zstd_19_dict_bpb": zd * 8.0 / raw_len,
                }
            out[name] = entry
        return out


def eval_byte_model(model, byte_tok_tensor: torch.Tensor, bos_id: int, raw: bytes, block_size: int = 4096, ctx: int = 2048):
    """Exact 256-way byte-level offline compression with arithmetic coding."""
    model.eval()
    raw_len = len(raw)
    blocks = [raw[i : i + block_size] for i in range(0, raw_len, block_size)] if block_size < raw_len else [raw]

    total_ac_bytes = 0
    total_hdr_bytes = 0
    total_bits = 0.0
    rem = TOTAL_FREQ - 256
    t0 = time.perf_counter()

    with torch.inference_mode():
        for blk in blocks:
            b_arr = np.frombuffer(blk, dtype=np.uint8)
            toks = byte_tok_tensor[torch.from_numpy(b_arr.astype(np.int64)).to(model.device)]
            tgts_byte = torch.from_numpy(b_arr.astype(np.int64)).to(model.device)
            lo_parts, hi_parts = [], []
            pos = 0
            while pos < len(b_arr):
                sub_tok = toks[pos : min(pos + ctx, len(b_arr))]
                sub_byte = tgts_byte[pos : min(pos + ctx, len(b_arr))]
                inp = torch.cat([torch.tensor([bos_id], device=model.device, dtype=torch.long), sub_tok[:-1]]).unsqueeze(0)
                hidden = model.model(inp, use_cache=False).last_hidden_state[0]
                # Restrict lm_head to just the 256 byte token rows!
                W_bytes = model.lm_head.weight[byte_tok_tensor]  # [256, d]
                logits_256 = F.linear(hidden, W_bytes).to(torch.float32)  # [T, 256]
                probs = torch.softmax(logits_256, dim=-1)
                row_idx = torch.arange(len(sub_byte), device=model.device)
                p_tgt = probs[row_idx, sub_byte].clamp_min(1e-38)
                total_bits += float((-torch.log2(p_tgt)).sum().item())

                cum = torch.cumsum(probs, dim=-1, dtype=torch.float32).clamp_(0.0, 1.0)
                cum[:, -1] = 1.0
                hi_cum = cum[row_idx, sub_byte]
                lo_cum = cum[row_idx, (sub_byte - 1).clamp_min(0)]
                lo_f = torch.where(
                    sub_byte == 0,
                    torch.zeros_like(sub_byte),
                    sub_byte + torch.floor(lo_cum.to(torch.float64) * rem + 0.5).to(torch.int64),
                )
                hi_f = (sub_byte + 1) + torch.floor(hi_cum.to(torch.float64) * rem + 0.5).to(torch.int64)
                lo_parts.append(lo_f.cpu().numpy().astype(np.uint32))
                hi_parts.append(hi_f.cpu().numpy().astype(np.uint32))
                pos += len(sub_byte)

            comp = encode_intervals(np.concatenate(lo_parts), np.concatenate(hi_parts))
            total_ac_bytes += len(comp)
            total_hdr_bytes += 4

    dt = time.perf_counter() - t0
    tot_b = total_ac_bytes + total_hdr_bytes
    return {
        "block_size": block_size,
        "ctx": ctx,
        "ac_bpb": tot_b * 8.0 / raw_len,
        "shannon_bpb": total_bits / raw_len,
        "elapsed_sec": dt,
        "kb_per_sec": (raw_len / 1024.0) / max(1e-6, dt),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-test-bytes", type=int, default=131072, help="128 KB per held-out ELF binary")
    parser.add_argument("--gpu-mem-fraction", type=float, default=0.18)
    parser.add_argument("--out", default=str(RESULTS_DIR / "binary_finetune.json"))
    args = parser.parse_args()

    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    print(f"[MemCap] GPU fraction={args.gpu_mem_fraction:.2f}", flush=True)

    train_bytes_list = [Path(p).read_bytes() for p in TRAIN_BINS]
    train_concat = b"".join(train_bytes_list)
    test_data = {k: Path(v).read_bytes()[: args.max_test_bytes] for k, v in TEST_BINS.items()}

    print("=== Computing classical baselines on held-out ARM64 ELF binaries ===", flush=True)
    classical = classical_binary_baselines(test_data, train_bytes_list)
    for k, v in classical.items():
        print(
            f"  {k:<12} 4KB: gzip={v['4KB']['gzip_9_bpb']:.3f} zstd={v['4KB']['zstd_19_bpb']:.3f} "
            f"zstd+D={v['4KB']['zstd_19_dict_bpb']:.3f} | full: zstd={v['full']['zstd_19_bpb']:.3f}",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    bos_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    byte_tok_ids = get_byte_token_ids(tokenizer)
    byte_tok_tensor = torch.tensor(byte_tok_ids, dtype=torch.long, device=model.device)

    results = {"model": args.model, "classical": classical, "zero_shot": {}, "lora_adapted": {}, "train_log": []}

    print("\n=== Zero-shot Qwen3-0.6B-Base (256-byte head) on held-out ELF binaries ===", flush=True)
    for k, raw in test_data.items():
        r4 = eval_byte_model(model, byte_tok_tensor, bos_id, raw, block_size=4096, ctx=2048)
        results["zero_shot"][k] = {"4KB": r4}
        print(f"  {k:<12} 4KB zero-shot: bpb={r4['ac_bpb']:.4f} ({r4['elapsed_sec']:.1f}s)", flush=True)

    # Inject LoRA and also allow the 256 byte embeddings / byte lm_head delta via LoRA
    replaced, trainable = inject_lora(model, r=args.lora_r, alpha=args.lora_r * 2.0)
    # Also train a small 256-row byte bias on the 256-way output projection
    byte_bias = nn.Parameter(torch.zeros(256, device=model.device, dtype=torch.float32))
    print(f"\n=== LoRA Fine-Tuning on ELF binaries ({replaced} modules, {trainable/1e6:.2f}M trainable params, {args.steps} steps) ===", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + [byte_bias], lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(42)
    train_arr = np.frombuffer(train_concat, dtype=np.uint8)
    max_off = len(train_arr) - args.seq_len - 1
    model.train()
    t_train = time.perf_counter()

    for step in range(1, args.steps + 1):
        offs = rng.integers(0, max_off, size=args.batch_size)
        batch_bytes = np.stack([train_arr[o : o + args.seq_len] for o in offs])  # [B, L]
        b_t = torch.from_numpy(batch_bytes.astype(np.int64)).to(model.device)
        tok_in = byte_tok_tensor[b_t[:, :-1]]
        bos_col = torch.full((args.batch_size, 1), bos_id, dtype=torch.long, device=model.device)
        inp = torch.cat([bos_col, tok_in], dim=1)  # [B, L]

        opt.zero_grad(set_to_none=True)
        hidden = model.model(inp, use_cache=False).last_hidden_state  # [B, L, d]
        W_bytes = model.lm_head.weight[byte_tok_tensor]  # [256, d]
        logits_256 = F.linear(hidden, W_bytes).float() + byte_bias
        loss = F.cross_entropy(logits_256.reshape(-1, 256), b_t.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad] + [byte_bias], 1.0)
        opt.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            bpb_step = float(loss.item() / math.log(2.0))
            results["train_log"].append({"step": step, "train_bpb": bpb_step, "elapsed_sec": time.perf_counter() - t_train})
            print(f"  step {step:3d}/{args.steps} | train_bpb={bpb_step:.4f} | elapsed={time.perf_counter()-t_train:.1f}s", flush=True)

    train_elapsed = time.perf_counter() - t_train
    results["lora_params"] = trainable + 256
    results["train_elapsed_sec"] = train_elapsed

    print("\n=== Post-LoRA Qwen3-0.6B-Base on held-out ELF binaries ===", flush=True)
    # Evaluate with byte_bias folded into evaluation
    model.eval()
    for k, raw in test_data.items():
        # Include byte_bias during eval
        raw_len = len(raw)
        blocks = [raw[i : i + 4096] for i in range(0, raw_len, 4096)]
        total_ac, total_hdr, total_bits = 0, 0, 0.0
        rem = TOTAL_FREQ - 256
        t0 = time.perf_counter()
        with torch.inference_mode():
            for blk in blocks:
                b_arr = np.frombuffer(blk, dtype=np.uint8)
                toks = byte_tok_tensor[torch.from_numpy(b_arr.astype(np.int64)).to(model.device)]
                tgts_byte = torch.from_numpy(b_arr.astype(np.int64)).to(model.device)
                lo_parts, hi_parts = [], []
                pos = 0
                while pos < len(b_arr):
                    sub_tok = toks[pos : min(pos + 2048, len(b_arr))]
                    sub_byte = tgts_byte[pos : min(pos + 2048, len(b_arr))]
                    inp = torch.cat([torch.tensor([bos_id], device=model.device), sub_tok[:-1]]).unsqueeze(0)
                    hidden = model.model(inp, use_cache=False).last_hidden_state[0]
                    W_bytes = model.lm_head.weight[byte_tok_tensor]
                    logits_256 = F.linear(hidden, W_bytes).float() + byte_bias
                    probs = torch.softmax(logits_256, dim=-1)
                    row_idx = torch.arange(len(sub_byte), device=model.device)
                    p_tgt = probs[row_idx, sub_byte].clamp_min(1e-38)
                    total_bits += float((-torch.log2(p_tgt)).sum().item())
                    cum = torch.cumsum(probs, dim=-1, dtype=torch.float32).clamp_(0.0, 1.0)
                    cum[:, -1] = 1.0
                    hi_cum = cum[row_idx, sub_byte]
                    lo_cum = cum[row_idx, (sub_byte - 1).clamp_min(0)]
                    lo_f = torch.where(sub_byte == 0, torch.zeros_like(sub_byte), sub_byte + torch.floor(lo_cum.to(torch.float64) * rem + 0.5).to(torch.int64))
                    hi_f = (sub_byte + 1) + torch.floor(hi_cum.to(torch.float64) * rem + 0.5).to(torch.int64)
                    lo_parts.append(lo_f.cpu().numpy().astype(np.uint32))
                    hi_parts.append(hi_f.cpu().numpy().astype(np.uint32))
                    pos += len(sub_byte)
                comp = encode_intervals(np.concatenate(lo_parts), np.concatenate(hi_parts))
                total_ac += len(comp)
                total_hdr += 4
        dt = time.perf_counter() - t0
        r4_ft = {
            "block_size": 4096,
            "ctx": 2048,
            "ac_bpb": (total_ac + total_hdr) * 8.0 / raw_len,
            "shannon_bpb": total_bits / raw_len,
            "elapsed_sec": dt,
        }
        results["lora_adapted"][k] = {"4KB": r4_ft}
        zs = results["zero_shot"][k]["4KB"]["ac_bpb"]
        print(
            f"  {k:<12} 4KB LoRA: bpb={r4_ft['ac_bpb']:.4f} (was {zs:.4f} zero-shot, "
            f"zstd={classical[k]['4KB']['zstd_19_bpb']:.4f}, zstd+D={classical[k]['4KB']['zstd_19_dict_bpb']:.4f})",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved binary fine-tune results to {out_path}")


if __name__ == "__main__":
    main()
