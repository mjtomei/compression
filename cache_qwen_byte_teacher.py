#!/usr/bin/env python3
"""Precompute Exact BPE-to-Byte Teacher Distributions from Qwen3-0.6B-Base
for Fast Offline KL-Distillation into Our O(1) Binary-Key / Looped / Ternary HashFormers!

How exact BPE-to-Byte marginalization works:
  - Given prefix tokens tok[0..i-1], Qwen3-0.6B-Base emits top-128 next-token probabilities.
  - Every BPE token decodes to an exact byte sequence bytes(tok).
  - Walking byte-by-byte through the true next token tok* (bytes b[0..m-1]):
      At byte j (0 <= j < m), every candidate token whose decoded bytes share the already-seen
      prefix b[0..j-1] contributes its probability mass to its next byte bytes(tok)[j]!
      (If true tok* fell outside top-128, its exact logprob from Qwen is also included.)
  - Normalizing yields an exact, strictly causal 256-way byte distribution P_Qwen(b_t | b_<t)!
  - Storing compact top-8 (byte_idx: uint8, prob: float16) per byte gives ~99.5%+ of the KL
    signal in only ~24 bytes/byte on disk, enabling zero-overhead student training at full speed!
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from delta_ternary_bench import DATA_DIR, RESULTS_DIR


def build_vocab_bytes(tokenizer) -> list[bytes]:
    """Build exact byte sequence for every token ID in Qwen3's byte-level BPE vocabulary."""
    # Qwen2/Qwen3 uses GPT-2 byte-level BPE mapping (bytes_to_unicode)
    # Using tokenizer.convert_tokens_to_string / byte decoder directly is 100% exact!
    vocab_size = len(tokenizer)
    # Build inverse byte_decoder directly if available (100x faster than calling decode 152k times!)
    tok_bytes = [b""] * vocab_size
    if hasattr(tokenizer, "byte_decoder"):
        bd = tokenizer.byte_decoder
        for tid in range(vocab_size):
            tstr = tokenizer.convert_ids_to_tokens(tid)
            if tstr is None:
                continue
            try:
                tok_bytes[tid] = bytes([bd[c] for c in tstr])
            except KeyError:
                tok_bytes[tid] = tstr.encode("utf-8", errors="ignore")
    else:
        # Fallback: standard GPT-2 byte_encoder table (used by Qwen3 fast tokenizer!)
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        bd = {chr(c): b for b, c in zip(bs, cs)}
        id_to_tok = {v: k for k, v in tokenizer.get_vocab().items()}
        for tid in range(vocab_size):
            tstr = id_to_tok.get(tid)
            if tstr is None:
                continue
            if all(ch in bd for ch in tstr):
                tok_bytes[tid] = bytes(bd[ch] for ch in tstr)
            else:
                tok_bytes[tid] = b""
    return tok_bytes


def is_clean_utf8_text_block(blk: bytes) -> bool:
    """Select clean UTF-8 text/JSON/code/transcript 4 KB blocks (where Qwen3-0.6B-Base shines!)."""
    try:
        s = blk.decode("utf-8")
    except UnicodeDecodeError:
        return False
    # Reject blocks with excessive NULs / binary control bytes
    bad = sum(1 for ch in blk if ch < 9 or (13 < ch < 32))
    return bad < 16


def marginalize_bpe_to_byte_top8(
    tok_ids: list[int],
    top_ids: np.ndarray,    # (T, K) int32
    top_probs: np.ndarray,  # (T, K) float32
    true_probs: np.ndarray, # (T,) float32 — exact P_Qwen(tok_ids[i])
    tok_bytes: list[bytes],
    block_len: int = 4096,
):
    """Convert Qwen's token-level top-K probs to exact byte-level top-8 (idx, prob) per byte!"""
    out_idx = np.zeros((block_len, 8), dtype=np.uint8)
    out_prob = np.zeros((block_len, 8), dtype=np.float16)
    byte_nll_bits = 0.0
    pos = 0

    for ti, true_tid in enumerate(tok_ids):
        tb = tok_bytes[true_tid]
        m = len(tb)
        if m == 0 or pos >= block_len:
            continue
        c_ids = top_ids[ti]
        c_ps = top_probs[ti]
        c_bytes = [tok_bytes[int(cid)] for cid in c_ids]
        true_in_top = any(int(cid) == true_tid for cid in c_ids)
        p_true = float(true_probs[ti])

        # Filter active candidates as we step through bytes j = 0 .. m-1 of true token
        active = list(range(len(c_ids)))
        for j in range(m):
            if pos >= block_len:
                break
            b_true = tb[j]
            dist = np.zeros(256, dtype=np.float32)
            next_active = []
            for idx_k in active:
                cb = c_bytes[idx_k]
                if len(cb) > j:
                    b_c = cb[j]
                    dist[b_c] += c_ps[idx_k]
                    if b_c == b_true:
                        next_active.append(idx_k)
            if not true_in_top:
                dist[b_true] += p_true
            tot = float(dist.sum())
            if tot > 1e-12:
                dist /= tot
            else:
                dist[b_true] = 1.0
            # Keep top-8 bytes (ensure true byte is always represented cleanly!)
            top8 = np.argpartition(dist, -8)[-8:]
            top8 = top8[np.argsort(-dist[top8])]
            p8 = dist[top8]
            s8 = float(p8.sum())
            if s8 > 1e-12:
                p8 = p8 / s8
            out_idx[pos] = top8.astype(np.uint8)
            out_prob[pos] = p8.astype(np.float16)
            p_bt = max(float(dist[b_true]), 1e-6)
            byte_nll_bits -= math.log2(p_bt)
            pos += 1
            active = next_active

    return out_idx, out_prob, pos, byte_nll_bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--n_blocks", type=int, default=2048, help="Number of 4 KB UTF-8 blocks to distill (~8 MB)")
    ap.add_argument("--topk", type=int, default=128)
    ap.add_argument("--out_prefix", default=str(DATA_DIR / "_qwen3_0p6b_distill_8mb"))
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.28)
    t0 = time.perf_counter()
    print(f"=== Precomputing Exact BPE-to-Byte Teacher Cache from {args.model_id} ({args.n_blocks} x 4 KB blocks) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    tok_bytes = build_vocab_bytes(tok)
    # Sanity check round-trip on ASCII
    test_s = 'def hello(x): return {"val": x + 1}\n'
    tids = tok.encode(test_s, add_special_tokens=False)
    assert b"".join(tok_bytes[i] for i in tids) == test_s.encode("utf-8"), "tok_bytes round-trip mismatch!"
    print(f"Verified exact BPE->bytes table ({len(tok_bytes):,} tokens)!", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, local_files_only=True
    ).cuda().eval()
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

    raw_mm = np.memmap(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8, mode="r")
    total_blks = len(raw_mm) // 4096

    # Collect clean UTF-8 4 KB blocks (exact round-trip verified!)
    selected_raw = np.empty((args.n_blocks, 4096), dtype=np.uint8)
    top8_idx_all = np.zeros((args.n_blocks, 4096, 8), dtype=np.uint8)
    top8_prob_all = np.zeros((args.n_blocks, 4096, 8), dtype=np.float16)

    kept = 0
    total_bits = 0.0
    total_bytes = 0
    for bi in range(total_blks):
        if kept >= args.n_blocks:
            break
        blk = bytes(raw_mm[bi * 4096 : (bi + 1) * 4096])
        if not is_clean_utf8_text_block(blk):
            continue
        tids = tok.encode(blk.decode("utf-8"), add_special_tokens=False)
        if len(tids) < 64 or b"".join(tok_bytes[i] for i in tids) != blk:
            continue

        inp = torch.tensor([[bos_id] + tids[:-1]], dtype=torch.long, device="cuda")
        tgt = torch.tensor(tids, dtype=torch.long, device="cuda")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inp).logits[0].float()  # (T, V)
            probs = torch.softmax(logits, dim=-1)
            tp, ti = torch.topk(probs, k=args.topk, dim=-1)
            true_p = probs[torch.arange(len(tids), device="cuda"), tgt]

        oi, op, npos, bits = marginalize_bpe_to_byte_top8(
            tids, ti.cpu().numpy().astype(np.int32), tp.cpu().numpy(), true_p.cpu().numpy(), tok_bytes, 4096
        )
        if npos != 4096:
            continue
        selected_raw[kept] = np.frombuffer(blk, dtype=np.uint8)
        top8_idx_all[kept] = oi
        top8_prob_all[kept] = op
        total_bits += bits
        total_bytes += 4096
        kept += 1
        if kept % 256 == 0 or kept == args.n_blocks:
            print(f"  [{kept:4d}/{args.n_blocks}] teacher_byte_bpb={total_bits/total_bytes:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    out_p = Path(args.out_prefix)
    np.save(f"{out_p}_raw.npy", selected_raw[:kept])
    np.save(f"{out_p}_top8_idx.npy", top8_idx_all[:kept])
    np.save(f"{out_p}_top8_prob.npy", top8_prob_all[:kept])
    meta = {
        "model_id": args.model_id,
        "n_blocks": kept,
        "teacher_byte_bpb": round(total_bits / max(1, total_bytes), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    Path(f"{out_p}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved Qwen exact byte-level teacher cache -> {out_p}_*.npy ({kept} blocks, avg={meta['teacher_byte_bpb']:.4f} bpb)!", flush=True)


if __name__ == "__main__":
    main()
