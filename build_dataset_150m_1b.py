#!/usr/bin/env python3
"""Build a 1.0B-token V=32,768 BPE dataset for 150M-0.6B long-context wafer-scale training.

Outputs in DATA_DIR (default: /home/matt/compression/data_150m_1b):
  - bpe32k.json          : V=32,768 byte-level BPE tokenizer (reusable bit-for-bit across machines/Colab!)
  - fw_val.bin           : 4.0M continuous held-out FineWeb-Edu tokens (supports 64K/131K streaming eval)
  - code_val.bin         : 4.0M continuous held-out CodeParrot-clean tokens (supports 64K/131K streaming eval)
  - train_l4096.bin      : ~900M tokens (blocks of 4096: ~65% FineWeb-Edu, ~32% Code, ~3% disjoint KV/Needle)
  - train_l16384.bin     : ~100M tokens (blocks of 16384: long-doc prioritized FW + Code + ~5% disjoint 16K KV/Needle)
  - meta.json            : exact counts & config
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("SCALE150M_DATA_DIR", "/home/matt/compression/data_150m_1b"))
VOCAB_SIZE = 32768
SEED = 42

# Target token budgets (override via env for fast smoke test if desired)
FW_VAL_TOKENS = int(os.environ.get("SCALE150M_FW_VAL", str(4_000_000)))
CD_VAL_TOKENS = int(os.environ.get("SCALE150M_CD_VAL", str(4_000_000)))
FW_TRAIN_4K_TOKENS = int(os.environ.get("SCALE150M_FW_4K", str(585_000_000)))
CD_TRAIN_4K_TOKENS = int(os.environ.get("SCALE150M_CD_4K", str(288_000_000)))
FW_TRAIN_16K_TOKENS = int(os.environ.get("SCALE150M_FW_16K", str(65_000_000)))
CD_TRAIN_16K_TOKENS = int(os.environ.get("SCALE150M_CD_16K", str(30_000_000)))

# Disjoint TRAIN keys/templates (100% zero overlap with EVAL_KEYS in exp_45m_f3_fullctx_4k.py!)
TRAIN_KEYS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mango", "nectar", "oscar", "papa",
    "quartz", "romeo", "sierra", "tango", "ultra", "victor", "whiskey", "xray",
    "yankee", "zulu", "amber", "basalt", "cedar", "dune", "ember", "flint",
    "granite", "harbor", "ivory", "jasper", "kelp", "lumen", "maple", "nickel",
    "opal", "pebble", "quiver", "ridge", "slate", "timber", "umber", "velvet",
]
TRAIN_STORE_TEMPLATES = [
    "\n[Entry] key={k} code={v}.\n",
    "\nRemember that record {k} has code={v}.\n",
    "\nAssign {k} value code={v}.\n",
]
TRAIN_QUERY_TEMPLATES = [
    "\nLookup {k} ->{v}",
    "\nRecall value for {k} ->{v}",
    "\nQuery {k} ->{v}",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_synthetic_kv_block(tok, hay_flat: np.ndarray, rng: random.Random,
                            seq_len: int, n_needles: int) -> np.ndarray:
    """Create a synthetic paraphrased long-range Needle/MQAR block (strictly TRAIN_KEYS)."""
    keys = rng.sample(TRAIN_KEYS, n_needles)
    vals = [f"{rng.randint(1000, 9999)}" for _ in range(n_needles)]
    # Pick target needle to query at end (or query all for MQAR)
    q_idx = rng.randrange(n_needles)
    q_str = rng.choice(TRAIN_QUERY_TEMPLATES).format(k=keys[q_idx], v=vals[q_idx])
    q_ids = tok.encode(q_str).ids
    need_body = seq_len - len(q_ids)

    # Pull contiguous haystack chunk from real FineWeb tokens
    max_start = max(1, len(hay_flat) - need_body - 16)
    start = rng.randint(0, max_start)
    hay = hay_flat[start : start + need_body].tolist()

    # Splice needles at spread-out positions across the full document (5%..85% depth)
    store_chunks = [
        tok.encode(rng.choice(TRAIN_STORE_TEMPLATES).format(k=k, v=v)).ids
        for k, v in zip(keys, vals)
    ]
    total_store = sum(len(c) for c in store_chunks)
    hay_keep = max(0, need_body - total_store)
    hay = hay[:hay_keep]

    # Place needles at stratified random depths
    positions = sorted(rng.sample(range(max(1, min(len(hay), max(64, int(len(hay) * 0.85))))), n_needles))
    pieces = []
    prev = 0
    for pos, ch in zip(positions, store_chunks):
        pieces.extend(hay[prev:pos])
        pieces.extend(ch)
        prev = pos
    pieces.extend(hay[prev:])
    out = pieces[:need_body] + q_ids
    if len(out) < seq_len:
        out.extend([0] * (seq_len - len(out)))
    return np.array(out[:seq_len], dtype=np.uint16)


def stream_and_encode(ds_iter, text_key: str, tok, eos: int,
                      target_tokens: int, min_chars: int = 400,
                      label: str = "stream") -> np.ndarray:
    """Stream HF dataset, encode in batches, return flat uint16 array of length >= target_tokens."""
    t0 = time.time()
    buf_texts = []
    chunks = []
    total = 0
    n_docs = 0
    next_log = max(10_000_000, target_tokens // 10)

    def flush():
        nonlocal total
        if not buf_texts:
            return
        ids_list = []
        for enc in tok.encode_batch(buf_texts):
            ids_list.extend(enc.ids)
            ids_list.append(eos)
        arr = np.array(ids_list, dtype=np.uint16)
        chunks.append(arr)
        total += len(arr)
        buf_texts.clear()

    for row in ds_iter:
        txt = row.get(text_key, "")
        if not txt or len(txt) < min_chars:
            continue
        buf_texts.append(txt)
        n_docs += 1
        if len(buf_texts) >= 2048:
            flush()
            if total >= next_log:
                log(f"  [{label}] {total/1e6:.1f}M / {target_tokens/1e6:.1f}M tok ({n_docs:,} docs, {time.time()-t0:.1f}s)")
                next_log += max(10_000_000, target_tokens // 10)
            if total >= target_tokens:
                break
    flush()
    out = np.concatenate(chunks, axis=0)[:target_tokens]
    log(f"  [{label}] DONE: {len(out)/1e6:.2f}M tok from {n_docs:,} docs in {time.time()-t0:.1f}s")
    return out


def build_dataset() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = DATA_DIR / "bpe32k.json"
    fw_val_path = DATA_DIR / "fw_val.bin"
    cd_val_path = DATA_DIR / "code_val.bin"
    tr4k_path = DATA_DIR / "train_l4096.bin"
    tr16k_path = DATA_DIR / "train_l16384.bin"
    meta_path = DATA_DIR / "meta.json"

    if all(p.exists() for p in (tok_path, fw_val_path, cd_val_path, tr4k_path, tr16k_path, meta_path)):
        log(f"Dataset already complete in {DATA_DIR}! Meta: {meta_path.read_text().strip()}")
        return

    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    t_all = time.time()
    # 1. Load existing bpe32k.json if uploaded (e.g. on Colab) OR train it fresh
    if tok_path.exists():
        log(f"Using existing tokenizer {tok_path}")
        tok = Tokenizer.from_file(str(tok_path))
    else:
        log(f"Training V={VOCAB_SIZE} Byte-Level BPE tokenizer on 40K FineWeb-Edu + 20K CodeParrot docs...")
        t0 = time.time()
        sample_texts = []
        for i, row in enumerate(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)):
            if len(row["text"]) >= 400:
                sample_texts.append(row["text"])
            if len(sample_texts) >= 40000:
                break
        n_fw_s = len(sample_texts)
        for row in load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True):
            if len(row["content"]) >= 400:
                sample_texts.append(row["content"])
            if len(sample_texts) >= n_fw_s + 20000:
                break
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=2,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(sample_texts, trainer=trainer)
        tok.save(str(tok_path))
        del sample_texts
        log(f"Saved V={VOCAB_SIZE} tokenizer -> {tok_path} in {time.time()-t0:.1f}s")

    eos = tok.token_to_id("<|endoftext|>")
    assert eos is not None

    # 2. Stream FineWeb-Edu: Val (4M) + Train-4K (585M) + Long-Doc Train-16K (65M, min 16K chars!)
    log("Streaming FineWeb-Edu (sample-10BT)...")
    fw_iter = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    fw_val = stream_and_encode(fw_iter, "text", tok, eos, FW_VAL_TOKENS, min_chars=800, label="fw_val")
    fw_val.tofile(fw_val_path)

    fw_4k = stream_and_encode(fw_iter, "text", tok, eos, FW_TRAIN_4K_TOKENS, min_chars=400, label="fw_4k")
    # Prioritize genuine long docs (>= 16,000 chars ~ 4K+ tokens) for the 16K context-extension split
    fw_16k = stream_and_encode(fw_iter, "text", tok, eos, FW_TRAIN_16K_TOKENS, min_chars=16000, label="fw_16k_long")

    # 3. Stream CodeParrot-Clean: Val (4M) + Train-4K (288M) + Long-File Train-16K (30M, min 12K chars!)
    log("Streaming CodeParrot-Clean (full train)...")
    cd_iter = iter(load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True))
    cd_val = stream_and_encode(cd_iter, "content", tok, eos, CD_VAL_TOKENS, min_chars=800, label="code_val")
    cd_val.tofile(cd_val_path)

    cd_4k = stream_and_encode(cd_iter, "content", tok, eos, CD_TRAIN_4K_TOKENS, min_chars=400, label="code_4k")
    cd_16k = stream_and_encode(cd_iter, "content", tok, eos, CD_TRAIN_16K_TOKENS, min_chars=12000, label="code_16k_long")

    # 4. Assemble shuffled L=4096 blocks + 3% synthetic KV/Needle blocks
    log("Assembling shuffled L=4096 training blocks + 3% synthetic KV blocks...")
    rng = random.Random(SEED)
    n_fw4 = len(fw_4k) // 4096
    n_cd4 = len(cd_4k) // 4096
    n_syn4 = max(128, int(round(0.03 * (n_fw4 + n_cd4))))
    syn4 = np.stack([
        make_synthetic_kv_block(tok, fw_4k, rng, seq_len=4096, n_needles=rng.choice([1, 2, 4, 8]))
        for _ in range(n_syn4)
    ], axis=0)
    blks4 = np.concatenate([
        fw_4k[: n_fw4 * 4096].reshape(n_fw4, 4096),
        cd_4k[: n_cd4 * 4096].reshape(n_cd4, 4096),
        syn4,
    ], axis=0)
    np.random.default_rng(SEED).shuffle(blks4, axis=0)
    blks4.tofile(tr4k_path)
    n_tr4_tok = int(blks4.size)
    del blks4, syn4, cd_4k

    # 5. Assemble shuffled L=16,384 context-extension blocks + 5% synthetic 16K KV/Needle blocks
    log("Assembling shuffled L=16,384 context-extension blocks + 5% synthetic 16K KV blocks...")
    n_fw16 = len(fw_16k) // 16384
    n_cd16 = len(cd_16k) // 16384
    n_syn16 = max(32, int(round(0.05 * (n_fw16 + n_cd16))))
    syn16 = np.stack([
        make_synthetic_kv_block(tok, fw_16k, rng, seq_len=16384, n_needles=rng.choice([1, 2, 4, 8]))
        for _ in range(n_syn16)
    ], axis=0)
    blks16 = np.concatenate([
        fw_16k[: n_fw16 * 16384].reshape(n_fw16, 16384),
        cd_16k[: n_cd16 * 16384].reshape(n_cd16, 16384),
        syn16,
    ], axis=0)
    np.random.default_rng(SEED + 1).shuffle(blks16, axis=0)
    blks16.tofile(tr16k_path)
    n_tr16_tok = int(blks16.size)
    del blks16, syn16, fw_4k, fw_16k, cd_16k

    meta = {
        "vocab_size": VOCAB_SIZE,
        "seed": SEED,
        "fw_val_tokens": int(len(fw_val)),
        "code_val_tokens": int(len(cd_val)),
        "train_l4096_tokens": n_tr4_tok,
        "train_l4096_blocks": n_tr4_tok // 4096,
        "train_l4096_syn_blocks": n_syn4,
        "train_l16384_tokens": n_tr16_tok,
        "train_l16384_blocks": n_tr16_tok // 16384,
        "train_l16384_syn_blocks": n_syn16,
        "total_unique_train_tokens": n_tr4_tok + n_tr16_tok,
        "build_sec": round(time.time() - t_all, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    log(f"ALL DONE in {meta['build_sec']}s! Total unique train tokens = {meta['total_unique_train_tokens']/1e6:.1f}M")
    log(json.dumps(meta, indent=2))


if __name__ == "__main__":
    build_dataset()
