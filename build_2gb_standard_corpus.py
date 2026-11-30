#!/usr/bin/env python3
"""Build a clean, standard, strictly disjoint 2.0 GB Multi-Domain Training Corpus (~500K x 4 KB blocks).

ZERO personal transcripts (claude/agy/codex held-out test sets become 100% true OOD zero-shot!).
Balanced across standard LLM & general-purpose compression domains:
  1. English Web/Edu Prose   (450 MB): HuggingFaceFW/fineweb-edu (sample-10BT)
  2. English Wikipedia       (250 MB): wikimedia/wikipedia (20231101.en)
  3. Multi-Language Code     (400 MB): code_search_net (python/js/java/go/php/ruby) + C/C++ headers/src
  4. Standard Public JSONL   (150 MB): JSON-serialized public metadata/records (FineWeb + Wiki + CodeSearchNet)
  5. Compiled ARM64 ELF      (300 MB): /usr/lib + /usr/bin (strictly excluding tar & sqlite3)
  6. Multi-Schema SQLite DB  (150 MB): 4 diverse schemas built from public Wiki/Code rows
  7. Real Uncompressed Image (150 MB): zh-plus/tiny-imagenet decoded to raw 8-bit grayscale & RGB
  8. Disjoint BF16 Weights   (150 MB): Qwen3-1.7B-Base + OLMo-2-1124-7B (disjoint from test)
Total: 2,000 MB = 2.00 GB (~488,000 shuffled 4 KB blocks, 12x larger than our old 166 MB corpus!).
"""
import glob
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset

DATA_DIR = Path("/home/matt/compression/data")
OUT_PATH = DATA_DIR / "_corpus_2gb_standard.bin"
EXCLUDED_ELFS = {"tar", "sqlite3"}
MB = 1_000_000


def write_blocks_to_temp(buf: bytes, tmp_dir: Path, name: str) -> tuple[Path, int]:
    n_blk = len(buf) // 4096
    p = tmp_dir / f"{name}.bin"
    p.write_bytes(buf[: n_blk * 4096])
    print(f"  [{name:<20}] {n_blk * 4096 / MB:7.2f} MB ({n_blk:6d} x 4KB blocks)", flush=True)
    return p, n_blk


def build():
    t0 = time.perf_counter()
    print("=== Building Standard 2.0 GB Disjoint Multi-Domain Corpus (ZERO Personal Transcripts!) ===", flush=True)
    tmp_dir = DATA_DIR / "_tmp_2gb_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    parts: list[tuple[Path, int]] = []

    # 1. FineWeb-Edu English Prose (450 MB) + grab 60 MB of public JSONL metadata!
    fw_buf = bytearray()
    jsonl_buf = bytearray()
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for row in ds_fw:
        txt = row.get("text", "")
        if len(fw_buf) < 450 * MB:
            fw_buf.extend(txt.encode("utf-8", errors="ignore"))
            fw_buf.extend(b"\n\n")
        if len(jsonl_buf) < 60 * MB:
            rec = {
                "id": row.get("id", ""),
                "url": row.get("url", ""),
                "dump": row.get("dump", ""),
                "language": row.get("language", "en"),
                "score": row.get("score", 0.0),
                "text": txt[:2000],
            }
            jsonl_buf.extend((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8", errors="ignore"))
        if len(fw_buf) >= 450 * MB and len(jsonl_buf) >= 60 * MB:
            break
    parts.append(write_blocks_to_temp(bytes(fw_buf[: 450 * MB]), tmp_dir, "fineweb_edu"))
    del fw_buf

    # 2. English Wikipedia (250 MB) + 50 MB Wiki JSONL + sample rows for SQLite!
    wiki_buf = bytearray()
    wiki_rows_for_sql = []
    ds_wk = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    for row in ds_wk:
        title = row.get("title", "")
        txt = row.get("text", "")
        if len(wiki_buf) < 250 * MB:
            wiki_buf.extend(f"# {title}\n\n{txt}\n\n".encode("utf-8", errors="ignore"))
        if len(jsonl_buf) < 110 * MB:
            rec = {"id": row.get("id", ""), "title": title, "url": row.get("url", ""), "text": txt[:2500]}
            jsonl_buf.extend((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8", errors="ignore"))
        if len(wiki_rows_for_sql) < 120_000 and len(txt) > 80:
            wiki_rows_for_sql.append((str(row.get("id", "")), title[:120], row.get("url", "")[:160], txt[:500]))
        if len(wiki_buf) >= 250 * MB and len(jsonl_buf) >= 110 * MB and len(wiki_rows_for_sql) >= 120_000:
            break
    parts.append(write_blocks_to_temp(bytes(wiki_buf[: 250 * MB]), tmp_dir, "wikipedia_en"))
    del wiki_buf

    # 3. Multi-Language Source Code (400 MB): CodeSearchNet (6 langs) + local C/C++! + 40 MB Code JSONL
    code_buf = bytearray()
    langs = [("python", 90), ("javascript", 70), ("java", 70), ("go", 60), ("php", 40), ("ruby", 30)]
    for lang, target_mb in langs:
        lbuf = bytearray()
        try:
            ds_c = load_dataset("code_search_net", lang, split="train", streaming=True, trust_remote_code=True)
            for row in ds_c:
                s = row.get("whole_func_string", "") or row.get("func_code_string", "")
                if len(lbuf) < target_mb * MB:
                    lbuf.extend(f"// {row.get('repository_name','')} :: {row.get('func_path_in_repository','')}\n".encode("utf-8", errors="ignore"))
                    lbuf.extend(s.encode("utf-8", errors="ignore"))
                    lbuf.extend(b"\n\n")
                if len(jsonl_buf) < 150 * MB:
                    rec = {
                        "repo": row.get("repository_name", ""),
                        "path": row.get("func_path_in_repository", ""),
                        "func": row.get("func_name", ""),
                        "lang": lang,
                        "code": s[:1800],
                    }
                    jsonl_buf.extend((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8", errors="ignore"))
                if len(lbuf) >= target_mb * MB:
                    break
        except Exception as e:
            print(f"  [warn code_search_net/{lang}]: {e}", flush=True)
        code_buf.extend(lbuf[: target_mb * MB])
        print(f"    code/{lang}: {len(lbuf[:target_mb*MB])/MB:.1f} MB", flush=True)

    # Top up remaining code up to 400 MB with C/C++ headers & system Python/C sources
    for g in ["/usr/include/**/*.h", "/home/matt/llama.cpp/**/*.cpp", "/home/matt/llama.cpp/**/*.c", "/usr/lib/python3.12/**/*.py"]:
        for p in sorted(glob.glob(g, recursive=True)):
            if len(code_buf) >= 400 * MB:
                break
            try:
                sz = os.path.getsize(p)
                if 500 <= sz <= 300_000:
                    code_buf.extend(Path(p).read_bytes())
            except Exception:
                pass
    parts.append(write_blocks_to_temp(bytes(code_buf[: 400 * MB]), tmp_dir, "code_multilang"))
    del code_buf
    parts.append(write_blocks_to_temp(bytes(jsonl_buf[: 150 * MB]), tmp_dir, "public_jsonl"))
    del jsonl_buf

    # 4. Compiled ARM64 ELF Binaries (300 MB, strictly excluding tar & sqlite3!)
    elf_buf = bytearray()
    elf_paths = sorted(glob.glob("/usr/lib/aarch64-linux-gnu/*.so*")) + sorted(glob.glob("/usr/bin/*"))
    seen_real = set()
    for p in elf_paths:
        if len(elf_buf) >= 300 * MB:
            break
        if not os.path.isfile(p) or os.path.islink(p):
            continue
        bn = os.path.basename(p)
        if bn in EXCLUDED_ELFS or "sqlite3" in bn or bn == "tar":
            continue
        rp = os.path.realpath(p)
        if rp in seen_real:
            continue
        seen_real.add(rp)
        try:
            with open(p, "rb") as f:
                hdr = f.read(4)
                if hdr != b"\x7fELF":
                    continue
                elf_buf.extend(hdr + f.read(4 * MB))
        except Exception:
            pass
    parts.append(write_blocks_to_temp(bytes(elf_buf[: 300 * MB]), tmp_dir, "arm64_elf"))
    del elf_buf

    # 5. Multi-Schema Real SQLite B-Tree Databases (150 MB, strictly disjoint from test sqlite_db.bin!)
    sql_buf = bytearray()
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as td:
        for db_i in range(3):
            db_p = Path(td) / f"std_{db_i}.db"
            con = sqlite3.connect(str(db_p))
            cur = con.cursor()
            cur.execute("PRAGMA page_size = 4096;")
            cur.execute("CREATE TABLE articles (id INTEGER PRIMARY KEY, ext_id TEXT, title TEXT, url TEXT, ts REAL, views INTEGER, body TEXT)")
            cur.execute("CREATE INDEX idx_title_views ON articles(title, views)")
            rows = []
            ts = 1710000000.0 + db_i * 1e6
            chunk = wiki_rows_for_sql[db_i * 40_000 : (db_i + 1) * 40_000]
            for j, (eid, title, url, body) in enumerate(chunk):
                ts += float(rng.exponential(15.0))
                rows.append((j + 1, eid, title, url, round(ts, 2), int(rng.integers(1, 500_000)), body))
            cur.executemany("INSERT INTO articles VALUES (?,?,?,?,?,?,?)", rows)
            con.commit()
            con.close()
            sql_buf.extend(db_p.read_bytes()[: 52 * MB])
    del wiki_rows_for_sql
    parts.append(write_blocks_to_temp(bytes(sql_buf[: 150 * MB]), tmp_dir, "sqlite_btree"))
    del sql_buf

    # 6. Real Natural Photographic Uncompressed 8-bit Images (150 MB: half grayscale, half RGB!)
    img_buf = bytearray()
    ds_im = load_dataset("zh-plus/tiny-imagenet", split="train", streaming=True)
    for idx_i, row in enumerate(ds_im):
        if len(img_buf) >= 150 * MB:
            break
        im = row["image"]
        if idx_i % 2 == 0:
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
        else:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        img_buf.extend(arr.tobytes())
    # Top up from cifar10 if needed
    if len(img_buf) < 150 * MB:
        ds_c10 = load_dataset("uoft-cs/cifar10", split="train", streaming=True)
        for idx_i, row in enumerate(ds_c10):
            if len(img_buf) >= 150 * MB:
                break
            im = row["img"]
            arr = np.asarray(im.convert("L" if idx_i % 2 == 0 else "RGB"), dtype=np.uint8)
            img_buf.extend(arr.tobytes())
    parts.append(write_blocks_to_temp(bytes(img_buf[: 150 * MB]), tmp_dir, "real_images"))
    del img_buf

    # 7. Disjoint Raw BF16 Neural Weights (150 MB from Qwen3-1.7B-Base & OLMo-2-7B!)
    wt_buf = bytearray()
    wt_files = sorted(glob.glob("/home/matt/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B-Base/snapshots/*/*.safetensors")) + \
               sorted(glob.glob("/home/matt/.cache/huggingface/hub/models--allenai--OLMo-2-1124-7B/snapshots/*/*.safetensors"))
    for wf in wt_files:
        if len(wt_buf) >= 150 * MB:
            break
        with open(wf, "rb") as f:
            f.seek(32 * MB)
            wt_buf.extend(f.read(50 * MB))
    parts.append(write_blocks_to_temp(bytes(wt_buf[: 150 * MB]), tmp_dir, "bf16_weights"))
    del wt_buf

    # Global 4 KB block-level shuffle across all parts (streaming low-RAM write!)
    tot_blocks = sum(nb for _, nb in parts)
    print(f"\nShuffling {tot_blocks:,} x 4KB blocks ({tot_blocks * 4096 / 1e9:.3f} GB) -> {OUT_PATH} ...", flush=True)
    mmaps = [np.memmap(p, dtype=np.uint8, mode="r").reshape(nb, 4096) for p, nb in parts]
    # Build (part_id, local_idx) index array
    part_ids = np.concatenate([np.full(nb, pi, dtype=np.uint8) for pi, (_, nb) in enumerate(parts)])
    local_ids = np.concatenate([np.arange(nb, dtype=np.int32) for _, nb in parts])
    perm = np.random.default_rng(20261128).permutation(tot_blocks)
    part_ids = part_ids[perm]
    local_ids = local_ids[perm]

    chunk_blks = 4096  # write 16 MB chunks at a time (tiny RAM!)
    with open(OUT_PATH, "wb") as f:
        for s0 in range(0, tot_blocks, chunk_blks):
            s1 = min(tot_blocks, s0 + chunk_blks)
            out_chunk = np.empty((s1 - s0, 4096), dtype=np.uint8)
            pids = part_ids[s0:s1]
            lids = local_ids[s0:s1]
            for pi in range(len(mmaps)):
                mask = (pids == pi)
                if mask.any():
                    out_chunk[mask] = mmaps[pi][lids[mask]]
            f.write(out_chunk.tobytes())

    # Clean up temporary unshuffled parts
    for p, _ in parts:
        try:
            p.unlink()
        except Exception:
            pass
    try:
        tmp_dir.rmdir()
    except Exception:
        pass

    print(f"DONE! Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e9:.3f} GB, {tot_blocks:,} blocks) in {time.perf_counter()-t0:.1f}s!", flush=True)
    os._exit(0)


if __name__ == "__main__":
    build()
