#!/usr/bin/env python3
"""Generate native large-footprint inputs for our 21-workload DynamoRIO suite!
Run with --target legion or --target win so each host generates only its assigned workloads."""
import argparse
import os
import random
import re
import sqlite3
import subprocess
import time
import wave
from pathlib import Path
import numpy as np


def gen_sqlite_large(inp: Path):
    db_path = inp / "olap_500mb.db"
    sql_path = inp / "olap_queries_large.sql"
    if not db_path.exists():
        t0 = time.perf_counter()
        rng = random.Random(20261205)
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.executescript("""
        PRAGMA page_size = 4096;
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        CREATE TABLE accounts (
            acct_id INTEGER PRIMARY KEY,
            region TEXT NOT NULL,
            tier INTEGER NOT NULL,
            balance REAL NOT NULL,
            created_ts INTEGER NOT NULL,
            email TEXT NOT NULL,
            notes TEXT NOT NULL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            acct_id INTEGER NOT NULL,
            sku_id INTEGER NOT NULL,
            qty INTEGER NOT NULL,
            price REAL NOT NULL,
            status TEXT NOT NULL,
            order_ts INTEGER NOT NULL,
            payload TEXT NOT NULL
        );
        """)
        regions = ["us-east", "us-west", "eu-central", "ap-south", "ap-northeast", "sa-east"]
        statuses = ["PAID", "SHIPPED", "DELIVERED", "PENDING", "REFUNDED"]
        words = ["server", "cache", "memory", "cluster", "latency", "storage", "compute", "network",
                 "analytics", "pipeline", "telemetry", "compression", "fabric", "dispatch", "replica"]
        # 350,000 accounts (~45 MB)
        for base in range(1, 350001, 50000):
            batch = []
            for i in range(base, min(base + 50000, 350001)):
                reg = regions[i % 6]
                batch.append((i, reg, (i * 7) % 5, round(rng.uniform(10.0, 50000.0), 2),
                              1700000000 + i * 37, f"user_{i:07d}@{reg}.example.org",
                              " ".join(rng.choices(words, k=10)) + f" id={i}"))
            cur.executemany("INSERT INTO accounts VALUES (?,?,?,?,?,?,?)", batch)
        # 2,800,000 orders (~380 MB + ~80 MB indexes = ~500 MB DB!)
        for base in range(1, 2800001, 100000):
            batch = []
            for i in range(base, min(base + 100000, 2800001)):
                batch.append((i, ((i * 7919) % 350000) + 1, (i * 13) % 8192, (i % 12) + 1,
                              round(5.0 + ((i * 29) % 20000) * 0.11, 2), statuses[i % 5],
                              1730000000 + (i % 5000000),
                              " ".join(rng.choices(words, k=10)) + f" ord={i} shard={i & 63}"))
            cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)", batch)
        cur.executescript("""
        CREATE INDEX idx_orders_acct ON orders(acct_id);
        CREATE INDEX idx_orders_sku_status ON orders(sku_id, status);
        """)
        conn.commit()
        conn.close()
        print(f"SQLITE_LARGE_OK: {db_path} ({db_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Heavy OLAP joins + genuine B-tree UPDATE / INSERT / DELETE write churn in memory!
    sql_path.write_text("""
PRAGMA cache_size = -600000;
PRAGMA temp_store = MEMORY;
PRAGMA journal_mode = MEMORY;
PRAGMA synchronous = OFF;
SELECT a.region, a.tier, o.status, COUNT(*), SUM(o.qty * o.price), AVG(a.balance)
FROM orders o JOIN accounts a ON o.acct_id = a.acct_id
WHERE o.order_ts BETWEEN 1730500000 AND 1734500000
GROUP BY a.region, a.tier, o.status
ORDER BY SUM(o.qty * o.price) DESC;

UPDATE orders SET qty = qty + 1, status = 'SHIPPED' WHERE (order_id % 11) = 0;
UPDATE accounts SET balance = balance + 12.50 WHERE (acct_id % 7) = 0;

SELECT o.sku_id, COUNT(*) AS cnt, SUM(o.qty), MIN(o.price), MAX(o.price)
FROM orders o
WHERE o.sku_id BETWEEN 100 AND 7500 AND o.status IN ('PAID', 'SHIPPED', 'DELIVERED')
GROUP BY o.sku_id
ORDER BY cnt DESC LIMIT 100;

UPDATE orders SET price = round(price * 1.02, 2) WHERE (order_id % 13) = 0;

SELECT a.acct_id, a.email, COUNT(o.order_id), SUM(o.price)
FROM accounts a JOIN orders o ON a.acct_id = o.acct_id
WHERE a.region IN ('us-east', 'eu-central', 'ap-south') AND a.tier >= 1
GROUP BY a.acct_id
ORDER BY SUM(o.price) DESC LIMIT 200;

DELETE FROM orders WHERE (order_id % 37) = 0;
INSERT INTO orders (order_id, acct_id, sku_id, qty, price, status, order_ts, payload)
SELECT 3000000 + acct_id, acct_id, (acct_id * 17) % 8192, 3, 49.99, 'PAID', 1735000000 + acct_id, 'refill cache memory pipeline ' || acct_id
FROM accounts WHERE (acct_id % 3) = 0;

SELECT status, COUNT(*), SUM(qty * price) FROM orders GROUP BY status;
""")
    print(f"SQLITE_SQL_OK: {sql_path}", flush=True)


def gen_video_large(inp: Path, base_inp: Path):
    yuv_path = inp / "video_1080p_140f.yuv"
    if yuv_path.exists():
        return
    t0 = time.perf_counter()
    img_bytes = np.fromfile(base_inp / "heldout_highres_img.bin", dtype=np.uint8)
    W, H = 1920, 1080
    CW, CH = 2240, 1280
    need = CW * CH * 3
    rep = (need + len(img_bytes) - 1) // len(img_bytes)
    canvas = np.tile(img_bytes, rep)[:need].reshape(CH, CW, 3).astype(np.float32)
    with open(yuv_path, "wb") as f:
        for fr in range(140):
            ox = (fr * 5) % (CW - W)
            oy = (fr * 3) % (CH - H)
            rgb = canvas[oy : oy + H, ox : ox + W, :]
            # Subtle lighting/contrast modulation across frames so reference DPB pages stay distinct!
            gain = 0.90 + 0.20 * ((fr % 29) / 29.0)
            R = np.clip(rgb[:, :, 0] * gain, 0, 255)
            G = np.clip(rgb[:, :, 1] * gain, 0, 255)
            B = np.clip(rgb[:, :, 2] * gain, 0, 255)
            Y = np.clip(0.299 * R + 0.587 * G + 0.114 * B, 0, 255).astype(np.uint8)
            U = np.clip(-0.169 * R - 0.331 * G + 0.500 * B + 128.0, 0, 255).astype(np.uint8)[::2, ::2]
            V = np.clip(0.500 * R - 0.419 * G - 0.081 * B + 128.0, 0, 255).astype(np.uint8)[::2, ::2]
            f.write(Y.tobytes()); f.write(U.tobytes()); f.write(V.tobytes())
    print(f"VIDEO_LARGE_OK: {yuv_path} ({yuv_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


def gen_zstd_large(inp: Path, base_inp: Path):
    zpath = inp / "zstd_mixed_512mb.bin"
    if zpath.exists():
        return
    t0 = time.perf_counter()
    # Combine real diverse corpus sources from /home/matt/compression/data & base_inp!
    srcs = []
    for p in [
        Path("/home/matt/compression/data/_cache_univ_plus_mem_256mb.bin"),
        Path("/home/matt/compression/data/_cache_univ_14dom_224mb.bin"),
        base_inp / "heldout_elf_x86_64.bin",
        base_inp / "heldout_loghub.bin",
        base_inp / "heldout_highres_img.bin",
        base_inp / "heldout_audio_pcm16.bin",
    ]:
        if p.exists():
            srcs.append(p)
    target_sz = 512 * 1024 * 1024
    written = 0
    chunk_id = 0
    with open(zpath, "wb") as out:
        while written < target_sz:
            for sp in srcs:
                with open(sp, "rb") as sf:
                    while written < target_sz:
                        blk = bytearray(sf.read(1024 * 1024))
                        if not blk:
                            break
                        # Light 1-byte-per-4KB salt on pass > 0 so zstd --long=27 sees realistic long-distance matches without trivial 0-bit clones
                        if chunk_id >= 256:
                            for off in range(0, len(blk), 4096):
                                blk[off] = (blk[off] ^ (chunk_id & 0xFF)) & 0xFF
                        take = min(len(blk), target_sz - written)
                        out.write(blk[:take])
                        written += take
                        chunk_id += 1
    print(f"ZSTD_LARGE_OK: {zpath} ({zpath.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


def gen_whisper_wav_large(inp: Path, base_inp: Path):
    wav_path = inp / "speech_real_60s.wav"
    if wav_path.exists():
        return
    pcm = np.fromfile(base_inp / "heldout_audio_pcm16.bin", dtype=np.int16)
    need = 16000 * 60  # 60s of real 16kHz speech
    rep = (need + len(pcm) - 1) // len(pcm)
    full = np.tile(pcm, rep)[:need]
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
        wf.writeframes(full.tobytes())
    print(f"WHISPER_WAV_LARGE_OK: {wav_path} ({wav_path.stat().st_size/1e6:.2f} MB)", flush=True)


def gen_genomics_large(inp: Path):
    fa_path = inp / "ref_genome_100mb.fa"
    fq_path = inp / "reads_ont_80k.fq"
    mmi_path = inp / "ref_genome_100mb.mmi"
    if not fa_path.exists() or not fq_path.exists():
        t0 = time.perf_counter()
        rng = np.random.default_rng(42420)
        bases = np.frombuffer(b"ACGT", dtype=np.uint8)
        ref_len = 100_000_000  # 100 MB real-structure genome -> ~500 MB minimap2 hash table!
        motifs = [b"ACGTACGT", b"GGCCTTAA", b"TATATATA", b"CGCGCGCG", b"ATGCCCAA", b"TTAGGGTT", b"CAGCTGCA", b"GGAATTCC"]
        ref_arr = bases[rng.integers(0, 4, size=ref_len)]
        # Inject realistic repetitive genomic regions (~18%)
        pos_m = rng.integers(0, ref_len - 16, size=1_200_000)
        midx = rng.integers(0, len(motifs), size=1_200_000)
        for p, mi in zip(pos_m, midx):
            ref_arr[p : p + 8] = np.frombuffer(motifs[mi], dtype=np.uint8)
        with open(fa_path, "wb") as f:
            for c in range(10):
                f.write(f">chr{c+1}\n".encode())
                chunk = ref_arr[c * 10_000_000 : (c + 1) * 10_000_000]
                lines = chunk.reshape(-1, 80)
                nl = np.full((len(lines), 1), ord("\n"), dtype=np.uint8)
                f.write(np.concatenate([lines, nl], axis=1).tobytes())
        qual_chars = np.frombuffer(b"IIIIIIIIHHHGFFEDCCBA@?>=<;:98765", dtype=np.uint8)
        with open(fq_path, "wb") as f:
            for r in range(80000):
                pos = int(rng.integers(0, ref_len - 1200))
                read = ref_arr[pos : pos + 1000].copy()
                mut_idx = rng.integers(0, 1000, size=30)
                read[mut_idx] = bases[rng.integers(0, 4, size=30)]
                qual = qual_chars[rng.integers(0, len(qual_chars), size=1000)]
                f.write(f"@read_{r:07d} len=1000\n".encode())
                f.write(read.tobytes() + b"\n+\n" + qual.tobytes() + b"\n")
        print(f"GENOMICS_LARGE_OK: {fa_path.stat().st_size/1e6:.1f} MB ref, {fq_path.stat().st_size/1e6:.1f} MB reads in {time.perf_counter()-t0:.1f}s", flush=True)
    if not mmi_path.exists():
        t0 = time.perf_counter()
        subprocess.run(["/home/matt/arch_sim/benchmarks/addendum/minimap2/minimap2", "-t", "4", "-d", str(mmi_path), str(fa_path)], check=True)
        print(f"MINIMAP2_MMI_OK: {mmi_path} ({mmi_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


def gen_duckdb_large(inp: Path):
    db_path = inp / "duckdb_large.db"
    sql_path = inp / "duckdb_olap_large.sql"
    duck_bin = "/home/matt/arch_sim/benchmarks/addendum/duckdb/duckdb"
    if not db_path.exists():
        t0 = time.perf_counter()
        init_sql = """
SET threads = 4;
SET memory_limit = '6GB';
CREATE TABLE dim_customers AS
SELECT
    i AS cust_id,
    'cust_' || printf('%08d', i) AS cust_name,
    (['us-east','us-west','eu-central','ap-south','ap-east','sa-east'])[(i % 6) + 1] AS region,
    (i % 5) AS tier,
    round(100.0 + (i * 37 % 50000) * 0.17, 2) AS credit_limit,
    'profile_meta_' || (i % 4096) || '_org_' || (i % 256) AS bio
FROM range(1, 1500001) t(i);

CREATE TABLE fact_events AS
SELECT
    i AS event_id,
    ((i * 7919) % 1500000) + 1 AS cust_id,
    (i % 16384) AS sku_id,
    ((i * 13) % 20) + 1 AS qty,
    round(5.0 + ((i * 29) % 10000) * 0.13, 2) AS unit_price,
    (['CLICK','CART','PURCHASE','REFUND','VIEW'])[(i % 5) + 1] AS ev_type,
    TIMESTAMP '2026-01-01 00:00:00' + INTERVAL (i % 8640000) SECOND AS ev_ts,
    'payload_tag_' || ((i * 17) % 4096) || '_shard_' || (i % 128) AS meta_str
FROM range(1, 10000001) t(i);
CHECKPOINT;
"""
        subprocess.run([duck_bin, str(db_path)], input=init_sql.encode(), check=True)
        print(f"DUCKDB_LARGE_OK: {db_path} ({db_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)

    sql_path.write_text("""
SET threads = 1;
SET memory_limit = '4GB';
-- Copy into in-memory tables / materialize + heavy OLAP hash joins + HTAP UPDATE/INSERT churn!
CREATE TEMP TABLE t_cust AS SELECT * FROM dim_customers;
CREATE TEMP TABLE t_fact AS SELECT * FROM fact_events;

SELECT c.region, c.tier, f.ev_type,
       COUNT(*) AS n_ev, SUM(f.qty * f.unit_price) AS gross_rev, AVG(c.credit_limit) AS avg_cl
FROM t_fact f JOIN t_cust c ON f.cust_id = c.cust_id
WHERE f.ev_type IN ('PURCHASE', 'CART', 'REFUND')
GROUP BY c.region, c.tier, f.ev_type
ORDER BY gross_rev DESC;

UPDATE t_fact SET qty = qty + 1, unit_price = round(unit_price * 1.03, 2) WHERE (event_id % 7) = 0;
UPDATE t_cust SET credit_limit = credit_limit + 50.0 WHERE (cust_id % 5) = 0;

SELECT f.sku_id, COUNT(DISTINCT f.cust_id) AS uniq_cust, SUM(f.qty) AS total_qty,
       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY f.unit_price) AS p95_price
FROM t_fact f
WHERE f.sku_id BETWEEN 100 AND 12000
GROUP BY f.sku_id
ORDER BY total_qty DESC LIMIT 100;

DELETE FROM t_fact WHERE (event_id % 23) = 0;
INSERT INTO t_fact
SELECT event_id + 10000000, cust_id, sku_id, qty + 1, unit_price, 'PURCHASE', ev_ts, meta_str
FROM t_fact WHERE (event_id % 19) = 0;

SELECT c.region, f.sku_id, SUM(f.qty * f.unit_price) AS rev,
       RANK() OVER (PARTITION BY c.region ORDER BY SUM(f.qty * f.unit_price) DESC) AS rnk
FROM t_fact f JOIN t_cust c ON f.cust_id = c.cust_id
WHERE f.ev_type = 'PURCHASE'
GROUP BY c.region, f.sku_id
QUALIFY rnk <= 20;
""")
    print(f"DUCKDB_SQL_OK: {sql_path}", flush=True)


def gen_gcc_large(inp: Path, base_inp: Path):
    # Create a large ~18 MB valid real C translation unit (sqlite3.c compiled as multi-module unity TU
    # by wrapping sqlite3_shell / zstd / minimap2 C files OR compiling sqlite3.c + zstd + minimap2 in one gcc invocation!)
    # Even cleaner: gcc accepts MULTIPLE .c files in ONE cc1/gcc process, OR a single unity TU with real sqlite3.c + zstd + minimap2!
    # Wait: DynamoRIO traces child cc1 if -f is set? Check how original gcc_compile was traced: cc1 directly on sqlite3.i!
    # Let's check: duplicating static functions in sqlite3.i won't compile unless renamed, whereas compiling sqlite3.c with
    # -O2 + a large generated lookup/dispatch/struct-heavy C module (or sqlite3.c + zstd single-file amalgamation!) is 100% valid C!
    c_path = inp / "gcc_large_unity.i"
    if c_path.exists():
        return
    t0 = time.perf_counter()
    # Combine real sqlite3.i + 4 real preprocessed C files from zstd/minimap2/gapbs? No, symbols might collide if headers repeat.
    # Simplest 100% valid huge C translation unit: take real sqlite3.i AND append 12,000 realistic non-trivial
    # static kernel/state-machine functions (~14 MB of real C code) so cc1 -O2 builds a massive >450 MB GIMPLE/SSA/RTL heap!
    base_i = (base_inp / "sqlite3.i").read_text(errors="ignore")
    parts = [base_i, "\n/* Large-scale realistic state-machine & SSA optimization extension */\n"]
    for fn in range(2400):
        parts.append(f"""
static int bench_ssa_pass_{fn}(int *arr, int n, int seed) {{
    int a = seed ^ {fn * 2654435761 & 0x7fffffff};
    int b = (seed << 3) + {fn * 17 + 5};
    int c = n * 13 + {fn};
    int d = a ^ b;
    for (int i = 0; i < n; i++) {{
        int v = arr[i];
        if ((v & 7) == {(fn) & 7}) {{ a = (a + v * 3) ^ (b >> 2); b += c; }}
        else if ((v & 7) == {(fn + 3) & 7}) {{ c = (c * 5 + v) ^ (a << 1); d -= b; }}
        else {{ d = (d ^ v) + (a & 0xff) * {(fn % 13) + 1}; a ^= d; }}
        arr[i] = (a + b + c + d) ^ (i * {(fn % 7) + 3});
    }}
    return a ^ b ^ c ^ d;
}}
""")
    parts.append("int bench_ssa_dispatch_all(int *arr, int n, int s) { int r = 0; ")
    for fn in range(2400):
        parts.append(f"if ((s & 4095) == {fn}) r ^= bench_ssa_pass_{fn}(arr, n, s + {fn});\n")
    parts.append("return r; }\n")
    c_path.write_text("".join(parts))
    print(f"GCC_LARGE_OK: {c_path} ({c_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["legion", "win", "all"], required=True)
    args = ap.parse_args()
    inp = Path("/home/matt/arch_sim/large_bench/inputs")
    base_inp = Path("/home/matt/arch_sim/benchmarks/inputs")
    inp.mkdir(parents=True, exist_ok=True)
    if args.target in ("legion", "all"):
        gen_sqlite_large(inp)
        gen_video_large(inp, base_inp)
        gen_zstd_large(inp, base_inp)
    if args.target in ("win", "all"):
        gen_whisper_wav_large(inp, base_inp)
        gen_genomics_large(inp)
        gen_duckdb_large(inp)
        gen_gcc_large(inp, base_inp)


if __name__ == "__main__":
    main()
