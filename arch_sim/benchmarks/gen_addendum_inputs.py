#!/usr/bin/env python3
"""Generate realistic inputs for x264 (YUV420p video), minimap2 (FASTA+FASTQ genomics),
DuckDB (columnar analytics SQL), and whisper.cpp (16kHz WAV from real LibriSpeech PCM16)."""
import random
import struct
import wave
from pathlib import Path
import numpy as np

INP = Path("/home/matt/arch_sim/benchmarks/inputs")
INP.mkdir(parents=True, exist_ok=True)

# 1. Raw YUV420p 1280x720 video (24 frames, ~33 MB) from real high-res image frames + smooth camera pan!
img_bytes = np.fromfile(INP / "heldout_highres_img.bin", dtype=np.uint8)
W, H = 1280, 720
n_px = W * H
# Tile real natural RGB pixels to a larger canvas (1400x800x3) and pan smoothly across 24 frames!
CW, CH = 1400, 800
need = CW * CH * 3
rep = (need + len(img_bytes) - 1) // len(img_bytes)
canvas = np.tile(img_bytes, rep)[:need].reshape(CH, CW, 3).astype(np.float32)
yuv_path = INP / "video_720p_24f.yuv"
with open(yuv_path, "wb") as f:
    for fr in range(24):
        ox = (fr * 4) % (CW - W)
        oy = (fr * 2) % (CH - H)
        rgb = canvas[oy : oy + H, ox : ox + W, :]
        R, G, B = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        Y = np.clip(0.299 * R + 0.587 * G + 0.114 * B, 0, 255).astype(np.uint8)
        U = np.clip(-0.169 * R - 0.331 * G + 0.500 * B + 128.0, 0, 255).astype(np.uint8)[::2, ::2]
        V = np.clip(0.500 * R - 0.419 * G - 0.081 * B + 128.0, 0, 255).astype(np.uint8)[::2, ::2]
        f.write(Y.tobytes())
        f.write(U.tobytes())
        f.write(V.tobytes())
print(f"YUV420_OK: {yuv_path} ({yuv_path.stat().st_size/1e6:.1f} MB)")

# 2. 16kHz mono 16-bit WAV from real LibriSpeech PCM16 audio for whisper.cpp!
pcm = np.fromfile(INP / "heldout_audio_pcm16.bin", dtype=np.int16)
# Take ~15 seconds of real 16kHz speech (240,000 samples)
wav_path = INP / "speech_real_16k.wav"
with wave.open(str(wav_path), "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(16000)
    wf.writeframes(pcm[: min(len(pcm), 240000)].tobytes())
print(f"WAV_OK: {wav_path} ({wav_path.stat().st_size/1e6:.2f} MB)")

# 3. Realistic Genomics FASTA reference (12 MB, GC-content + repeat motifs) + 12,000 FASTQ reads (~24 MB)
rng = np.random.default_rng(4242)
bases = np.frombuffer(b"ACGT", dtype=np.uint8)
# Markov-like DNA with realistic dinucleotide / motif structure (not pure IID random!)
ref_len = 12_000_000
motifs = [b"ACGTACGT", b"GGCCTTAA", b"TATATATA", b"CGCGCGCG", b"ATGCCCAA", b"TTAGGGTT", b"CAGCTGCA", b"GGAATTCC"]
ref_arr = bases[rng.integers(0, 4, size=ref_len)]
# Inject realistic repetitive genomic regions (~20%)
for _ in range(150000):
    pos = int(rng.integers(0, ref_len - 32))
    m = motifs[int(rng.integers(0, len(motifs)))]
    ref_arr[pos : pos + len(m)] = np.frombuffer(m, dtype=np.uint8)

fasta_path = INP / "ref_genome_12mb.fa"
with open(fasta_path, "wb") as f:
    for c in range(4):
        f.write(f">chr{c+1}\n".encode())
        chunk = ref_arr[c * 3_000_000 : (c + 1) * 3_000_000]
        # Write 80bp lines
        for off in range(0, len(chunk), 80):
            f.write(chunk[off : off + 80].tobytes() + b"\n")

fastq_path = INP / "reads_ont_12k.fq"
qual_chars = np.frombuffer(b"IIIIIIIIHHHGFFEDCCBA@?>=<;:98765", dtype=np.uint8)
with open(fastq_path, "wb") as f:
    for r in range(12000):
        pos = int(rng.integers(0, ref_len - 1200))
        read = ref_arr[pos : pos + 1000].copy()
        # ~3% sequencing substitutions
        mut_idx = rng.integers(0, 1000, size=30)
        read[mut_idx] = bases[rng.integers(0, 4, size=30)]
        qual = qual_chars[rng.integers(0, len(qual_chars), size=1000)]
        f.write(f"@read_{r:06d} len=1000\n".encode())
        f.write(read.tobytes() + b"\n+\n" + qual.tobytes() + b"\n")
print(f"GENOMICS_OK: {fasta_path.stat().st_size/1e6:.1f} MB ref, {fastq_path.stat().st_size/1e6:.1f} MB reads")

# 4. DuckDB Columnar Analytics SQL (in-memory columnar tables + hash joins + window aggregations, ~60 MB)
duck_sql = INP / "duckdb_olap.sql"
duck_sql.write_text("""
SET threads = 1;
SET memory_limit = '2GB';
CREATE TABLE dim_customers AS
SELECT
    i AS cust_id,
    'cust_' || printf('%07d', i) AS cust_name,
    (['us-east','us-west','eu-central','ap-south','ap-east','sa-east'])[(i % 6) + 1] AS region,
    (i % 5) AS tier,
    round(100.0 + (i * 37 % 50000) * 0.17, 2) AS credit_limit
FROM range(1, 200001) t(i);

CREATE TABLE fact_events AS
SELECT
    i AS event_id,
    ((i * 7919) % 200000) + 1 AS cust_id,
    (i % 4096) AS sku_id,
    ((i * 13) % 20) + 1 AS qty,
    round(5.0 + ((i * 29) % 10000) * 0.13, 2) AS unit_price,
    (['CLICK','CART','PURCHASE','REFUND','VIEW'])[(i % 5) + 1] AS ev_type,
    TIMESTAMP '2026-01-01 00:00:00' + INTERVAL (i % 8640000) SECOND AS ev_ts,
    'payload_tag_' || ((i * 17) % 1024) || '_shard_' || (i % 64) AS meta_str
FROM range(1, 1200001) t(i);

-- Heavy Columnar Hash Join + Aggregation + Window Analytics ROI!
SELECT c.region, c.tier, f.ev_type,
       COUNT(*) AS n_ev,
       SUM(f.qty * f.unit_price) AS gross_rev,
       AVG(c.credit_limit) AS avg_cl
FROM fact_events f
JOIN dim_customers c ON f.cust_id = c.cust_id
WHERE f.ev_type IN ('PURCHASE', 'CART', 'REFUND')
GROUP BY c.region, c.tier, f.ev_type
ORDER BY gross_rev DESC;

SELECT f.sku_id,
       COUNT(DISTINCT f.cust_id) AS uniq_cust,
       SUM(f.qty) AS total_qty,
       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY f.unit_price) AS p95_price
FROM fact_events f
WHERE f.sku_id BETWEEN 100 AND 3000
GROUP BY f.sku_id
ORDER BY total_qty DESC
LIMIT 50;

SELECT c.region, f.sku_id, SUM(f.qty * f.unit_price) AS rev,
       RANK() OVER (PARTITION BY c.region ORDER BY SUM(f.qty * f.unit_price) DESC) AS rnk
FROM fact_events f
JOIN dim_customers c ON f.cust_id = c.cust_id
WHERE f.ev_type = 'PURCHASE'
GROUP BY c.region, f.sku_id
QUALIFY rnk <= 10;
""")
print(f"DUCKDB_SQL_OK: {duck_sql}")
