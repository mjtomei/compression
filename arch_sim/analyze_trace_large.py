#!/usr/bin/env python3
"""Fast streaming analyzer for large .llctrc traces -> updates manifest_large.json atomically.
Computes exact:
  - n_records, file_size_gb
  - unique_4kb_pages, footprint_mb, unique_256b_lines
  - read_records, write_records, read_write_ratio
  - trivial_page_pct (% of unique 4KB pages whose observed superlines are all-zero or single-byte constant)
  - roi_insns (from last record's instr_count & .meta.json if present)
"""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np

REC_DTYPE = np.dtype([
    ("instr_count", "<u8"),
    ("line_addr", "<u8"),
    ("flags", "<u4"),
    ("valid_mask", "<u4"),
    ("data", "u1", (256,)),
])
assert REC_DTYPE.itemsize == 280


def analyze_trace(path: Path) -> dict:
    t0 = time.perf_counter()
    fsize = path.stat().st_size
    n_recs = (fsize - 64) // 280

    # Track unique 4KB pages & whether ANY observed 256B line in that page was non-trivial
    page_nontrivial: dict[int, bool] = {}
    uniq_256b: set[int] = set()
    read_cnt = 0
    write_cnt = 0
    wb_cnt = 0
    wmiss_cnt = 0
    last_insn = 0

    chunk_recs = 500_000  # ~140 MB per chunk -> very RAM-safe on 15 GB legion-wsl!
    with open(path, "rb") as f:
        hdr = f.read(64)
        assert hdr[:4] == b"LLTC", f"Bad magic in {path}"
        rem = n_recs
        while rem > 0:
            take = min(rem, chunk_recs)
            arr = np.fromfile(f, dtype=REC_DTYPE, count=take)
            if len(arr) == 0:
                break
            rem -= len(arr)
            last_insn = int(arr["instr_count"][-1])

            fl = arr["flags"]
            is_wb = (fl & 1) != 0
            is_wm = (fl & 2) != 0
            is_wr = is_wb | is_wm
            wb_cnt += int(is_wb.sum())
            wmiss_cnt += int(is_wm.sum())
            w_n = int(is_wr.sum())
            write_cnt += w_n
            read_cnt += (len(arr) - w_n)

            addrs = arr["line_addr"]
            # Unique 256B superlines
            uniq_256b.update(np.unique(addrs >> 8).tolist())

            # Vectorized trivial check per record: all 256 bytes equal to byte 0 (covers all-zero AND constant pages!)
            d = arr["data"]
            is_triv = np.all(d == d[:, :1], axis=1)
            pages = addrs >> 12

            # Fast unique page aggregation within chunk
            uniq_p, first_i = np.unique(pages, return_index=True)
            # Mark all seen pages first (default False = trivial until proven non-trivial)
            for p in uniq_p.tolist():
                if p not in page_nontrivial:
                    page_nontrivial[p] = False
            nt_pages = np.unique(pages[~is_triv])
            for p in nt_pages.tolist():
                page_nontrivial[p] = True

    n_pages = len(page_nontrivial)
    n_triv_pages = sum(1 for v in page_nontrivial.values() if not v)
    triv_pct = (100.0 * n_triv_pages / max(1, n_pages))
    fp_mb = (n_pages * 4096.0) / (1024.0 * 1024.0)
    rw_ratio = (float(read_cnt) / float(max(1, write_cnt)))

    meta_p = Path(str(path) + ".meta.json")
    l2_mpki = None
    if meta_p.exists():
        try:
            mj = json.loads(meta_p.read_text())
            l2_mpki = mj.get("l2_mpki")
            last_insn = max(last_insn, int(mj.get("roi_insns", 0)))
        except Exception:
            pass

    return {
        "workload": path.stem,
        "file": path.name,
        "file_size_gb": round(fsize / 1e9, 3),
        "n_records": int(n_recs),
        "unique_4kb_pages": int(n_pages),
        "footprint_mb": round(fp_mb, 2),
        "unique_256b_lines": int(len(uniq_256b)),
        "read_records": int(read_cnt),
        "write_records": int(write_cnt),
        "writeback_records": int(wb_cnt),
        "write_miss_records": int(wmiss_cnt),
        "read_write_ratio": round(rw_ratio, 3),
        "write_pct": round(100.0 * write_cnt / max(1, n_recs), 2),
        "trivial_page_pct": round(triv_pct, 2),
        "roi_insns": int(last_insn),
        "l2_mpki": l2_mpki,
        "passes_256mb_8m": bool(fp_mb >= 256.0 and n_recs >= 8_000_000),
        "analyzed_sec": round(time.perf_counter() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces_dir", default="/home/matt/arch_sim/traces_large")
    ap.add_argument("--only", default="", help="Comma-separated workload stems to analyze/update")
    args = ap.parse_args()

    tdir = Path(args.traces_dir)
    man_p = tdir / "manifest_large.json"
    if man_p.exists():
        man = json.loads(man_p.read_text())
    else:
        man = {"schema": "llctrc_large_v1", "traces_dir": str(tdir), "workloads": {}}

    wanted = set(x.strip() for x in args.only.split(",") if x.strip()) if args.only else None
    for tp in sorted(tdir.glob("*.llctrc")):
        if wanted is not None and tp.stem not in wanted:
            continue
        info = analyze_trace(tp)
        man["workloads"][tp.stem] = info
        print(
            f"[MANIFEST] {tp.stem:24s} | recs={info['n_records']/1e6:5.2f}M ({info['file_size_gb']:.2f}GB) | "
            f"pages={info['unique_4kb_pages']:7d} ({info['footprint_mb']:6.1f} MB) | "
            f"R/W={info['read_write_ratio']:5.2f} ({info['write_pct']:4.1f}% wr) | triv={info['trivial_page_pct']:4.1f}% | "
            f"PASS={info['passes_256mb_8m']} ({info['analyzed_sec']:.1f}s)",
            flush=True,
        )

    man["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    man["n_workloads"] = len(man["workloads"])
    man["n_passing"] = sum(1 for v in man["workloads"].values() if v.get("passes_256mb_8m"))
    tmp_p = man_p.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(man, indent=2))
    os.replace(tmp_p, man_p)
    print(f"Updated {man_p} ({man['n_passing']}/{man['n_workloads']} passing >=256MB & >=8M recs)", flush=True)


if __name__ == "__main__":
    main()
