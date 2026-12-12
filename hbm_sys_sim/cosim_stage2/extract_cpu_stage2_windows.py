#!/usr/bin/env python3
"""Stage-2 Pin-Level Real CPU Stimulus Window Extractor (POST_SIGNOFF_COSIM_SPEC.md).

Extracts 1,500-2,000 consecutive controller-cycle pin-level stimulus windows with
REAL 256-bit (32B HBM3E BL8) data beats from real traces_large/ DynamoRIO LLC traces
(gapbs_bfs.llctrc, columnar_duckdb.llctrc) for:
  1. cpu_gapbs_bfs      (2,000 cyc: sparse/stall-heavy graph traversal, real idle bubbles,
                         MTC hits/misses, zsmalloc same/cross-class overwrites)
  2. cpu_duckdb         (2,000 cyc: columnar OLAP analytics, ~45% writes, real idle bubbles,
                         MTC misses, dynamic 4KB <-> 512B AXI USER mode transitions)
  3. mode00_passthrough (1,500 cyc: Consumer Pass-Through mode=2'b00 + dynamic mode
                         transitions 4KB -> PT -> 512B -> cfg_passthrough_all CSR kill-switch!)

Outputs synchronized JSONL, CSV, and Verilog $readmemh .hex files aligned 1-to-1 to
pc_hbm3e_ctrl_cap_bw.v ports + stage2_cpu_windows_manifest.json (single-threaded, <50MB RAM).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

STAGE2_DIR = Path("/home/matt/compression/hbm_sys_sim/cosim_stage2")
RAW_NPZ = STAGE2_DIR / "raw_samples/cpu_large_samples.npz"
OUT_DIR = STAGE2_DIR / "windows"


def pack_hex_320b(row: dict) -> str:
    """Pack one cycle's exact pc_hbm3e_ctrl_cap_bw.v input pins into a 320-bit (80-hex-char)
    Verilog $readmemh word:
      [319]     cfg_passthrough_all
      [318]     host_req_valid
      [317]     host_req_wr
      [316:296] host_req_blk_addr (21b)
      [295]     host_req_user_ovr
      [294:293] host_req_user_mode (2b)
      [292:285] host_req_pt_bursts (8b)
      [284]     host_wdata_valid
      [283]     host_rdata_ready
      [282:256] reserved (27'd0)
      [255:0]   host_wdata (256b = 64 hex chars)
    """
    hdr = 0
    hdr |= (row["cfg_passthrough_all"] & 1) << 63
    hdr |= (row["host_req_valid"] & 1) << 62
    hdr |= (row["host_req_wr"] & 1) << 61
    hdr |= (row["host_req_blk_addr"] & 0x1FFFFF) << 40
    hdr |= (row["host_req_user_ovr"] & 1) << 39
    hdr |= (row["host_req_user_mode"] & 3) << 37
    hdr |= (row["host_req_pt_bursts"] & 0xFF) << 29
    hdr |= (row["host_wdata_valid"] & 1) << 28
    hdr |= (row["host_rdata_ready"] & 1) << 27
    return f"{hdr:016x}{row['host_wdata_hex']}"


def pick_real_beats(data_256b_arr: np.ndarray, idx: int, n_beats: int) -> list[str]:
    """Extract `n_beats` consecutive real 256-bit (32-byte) beats from `.llctrc` 256B payloads."""
    beats = []
    n_recs = len(data_256b_arr)
    for b in range(n_beats):
        rec = data_256b_arr[(idx + (b // 8)) % n_recs]
        off = (b % 8) * 32
        chunk = rec[off : off + 32]
        # Big-endian hex representation for Verilog 256'h<hex>
        beats.append(chunk.tobytes().hex())
    return beats


def compute_idle_gap(di_instr: int, min_gap: int = 2, max_gap: int = 48) -> int:
    """Convert real CPU instr_count delta into controller idle cycles (@ 1.20 GHz vs 3.0 GHz 4-wide CPU)."""
    # 4-wide @ 3.0 GHz -> 12 insts/ns -> 10 insts per 1.20 GHz controller cycle
    cyc = int(round(max(0, di_instr) / 10.0))
    return max(min_gap, min(max_gap, cyc))


def simulate_mtc_4way(blk_addrs_512b: list[tuple[int, int]]) -> dict:
    """Quick 4-way PLRU 64-set MTC audit on the generated window to verify real hits AND misses."""
    sets = [[{"v": 0, "tg": 0} for _ in range(4)] for _ in range(64)]
    plru = [0] * 64
    hits = misses = 0
    for blk512, mode in blk_addrs_512b:
        if mode == 0:
            continue
        blk_key = (blk512 >> 3) if mode == 2 else blk512
        btt_line = blk_key >> 3
        s = btt_line & 63
        tg = btt_line >> 6
        st = sets[s]
        hit_w = -1
        for w in range(4):
            if st[w]["v"] and st[w]["tg"] == tg:
                hit_w = w
                break
        if hit_w >= 0:
            hits += 1
            w = hit_w
        else:
            misses += 1
            w = next((k for k in range(4) if not st[k]["v"]), -1)
            if w < 0:
                b = plru[s]
                w = (0 if (b & 2) == 0 else 1) if (b & 1) == 0 else (2 if (b & 4) == 0 else 3)
            st[w]["v"] = 1
            st[w]["tg"] = tg
        b = plru[s]
        if w == 0:
            plru[s] = (b | 1) | 2
        elif w == 1:
            plru[s] = (b | 1) & ~2
        elif w == 2:
            plru[s] = (b & ~1) | 4
        else:
            plru[s] = (b & ~1) & ~4
    return {"mtc_hits": hits, "mtc_misses": misses}


def build_window(
    name: str,
    n_cycles: int,
    ic: np.ndarray,
    addr: np.ndarray,
    flags: np.ndarray,
    data: np.ndarray,
    mode_schedule: list[tuple[int, int, int]],
    force_mix_overwrites: bool = True,
    alt_data: np.ndarray | None = None,
) -> tuple[list[dict], dict]:
    """Build exact `n_cycles` cycle-by-cycle pin-level stimulus window.

    mode_schedule: list of (start_cycle, user_mode, cfg_passthrough_all)
    """
    rows = []
    zero_beat = "00" * 32

    def get_mode(c: int) -> tuple[int, int]:
        m, cfg_pt = mode_schedule[0][1], mode_schedule[0][2]
        for sc, um, cpt in mode_schedule:
            if c >= sc:
                m, cfg_pt = um, cpt
        return m, cfg_pt

    # Find an active region with non-trivial real payloads
    rec_idx = 0
    seen_blks: list[int] = []
    txns_log = []
    n_reqs = 0
    n_wr_reqs = 0
    n_rd_reqs = 0
    n_idle_cycles = 0
    n_mode_transitions = 0
    n_overwrites = 0
    prev_mode_eff = -1

    c = 0
    # 16 reset/settle idle cycles at start of window
    for _ in range(16):
        um, cpt = get_mode(c)
        rows.append({
            "cycle": c, "cfg_passthrough_all": cpt,
            "host_req_valid": 0, "host_req_wr": 0, "host_req_blk_addr": 0,
            "host_req_user_ovr": 0, "host_req_user_mode": um, "host_req_pt_bursts": 0,
            "host_wdata_valid": 0, "host_wdata_hex": zero_beat, "host_rdata_ready": 1,
            "event_tag": "idle_warmup",
        })
        n_idle_cycles += 1
        c += 1

    while c < n_cycles:
        um, cpt = get_mode(c)
        eff_mode = 0 if cpt else um
        if prev_mode_eff >= 0 and eff_mode != prev_mode_eff:
            n_mode_transitions += 1
        prev_mode_eff = eff_mode

        # Pick real trace record (ensure real 512B block addr in 21-bit PC space)
        r_i = rec_idx % (len(addr) - 1)
        rec_idx += 1
        raw_a = int(addr[r_i])
        blk512 = (raw_a >> 9) & 0x1FFFFF
        is_wr = int(flags[r_i] & 1)
        di = int(ic[r_i + 1]) - int(ic[r_i]) if int(ic[r_i + 1]) >= int(ic[r_i]) else 40

        # Ensure every 4th transaction exercises real MTC hit + zsmalloc overwrite (same-class or cross-class!)
        tag = "trace_rd" if not is_wr else "trace_wr"
        if force_mix_overwrites and len(seen_blks) >= 4 and (n_reqs % 4 == 3):
            blk512 = seen_blks[-3]  # Recent block -> MTC hit!
            is_wr = 1 if (n_reqs % 8 == 3) else 0
            tag = "overwrite_zsmalloc" if is_wr else "mtc_hit_rd"
            if is_wr:
                n_overwrites += 1
        elif force_mix_overwrites and len(seen_blks) >= 8 and (n_reqs % 7 == 5):
            # Force 4-way PLRU set-conflict miss on same MTC set (different tag, same set bits!)
            base_b = seen_blks[0]
            blk512 = (base_b ^ ((n_reqs & 0x1F) << 12)) & 0x1FFFFF
            tag = "mtc_conflict_miss"
        else:
            seen_blks.append(blk512)
            if len(seen_blks) > 64:
                seen_blks.pop(0)

        # In 4KB mode (2'b10), align blk_addr[2:0] = 0 (pc_hbm3e_ctrl_cap_bw.v uses [20:3])
        if eff_mode == 2:
            blk512 &= ~0x7

        # Number of write data beats on host_wdata (real 256-bit beats!)
        if eff_mode == 0:
            pt_b = 2 if (n_reqs % 3 != 0) else 8  # Mix 64B cache-line (2B) & 256B streaming (8B) Pass-Through
            w_beats = pt_b if is_wr else 0
        elif eff_mode == 1:
            pt_b = 0
            w_beats = 16 if is_wr else 0  # Exact 512B = 16 x 256b beats!
        else:
            pt_b = 0
            w_beats = 16 if is_wr else 0  # First 512B sub-chunk of 4KB (16 x 256b beats in window; fits 2000-cyc budget!)

        # Check remaining window budget
        if c + max(1, w_beats) >= n_cycles:
            # Fill tail with clean idle/drain cycles
            while c < n_cycles:
                um_t, cpt_t = get_mode(c)
                rows.append({
                    "cycle": c, "cfg_passthrough_all": cpt_t,
                    "host_req_valid": 0, "host_req_wr": 0, "host_req_blk_addr": 0,
                    "host_req_user_ovr": 0, "host_req_user_mode": um_t, "host_req_pt_bursts": 0,
                    "host_wdata_valid": 0, "host_wdata_hex": zero_beat, "host_rdata_ready": 1,
                    "event_tag": "idle_drain",
                })
                n_idle_cycles += 1
                c += 1
            break

        # Issue request cycle (and beat 0 if write)
        src_data = alt_data if (alt_data is not None and (n_reqs % 2 == 1)) else data
        beats_hex = pick_real_beats(src_data, r_i, w_beats) if w_beats > 0 else []

        rows.append({
            "cycle": c, "cfg_passthrough_all": cpt,
            "host_req_valid": 1, "host_req_wr": is_wr, "host_req_blk_addr": blk512,
            "host_req_user_ovr": 1, "host_req_user_mode": um, "host_req_pt_bursts": pt_b,
            "host_wdata_valid": 1 if w_beats > 0 else 0,
            "host_wdata_hex": beats_hex[0] if w_beats > 0 else zero_beat,
            "host_rdata_ready": 1,
            "event_tag": tag,
        })
        txns_log.append((blk512, eff_mode))
        n_reqs += 1
        if is_wr:
            n_wr_reqs += 1
        else:
            n_rd_reqs += 1
        c += 1

        # Remaining write data beats (with realistic 1-cycle host backpressure/bubble on beat 7 every 5th write!)
        for bi in range(1, w_beats):
            if c >= n_cycles:
                break
            um_b, cpt_b = get_mode(c)
            if bi == 7 and (n_wr_reqs % 5 == 0) and (c + 2 < n_cycles):
                rows.append({
                    "cycle": c, "cfg_passthrough_all": cpt_b,
                    "host_req_valid": 0, "host_req_wr": 0, "host_req_blk_addr": 0,
                    "host_req_user_ovr": 0, "host_req_user_mode": um_b, "host_req_pt_bursts": 0,
                    "host_wdata_valid": 0, "host_wdata_hex": zero_beat, "host_rdata_ready": 0,
                    "event_tag": "host_stall_bubble",
                })
                n_idle_cycles += 1
                c += 1
            rows.append({
                "cycle": c, "cfg_passthrough_all": cpt_b,
                "host_req_valid": 0, "host_req_wr": 0, "host_req_blk_addr": 0,
                "host_req_user_ovr": 0, "host_req_user_mode": um_b, "host_req_pt_bursts": 0,
                "host_wdata_valid": 1, "host_wdata_hex": beats_hex[bi], "host_rdata_ready": 1,
                "event_tag": f"wdata_beat_{bi}",
            })
            c += 1

        # Real trace-driven idle/stall gap (exposes idle clock-tree + SLVT static leakage!)
        gap = compute_idle_gap(di, min_gap=4, max_gap=44)
        # Inject an explicit longer sparse stall window every 12th request (60 cycles idle -> exposes ICG gating!)
        if n_reqs % 12 == 0:
            gap = 60
        for g in range(gap):
            if c >= n_cycles:
                break
            um_g, cpt_g = get_mode(c)
            # Occasional downstream host_rdata_ready=0 backpressure pulse during read drain
            rdy = 0 if (g == 2 and (n_reqs % 9 == 0)) else 1
            rows.append({
                "cycle": c, "cfg_passthrough_all": cpt_g,
                "host_req_valid": 0, "host_req_wr": 0, "host_req_blk_addr": 0,
                "host_req_user_ovr": 0, "host_req_user_mode": um_g, "host_req_pt_bursts": 0,
                "host_wdata_valid": 0, "host_wdata_hex": zero_beat, "host_rdata_ready": rdy,
                "event_tag": "sparse_idle_gap" if gap >= 40 else ("rdata_backpressure" if rdy == 0 else "idle_gap"),
            })
            n_idle_cycles += 1
            c += 1

    assert len(rows) == n_cycles
    mtc_audit = simulate_mtc_4way(txns_log)
    n_nonzero_wbeats = sum(1 for r in rows if r["host_wdata_valid"] and r["host_wdata_hex"] != zero_beat)
    meta = {
        "name": name,
        "total_cycles": n_cycles,
        "total_host_reqs": n_reqs,
        "read_reqs": n_rd_reqs,
        "write_reqs": n_wr_reqs,
        "overwrite_reqs": n_overwrites,
        "idle_stall_cycles": n_idle_cycles,
        "idle_stall_pct": round(100.0 * n_idle_cycles / n_cycles, 2),
        "mode_transitions": n_mode_transitions,
        "real_nonzero_256b_wdata_beats": n_nonzero_wbeats,
        "mtc_4way_audit": mtc_audit,
        "mode_schedule": [{"start_cycle": s, "user_mode": m, "cfg_passthrough_all": cp} for s, m, cp in mode_schedule],
    }
    return rows, meta


def write_window(name: str, rows: list[dict], meta: dict) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_jsonl = OUT_DIR / f"{name}.jsonl"
    p_csv = OUT_DIR / f"{name}.csv"
    p_hex = OUT_DIR / f"{name}.hex"

    with p_jsonl.open("w") as fj:
        for r in rows:
            fj.write(json.dumps(r) + "\n")

    cols = [
        "cycle", "cfg_passthrough_all", "host_req_valid", "host_req_wr", "host_req_blk_addr",
        "host_req_user_ovr", "host_req_user_mode", "host_req_pt_bursts",
        "host_wdata_valid", "host_wdata_hex", "host_rdata_ready", "event_tag",
    ]
    with p_csv.open("w", newline="") as fc:
        w = csv.DictWriter(fc, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    with p_hex.open("w") as fh:
        for r in rows:
            fh.write(pack_hex_320b(r) + "\n")

    meta["files"] = {
        "jsonl": str(p_jsonl),
        "csv": str(p_csv),
        "hex_320b": str(p_hex),
        "hex_sha256": hashlib.sha256(p_hex.read_bytes()).hexdigest()[:16],
    }
    return meta


def main():
    assert RAW_NPZ.exists(), f"Missing {RAW_NPZ}"
    npz = np.load(RAW_NPZ)

    windows = {}
    # 1) cpu_gapbs_bfs (2,000 cycles: sparse stall-heavy graph traversal, 512B -> 4KB -> 512B!)
    rows_bfs, meta_bfs = build_window(
        "cpu_gapbs_bfs", 2000,
        npz["gapbs_bfs__ic"], npz["gapbs_bfs__addr"], npz["gapbs_bfs__flags"], npz["gapbs_bfs__data"],
        mode_schedule=[(0, 1, 0), (800, 2, 0), (1500, 1, 0)],
    )
    windows["cpu_gapbs_bfs"] = write_window("cpu_gapbs_bfs", rows_bfs, meta_bfs)

    # 2) cpu_duckdb (2,000 cycles: columnar OLAP analytics, 4KB -> 512B -> 4KB!)
    rows_db, meta_db = build_window(
        "cpu_duckdb", 2000,
        npz["columnar_duckdb__ic"], npz["columnar_duckdb__addr"], npz["columnar_duckdb__flags"], npz["columnar_duckdb__data"],
        mode_schedule=[(0, 2, 0), (900, 1, 0), (1450, 2, 0)],
    )
    windows["cpu_duckdb"] = write_window("cpu_duckdb", rows_db, meta_db)

    # 3) mode00_passthrough (1,500 cycles: Consumer Pass-Through + dynamic transitions + CSR kill-switch!)
    rows_pt, meta_pt = build_window(
        "mode00_passthrough", 1500,
        npz["gapbs_bfs__ic"], npz["gapbs_bfs__addr"], npz["gapbs_bfs__flags"], npz["gapbs_bfs__data"],
        mode_schedule=[
            (0, 0, 0),     # Pure Pass-Through via AXI USER mode=2'b00
            (450, 2, 0),   # Brief 4KB compressed burst (transitions codec_clk_en 0->1!)
            (700, 0, 0),   # Return to Pass-Through (codec_clk_en 1->0!)
            (1050, 1, 1),  # CSR cfg_passthrough_all=1 kill-switch overriding user_mode=2'b01!
            (1300, 0, 0),  # Clean Pass-Through drain
        ],
        alt_data=npz["columnar_duckdb__data"],
    )
    windows["mode00_passthrough"] = write_window("mode00_passthrough", rows_pt, meta_pt)

    manifest = {
        "schema": "stage2_cpu_pin_stimulus_v1.0",
        "source_traces": [
            "legion-wsl:/home/matt/arch_sim/traces_large/gapbs_bfs.llctrc",
            "legion-wsl:/home/matt/arch_sim/traces_large/columnar_duckdb.llctrc",
        ],
        "target_rtl_module": "pc_hbm3e_ctrl_cap_bw.v (Tri-Mode K=32/K=16 zsmalloc + Pass-Through)",
        "hex_320b_bit_layout": {
            "319": "cfg_passthrough_all",
            "318": "host_req_valid",
            "317": "host_req_wr",
            "316:296": "host_req_blk_addr[20:0]",
            "295": "host_req_user_ovr",
            "294:293": "host_req_user_mode[1:0] (0=PT, 1=512B, 2=4KB)",
            "292:285": "host_req_pt_bursts[7:0]",
            "284": "host_wdata_valid",
            "283": "host_rdata_ready",
            "282:256": "reserved_zero[26:0]",
            "255:0": "host_wdata[255:0] (real 256-bit .llctrc trace data beat)",
        },
        "windows": windows,
    }
    mp = OUT_DIR / "stage2_cpu_windows_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2))
    print(f"=== Stage-2 CPU Pin-Level Stimulus Windows Generated -> {mp} ===")
    for k, m in windows.items():
        mtc = m["mtc_4way_audit"]
        print(
            f"  {k:20s}: {m['total_cycles']:4d} cyc | reqs={m['total_host_reqs']:3d} (rd={m['read_reqs']:2d}, wr={m['write_reqs']:2d}, ow={m['overwrite_reqs']:2d}) "
            f"| idle={m['idle_stall_pct']:5.1f}% | MTC hit/miss={mtc['mtc_hits']:2d}/{mtc['mtc_misses']:2d} "
            f"| mode_trans={m['mode_transitions']} | real_256b_beats={m['real_nonzero_256b_wdata_beats']:3d} | sha={m['files']['hex_sha256']}"
        )


if __name__ == "__main__":
    main()
