#!/usr/bin/env python3
"""Stage-2 Real-CPU Verilator 5.055 Golden $readmemh Trace Generator.

Drives REAL 256-bit (32B HBM3E BL8) CPU trace payloads extracted from
legion-wsl:/home/matt/arch_sim/traces_large/{gapbs_bfs,columnar_duckdb}.llctrc
directly through %54's FINAL compiled Verilator 5.055 shared library
(`libhbm_final_rtl_cosim.so`, `cosim_stage1_abi.h`) with `rtl_pc_trace_open_readmemh()`!

Emits exact `$readmemh` `stimulus.hex` + `golden_expected.hex` + `meta.json`
matching `%54`'s `tb_stage2_trace_replay.v` schema (1,000-2,000 cycles each) for:
  1. cpu_gapbs_bfs_real/      — Real 512B BFS graph payloads + 4-way MTC thrash + real idle/stall gaps
  2. cpu_duckdb_real/         — Real 4KB+512B DuckDB columnar payloads + zsmalloc same/cross-class reuse + idle gaps
  3. mode00_passthrough_real/ — Real 256b payloads under mode=2'b00 Pass-Through + dynamic mode transitions + cfg_passthrough_all CSR kill-switch (codec_clk_en==0!)

Ready for immediate %55 FINAL .sdf iverilog -gspecify spot-check & %57 VCD power audit.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import time
from pathlib import Path

import numpy as np

STAGE2_DIR = Path("/home/matt/compression/hbm_sys_sim/cosim_stage2")
RAW_NPZ = STAGE2_DIR / "raw_samples/cpu_large_samples.npz"
V54_SO = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/cosim_stage1/libhbm_final_rtl_cosim.so")
OUT_DIR = STAGE2_DIR / "stage2_real_traces"


class RtlSubIn(ctypes.Structure):
    _fields_ = [
        ("host_req_valid", ctypes.c_uint8),
        ("host_req_wr", ctypes.c_uint8),
        ("host_req_blk_addr", ctypes.c_uint32),
        ("host_req_user_ovr", ctypes.c_uint8),
        ("host_req_user_mode", ctypes.c_uint8),
        ("host_req_pt_bursts", ctypes.c_uint8),
        ("host_wdata_valid", ctypes.c_uint8),
        ("host_wdata", ctypes.c_uint32 * 8),
        ("host_rdata_ready", ctypes.c_uint8),
        ("hbm_cmd_ready", ctypes.c_uint8),
        ("hbm_wdata_ready", ctypes.c_uint8),
        ("hbm_rdata_valid", ctypes.c_uint8),
        ("hbm_rdata", ctypes.c_uint32 * 8),
    ]


class RtlPcIn(ctypes.Structure):
    _fields_ = [
        ("rst_n", ctypes.c_uint8),
        ("csr_we", ctypes.c_uint8),
        ("csr_idx", ctypes.c_uint8),
        ("csr_base", ctypes.c_uint32),
        ("csr_mask", ctypes.c_uint32),
        ("csr_mode", ctypes.c_uint8),
        ("csr_tier_b", ctypes.c_uint8),
        ("csr_valid", ctypes.c_uint8),
        ("cfg_passthrough_all", ctypes.c_uint8),
        ("cfg_dyn_en", ctypes.c_uint8),
        ("cfg_dyn_4k", ctypes.c_uint8),
        ("cfg_dyn_512", ctypes.c_uint8),
        ("sub", RtlSubIn * 2),
    ]


class RtlPcTxnRes(ctypes.Structure):
    _fields_ = [
        ("rtl_cycles", ctypes.c_uint32),
        ("codec_clk_en_cycles", ctypes.c_uint32),
        ("hbm_cmds", ctypes.c_uint32),
        ("hbm_bursts", ctypes.c_uint32),
        ("resp_mode", ctypes.c_uint8),
        ("resp_passthrough", ctypes.c_uint8),
        ("mtc_hit", ctypes.c_uint8),
        ("bypass", ctypes.c_uint8),
        ("inplace", ctypes.c_uint8),
        ("resp_bursts", ctypes.c_uint8),
        ("timed_out", ctypes.c_uint8),
    ]


def load_v54():
    lib = ctypes.CDLL(str(V54_SO))
    lib.rtl_pc_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.rtl_pc_create.restype = ctypes.c_void_p
    lib.rtl_pc_destroy.argtypes = [ctypes.c_void_p]
    lib.rtl_pc_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
    lib.rtl_pc_prog_rmt.argtypes = [
        ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
    ]
    lib.rtl_pc_set_passthrough_all.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
    lib.rtl_pc_set_dyn_comp.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8]
    lib.rtl_pc_tick.argtypes = [ctypes.c_void_p, ctypes.POINTER(RtlPcIn), ctypes.c_void_p]
    lib.rtl_pc_exec_txn.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_uint8, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(RtlPcTxnRes),
    ]
    lib.rtl_pc_exec_txn.restype = ctypes.c_int
    lib.rtl_pc_trace_open_readmemh.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.rtl_pc_trace_open_readmemh.restype = ctypes.c_int
    lib.rtl_pc_trace_close.argtypes = [ctypes.c_void_p]
    lib.rtl_pc_get_cycles.argtypes = [ctypes.c_void_p]
    lib.rtl_pc_get_cycles.restype = ctypes.c_uint64
    return lib


def run_idle(lib, ctx, n_cyc: int, cfg_pt: int = 0, c4k: int = 64, c512: int = 9):
    pin = RtlPcIn()
    pin.rst_n = 1
    pin.cfg_passthrough_all = cfg_pt
    pin.cfg_dyn_en = 1
    pin.cfg_dyn_4k = c4k
    pin.cfg_dyn_512 = c512
    for s in range(2):
        pin.sub[s].hbm_cmd_ready = 1
        pin.sub[s].hbm_wdata_ready = 1
        pin.sub[s].host_rdata_ready = 1
    for _ in range(n_cyc):
        lib.rtl_pc_tick(ctx, ctypes.byref(pin), None)


def pack_real_u32_beats(data_256b: np.ndarray, start_rec: int, n_beats: int, mask_bypass_nibble: bool = True) -> np.ndarray:
    """Pack `n_beats` real 256-bit beats (n_beats * 8 uint32s) from real .llctrc 256B payloads."""
    raw = np.empty((n_beats, 32), dtype=np.uint8)
    n_recs = len(data_256b)
    for b in range(n_beats):
        rec = data_256b[(start_rec + (b // 8)) % n_recs]
        off = (b % 8) * 32
        raw[b] = rec[off : off + 32]
    u32 = np.ascontiguousarray(raw.view(np.uint32).reshape(-1))
    if mask_bypass_nibble:
        # Keep top nibble != 0xE on every beat so synthetic arbiter bypass isn't falsely tripped
        for b in range(n_beats):
            if (u32[b * 8 + 7] >> 28) == 0xE:
                u32[b * 8 + 7] = (u32[b * 8 + 7] & 0x0FFFFFFF) | 0x50000000
    return u32


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clean any stale legacy .trace files
    for stale in OUT_DIR.glob("*.trace"):
        stale.unlink()

    lib = load_v54()
    npz = np.load(RAW_NPZ)
    bfs_d, bfs_ic = npz["gapbs_bfs__data"], npz["gapbs_bfs__ic"]
    db_d = npz["columnar_duckdb__data"]

    manifest = {
        "schema": "cosim_stage1_abi.h $readmemh (tb_stage2_trace_replay.v compatible)",
        "verilator_so": str(V54_SO),
        "source_cpu_traces": "legion-wsl:/home/matt/arch_sim/traces_large/{gapbs_bfs,columnar_duckdb}.llctrc",
        "windows": {},
    }
    rbuf = np.zeros(128 * 8, dtype=np.uint32)

    def _finish_window(name: str, ctx, wdir: Path, stim_p: Path, exp_p: Path, stats: dict):
        cyc = int(lib.rtl_pc_get_cycles(ctx))
        lib.rtl_pc_trace_close(ctx)
        lib.rtl_pc_destroy(ctx)
        n_stim = sum(1 for ln in stim_p.read_text().splitlines() if ln.strip())
        n_exp = sum(1 for ln in exp_p.read_text().splitlines() if ln.strip())
        assert n_stim == n_exp and n_stim > 0, f"Line mismatch: stim={n_stim} exp={n_exp}"
        stats.update({
            "window_dir": str(wdir),
            "stimulus_hex": str(stim_p),
            "golden_expected_hex": str(exp_p),
            "total_cycles": cyc,
            "vector_lines": n_stim,
            "stim_kb": round(stim_p.stat().st_size / 1024.0, 1),
            "exp_kb": round(exp_p.stat().st_size / 1024.0, 1),
            "stim_sha256_16": hashlib.sha256(stim_p.read_bytes()).hexdigest()[:16],
            "exp_sha256_16": hashlib.sha256(exp_p.read_bytes()).hexdigest()[:16],
            "codec_clk_en_duty_pct": round(100.0 * stats["codec_clk_en_cyc"] / max(1, cyc), 2),
        })
        (wdir / "meta.json").write_text(json.dumps(stats, indent=2))
        manifest["windows"][name] = stats
        print(
            f"  [{name:24s}] {cyc:4d} cyc ({n_stim:4d} vec, {stats['stim_kb']:5.1f}+{stats['exp_kb']:5.1f} KB) | "
            f"txns={stats['txns']:2d} mtc={stats['mtc_hits']:2d}/{stats['mtc_misses']:2d} "
            f"inplace={stats['inplace']:2d} pt={stats['pt_txns']:2d} clk_en={stats['codec_clk_en_duty_pct']:5.1f}% errs={stats['errs']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 1) cpu_gapbs_bfs_real (~1,400-1,800 cycles: real 512B BFS payloads + 4-way MTC thrashing + real idle gaps!)
    # ------------------------------------------------------------------
    w1 = OUT_DIR / "cpu_gapbs_bfs_real"
    w1.mkdir(parents=True, exist_ok=True)
    s1, e1 = w1 / "stimulus.hex", w1 / "golden_expected.hex"
    ctx = lib.rtl_pc_create(0, 1, 1, 0x5601)
    assert lib.rtl_pc_trace_open_readmemh(ctx, str(s1).encode(), str(e1).encode(), 0) == 0
    lib.rtl_pc_reset(ctx, 0)
    lib.rtl_pc_prog_rmt(ctx, 0, 0x00000, 0x1F0000, 1, 1, 1)  # 512B Cap+BW
    lib.rtl_pc_prog_rmt(ctx, 1, 0x10000, 0x1F0000, 2, 1, 1)  # 4KB Cap+BW
    lib.rtl_pc_prog_rmt(ctx, 2, 0x20000, 0x1F0000, 0, 0, 1)  # Pass-Through
    st = {"txns": 0, "mtc_hits": 0, "mtc_misses": 0, "inplace": 0, "pt_txns": 0, "errs": 0, "idle_cycles": 0, "codec_clk_en_cyc": 0}
    res = RtlPcTxnRes()
    # 6 conflicting tags on MTC set 0 -> guarantees real 4-way PLRU evict + cold BTT refill + real BFS data!
    for k in range(6):
        blk = (k << 9)
        w32 = pack_real_u32_beats(bfs_d, k * 20, 16)
        lib.rtl_pc_set_dyn_comp(ctx, 1, 56, 6 + (k % 3))
        rc = lib.rtl_pc_exec_txn(ctx, 0, 1, blk, 16, 0, 1, w32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), None, 6, 4, ctypes.byref(res))
        st["txns"] += 1; st["errs"] += int(rc != 0 or res.timed_out != 0)
        st["mtc_hits"] += int(res.mtc_hit); st["mtc_misses"] += int(not res.mtc_hit)
        st["inplace"] += int(res.inplace); st["codec_clk_en_cyc"] += int(res.codec_clk_en_cycles)
        gap = max(24, min(64, int(abs(int(bfs_ic[k * 20 + 1]) - int(bfs_ic[k * 20])) // 4)))
        run_idle(lib, ctx, gap, 0, 56, 7); st["idle_cycles"] += gap
    # Same-class in-place overwrite + cross-class overwrite + MTC hit reads + cold thrash reads
    for k, wr, c5 in [(5, 1, 8), (4, 1, 11), (5, 0, 8), (4, 0, 11), (0, 0, 6), (1, 0, 7), (2, 0, 8), (3, 0, 6)]:
        blk = (k << 9)
        w32 = pack_real_u32_beats(bfs_d, 200 + k * 20, 16) if wr else None
        lib.rtl_pc_set_dyn_comp(ctx, 1, 56, c5)
        rc = lib.rtl_pc_exec_txn(
            ctx, 0, wr, blk, 16, 0, 1,
            w32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if wr else None,
            None if wr else rbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            6, 4, ctypes.byref(res),
        )
        st["txns"] += 1; st["errs"] += int(rc != 0 or res.timed_out != 0)
        st["mtc_hits"] += int(res.mtc_hit); st["mtc_misses"] += int(not res.mtc_hit)
        st["inplace"] += int(res.inplace); st["codec_clk_en_cyc"] += int(res.codec_clk_en_cycles)
        gap = 40
        run_idle(lib, ctx, gap, 0, 56, c5); st["idle_cycles"] += gap
    _finish_window("cpu_gapbs_bfs_real", ctx, w1, s1, e1, st)

    # ------------------------------------------------------------------
    # 2) cpu_duckdb_real (~1,600-1,950 cycles: real 4KB+512B DuckDB payloads + zsmalloc same/cross-class reuse + idle gaps!)
    # ------------------------------------------------------------------
    w2 = OUT_DIR / "cpu_duckdb_real"
    w2.mkdir(parents=True, exist_ok=True)
    s2, e2 = w2 / "stimulus.hex", w2 / "golden_expected.hex"
    ctx = lib.rtl_pc_create(0, 1, 1, 0x5602)
    assert lib.rtl_pc_trace_open_readmemh(ctx, str(s2).encode(), str(e2).encode(), 0) == 0
    lib.rtl_pc_reset(ctx, 0)
    lib.rtl_pc_prog_rmt(ctx, 0, 0x00000, 0x1F0000, 1, 1, 1)
    lib.rtl_pc_prog_rmt(ctx, 1, 0x10000, 0x1F0000, 2, 1, 1)
    lib.rtl_pc_prog_rmt(ctx, 2, 0x20000, 0x1F0000, 0, 0, 1)
    st = {"txns": 0, "mtc_hits": 0, "mtc_misses": 0, "inplace": 0, "pt_txns": 0, "errs": 0, "idle_cycles": 0, "codec_clk_en_cyc": 0}
    seq_db = [
        (1, 0x10040, 128, 2, 20, 4, 0),    # 4KB cold write (cls=4, 20 bursts — DuckDB compresses ~6x!)
        (1, 0x10040, 128, 2, 19, 4, 40),   # 4KB same-class in-place overwrite (cls=4 -> inplace=1!)
        (1, 0x10040, 128, 2, 32, 4, 80),   # 4KB cross-class grow (cls=4 -> cls=7 -> LIFO push!)
        (1, 0x10080, 128, 2, 20, 4, 120),  # 4KB new block pops exact freed cls=4 LIFO slot!
        (1, 0x00100, 16,  1, 20, 4, 160),  # 512B index write (dynamic mode transition 4KB -> 512B!)
        (0, 0x00100, 16,  1, 20, 4, 0),    # 512B index read (MTC hit!)
        (0, 0x10040, 128, 2, 32, 4, 0),    # 4KB columnar scan read (MTC hit!)
        (0, 0x10080, 128, 2, 20, 4, 0),    # 4KB columnar scan read (MTC hit!)
    ]
    for idx, (wr, blk, nb, m, c4, c5, rec_off) in enumerate(seq_db):
        lib.rtl_pc_set_dyn_comp(ctx, 1, c4, c5)
        w32 = pack_real_u32_beats(db_d, rec_off, nb) if wr else None
        rc = lib.rtl_pc_exec_txn(
            ctx, 0, wr, blk, nb, 0, m,
            w32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if wr else None,
            None if wr else rbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            4, 2, ctypes.byref(res),
        )
        st["txns"] += 1; st["errs"] += int(rc != 0 or res.timed_out != 0)
        st["mtc_hits"] += int(res.mtc_hit); st["mtc_misses"] += int(not res.mtc_hit)
        st["inplace"] += int(res.inplace); st["codec_clk_en_cyc"] += int(res.codec_clk_en_cycles)
        gap = 55 if (idx % 2 == 0) else 35
        run_idle(lib, ctx, gap, 0, c4, c5); st["idle_cycles"] += gap
    _finish_window("cpu_duckdb_real", ctx, w2, s2, e2, st)

    # ------------------------------------------------------------------
    # 3) mode00_passthrough_real (~1,200-1,500 cycles: mode=2'b00 PT + dynamic transition + cfg_passthrough_all=1 kill-switch!)
    # ------------------------------------------------------------------
    w3 = OUT_DIR / "mode00_passthrough_real"
    w3.mkdir(parents=True, exist_ok=True)
    s3, e3 = w3 / "stimulus.hex", w3 / "golden_expected.hex"
    ctx = lib.rtl_pc_create(0, 1, 1, 0x5603)
    assert lib.rtl_pc_trace_open_readmemh(ctx, str(s3).encode(), str(e3).encode(), 0) == 0
    lib.rtl_pc_reset(ctx, 0)
    lib.rtl_pc_prog_rmt(ctx, 0, 0x00000, 0x1F0000, 1, 1, 1)
    lib.rtl_pc_prog_rmt(ctx, 1, 0x10000, 0x1F0000, 2, 1, 1)
    lib.rtl_pc_prog_rmt(ctx, 2, 0x20000, 0x1F0000, 0, 0, 1)  # Pass-Through region!
    st = {"txns": 0, "mtc_hits": 0, "mtc_misses": 0, "inplace": 0, "pt_txns": 0, "errs": 0, "idle_cycles": 0, "codec_clk_en_cyc": 0}
    # Phase A: Pure Pass-Through (mode=00) 2B (64B line), 16B (512B), 32B (1KB) bursts w/ real BFS/DuckDB beats
    for i, (nb, blk) in enumerate([(2, 0x20000), (2, 0x20008), (16, 0x20040), (32, 0x20080), (2, 0x20000), (16, 0x20040), (32, 0x20080)]):
        wr = 1 if i < 4 else 0
        w32 = pack_real_u32_beats(bfs_d if (i % 2 == 0) else db_d, i * 16, nb, mask_bypass_nibble=False) if wr else None
        rc = lib.rtl_pc_exec_txn(
            ctx, 0, wr, blk, nb, 0, 0,
            w32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if wr else None,
            None if wr else rbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            2, 2, ctypes.byref(res),
        )
        st["txns"] += 1; st["errs"] += int(rc != 0 or res.timed_out != 0)
        st["pt_txns"] += int(res.resp_passthrough); st["codec_clk_en_cyc"] += int(res.codec_clk_en_cycles)
        run_idle(lib, ctx, 32, 0, 56, 7); st["idle_cycles"] += 32
    # Phase B: Dynamic transition PT -> 512B Compressed (codec_clk_en 0->1!) -> back to PT via cfg_passthrough_all=1 kill-switch!
    w32 = pack_real_u32_beats(db_d, 300, 16)
    rc = lib.rtl_pc_exec_txn(ctx, 0, 1, 0x00020, 16, 1, 1, w32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), None, 4, 2, ctypes.byref(res))
    st["txns"] += 1; st["errs"] += int(rc != 0 or res.timed_out != 0)
    st["mtc_hits"] += int(res.mtc_hit); st["mtc_misses"] += int(not res.mtc_hit)
    st["codec_clk_en_cyc"] += int(res.codec_clk_en_cycles)
    run_idle(lib, ctx, 40, 0, 56, 7); st["idle_cycles"] += 40
    # Assert global CSR kill-switch cfg_passthrough_all=1 while addressing compressed regions!
    lib.rtl_pc_set_passthrough_all(ctx, 1)
    for i, (wr, blk, nb) in enumerate([(1, 0x00040, 2), (0, 0x00040, 2), (1, 0x10040, 16), (0, 0x10040, 16)]):
        w32 = pack_real_u32_beats(bfs_d, 400 + i * 16, nb, mask_bypass_nibble=False) if wr else None
        rc = lib.rtl_pc_exec_txn(
            ctx, 0, wr, blk, nb, 1, 2,  # user_mode=2 (4KB) overridden to Pass-Through by cfg_passthrough_all=1!
            w32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if wr else None,
            None if wr else rbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            2, 2, ctypes.byref(res),
        )
        st["txns"] += 1; st["errs"] += int(rc != 0 or res.timed_out != 0)
        st["pt_txns"] += int(res.resp_passthrough); st["codec_clk_en_cyc"] += int(res.codec_clk_en_cycles)
        run_idle(lib, ctx, 48, 1, 56, 7); st["idle_cycles"] += 48
    # Extra idle drain window under Pass-Through to measure codec_clk_en==0 quiescent power
    run_idle(lib, ctx, 400, 1, 56, 7); st["idle_cycles"] += 400
    _finish_window("mode00_passthrough_real", ctx, w3, s3, e3, st)

    manifest["elapsed_s"] = round(time.perf_counter() - t0, 2)
    mp = OUT_DIR / "stage2_real_traces_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2))
    print(f"=== Stage-2 Real-CPU Verilator 5.055 Golden $readmemh Traces Complete in {manifest['elapsed_s']}s -> {mp} ===")


if __name__ == "__main__":
    main()
