#!/usr/bin/env python3
"""Build libhbm_dramcache_rtl_cosim.so (Verilator 5.055, <=4 threads) linking:
  - UNMODIFIED %50 pc_hbm3e_ctrl_dramcache.v
  - ALL 18/18 canonical %53 BSIM4 SRAM/ROM/AVFS behavioral models (ZERO black boxes!)
  - Exact extern "C" ABI matching /home/matt/compression/hbm_sys_sim/dram_cache_lazy/DRAMCACHE_RTL_COSIM_ABI.h
and execute comprehensive C + Python ctypes verification + Kcyc/s throughput benchmark.
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff")
SRAM_DIR = ROOT / "sram_18"
RTL_CTRL = Path("/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache/rtl/pc_hbm3e_ctrl_dramcache.v")
TOP_V = ROOT / "dramcache_stage1_top.v"
BRIDGE_CPP = ROOT / "dramcache_stage1_bridge.cpp"
ABI_H = Path("/home/matt/compression/hbm_sys_sim/dram_cache_lazy/DRAMCACHE_RTL_COSIM_ABI.h")
OBJ_DIR = ROOT / "obj_stage1"
SO_PATH = ROOT / "libhbm_dramcache_rtl_cosim.so"
RPT_PATH = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/reports/dramcache_stage1_bridge_test.json")

VERILATOR = "/home/matt/.local/oss-cad-suite/bin/verilator"
CXX = "g++"

SRAM_18_FILES = [
    "blk_avfs_canary_500.v",
    "sram_mtc_16kb_6t.v",
    "sram_dbc_16kb_6t.v",
    "sram_mbpf_512b_6t.v",
    "sram_beatbuf_8kb_6t.v",
    "sram_mtc_9kb_6t.v",
    "sram_ltag_2kb_6t.v",
    "sram_copy_24kb_6t.v",
    "sram_copy_36kb_6t.v",
    "sram_copy_72kb_6t.v",
    "sram_hfv3_72kb_6t.v",
    "sram_rec_80kb_6t.v",
    "sram_rec_112kb_6t.v",
    "rom_lean_4p75kb.v",
    "rom_d1_5p5kb.v",
    "rom_d2_12kb.v",
    "rom_d3_18kb.v",
    "rom_d5_48kb.v",
]


def build_shared_lib() -> float:
    OBJ_DIR.mkdir(parents=True, exist_ok=True)
    sram_paths = [str(SRAM_DIR / f) for f in SRAM_18_FILES]
    for p in sram_paths:
        assert Path(p).exists(), f"Missing canonical %53 model: {p}"
    assert RTL_CTRL.exists(), f"Missing %50 RTL: {RTL_CTRL}"
    assert ABI_H.exists(), f"Missing %39 ABI header: {ABI_H}"

    t0 = time.perf_counter()
    all_a = OBJ_DIR / "Vdramcache_stage1_top__ALL.a"
    newest_v = max(p.stat().st_mtime for p in [TOP_V, RTL_CTRL, *(SRAM_DIR / f for f in SRAM_18_FILES)])
    if not (all_a.exists() and all_a.stat().st_mtime >= newest_v):
        # 1. Verilate dramcache_stage1_top + pc_hbm3e_ctrl_dramcache + all 18/18 %53 SRAM/ROM/AVFS models
        v_cmd = [
            VERILATOR, "--cc",
            "-O2", "--output-split", "2500", "--x-assign", "0", "--no-timing",
            "-Wno-MULTITOP", "-Wno-WIDTH", "-Wno-UNUSED", "-Wno-UNOPTFLAT",
            "-Wno-PINMISSING", "-Wno-BLKSEQ", "-Wno-LITENDIAN",
            "-Wno-WIDTHTRUNC", "-Wno-WIDTHEXPAND", "-Wno-TIMESCALEMOD", "-Wno-USEBEFOREDECL",
            "--top-module", "dramcache_stage1_top",
            "--Mdir", str(OBJ_DIR),
            "-CFLAGS", "-O2 -fPIC",
            str(TOP_V), str(RTL_CTRL), *sram_paths,
        ]
        print("[BUILD] Verilating dramcache_stage1_top + pc_hbm3e_ctrl_dramcache + 18/18 %53 models...", flush=True)
        subprocess.run(v_cmd, check=True)

        # 2. Build Verilated archive with -j 4 (strictly <= 4 threads!)
        print("[BUILD] Compiling Verilated C++ objects (-j 4, -fPIC)...", flush=True)
        subprocess.run(
            ["make", "-j", "4", "-C", str(OBJ_DIR), "-f", "Vdramcache_stage1_top.mk",
             "OPT_FAST=-O2 -fPIC", "CXXFLAGS=-fPIC"],
            check=True,
        )
    else:
        print("[BUILD] Reusing up-to-date Verilated archive Vdramcache_stage1_top__ALL.a", flush=True)

    # 3. Compile bridge & link into standalone position-independent shared library .so
    verilator_root = subprocess.run(
        [VERILATOR, "-getenv", "VERILATOR_ROOT"], capture_output=True, text=True, check=True
    ).stdout.strip()
    vinc = f"{verilator_root}/include"
    bridge_o = OBJ_DIR / "dramcache_stage1_bridge.o"
    verilated_o = OBJ_DIR / "verilated_pic.o"
    verilated_threads_o = OBJ_DIR / "verilated_threads_pic.o"

    subprocess.run(
        [CXX, "-O2", "-fPIC", "-std=c++17", f"-I{OBJ_DIR}", f"-I{vinc}", f"-I{vinc}/vltstd",
         "-c", str(BRIDGE_CPP), "-o", str(bridge_o)],
        check=True,
    )
    subprocess.run(
        [CXX, "-O2", "-fPIC", "-std=c++17", f"-I{vinc}", f"-I{vinc}/vltstd",
         "-c", f"{vinc}/verilated.cpp", "-o", str(verilated_o)],
        check=True,
    )
    subprocess.run(
        [CXX, "-O2", "-fPIC", "-std=c++17", f"-I{vinc}", f"-I{vinc}/vltstd",
         "-c", f"{vinc}/verilated_threads.cpp", "-o", str(verilated_threads_o)],
        check=True,
    )
    subprocess.run(
        [CXX, "-shared", "-O2", "-fPIC", "-o", str(SO_PATH),
         str(bridge_o), str(verilated_o), str(verilated_threads_o),
         "-Wl,--whole-archive", str(OBJ_DIR / "Vdramcache_stage1_top__ALL.a"), "-Wl,--no-whole-archive",
         "-lpthread"],
        check=True,
    )
    dt = round(time.perf_counter() - t0, 2)
    print(f"[BUILD] SUCCESS: {SO_PATH} ({SO_PATH.stat().st_size / 1024:.1f} KB) in {dt}s", flush=True)
    return dt


class DcRtlAccessResult(ctypes.Structure):
    _fields_ = [
        ("rtl_total_cyc", ctypes.c_uint32),
        ("codec_clk_en_cyc", ctypes.c_uint32),
        ("hbm_rd_bursts", ctypes.c_uint32),
        ("hbm_wr_bursts", ctypes.c_uint32),
        ("tag_hbm_rd_bursts", ctypes.c_uint32),
        ("bk_rd_bytes", ctypes.c_uint32),
        ("bk_wr_bytes", ctypes.c_uint32),
        ("psel_k", ctypes.c_uint16),
        ("psel_mode", ctypes.c_uint16),
        ("dram_hit", ctypes.c_uint8),
        ("hit_type", ctypes.c_uint8),
        ("mtc_hit", ctypes.c_uint8),
        ("dbc_hit", ctypes.c_uint8),
        ("mbpf_bypass", ctypes.c_uint8),
        ("lazy_comp_trig", ctypes.c_uint8),
        ("active_chunk_mode", ctypes.c_uint8),
        ("target_mode", ctypes.c_uint8),
        ("chunk_draining", ctypes.c_uint8),
        ("compaction_ops", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


def test_shared_lib(build_s: float) -> dict:
    assert ctypes.sizeof(DcRtlAccessResult) == 44, f"Unexpected struct size {ctypes.sizeof(DcRtlAccessResult)}"
    lib = ctypes.CDLL(str(SO_PATH))

    lib.dc_rtl_create.argtypes = [ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint32]
    lib.dc_rtl_create.restype = ctypes.c_void_p
    lib.dc_rtl_destroy.argtypes = [ctypes.c_void_p]
    lib.dc_rtl_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8]
    lib.dc_rtl_set_chunk_mode_csr.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8]
    lib.dc_rtl_set_ctrl_cfgs.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint8]
    lib.dc_rtl_access_64b.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.POINTER(DcRtlAccessResult),
    ]
    lib.dc_rtl_access_64b.restype = ctypes.c_int
    lib.dc_rtl_tick_idle.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    lib.dc_rtl_tick_idle.restype = ctypes.c_uint32
    lib.dc_rtl_trace_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.dc_rtl_trace_start.restype = ctypes.c_int
    lib.dc_rtl_trace_stop.argtypes = [ctypes.c_void_p]
    lib.dc_rtl_trace_stop.restype = ctypes.c_int

    res = DcRtlAccessResult()
    checks = {}

    # Create controller (DDR5 256 GB/s, RTT=80 cyc, U0 512B decode=17 cyc)
    ctx = lib.dc_rtl_create(0, 1, 256, 80, 17, 42)
    assert ctx, "dc_rtl_create returned NULL"

    # Start Stage-2 pin-level trace recording BEFORE reset so cycle 0 starts at rst_n=0 (zero hidden warmup!)
    trace_base = str(ROOT / "smoke_stage2_trace")
    assert lib.dc_rtl_trace_start(ctx, trace_base.encode(), 2000) == 0

    # Reset with prefill_stale_flag=1 (zero empty-cache shortcut!)
    lib.dc_rtl_reset(ctx, 1, 1)
    # Lock leader chunks explicitly via CSR API
    lib.dc_rtl_set_chunk_mode_csr(ctx, 0, 0, 1)
    lib.dc_rtl_set_chunk_mode_csr(ctx, 1, 1, 1)

    # --- Test 1: Mode 2'b00 (1w_64B + SD) on Leader Chunk 0 (phys_addr = 0x0000_0000 + 18*4KB = chunk 0) ---
    # Use blk[7:3]=3 (addr = 0x18 * 512 = 0x3000 -> wait: page4k = 3 -> chunk 3! For chunk 0, page4k = 18*1 = 18 -> 0x12000, blk=0x90 -> blk[7:3]=2 -> follower!)
    addr_1w = 18 * 4096 + 2 * 64  # page4k=18 -> chunk 0, blk=0x90 (blk[7:3]=2 -> K=4 follower!), subline=2
    byp_hits = 0
    for k in range(3):
        rc = lib.dc_rtl_access_64b(ctx, addr_1w, 0, 0, 6, 12, 60, 192, ctypes.byref(res))
        assert rc == 0 and res.active_chunk_mode == 0 and res.codec_clk_en_cyc == 0, f"1w miss {k}: rc={rc} mode={res.active_chunk_mode} clken={res.codec_clk_en_cyc}"
        if res.mbpf_bypass:
            byp_hits += 1
    # 4th miss promotes into HBM!
    rc = lib.dc_rtl_access_64b(ctx, addr_1w, 0, 0, 6, 12, 60, 192, ctypes.byref(res))
    assert rc == 0 and res.mbpf_bypass == 0 and res.codec_clk_en_cyc == 0 and res.hbm_wr_bursts == 2
    # 5th access is an inline-ECC HIT in HBM!
    rc = lib.dc_rtl_access_64b(ctx, addr_1w, 0, 0, 6, 12, 60, 192, ctypes.byref(res))
    assert rc == 0 and res.dram_hit == 1 and res.codec_clk_en_cyc == 0 and res.bk_rd_bytes == 0
    checks["test1_1w64b_mbpf_promote_hit"] = {
        "pass": byp_hits == 3 and res.dram_hit == 1 and res.codec_clk_en_cyc == 0,
        "k4_bypasses": byp_hits,
        "hit_cyc": res.rtl_total_cyc,
        "hit_hbm_rd_bursts": res.hbm_rd_bursts,
    }
    print(f"[STAGE1 CHECK 1] 1w_64B+SD: {checks['test1_1w64b_mbpf_promote_hit']}", flush=True)

    # --- Test 2: Mode 2'b01 (Q4_64T_512B) on Chunk 2 (page4k=128 -> chunk 2, blk[7:3]=0 -> K=1 leader) ---
    # With BUG-10c (ST_DC_SETHDR_DAT), Q4 page-miss promote reads 4B hash vec + 1B set-hdr (h_addr+68) = 5 tag bursts!
    addr_q4 = 128 * 4096  # page4k=128 -> chunk 2, blk[7:3]=0 -> K=1 leader (immediate 512B promote!)
    rc = lib.dc_rtl_access_64b(ctx, addr_q4, 0, 0, 6, 12, 60, 192, ctypes.byref(res))
    assert rc == 0 and res.active_chunk_mode == 1 and res.mtc_hit == 0 and res.tag_hbm_rd_bursts == 5 and res.bk_rd_bytes == 512, (
        f"Test2 failed: rc={rc} mode={res.active_chunk_mode} mtc={res.mtc_hit} tag_b={res.tag_hbm_rd_bursts} bk={res.bk_rd_bytes}"
    )
    miss_tag_bursts = res.tag_hbm_rd_bursts
    miss_cyc = res.rtl_total_cyc
    # Second access to same 512B sector -> MTC HIT + WAY_UNCOMP HIT (0 tag probes, 0 backing, 0 codec!)
    rc = lib.dc_rtl_access_64b(ctx, addr_q4 + 64, 0, 0, 6, 12, 60, 192, ctypes.byref(res))
    assert rc == 0 and res.mtc_hit == 1 and res.dram_hit == 1 and res.tag_hbm_rd_bursts == 0 and res.bk_rd_bytes == 0 and res.codec_clk_en_cyc == 0
    checks["test2_q4_tag_probe_mtc_hit"] = {
        "pass": True,
        "cold_miss_tag_bursts": miss_tag_bursts,
        "cold_miss_cyc": miss_cyc,
        "hot_mtc_hit_cyc": res.rtl_total_cyc,
        "hot_hit_type": res.hit_type,
    }
    print(f"[STAGE1 CHECK 2] Q4_64T_512B TagProbe+MTC: {checks['test2_q4_tag_probe_mtc_hit']}", flush=True)

    # --- Test 3: WAY_ZERO write reclaim + 0-HBM read hit ---
    addr_zero = addr_q4 + 3 * 512  # subsector 3 of same 4KB page
    rc = lib.dc_rtl_access_64b(ctx, addr_zero, 1, 1, 6, 12, 60, 192, ctypes.byref(res))
    assert rc == 0 and res.hbm_wr_bursts == 0
    rc = lib.dc_rtl_access_64b(ctx, addr_zero, 0, 0, 6, 12, 60, 192, ctypes.byref(res))
    assert rc == 0 and res.dram_hit == 1 and res.hit_type == 3 and res.hbm_rd_bursts == 0 and res.codec_clk_en_cyc == 0
    checks["test3_way_zero_reclaim"] = {
        "pass": True,
        "zero_rd_cyc": res.rtl_total_cyc,
        "zero_hit_type": res.hit_type,
        "zero_hbm_rd_bursts": res.hbm_rd_bursts,
    }
    print(f"[STAGE1 CHECK 3] WAY_ZERO Reclaim: {checks['test3_way_zero_reclaim']}", flush=True)

    # --- Test 4: Idle tick (0 codec_clk_en) & Stage-2 trace verification ---
    idle_clken = ctypes.c_uint32(999)
    n_idle = lib.dc_rtl_tick_idle(ctx, 200, ctypes.byref(idle_clken))
    assert n_idle == 200 and idle_clken.value == 0
    assert lib.dc_rtl_trace_stop(ctx) == 0
    stim_lines = sum(1 for _ in open(trace_base + "_stimulus.hex"))
    gold_lines = sum(1 for _ in open(trace_base + "_golden.hex"))
    meta = json.loads(Path(trace_base + "_meta.json").read_text())
    assert stim_lines == gold_lines == meta["cycles"] and stim_lines > 300
    assert meta["starts_from_reset"] is True and meta["stimulus_bits"] == 1280 and meta["golden_bits"] == 1152

    # Open-loop 4-state iverilog Stage-2 replay verification (0-cycle / 0-bit / 0-X-prop check!)
    iverilog = "/home/matt/.local/oss-cad-suite/bin/iverilog"
    vvp = "/home/matt/.local/oss-cad-suite/bin/vvp"
    replay_bin = ROOT / "sim_stage2_replay_check"
    sram5 = [str(SRAM_DIR / f) for f in ("sram_mtc_16kb_6t.v", "sram_dbc_16kb_6t.v", "sram_mbpf_512b_6t.v", "sram_beatbuf_8kb_6t.v", "blk_avfs_canary_500.v")]
    subprocess.run(
        [iverilog, "-g2005", "-o", str(replay_bin), *sram5, str(RTL_CTRL), str(TOP_V), str(ROOT / "tb_dramcache_stage2_replay.v")],
        check=True, capture_output=True, text=True,
    )
    rep_out = subprocess.run(
        [vvp, str(replay_bin), f"+STIM={trace_base}_stimulus.hex", f"+GOLD={trace_base}_golden.hex", f"+N_CYC={stim_lines}"],
        check=True, capture_output=True, text=True, timeout=60,
    ).stdout
    print(f"[STAGE2 OPEN-LOOP REPLAY] {rep_out.strip()}", flush=True)
    assert "DRAMCACHE_STAGE2_REPLAY_PASS" in rep_out, f"Open-loop Stage-2 replay failed!\n{rep_out}"

    checks["test4_idle_and_stage2_trace"] = {
        "pass": True,
        "idle_codec_clk_en_cyc": idle_clken.value,
        "trace_cycles_dumped": stim_lines,
        "starts_from_reset": meta["starts_from_reset"],
        "stimulus_bits": meta["stimulus_bits"],
        "golden_bits": meta["golden_bits"],
        "open_loop_4state_replay_pass": True,
    }
    print(f"[STAGE1 CHECK 4] Idle + Stage-2 Trace: {checks['test4_idle_and_stage2_trace']}", flush=True)

    # --- Test 5: Mode 2'b11 (Raw Pass-Through) ---
    lib.dc_rtl_reset(ctx, 3, 0)
    rc = lib.dc_rtl_access_64b(ctx, 0x10000, 1, 0, 6, 4, 4, 192, ctypes.byref(res))
    assert rc == 0 and res.codec_clk_en_cyc == 0 and res.bk_rd_bytes == 0 and res.bk_wr_bytes == 0
    rc = lib.dc_rtl_access_64b(ctx, 0x10000, 0, 0, 6, 4, 4, 192, ctypes.byref(res))
    assert rc == 0 and res.codec_clk_en_cyc == 0 and res.hbm_rd_bursts == 2
    checks["test5_raw_passthrough"] = {"pass": True, "pt_rd_cyc": res.rtl_total_cyc, "codec_clk_en_cyc": res.codec_clk_en_cyc}
    print(f"[STAGE1 CHECK 5] Raw Pass-Through: {checks['test5_raw_passthrough']}", flush=True)

    # --- Test 6: Sustained Speed Benchmark (2,000 live RTL accesses on DDR5 Q4_64T_512B w/ stale prefill) ---
    lib.dc_rtl_reset(ctx, 1, 1)
    t0 = time.perf_counter()
    tot_cyc = 0
    tot_hits = 0
    tot_mtc = 0
    tot_tag_b = 0
    N_BENCH = 2000
    for i in range(N_BENCH):
        # Realistic working set: 128 hot 4KB pages + occasional cold misses
        pg = (i * 37) % 160
        sec = (i * 5) % 8
        subl = i % 8
        paddr = (pg << 12) | (sec << 9) | (subl << 6)
        is_wr = 1 if (i % 5 == 0) else 0
        rc = lib.dc_rtl_access_64b(ctx, paddr, is_wr, 0, 6, 10, 40, 192, ctypes.byref(res))
        assert rc == 0, f"Bench access {i} failed rc={rc}"
        tot_cyc += res.rtl_total_cyc
        tot_hits += res.dram_hit
        tot_mtc += res.mtc_hit
        tot_tag_b += res.tag_hbm_rd_bursts
    dt = time.perf_counter() - t0
    kcyc_s = (tot_cyc / 1000.0) / dt
    checks["test6_sustained_speed_bench"] = {
        "pass": True,
        "accesses": N_BENCH,
        "total_rtl_cycles": tot_cyc,
        "wall_s": round(dt, 3),
        "kcyc_per_s": round(kcyc_s, 1),
        "accesses_per_s": round(N_BENCH / dt, 1),
        "dram_hits": tot_hits,
        "mtc_hits": tot_mtc,
        "tag_hbm_rd_bursts": tot_tag_b,
        "final_psel_mode": res.psel_mode,
        "final_psel_k": res.psel_k,
        "final_target_mode": res.target_mode,
    }
    print(f"[STAGE1 BENCH] {N_BENCH} live accesses ({tot_cyc} RTL cyc) in {dt:.3f}s -> {kcyc_s:.1f} Kcyc/s!", flush=True)

    # --- Test 7: BUG-10c Steady-State Lazy-Victim Compression + dc_rtl_set_ctrl_cfgs ---
    # Under prefill_stale_flag=1 (4 incomp + 60 comp), first 4 page-miss promotes to the SAME Q4 set
    # evict the 4 stale incomp=1 ways (0 codec), and the 5th triggers REAL lazy-victim compression (codec_clk_en>0)!
    lib.dc_rtl_reset(ctx, 1, 1)
    lib.dc_rtl_set_ctrl_cfgs(ctx, 8, 4, 2)
    lazy_seen = 0
    lazy_clken = 0
    # Same Q4 set_idx ({chunk[2:0], blk[10:3]}): stride by 9 * 256 = 2304 pages keeps chunk_id=2 & set_idx identical
    # (within 64MB) and keeps blk[7:3]=0 (K=1 leader -> immediate promote!)
    for m in range(7):
        paddr_same_set = (128 + m * 2304) * 4096
        rc = lib.dc_rtl_access_64b(ctx, paddr_same_set, 0, 0, 6, 10, 40, 192, ctypes.byref(res))
        assert rc == 0
        if res.lazy_comp_trig:
            lazy_seen += 1
            lazy_clken += res.codec_clk_en_cyc
    assert lazy_seen >= 2 and lazy_clken > 0, f"Expected lazy-victim compression on full set! lazy={lazy_seen} clken={lazy_clken}"
    checks["test7_bug10c_lazy_victim_and_ctrl_cfgs"] = {
        "pass": True,
        "lazy_comp_triggers": lazy_seen,
        "lazy_codec_clk_en_cyc": lazy_clken,
    }
    print(f"[STAGE1 CHECK 7] BUG-10c Lazy-Victim + ctrl_cfgs: {checks['test7_bug10c_lazy_victim_and_ctrl_cfgs']}", flush=True)

    lib.dc_rtl_destroy(ctx)

    report = {
        "so_path": str(SO_PATH),
        "so_bytes": SO_PATH.stat().st_size,
        "abi_header": str(ABI_H),
        "rtl_ctrl": str(RTL_CTRL),
        "sram_models_linked": SRAM_18_FILES,
        "build_s": build_s,
        "all_pass": all(v["pass"] for v in checks.values()),
        "checks": checks,
    }
    RPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RPT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[SAVED] {RPT_PATH} | ALL_PASS={report['all_pass']}", flush=True)
    return report


if __name__ == "__main__":
    bs = build_shared_lib()
    test_shared_lib(bs)
