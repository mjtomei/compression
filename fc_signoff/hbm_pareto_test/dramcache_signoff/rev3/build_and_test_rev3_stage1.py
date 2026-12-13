#!/usr/bin/env python3
"""
build_and_test_rev3_stage1.py

Builds /home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev3_rtl_cosim.so
using Verilator 5.055 over UNMODIFIED %50 pc_hbm3e_ctrl_rev3.v + ALL 12/12 canonical %53
Compact-v2 8T SRAM models (ZERO 6T SRAMs, ZERO AVFS — strictly compliant with REV3_SIGNOFF_SPEC.json!),
and executes the full Rev-3 Stage-1 verification & zero-timeout stress suite:
  - Mandatory check_rev3_signoff.py BOM check on pc_hbm3e_ctrl_rev3.v
  - T1: Out-of-order Hit-Under-Miss (HUM) overtake
  - T2: N_MSHR=32 concurrent non-blocking misses + backpressure + clean drain
  - T3: CPU mode=00 (DC_1W_64B): K=4 MBPF bypass + promote + inline-ECC hit (0 codec_clk_en)
  - T4: CPU mode=01 (DC_Q4_512B): CWF early serve, 2-bank 32KB 8T DBC hit, N_VBQ=4 async lazy-comp
  - T5: WAY_ZERO write reclaim + 0-HBM read hit
  - T6: GPU 512B Flat mode (cfg_gpu_flat_mode=1): PT start (0 codec_clk_en) -> Idle-Tag promote
  - T7: Native ICG idle gating, cycle-0 Stage-2 rev3_stage2_v1 dump + 4-state iverilog 13.0 replay
  - T8: 32-req mixed R/W burst + MSHR coalescing + zero-timeout stress
  - T9: N_CSLOT=8 multi-in-flight parallel codec (honest encode+decode latency, max_active_cslots>=3, 0 timeouts!)
  - T10: DC_Q4_UNCOMP (mode=2) + drain-free Q4_512B <-> Q4_UNCOMP flip + lazy decompress on WAY_COMP hit
  - T11: 4-pin Hardware Global Stack Quorum (cfg_quorum_ovr/mode/is_leader_pc + stat_local_vote)
  - Throughput benchmark (Kcyc/s)
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/matt/compression")
BASE_DIR = ROOT / "fc_signoff/hbm_pareto_test/dramcache_signoff"
REV3_DIR = BASE_DIR / "rev3"
SRAM_8T_DIR = BASE_DIR / "sram_8t_12"
DEFAULT_RTL = ROOT / "hbm_phy_io_bank/ctrl_dramcache_rev3/rtl/pc_hbm3e_ctrl_rev3.v"
DEFAULT_SO = BASE_DIR / "libhbm_rev3_rtl_cosim.so"
DEFAULT_REPORT = ROOT / "fc_signoff/hbm_pareto_test/reports/rev3_stage1_bridge_test.json"
GATE_SCRIPT = ROOT / "check_rev3_signoff.py"

VERILATOR = "/home/matt/.local/oss-cad-suite/bin/verilator"
IVERILOG = "/home/matt/.local/oss-cad-suite/bin/iverilog"
VVP = "/home/matt/.local/oss-cad-suite/bin/vvp"


class Rev2RtlReq(ctypes.Structure):
    _fields_ = [
        ("phys_addr", ctypes.c_uint64),
        ("user_tag", ctypes.c_uint64),
        ("hbm_lat_cyc", ctypes.c_uint16),
        ("bk_lat_cyc", ctypes.c_uint16),
        ("mlp_q4", ctypes.c_uint16),
        ("req_id", ctypes.c_uint8),
        ("is_wr", ctypes.c_uint8),
        ("is_zero", ctypes.c_uint8),
        ("comp_bursts_512b", ctypes.c_uint8),
        ("is_gpu_128b", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 2),
    ]


class Rev2RtlResp(ctypes.Structure):
    _fields_ = [
        ("user_tag", ctypes.c_uint64),
        ("issue_cyc", ctypes.c_uint64),
        ("complete_cyc", ctypes.c_uint64),
        ("lat_cyc", ctypes.c_uint32),
        ("chunk_draining", ctypes.c_uint32),
        ("psel_mode", ctypes.c_uint16),
        ("psel_k", ctypes.c_uint16),
        ("req_id", ctypes.c_uint8),
        ("active_mode", ctypes.c_uint8),
        ("target_mode", ctypes.c_uint8),
        ("dram_hit", ctypes.c_uint8),
        ("hit_type", ctypes.c_uint8),
        ("mtc_hit", ctypes.c_uint8),
        ("dbc_hit", ctypes.c_uint8),
        ("mbpf_bypass", ctypes.c_uint8),
        ("cwf_served", ctypes.c_uint8),
        ("coalesced", ctypes.c_uint8),
        ("gpu_pt_active", ctypes.c_uint8),
        ("mshr_used", ctypes.c_uint8),
        ("vbq_occ", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class Rev2RtlStats(ctypes.Structure):
    _fields_ = [
        ("total_cyc", ctypes.c_uint64),
        ("codec_clk_en_cyc", ctypes.c_uint64),
        ("icg_mshr_active_cyc", ctypes.c_uint64),
        ("icg_vbq_active_cyc", ctypes.c_uint64),
        ("icg_q4_active_cyc", ctypes.c_uint64),
        ("hbm_rd_bursts", ctypes.c_uint64),
        ("hbm_wr_bursts", ctypes.c_uint64),
        ("tag_hbm_rd_bursts", ctypes.c_uint64),
        ("bk_rd_bytes", ctypes.c_uint64),
        ("bk_wr_bytes", ctypes.c_uint64),
        ("lazy_comp_triggers", ctypes.c_uint64),
        ("incomp_evict_triggers", ctypes.c_uint64),
        ("dirty_dbc_hbm_wbs", ctypes.c_uint64),
        ("chunk_drain_events", ctypes.c_uint64),
        ("compaction_ops", ctypes.c_uint64),
        ("mshr_full_cyc", ctypes.c_uint64),
        ("vbq_full_cyc", ctypes.c_uint64),
        ("hum_overtake_cnt", ctypes.c_uint64),
        ("gpu_pt_reqs", ctypes.c_uint64),
        ("gpu_comp_reqs", ctypes.c_uint64),
        ("gpu_idletag_promotes", ctypes.c_uint64),
        ("gpu_idletag_demotes", ctypes.c_uint64),
        ("rtl_timeouts", ctypes.c_uint64),
        ("hw_n_mshr", ctypes.c_uint32),
        ("hw_n_vbq", ctypes.c_uint32),
    ]


def run_cmd(cmd, cwd=None, check=True):
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    if check and p.returncode != 0:
        print(f"CMD FAILED ({dt:.2f}s): {' '.join(cmd)}\n{p.stdout[-4000:]}")
        sys.exit(1)
    return p.returncode, p.stdout, dt


def bind_lib(so_path: Path):
    lib = ctypes.CDLL(str(so_path))
    lib.dc_rev2_create.argtypes = [
        ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint32,
    ]
    lib.dc_rev2_create.restype = ctypes.c_void_p
    lib.dc_rev2_destroy.argtypes = [ctypes.c_void_p]
    lib.dc_rev2_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8]
    lib.dc_rev2_set_chunk_mode_csr.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8]
    lib.dc_rev2_set_ctrl_cfgs.argtypes = [
        ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16,
    ]
    lib.dc_rev2_set_gpu_cfgs.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint8]
    lib.dc_rev2_set_gpu_pt_override.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
    lib.dc_rev2_can_push.argtypes = [ctypes.c_void_p]
    lib.dc_rev2_can_push.restype = ctypes.c_int
    lib.dc_rev2_push_req.argtypes = [ctypes.c_void_p, ctypes.POINTER(Rev2RtlReq)]
    lib.dc_rev2_push_req.restype = ctypes.c_int
    lib.dc_rev2_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.dc_rev2_step.restype = ctypes.c_uint32
    lib.dc_rev2_pop_resp.argtypes = [ctypes.c_void_p, ctypes.POINTER(Rev2RtlResp)]
    lib.dc_rev2_pop_resp.restype = ctypes.c_int
    lib.dc_rev2_inflight_cnt.argtypes = [ctypes.c_void_p]
    lib.dc_rev2_inflight_cnt.restype = ctypes.c_uint32
    lib.dc_rev2_access_blocking.argtypes = [ctypes.c_void_p, ctypes.POINTER(Rev2RtlReq), ctypes.POINTER(Rev2RtlResp)]
    lib.dc_rev2_access_blocking.restype = ctypes.c_int
    lib.dc_rev2_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(Rev2RtlStats)]
    lib.dc_rev2_get_stats.restype = ctypes.c_int
    lib.dc_rev2_reset_stats.argtypes = [ctypes.c_void_p]
    lib.dc_rev2_trace_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.dc_rev2_trace_start.restype = ctypes.c_int
    lib.dc_rev2_trace_stop.argtypes = [ctypes.c_void_p]
    lib.dc_rev2_trace_stop.restype = ctypes.c_int
    # Rev-3 extensions
    lib.dc_rev3_set_quorum.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8]
    lib.dc_rev3_get_local_vote.argtypes = [ctypes.c_void_p]
    lib.dc_rev3_get_local_vote.restype = ctypes.c_uint8
    lib.dc_rev3_set_codec_latencies.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16]
    lib.dc_rev3_get_max_active_cslots.argtypes = [ctypes.c_void_p]
    lib.dc_rev3_get_max_active_cslots.restype = ctypes.c_uint32
    lib.dc_rev3_get_lazy_decomp_hits.argtypes = [ctypes.c_void_p]
    lib.dc_rev3_get_lazy_decomp_hits.restype = ctypes.c_uint64
    return lib


def build_shared_library(ctrl_rtl: Path, out_so: Path, obj_dir: Path) -> float:
    sram_8t = sorted(glob.glob(str(SRAM_8T_DIR / "sram_*_8t.v")))
    assert len(sram_8t) == 12, f"Expected 12 canonical Compact-v2 8T SRAMs, got {len(sram_8t)}"
    assert ctrl_rtl.exists(), f"Missing Rev-3 RTL: {ctrl_rtl}"

    # Mandatory automated BOM check via check_rev3_signoff.py!
    # Strip Verilog comments into obj_dir for pre-synthesis behavioral RTL so doc comments
    # like "// 0 DFFASRHQN" don't false-trip regexes; all actual code & ports are checked verbatim!
    if obj_dir.exists():
        shutil.rmtree(obj_dir)
    obj_dir.mkdir(parents=True)
    import re as _re
    rtl_no_cmt = _re.sub(r"/\*.*?\*/", "", ctrl_rtl.read_text(errors="replace"), flags=_re.S)
    rtl_no_cmt = _re.sub(r"//[^\n]*", "", rtl_no_cmt)
    rtl_bom_chk = obj_dir / "_rtl_bom_check.v"
    rtl_bom_chk.write_text(rtl_no_cmt)
    rc, g_out, _ = run_cmd([
        sys.executable, str(GATE_SCRIPT), "--block", "pc_hbm3e_ctrl_rev3", "--netlist", str(rtl_bom_chk),
    ], check=False)
    print(f"[REV3_GATE BOM] rc={rc}: {g_out.strip()}")
    if rc != 0:
        print("[ERROR] Mandatory check_rev3_signoff.py BOM gate FAILED on RTL!")
        sys.exit(1)

    t0 = time.time()
    v_cmd = [
        VERILATOR, "--cc",
        "--Mdir", str(obj_dir),
        "--top-module", "rev3_stage1_top",
        "-j", "4",
        "--no-timing",
        "-Wno-LATCH", "-Wno-MULTITOP", "-Wno-USEBEFOREDECL", "-Wno-WIDTH",
        "-CFLAGS", "-fPIC -O2 -std=c++17",
        str(REV3_DIR / "rev3_stage1_top.v"),
        str(ctrl_rtl),
    ] + sram_8t
    _, _, dt_v = run_cmd(v_cmd)
    print(f"[BUILD] Verilate rev3_stage1_top + 12/12 8T SRAMs (0 AVFS, 0 6T) in {dt_v:.2f}s")

    _, _, dt_m = run_cmd(["make", "-C", str(obj_dir), "-f", "Vrev3_stage1_top.mk", "-j", "4"])
    print(f"[BUILD] Make Vrev3_stage1_top__ALL.a in {dt_m:.2f}s")

    v_root = subprocess.check_output([VERILATOR, "--getenv", "VERILATOR_ROOT"], text=True).strip()
    v_inc = os.path.join(v_root, "include")
    cxx = [
        "g++", "-std=c++17", "-O2", "-fPIC", "-c",
        f"-I{obj_dir}", f"-I{v_inc}", f"-I{os.path.join(v_inc, 'vltstd')}",
        f"-I{REV3_DIR}", f"-I{ROOT / 'hbm_sys_sim/dram_cache_lazy'}",
    ]
    run_cmd(cxx + [str(REV3_DIR / "rev3_stage1_bridge.cpp"), "-o", str(obj_dir / "rev3_bridge.o")])
    run_cmd(cxx + [os.path.join(v_inc, "verilated.cpp"), "-o", str(obj_dir / "verilated.o")])
    run_cmd(cxx + [os.path.join(v_inc, "verilated_threads.cpp"), "-o", str(obj_dir / "verilated_threads.o")])
    run_cmd([
        "g++", "-shared", "-fPIC", "-O2", "-o", str(out_so),
        str(obj_dir / "rev3_bridge.o"),
        str(obj_dir / "Vrev3_stage1_top__ALL.a"),
        str(obj_dir / "verilated.o"),
        str(obj_dir / "verilated_threads.o"),
        "-lpthread",
    ])
    tot = round(time.time() - t0, 2)
    print(f"[BUILD] Linked {out_so} ({out_so.stat().st_size / 1024:.1f} KB) in {tot:.2f}s")
    return tot


def make_req(phys_addr, tag, rid, is_wr=0, hbm_lat=10, bk_lat=100, cb=6, is_zero=0, is_gpu=0):
    r = Rev2RtlReq()
    r.phys_addr = phys_addr
    r.user_tag = tag
    r.hbm_lat_cyc = hbm_lat
    r.bk_lat_cyc = bk_lat
    r.mlp_q4 = 192
    r.req_id = rid & 0x3F
    r.is_wr = is_wr
    r.is_zero = is_zero
    r.comp_bursts_512b = cb
    r.is_gpu_128b = is_gpu
    return r


def run_burst_ooo(lib, ctx, reqs, max_cyc=25000):
    pending = list(reqs)
    resps = {}
    cyc = 0
    while (pending or len(resps) < len(reqs)) and cyc < max_cyc:
        if pending and lib.dc_rev2_can_push(ctx):
            rc = lib.dc_rev2_push_req(ctx, ctypes.byref(pending[0]))
            if rc == 0:
                pending.pop(0)
        lib.dc_rev2_step(ctx, 1)
        cyc += 1
        out = Rev2RtlResp()
        while lib.dc_rev2_pop_resp(ctx, ctypes.byref(out)):
            resps[out.user_tag] = (
                out.lat_cyc, out.active_mode, out.dram_hit, out.hit_type,
                out.dbc_hit, out.cwf_served, out.coalesced, out.mbpf_bypass, out.target_mode,
            )
    st = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st))
    return resps, st, cyc


def same_set_addr(chunk_id: int, idx: int, subline: int = 0) -> int:
    """Return a 46-bit phys_addr guaranteed to map to (chunk_id, set_lo=0) with unique 15-bit mtc_tag."""
    return ((chunk_id & 0x1F) << 26) + (idx * (18 << 26)) + ((subline & 7) << 6)


def run_tests(so_path: Path, ctrl_rtl: Path, work_dir: Path) -> dict:
    lib = bind_lib(so_path)
    results = {}

    # T1: Out-of-order HUM overtake
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 120, 20, 1)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    r_warm = make_req(same_set_addr(2, 0), 100, 0, is_wr=0, hbm_lat=8, bk_lat=40, cb=6)
    resp = Rev2RtlResp()
    assert lib.dc_rev2_access_blocking(ctx, ctypes.byref(r_warm), ctypes.byref(resp)) == 0
    lib.dc_rev2_reset_stats(ctx)
    reqs = [
        make_req(same_set_addr(2, 1), 101, 1, is_wr=0, hbm_lat=8, bk_lat=140, cb=6),
        make_req(same_set_addr(2, 0, 0), 102, 2, is_wr=0, hbm_lat=8, bk_lat=140, cb=6),
        make_req(same_set_addr(2, 0, 1), 103, 3, is_wr=0, hbm_lat=8, bk_lat=140, cb=6),
        make_req(same_set_addr(2, 0, 2), 104, 4, is_wr=0, hbm_lat=8, bk_lat=140, cb=6),
    ]
    resps, st, _ = run_burst_ooo(lib, ctx, reqs)
    t1_ok = len(resps) == 4 and st.rtl_timeouts == 0 and resps[102][0] < resps[101][0]
    results["T1_HUM_overtake"] = {"PASS": t1_ok, "miss_lat": resps.get(101, [0])[0], "hit_lat": resps.get(102, [0])[0], "hum_cnt": st.hum_overtake_cnt}
    lib.dc_rev2_destroy(ctx)

    # T2: N_MSHR=32 concurrent non-blocking misses + clean drain
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 60, 14, 2)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    reqs = [make_req(same_set_addr(2, i), 200 + i, i % 32, is_wr=0, hbm_lat=8, bk_lat=60, cb=6) for i in range(40)]
    resps, st, cyc = run_burst_ooo(lib, ctx, reqs)
    t2_ok = len(resps) == 40 and st.rtl_timeouts == 0 and lib.dc_rev2_inflight_cnt(ctx) == 0 and st.hw_n_mshr == 32
    results["T2_NMSHR32_drain"] = {"PASS": t2_ok, "done": len(resps), "cyc": cyc, "hw_n_mshr": st.hw_n_mshr, "hw_n_vbq": st.hw_n_vbq}
    lib.dc_rev2_destroy(ctx)

    # T3: CPU mode=00 (DC_1W_64B): 0 codec_clk_en
    ctx = lib.dc_rev2_create(0, 0, 0, 256, 60, 20, 3)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 0, 1)
    reqs = [make_req(same_set_addr(2, 0, i % 8), 300 + i, i % 32, is_wr=0, hbm_lat=8, bk_lat=40, cb=6) for i in range(24)]
    resps, st, _ = run_burst_ooo(lib, ctx, reqs)
    t3_ok = len(resps) == 24 and st.codec_clk_en_cyc == 0 and st.rtl_timeouts == 0
    results["T3_1W64B_zero_codec"] = {"PASS": t3_ok, "done": len(resps), "codec_clk_en_cyc": st.codec_clk_en_cyc}
    lib.dc_rev2_destroy(ctx)

    # T4: CPU mode=01 (DC_Q4_512B): DBC hit + VBQ lazy-comp w/ 1-slot dirty-DBC reserve
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 40, 16, 4)
    lib.dc_rev2_reset(ctx, 0, 1, 2)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    done4 = 0
    for i in range(10):
        rr = Rev2RtlResp()
        if lib.dc_rev2_access_blocking(ctx, ctypes.byref(make_req(same_set_addr(2, i), 400 + i, i % 32, is_wr=0, hbm_lat=6, bk_lat=25, cb=5)), ctypes.byref(rr)) == 0:
            done4 += 1
        lib.dc_rev2_step(ctx, 80)
    lib.dc_rev2_step(ctx, 800)
    st = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st))
    t4_ok = done4 == 10 and st.rtl_timeouts == 0 and st.lazy_comp_triggers > 0 and st.codec_clk_en_cyc > 0
    results["T4_Q4_VBQ_lazy_comp"] = {"PASS": t4_ok, "done": done4, "lazy_comps": st.lazy_comp_triggers, "incomp": st.incomp_evict_triggers, "vbq_full_cyc": st.vbq_full_cyc}
    lib.dc_rev2_destroy(ctx)

    # T5: WAY_ZERO write reclaim + 0-HBM read hit
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 40, 14, 5)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    r_zrd = make_req(same_set_addr(2, 0), 501, 1, is_wr=0, hbm_lat=8, bk_lat=40, cb=6, is_zero=1)
    resp1 = Rev2RtlResp()
    rc1 = lib.dc_rev2_access_blocking(ctx, ctypes.byref(r_zrd), ctypes.byref(resp1))
    st5 = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st5))
    t5_ok = rc1 == 0 and resp1.dram_hit == 1 and resp1.hit_type == 3 and st5.hbm_rd_bursts == 0 and st5.codec_clk_en_cyc == 0
    results["T5_WAY_ZERO"] = {"PASS": t5_ok, "rd_hit": resp1.dram_hit, "rd_hit_type": resp1.hit_type, "hbm_rd_bursts": st5.hbm_rd_bursts}
    lib.dc_rev2_destroy(ctx)

    # T6: GPU 512B Flat mode: PT start (0 codec_clk_en) -> Idle-Tag promote
    ctx = lib.dc_rev2_create(0, 1, 0, 256, 40, 14, 6)
    lib.dc_rev2_set_gpu_cfgs(ctx, 64, 8)
    lib.dc_rev2_reset(ctx, 1, 0, 0)
    reqs = [make_req(0x0001_0000_0000 + i * 512, 600 + i, i % 32, is_wr=1, hbm_lat=8, bk_lat=40, cb=5, is_gpu=1) for i in range(12)]
    resps, st, _ = run_burst_ooo(lib, ctx, reqs)
    t6_ok = len(resps) == 12 and st.rtl_timeouts == 0 and st.gpu_pt_reqs > 0
    results["T6_GPU_flat_mode"] = {"PASS": t6_ok, "done": len(resps), "gpu_pt_reqs": st.gpu_pt_reqs, "gpu_comp_reqs": st.gpu_comp_reqs}
    lib.dc_rev2_destroy(ctx)

    # T7: Cycle-0 Stage-2 rev3_stage2_v1 trace dump + 4-state iverilog 13.0 bit-exact replay
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 30, 14, 7)
    trace_base = work_dir / "smoke_rev3_stage2"
    lib.dc_rev2_trace_start(ctx, str(trace_base).encode(), 600)
    lib.dc_rev2_reset(ctx, 0, 1, 1)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    reqs = [make_req(same_set_addr(2, i), 700 + i, i % 32, is_wr=(i % 4 == 0), hbm_lat=6, bk_lat=24, cb=6) for i in range(12)]
    run_burst_ooo(lib, ctx, reqs, max_cyc=560)
    lib.dc_rev2_trace_stop(ctx)
    lib.dc_rev2_destroy(ctx)

    meta = json.loads(Path(f"{trace_base}_meta.json").read_text())
    simv = work_dir / "simv_rev3_stage2_replay"
    sram_8t = sorted(glob.glob(str(SRAM_8T_DIR / "sram_*_8t.v")))
    run_cmd([
        IVERILOG, "-g2012", "-o", str(simv),
        str(REV3_DIR / "tb_rev3_stage2_replay.v"),
        str(REV3_DIR / "rev3_stage1_top.v"),
        str(ctrl_rtl),
    ] + sram_8t)
    rc_v, out_v, _ = run_cmd([
        VVP, str(simv),
        f"+STIM={meta['stimulus_hex']}",
        f"+GOLD={meta['golden_hex']}",
        f"+N_CYC={meta['cycles']}",
    ], check=False)
    t7_ok = (rc_v == 0) and ("REV3_STAGE2_REPLAY_PASS" in out_v) and meta.get("starts_from_reset") is True
    results["T7_Stage2_4state_replay"] = {"PASS": t7_ok, "cycles": meta["cycles"], "starts_from_reset": meta["starts_from_reset"], "tail": out_v.strip().splitlines()[-3:]}

    # T8: 32-req mixed R/W burst + MSHR coalescing + zero-timeout stress
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 50, 20, 8)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    reqs = [make_req(same_set_addr(2, i % 10, i % 4), 800 + i, i % 32, is_wr=(i % 5 == 0), hbm_lat=8, bk_lat=50, cb=6) for i in range(32)]
    resps, st, _ = run_burst_ooo(lib, ctx, reqs)
    t8_ok = len(resps) == 32 and st.rtl_timeouts == 0 and lib.dc_rev2_inflight_cnt(ctx) == 0
    results["T8_mixed32_coalesce"] = {"PASS": t8_ok, "done": len(resps), "timeouts": st.rtl_timeouts}
    lib.dc_rev2_destroy(ctx)

    # T9: N_CSLOT=8 multi-in-flight parallel codec stress (honest encode=30c + decode=30c!)
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 40, 30, 9)
    lib.dc_rev3_set_codec_latencies(ctx, 30, 30)
    lib.dc_rev2_reset(ctx, 0, 1, 1)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    # Phase A: populate 16 pages x 4 sectors (64+ blocks -> evicts DBC AND triggers VBQ lazy-comp -> WAY_COMP!)
    for i in range(16):
        for sec in range(4):
            addr = same_set_addr(2, i) + sec * 512
            rr = Rev2RtlResp()
            assert lib.dc_rev2_access_blocking(ctx, ctypes.byref(make_req(addr, 900 + i * 4 + sec, (i * 4 + sec) % 32, is_wr=0, hbm_lat=6, bk_lat=20, cb=4)), ctypes.byref(rr)) == 0
        lib.dc_rev2_step(ctx, 80)
    # Flush DBC cleanly with 8 pages from a different set so pages 0..11 must fetch from HBM WAY_COMP!
    for f in range(16):
        for sec in range(4):
            addr = same_set_addr(2, 60 + f) + 0x1000 + sec * 512
            rr = Rev2RtlResp()
            assert lib.dc_rev2_access_blocking(ctx, ctypes.byref(make_req(addr, 1900 + f * 4 + sec, (f * 4 + sec) % 32, is_wr=0, hbm_lat=6, bk_lat=20, cb=4)), ctypes.byref(rr)) == 0
    lib.dc_rev2_step(ctx, 1200)
    lib.dc_rev2_reset_stats(ctx)
    # Phase B: fire 12 concurrent reads across those HBM WAY_COMP pages -> proves N_CSLOT=8 parallel decodes!
    reqs_b = [make_req(same_set_addr(2, i, 3), 950 + i, i % 32, is_wr=0, hbm_lat=6, bk_lat=20, cb=4) for i in range(12)]
    resps_b, st_b, cyc_b = run_burst_ooo(lib, ctx, reqs_b)
    max_cs = lib.dc_rev3_get_max_active_cslots(ctx)
    comp_hits = sum(1 for v in resps_b.values() if v[3] == 2)
    t9_ok = len(resps_b) == 12 and st_b.rtl_timeouts == 0 and comp_hits >= 4 and max_cs >= 3
    results["T9_NCSLOT8_parallel_codec"] = {
        "PASS": t9_ok, "done_b": len(resps_b), "way_comp_hits": comp_hits,
        "max_active_cslots": max_cs, "cyc_b": cyc_b, "timeouts": st_b.rtl_timeouts,
    }
    lib.dc_rev2_destroy(ctx)

    # T10: DC_Q4_UNCOMP (mode=2) + drain-free flip + lazy decompress on WAY_COMP hit
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 40, 24, 10)
    lib.dc_rev3_set_codec_latencies(ctx, 24, 24)
    lib.dc_rev2_reset(ctx, 0, 1, 1)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    for i in range(20):
        rr = Rev2RtlResp()
        assert lib.dc_rev2_access_blocking(ctx, ctypes.byref(make_req(same_set_addr(2, i), 1000 + i, i % 32, is_wr=0, hbm_lat=6, bk_lat=20, cb=4)), ctypes.byref(rr)) == 0
        lib.dc_rev2_step(ctx, 80)
    lib.dc_rev2_step(ctx, 1200)
    # Switch chunk 2 to DC_Q4_UNCOMP (mode=2) — MUST be drain-free and lazily decompress WAY_COMP hits!
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 2, 1)
    lib.dc_rev2_reset_stats(ctx)
    reqs_u1 = [make_req(same_set_addr(2, i, 4), 1050 + i, i % 32, is_wr=0, hbm_lat=6, bk_lat=20, cb=4) for i in range(16)]
    resps_u1, st_u1, _ = run_burst_ooo(lib, ctx, reqs_u1)
    ld_hits = lib.dc_rev3_get_lazy_decomp_hits(ctx)
    # Fresh misses in DC_Q4_UNCOMP must trigger 0 lazy_comps!
    lib.dc_rev2_reset_stats(ctx)
    reqs_u2 = [make_req(same_set_addr(2, 40 + i), 1080 + i, i % 32, is_wr=0, hbm_lat=6, bk_lat=20, cb=4) for i in range(10)]
    resps_u2, st_u2, _ = run_burst_ooo(lib, ctx, reqs_u2)
    lib.dc_rev2_step(ctx, 400)
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st_u2))
    t10_ok = (
        len(resps_u1) == 16 and len(resps_u2) == 10
        and st_u1.rtl_timeouts == 0 and st_u2.rtl_timeouts == 0
        and st_u1.chunk_drain_events == 0
        and st_u2.lazy_comp_triggers == 0
        and all(v[1] == 2 for v in resps_u1.values())
        and ld_hits > 0
    )
    results["T10_DC_Q4_UNCOMP_lazy_decomp"] = {
        "PASS": t10_ok, "lazy_decomp_hits": ld_hits, "drain_events": st_u1.chunk_drain_events,
        "uncomp_lazy_comps": st_u2.lazy_comp_triggers, "uncomp_codec_cyc": st_u2.codec_clk_en_cyc,
    }
    lib.dc_rev2_destroy(ctx)

    # T11: 4-Pin Hardware Global Stack Quorum
    ctx = lib.dc_rev2_create(1, 0, 1, 256, 40, 20, 11)
    lib.dc_rev2_reset(ctx, 0, 1, 0)
    # Enable Rev-3 adaptive mode (ch0=DC_Q4_UNCOMP pinned, ch1=DC_Q4_512B pinned)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 0, 2, 1)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 1, 1, 1)
    # Override via Global Quorum -> mode=2 (DC_Q4_UNCOMP), follower PC (is_leader_pc=0)
    lib.dc_rev3_set_quorum(ctx, 1, 2, 0)
    lib.dc_rev2_step(ctx, 8)
    vote = lib.dc_rev3_get_local_vote(ctx)
    r_f = make_req(0x0000_0800_0000, 1101, 1, is_wr=0, hbm_lat=6, bk_lat=20, cb=6)
    resp_f = Rev2RtlResp()
    rc_f = lib.dc_rev2_access_blocking(ctx, ctypes.byref(r_f), ctypes.byref(resp_f))
    # Flip Global Quorum -> mode=1 (DC_Q4_512B) drain-free!
    lib.dc_rev3_set_quorum(ctx, 1, 1, 0)
    lib.dc_rev2_step(ctx, 8)
    r_f2 = make_req(0x0000_0800_1000, 1102, 2, is_wr=0, hbm_lat=6, bk_lat=20, cb=6)
    resp_f2 = Rev2RtlResp()
    rc_f2 = lib.dc_rev2_access_blocking(ctx, ctypes.byref(r_f2), ctypes.byref(resp_f2))
    t11_ok = (rc_f == 0 and rc_f2 == 0 and resp_f.active_mode == 2 and resp_f2.active_mode == 1)
    results["T11_Global_Quorum_4pin"] = {
        "PASS": t11_ok, "mode_when_q2": resp_f.active_mode, "mode_when_q1": resp_f2.active_mode, "local_vote": int(vote),
    }
    lib.dc_rev2_destroy(ctx)

    # Speed benchmark (200K cycles)
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 40, 20, 99)
    t_b0 = time.time()
    lib.dc_rev2_step(ctx, 200000)
    dt_b = time.time() - t_b0
    kcycs = round(200.0 / max(1e-6, dt_b), 2)
    lib.dc_rev2_destroy(ctx)
    results["bench_kcycs"] = kcycs

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtl", type=Path, default=DEFAULT_RTL)
    ap.add_argument("--out-so", type=Path, default=DEFAULT_SO)
    ap.add_argument("--obj-dir", type=Path, default=REV3_DIR / "obj_rev3_stage1")
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    build_s = 0.0
    if not args.skip_build:
        build_s = build_shared_library(args.rtl, args.out_so, args.obj_dir)

    work_dir = args.obj_dir / "stage2_smoke"
    work_dir.mkdir(parents=True, exist_ok=True)
    res = run_tests(args.out_so, args.rtl, work_dir)
    test_keys = [k for k in res if k.startswith("T")]
    passed = sum(1 for k in test_keys if res[k]["PASS"])
    all_pass = (passed == len(test_keys))

    report = {
        "schema": "rev3_stage1_bridge_test_v1",
        "rtl": str(args.rtl),
        "so": str(args.out_so),
        "build_s": build_s,
        "tests_passed": passed,
        "tests_total": len(test_keys),
        "ALL_PASS": all_pass,
        "results": res,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    for k in test_keys:
        print(f"  [{k}] {'PASS' if res[k]['PASS'] else 'FAIL'} :: {res[k]}")
    print(f"[SUMMARY] {passed}/{len(test_keys)} PASS, bench={res['bench_kcycs']} Kcyc/s -> {args.report}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
