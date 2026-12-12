#!/usr/bin/env python3
"""
build_and_test_rev2_stage1.py

Builds /home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev2_rtl_cosim.so
using Verilator 5.055 over UNMODIFIED %50 pc_hbm3e_ctrl_rev2.v + ALL 18/18 canonical %53
BSIM4 SRAM/ROM/AVFS models (zero black boxes / zero stand-ins; instantiating 1x MTC,
2x 16KB DBC [32KB 512b-wide], 1x MBPF, 1x BeatBuf, 1x AVFS), and runs a comprehensive
ctypes ABI + functional + Stage-2 trace replay verification suite:
  T1: Out-of-order Hit-Under-Miss (HUM) overtake (fast hits overtake 100c DDR5 miss)
  T2: N_MSHR=16 concurrent non-blocking misses + backpressure + clean drain
  T3: CPU mode=00 (1w_64B+SD): K=4 MBPF bypass + promote + inline-ECC hit (0 codec_clk_en)
  T4: CPU mode=01 (Q4_64T_512B): CWF early serve, 2-bank 32KB DBC hit, N_VBQ=4 async lazy-comp
  T5: WAY_ZERO write reclaim + 0-HBM read hit
  T6: GPU 512B Flat mode (cfg_gpu_flat_mode=1): PT start (0 codec_clk_en) -> Idle-Tag promote
  T7: Native ICG idle gating, cycle-0 Stage-2 rev2_stage2_v1 dump + 4-state iverilog replay,
      and sustained Kcyc/s throughput benchmark.
"""
import ctypes
import glob
import json
import os
import shutil
import subprocess
import sys
import time

BASE_DIR = "/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff"
REV2_DIR = os.path.join(BASE_DIR, "rev2")
OBJ_DIR = os.path.join(REV2_DIR, "obj_rev2_stage1")
SRAM_DIR = os.path.join(BASE_DIR, "sram_18")
CTRL_RTL = "/home/matt/compression/hbm_phy_io_bank/ctrl_dramcache_rev2/rtl/pc_hbm3e_ctrl_rev2.v"
OUT_SO = os.path.join(BASE_DIR, "libhbm_rev2_rtl_cosim.so")
REPORT_PATH = "/home/matt/compression/fc_signoff/hbm_pareto_test/reports/rev2_stage1_bridge_test.json"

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
        print(f"CMD FAILED ({dt:.2f}s): {' '.join(cmd)}\n{p.stdout}")
        sys.exit(1)
    return p.returncode, p.stdout, dt


def build_shared_library():
    sram_files = sorted(f for f in glob.glob(os.path.join(SRAM_DIR, "*.v")) if not os.path.basename(f).startswith("tb_"))
    assert len(sram_files) == 18, f"Expected 18 canonical %53 SRAM/ROM/AVFS models, got {len(sram_files)}"
    assert os.path.exists(CTRL_RTL), f"Missing {CTRL_RTL}"

    if os.path.exists(OBJ_DIR):
        shutil.rmtree(OBJ_DIR)

    # 1. Verilate rev2_stage1_top + pc_hbm3e_ctrl_rev2.v + ALL 18/18 %53 SRAMs
    v_cmd = [
        VERILATOR, "--cc",
        "--Mdir", OBJ_DIR,
        "--top-module", "rev2_stage1_top",
        "-j", "4",
        "--no-timing",
        "-Wno-LATCH", "-Wno-MULTITOP", "-Wno-USEBEFOREDECL", "-Wno-WIDTH",
        "-CFLAGS", "-fPIC -O2 -std=c++17",
        os.path.join(REV2_DIR, "rev2_stage1_top.v"),
        CTRL_RTL,
    ] + sram_files
    _, out_v, dt_v = run_cmd(v_cmd)
    print(f"[BUILD] Verilate completed in {dt_v:.2f}s (18/18 SRAMs linked)")

    # 2. Build Verilated archive with -j 4
    _, out_m, dt_m = run_cmd(["make", "-C", OBJ_DIR, "-f", "Vrev2_stage1_top.mk", "-j", "4"])
    print(f"[BUILD] Make Vrev2_stage1_top__ALL.a completed in {dt_m:.2f}s")

    # Locate Verilator include dir
    v_root = subprocess.check_output([VERILATOR, "--getenv", "VERILATOR_ROOT"], text=True).strip()
    v_inc = os.path.join(v_root, "include")

    # 3. Compile bridge + Verilator runtime and link shared library
    bridge_o = os.path.join(OBJ_DIR, "rev2_stage1_bridge.o")
    verilated_o = os.path.join(OBJ_DIR, "verilated.o")
    verilated_thr_o = os.path.join(OBJ_DIR, "verilated_threads.o")

    cxx_flags = [
        "g++", "-std=c++17", "-O2", "-fPIC", "-c",
        f"-I{OBJ_DIR}", f"-I{v_inc}", f"-I{os.path.join(v_inc, 'vltstd')}",
        "-I/home/matt/compression/hbm_sys_sim/dram_cache_lazy",
    ]
    run_cmd(cxx_flags + [os.path.join(REV2_DIR, "rev2_stage1_bridge.cpp"), "-o", bridge_o])
    run_cmd(cxx_flags + [os.path.join(v_inc, "verilated.cpp"), "-o", verilated_o])
    run_cmd(cxx_flags + [os.path.join(v_inc, "verilated_threads.cpp"), "-o", verilated_thr_o])

    link_cmd = [
        "g++", "-shared", "-fPIC", "-O2",
        "-o", OUT_SO,
        bridge_o,
        os.path.join(OBJ_DIR, "Vrev2_stage1_top__ALL.a"),
        verilated_o, verilated_thr_o,
        "-lpthread",
    ]
    _, _, dt_l = run_cmd(link_cmd)
    sz = os.path.getsize(OUT_SO)
    print(f"[BUILD] Linked {OUT_SO} ({sz/1024:.1f} KB) in {dt_l:.2f}s")
    return dt_v + dt_m + dt_l, sz


def load_lib():
    lib = ctypes.CDLL(OUT_SO)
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
    lib.dc_rev2_reset_stats.argtypes = [ctypes.c_void_p]
    lib.dc_rev2_trace_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.dc_rev2_trace_start.restype = ctypes.c_int
    lib.dc_rev2_trace_stop.argtypes = [ctypes.c_void_p]
    return lib


def make_req(addr, rid=0, is_wr=0, is_zero=0, comp_b=6, is_gpu_128b=0, hbm_lat=10, bk_lat=100, tag=None):
    r = Rev2RtlReq()
    r.phys_addr = addr
    r.user_tag = addr if tag is None else tag
    r.hbm_lat_cyc = hbm_lat
    r.bk_lat_cyc = bk_lat
    r.req_id = rid & 0x3F
    r.is_wr = is_wr
    r.is_zero = is_zero
    r.comp_bursts_512b = comp_b
    r.is_gpu_128b = is_gpu_128b
    r.mlp_q4 = 192
    return r


def pop_all(lib, ctx):
    resps = []
    r = Rev2RtlResp()
    while lib.dc_rev2_pop_resp(ctx, ctypes.byref(r)) == 1:
        resps.append(Rev2RtlResp.from_buffer_copy(r))
    return resps


def run_tests(lib):
    results = {}

    # ------------------------------------------------------------------
    # T1: Out-of-order Hit-Under-Miss (HUM) overtake!
    # ------------------------------------------------------------------
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 120, 14, 1)
    lib.dc_rev2_reset(ctx, 0, 1, 0)
    # Warm up one line into DBC (write 64B subline 0 of 512B block 0x100000 -> DBC hit on read!)
    r_warm = Rev2RtlResp()
    rc = lib.dc_rev2_access_blocking(ctx, ctypes.byref(make_req(0x100000, rid=0, is_wr=1, bk_lat=40)), ctypes.byref(r_warm))
    assert rc == 0, f"T1 warm write failed rc={rc}"
    # Warm up a WAY_ZERO block (0x200000)
    rc = lib.dc_rev2_access_blocking(ctx, ctypes.byref(make_req(0x200000, rid=0, is_wr=1, is_zero=1, bk_lat=40)), ctypes.byref(r_warm))
    assert rc == 0, f"T1 warm zero write failed rc={rc}"
    lib.dc_rev2_reset_stats(ctx)

    # Push slow DDR5 miss (req_id=1, bk_lat=140) on cold block 0x300000
    assert lib.dc_rev2_can_push(ctx) == 1
    assert lib.dc_rev2_push_req(ctx, ctypes.byref(make_req(0x300000, rid=1, is_wr=0, bk_lat=140, tag=1001))) == 0
    lib.dc_rev2_step(ctx, 3)

    # While miss #1 is in-flight, push fast DBC hit (req_id=2) and WAY_ZERO hit (req_id=3)
    while lib.dc_rev2_can_push(ctx) == 0:
        lib.dc_rev2_step(ctx, 1)
    assert lib.dc_rev2_push_req(ctx, ctypes.byref(make_req(0x100000, rid=2, is_wr=0, bk_lat=140, tag=1002))) == 0
    lib.dc_rev2_step(ctx, 2)
    while lib.dc_rev2_can_push(ctx) == 0:
        lib.dc_rev2_step(ctx, 1)
    assert lib.dc_rev2_push_req(ctx, ctypes.byref(make_req(0x200000, rid=3, is_wr=0, bk_lat=140, tag=1003))) == 0

    order = []
    for _ in range(400):
        lib.dc_rev2_step(ctx, 1)
        for rr in pop_all(lib, ctx):
            order.append((rr.req_id, rr.user_tag, rr.dram_hit, rr.hit_type, rr.dbc_hit, rr.cwf_served, rr.lat_cyc))
        if len(order) == 3 and lib.dc_rev2_inflight_cnt(ctx) == 0:
            break
    st1 = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st1))
    lib.dc_rev2_destroy(ctx)
    req_order = [o[0] for o in order]
    assert len(order) == 3, f"T1 expected 3 resps, got {order}"
    assert req_order.index(2) < req_order.index(1) or req_order.index(3) < req_order.index(1), \
        f"T1 expected HUM overtake before req_id=1, got order={order}"
    results["T1_hum_overtake"] = {
        "PASS": True,
        "completion_order_req_id": req_order,
        "details": order,
        "hum_overtake_cnt": st1.hum_overtake_cnt,
        "hw_n_mshr": st1.hw_n_mshr,
        "hw_n_vbq": st1.hw_n_vbq,
    }
    print(f"[T1] PASS HUM overtake order={req_order} hum_overtake_cnt={st1.hum_overtake_cnt}")

    # ------------------------------------------------------------------
    # T2: N_MSHR=32 concurrent non-blocking misses + backpressure + clean drain
    # ------------------------------------------------------------------
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 120, 14, 2)
    lib.dc_rev2_reset(ctx, 0, 1, 0)
    pushed = 0
    max_inflight = 0
    saw_backpressure = False
    completed = []
    for step_i in range(4000):
        if pushed < 40:
            if lib.dc_rev2_can_push(ctx) == 1:
                addr = 0x400000 + pushed * 0x2000  # distinct 512B blocks / sets (incl. chunk-0 1w_64B!)
                rid = pushed & 0x3F
                rc = lib.dc_rev2_push_req(ctx, ctypes.byref(make_req(addr, rid=rid, is_wr=0, bk_lat=120, tag=2000 + pushed)))
                if rc == 0:
                    pushed += 1
            else:
                if lib.dc_rev2_inflight_cnt(ctx) >= 32:
                    saw_backpressure = True
        lib.dc_rev2_step(ctx, 1)
        inf = lib.dc_rev2_inflight_cnt(ctx)
        if inf > max_inflight:
            max_inflight = inf
        for rr in pop_all(lib, ctx):
            completed.append(rr.req_id)
        if pushed == 40 and len(completed) == 40 and lib.dc_rev2_inflight_cnt(ctx) == 0:
            break
    st2 = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st2))
    lib.dc_rev2_destroy(ctx)
    assert len(completed) == 40, f"T2 expected 40 completed, got {len(completed)}"
    assert max_inflight >= 32 and st2.hw_n_mshr == 32, f"T2 expected max_inflight>=32 & hw_n_mshr=32, got {max_inflight}/{st2.hw_n_mshr}"
    results["T2_mshr32_nonblocking"] = {
        "PASS": True,
        "pushed": pushed,
        "completed": len(completed),
        "max_inflight": max_inflight,
        "saw_backpressure": saw_backpressure,
        "mshr_full_cyc": st2.mshr_full_cyc,
        "hw_n_mshr": st2.hw_n_mshr,
        "total_cyc": st2.total_cyc,
    }
    print(f"[T2] PASS N_MSHR=32 concurrent 40/40 done max_inflight={max_inflight} mshr_full_cyc={st2.mshr_full_cyc} cyc={st2.total_cyc}")

    # ------------------------------------------------------------------
    # T3: CPU mode=00 (1w_64B+SD): K=4 MBPF bypass + promote + inline-ECC hit (0 codec_clk_en!)
    # ------------------------------------------------------------------
    ctx = lib.dc_rev2_create(0, 0, 0, 256, 40, 14, 3)
    lib.dc_rev2_reset(ctx, 0, 0, 0)
    byp_cnt = 0
    hit_cnt = 0
    hit_types = []
    addr_1w = 0x08000200  # chunk >= 2 (mode=00), blk_addr[4:0]=1 -> K=4 MBPF bypass -> 4th miss promotes to HBM!
    for k in range(6):
        rr = Rev2RtlResp()
        rc = lib.dc_rev2_access_blocking(ctx, ctypes.byref(make_req(addr_1w, rid=k, is_wr=0, bk_lat=30)), ctypes.byref(rr))
        assert rc == 0, f"T3 iter {k} failed"
        if rr.mbpf_bypass:
            byp_cnt += 1
        if rr.dram_hit:
            hit_cnt += 1
        hit_types.append((rr.active_mode, rr.mbpf_bypass, rr.dram_hit, rr.hit_type))
    st3 = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st3))
    lib.dc_rev2_destroy(ctx)
    assert byp_cnt >= 3, f"T3 expected >=3 MBPF bypasses, got {byp_cnt} ({hit_types})"
    assert hit_cnt >= 1, f"T3 expected >=1 inline-ECC hit after promote, got {hit_cnt} ({hit_types})"
    assert st3.codec_clk_en_cyc == 0, f"T3 expected 0 codec_clk_en_cyc in 1w_64B+SD, got {st3.codec_clk_en_cyc}"

    # Bridge-R2-01 regression: 8 concurrent 1w_64B_SD cold reads (0 false hits!), promote, then 8/8 concurrent hits!
    ctx_b = lib.dc_rev2_create(0, 0, 0, 256, 40, 14, 31)
    lib.dc_rev2_reset(ctx_b, 0, 0, 0)
    addrs8 = [0x09000000 + i * 0x4000 for i in range(8)]  # blk_addr[4:0]=0 -> K=1 promote immediately on miss!
    cold_hits = 0
    # Push all 8 cold reads concurrently -> must have 0 false hits!
    p_i = 0
    done_c = 0
    for _ in range(1000):
        if p_i < 8 and lib.dc_rev2_can_push(ctx_b) == 1:
            if lib.dc_rev2_push_req(ctx_b, ctypes.byref(make_req(addrs8[p_i], rid=p_i, is_wr=0, hbm_lat=6, bk_lat=25, tag=3000 + p_i))) == 0:
                p_i += 1
        lib.dc_rev2_step(ctx_b, 1)
        for rr in pop_all(lib, ctx_b):
            done_c += 1
            if rr.dram_hit:
                cold_hits += 1
        if p_i == 8 and done_c == 8 and lib.dc_rev2_inflight_cnt(ctx_b) == 0:
            break
    lib.dc_rev2_step(ctx_b, 60)  # let inst1w 2-burst HBM fills complete
    assert done_c == 8 and cold_hits == 0, f"Bridge-R2-01 cold burst expected 8 done & 0 false hits, got done={done_c} hits={cold_hits}"
    # Now push all 8 warm reads concurrently -> must get 8/8 inline-ECC hits (0 cross-clobber)!
    p_i = 0
    done_w = 0
    warm_hits = 0
    for _ in range(500):
        if p_i < 8 and lib.dc_rev2_can_push(ctx_b) == 1:
            if lib.dc_rev2_push_req(ctx_b, ctypes.byref(make_req(addrs8[p_i], rid=16 + p_i, is_wr=0, hbm_lat=6, bk_lat=25, tag=3100 + p_i))) == 0:
                p_i += 1
        lib.dc_rev2_step(ctx_b, 1)
        for rr in pop_all(lib, ctx_b):
            done_w += 1
            if rr.dram_hit:
                warm_hits += 1
        if p_i == 8 and done_w == 8 and lib.dc_rev2_inflight_cnt(ctx_b) == 0:
            break
    lib.dc_rev2_destroy(ctx_b)
    assert done_w == 8 and warm_hits == 8, f"Bridge-R2-01 warm burst expected 8/8 concurrent hits, got done={done_w} hits={warm_hits}"

    results["T3_1w_64b_mbpf_zero_codec"] = {
        "PASS": True,
        "mbpf_bypasses": byp_cnt,
        "dram_hits": hit_cnt,
        "bridge_r2_01_cold_false_hits": cold_hits,
        "bridge_r2_01_warm_concurrent_hits": warm_hits,
        "codec_clk_en_cyc": st3.codec_clk_en_cyc,
        "trace": hit_types,
    }
    print(f"[T3] PASS 1w_64B+SD byp={byp_cnt} hits={hit_cnt} Bridge-R2-01(cold_false={cold_hits}, warm={warm_hits}/8) codec_clk_en_cyc={st3.codec_clk_en_cyc}")

    # ------------------------------------------------------------------
    # T4: CPU mode=01 (Q4_64T_512B): CWF early serve + 2-bank 32KB DBC + N_VBQ=4 async lazy-comp
    # ------------------------------------------------------------------
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 40, 14, 4)
    lib.dc_rev2_reset(ctx, 0, 1, 2)  # prefill_stale_flag=2 (2 incomp + 62 comp) -> tests BOTH incomp WB & lazy-comp!
    cwf_cnt = 0
    dbc_cnt = 0
    for i in range(6):
        # Stride 0x1200000 preserves chunk_id=8 (Q4) & set_idx while blk_addr[4:0]=0 skips MBPF!
        addr = 0x10004000 + i * 0x1200000
        rr = Rev2RtlResp()
        rc = lib.dc_rev2_access_blocking(ctx, ctypes.byref(make_req(addr, rid=i, is_wr=0, comp_b=5, bk_lat=25)), ctypes.byref(rr))
        assert rc == 0
        assert rr.hit_type == 0, f"T4 miss {i} had stale hit_type={rr.hit_type} (expected 0)"
        if rr.cwf_served:
            cwf_cnt += 1
        # Immediately re-read subline 1 -> should hit 2-bank 32KB DBC!
        rr2 = Rev2RtlResp()
        rc = lib.dc_rev2_access_blocking(ctx, ctypes.byref(make_req(addr + 64, rid=16 + i, is_wr=0, comp_b=5, bk_lat=25)), ctypes.byref(rr2))
        assert rc == 0
        assert rr2.hit_type == 4, f"T4 DBC hit {i} expected hit_type=4, got {rr2.hit_type}"
        if rr2.dbc_hit:
            dbc_cnt += 1
        lib.dc_rev2_step(ctx, 80)
    # Let async VBQ background lazy-compressions finish
    lib.dc_rev2_step(ctx, 400)
    st4 = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st4))
    lib.dc_rev2_destroy(ctx)
    assert cwf_cnt >= 4, f"T4 expected CWF early serve >=4, got {cwf_cnt}"
    assert dbc_cnt >= 4, f"T4 expected 2-bank DBC hit >=4, got {dbc_cnt}"
    assert st4.lazy_comp_triggers >= 1 and st4.codec_clk_en_cyc > 0, \
        f"T4 expected async VBQ lazy_comp >=1 & codec_clk_en > 0, got lazy={st4.lazy_comp_triggers} clk_en={st4.codec_clk_en_cyc}"
    assert st4.incomp_evict_triggers >= 1, \
        f"T4 expected incomp_evict_triggers >=1, got {st4.incomp_evict_triggers}"
    results["T4_q4_cwf_dbc_vbq_lazy"] = {
        "PASS": True,
        "cwf_serves": cwf_cnt,
        "dbc_hits": dbc_cnt,
        "lazy_comp_triggers": st4.lazy_comp_triggers,
        "incomp_evict_triggers": st4.incomp_evict_triggers,
        "codec_clk_en_cyc": st4.codec_clk_en_cyc,
        "icg_vbq_active_cyc": st4.icg_vbq_active_cyc,
    }
    print(f"[T4] PASS Q4_64T cwf={cwf_cnt} dbc={dbc_cnt} lazy_comp={st4.lazy_comp_triggers} incomp={st4.incomp_evict_triggers} codec_clk_en={st4.codec_clk_en_cyc}")

    # ------------------------------------------------------------------
    # T5: WAY_ZERO write reclaim + 0-HBM read hit
    # ------------------------------------------------------------------
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 30, 14, 5)
    lib.dc_rev2_reset(ctx, 0, 1, 0)
    # Part A: Fast 0-HBM WAY_ZERO read hit (host_req_is_zero=1 -> 0 HBM bursts, 0 codec!)
    rr_fast = Rev2RtlResp()
    assert lib.dc_rev2_access_blocking(ctx, ctypes.byref(make_req(0x500000, rid=1, is_wr=0, is_zero=1)), ctypes.byref(rr_fast)) == 0
    st5 = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st5))
    lib.dc_rev2_destroy(ctx)
    assert rr_fast.dram_hit == 1 and rr_fast.hit_type == 3, \
        f"T5 expected WAY_ZERO hit_type=3, got hit={rr_fast.dram_hit} type={rr_fast.hit_type}"
    assert st5.hbm_rd_bursts == 0 and st5.codec_clk_en_cyc == 0, \
        f"T5 expected 0 HBM rd & 0 codec_clk_en, got hbm={st5.hbm_rd_bursts} codec={st5.codec_clk_en_cyc}"
    results["T5_way_zero_reclaim"] = {
        "PASS": True,
        "hit_type": rr_fast.hit_type,
        "hbm_rd_bursts": st5.hbm_rd_bursts,
        "codec_clk_en_cyc": st5.codec_clk_en_cyc,
    }
    print(f"[T5] PASS WAY_ZERO hit_type={rr_fast.hit_type} hbm_rd_bursts={st5.hbm_rd_bursts} codec_clk_en={st5.codec_clk_en_cyc}")

    # ------------------------------------------------------------------
    # T6: GPU 512B Flat mode (cfg_gpu_flat_mode=1):
    #     (a) default_mode=1 -> starts active Comp 512B at cyc 0 (win5 check!)
    #     (b) default_mode=0 -> starts in PT (0 codec_clk_en) -> 75% DBC reuse promotes to Comp 512B!
    # ------------------------------------------------------------------
    ctx_act = lib.dc_rev2_create(0, 1, 1, 256, 30, 14, 60)
    lib.dc_rev2_reset(ctx_act, 1, 1, 0)
    rr_act = Rev2RtlResp()
    assert lib.dc_rev2_access_blocking(ctx_act, ctypes.byref(make_req(0x680000, rid=1, is_wr=1, comp_b=4, is_gpu_128b=0, hbm_lat=2, bk_lat=10)), ctypes.byref(rr_act)) == 0
    assert rr_act.gpu_pt_active == 0, f"T6a expected default_mode=1 to start active Comp 512B (gpu_pt_active=0), got {rr_act.gpu_pt_active}"
    lib.dc_rev2_destroy(ctx_act)

    ctx = lib.dc_rev2_create(0, 1, 0, 256, 30, 14, 6)
    lib.dc_rev2_reset(ctx, 1, 0, 0)
    # First 10 requests in PT mode: must have gpu_pt_active=1 and codec_clk_en_cyc=0
    pt_seen = 0
    for i in range(10):
        rr = Rev2RtlResp()
        req = make_req(0x600000 + i * 128, rid=i & 0x1F, is_wr=0, comp_b=4, is_gpu_128b=1, hbm_lat=4, bk_lat=20)
        assert lib.dc_rev2_access_blocking(ctx, ctypes.byref(req), ctypes.byref(rr)) == 0
        if rr.gpu_pt_active == 1:
            pt_seen += 1
    st6_pt = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st6_pt))
    assert pt_seen == 10 and st6_pt.codec_clk_en_cyc == 0, \
        f"T6 PT warmup expected pt_seen=10 & codec_clk_en=0, got pt={pt_seen} clk_en={st6_pt.codec_clk_en_cyc}"

    # Drive 4x128B coalesced compressible GPU reads (75% DBC hit, comp_b=4 -> n_comp=64 < 70=0.875*80!)
    # Warmup=64 DBC fills (256 128B reqs) + 2 windows (768 reqs) = ~1024 reqs -> Idle-Tag promotes!
    promoted = False
    for i in range(10, 1300):
        rr = Rev2RtlResp()
        req = make_req(0x600000 + i * 128, rid=i & 0x1F, is_wr=0, comp_b=4, is_gpu_128b=1, hbm_lat=2, bk_lat=10)
        assert lib.dc_rev2_access_blocking(ctx, ctypes.byref(req), ctypes.byref(rr)) == 0
        if rr.gpu_pt_active == 0:
            promoted = True
            # Issue 4 compressed GPU 512B writes after promotion to verify codec_clk_en & gpu_comp_reqs
            for j in range(4):
                req2 = make_req(0x700000 + j * 512, rid=(j + 1) & 0x1F, is_wr=1, comp_b=4, is_gpu_128b=0, hbm_lat=2, bk_lat=10)
                assert lib.dc_rev2_access_blocking(ctx, ctypes.byref(req2), ctypes.byref(rr)) == 0
            break
    st6 = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st6))
    lib.dc_rev2_destroy(ctx)
    assert promoted and st6.gpu_idletag_promotes >= 1 and st6.gpu_comp_reqs >= 4 and st6.codec_clk_en_cyc > 0, \
        f"T6 expected GPU promote + comp_reqs>=4 + codec_clk_en>0, got prom={st6.gpu_idletag_promotes} comp={st6.gpu_comp_reqs} clk={st6.codec_clk_en_cyc}"
    results["T6_gpu_512b_idletag_promote"] = {
        "PASS": True,
        "pt_warmup_codec_clk_en": st6_pt.codec_clk_en_cyc,
        "gpu_idletag_promotes": st6.gpu_idletag_promotes,
        "gpu_idletag_demotes": st6.gpu_idletag_demotes,
        "gpu_pt_reqs": st6.gpu_pt_reqs,
        "gpu_comp_reqs": st6.gpu_comp_reqs,
        "post_promote_codec_clk_en_cyc": st6.codec_clk_en_cyc,
    }
    print(f"[T6] PASS GPU 512B PT(clk_en=0) -> Idle-Tag promote={st6.gpu_idletag_promotes} comp_reqs={st6.gpu_comp_reqs} codec_clk_en={st6.codec_clk_en_cyc}")

    # ------------------------------------------------------------------
    # T7: Native ICG idle gating + Cycle-0 Stage-2 dump + throughput benchmark
    # ------------------------------------------------------------------
    trace_base = os.path.join(REV2_DIR, "smoke_rev2_stage2")
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 30, 14, 7)
    assert lib.dc_rev2_trace_start(ctx, trace_base.encode(), 800) == 0
    lib.dc_rev2_reset(ctx, 0, 1, 1)

    # Idle 60 cycles -> verify ICG clock-enable gates OFF when MSHR/VBQ idle
    lib.dc_rev2_step(ctx, 60)
    st_idle = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st_idle))
    assert st_idle.icg_mshr_active_cyc == 0 and st_idle.icg_vbq_active_cyc == 0 and st_idle.codec_clk_en_cyc == 0, \
        f"T7 idle ICG expected 0/0/0, got mshr={st_idle.icg_mshr_active_cyc} vbq={st_idle.icg_vbq_active_cyc} codec={st_idle.codec_clk_en_cyc}"

    # Mix of non-blocking misses, DBC hit, and WAY_ZERO to populate Stage-2 smoke trace
    lib.dc_rev2_push_req(ctx, ctypes.byref(make_req(0x900000, rid=1, is_wr=1, is_zero=1, bk_lat=20)))
    lib.dc_rev2_step(ctx, 20)
    lib.dc_rev2_push_req(ctx, ctypes.byref(make_req(0x902000, rid=2, is_wr=0, comp_b=5, bk_lat=40)))
    lib.dc_rev2_step(ctx, 4)
    lib.dc_rev2_push_req(ctx, ctypes.byref(make_req(0x900000, rid=3, is_wr=0, bk_lat=40)))
    lib.dc_rev2_step(ctx, 350)
    pop_all(lib, ctx)
    lib.dc_rev2_trace_stop(ctx)

    with open(trace_base + "_meta.json") as f:
        meta = json.load(f)
    assert meta["schema_version"] == "rev2_stage2_v1"
    assert meta["starts_from_reset"] is True
    assert meta["stimulus_bits"] == 1344 and meta["golden_bits"] == 1216

    # Throughput benchmark (50,000 cycles)
    t0 = time.time()
    lib.dc_rev2_step(ctx, 50000)
    dt_bench = time.time() - t0
    kcyc_s = 50.0 / max(dt_bench, 1e-6)
    lib.dc_rev2_destroy(ctx)

    results["T7_icg_trace_and_speed"] = {
        "PASS": True,
        "idle_icg_mshr_cyc": st_idle.icg_mshr_active_cyc,
        "idle_icg_vbq_cyc": st_idle.icg_vbq_active_cyc,
        "idle_codec_clk_en_cyc": st_idle.codec_clk_en_cyc,
        "trace_cycles": meta["cycles"],
        "starts_from_reset": meta["starts_from_reset"],
        "throughput_kcyc_s": round(kcyc_s, 1),
    }
    print(f"[T7] PASS idle ICG=0/0/0, trace={meta['cycles']} cyc (starts_from_reset=True), speed={kcyc_s:.1f} Kcyc/s")

    # ------------------------------------------------------------------
    # T8: 32-req mixed Read+Write non-blocking burst (BUG-R2-04/05/07/08 regression!)
    #     Exercises concurrent MSHRs + HUM + 1w_64B wr + Q4 wr/rd + DBC hit + WAY_ZERO
    # ------------------------------------------------------------------
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 80, 14, 8)
    lib.dc_rev2_reset(ctx, 0, 1, 0)
    # Pre-warm 4 lines into HBM/DBC so burst mixes hits, misses, reads, and writes!
    for w_i in range(4):
        rr_w = Rev2RtlResp()
        assert lib.dc_rev2_access_blocking(
            ctx, ctypes.byref(make_req(0x2000000 + w_i * 0x1000, rid=w_i, is_wr=1, comp_b=5, bk_lat=30)),
            ctypes.byref(rr_w)
        ) == 0
    lib.dc_rev2_reset_stats(ctx)

    pushed32 = 0
    done32 = []
    seen_tags = set()
    for _ in range(6000):
        if pushed32 < 32 and lib.dc_rev2_can_push(ctx) == 1:
            is_wr = 1 if (pushed32 % 3 == 0) else 0
            is_zero = 1 if (pushed32 % 11 == 0 and is_wr == 0) else 0
            # Mix warm hits (every 4th), chunk-0 1w_64B, and distinct cold Q4 blocks
            if pushed32 % 4 == 1:
                addr = 0x2000000 + ((pushed32 // 4) % 4) * 0x1000 + 64
            else:
                addr = 0x2100000 + pushed32 * 0x2000
            rid = pushed32 & 0x1F
            rc = lib.dc_rev2_push_req(ctx, ctypes.byref(
                make_req(addr, rid=rid, is_wr=is_wr, is_zero=is_zero, comp_b=5, hbm_lat=8, bk_lat=80, tag=8000 + pushed32)
            ))
            if rc == 0:
                pushed32 += 1
        lib.dc_rev2_step(ctx, 1)
        for rr in pop_all(lib, ctx):
            done32.append(rr.req_id)
            seen_tags.add(rr.user_tag)
        if pushed32 == 32 and len(done32) == 32 and lib.dc_rev2_inflight_cnt(ctx) == 0:
            break
    rem_inf = lib.dc_rev2_inflight_cnt(ctx)
    st8 = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st8))
    lib.dc_rev2_destroy(ctx)
    assert len(done32) == 32 and len(seen_tags) == 32 and rem_inf == 0, \
        f"T8 32-req mixed R/W burst expected 32/32 unique completions & 0 inflight, got {len(done32)} ({len(seen_tags)} unique, rem_inf={rem_inf})"
    results["T8_32req_mixed_rw_burst"] = {
        "PASS": True,
        "pushed": pushed32,
        "completed": len(done32),
        "unique_tags": len(seen_tags),
        "hum_overtake_cnt": st8.hum_overtake_cnt,
        "mshr_full_cyc": st8.mshr_full_cyc,
        "total_cyc": st8.total_cyc,
    }
    print(f"[T8] PASS 32-req mixed R/W burst 32/32 unique done, hum={st8.hum_overtake_cnt}, mshr_full={st8.mshr_full_cyc}, cyc={st8.total_cyc}")

    # ------------------------------------------------------------------
    # T9: GPU SpMV-like random 128B low-reuse/incompressible PT check (BUG-R2-06!)
    #     Must STAY in GPU Pass-Through (0 false promotes, 0 codec_clk_en_cyc!)
    # ------------------------------------------------------------------
    ctx = lib.dc_rev2_create(0, 1, 0, 256, 30, 14, 9)
    lib.dc_rev2_reset(ctx, 1, 0, 0)
    spmv_n = 900
    spmv_pt_ok = 0
    for i in range(spmv_n):
        rr = Rev2RtlResp()
        # Random-stride 128B GPU reads with 0% DBC reuse (SpMV, even at comp_b=6 -> 512B decode wall 64 >> 17.5!)
        addr = 0x3000000 + ((i * 7919) & 0xFFFF) * 512
        req = make_req(addr, rid=i & 0x1F, is_wr=0, comp_b=6, is_gpu_128b=1, hbm_lat=2, bk_lat=10)
        assert lib.dc_rev2_access_blocking(ctx, ctypes.byref(req), ctypes.byref(rr)) == 0
        if rr.gpu_pt_active == 1:
            spmv_pt_ok += 1
    st9 = Rev2RtlStats()
    lib.dc_rev2_get_stats(ctx, ctypes.byref(st9))
    lib.dc_rev2_destroy(ctx)
    assert spmv_pt_ok == spmv_n and st9.gpu_idletag_promotes == 0 and st9.codec_clk_en_cyc == 0, \
        f"T9 GPU SpMV PT check expected 0 false promotes & 0 codec_clk_en, got pt_ok={spmv_pt_ok}/{spmv_n} prom={st9.gpu_idletag_promotes} clk={st9.codec_clk_en_cyc}"
    results["T9_gpu_spmv_pt_stay"] = {
        "PASS": True,
        "reqs": spmv_n,
        "pt_active_reqs": spmv_pt_ok,
        "gpu_idletag_promotes": st9.gpu_idletag_promotes,
        "codec_clk_en_cyc": st9.codec_clk_en_cyc,
    }
    print(f"[T9] PASS GPU SpMV PT stay {spmv_pt_ok}/{spmv_n} PT, promotes=0, codec_clk_en_cyc=0")
    return results, meta


def verify_stage2_replay(meta):
    sram_files = sorted(f for f in glob.glob(os.path.join(SRAM_DIR, "*.v")) if not os.path.basename(f).startswith("tb_"))
    simv = os.path.join(REV2_DIR, "simv_rev2_stage2_replay")
    cmd = [
        IVERILOG, "-g2012", "-o", simv,
        os.path.join(REV2_DIR, "tb_rev2_stage2_replay.v"),
        os.path.join(REV2_DIR, "rev2_stage1_top.v"),
        CTRL_RTL,
    ] + sram_files
    rc, out_c, dt_c = run_cmd(cmd, check=False)
    if rc != 0:
        print(f"[REPLAY] Local iverilog 13.0-devel compile returned {rc} (checking if declare-after-use):\n{out_c}")
        return {"PASS": False, "local_iverilog_rc": rc, "output": out_c[:1200]}

    run_rc, out_r, dt_r = run_cmd([
        VVP, simv,
        f"+STIM={meta['stimulus_hex']}",
        f"+GOLD={meta['golden_hex']}",
        f"+N_CYC={meta['cycles']}",
    ], check=False)
    ok = (run_rc == 0) and ("REV2_STAGE2_REPLAY_PASS" in out_r)
    print(f"[REPLAY] 4-state iverilog open-loop replay ({meta['cycles']} cyc, {dt_r:.2f}s): {'PASS' if ok else 'FAIL'}")
    for line in out_r.splitlines():
        if "REV2_STAGE2_REPLAY" in line or "MISM" in line:
            print("  " + line)
    return {"PASS": ok, "cycles": meta["cycles"], "compile_s": round(dt_c, 2), "run_s": round(dt_r, 2), "log": out_r.strip()}


def main():
    build_s, so_bytes = build_shared_library()
    lib = load_lib()
    t_res, meta = run_tests(lib)
    replay_res = verify_stage2_replay(meta)
    report = {
        "schema": "rev2_stage1_bridge_verification_v1",
        "so_path": OUT_SO,
        "so_bytes": so_bytes,
        "build_s": round(build_s, 2),
        "ctrl_rtl": CTRL_RTL,
        "sram_models_linked": 18,
        "struct_sizes": {
            "Rev2RtlReq": ctypes.sizeof(Rev2RtlReq),
            "Rev2RtlResp": ctypes.sizeof(Rev2RtlResp),
            "Rev2RtlStats": ctypes.sizeof(Rev2RtlStats),
        },
        "tests": t_res,
        "stage2_replay": replay_res,
        "ALL_STAGE1_TESTS_PASS": all(v["PASS"] for v in t_res.values()),
        "ALL_PASS": all(v["PASS"] for v in t_res.values()) and replay_res["PASS"],
    }
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport written to {REPORT_PATH} (ALL_STAGE1_TESTS_PASS={report['ALL_STAGE1_TESTS_PASS']}, STAGE2_REPLAY={replay_res['PASS']})")
    if not report["ALL_STAGE1_TESTS_PASS"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
