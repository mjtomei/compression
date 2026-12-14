#!/usr/bin/env python3
"""
gen_rev3_stage2_windows.py

Generates 7 frozen Cycle-0 (starts_from_reset=true) Stage-2 pin-level verification
windows (rev3_stage2_v1: 1344b stimulus / 1216b golden, Compact-v2 8T SRAMs ONLY,
ZERO AVFS) directly from Verilated libhbm_rev3_rtl_cosim.so (pc_hbm3e_ctrl_rev3.v),
saving them to /home/matt/compression/results/rev3_stage2_windows/:
  win1_rev3_q4_hum_vbq_2bankdbc          (2000 cyc)
  win2_rev3_mbpf_mshr32_sparse           (1600 cyc)
  win3_rev3_1w64b_mode00_icg_zerocodec   (1600 cyc)
  win4_rev3_q4_uncomp_quorum_drainfree   (2000 cyc)
  win5_rev3_cslot8_parallel_codec        (2000 cyc)
  win6_rev3_gpu_gemv_512b_active         (2000 cyc)
  win7_rev3_gpu_sparse_idletag_pt        (2000 cyc)
"""
from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

REV3_DIR = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/rev3")
sys.path.insert(0, str(REV3_DIR))
import build_and_test_rev3_stage1 as b3

SO_PATH = Path("/home/matt/compression/fc_signoff/hbm_pareto_test/dramcache_signoff/libhbm_rev3_rtl_cosim.so")
OUT_DIR = Path("/home/matt/compression/results/rev3_stage2_windows")


def pad_to_cycles(lib, ctx, target_cyc: int, st_total: int):
    rem = max(0, target_cyc - st_total)
    if rem > 0:
        lib.dc_rev2_step(ctx, rem)


def gen_all():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lib = b3.bind_lib(SO_PATH)

    # win1: CPU Q4 HUM + 2-bank 8T DBC + N_VBQ=4 async lazy-comp (2000 cyc)
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 40, 20, 101)
    lib.dc_rev3_set_codec_latencies(ctx, 20, 20)
    lib.dc_rev2_trace_start(ctx, str(OUT_DIR / "win1_rev3_q4_hum_vbq_2bankdbc").encode(), 2000)
    lib.dc_rev2_reset(ctx, 0, 1, 2)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    reqs = []
    for i in range(16):
        reqs.append(b3.make_req(b3.same_set_addr(2, i, 0), 1000 + i * 2, (i * 2) % 32, is_wr=(i % 4 == 0), hbm_lat=6, bk_lat=30, cb=5))
        reqs.append(b3.make_req(b3.same_set_addr(2, i, 1), 1001 + i * 2, (i * 2 + 1) % 32, is_wr=0, hbm_lat=6, bk_lat=30, cb=5))
    b3.run_burst_ooo(lib, ctx, reqs, max_cyc=1700)
    lib.dc_rev2_step(ctx, 400)
    lib.dc_rev2_trace_stop(ctx)
    lib.dc_rev2_destroy(ctx)

    # win2: CPU sparse MBPF bypass + N_MSHR=32 + coalescing (1600 cyc)
    ctx = lib.dc_rev2_create(0, 0, 1, 64, 80, 20, 102)
    lib.dc_rev2_trace_start(ctx, str(OUT_DIR / "win2_rev3_mbpf_mshr32_sparse").encode(), 1600)
    lib.dc_rev2_reset(ctx, 0, 1, 0)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    reqs = [b3.make_req(b3.same_set_addr(2, i % 12, i % 4) + (i % 7) * 512, 2000 + i, i % 32, is_wr=(i % 6 == 0), hbm_lat=8, bk_lat=70, cb=6) for i in range(36)]
    b3.run_burst_ooo(lib, ctx, reqs, max_cyc=1400)
    lib.dc_rev2_step(ctx, 300)
    lib.dc_rev2_trace_stop(ctx)
    lib.dc_rev2_destroy(ctx)

    # win3: CPU 1w_64B mode=00 + native ICG idle gating (0.000% codec_clk_en, 1600 cyc)
    ctx = lib.dc_rev2_create(0, 0, 0, 256, 50, 20, 103)
    lib.dc_rev2_trace_start(ctx, str(OUT_DIR / "win3_rev3_1w64b_mode00_icg_zerocodec").encode(), 1600)
    lib.dc_rev2_reset(ctx, 0, 0, 1)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 0, 1)
    reqs = [b3.make_req(b3.same_set_addr(2, i % 6, i % 8), 3000 + i, i % 32, is_wr=(i % 5 == 0), hbm_lat=8, bk_lat=45, cb=16) for i in range(28)]
    b3.run_burst_ooo(lib, ctx, reqs, max_cyc=1200)
    lib.dc_rev2_step(ctx, 500)  # idle ICG gating window
    lib.dc_rev2_trace_stop(ctx)
    lib.dc_rev2_destroy(ctx)

    # win4: Rev-3 4-pin Global Quorum + drain-free Q4_512B <-> DC_Q4_UNCOMP + lazy decompress (2000 cyc)
    ctx = lib.dc_rev2_create(1, 0, 1, 256, 30, 16, 104)
    lib.dc_rev3_set_codec_latencies(ctx, 16, 16)
    lib.dc_rev2_trace_start(ctx, str(OUT_DIR / "win4_rev3_q4_uncomp_quorum_drainfree").encode(), 2000)
    lib.dc_rev2_reset(ctx, 0, 1, 1)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 0, 2, 1)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 1, 1, 1)
    # Phase A: Q4_512B under quorum mode=1
    lib.dc_rev3_set_quorum(ctx, 1, 1, 0)
    reqs_a = [b3.make_req(b3.same_set_addr(2, i, 0), 4000 + i, i % 32, is_wr=0, hbm_lat=6, bk_lat=20, cb=4) for i in range(10)]
    b3.run_burst_ooo(lib, ctx, reqs_a, max_cyc=800)
    lib.dc_rev2_step(ctx, 200)
    # Phase B: Global Quorum flip -> DC_Q4_UNCOMP (mode=2), drain-free + lazy decompress!
    lib.dc_rev3_set_quorum(ctx, 1, 2, 0)
    lib.dc_rev2_step(ctx, 8)
    reqs_b = [b3.make_req(b3.same_set_addr(2, i, 2), 4100 + i, i % 32, is_wr=0, hbm_lat=6, bk_lat=20, cb=4) for i in range(12)]
    b3.run_burst_ooo(lib, ctx, reqs_b, max_cyc=800)
    lib.dc_rev2_step(ctx, 400)
    lib.dc_rev2_trace_stop(ctx)
    lib.dc_rev2_destroy(ctx)

    # win5: Rev-3 N_CSLOT=8 multi-in-flight parallel codec stress (2000 cyc)
    ctx = lib.dc_rev2_create(0, 0, 1, 256, 30, 24, 105)
    lib.dc_rev3_set_codec_latencies(ctx, 24, 24)
    lib.dc_rev2_trace_start(ctx, str(OUT_DIR / "win5_rev3_cslot8_parallel_codec").encode(), 2000)
    lib.dc_rev2_reset(ctx, 0, 1, 1)
    lib.dc_rev2_set_chunk_mode_csr(ctx, 2, 1, 1)
    # Populate + trigger VBQ lazy-comp + fire parallel WAY_COMP decodes
    reqs_p = [b3.make_req(b3.same_set_addr(2, i, 0) + (sec * 512), 5000 + i * 2 + sec, (i * 2 + sec) % 32, is_wr=0, hbm_lat=6, bk_lat=18, cb=4) for i in range(12) for sec in range(2)]
    b3.run_burst_ooo(lib, ctx, reqs_p, max_cyc=1100)
    lib.dc_rev2_step(ctx, 250)
    reqs_c = [b3.make_req(b3.same_set_addr(2, i, 3), 5200 + i, i % 32, is_wr=0, hbm_lat=6, bk_lat=18, cb=4) for i in range(12)]
    b3.run_burst_ooo(lib, ctx, reqs_c, max_cyc=600)
    lib.dc_rev2_step(ctx, 200)
    lib.dc_rev2_trace_stop(ctx)
    lib.dc_rev2_destroy(ctx)

    # win6: GPU 512B flat mode active (Idle-Tag promote + N_CSLOT=8 encode/decode, 2000 cyc)
    ctx = lib.dc_rev2_create(0, 1, 1, 256, 30, 20, 106)
    lib.dc_rev3_set_codec_latencies(ctx, 20, 20)
    lib.dc_rev2_set_gpu_cfgs(ctx, 32, 8)
    lib.dc_rev2_trace_start(ctx, str(OUT_DIR / "win6_rev3_gpu_gemv_512b_active").encode(), 2000)
    lib.dc_rev2_reset(ctx, 1, 1, 0)
    reqs_g = [b3.make_req(0x0001_0000_0000 + (i % 16) * 512, 6000 + i, i % 32, is_wr=(i < 16), hbm_lat=6, bk_lat=30, cb=5, is_gpu=1) for i in range(32)]
    b3.run_burst_ooo(lib, ctx, reqs_g, max_cyc=1700)
    lib.dc_rev2_step(ctx, 400)
    lib.dc_rev2_trace_stop(ctx)
    lib.dc_rev2_destroy(ctx)

    # win7: GPU sparse Idle-Tag PT (0.000% codec_clk_en, 2000 cyc)
    ctx = lib.dc_rev2_create(0, 1, 0, 256, 30, 20, 107)
    lib.dc_rev2_set_gpu_cfgs(ctx, 64, 16)
    lib.dc_rev2_trace_start(ctx, str(OUT_DIR / "win7_rev3_gpu_sparse_idletag_pt").encode(), 2000)
    lib.dc_rev2_reset(ctx, 1, 0, 0)
    reqs_s = [b3.make_req(0x0002_0000_0000 + i * 4096, 7000 + i, i % 32, is_wr=0, hbm_lat=6, bk_lat=30, cb=16, is_gpu=1) for i in range(24)]
    b3.run_burst_ooo(lib, ctx, reqs_s, max_cyc=1600)
    lib.dc_rev2_step(ctx, 500)
    lib.dc_rev2_trace_stop(ctx)
    lib.dc_rev2_destroy(ctx)

    metas = sorted(OUT_DIR.glob("*_meta.json"))
    tot = 0
    for mp in metas:
        m = json.loads(mp.read_text())
        tot += int(m["cycles"])
        print(f"  [GEN] {mp.name}: cycles={m['cycles']} starts_from_reset={m['starts_from_reset']} schema={m['schema_version']}")
    print(f"[GEN_DONE] {len(metas)} Rev-3 Stage-2 windows ({tot} total cycles) in {OUT_DIR}")


if __name__ == "__main__":
    gen_all()
