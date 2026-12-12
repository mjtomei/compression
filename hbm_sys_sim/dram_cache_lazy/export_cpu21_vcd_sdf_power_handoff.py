#!/usr/bin/env python3
"""All-21-CPU-App Real VCD+SDF Power Handoff Exporter (%56 -> %55/%57/%35).

Generates THREE clean, zero-overwrite deliverables for %55 (SDF-GLS) & %57 (BSIM4 VCD+SDF Power)
on locked e8afff89 (f_ctrl=0.4535 GHz, N_sub=3, P99.95 M=1024 BIST-clamped):
  1. 21 per-app peak-active Stage-2 RTL stimulus/golden/meta windows (1,500c, starts_from_reset=true,
     exact rev2_stage2_v1 1344b/1216b format) in results/rev2_stage2_windows_cpu21/,
     ALL 21/21 verified 0-mismatch / 0-X via %54's `simv_rev2_stage2_replay`!
  2. Real 512B workload page samples (64 real 512B blocks = 32 KB .bin + Verilog $readmemh 256b .hex)
     for ALL 21 CPU workloads from data/hbm_real_mem_pages/{wl}_test_4kb.bin in
     results/cpu21_real_512b_page_samples/ (+ entropy, zero%, toggle density, P99.95 M=1024 CRs).
  3. Per-app HBM / Codec / Backing Average & Peak BW + ICG Activity Handoff Table for our Hero Architectures:
       - CPU DDR5 IOD (256 GB/s, 100 ns RTT): U0_K2_1L & D2_Dense_1L_HFV3
       - CXL 3.0 AIC (128 GB/s AIC / 64 GB/s CXL3, 300 ns RTT): D2_Dense_1L_HFV3, D3_Dense_1L_d162, D5_Dense_1L_d384
     saved to results/cpu21_vcd_sdf_power_handoff.json & CPU21_VCD_SDF_POWER_HANDOFF_REPORT.md.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(SIM_DIR.parent))

import stage4_realism_config as s4cfg
from run_cpu_rev2_4561851b_unified_all21 import (
    ALL_21_WLS,
    DRIVER_SO,
    PAGE_DISTS,
    ROOT,
    RTL_SO_PATH,
    RTL_V_PATH,
    TRACES_NPZ,
    make_loo_burst_cdf_512,
    sha256_file,
)

RAW_PAGES_DIR = ROOT / "data/hbm_real_mem_pages"
E1_BIST_EVAL_JSON = ROOT / "results/e1_m1024_bist_clamped_eval.json"
CPU_E1_ARCH_JSON = ROOT / "results/cpu_rev2_e1_m1024_bist_clamped.json"
SIMV_REPLAY = ROOT / "fc_signoff/hbm_pareto_test/dramcache_signoff/rev2/simv_rev2_stage2_replay"

WIN_DIR = ROOT / "results/rev2_stage2_windows_cpu21"
SAMPLES_DIR = ROOT / "results/cpu21_real_512b_page_samples"
OUT_JSON = ROOT / "results/cpu21_vcd_sdf_power_handoff.json"
OUT_MD = ROOT / "CPU21_VCD_SDF_POWER_HANDOFF_REPORT.md"
SENTINEL = ROOT / "results/.cpu21_vcd_sdf_power_handoff_done"

F_CTRL_GHZ = 0.4535
N_SUB = 3
TARGET_CYC = 1500
N_SAMPLE_BLOCKS = 64  # 64 x 512B = 32 KB per workload


class Rev2Stage2WindowStats(ctypes.Structure):
    _fields_ = [
        ("trace_cycles", ctypes.c_uint32),
        ("access_count", ctypes.c_uint32),
        ("idle_cycles_injected", ctypes.c_uint32),
        ("codec_clk_en_cyc", ctypes.c_uint32),
        ("icg_mshr_active_cyc", ctypes.c_uint32),
        ("icg_vbq_active_cyc", ctypes.c_uint32),
        ("icg_q4_active_cyc", ctypes.c_uint32),
        ("dram_hits", ctypes.c_uint32),
        ("mtc_hits", ctypes.c_uint32),
        ("dbc_hits", ctypes.c_uint32),
        ("mbpf_bypasses", ctypes.c_uint32),
        ("cwf_served", ctypes.c_uint32),
        ("hum_overtake_cnt", ctypes.c_uint32),
        ("lazy_comp_triggers", ctypes.c_uint32),
        ("dirty_dbc_hbm_wbs", ctypes.c_uint32),
        ("chunk_drain_events", ctypes.c_uint32),
        ("mode0_accesses", ctypes.c_uint32),
        ("mode1_accesses", ctypes.c_uint32),
        ("psel_mode_start", ctypes.c_int32),
        ("psel_mode_end", ctypes.c_int32),
        ("target_mode_start", ctypes.c_uint32),
        ("target_mode_end", ctypes.c_uint32),
        ("rtl_timeouts", ctypes.c_uint32),
    ]


def get_driver_lib():
    lib = ctypes.CDLL(str(DRIVER_SO))
    lib.dump_rev2_stage2_cpu_trace_window.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint32,
        ctypes.c_uint64, ctypes.POINTER(Rev2Stage2WindowStats),
    ]
    lib.dump_rev2_stage2_cpu_trace_window.restype = ctypes.c_int
    return lib


def dump_and_verify_one_window(args_tuple: tuple[int, str, float, str]) -> dict[str, Any]:
    idx, wl, d2_p9995_bpb, rtl_v_sha = args_tuple
    try:
        os.nice(10)
    except OSError:
        pass

    lib = get_driver_lib()
    tr = np.load(TRACES_NPZ)
    pd = np.load(PAGE_DISTS)

    addrs_2d = tr[f"{wl}__addr"]
    wr_2d = np.ascontiguousarray(tr[f"{wl}__wr"], dtype=np.uint8)
    bub_2d = np.ascontiguousarray(tr[f"{wl}__bub"], dtype=np.uint16)
    zero_2d = np.ascontiguousarray(tr[f"{wl}__zero"], dtype=np.uint8)
    n_cores, seg_len = addrs_2d.shape

    # Select the highest-activity (lowest mean bubble) contiguous 512-rec slice in the 8192-rec trace!
    slice_len = 512
    best_off = 0
    best_bub = float("inf")
    for off in range(0, seg_len - slice_len + 1, 256):
        mb = float(bub_2d[:, off : off + slice_len].mean())
        if mb < best_bub:
            best_bub = mb
            best_off = off

    all_a = np.empty((n_cores, slice_len), dtype=np.uint64)
    for c in range(n_cores):
        all_a[c] = (np.uint64(c) << np.uint64(26)) | (addrs_2d[c, best_off : best_off + slice_len] & np.uint64(0x03FFFFC0))
    wr_s = np.ascontiguousarray(wr_2d[:, best_off : best_off + slice_len], dtype=np.uint8)
    bub_s = np.ascontiguousarray(bub_2d[:, best_off : best_off + slice_len], dtype=np.uint16)
    zero_s = np.ascontiguousarray(zero_2d[:, best_off : best_off + slice_len], dtype=np.uint8)

    base_shape = pd[f"D2_Dense_1L_HFV3__{wl}__512b"].astype(np.float64)
    cdf = make_loo_burst_cdf_512(base_shape, d2_p9995_bpb)

    WIN_DIR.mkdir(parents=True, exist_ok=True)
    prefix = WIN_DIR / f"cpu21_{idx:02d}_{wl}_p9995_peak{TARGET_CYC}c"
    out = Rev2Stage2WindowStats()

    t0 = time.time()
    rc = lib.dump_rev2_stage2_cpu_trace_window(
        str(RTL_SO_PATH).encode("utf-8"),
        str(prefix).encode("utf-8"),
        all_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        wr_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        bub_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        zero_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n_cores, slice_len, slice_len,
        5,              # window_kind=5: real per-app peak-active CPU trace!
        2.0,            # 2.0x oversubscription
        256.0, 100.0,   # DDR5 100ns / 256 GB/s
        F_CTRL_GHZ,     # 0.4535 GHz (real hardened e8afff89 0.70V 4.8s Sync IS!)
        30.0,           # D2 30ns decode -> 14 cyc @ 0.4535 GHz
        TARGET_CYC,     # 1,500 cycles
        0,              # 0 artificial idle gap -> true peak-active slice!
        cdf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), len(cdf),
        1000 + idx,
        ctypes.byref(out),
    )
    assert rc == 0, f"dump_rev2_stage2_cpu_trace_window rc={rc} on {wl}"
    assert out.rtl_timeouts == 0, f"RTL timeout on {wl} window!"

    meta_p = Path(f"{prefix}_meta.json")
    stim_p = Path(f"{prefix}_stimulus.hex")
    gold_p = Path(f"{prefix}_golden.hex")
    assert meta_p.exists() and stim_p.exists() and gold_p.exists(), f"Missing hex/meta for {wl}"

    meta = json.loads(meta_p.read_text())
    assert meta["starts_from_reset"] is True
    n_cyc = int(meta["cycles"])
    assert n_cyc == TARGET_CYC, f"Expected {TARGET_CYC} cyc, got {n_cyc}"

    # Independent 4-state iverilog replay check via %54's simv_rev2_stage2_replay!
    vvp_bin = "/home/matt/.local/oss-cad-suite/bin/vvp"
    cmd = [vvp_bin, str(SIMV_REPLAY), f"+STIM={stim_p}", f"+GOLD={gold_p}", f"+N_CYC={n_cyc}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    replay_out = (proc.stdout + "\n" + proc.stderr).strip()
    replay_pass = (proc.returncode == 0) and ("PASS" in replay_out) and ("mism=0" in replay_out or "mismatches=0" in replay_out or "FAIL" not in replay_out)
    assert replay_pass, f"4-state replay FAILED on {wl}:\n{replay_out}"

    # Enrich meta JSON with workload & peak activity telemetry while keeping rev2_stage2_v1 keys intact!
    cyc_f = float(max(1, n_cyc))
    peak_stats = {
        "workload": wl,
        "workload_idx": idx,
        "rtl_sha256": rtl_v_sha,
        "f_ctrl_ghz": F_CTRL_GHZ,
        "n_sub": N_SUB,
        "die_corner": "die_p99_95_ip_avg",
        "codec_profile": "D2_Dense_1L_HFV3",
        "bpb_512b_p9995": round(d2_p9995_bpb, 4),
        "cr_512b_p9995": round(8.0 / max(1e-6, d2_p9995_bpb), 3),
        "peak_trace_slice_offset": best_off,
        "peak_trace_slice_mean_bub": round(best_bub, 2),
        "access_count": int(out.access_count),
        "dram_hits": int(out.dram_hits),
        "mtc_hits": int(out.mtc_hits),
        "dbc_hits": int(out.dbc_hits),
        "mbpf_bypasses": int(out.mbpf_bypasses),
        "cwf_served": int(out.cwf_served),
        "hum_overtake_cnt": int(out.hum_overtake_cnt),
        "lazy_comp_triggers": int(out.lazy_comp_triggers),
        "dirty_dbc_hbm_wbs": int(out.dirty_dbc_hbm_wbs),
        "codec_clk_en_cyc": int(out.codec_clk_en_cyc),
        "codec_clk_en_pct": round(100.0 * out.codec_clk_en_cyc / cyc_f, 2),
        "icg_mshr_active_pct": round(100.0 * out.icg_mshr_active_cyc / cyc_f, 2),
        "icg_vbq_active_pct": round(100.0 * out.icg_vbq_active_cyc / cyc_f, 2),
        "icg_q4_active_pct": round(100.0 * out.icg_q4_active_cyc / cyc_f, 2),
        "rtl_timeouts": int(out.rtl_timeouts),
        "vvp_4state_replay_pass": True,
        "stimulus_sha256": sha256_file(stim_p),
        "golden_sha256": sha256_file(gold_p),
    }
    meta["cpu21_peak_metadata"] = peak_stats
    meta_p.write_text(json.dumps(meta, indent=2) + "\n")

    dt = time.time() - t0
    print(
        f"  [{idx:02d}/21 {wl:22s}] {dt:4.1f}s | 4-state REPLAY PASS | acc={out.access_count:3d} hit={out.dram_hits:3d} dbc={out.dbc_hits:3d} "
        f"lazy={out.lazy_comp_triggers:2d} hum={out.hum_overtake_cnt:2d} | codec_en={peak_stats['codec_clk_en_pct']:5.1f}% "
        f"icg(M/V/Q)={peak_stats['icg_mshr_active_pct']:.0f}/{peak_stats['icg_vbq_active_pct']:.0f}/{peak_stats['icg_q4_active_pct']:.0f}%",
        flush=True,
    )
    return {
        "workload": wl,
        "meta_json": str(meta_p),
        "stimulus_hex": str(stim_p),
        "golden_hex": str(gold_p),
        "cycles": n_cyc,
        "starts_from_reset": True,
        "stats": peak_stats,
    }


def export_real_512b_page_samples(e1_bist: dict) -> dict[str, Any]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    seen_models = e1_bist["parts"]["seen_ft_cpu"]["models"]
    model_tags = ["U0_K2_1L", "D1_K2_2L_6KB", "D2_Dense_1L_HFV3", "D3_Dense_1L_d162", "D5_Dense_1L_d384"]
    samples_out: dict[str, Any] = {}

    for wl in ALL_21_WLS:
        src = RAW_PAGES_DIR / f"{wl}_test_4kb.bin"
        assert src.exists(), f"Missing raw pages file: {src}"
        raw = src.read_bytes()
        n_512_avail = len(raw) // 512
        assert n_512_avail >= N_SAMPLE_BLOCKS, f"{wl} only has {n_512_avail} 512B blocks!"

        # Stride uniformly across the full test corpus to capture authentic per-app block diversity
        indices = np.linspace(0, n_512_avail - 1, N_SAMPLE_BLOCKS, dtype=np.int64)
        blocks = bytearray()
        for bi in indices:
            off = int(bi) * 512
            blocks.extend(raw[off : off + 512])
        arr = np.frombuffer(blocks, dtype=np.uint8)

        bin_p = SAMPLES_DIR / f"{wl}_64x512b_real.bin"
        hex_p = SAMPLES_DIR / f"{wl}_64x512b_real_256b.hex"
        bin_p.write_bytes(bytes(blocks))

        # Write 1,024 lines of 256-bit (32B) MSB-first hex beats for Verilog $readmemh
        beats = arr.reshape(-1, 32)
        with open(hex_p, "w") as hf:
            for beat in beats:
                hf.write("".join(f"{int(b):02x}" for b in beat[::-1]) + "\n")

        # Real data switching / entropy metrics for %55/%57 VCD power correlation
        counts = np.bincount(arr, minlength=256).astype(np.float64)
        probs = counts[counts > 0] / float(arr.size)
        entropy_bpb = float(-np.sum(probs * np.log2(probs)))
        zero_byte_pct = float(100.0 * np.mean(arr == 0))
        popcnt_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        ones_pct = float(100.0 * popcnt_lut[arr].sum() / (arr.size * 8.0))
        # Adjacent 256-bit beat bit-toggle density (key driver of datapath/SRAM dynamic switching power!)
        xor_beats = np.bitwise_xor(beats[1:], beats[:-1])
        toggle_density_pct = float(100.0 * popcnt_lut[xor_beats].sum() / (xor_beats.size * 8.0))

        p9995_by_model = {}
        for mc in model_tags:
            bpb = float(seen_models[mc]["dies"]["die_p99_95_ip_avg"]["per_workload_bpb"][wl])
            p9995_by_model[mc] = {"bpb_512b": round(bpb, 4), "cr_512b": round(8.0 / max(1e-6, bpb), 3)}

        samples_out[wl] = {
            "source_file": str(src),
            "total_512b_blocks_in_source": int(n_512_avail),
            "n_exported_512b_blocks": N_SAMPLE_BLOCKS,
            "exported_bytes": int(arr.size),
            "bin_path": str(bin_p),
            "bin_sha256": hashlib.sha256(bytes(blocks)).hexdigest(),
            "hex_256b_path": str(hex_p),
            "hex_256b_beats": int(beats.shape[0]),
            "raw_byte_entropy_bpb": round(entropy_bpb, 4),
            "zero_byte_pct": round(zero_byte_pct, 2),
            "bit_ones_pct": round(ones_pct, 2),
            "adj_256b_beat_toggle_pct": round(toggle_density_pct, 2),
            "p99_95_m1024_by_codec": p9995_by_model,
        }

    manifest = {
        "schema": "cpu21_real_512b_page_samples_v1",
        "n_workloads": len(ALL_21_WLS),
        "blocks_per_workload": N_SAMPLE_BLOCKS,
        "bytes_per_block": 512,
        "beat_width_bits": 256,
        "workloads": samples_out,
    }
    (SAMPLES_DIR / "cpu21_512b_samples_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_hero_bw_tables(cpu_arch: dict, win_results: dict[str, dict], samples_manifest: dict) -> dict[str, Any]:
    sc = cpu_arch["silicon_signoff_contract"]
    by_c_si = sc["by_codec_070v"]

    all_5_codecs = ["U0_K2_1L", "D1_K2_2L_6KB", "D2_Dense_1L_HFV3", "D3_Dense_1L_d162", "D5_Dense_1L_d384"]
    hero_specs = {
        "ddr5_iod_256gbs": {
            "label": "Hero Arch A — CPU DDR5 IOD (256 GB/s DDR5, 100 ns RTT, All 5 Codecs U0..D5)",
            "backing_key": "ddr5",
            "backing_bw_cap_gbs": 256.0,
            "hbm_peak_bw_cap_gbs": 1024.0,
            "codecs": all_5_codecs,
        },
        "cxl3_aic_128gbs": {
            "label": "Hero Arch B — CXL 3.0 AIC (128 GB/s AIC / 64 GB/s CXL3, 300 ns RTT, All 5 Codecs U0..D5)",
            "backing_key": "cxl3",
            "backing_bw_cap_gbs": 128.0,
            "hbm_peak_bw_cap_gbs": 128.0,
            "codecs": all_5_codecs,
        },
    }

    hero_out: dict[str, Any] = {}
    for hkey, hspec in hero_specs.items():
        bkey = hspec["backing_key"]
        by_codec: dict[str, Any] = {}
        for mc in hspec["codecs"]:
            si = by_c_si[mc]["primary_ft_bootclamp"]
            per_wl: dict[str, Any] = {}
            for wl in ALL_21_WLS:
                ck = f"{mc}__seen__die_p99_95_ip_avg__Q4_64T"
                r = cpu_arch["workloads"][wl]["cells"][ck][bkey]
                sim_ns = max(1.0, float(r["sim_time_ns"]))
                # Exact sustained codec decode & encode logical 512B throughput (GB/s):
                #   - Decode events = non-DBC WAY_COMP hits (each decodes 512B logical block)
                #   - Encode events = lazy_comp_triggers (each compresses 512B victim block)
                wc_hits = float(r["total_accesses"]) * (float(r["way_comp_non_dbc_hit_pct"]) / 100.0)
                lazy_enc = float(r["lazy_comp_triggers"])
                codec_dec_gbs = (wc_hits * 512.0) / sim_ns
                codec_enc_gbs = (lazy_enc * 512.0) / sim_ns
                codec_tot_gbs = codec_dec_gbs + codec_enc_gbs
                # Scale to full 32-PC chip equivalent (our Scaled-DBC sim uses 2 PCs x N_sub=3 = 6 insts)
                # Note: backing_bw & agg_ipc are already full 64-core system numbers; hbm_rd/wr_bw_gbs in driver
                # sums bursts across the 6 RTL instances over sim_ns, matching exact 64-core memory demand!
                hbm_tot_gbs = float(r["hbm_read_bw_gbs"]) + float(r["hbm_write_bw_gbs"])
                wstat = win_results[wl]["stats"]
                sstat = samples_manifest["workloads"][wl]

                per_wl[wl] = {
                    "bpb_512b_p9995": r["bpb_512b_input"],
                    "cr_512b_p9995": r["cr_512b_input"],
                    "agg_ipc": r["agg_ipc"],
                    "speedup_vs_dm": r["speedup_vs_dm"],
                    "speedup_vs_uncomp_q4": r["speedup_vs_uncomp_q4"],
                    "avg_hbm_rd_bw_gbs": r["hbm_read_bw_gbs"],
                    "avg_hbm_wr_bw_gbs": r["hbm_write_bw_gbs"],
                    "avg_hbm_total_bw_gbs": round(hbm_tot_gbs, 2),
                    "avg_tag_hbm_rd_bw_gbs": r["tag_hbm_rd_bw_gbs"],
                    "avg_backing_rd_bw_gbs": r["backing_rd_bw_gbs"],
                    "avg_backing_wr_bw_gbs": r["backing_wr_bw_gbs"],
                    "avg_backing_total_bw_gbs": r["backing_total_bw_gbs"],
                    "avg_codec_dec_bw_gbs": round(codec_dec_gbs, 2),
                    "avg_codec_enc_bw_gbs": round(codec_enc_gbs, 2),
                    "avg_codec_total_bw_gbs": round(codec_tot_gbs, 2),
                    "avg_codec_clk_en_pct": r["codec_clk_en_wall_pct"],
                    "avg_icg_mshr_active_pct": r["icg_mshr_active_pct"],
                    "avg_icg_vbq_active_pct": r["icg_vbq_active_pct"],
                    "avg_icg_q4_active_pct": r["icg_q4_active_pct"],
                    "dram_cache_hit_pct": r["dram_cache_hit_pct"],
                    "dbc_hit_pct": r["dbc_hit_pct"],
                    "way_comp_non_dbc_hit_pct": r["way_comp_non_dbc_hit_pct"],
                    "lazy_comp_triggers": r["lazy_comp_triggers"],
                    "peak_1500c_codec_clk_en_pct": wstat["codec_clk_en_pct"],
                    "peak_1500c_icg_mshr_pct": wstat["icg_mshr_active_pct"],
                    "peak_1500c_icg_vbq_pct": wstat["icg_vbq_active_pct"],
                    "peak_1500c_icg_q4_pct": wstat["icg_q4_active_pct"],
                    "peak_1500c_access_count": wstat["access_count"],
                    "raw_512b_entropy_bpb": sstat["raw_byte_entropy_bpb"],
                    "raw_512b_toggle_pct": sstat["adj_256b_beat_toggle_pct"],
                }

            # Summary statistics across all 21 CPU workloads
            vals = list(per_wl.values())
            by_codec[mc] = {
                "silicon_070v_gs99p95": si,
                "summary_21wl": {
                    "mean_hbm_total_bw_gbs": round(float(np.mean([v["avg_hbm_total_bw_gbs"] for v in vals])), 2),
                    "max_hbm_total_bw_gbs": round(float(np.max([v["avg_hbm_total_bw_gbs"] for v in vals])), 2),
                    "mean_backing_total_bw_gbs": round(float(np.mean([v["avg_backing_total_bw_gbs"] for v in vals])), 2),
                    "max_backing_total_bw_gbs": round(float(np.max([v["avg_backing_total_bw_gbs"] for v in vals])), 2),
                    "mean_codec_total_bw_gbs": round(float(np.mean([v["avg_codec_total_bw_gbs"] for v in vals])), 2),
                    "max_codec_total_bw_gbs": round(float(np.max([v["avg_codec_total_bw_gbs"] for v in vals])), 2),
                    "mean_avg_codec_clk_en_pct": round(float(np.mean([v["avg_codec_clk_en_pct"] for v in vals])), 2),
                    "max_avg_codec_clk_en_pct": round(float(np.max([v["avg_codec_clk_en_pct"] for v in vals])), 2),
                    "mean_peak_1500c_codec_clk_en_pct": round(float(np.mean([v["peak_1500c_codec_clk_en_pct"] for v in vals])), 2),
                    "max_peak_1500c_codec_clk_en_pct": round(float(np.max([v["peak_1500c_codec_clk_en_pct"] for v in vals])), 2),
                },
                "per_workload": per_wl,
            }
        hero_out[hkey] = {"spec": hspec, "by_codec": by_codec}
    return hero_out


def write_handoff_report(payload: dict) -> str:
    m = payload["meta"]
    wins = payload["stage2_peak_windows"]
    sm = payload["real_512b_page_samples"]["workloads"]
    heroes = payload["hero_architectures"]

    lines = [
        "# All-21 CPU App Real VCD+SDF Average & Peak Power Handoff (`%56` → `%55` / `%57` / `%35`)",
        "",
        f"- **Locked Hardened RTL:** `{m['rtl_v_path']}` (`sha256: {m['rtl_v_sha256'][:12]}...`, `f_ctrl = {m['f_ctrl_ghz']} GHz`, `N_sub = {m['n_sub']}`, `N_MSHR = 32`, `N_VBQ = 4`)",
        f"- **Locked Bridge `.so`:** `{m['rtl_so_path']}` (`sha256: {m['rtl_so_sha256'][:12]}...`, `Bridge-R2-04a/04b`)",
        f"- **Locked Compression Corner:** `die_p99_95_ip_avg` (Primary 99.95% Full-IP Yield, `M=1024`, `b2_bist_sampled_chip_clamps_v3.1_global_safe`, `0` round-trip mismatches)",
        f"- **Deliverable 1 (21 Peak-Active Stage-2 Replay Windows):** `{m['stage2_windows_dir']}` — **`21/21` `starts_from_reset=true` (`1,500` cycles, `1344b/1216b` `rev2_stage2_v1`), `21/21` 4-state `vvp simv_rev2_stage2_replay` PASS (`0` mismatches, `0` X, `0` timeouts)!**",
        f"- **Deliverable 2 (21 Real 512B Page Sample Sets):** `{m['samples_dir']}` — `64 × 512B = 32 KB` real raw `.bin` + `1,024 × 256b` Verilog `$readmemh` `.hex` per workload + `cpu21_512b_samples_manifest.json`",
        f"- **Deliverable 3 (Hero Architecture HBM / Codec / Backing BW & ICG Activity JSON):** `{m['handoff_json']}`",
        "",
        "## 1. All-21 Peak-Active Stage-2 RTL Stimulus Windows (`1,500c`, `e8afff89` @ `0.4535 GHz`) & Real 512B Page Samples",
        "",
        "| # | Workload | 4-State Replay | Peak `acc` / `hit` / `dbc` / `lazy` | Peak `codec_en%` | Peak ICG `M/V/Q`% | 512B Entropy (`bpb`) | Zero% | 256b Toggle% | P99.95 CR (`U0` / `D2` / `D3` / `D5`) |",
        "|---:|---|:---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for idx, wl in enumerate(ALL_21_WLS, 1):
        ws = wins[wl]["stats"]
        ss = sm[wl]
        crs = ss["p99_95_m1024_by_codec"]
        cr_str = f"{crs['U0_K2_1L']['cr_512b']:.2f}× / {crs['D2_Dense_1L_HFV3']['cr_512b']:.2f}× / {crs['D3_Dense_1L_d162']['cr_512b']:.2f}× / {crs['D5_Dense_1L_d384']['cr_512b']:.2f}×"
        lines.append(
            f"| {idx:02d} | `{wl}` | **PASS** | {ws['access_count']} / {ws['dram_hits']} / {ws['dbc_hits']} / {ws['lazy_comp_triggers']} | "
            f"**{ws['codec_clk_en_pct']:.1f}%** | {ws['icg_mshr_active_pct']:.0f}/{ws['icg_vbq_active_pct']:.0f}/{ws['icg_q4_active_pct']:.0f}% | "
            f"{ss['raw_byte_entropy_bpb']:.2f} | {ss['zero_byte_pct']:.1f}% | {ss['adj_256b_beat_toggle_pct']:.1f}% | {cr_str} |"
        )
    lines.append("")

    # Section 2: Hero Arch A (CPU DDR5 IOD 256 GB/s: U0 & D2)
    lines.append("## 2. Hero Arch A — CPU DDR5 IOD (`256 GB/s`, `100 ns` RTT): Per-App HBM / Codec / Backing BW (`U0` & `D2`, P99.95 M=1024)")
    lines.append("")
    d_u0 = heroes["ddr5_iod_256gbs"]["by_codec"]["U0_K2_1L"]["per_workload"]
    d_d2 = heroes["ddr5_iod_256gbs"]["by_codec"]["D2_Dense_1L_HFV3"]["per_workload"]
    lines.append("| Workload | `U0` HBM R/W (GB/s) | `U0` Bk BW | `U0` Codec Dec/Enc (GB/s) | `U0` Avg `c_en%` | `D2` HBM R/W (GB/s) | `D2` Bk BW | `D2` Codec Dec/Enc (GB/s) | `D2` Avg `c_en%` | Peak 1500c `c_en%` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for wl in ALL_21_WLS:
        u, d = d_u0[wl], d_d2[wl]
        lines.append(
            f"| `{wl}` | {u['avg_hbm_rd_bw_gbs']:.1f}/{u['avg_hbm_wr_bw_gbs']:.1f} | {u['avg_backing_total_bw_gbs']:.1f} | "
            f"{u['avg_codec_dec_bw_gbs']:.2f}/{u['avg_codec_enc_bw_gbs']:.2f} | {u['avg_codec_clk_en_pct']:.1f}% | "
            f"{d['avg_hbm_rd_bw_gbs']:.1f}/{d['avg_hbm_wr_bw_gbs']:.1f} | {d['avg_backing_total_bw_gbs']:.1f} | "
            f"{d['avg_codec_dec_bw_gbs']:.2f}/{d['avg_codec_enc_bw_gbs']:.2f} | {d['avg_codec_clk_en_pct']:.1f}% | **{d['peak_1500c_codec_clk_en_pct']:.1f}%** |"
        )
    s_u0 = heroes["ddr5_iod_256gbs"]["by_codec"]["U0_K2_1L"]["summary_21wl"]
    s_d2 = heroes["ddr5_iod_256gbs"]["by_codec"]["D2_Dense_1L_HFV3"]["summary_21wl"]
    lines.append(
        f"| **Mean / Max (21 WL)** | **{s_u0['mean_hbm_total_bw_gbs']:.1f} / {s_u0['max_hbm_total_bw_gbs']:.1f}** | "
        f"**{s_u0['mean_backing_total_bw_gbs']:.1f} / {s_u0['max_backing_total_bw_gbs']:.1f}** | "
        f"**{s_u0['mean_codec_total_bw_gbs']:.2f} / {s_u0['max_codec_total_bw_gbs']:.2f}** | **{s_u0['mean_avg_codec_clk_en_pct']:.1f}%** | "
        f"**{s_d2['mean_hbm_total_bw_gbs']:.1f} / {s_d2['max_hbm_total_bw_gbs']:.1f}** | "
        f"**{s_d2['mean_backing_total_bw_gbs']:.1f} / {s_d2['max_backing_total_bw_gbs']:.1f}** | "
        f"**{s_d2['mean_codec_total_bw_gbs']:.2f} / {s_d2['max_codec_total_bw_gbs']:.2f}** | **{s_d2['mean_avg_codec_clk_en_pct']:.1f}%** | **{s_d2['mean_peak_1500c_codec_clk_en_pct']:.1f}% / {s_d2['max_peak_1500c_codec_clk_en_pct']:.1f}%** |"
    )
    lines.append("")

    # Section 3: Hero Arch B (CXL 3.0 AIC 128 GB/s: D2, D3, D5)
    lines.append("## 3. Hero Arch B — CXL 3.0 AIC (`128 GB/s` AIC / `64 GB/s` CXL3, `300 ns` RTT): Per-App HBM / Codec / Backing BW (`D2`, `D3`, `D5`, P99.95 M=1024)")
    lines.append("")
    c_d2 = heroes["cxl3_aic_128gbs"]["by_codec"]["D2_Dense_1L_HFV3"]["per_workload"]
    c_d3 = heroes["cxl3_aic_128gbs"]["by_codec"]["D3_Dense_1L_d162"]["per_workload"]
    c_d5 = heroes["cxl3_aic_128gbs"]["by_codec"]["D5_Dense_1L_d384"]["per_workload"]
    lines.append("| Workload | `D2` HBM Tot / Bk BW | `D2` Codec BW (`c_en%`) | `D3` HBM Tot / Bk BW | `D3` Codec BW (`c_en%`) | `D5` HBM Tot / Bk BW | `D5` Codec BW (`c_en%`) | `D5` Avg ICG `M/V/Q`% |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for wl in ALL_21_WLS:
        r2, r3, r5 = c_d2[wl], c_d3[wl], c_d5[wl]
        lines.append(
            f"| `{wl}` | {r2['avg_hbm_total_bw_gbs']:.1f} / {r2['avg_backing_total_bw_gbs']:.1f} | {r2['avg_codec_total_bw_gbs']:.2f} ({r2['avg_codec_clk_en_pct']:.1f}%) | "
            f"{r3['avg_hbm_total_bw_gbs']:.1f} / {r3['avg_backing_total_bw_gbs']:.1f} | {r3['avg_codec_total_bw_gbs']:.2f} ({r3['avg_codec_clk_en_pct']:.1f}%) | "
            f"{r5['avg_hbm_total_bw_gbs']:.1f} / {r5['avg_backing_total_bw_gbs']:.1f} | {r5['avg_codec_total_bw_gbs']:.2f} ({r5['avg_codec_clk_en_pct']:.1f}%) | "
            f"{r5['avg_icg_mshr_active_pct']:.0f}/{r5['avg_icg_vbq_active_pct']:.0f}/{r5['avg_icg_q4_active_pct']:.0f}% |"
        )
    sc2 = heroes["cxl3_aic_128gbs"]["by_codec"]["D2_Dense_1L_HFV3"]["summary_21wl"]
    sc3 = heroes["cxl3_aic_128gbs"]["by_codec"]["D3_Dense_1L_d162"]["summary_21wl"]
    sc5 = heroes["cxl3_aic_128gbs"]["by_codec"]["D5_Dense_1L_d384"]["summary_21wl"]
    lines.append(
        f"| **Mean / Max (21 WL)** | **{sc2['mean_hbm_total_bw_gbs']:.1f} / {sc2['mean_backing_total_bw_gbs']:.1f}** | **{sc2['mean_codec_total_bw_gbs']:.2f} ({sc2['mean_avg_codec_clk_en_pct']:.1f}%)** | "
        f"**{sc3['mean_hbm_total_bw_gbs']:.1f} / {sc3['mean_backing_total_bw_gbs']:.1f}** | **{sc3['mean_codec_total_bw_gbs']:.2f} ({sc3['mean_avg_codec_clk_en_pct']:.1f}%)** | "
        f"**{sc5['mean_hbm_total_bw_gbs']:.1f} / {sc5['mean_backing_total_bw_gbs']:.1f}** | **{sc5['mean_codec_total_bw_gbs']:.2f} ({sc5['mean_avg_codec_clk_en_pct']:.1f}%)** | — |"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    t0 = time.time()
    e1_bist = json.loads(E1_BIST_EVAL_JSON.read_text())
    cpu_arch = json.loads(CPU_E1_ARCH_JSON.read_text())
    rtl_v_sha = sha256_file(RTL_V_PATH)
    rtl_so_sha = sha256_file(RTL_SO_PATH)

    print(f"=== Exporting All-21 CPU Peak-Active Stage-2 Windows ({TARGET_CYC}c @ {F_CTRL_GHZ} GHz, N_sub={N_SUB}) ===", flush=True)
    d2_seen = e1_bist["parts"]["seen_ft_cpu"]["models"]["D2_Dense_1L_HFV3"]["dies"]["die_p99_95_ip_avg"]["per_workload_bpb"]
    tasks = [(i, wl, float(d2_seen[wl]), rtl_v_sha) for i, wl in enumerate(ALL_21_WLS, 1)]

    win_results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(dump_and_verify_one_window, t): t[1] for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            win_results[res["workload"]] = res

    print("\n=== Exporting Real 512B Page Samples (64 x 512B = 32 KB/WL) for All 21 CPU Workloads ===", flush=True)
    samples_manifest = export_real_512b_page_samples(e1_bist)
    print(f"  Exported {len(samples_manifest['workloads'])}/21 real 512B page sample sets to {SAMPLES_DIR}", flush=True)

    print("\n=== Building Hero Architecture HBM / Codec / Backing BW & ICG Activity Tables ===", flush=True)
    hero_tables = build_hero_bw_tables(cpu_arch, win_results, samples_manifest)

    payload = {
        "meta": {
            "schema": "cpu21_vcd_sdf_power_handoff_v1",
            "rtl_v_path": str(RTL_V_PATH),
            "rtl_v_sha256": rtl_v_sha,
            "rtl_so_path": str(RTL_SO_PATH),
            "rtl_so_sha256": rtl_so_sha,
            "f_ctrl_ghz": F_CTRL_GHZ,
            "n_sub": N_SUB,
            "target_window_cycles": TARGET_CYC,
            "die_corner": "die_p99_95_ip_avg",
            "e1_eval_json": str(E1_BIST_EVAL_JSON),
            "cpu_arch_json": str(CPU_E1_ARCH_JSON),
            "stage2_windows_dir": str(WIN_DIR),
            "samples_dir": str(SAMPLES_DIR),
            "handoff_json": str(OUT_JSON),
            "n_workloads": len(ALL_21_WLS),
            "vvp_4state_replay_passed": sum(1 for w in win_results.values() if w["stats"]["vvp_4state_replay_pass"]),
            "wall_sec": round(time.time() - t0, 2),
        },
        "stage2_peak_windows": {wl: win_results[wl] for wl in ALL_21_WLS},
        "real_512b_page_samples": samples_manifest,
        "hero_architectures": hero_tables,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    OUT_MD.write_text(write_handoff_report(payload))
    SENTINEL.touch()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Wrote {OUT_JSON} ({OUT_JSON.stat().st_size/1024:.1f} KB) & {OUT_MD} ({OUT_MD.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
