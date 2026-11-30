#!/usr/bin/env python3
"""Exact 10-Dataset Lossless 4 KB Arithmetic Coding Verification for:
  1. Pure-Compression 8-Bit Decomposed Evolved NAND2 & TG-MUX2 circuits (from evo_maxcomp_rotating.c)
  2. DWN-Seeded ROBDD TG-MUX2 Evolved circuits (from evo_seeded_mux.c)
"""
import argparse
import ctypes
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from delta_ternary_bench import RESULTS_DIR, TEST_FILES, extract_lz_only
from run_nand_evo import binary_ac_encode_block

ROOT = Path("/home/matt/compression")
N_IN = 96
N_GATES = 1664  # evo_maxcomp_rotating.c: 4*384 + 128
K_OUT = 128


class RotBitCircuit(ctypes.Structure):
    _fields_ = [
        ("in0", ctypes.c_uint16 * N_GATES),
        ("in1", ctypes.c_uint16 * N_GATES),
        ("sel", ctypes.c_uint16 * N_GATES),
        ("mode", ctypes.c_uint8 * N_GATES),
        ("scale", ctypes.c_float),
        ("tr_bits", ctypes.c_double),
        ("val_bits", ctypes.c_double),
        ("active_cells", ctypes.c_int),
    ]


def eval_rot_bits_bin(bin_path: Path, test_cache: dict) -> dict:
    raw = bin_path.read_bytes()
    cell_type = int(np.frombuffer(raw[:4], dtype=np.int32)[0])
    sz = ctypes.sizeof(RotBitCircuit)
    circs = [RotBitCircuit.from_buffer_copy(raw[4 + k * sz : 4 + (k + 1) * sz]) for k in range(8)]

    # Pre-extract numpy arrays + active topological lists per bit k
    specs = []
    tot_active_cells = 0
    for k in range(8):
        c = circs[k]
        in0 = np.ctypeslib.as_array(c.in0).copy()
        in1 = np.ctypeslib.as_array(c.in1).copy()
        sel = np.ctypeslib.as_array(c.sel).copy()
        mode = np.ctypeslib.as_array(c.mode).copy()
        act = np.zeros(N_GATES, dtype=bool)
        act[N_GATES - K_OUT :] = True
        for i in range(N_GATES - 1, -1, -1):
            if not act[i]:
                continue
            m = mode[i]
            if m in (2, 3):
                continue
            if m in (0, 4) and in0[i] >= N_IN:
                act[in0[i] - N_IN] = True
            if m in (1, 4) and in1[i] >= N_IN:
                act[in1[i] - N_IN] = True
            if m == 4 and cell_type == 1 and sel[i] >= N_IN:
                act[sel[i] - N_IN] = True
        act_list = np.where(act)[0]
        n_cells = int(np.sum(mode[act_list] == 4))
        tot_active_cells += n_cells
        specs.append((in0, in1, sel, mode, act_list, float(c.scale), n_cells))

    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]
    ds_res = {}
    toggles_all = []

    for name, (arr, mp, ml) in test_cache.items():
        n_b = min(len(arr) // 4096, 16)
        raw_b = arr[: n_b * 4096].reshape(n_b, 4096)
        mp_b = mp[: n_b * 4096].reshape(n_b, 4096)
        ml_b = ml[: n_b * 4096].reshape(n_b, 4096)

        # Build (N_tot, 8, 96) uint8 features vectorized across all blocks!
        sh8 = np.arange(7, -1, -1, dtype=np.uint8)
        sh4 = np.arange(0, 4, dtype=np.uint8)
        cur_bits = ((raw_b[:, :, None] >> sh8) & 1).astype(np.uint8)
        mp_bits = ((mp_b[:, :, None] >> sh8) & 1).astype(np.uint8)
        ml_bits = ((np.minimum(ml_b, 15)[:, :, None] >> sh4) & 1).astype(np.uint8)
        prev = []
        for p in range(1, 9):
            pb = np.zeros_like(cur_bits)
            pb[:, p:] = cur_bits[:, :-p]
            prev.append(pb)

        probs_all = np.empty((n_b, 4096, 8), dtype=np.float32)
        flips_tot = 0.0
        M_tot = n_b * 4096

        for k in range(8):
            in0, in1, sel, mode, act_list, scale, _ = specs[k]
            val = np.zeros((M_tot, N_IN + N_GATES), dtype=np.uint8)
            val[:, 1] = 1
            val[:, 2 + k] = 1
            if k > 0:
                val[:, 10 : 10 + k] = cur_bits[:, :, :k].reshape(M_tot, k)
            for p in range(8):
                val[:, 18 + p * 8 : 26 + p * 8] = prev[p].reshape(M_tot, 8)
            val[:, 82:90] = mp_bits.reshape(M_tot, 8)
            val[:, 90] = mp_bits[:, :, k].reshape(M_tot)
            if k == 0:
                pref_ok = (ml_b > 0).astype(np.uint8).reshape(M_tot)
            else:
                eq = np.all(cur_bits[:, :, :k] == mp_bits[:, :, :k], axis=-1)
                pref_ok = ((ml_b > 0) & eq).astype(np.uint8).reshape(M_tot)
            val[:, 91] = pref_ok
            val[:, 92:96] = ml_bits.reshape(M_tot, 4)

            for gi in act_list:
                m = mode[gi]
                if m == 4:
                    if cell_type == 0:
                        nv = 1 ^ (val[:, in0[gi]] & val[:, in1[gi]])
                    else:
                        sv = val[:, sel[gi]]
                        nv = (sv & val[:, in0[gi]]) | ((1 ^ sv) & val[:, in1[gi]])
                    val[:, N_IN + gi] = nv
                    # Count consecutive-byte flips inside each 4 KB block
                    nv_2d = nv.reshape(n_b, 4096)
                    flips_tot += float(np.sum(nv_2d[:, 1:] ^ nv_2d[:, :-1]))
                elif m == 0:
                    val[:, N_IN + gi] = val[:, in0[gi]]
                elif m == 1:
                    val[:, N_IN + gi] = val[:, in1[gi]]
                elif m == 3:
                    val[:, N_IN + gi] = 1

            ob = N_IN + N_GATES - K_OUT
            pos = val[:, ob : ob + 64].sum(axis=1, dtype=np.int32)
            neg = val[:, ob + 64 : ob + 128].sum(axis=1, dtype=np.int32)
            logits = (pos - neg).astype(np.float64) * scale
            probs_all[:, :, k] = (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).reshape(n_b, 4096)

        tot_ac, tot_hdr, tot_sh = 0, 0, 0.0
        for bi in range(n_b):
            ac_b, sh_b = binary_ac_encode_block(raw_b[bi], probs_all[bi].reshape(-1))
            tot_ac += ac_b; tot_hdr += 4; tot_sh += sh_b
        eval_bytes = n_b * 4096
        tog_pb = flips_tot / eval_bytes
        toggles_all.append(tog_pb)
        ds_res[name] = {
            "ac_bpb": round((tot_ac + tot_hdr) * 8.0 / eval_bytes, 4),
            "shannon_bpb": round(tot_sh / eval_bytes, 4),
            "toggles_per_byte": round(tog_pb, 1),
        }

    mean_all = float(np.mean([v["ac_bpb"] for v in ds_res.values()]))
    mean_txt = float(np.mean([ds_res[k]["ac_bpb"] for k in text5]))
    mean_bin = float(np.mean([ds_res[k]["ac_bpb"] for k in bin5]))
    mean_tog = float(np.mean(toggles_all))
    e_core_7nm = mean_tog * 0.0008 + tot_active_cells * 0.00001
    return {
        "cell_type": "Pure-4T-NAND2" if cell_type == 0 else "Pure-4T-TGMUX2",
        "total_active_cells": tot_active_cells,
        "total_transistors": tot_active_cells * 4,
        "area_core_7nm_mm2": round(tot_active_cells * 0.045 / 1e6, 5),
        "area_total_with_lz_ac_7nm_mm2": round(tot_active_cells * 0.045 / 1e6 + 0.0025, 5),
        "mean_toggles_per_byte": round(mean_tog, 1),
        "core_dyn_pj_7nm": round(e_core_7nm, 3),
        "total_dyn_with_lz_ac_pj_7nm": round(e_core_7nm + 2.0, 3),
        "mean_ac_bpb_all10": round(mean_all, 4),
        "mean_ac_bpb_text5": round(mean_txt, 4),
        "mean_ac_bpb_bin5": round(mean_bin, 4),
        "datasets": ds_res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull_wsl", nargs="+", required=True, help="Pairs of remote_bin:label")
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    test_cache = {}
    for name, path in TEST_FILES.items():
        d = np.array(np.frombuffer(Path(path).read_bytes()[:65536], dtype=np.uint8), copy=True)
        d = np.ascontiguousarray(d[: (len(d) // 4096) * 4096])
        mp, ml = extract_lz_only(d, block_size=4096)
        test_cache[name] = (d, mp, ml)

    out = {}
    for spec in args.pull_wsl:
        rpath, label = spec.split(":", 1)
        lpath = RESULTS_DIR / f"{label}_bits.bin"
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "RemoteCommand=none", "-o", "RequestTTY=no",
             "windows-wsl", f"wsl -d Ubuntu-24.04 --cd ~ -- cat {rpath}"],
            capture_output=True, check=True,
        )
        lpath.write_bytes(r.stdout)
        res = eval_rot_bits_bin(lpath, test_cache)
        out[label] = res
        print(
            f"==> [{label}] 10-DS LOSSLESS 4KB AC | {res['cell_type']} cells={res['total_active_cells']:,} ({res['total_transistors']:,}T) | "
            f"all10={res['mean_ac_bpb_all10']:.3f} (text5={res['mean_ac_bpb_text5']:.3f}, bin5={res['mean_ac_bpb_bin5']:.3f}) bpb | "
            f"toggles={res['mean_toggles_per_byte']:.0f}/B | E_core={res['core_dyn_pj_7nm']:.2f} pJ/B (tot={res['total_dyn_with_lz_ac_pj_7nm']:.2f} pJ/B)",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"Saved exact 10-dataset verification -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
