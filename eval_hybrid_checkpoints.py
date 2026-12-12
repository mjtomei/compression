#!/usr/bin/env python3
"""Bit-Exact Per-Line Hybrid Classical (BDI 1-cyc + BPC 6-cyc) + Parallel Neural Evaluator!
Evaluates saved checkpoints across ALL 35 benchmark files (Silesia-12, Modern-7, Orig-10, MemTrace-6)
at 64 B, 128 B, and 256 B with 100% lossless round-trip verification on EVERY line!

Reports per checkpoint:
  - Pure Neural (1-bit bypass) across Huff16-Top16, tANS-2L, tANS-4L, tANS-8L, tANS-1L
  - Hybrid BDI + Neural (2-bit mode header: 00=Raw, 01=BDI 1-cyc, 10=Neural)
  - Hybrid BDI + BPC + Neural (2-bit mode header: 00=Raw, 01=BDI 1-cyc, 10=BPC 6-cyc, 11=Neural)
  - Exact mode usage fractions (% BDI, % BPC, % Neural, % Raw) for workload-averaged latency & energy!
"""
import ctypes
import json
import time
from pathlib import Path

import numpy as np
import torch

from train_cache_neural import (
    CORPUS_PATH,
    EVAL_NPZ,
    RESULTS_DIR,
    ParallelCacheNet,
    fit_16_huff_tables,
    get_ent_lib,
    infer_probs_batch,
)
from train_cache_phase2_and_nano import WireGatherNanoCacheNet

WORK_DIR = Path.home() / "compression"


def get_classical_lib():
    lib = ctypes.CDLL(str(WORK_DIR / "libcache_classical.so"))
    lib.bdi_bench_line.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.bdi_bench_line.restype = ctypes.c_int
    lib.bpc_bench_line.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.bpc_bench_line.restype = ctypes.c_int
    return lib


def perline_entropy_bits(
    lines: np.ndarray,
    probs: np.ndarray,
    top16: np.ndarray,
    mids: np.ndarray,
    huff_t16_tbl: np.ndarray,
    ent_lib,
    coder: str,
    latent_bits: int = 0,
) -> np.ndarray:
    """Return exact bit-verified compressed bits per line (INCLUDING 1-bit bypass + latent_bits if any)."""
    N, L = lines.shape
    out = np.empty(N, dtype=np.int32)
    s8 = ctypes.c_int64(0)
    raw_bits = L * 8 + 1
    probs_c = np.ascontiguousarray(probs, dtype=np.float32)
    for i in range(N):
        y_i = np.ascontiguousarray(lines[i : i + 1])
        if coder == "huff16_top16":
            t_i = np.ascontiguousarray(top16[i : i + 1])
            m_i = np.ascontiguousarray(mids[i : i + 1])
            b = ent_lib.huff16_topk_bench_batch(y_i.ctypes.data, t_i.ctypes.data, m_i.ctypes.data, huff_t16_tbl.ctypes.data, 16, 1, L, 16, ctypes.byref(s8))
        elif coder == "tans_1L":
            p_i = np.ascontiguousarray(probs_c[i : i + 1])
            b = ent_lib.tans_klane_bench_batch(y_i.ctypes.data, p_i.ctypes.data, 1, L, 1, 11, ctypes.byref(s8))
        elif coder == "tans_2L":
            p_i = np.ascontiguousarray(probs_c[i : i + 1])
            b = ent_lib.tans_klane_bench_batch(y_i.ctypes.data, p_i.ctypes.data, 1, L, 2, 9, ctypes.byref(s8))
        elif coder == "tans_4L":
            p_i = np.ascontiguousarray(probs_c[i : i + 1])
            b = ent_lib.tans_klane_bench_batch(y_i.ctypes.data, p_i.ctypes.data, 1, L, 4, 10, ctypes.byref(s8))
        elif coder == "tans_8L":
            p_i = np.ascontiguousarray(probs_c[i : i + 1])
            b = ent_lib.tans_klane_bench_batch(y_i.ctypes.data, p_i.ctypes.data, 1, L, 8, 9, ctypes.byref(s8))
        else:
            raise ValueError(coder)
        if b < 0:
            raise RuntimeError(f"Per-line verify failed for {coder} at line {i}!")
        if latent_bits > 0 and b < raw_bits:
            b = min(b + latent_bits, raw_bits)
        out[i] = int(b)
    return out


def eval_checkpoint_hybrid(ckpt_path: Path, corpus_u8: np.ndarray, eval_data: dict, device: torch.device, cl_lib, ent_lib):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arm = sd["arm"]
    p_first = sd["p_first"]
    p_delta = sd["p_delta"]
    L = arm.get("L", 64)
    is_nano = ("d_nb" in arm)

    if is_nano:
        model = WireGatherNanoCacheNet(
            schedule_name=arm["schedule"], L=L, d_nb=arm["d_nb"], d_ff=arm["d_ff"],
            act_bits=4, nibble_head=arm["nibble_head"],
        ).to(device)
    else:
        model = ParallelCacheNet(
            schedule_name=arm["schedule"], L=L, d_model=arm["d_model"], d_ff=arm["d_ff"],
            n_blocks=arm["n_blocks"], n_groups=arm.get("n_groups", 4), act_bits=4,
            ultra_shallow=arm.get("ultra_shallow", False), latent_bits=arm.get("latent_bits", 0),
            use_copy_shortcut=arm.get("use_copy_shortcut", True), use_lz_copy=arm.get("use_lz_copy", False),
        ).to(device)
    model.load_state_dict(sd["model"], strict=True)
    model.eval()
    pinfo = model.count_params()

    # Calibrate 16 pre-baked canonical Huffman Top-16 tables on 4096 training corpus lines
    rng = np.random.default_rng(999)
    cal_starts = rng.integers(0, len(corpus_u8) - L, size=4096)
    cal_lines = np.stack([corpus_u8[s : s + L] for s in cal_starts], axis=0)
    cal_probs, _ = infer_probs_batch(model, cal_lines, p_first, p_delta, device, measure_sparsity=False)
    flat_p = cal_probs.reshape(-1, 256)[::3]
    flat_y = cal_lines.reshape(-1)[::3]
    huff_t16_tbl, huff_edges = fit_16_huff_tables(flat_p, flat_y, top_k=16)

    coders = ["huff16_top16", "tans_4L", "tans_8L", "tans_1L"] if L >= 128 else ["huff16_top16", "tans_2L", "tans_4L", "tans_1L"]
    res_pure = {c: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for c in coders}
    res_hyb_bdi = {c: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for c in coders}
    res_hyb_all = {c: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for c in coders}
    res_pure_q24 = {c: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for c in coders}
    res_hyb_q24 = {c: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for c in coders}
    res_pure_4x = {c: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for c in coders}
    res_pure_2x = {c: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for c in coders}
    res_hyb_4x = {c: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for c in coders}
    res_hyb_2x = {c: {"silesia12": {}, "modern7": {}, "orig10": {}, "memtrace6": {}} for c in coders}
    mode_counts = {c: np.zeros(4, dtype=np.int64) for c in coders}  # 0=raw, 1=bdi, 2=bpc, 3=neural
    sps_all = []

    lat_bits = arm.get("latent_bits", 0)
    raw_2b = L * 8 + 2

    def _q24_stats(bits_arr):
        slots = np.where(bits_arr <= 2 * L, 0.25, np.where(bits_arr <= 4 * L, 0.50, 1.00))
        return (
            round(float(1.0 / slots.mean()), 4),
            round(float((bits_arr <= 2 * L).mean() * 100.0), 2),
            round(float(((bits_arr > 2 * L) & (bits_arr <= 4 * L)).mean() * 100.0), 2),
        )

    for key, arr in eval_data.items():
        sname, fname = key.split("__", 1)
        nlines = len(arr) // L
        lines = np.ascontiguousarray(arr[: nlines * L].reshape(nlines, L), dtype=np.uint8)
        probs, sps = infer_probs_batch(model, lines, p_first, p_delta, device, measure_sparsity=True)
        sps_all.extend(sps)

        top16 = np.ascontiguousarray(np.argsort(-probs, axis=-1)[..., :16].astype(np.uint8))
        mids = np.ascontiguousarray(np.searchsorted(huff_edges, probs.max(axis=-1)).astype(np.uint8))

        # Exact per-line classical BDI & BPC bits (+2 mode header bits; note BPC has 1 internal bypass bit, BDI has 4b mode)
        bdi_bits = np.empty(nlines, dtype=np.int32)
        bpc_bits = np.empty(nlines, dtype=np.int32)
        for i in range(nlines):
            ptr = lines[i : i + 1].ctypes.data
            bb = cl_lib.bdi_bench_line(ptr, L)
            bp = cl_lib.bpc_bench_line(ptr, L)
            if bb < 0 or bp < 0:
                raise RuntimeError("Classical verify fail")
            bdi_bits[i] = bb + 2
            bpc_bits[i] = bp + 1  # replace BPC's 1 bypass bit with 2-bit mode header (+1 net)

        denom = float(nlines * L)
        for c in coders:
            nb = perline_entropy_bits(lines, probs, top16, mids, huff_t16_tbl, ent_lib, c, latent_bits=lat_bits)
            res_pure[c][sname][fname] = round(float(nb.sum()) / denom, 4)
            pq, p4, p2 = _q24_stats(nb)
            res_pure_q24[c][sname][fname] = pq
            res_pure_4x[c][sname][fname] = p4
            res_pure_2x[c][sname][fname] = p2

            # Hybrid BDI + Neural (2-bit mode header: replace 1 bypass bit with 2-bit mode -> +1 bit on neural)
            n_2b = nb + 1
            h_bdi = np.minimum(raw_2b, np.minimum(bdi_bits, n_2b))
            res_hyb_bdi[c][sname][fname] = round(float(h_bdi.sum()) / denom, 4)

            # Hybrid BDI + BPC + Neural (2-bit mode header)
            stacked = np.stack([np.full(nlines, raw_2b, dtype=np.int32), bdi_bits, bpc_bits, n_2b], axis=1)
            win_mode = np.argmin(stacked, axis=1)
            win_bits = stacked[np.arange(nlines), win_mode]
            res_hyb_all[c][sname][fname] = round(float(win_bits.sum()) / denom, 4)
            hq, h4, h2 = _q24_stats(win_bits)
            res_hyb_q24[c][sname][fname] = hq
            res_hyb_4x[c][sname][fname] = h4
            res_hyb_2x[c][sname][fname] = h2
            if sname != "memtrace6":
                for m in range(4):
                    mode_counts[c][m] += int((win_mode == m).sum())

    def _agg(d):
        s12 = float(np.mean(list(d["silesia12"].values())))
        m7 = float(np.mean(list(d["modern7"].values())))
        o10 = float(np.mean(list(d["orig10"].values())))
        mt6 = float(np.mean(list(d["memtrace6"].values())))
        a29 = float(np.mean(list(d["silesia12"].values()) + list(d["modern7"].values()) + list(d["orig10"].values())))
        return {
            "silesia12": round(s12, 4), "modern7": round(m7, 4), "orig10": round(o10, 4),
            "avg29": round(a29, 4), "avg29_ratio": round(8.0 / a29, 3),
            "memtrace6": round(mt6, 4), "memtrace6_ratio": round(8.0 / mt6, 3),
        }

    def _agg_cap(d):
        s12 = float(np.mean(list(d["silesia12"].values())))
        m7 = float(np.mean(list(d["modern7"].values())))
        o10 = float(np.mean(list(d["orig10"].values())))
        mt6 = float(np.mean(list(d["memtrace6"].values())))
        a29 = float(np.mean(list(d["silesia12"].values()) + list(d["modern7"].values()) + list(d["orig10"].values())))
        return {"silesia12": round(s12, 3), "modern7": round(m7, 3), "orig10": round(o10, 3), "avg29": round(a29, 3), "memtrace6": round(mt6, 3)}

    out = {
        "name": arm["name"],
        "L": L,
        "arm": arm,
        "params": pinfo,
        "a4_zero_sparsity_pct": round(float(np.mean(sps_all)) if sps_all else 0.0, 2),
        "pure": {c: _agg(res_pure[c]) for c in coders},
        "pure_q24_cap": {c: _agg_cap(res_pure_q24[c]) for c in coders},
        "pure_4x_pct": {c: _agg_cap(res_pure_4x[c]) for c in coders},
        "pure_2x_pct": {c: _agg_cap(res_pure_2x[c]) for c in coders},
        "hybrid_bdi": {c: _agg(res_hyb_bdi[c]) for c in coders},
        "hybrid_bdi_bpc": {c: _agg(res_hyb_all[c]) for c in coders},
        "hybrid_q24_cap": {c: _agg_cap(res_hyb_q24[c]) for c in coders},
        "hybrid_4x_pct": {c: _agg_cap(res_hyb_4x[c]) for c in coders},
        "hybrid_2x_pct": {c: _agg_cap(res_hyb_2x[c]) for c in coders},
        "hybrid_mode_pct": {
            c: {
                "raw": round(100.0 * mode_counts[c][0] / max(1, mode_counts[c].sum()), 1),
                "bdi": round(100.0 * mode_counts[c][1] / max(1, mode_counts[c].sum()), 1),
                "bpc": round(100.0 * mode_counts[c][2] / max(1, mode_counts[c].sum()), 1),
                "neural": round(100.0 * mode_counts[c][3] / max(1, mode_counts[c].sum()), 1),
            }
            for c in coders
        },
    }
    return out


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus_u8 = np.fromfile(CORPUS_PATH, dtype=np.uint8)
    eval_npz = np.load(EVAL_NPZ)
    eval_data = {k: eval_npz[k] for k in eval_npz.files}
    cl_lib = get_classical_lib()
    ent_lib = get_ent_lib()

    ckpts = sorted(RESULTS_DIR.glob("cache_net_*.pt"))
    print(f"Found {len(ckpts)} saved checkpoints for exact per-line Hybrid + Huff16-Top16 verification...", flush=True)
    out = {}
    for cp in ckpts:
        t1 = time.perf_counter()
        r = eval_checkpoint_hybrid(cp, corpus_u8, eval_data, device, cl_lib, ent_lib)
        out[r["name"]] = r
        c0 = "huff16_top16"
        p_a = r["pure"][c0]["avg29"]
        hb_a = r["hybrid_bdi_bpc"][c0]["avg29"]
        hb_m = r["hybrid_bdi_bpc"][c0]["memtrace6"]
        t1_h = r["hybrid_bdi_bpc"]["tans_1L"]["avg29"]
        mc = r["hybrid_mode_pct"][c0]
        print(
            f"  [{r['name']:27s}] L={r['L']:3d} | Pure-H16={p_a:.3f} -> Hyb-H16={hb_a:.3f} ({8/hb_a:.2f}x) [MemT6={hb_m:.3f} ({8/hb_m:.2f}x)] | "
            f"Hyb-tANS1L={t1_h:.3f} ({8/t1_h:.2f}x) | Modes(BDI/BPC/Neu/Raw)={mc['bdi']:.0f}/{mc['bpc']:.0f}/{mc['neural']:.0f}/{mc['raw']:.0f}% [{time.perf_counter()-t1:.1f}s]",
            flush=True,
        )
    out_p = RESULTS_DIR / "cache_hybrid_verified_results.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nALL CHECKPOINTS 100% BIT-EXACT VERIFIED -> {out_p} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
