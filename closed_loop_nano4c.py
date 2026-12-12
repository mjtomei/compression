#!/usr/bin/env python3
"""Closed-Loop Simulator-in-the-Loop Training & Profiling for Nano4C Variants!

Hardware shell: HyComp-CPack-Neural = 2-bit selector over {Raw, C-Pack, min(EBPC, FP-XOR), Nano4C}
Feedback filter: ONLY ev_type == 2 (trigger_of_reref):
  - Exact 64 B lines that CAUSED evictions of victims later re-referenced
  - AND were MISSED by C-Pack, EBPC, FP-XOR, and current Nano4C (cur_bits > target_bits)!

100% Leak-Free Temporal Split (Apples-to-Apples vs SC^2 / HyComp-ISCA15 / HyComp-CPack-SC2):
  - Profiling prefix: recs[0 .. 400,000)  (SC^2 also trains on recs[0 .. 400,000)!)
  - Evaluation ROI:   recs[400,000 .. 1,200,000) (strictly disjoint 800K accesses!)

Runs TWO closed-loop tracks keeping ONLY Nano4C variants (Nano4C-2P 59K 5c 0.85nJ & Nano4C-8P 76K 24c 1.32nJ):
  Track 1 (Universal, 0 per-workload profiling): 4 rounds on 11 train workloads -> eval on 11 unseen heldout + 21 non-crypto
  Track 2 (Per-Workload Profiled):               3 rounds per workload on 0..400K triggers -> eval on disjoint 400K..1.2M ROI!
"""
import concurrent.futures
import copy
import ctypes
import json
import math
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from arch_sim.export_feedback_and_datasets import FB_DTYPE, HELDOUT_WORKLOADS, REC_DTYPE, load_fbbin
from cache_silicon_model import compute_silicon_metrics
from train_cache_neural import (
    CORPUS_PATH,
    RESULTS_DIR,
    fit_16_huff_tables,
    get_ent_lib,
    infer_probs_batch,
)
from train_cache_phase2_and_nano import WireGatherNanoCacheNet


def load_trace_lines(trace_path: Path, L: int = 64) -> tuple[np.ndarray, np.ndarray]:
    with open(trace_path, "rb") as f:
        hdr = f.read(64)
        assert hdr[:4] == b"LLTC", f"Bad trace header: {trace_path}"
        recs = np.fromfile(f, dtype=REC_DTYPE)
    N = len(recs)
    if L == 64:
        sub = ((recs["line_addr"] >> 6) & 3).astype(np.intp)
        lines = np.empty((N, 64), dtype=np.uint8)
        for s in range(4):
            ms = (sub == s)
            if np.any(ms):
                lines[ms] = recs["data"][ms, s * 64 : (s + 1) * 64]
        return lines, recs["line_addr"]
    raise ValueError(L)


def hash_lines_64(lines: np.ndarray) -> np.ndarray:
    N, _ = lines.shape
    u64 = np.ascontiguousarray(lines).view(np.uint64)
    h = np.full(N, np.uint64(14695981039346656037), dtype=np.uint64)
    prime = np.uint64(1099511628211)
    with np.errstate(over="ignore"):
        for c in range(u64.shape[1]):
            h ^= u64[:, c]
            h *= prime
    return h

TRACES_DIR = Path("/home/matt/arch_sim/traces")
SIM_BIN = Path("/home/matt/arch_sim/build/arch_llc_sim")
WORK_DIR = Path("/home/matt/arch_sim/closed_loop")
WORK_DIR.mkdir(parents=True, exist_ok=True)

PROF_END = 400_000
PROF_WARMUP = 20_000
EVAL_WARMUP = 400_000
MAX_EXACT_UNIQUE = 32768

MEM_HEAVY_WORKLOADS = {
    "gapbs_bfs", "gapbs_cc", "gapbs_pr", "graphics_bvh_raytrace", "json_kv_parse",
    "llm_fp32_infer", "llm_q4km_llamacpp", "npb_cg", "rpc_protobuf_lpm",
    "runtime_py_gc_heap", "sqlite_olap", "video_x264_yuv",
}


class TraceCache:
    """Caches deduplicated 64B lines & cold-quantile mapping per trace for blazing-fast GPU sidecar gen."""
    def __init__(self, trace_path: Path, L: int = 64):
        self.trace_path = trace_path
        self.wl = trace_path.stem
        self.L = L
        lines, _ = load_trace_lines(trace_path, L)
        self.N = len(lines)
        # Keep stratified profiling-window replay pool strictly from [0 : PROF_END)
        prof_lines = lines[:PROF_END]
        step_p = max(1, len(prof_lines) // 16384)
        self.prof_replay = np.ascontiguousarray(prof_lines[::step_p][:16384], dtype=np.uint8)

        hashes = hash_lines_64(lines)
        uniq_h, first_idx, inv_idx, counts = np.unique(hashes, return_index=True, return_inverse=True, return_counts=True)
        self.U = len(uniq_h)
        self.inv_idx = inv_idx.astype(np.int32)
        if self.U <= MAX_EXACT_UNIQUE:
            self.full_exact = True
            self.eval_lines = np.ascontiguousarray(lines[first_idx], dtype=np.uint8)
            self.eval_uids = None
            self.hot_k = self.U
        else:
            self.full_exact = False
            hot_k = MAX_EXACT_UNIQUE // 2
            order_freq = np.argsort(-counts)
            hot_uids = order_freq[:hot_k]
            rem_uids = order_freq[hot_k:]
            rem_k = MAX_EXACT_UNIQUE - hot_k
            step = max(1, len(rem_uids) // rem_k)
            cold_sample_uids = rem_uids[::step][:rem_k]
            self.eval_uids = np.concatenate([hot_uids, cold_sample_uids]).astype(np.int32)
            self.eval_lines = np.ascontiguousarray(lines[first_idx[self.eval_uids]], dtype=np.uint8)
            self.hot_k = hot_k

            cs_lines = lines[first_idx[cold_sample_uids]]
            cs_z = (cs_lines == 0).sum(axis=1)
            cs_diff = np.abs(cs_lines[:, 1:].astype(np.int16) - cs_lines[:, :-1].astype(np.int16)).mean(axis=1)
            cs_key = cs_z.astype(np.float32) * 1000.0 - cs_diff
            self.cs_ord = np.argsort(cs_key)
            cs_key_s = cs_key[self.cs_ord]

            mask = np.ones(self.U, dtype=bool)
            mask[self.eval_uids] = False
            self.miss_uids = np.nonzero(mask)[0].astype(np.int32)
            m_lines = lines[first_idx[self.miss_uids]]
            m_z = (m_lines == 0).sum(axis=1)
            m_diff = np.abs(m_lines[:, 1:].astype(np.int16) - m_lines[:, :-1].astype(np.int16)).mean(axis=1)
            m_key = m_z.astype(np.float32) * 1000.0 - m_diff
            self.miss_pos = np.clip(np.searchsorted(cs_key_s, m_key), 0, len(cs_key_s) - 1).astype(np.int32)


def load_nano_ckpt(ckpt_path: Path, device: torch.device):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arm = copy.deepcopy(sd["arm"])
    p_first = sd["p_first"].copy()
    p_delta = sd["p_delta"].copy()
    model = WireGatherNanoCacheNet(
        schedule_name=arm["schedule"], L=arm.get("L", 64),
        d_nb=arm["d_nb"], d_ff=arm["d_ff"], act_bits=4, nibble_head=arm["nibble_head"],
    ).to(device)
    model.load_state_dict(sd["model"], strict=True)
    model.eval()
    return model, arm, p_first, p_delta


def fit_pass0_priors(lines_u8: np.ndarray, g0: list[int], p_first_base: np.ndarray, p_delta_base: np.ndarray, alpha: float = 0.85):
    """Estimate tiny 512-byte Pass-0 Kogge-Stone delta prior directly from model.groups[0] on profiling lines."""
    if len(lines_u8) < 64:
        return p_first_base.copy(), p_delta_base.copy()
    c0 = np.bincount(lines_u8[:, g0[0]], minlength=256).astype(np.float64) + 0.5
    pf = c0 / c0.sum()
    if len(g0) > 1:
        a = lines_u8[:, g0].astype(np.int32)
        d = ((a[:, 1:] - a[:, :-1]) & 255).reshape(-1)
        cd = np.bincount(d, minlength=256).astype(np.float64) + 0.5
        pd = cd / cd.sum()
    else:
        pd = p_delta_base.astype(np.float64)
    pf_mix = (alpha * pf + (1.0 - alpha) * p_first_base).astype(np.float32)
    pd_mix = (alpha * pd + (1.0 - alpha) * p_delta_base).astype(np.float32)
    pf_mix /= pf_mix.sum()
    pd_mix /= pd_mix.sum()
    return pf_mix, pd_mix


def calibrate_huff16(model, p_first, p_delta, cal_lines: np.ndarray, device: torch.device):
    model.eval()
    with torch.no_grad():
        cal_p, sps = infer_probs_batch(model, cal_lines, p_first, p_delta, device, measure_sparsity=True)
    a4_sp = float(np.mean(sps)) if sps else 85.0
    huff_tbl, huff_edges = fit_16_huff_tables(cal_p.reshape(-1, 256)[::2], cal_lines.reshape(-1)[::2], top_k=16)
    return huff_tbl, huff_edges, a4_sp


def write_sidecar_gpu(
    tc: TraceCache, out_path: Path, model, arm, p_first, p_delta,
    huff_tbl, huff_edges, a4_sp, ent_lib, device: torch.device,
    model_label: str, coder: str = "huff16_top16",
):
    model.eval()
    lines = tc.eval_lines
    M, L = lines.shape
    with torch.no_grad():
        probs, _ = infer_probs_batch(model, lines, p_first, p_delta, device, measure_sparsity=False)
    probs_c = np.ascontiguousarray(probs, dtype=np.float32)

    s8 = ctypes.c_int64(0)
    ebits = np.empty(M, dtype=np.uint16)
    if coder == "huff16_top16":
        # Fast GPU top-16 extraction!
        top16_list, mids_list = [], []
        ed_t = torch.from_numpy(huff_edges).to(device)
        for s in range(0, M, 4096):
            pt = torch.from_numpy(probs_c[s : s + 4096]).to(device)
            vals, idx = torch.topk(pt, 16, dim=-1)
            top16_list.append(idx.to(torch.uint8).cpu().numpy())
            mids_list.append(torch.searchsorted(ed_t, vals[..., 0].contiguous()).to(torch.uint8).cpu().numpy())
        top16 = np.ascontiguousarray(np.concatenate(top16_list, axis=0))
        mids = np.ascontiguousarray(np.concatenate(mids_list, axis=0))
        for i in range(M):
            b = ent_lib.huff16_topk_bench_batch(
                lines[i : i + 1].ctypes.data, top16[i : i + 1].ctypes.data, mids[i : i + 1].ctypes.data,
                huff_tbl.ctypes.data, 16, 1, L, 16, ctypes.byref(s8),
            )
            if b < 0:
                raise RuntimeError(f"Huff16 verify fail at {tc.wl}:{i}")
            ebits[i] = b
    elif coder == "tans_1L":
        for i in range(M):
            b = ent_lib.tans_klane_bench_batch(
                lines[i : i + 1].ctypes.data, probs_c[i : i + 1].ctypes.data, 1, L, 1, 11, ctypes.byref(s8),
            )
            if b < 0:
                raise RuntimeError(f"tANS-1L verify fail at {tc.wl}:{i}")
            ebits[i] = b
    else:
        raise ValueError(coder)

    if tc.full_exact:
        rec_bits = ebits[tc.inv_idx]
    else:
        u_bits = np.empty(tc.U, dtype=np.uint16)
        u_bits[tc.eval_uids] = ebits
        cold_bits_s = ebits[tc.hot_k:][tc.cs_ord]
        u_bits[tc.miss_uids] = cold_bits_s[tc.miss_pos]
        rec_bits = u_bits[tc.inv_idx]

    pinfo = model.count_params()
    p_lanes = 48 if "2P" in arm["schedule"] else (16 if "4P" in arm["schedule"] else 8)
    si = compute_silicon_metrics(arm, pinfo, a4_sp, entropy_coder=coder, p_lanes=p_lanes, hybrid_bdi_bpc=True)
    dec_cyc = float(si["cycles_2ghz_3nm"])
    e_d2 = float(si["energy_d2_3nm_nj"])
    e_b2 = float(si["energy_b2_3nm_nj"])
    a7 = float(si["area_7nm_mm2"])
    a3 = float(si["area_3nm_mm2"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    name_b = model_label.encode("ascii")[:63].ljust(64, b"\x00")
    hdr = struct.pack("<8s64sIIfffff4I", b"NSIDE001", name_b, L, tc.N, dec_cyc, e_d2, e_b2, a7, a3, 0, 0, 0, 0)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(rec_bits, dtype=np.uint16).tobytes())


def run_sim_one(wl: str, sidecars: list[Path], out_json: Path, llc_mbs: str = "4,8",
                warmup: int = EVAL_WARMUP, max_recs: int = 0,
                fb_prefix: Path | None = None, fb_codec: str = "", fb_llc_mb: int = 8,
                threads: int = 5):
    cmd = [
        str(SIM_BIN),
        "--trace", str(TRACES_DIR / f"{wl}.llctrc"),
        "--out", str(out_json),
        "--name", wl,
        "--L", "64",
        "--llc_mb", llc_mbs,
        "--warmup", str(warmup),
        "--fast_eval",
    ]
    if max_recs > 0:
        cmd += ["--max_recs", str(max_recs)]
    for sc in sidecars:
        cmd += ["--sidecar", str(sc)]
    if fb_prefix is not None:
        cmd += [
            "--feedback_prefix", str(fb_prefix),
            "--feedback_codec", fb_codec,
            "--feedback_only_reref_triggers",
            "--feedback_max", "16384",
            "--feedback_llc_mb", str(fb_llc_mb),
        ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def collect_reref_triggers(wl: str, sidecars: list[Path], fb_codec: str, tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect ONLY ev_type==2 (trigger_of_reref) lines from strictly disjoint profiling prefix [0..400K).
    Tries 8 MB first; if < 2048 triggers (because 400K didn't fill 8 MB), falls back to 2 MB on same prefix!
    """
    fb_pref = WORK_DIR / f"fb_{tag}_{wl}"
    tmp_j = WORK_DIR / f"tmp_prof_{tag}_{wl}.json"
    run_sim_one(wl, sidecars, tmp_j, llc_mbs="8", warmup=PROF_WARMUP, max_recs=PROF_END,
                fb_prefix=fb_pref, fb_codec=fb_codec, fb_llc_mb=8, threads=4)
    fb_file = Path(f"{fb_pref}_L64.fbbin")
    arr = load_fbbin(fb_file) if fb_file.exists() else np.empty(0, dtype=FB_DTYPE)
    if len(arr) < 2048:
        run_sim_one(wl, sidecars, tmp_j, llc_mbs="2", warmup=PROF_WARMUP, max_recs=PROF_END,
                    fb_prefix=fb_pref, fb_codec=fb_codec, fb_llc_mb=2, threads=4)
        arr2 = load_fbbin(fb_file) if fb_file.exists() else np.empty(0, dtype=FB_DTYPE)
        if len(arr2) > len(arr):
            arr = arr2
    if len(arr) == 0:
        return np.empty((0, 64), dtype=np.uint8), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return (
        np.ascontiguousarray(arr["line_data"][:, :64], dtype=np.uint8),
        arr["target_bits"].astype(np.int32),
        arr["current_bits"].astype(np.int32),
    )


def finetune_nano_on_triggers(
    model: WireGatherNanoCacheNet,
    trig_lines: np.ndarray,
    trig_tgt_bits: np.ndarray,
    replay_lines: np.ndarray,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    replay_frac: float = 0.15,
    cliff_boost: float = 3.0,
):
    """Fine-tune Nano4C with Annealed Q24 cliff-aware loss ONLY on trigger_of_reref lines (+ small replay)."""
    if len(trig_lines) < 32:
        return {"steps": 0, "n_trig": len(trig_lines), "final_loss": 0.0}
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    trig_t = torch.from_numpy(trig_lines).to(device=device, dtype=torch.long)
    tgt_t = torch.from_numpy(trig_tgt_bits.astype(np.float32) - 14.0).to(device)  # ~14b Huff16 overhead margin
    rep_t = torch.from_numpy(replay_lines).to(device=device, dtype=torch.long)
    n_trig = len(trig_t)
    n_rep = len(rep_t)
    b_rep = max(8, int(batch_size * replay_frac))
    b_trig = batch_size - b_rep
    inv_ln2 = 1.0 / math.log(2.0)

    last_loss = 0.0
    p0_est = float(len(model.groups[0])) * 5.0
    for step in range(steps):
        idx_t = torch.randint(0, n_trig, (b_trig,), device=device)
        idx_r = torch.randint(0, n_rep, (b_rep,), device=device)
        x = torch.cat([trig_t[idx_t], rep_t[idx_r]], dim=0)
        # Target bits for replay lines default to 256-14=242 (2x cliff)
        tb = torch.cat([tgt_t[idx_t], torch.full((b_rep,), 242.0, device=device)], dim=0)

        opt.zero_grad(set_to_none=True)
        # Forward all neural passes!
        ce_per_line = torch.zeros(len(x), device=device)
        n_bytes_net = 0
        for p_idx in range(1, model.K):
            logits, _ = model.forward_pass(x, p_idx, measure_sparsity=False)
            pos = model.groups[p_idx]
            y_pos = x[:, pos]
            ce_p = F.cross_entropy(
                logits[:, pos, :].reshape(-1, 256), y_pos.reshape(-1), reduction="none"
            ).reshape(len(x), -1).sum(dim=1)
            ce_per_line = ce_per_line + ce_p
            n_bytes_net += len(pos)

        # Convert neural pass NLL to estimated total line bits
        est_bits = ce_per_line * inv_ln2 + p0_est

        # Smooth annealed cliff-aware weight: strongly prioritizes lines near/just above target_bits (2x or 4x cliff!)
        prog = float(step) / float(max(1, steps - 1))
        temp_hi = 45.0 - 25.0 * prog  # anneals 45 -> 20 bits
        temp_lo = 18.0 - 8.0 * prog   # anneals 18 -> 10 bits
        with torch.no_grad():
            near_cliff = torch.sigmoid((tb + 110.0 - est_bits) / temp_hi) * torch.sigmoid((est_bits - (tb - 18.0)) / temp_lo)
            w = 1.0 + cliff_boost * near_cliff
            # Replay lines get plain weight 1.0
            w[b_trig:] = 1.0
            w = w / w.mean()

        loss = (w * (ce_per_line / float(n_bytes_net))).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    model.eval()
    return {"steps": steps, "n_trig": n_trig, "final_loss": round(last_loss, 4)}


def aggregate_sim_jsons(json_by_wl: dict[str, Path], llc_mb: int = 8) -> dict:
    """Compute exact aggregates (Avg21_non_crypto, Heldout11, MemHeavy12) from per-workload sim JSONs."""
    per_wl = {}
    for wl, jp in json_by_wl.items():
        d = json.loads(jp.read_text())
        per_wl[wl] = {}
        for r in d["results"]:
            if r["L"] == 64 and r["llc_mb"] == llc_mb:
                per_wl[wl][r["codec"]] = r

    all_codecs = sorted(set(c for m in per_wl.values() for c in m.keys()))
    splits = {
        "avg21_non_crypto": [w for w in sorted(per_wl.keys()) if w != "crypto_aes_sha256"],
        "heldout11": [w for w in sorted(per_wl.keys()) if w in HELDOUT_WORKLOADS],
        "train10_non_crypto": [w for w in sorted(per_wl.keys()) if w not in HELDOUT_WORKLOADS and w != "crypto_aes_sha256"],
        "mem_heavy12": [w for w in sorted(per_wl.keys()) if w in MEM_HEAVY_WORKLOADS],
    }

    agg = {}
    for sp_name, wls in splits.items():
        agg[sp_name] = {}
        for c in all_codecs:
            rows = [per_wl[w][c] for w in wls if c in per_wl[w]]
            u_rows = [per_wl[w]["Uncompressed"] for w in wls if c in per_wl[w] and "Uncompressed" in per_wl[w]]
            if not rows or len(rows) != len(u_rows):
                continue
            bpb = float(np.mean([r["mean_bpb"] for r in rows]))
            q24 = float(np.exp(np.mean([math.log(max(r["q24_ratio"], 1e-4)) for r in rows])))
            mpki = float(np.mean([r["llc_mpki"] for r in rows]))
            u_mpki = float(np.mean([u["llc_mpki"] for u in u_rows]))
            mpki_red = 100.0 * (u_mpki - mpki) / max(u_mpki, 1e-9)
            ddr5_ipc = 100.0 * (float(np.exp(np.mean([math.log(u["cpi_ddr5"] / r["cpi_ddr5"]) for r, u in zip(rows, u_rows)]))) - 1.0)
            cxl_ipc = 100.0 * (float(np.exp(np.mean([math.log(u["cpi_cxl"] / r["cpi_cxl"]) for r, u in zip(rows, u_rows)]))) - 1.0)
            dec_cyc = float(np.mean([r["avg_hit_decode_cyc"] for r in rows]))
            e_d2_ddr5 = float(np.mean([100.0 * (u["energy_ddr5_d2_nj_ki"] - r["energy_ddr5_d2_nj_ki"]) / max(u["energy_ddr5_d2_nj_ki"], 1e-9) for r, u in zip(rows, u_rows)]))
            e_d2_cxl = float(np.mean([100.0 * (u["energy_cxl_d2_nj_ki"] - r["energy_cxl_d2_nj_ki"]) / max(u["energy_cxl_d2_nj_ki"], 1e-9) for r, u in zip(rows, u_rows)]))
            agg[sp_name][c] = {
                "bpb": round(bpb, 3),
                "q24": round(q24, 3),
                "mpki": round(mpki, 3),
                "mpki_red_pct": round(mpki_red, 2),
                "ddr5_ipc_pct": round(ddr5_ipc, 2),
                "cxl_ipc_pct": round(cxl_ipc, 2),
                "dec_cyc": round(dec_cyc, 2),
                "e_d2_ddr5_red_pct": round(e_d2_ddr5, 1),
                "e_d2_cxl_red_pct": round(e_d2_cxl, 1),
            }
    return {"agg": agg, "per_wl": per_wl}


def eval_all_workloads(wls: list[str], sidecar_map: dict[str, list[Path]], tag: str) -> dict[str, Path]:
    out_map = {w: WORK_DIR / f"eval_{tag}_{w}.json" for w in wls}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_sim_one, w, sidecar_map[w], out_map[w], "4,8", EVAL_WARMUP, 0, None, "", 8, 5) for w in wls]
        for f in futs:
            f.result()
    return out_map


def print_round_row(label: str, agg8: dict, agg4: dict, codec_keys: list[str]):
    print(f"\n--- {label} ---", flush=True)
    for c in codec_keys:
        if c not in agg8["avg21_non_crypto"]:
            continue
        a8 = agg8["avg21_non_crypto"][c]
        h8 = agg8["heldout11"][c]
        m8 = agg8["mem_heavy12"][c]
        a4 = agg4["avg21_non_crypto"][c]
        print(
            f"  {c:32s} | 8MB A21: bpb={a8['bpb']:.3f} Q24={a8['q24']:.3f}x MPKI={a8['mpki']:.2f}({a8['mpki_red_pct']:+5.1f}%) "
            f"DDR5={a8['ddr5_ipc_pct']:+5.2f}% CXL={a8['cxl_ipc_pct']:+5.2f}% Dec={a8['dec_cyc']:.2f}c E_DDR5={a8['e_d2_ddr5_red_pct']:+5.1f}% "
            f"| H11 Q24={h8['q24']:.3f}x DDR5={h8['ddr5_ipc_pct']:+5.2f}% | 4MB MPKI={a4['mpki_red_pct']:+5.1f}% DDR5={a4['ddr5_ipc_pct']:+5.2f}%",
            flush=True,
        )


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ent_lib = get_ent_lib()
    corpus_u8 = np.fromfile(CORPUS_PATH, dtype=np.uint8)
    rng = np.random.default_rng(1234)
    u_starts = rng.integers(0, len(corpus_u8) - 64, size=32768)
    univ_replay = np.ascontiguousarray(np.stack([corpus_u8[s : s + 64] for s in u_starts], axis=0), dtype=np.uint8)
    univ_cal = univ_replay[:4096]

    traces = sorted(TRACES_DIR.glob("*.llctrc"))
    wls = [t.stem for t in traces]
    train_wls = [w for w in wls if w not in HELDOUT_WORKLOADS]
    print(f"Caching deduplicated 64 B lines for {len(wls)} real workloads on {device}...", flush=True)
    tc_map = {t.stem: TraceCache(t, L=64) for t in traces}
    print(f"Cached {len(tc_map)} traces in {time.perf_counter()-t0:.1f}s!", flush=True)

    # Load initial Nano4C checkpoints (ONLY Nano4C variants!)
    m2p, arm2p, pf2p, pd2p = load_nano_ckpt(RESULTS_DIR / "cache_net_A2_2PMSB16_Standalone_AnnealQ24.pt", device)
    m8p, arm8p, pf8p, pd8p = load_nano_ckpt(RESULTS_DIR / "cache_net_N5_Nano4C_8PStride8_256.pt", device)

    results = {"meta": {"prof_end": PROF_END, "eval_warmup": EVAL_WARMUP}, "track1_universal": {}, "track2_profiled": {}}
    show_codecs = [
        "Uncompressed", "C-Pack", "HyComp-ZeroProf", "HyComp-ISCA15", "HyComp-CPack-SC2",
        "Nano4C_2P_Pure", "Nano4C_2P_HyCompCPack",
        "Nano4C_8P_Pure", "Nano4C_8P_HyCompCPack",
        "Tier3_Nano2P_Nano8P_HyCompCPack", "Tier3_CPack_Nano8P_HyCompCPack",
    ]

    # =========================================================================
    # TRACK 1: UNIVERSAL CLOSED-LOOP (0 PER-WORKLOAD PROFILING! 4 ROUNDS!)
    # Train ONLY on trigger_of_reref (ev=2) from 11 train_workloads under HyComp-CPack-Nano4C!
    # =========================================================================
    print("\n================ TRACK 1: UNIVERSAL CLOSED-LOOP (4 ROUNDS) ================", flush=True)
    for rnd in range(5):  # R0 (baseline) .. R4
        ht2, he2, sp2 = calibrate_huff16(m2p, pf2p, pd2p, univ_cal, device)
        ht8, he8, sp8 = calibrate_huff16(m8p, pf8p, pd8p, univ_cal, device)

        sc_map = {}
        for w in wls:
            p2 = WORK_DIR / f"t1_r{rnd}_{w}.Nano4C_2P.nside"
            p8 = WORK_DIR / f"t1_r{rnd}_{w}.Nano4C_8P.nside"
            write_sidecar_gpu(tc_map[w], p2, m2p, arm2p, pf2p, pd2p, ht2, he2, sp2, ent_lib, device, "Nano4C_2P", "huff16_top16")
            write_sidecar_gpu(tc_map[w], p8, m8p, arm8p, pf8p, pd8p, ht8, he8, sp8, ent_lib, device, "Nano4C_8P", "huff16_top16")
            sc_map[w] = [p2, p8]

        eval_jsons = eval_all_workloads(wls, sc_map, f"t1_r{rnd}")
        r8 = aggregate_sim_jsons(eval_jsons, llc_mb=8)
        r4 = aggregate_sim_jsons(eval_jsons, llc_mb=4)
        results["track1_universal"][f"R{rnd}"] = {"llc_8MB": r8["agg"], "llc_4MB": r4["agg"]}
        print_round_row(f"Track 1 Universal Round R{rnd} (t={time.perf_counter()-t0:.0f}s)", r8["agg"], r4["agg"], show_codecs)

        if rnd == 4:
            break

        # Collect PURE trigger_of_reref (ev=2) from 11 TRAIN workloads under HyComp-CPack-Nano4C!
        t2_lines, t2_tgts, t8_lines, t8_tgts = [], [], [], []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            f2 = {w: ex.submit(collect_reref_triggers, w, sc_map[w], "Nano4C_2P_HyCompCPack", f"t1r{rnd}_2p") for w in train_wls}
            f8 = {w: ex.submit(collect_reref_triggers, w, sc_map[w], "Nano4C_8P_HyCompCPack", f"t1r{rnd}_8p") for w in train_wls}
            for w in train_wls:
                ln, tg, _ = f2[w].result()
                if len(ln) > 0:
                    t2_lines.append(ln); t2_tgts.append(tg)
                ln8, tg8, _ = f8[w].result()
                if len(ln8) > 0:
                    t8_lines.append(ln8); t8_tgts.append(tg8)

        all_l2 = np.concatenate(t2_lines, axis=0)
        all_t2 = np.concatenate(t2_tgts, axis=0)
        all_l8 = np.concatenate(t8_lines, axis=0)
        all_t8 = np.concatenate(t8_tgts, axis=0)
        lr_r = 1.5e-3 * (0.75 ** rnd)
        st2 = finetune_nano_on_triggers(m2p, all_l2, all_t2, univ_replay, device, steps=1200, batch_size=128, lr=lr_r, replay_frac=0.15)
        st8 = finetune_nano_on_triggers(m8p, all_l8, all_t8, univ_replay, device, steps=1200, batch_size=128, lr=lr_r, replay_frac=0.15)
        print(f"  [R{rnd}->R{rnd+1} Train] 2P triggers={len(all_l2)} loss={st2['final_loss']} | 8P triggers={len(all_l8)} loss={st8['final_loss']}", flush=True)

    # Save Track 1 R4 universal checkpoints
    torch.save({"arm": arm2p, "model": m2p.state_dict(), "p_first": pf2p, "p_delta": pd2p}, RESULTS_DIR / "cache_net_Nano4C_2P_CL_Univ_R4.pt")
    torch.save({"arm": arm8p, "model": m8p.state_dict(), "p_first": pf8p, "p_delta": pd8p}, RESULTS_DIR / "cache_net_Nano4C_8P_CL_Univ_R4.pt")

    # =========================================================================
    # TRACK 2: PER-WORKLOAD PROFILED CLOSED-LOOP (3 ROUNDS, STRICTLY 0..400K -> 400K..1.2M!)
    # Starts from Track 1 R4 universal Nano4C-2P & Nano4C-8P, profiles per workload ONLY on
    # trigger_of_reref (ev=2) missed by C-Pack + EBPC/FP-XOR inside [0..400K)!
    # =========================================================================
    print("\n================ TRACK 2: PER-WORKLOAD PROFILED CLOSED-LOOP (3 ROUNDS) ================", flush=True)
    base_sd2 = copy.deepcopy(m2p.state_dict())
    base_sd8 = copy.deepcopy(m8p.state_dict())

    # Per-workload model states across 3 closed-loop rounds
    wl_state_2p = {w: (copy.deepcopy(base_sd2), pf2p.copy(), pd2p.copy()) for w in wls}
    wl_state_8p = {w: (copy.deepcopy(base_sd8), pf8p.copy(), pd8p.copy()) for w in wls}
    # Start from Track 1 R4 sidecars as Round 0 of Track 2!
    prev_sc_map = {w: [WORK_DIR / f"t1_r4_{w}.Nano4C_2P.nside", WORK_DIR / f"t1_r4_{w}.Nano4C_8P.nside"] for w in wls}

    for prnd in range(1, 4):  # P1, P2, P3
        # 1. Regenerate trigger_of_reref (ev=2) from [0..400K) using previous round's HyComp-CPack-Nano4C!
        trig2_by_wl, trig8_by_wl = {}, {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            f2 = {w: ex.submit(collect_reref_triggers, w, prev_sc_map[w], "Nano4C_2P_HyCompCPack", f"t2p{prnd}_2p") for w in wls}
            f8 = {w: ex.submit(collect_reref_triggers, w, prev_sc_map[w], "Nano4C_8P_HyCompCPack", f"t2p{prnd}_8p") for w in wls}
            for w in wls:
                trig2_by_wl[w] = f2[w].result()
                trig8_by_wl[w] = f8[w].result()

        # 2. Per-workload fine-tuning ONLY on trigger_of_reref (+ 15% replay from [0..400K)) + Pass-0/Huff16 recalibration!
        sc_map = {}
        n_adapted = 0
        for w in wls:
            tc = tc_map[w]
            l2, tg2, _ = trig2_by_wl[w]
            l8, tg8, _ = trig8_by_wl[w]
            sd2, w_pf2, w_pd2 = wl_state_2p[w]
            sd8, w_pf8, w_pd8 = wl_state_8p[w]
            m2p.load_state_dict(sd2, strict=True)
            m8p.load_state_dict(sd8, strict=True)

            # Use profiling-window replay (strictly [0..400K))
            rep_w = tc.prof_replay
            lr_p = 2.0e-3 * (0.70 ** (prnd - 1))
            if len(l2) >= 64:
                n_adapted += 1
                finetune_nano_on_triggers(m2p, l2, tg2, rep_w, device, steps=450, batch_size=128, lr=lr_p, replay_frac=0.15)
                w_pf2, w_pd2 = fit_pass0_priors(np.concatenate([l2[:4096], rep_w[:2048]], axis=0), m2p.groups[0], pf2p, pd2p, alpha=0.85)
                cal_w2 = np.concatenate([l2[:2048], rep_w[:2048]], axis=0)
            else:
                # Workload had 0 evictions even at 2MB in 0..400K: still adapt to [0..400K) profiling lines (like SC^2!)
                finetune_nano_on_triggers(m2p, rep_w, np.full(len(rep_w), 256, dtype=np.int32), rep_w, device, steps=250, batch_size=128, lr=lr_p, replay_frac=0.20)
                w_pf2, w_pd2 = fit_pass0_priors(rep_w, m2p.groups[0], pf2p, pd2p, alpha=0.85)
                cal_w2 = rep_w[:4096]

            if len(l8) >= 64:
                finetune_nano_on_triggers(m8p, l8, tg8, rep_w, device, steps=450, batch_size=128, lr=lr_p, replay_frac=0.15)
                w_pf8, w_pd8 = fit_pass0_priors(np.concatenate([l8[:4096], rep_w[:2048]], axis=0), m8p.groups[0], pf8p, pd8p, alpha=0.85)
                cal_w8 = np.concatenate([l8[:2048], rep_w[:2048]], axis=0)
            else:
                finetune_nano_on_triggers(m8p, rep_w, np.full(len(rep_w), 256, dtype=np.int32), rep_w, device, steps=250, batch_size=128, lr=lr_p, replay_frac=0.20)
                w_pf8, w_pd8 = fit_pass0_priors(rep_w, m8p.groups[0], pf8p, pd8p, alpha=0.85)
                cal_w8 = rep_w[:4096]

            wl_state_2p[w] = (copy.deepcopy(m2p.state_dict()), w_pf2, w_pd2)
            wl_state_8p[w] = (copy.deepcopy(m8p.state_dict()), w_pf8, w_pd8)

            ht2, he2, sp2 = calibrate_huff16(m2p, w_pf2, w_pd2, cal_w2, device)
            ht8, he8, sp8 = calibrate_huff16(m8p, w_pf8, w_pd8, cal_w8, device)

            p2 = WORK_DIR / f"t2_p{prnd}_{w}.Nano4C_2P.nside"
            p8 = WORK_DIR / f"t2_p{prnd}_{w}.Nano4C_8P.nside"
            write_sidecar_gpu(tc, p2, m2p, arm2p, w_pf2, w_pd2, ht2, he2, sp2, ent_lib, device, "Nano4C_2P", "huff16_top16")
            write_sidecar_gpu(tc, p8, m8p, arm8p, w_pf8, w_pd8, ht8, he8, sp8, ent_lib, device, "Nano4C_8P", "huff16_top16")
            scs = [p2, p8]
            if prnd == 3:
                # Also score tANS-1L on final round of Nano4C-8P (still only 1.32 nJ!)
                p8t = WORK_DIR / f"t2_p{prnd}_{w}.Nano4C_8P_tANS.nside"
                write_sidecar_gpu(tc, p8t, m8p, arm8p, w_pf8, w_pd8, ht8, he8, sp8, ent_lib, device, "Nano4C_8P_tANS", "tans_1L")
                scs.append(p8t)
            sc_map[w] = scs

        prev_sc_map = sc_map
        eval_jsons = eval_all_workloads(wls, sc_map, f"t2_p{prnd}")
        r8 = aggregate_sim_jsons(eval_jsons, llc_mb=8)
        r4 = aggregate_sim_jsons(eval_jsons, llc_mb=4)
        results["track2_profiled"][f"P{prnd}"] = {
            "n_trigger_adapted_wls": n_adapted,
            "llc_8MB": r8["agg"],
            "llc_4MB": r4["agg"],
        }
        if prnd == 3:
            results["track2_profiled"]["P3_per_wl_8MB"] = r8["per_wl"]
            results["track2_profiled"]["P3_per_wl_4MB"] = r4["per_wl"]
            show_codecs = show_codecs + ["Nano4C_8P_tANS_Pure", "Nano4C_8P_tANS_HyCompCPack"]
        print_round_row(f"Track 2 Profiled Round P{prnd} ({n_adapted} trigger-adapted wls, t={time.perf_counter()-t0:.0f}s)", r8["agg"], r4["agg"], show_codecs)

    out_p = RESULTS_DIR / "closed_loop_nano4c_results.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nALL DONE -> {out_p} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
