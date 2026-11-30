#!/usr/bin/env python3
"""Track 1: Ternary CSE + W1.58A8 vs W1.58A8-Sparse65 vs W1.58A4 + Detailed Hardware
zstd (LZ77+FSE+Dict) vs Rolled Ternary vs Spatially Unrolled CSE+CSA Ternary Model.

Two stages so GPU and CPU stages can run cleanly in parallel with other tracks:
  --stage train   : Trains 3 compact Ternary MinGRU+Conv+FFN+LZ77 compressors on 173.7 MB
                    (W1.58A8-Dense, W1.58A8-Sparse65, W1.58A4), verifies lossless 4 KB AC bpb
                    on all 10 test datasets, and dumps trained ternary matrices + real
                    4 KB sequential activation traces to results/cse_ternary_dump.npz.
  --stage analyze : Pure CPU! Compiles every trained ternary matrix through libcse_sim.so
                    (Naive Ripple, Unsigned Pos/Neg CSA 3:2, Signed CSE, Unsigned Pos/Neg CSE+CSA),
                    measures exact transistor/FA counts & zero-delay/unit-delay glitching toggles
                    on real 4 KB traces, and builds the detailed dynamic + leakage + power-gating
                    silicon comparison vs hardware zstd (LZ77+FSE) at 7nm, 45nm, and 130nm!
"""
import argparse
import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import (
    BitLinear,
    DATA_DIR,
    RESULTS_DIR,
    TEST_FILES,
    extract_lz_only,
    parallel_mingru_scan,
)
from fpga_sim import encode_byte_stream_ac

ROOT = Path("/home/matt/compression")


def quant_act_ste(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Symmetric per-token / bounded activation quantization via STE (4-bit or 8-bit)."""
    qmax = (1 << (bits - 1)) - 1
    # Clip at robust scale 4.0 (after LayerNorm / SiLU activations are O(1))
    scale = 4.0 / qmax
    x_q = torch.clamp(torch.round(x / scale), -qmax, qmax) * scale
    return x + (x_q - x).detach()


class SparsifiableBitLinear(nn.Linear):
    """BitNet b1.58 Ternary Linear with tunable dead-zone threshold alpha for >50% zero sparsity."""
    def __init__(self, in_features: int, out_features: int, act_bits: int = 8, zero_thresh: float = 0.5):
        super().__init__(in_features, out_features, bias=False)
        self.act_bits = act_bits
        self.zero_thresh = zero_thresh  # standard BitNet uses round -> 0.5; larger -> >50% exact zeros!

    def get_ternary_weight(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
        normed = self.weight / gamma
        # Dead-zone ternary quantization: |w/gamma| < zero_thresh -> 0, else sign(w)
        w_q = torch.where(normed.abs() >= self.zero_thresh, normed.sign(), torch.zeros_like(normed))
        return w_q, gamma

    def forward(self, x):
        xq = quant_act_ste(x, self.act_bits)
        w_q, gamma = self.get_ternary_weight()
        w_eff = self.weight + (w_q * gamma - self.weight).detach()
        return F.linear(xq, w_eff, None)


class CompactTernaryBlock(nn.Module):
    def __init__(self, d_model: int, ffn_mult: int = 2, act_bits: int = 8, zero_thresh: float = 0.5):
        super().__init__()
        self.act_bits = act_bits
        self.norm1 = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=0)
        self.proj_kv = SparsifiableBitLinear(d_model, 2 * d_model, act_bits=act_bits, zero_thresh=zero_thresh)
        self.proj_out = SparsifiableBitLinear(d_model, d_model, act_bits=act_bits, zero_thresh=zero_thresh)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn1 = SparsifiableBitLinear(d_model, d_model * ffn_mult, act_bits=act_bits, zero_thresh=zero_thresh)
        self.ffn2 = SparsifiableBitLinear(d_model * ffn_mult, d_model, act_bits=act_bits, zero_thresh=zero_thresh)

    def forward(self, x: torch.Tensor, capture: dict | None = None, prefix: str = ""):
        h_in = self.norm1(x)
        hc = F.pad(h_in.transpose(1, 2), (3, 0))
        hc = self.conv(hc).transpose(1, 2)
        if capture is not None:
            capture[f"{prefix}.proj_kv"] = hc.detach()
        kv = self.proj_kv(hc)
        k, v = kv.chunk(2, dim=-1)
        h = parallel_mingru_scan(k, v)
        if capture is not None:
            capture[f"{prefix}.proj_out"] = h.detach()
        x = x + self.proj_out(h)

        h2 = self.norm2(x)
        if capture is not None:
            capture[f"{prefix}.ffn1"] = h2.detach()
        f1 = F.silu(self.ffn1(h2))
        if capture is not None:
            capture[f"{prefix}.ffn2"] = f1.detach()
        x = x + self.ffn2(f1)
        return x


class CompactTernaryCompressor(nn.Module):
    def __init__(self, d_model: int = 256, n_layers: int = 3, ffn_mult: int = 2, act_bits: int = 8, zero_thresh: float = 0.5):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.act_bits = act_bits
        self.zero_thresh = zero_thresh
        self.emb_byte = nn.Embedding(257, 64)
        self.emb_mpred = nn.Embedding(256, 32)
        self.emb_mlen = nn.Embedding(16, 16)
        self.in_proj = nn.Linear(64 + 32 + 16, d_model, bias=False)
        self.blocks = nn.ModuleList([
            CompactTernaryBlock(d_model, ffn_mult=ffn_mult, act_bits=act_bits, zero_thresh=zero_thresh)
            for _ in range(n_layers)
        ])
        self.norm_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 256)

    def forward(self, prev_b, mpred, mlen, capture: dict | None = None):
        x = torch.cat([
            self.emb_byte(prev_b),
            self.emb_mpred(mpred),
            self.emb_mlen(mlen.clamp(0, 15)),
        ], dim=-1)
        x = self.in_proj(x)
        for li, blk in enumerate(self.blocks):
            x = blk(x, capture=capture, prefix=f"L{li}")
        return self.head(self.norm_f(x))


def train_and_dump():
    torch.cuda.set_per_process_memory_fraction(0.25)
    print("=== Track 1a (GPU): Training Compact Ternary Models (W1.58A8, Sparse>65%, W1.58A4) ===", flush=True)

    corpus = np.fromfile(DATA_DIR / "_fpga_big_train_200mb.bin", dtype=np.uint8)
    print(f"Loaded {len(corpus)/1e6:.2f} MB corpus, extracting LZ77 features...", flush=True)
    mpred_all, mlen_all = extract_lz_only(corpus, block_size=4096)

    # Pre-load test datasets
    test_data = {}
    for name, path in TEST_FILES.items():
        raw = Path(path).read_bytes()[: 131072]
        arr = np.frombuffer(raw, dtype=np.uint8)
        n_full = (len(arr) // 4096) * 4096
        arr = np.ascontiguousarray(arr[:n_full])
        mp, ml = extract_lz_only(arr, block_size=4096)
        test_data[name] = (arr, mp, ml)

    configs = [
        ("W1.58A8_Dense",    dict(d_model=256, n_layers=3, ffn_mult=2, act_bits=8, zero_thresh=0.50, l1_reg=0.0)),
        ("W1.58A8_Sparse65", dict(d_model=256, n_layers=3, ffn_mult=2, act_bits=8, zero_thresh=1.05, l1_reg=3e-4)),
        ("W1.58A4_Dense",    dict(d_model=256, n_layers=3, ffn_mult=2, act_bits=4, zero_thresh=0.50, l1_reg=0.0)),
    ]

    text5 = ["claude_raw_jsonl", "claude_transcript", "agy_raw_jsonl", "source_code", "magnifica_humanitas"]
    bin5 = ["elf_tar", "elf_sqlite3", "sqlite_db", "raw_image_512", "raw_bf16_weights"]

    dump_arrays = {}
    train_summary = {}

    n_blocks = len(corpus) // 4096
    seq_len = 512
    batch_size = 32
    steps = 2200

    for label, cfg in configs:
        t0 = time.perf_counter()
        torch.manual_seed(123)
        model = CompactTernaryCompressor(
            d_model=cfg["d_model"], n_layers=cfg["n_layers"], ffn_mult=cfg["ffn_mult"],
            act_bits=cfg["act_bits"], zero_thresh=cfg["zero_thresh"],
        ).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
        rng = np.random.default_rng(77)

        model.train()
        for step in range(1, steps + 1):
            blks = rng.integers(0, n_blocks, size=batch_size)
            sub_offs = rng.integers(0, 4096 - seq_len + 1, size=batch_size)
            starts = blks * 4096 + sub_offs
            idx = starts[:, None] + np.arange(seq_len)[None, :]

            b_np = corpus[idx].astype(np.int64)
            prev_np = np.empty_like(b_np)
            prev_np[:, 1:] = b_np[:, :-1]
            for i in range(batch_size):
                prev_np[i, 0] = 256 if sub_offs[i] == 0 else int(corpus[starts[i] - 1])

            prev_t = torch.from_numpy(prev_np).cuda(non_blocking=True)
            mp_t = torch.from_numpy(mpred_all[idx].astype(np.int64)).cuda(non_blocking=True)
            ml_t = torch.from_numpy(mlen_all[idx].astype(np.int64)).cuda(non_blocking=True)
            tgt_t = torch.from_numpy(b_np).cuda(non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(prev_t, mp_t, ml_t)
                ce = F.cross_entropy(logits.reshape(-1, 256), tgt_t.reshape(-1))
                loss = ce
                if cfg["l1_reg"] > 0.0:
                    l1 = sum(m.weight.abs().mean() for m in model.modules() if isinstance(m, SparsifiableBitLinear))
                    loss = ce + cfg["l1_reg"] * l1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if step % 550 == 0 or step == steps:
                z_tot, p_tot = 0, 0
                for m in model.modules():
                    if isinstance(m, SparsifiableBitLinear):
                        wq, _ = m.get_ternary_weight()
                        z_tot += int((wq == 0).sum().item())
                        p_tot += wq.numel()
                print(f"  [{label}] step {step:4d}/{steps} | bpb={ce.item()/math.log(2):.4f} | zero={z_tot/p_tot*100:.1f}% | {time.perf_counter()-t0:.1f}s", flush=True)

        # Evaluate lossless 4 KB AC across all 10 held-out test datasets
        model.eval()
        ds_res = {}
        with torch.inference_mode():
            for name, (arr, mp, ml) in test_data.items():
                n_b = len(arr) // 4096
                b_np = arr.reshape(n_b, 4096).astype(np.int64)
                prev_np = np.concatenate([np.full((n_b, 1), 256, dtype=np.int64), b_np[:, :-1]], axis=1)
                mp_np = mp.reshape(n_b, 4096).astype(np.int64)
                ml_np = ml.reshape(n_b, 4096).astype(np.int64)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(
                        torch.from_numpy(prev_np).cuda(),
                        torch.from_numpy(mp_np).cuda(),
                        torch.from_numpy(ml_np).cuda(),
                    )
                tot_ac, tot_hdr, tot_sh = 0, 0, 0.0
                for i in range(n_b):
                    comp, bits = encode_byte_stream_ac(logits[i], torch.from_numpy(b_np[i]).cuda())
                    tot_ac += len(comp); tot_hdr += 4; tot_sh += bits
                ds_res[name] = {
                    "ac_bpb": round((tot_ac + tot_hdr) * 8.0 / len(arr), 4),
                    "shannon_bpb": round(tot_sh / len(arr), 4),
                }

            # Capture real sequential activation traces on 4 representative 4 KB blocks
            # (claude_raw_jsonl, source_code, elf_tar, raw_image_512) -> concatenate 4*256 = 1024 consecutive bytes
            trace_blocks = []
            for tname in ["claude_raw_jsonl", "source_code", "elf_tar", "raw_image_512"]:
                arr, mp, ml = test_data[tname]
                trace_blocks.append((arr[:512], mp[:512], ml[:512]))
            b_tr = np.stack([x[0] for x in trace_blocks]).astype(np.int64)
            p_tr = np.concatenate([np.full((4, 1), 256, dtype=np.int64), b_tr[:, :-1]], axis=1)
            mp_tr = np.stack([x[1] for x in trace_blocks]).astype(np.int64)
            ml_tr = np.stack([x[2] for x in trace_blocks]).astype(np.int64)

            cap = {}
            _ = model(
                torch.from_numpy(p_tr).cuda(),
                torch.from_numpy(mp_tr).cuda(),
                torch.from_numpy(ml_tr).cuda(),
                capture=cap,
            )

            # Save quantized ternary matrices W_q (int8) & quantized integer activation traces X_q (int16)
            qmax = (1 << (cfg["act_bits"] - 1)) - 1
            scale = 4.0 / qmax
            bitlinear_params, bitlinear_zeros = 0, 0
            layer_names = []
            for li, blk in enumerate(model.blocks):
                for lname, mod in [("proj_kv", blk.proj_kv), ("proj_out", blk.proj_out), ("ffn1", blk.ffn1), ("ffn2", blk.ffn2)]:
                    key = f"L{li}.{lname}"
                    layer_names.append(key)
                    wq, _ = mod.get_ternary_weight()
                    wq_np = wq.detach().cpu().numpy().astype(np.int8)
                    bitlinear_params += wq_np.size
                    bitlinear_zeros += int((wq_np == 0).sum())
                    act_f = cap[key].float().cpu().numpy().reshape(-1, wq_np.shape[1])[:512]
                    act_q = np.clip(np.rint(act_f / scale), -qmax, qmax).astype(np.int16)
                    dump_arrays[f"{label}__{key}__W"] = wq_np
                    dump_arrays[f"{label}__{key}__X"] = act_q

        m_all = float(np.mean([v["ac_bpb"] for v in ds_res.values()]))
        m_txt = float(np.mean([ds_res[k]["ac_bpb"] for k in text5]))
        m_bin = float(np.mean([ds_res[k]["ac_bpb"] for k in bin5]))
        z_frac = bitlinear_zeros / bitlinear_params
        print(
            f"==> [{label}] DONE | all10={m_all:.3f} (text5={m_txt:.3f}, bin5={m_bin:.3f}) bpb | "
            f"BitLinear={bitlinear_params/1e6:.2f}M (zeros={z_frac*100:.1f}%) | act={cfg['act_bits']}b",
            flush=True,
        )
        train_summary[label] = {
            "config": cfg,
            "bitlinear_params": bitlinear_params,
            "int8_other_params": int(sum(p.numel() for p in model.parameters()) - bitlinear_params),
            "zero_frac": round(z_frac, 4),
            "layer_names": layer_names,
            "mean_ac_bpb_all10": round(m_all, 4),
            "mean_ac_bpb_text5": round(m_txt, 4),
            "mean_ac_bpb_bin5": round(m_bin, 4),
            "datasets": ds_res,
        }
        del model
        torch.cuda.empty_cache()

    np.savez_compressed(RESULTS_DIR / "cse_ternary_dump.npz", **dump_arrays)
    (RESULTS_DIR / "cse_ternary_train.json").write_text(json.dumps(train_summary, indent=2))
    print("Saved trained weights & traces -> results/cse_ternary_dump.npz", flush=True)


# =========================================================================
# Stage 1b (CPU): Exact C CSE/CSA/Glitch Compiler + Detailed Hardware Model
# =========================================================================
class CseReport(ctypes.Structure):
    _fields_ = [
        ("total_weights", ctypes.c_int64),
        ("nonzero_weights", ctypes.c_int64),
        ("zero_frac", ctypes.c_double),
        ("naive_adders", ctypes.c_int64),
        ("naive_fa", ctypes.c_int64),
        ("naive_ha", ctypes.c_int64),
        ("naive_transistors", ctypes.c_int64),
        ("naive_flips_zd", ctypes.c_double),
        ("naive_flips_glitch", ctypes.c_double),
        ("csa_fa", ctypes.c_int64),
        ("csa_ha", ctypes.c_int64),
        ("csa_transistors", ctypes.c_int64),
        ("csa_flips_zd", ctypes.c_double),
        ("csa_flips_glitch", ctypes.c_double),
        ("cse_shared_nodes", ctypes.c_int64),
        ("cse_total_adders", ctypes.c_int64),
        ("cse_adder_reduction", ctypes.c_double),
        ("cse_fa", ctypes.c_int64),
        ("cse_ha", ctypes.c_int64),
        ("cse_transistors", ctypes.c_int64),
        ("cse_flips_zd", ctypes.c_double),
        ("cse_flips_glitch", ctypes.c_double),
        ("posneg_cse_shared", ctypes.c_int64),
        ("posneg_cse_total_adders", ctypes.c_int64),
        ("posneg_cse_reduction", ctypes.c_double),
        ("posneg_cse_fa", ctypes.c_int64),
        ("posneg_cse_ha", ctypes.c_int64),
        ("posneg_cse_transistors", ctypes.c_int64),
        ("posneg_cse_flips_zd", ctypes.c_double),
        ("posneg_cse_flips_glitch", ctypes.c_double),
    ]


def build_detailed_silicon_comparison(cse_summary: dict) -> dict:
    """Detailed CMOS area, dynamic energy, and leakage/power-gating model comparing:
      1. Hardware zstd (LZ77 + FSE, 4 KB window, optional 112 KB static dictionary)
      2. Rolled Ternary Delta-MinGRU (SRAM-stored 1.6b weights + sparse index overhead)
      3. Spatially Unrolled CSE+CSA Ternary (hardwired W1.58A8 / Sparse65 / W1.58A4)
    across 7nm FinFET, 45nm planar, and 130nm open-source (SKY130 / IHP SG13G2).

    Physical CMOS technology parameters (grounded in Horowitz ISSCC 2014, ITRS/IRDS,
    TSMC N7 / N45, SKY130 standard cell libraries, and published LZ77/FSE ASICs):
      - E_fa_flip_pj: energy per 1-bit FA output+internal switching event (sum or carry flip)
        * 45nm: 1-bit 28T mirror FA total cap ~14 fF @ 1.0V -> 0.5*C*V^2 ~ 7 fJ = 0.007 pJ per sum/carry flip
          (Note: an 8-bit ripple add with ~4 avg output flips -> ~0.028 pJ, matching Horowitz's 0.03 pJ!)
        * 7nm:  ~1.6 fJ = 0.0016 pJ per FA bit flip (0.75V, ~5.7 fF effective cap incl. local metal)
        * 130nm: ~32 fJ = 0.032 pJ per FA bit flip (1.8V SKY130)
      - GE_area_um2 (1 Gate Equivalent = 1 NAND2 = 4 transistors; 1 FA = 7 GE):
        * 7nm:   0.045 um^2 / GE (effective std-cell area @ 70% utilization -> ~22 MGE/mm^2)
        * 45nm:  1.4 um^2 / GE   (@ 70% util -> ~0.71 MGE/mm^2)
        * 130nm: 14.0 um^2 / GE  (SKY130 HD @ 70% util -> ~71 kGE/mm^2)
      - P_leak_nW_per_GE (static leakage per active GE at 65C, nominal SVT):
        * 7nm:   0.8 nW / GE (power-gated sleep reduces leakage by 50x to 0.016 nW/GE)
        * 45nm:  2.5 nW / GE (power-gated sleep: 0.05 nW/GE)
        * 130nm: 0.3 nW / GE (low-leakage planar 130nm)
      - SRAM density & access energy:
        * 7nm:   0.032 um^2/bit (~3.9 MB/mm^2), 0.012 pJ/bit read, 0.03 nW/bit leak
        * 45nm:  0.55 um^2/bit  (~0.23 MB/mm^2), 0.050 pJ/bit read, 0.12 nW/bit leak
        * 130nm: 5.5 um^2/bit   (~0.023 MB/mm^2), 0.280 pJ/bit read, 0.02 nW/bit leak
    """
    nodes = {
        "7nm":   dict(e_fa_flip_pj=0.0016, ge_um2=0.045, p_leak_nw_ge=0.80, sram_um2_bit=0.032, sram_pj_bit=0.012, sram_nw_bit=0.030, pg_ratio=50.0),
        "45nm":  dict(e_fa_flip_pj=0.0070, ge_um2=1.400, p_leak_nw_ge=2.50, sram_um2_bit=0.550, sram_pj_bit=0.050, sram_nw_bit=0.120, pg_ratio=40.0),
        "130nm": dict(e_fa_flip_pj=0.0320, ge_um2=14.00, p_leak_nw_ge=0.30, sram_um2_bit=5.500, sram_pj_bit=0.280, sram_nw_bit=0.020, pg_ratio=20.0),
    }

    # Detailed hardware zstd (LZ77 + FSE) model for 4 KB blocks (1 byte/cycle @ 1 GHz in 7nm -> 1 GB/s,
    # 500 MHz in 45nm -> 500 MB/s, 100 MHz in 130nm -> 100 MB/s):
    #   Logic: 4-way hash match engine + 8-byte parallel comparators + lazy/optimal match parser +
    #          FSE (tANS) table builder & encoder + bitstream packer ~ 180 kGE (encode+decode),
    #          decode-only FSE + LZ copy engine ~ 45 kGE.
    #   SRAM:  4 KB ring buffer + 32 KB hash/chain table + 16 KB FSE state/freq tables = 52 KB (no dict),
    #          or + 112 KB static dictionary SRAM = 164 KB (with dict).
    #   Per-byte dynamic energy (encode):
    #     - 4-way hash table read+write (4 * 32b = 128b) + 4-way 8B match compare (256b) +
    #       ring-buffer R/W (16b) + FSE table R/W (64b) ~ 464 SRAM bits/byte + ~12,000 logic GE toggles (~25% active)
    #   Per-byte dynamic energy (decode):
    #     - FSE table read (32b) + ring-buffer R/W (16b) ~ 48 SRAM bits/byte + ~1,800 logic GE toggles
    zstd_models = {}
    for nname, p in nodes.items():
        clk_ghz = {"7nm": 1.0, "45nm": 0.5, "130nm": 0.1}[nname]
        t_byte_ns = 1.0 / clk_ghz  # 1 byte/cycle throughput
        for variant, sram_kb, ge_k in [("zstd_4kb_nodict", 52, 180), ("zstd_4kb_plus_112k_dict", 164, 195)]:
            logic_mm2 = (ge_k * 1000.0 * p["ge_um2"]) / 1e6
            sram_mm2 = (sram_kb * 1024 * 8 * p["sram_um2_bit"]) / 1e6
            # Dynamic encode & decode energy (pJ/byte)
            enc_sram_pj = (464.0 if "nodict" in variant else 528.0) * p["sram_pj_bit"]
            enc_logic_pj = 12000.0 * (p["e_fa_flip_pj"] / 4.0)  # 1 GE flip ~ 1/4 of 28T FA flip
            dec_sram_pj = 48.0 * p["sram_pj_bit"]
            dec_logic_pj = 1800.0 * (p["e_fa_flip_pj"] / 4.0)
            p_leak_mw = (ge_k * 1000.0 * p["p_leak_nw_ge"] + sram_kb * 1024 * 8 * p["sram_nw_bit"]) / 1e6
            leak_pj_100pct = p_leak_mw * t_byte_ns  # mW * ns = pJ
            zstd_models[f"{variant}__{nname}"] = {
                "area_mm2": round(logic_mm2 + sram_mm2, 4),
                "logic_mm2": round(logic_mm2, 4),
                "sram_mm2": round(sram_mm2, 4),
                "throughput_mb_s": round(clk_ghz * 1000.0, 1),
                "enc_dyn_pj_per_byte": round(enc_sram_pj + enc_logic_pj, 2),
                "dec_dyn_pj_per_byte": round(dec_sram_pj + dec_logic_pj, 2),
                "p_leak_mw": round(p_leak_mw, 3),
                "enc_total_pj_100pct_duty": round(enc_sram_pj + enc_logic_pj + leak_pj_100pct, 2),
                "enc_total_pj_1pct_duty_nogate": round(enc_sram_pj + enc_logic_pj + leak_pj_100pct * 100.0, 2),
                "enc_total_pj_1pct_duty_pwrgated": round(enc_sram_pj + enc_logic_pj + leak_pj_100pct * (1.0 + 99.0 / p["pg_ratio"]), 2),
            }

    # Compare our 3 trained compact Ternary models: Spatially Unrolled (CSE+CSA) vs Rolled (SRAM + 10% delta-active + 25% sparse control overhead)
    neural_models = {}
    for label, ms in cse_summary.items():
        # Include peripheral blocks (LZ77 6 KB hash matcher + embed/conv/head + 32-bit range coder):
        #   6 KB LZ77 + range coder ~ 25 kGE + 8 KB SRAM, ~15 pJ/B (7nm)
        #   INT8 embed/conv/256-head (~190K params) ~ 190K MACs (or ~25% active) -> rolled/unrolled overhead
        periph_ge = 45000  # LZ77 + range coder + LayerNorm + MinGRU exp/sigmoid LUTs
        periph_sram_bits = 12 * 1024 * 8  # 12 KB local state + LZ77 ring/hash
        unrolled_fa = ms["totals"]["posneg_cse_fa"]
        unrolled_ge = unrolled_fa * 7 + periph_ge  # 1 FA = 7 GE (28T / 4T)
        unrolled_flips_gl = ms["totals"]["posneg_cse_flips_glitch"]
        unrolled_flips_zd = ms["totals"]["posneg_cse_flips_zd"]
        # Add INT8 head + embed/conv dynamic flips (~190K params * ~4 flips/op * 0.25)
        head_params = ms["int8_other_params"]

        # Rolled version of the EXACT SAME model:
        #   128-lane Ternary AddSub array (~40 kGE) + packed 1.6b weight SRAM + 25% sparse-index/control overhead
        rolled_ge = 85000 + periph_ge
        rolled_sram_bits = int(ms["bitlinear_params"] * 1.6 + head_params * 8.0 + periph_sram_bits)
        # Assume Delta-skip achieves ~8% active channels on rolled array (with 1.25x sparse scheduler overhead)
        rolled_eff_act = 0.08
        rolled_nz = 1.0 - ms["zero_frac"]

        for nname, p in nodes.items():
            # Unrolled throughput: 1 byte/cycle @ 500 MHz (7nm), 250 MHz (45nm), 50 MHz (130nm)
            u_clk_ghz = {"7nm": 0.5, "45nm": 0.25, "130nm": 0.05}[nname]
            u_t_ns = 1.0 / u_clk_ghz
            u_area_mm2 = (unrolled_ge * p["ge_um2"] + periph_sram_bits * p["sram_um2_bit"]) / 1e6
            u_p_leak_mw = (unrolled_ge * p["p_leak_nw_ge"] + periph_sram_bits * p["sram_nw_bit"]) / 1e6
            u_leak_100 = u_p_leak_mw * u_t_ns
            # Dynamic energy: exact measured glitch flips * E_fa_flip + peripheral/head dynamic
            periph_dyn_pj = (64 * p["sram_pj_bit"]) + (head_params * 0.35 * 6.0 * p["e_fa_flip_pj"])
            u_dyn_zd_pj = unrolled_flips_zd * p["e_fa_flip_pj"] + periph_dyn_pj
            u_dyn_gl_pj = unrolled_flips_gl * p["e_fa_flip_pj"] + periph_dyn_pj

            # Rolled throughput: 128-lane array @ 1 GHz (7nm) with 8% delta-active (~200 cycles/byte -> ~5 MB/s, or B=32 -> ~160 MB/s)
            r_t_ns = {"7nm": 25.0, "45nm": 50.0, "130nm": 250.0}[nname]
            r_area_mm2 = (rolled_ge * p["ge_um2"] + rolled_sram_bits * p["sram_um2_bit"]) / 1e6
            r_p_leak_mw = (rolled_ge * p["p_leak_nw_ge"] + rolled_sram_bits * p["sram_nw_bit"]) / 1e6
            r_leak_100 = r_p_leak_mw * r_t_ns
            # Rolled dynamic: active non-zero ternary adds (~3.5 FA flips/add for 8b, ~2.0 for 4b) * 1.25 sparse overhead + SRAM weight read (B=16 amortized)
            fa_flips_per_add = 2.0 if ms["act_bits"] == 4 else 3.5
            r_comp_pj = ms["bitlinear_params"] * rolled_nz * rolled_eff_act * fa_flips_per_add * 1.25 * p["e_fa_flip_pj"]
            r_sram_pj = (ms["bitlinear_params"] * 1.6 * rolled_eff_act / 16.0) * p["sram_pj_bit"]
            r_dyn_pj = r_comp_pj + r_sram_pj + periph_dyn_pj

            neural_models[f"{label}__unrolled__{nname}"] = {
                "area_mm2": round(u_area_mm2, 3),
                "transistors_M": round(unrolled_ge * 4.0 / 1e6, 2),
                "throughput_mb_s": round(u_clk_ghz * 1000.0, 1),
                "dyn_zd_pj_per_byte": round(u_dyn_zd_pj, 1),
                "dyn_glitch_pj_per_byte": round(u_dyn_gl_pj, 1),
                "p_leak_mw": round(u_p_leak_mw, 2),
                "total_pj_100pct_duty": round(u_dyn_gl_pj + u_leak_100, 1),
                "total_pj_1pct_duty_nogate": round(u_dyn_gl_pj + u_leak_100 * 100.0, 1),
                "total_pj_1pct_duty_pwrgated": round(u_dyn_gl_pj + u_leak_100 * (1.0 + 99.0 / p["pg_ratio"]), 1),
            }
            neural_models[f"{label}__rolled__{nname}"] = {
                "area_mm2": round(r_area_mm2, 3),
                "sram_kb": round(rolled_sram_bits / 8192.0, 1),
                "throughput_mb_s": round(1000.0 / r_t_ns, 1),
                "dyn_pj_per_byte": round(r_dyn_pj, 1),
                "p_leak_mw": round(r_p_leak_mw, 2),
                "total_pj_100pct_duty": round(r_dyn_pj + r_leak_100, 1),
                "total_pj_1pct_duty_nogate": round(r_dyn_pj + r_leak_100 * 100.0, 1),
                "total_pj_1pct_duty_pwrgated": round(r_dyn_pj + r_leak_100 * (1.0 + 99.0 / p["pg_ratio"]), 1),
            }

    return {"zstd_asic": zstd_models, "ternary_asic": neural_models}


def analyze_cse_cpu():
    print("=== Track 1b (CPU): Exact C CSE/CSA/Glitch Compiler + Detailed Hardware Model ===", flush=True)
    t0 = time.perf_counter()
    lib = ctypes.CDLL(str(ROOT / "libcse_sim.so"))
    lib.analyze_ternary_matrix.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int16), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(CseReport),
    ]
    lib.analyze_ternary_matrix.restype = None

    train_summary = json.loads((RESULTS_DIR / "cse_ternary_train.json").read_text())
    dump = np.load(RESULTS_DIR / "cse_ternary_dump.npz")

    cse_summary = {}
    for label, info in train_summary.items():
        act_bits = info["config"]["act_bits"]
        layers_out = {}
        totals = {
            "total_weights": 0, "nonzero_weights": 0,
            "naive_adders": 0, "naive_fa": 0, "naive_transistors": 0, "naive_flips_zd": 0.0, "naive_flips_glitch": 0.0,
            "csa_fa": 0, "csa_transistors": 0, "csa_flips_zd": 0.0, "csa_flips_glitch": 0.0,
            "cse_shared_nodes": 0, "cse_total_adders": 0, "cse_fa": 0, "cse_transistors": 0, "cse_flips_zd": 0.0, "cse_flips_glitch": 0.0,
            "posneg_cse_shared": 0, "posneg_cse_total_adders": 0, "posneg_cse_fa": 0, "posneg_cse_transistors": 0,
            "posneg_cse_flips_zd": 0.0, "posneg_cse_flips_glitch": 0.0,
        }
        for lname in info["layer_names"]:
            W = np.ascontiguousarray(dump[f"{label}__{lname}__W"], dtype=np.int8)
            X = np.ascontiguousarray(dump[f"{label}__{lname}__X"], dtype=np.int16)
            M, N = W.shape
            T = X.shape[0]
            rep = CseReport()
            lib.analyze_ternary_matrix(
                W.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), M, N,
                X.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), T,
                act_bits, 2000, ctypes.byref(rep),
            )
            ld = {f: getattr(rep, f) for f, _ in CseReport._fields_}
            layers_out[lname] = ld
            for k in totals:
                totals[k] += ld[k]

        totals["zero_frac"] = round(1.0 - totals["nonzero_weights"] / totals["total_weights"], 4)
        totals["cse_adder_reduction"] = round(totals["naive_adders"] / max(totals["cse_total_adders"], 1), 3)
        totals["posneg_cse_reduction"] = round(totals["naive_adders"] / max(totals["posneg_cse_total_adders"], 1), 3)
        totals["fa_reduction_posneg_cse_vs_naive"] = round(totals["naive_fa"] / max(totals["posneg_cse_fa"], 1), 3)
        totals["glitch_flip_reduction_posneg_cse_vs_naive"] = round(totals["naive_flips_glitch"] / max(totals["posneg_cse_flips_glitch"], 1e-6), 3)
        totals["naive_glitch_factor"] = round(totals["naive_flips_glitch"] / max(totals["naive_flips_zd"], 1e-6), 3)
        totals["csa_glitch_factor"] = round(totals["csa_flips_glitch"] / max(totals["csa_flips_zd"], 1e-6), 3)
        totals["posneg_cse_glitch_factor"] = round(totals["posneg_cse_flips_glitch"] / max(totals["posneg_cse_flips_zd"], 1e-6), 3)

        cse_summary[label] = {
            **info,
            "act_bits": act_bits,
            "totals": totals,
            "layers": layers_out,
        }
        print(
            f"  [{label}] zeros={totals['zero_frac']*100:.1f}% | "
            f"Adders: naive={totals['naive_adders']:,} -> signedCSE={totals['cse_total_adders']:,} ({totals['cse_adder_reduction']:.2f}x) -> posnegCSE={totals['posneg_cse_total_adders']:,} ({totals['posneg_cse_reduction']:.2f}x) | "
            f"FA: {totals['naive_fa']/1e6:.2f}M -> {totals['posneg_cse_fa']/1e6:.2f}M ({totals['fa_reduction_posneg_cse_vs_naive']:.2f}x) | "
            f"GlitchFlips/B: {totals['naive_flips_glitch']/1e6:.2f}M ({totals['naive_glitch_factor']:.2f}x gl) -> "
            f"CSA={totals['csa_flips_glitch']/1e6:.2f}M ({totals['csa_glitch_factor']:.2f}x gl) -> "
            f"PosNegCSE+CSA={totals['posneg_cse_flips_glitch']/1e6:.2f}M ({totals['glitch_flip_reduction_posneg_cse_vs_naive']:.2f}x lower!)",
            flush=True,
        )

    silicon = build_detailed_silicon_comparison(cse_summary)
    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "cse_models": cse_summary,
        "silicon_comparison": silicon,
    }
    out_file = RESULTS_DIR / "cse_ternary_results.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"Saved Track 1 full results -> {out_file}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "analyze", "both"], default="both")
    args = ap.parse_args()
    if args.stage in ("train", "both"):
        train_and_dump()
    if args.stage in ("analyze", "both"):
        analyze_cse_cpu()


if __name__ == "__main__":
    main()
