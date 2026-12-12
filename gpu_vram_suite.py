#!/usr/bin/env python3
"""Track 1: Real Multi-Precision LLM Weight & KV-Cache Suite + Strict MDL Accounting + Entropy Forensics.

Loads real open-weight LLM tensors already cached locally:
  1. BF16: Llama-3.1-8B (q_proj, gate_proj, down_proj, o_proj)
  2. FP8 (E4M3): Qwen3.6-35B-A3B-NVFP4 real F8_E4M3 linear layers + Llama-3.1-8B per-channel FP8
  3. INT8: Qwen3.5-9B Q8_0 GGUF raw blocks + Llama-3.1-8B per-channel INT8
  4. NVFP4 (FP4): Qwen3.6-35B-A3B-NVFP4 real packed U8 FP4 expert weights + FP8 scales
  5. NF4 & Q4_K_M: Llama-3.1-8B NF4 (group=64) + real llama.cpp Q4_K_M trace
  6. KV-Cache (BF16 & FP8): Real Llama-3.1-8B layer-0 K/V activations on real text tokens

Strict Total MDL definition (NON-NEGOTIABLE):
  Total MDL (bits) = Payload Bits + Table/Codebook/Model Bits + Tile Offset/Header Bits
  Effective Ratio  = (Original Bytes * 8) / Total MDL (bits)
  Every codec MUST verify reconstructed_bytes == original_bytes (100% bit-exact).
"""
import glob
import json
import math
import os
import struct
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

WORKSPACE = Path(__file__).resolve().parent
RESULTS_DIR = WORKSPACE / "results"
RESULTS_DIR.mkdir(exist_ok=True)
CACHE_DIR = WORKSPACE / "data" / "gpu_vram_suite"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Standard QLoRA NF4 16-level codebook (Dettmers et al., 2023)
NF4_LEVELS = np.array([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
], dtype=np.float32)


@dataclass
class MDLResult:
    tensor_name: str
    dtype: str
    codec: str
    tile_bytes: int
    raw_bytes: int
    payload_bits: int
    model_table_bits: int
    metadata_bits: int
    total_mdl_bits: int
    payload_bpb: float
    overhead_bpb: float
    total_mdl_bpb: float
    compression_ratio: float
    vram_saved_pct: float
    flops_per_byte: float
    smem_bytes: int
    verified_bit_exact: bool
    notes: str = ""

    @staticmethod
    def build(
        tensor_name: str,
        dtype: str,
        codec: str,
        tile_bytes: int,
        raw_bytes: int,
        payload_bits: int,
        model_table_bits: int,
        metadata_bits: int,
        flops_per_byte: float,
        smem_bytes: int,
        verified_bit_exact: bool,
        notes: str = "",
    ) -> "MDLResult":
        total = int(payload_bits) + int(model_table_bits) + int(metadata_bits)
        raw_bits = int(raw_bytes) * 8
        ratio = raw_bits / max(total, 1)
        return MDLResult(
            tensor_name=tensor_name,
            dtype=dtype,
            codec=codec,
            tile_bytes=tile_bytes,
            raw_bytes=raw_bytes,
            payload_bits=int(payload_bits),
            model_table_bits=int(model_table_bits),
            metadata_bits=int(metadata_bits),
            total_mdl_bits=total,
            payload_bpb=payload_bits / raw_bytes,
            overhead_bpb=(model_table_bits + metadata_bits) / raw_bytes,
            total_mdl_bpb=total / raw_bytes,
            compression_ratio=ratio,
            vram_saved_pct=(1.0 - total / raw_bits) * 100.0,
            flops_per_byte=flops_per_byte,
            smem_bytes=smem_bytes,
            verified_bit_exact=verified_bit_exact,
            notes=notes,
        )


def find_llama3_snap() -> Path:
    hits = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/*/model.safetensors.index.json"
    ))
    if not hits:
        raise FileNotFoundError("Llama-3.1-8B snapshot not found")
    return Path(hits[0]).parent


def find_qwen_nvfp4_snap() -> Path:
    hits = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--nvidia--Qwen3.6-35B-A3B-NVFP4/snapshots/*/model.safetensors.index.json"
    ))
    if not hits:
        raise FileNotFoundError("Qwen3.6-35B-A3B-NVFP4 snapshot not found")
    return Path(hits[0]).parent


def find_qwen_q8_gguf() -> Path:
    hits = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--mradermacher--Qwen3.5-9B-Base-GGUF/snapshots/*/*.gguf"
    ))
    if not hits:
        raise FileNotFoundError("Qwen3.5-9B Q8_0 GGUF not found")
    return Path(hits[0])


def load_llama3_tensor(name: str) -> torch.Tensor:
    snap = find_llama3_snap()
    idx = json.loads((snap / "model.safetensors.index.json").read_text())
    shard = idx["weight_map"][name]
    with safe_open(str(snap / shard), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def quantize_per_channel_fp8(w_bf16: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Per-output-channel symmetric FP8 E4M3 quantization (real deployment format)."""
    wf = w_bf16.float()
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0  # FP8 E4M3 max finite value
    q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    q_u8 = q.view(torch.uint8).numpy().copy()
    s_fp16 = scale.squeeze(1).to(torch.float16).numpy().copy()
    return q_u8, s_fp16


def quantize_per_channel_int8(w_bf16: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Per-output-channel symmetric INT8 quantization."""
    wf = w_bf16.float()
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = amax / 127.0
    q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
    q_u8 = q.view(torch.uint8).numpy().copy()
    s_fp16 = scale.squeeze(1).to(torch.float16).numpy().copy()
    return q_u8, s_fp16


def quantize_nf4_group64(w_bf16: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """QLoRA-style NF4 group-64 quantization: packed uint8 (2 nibbles/byte) + fp16 scales."""
    wf = w_bf16.float().numpy()
    orig_shape = wf.shape
    flat = wf.reshape(-1, 64)
    absmax = np.maximum(np.max(np.abs(flat), axis=1, keepdims=True), 1e-12)
    norm = flat / absmax  # [-1, 1]
    # Nearest NF4 level via midpoints
    mids = 0.5 * (NF4_LEVELS[:-1] + NF4_LEVELS[1:])
    idx = np.digitize(norm, mids).astype(np.uint8)  # 0..15
    # Pack two 4-bit nibbles per byte
    idx_flat = idx.reshape(-1)
    packed = ((idx_flat[0::2] & 0xF) | ((idx_flat[1::2] & 0xF) << 4)).astype(np.uint8)
    packed = packed.reshape(orig_shape[0], orig_shape[1] // 2)
    scales = absmax.squeeze(1).astype(np.float16)
    return packed, scales


def extract_q8_0_gguf_blocks(gguf_path: Path, n_blocks: int = 485000) -> np.ndarray:
    """Extract real Q8_0 weight blocks (34 bytes each: fp16 scale + 32 int8 weights) from GGUF.
    Reads from the middle of the file where transformer Q8_0 linear projection weights live.
    """
    fsize = gguf_path.stat().st_size
    # Read a chunk starting at 25% into the GGUF (well past header/embeddings, inside transformer layers)
    # Align to 34-byte Q8_0 block boundary by scanning for valid fp16 scales in [1e-4, 0.2]
    offset = (fsize // 4) & ~4095
    with open(gguf_path, "rb") as f:
        f.seek(offset)
        probe = f.read(34 * 2048)
    # Find phase mod 34 where fp16 scale values are overwhelmingly small positive finite numbers
    best_phase, best_score = 0, -1
    for phase in range(34):
        sub = probe[phase : phase + 34 * 1000]
        arr = np.frombuffer(sub, dtype=np.uint8).reshape(1000, 34)
        sc = arr[:, :2].copy().view(np.float16).reshape(-1)
        valid = np.isfinite(sc) & (sc > 1e-5) & (sc < 0.1)
        # Also check payload int8 distribution is near-zero centered
        qs = arr[:, 2:].view(np.int8)
        score = int(valid.sum()) * 10 - int(abs(float(qs.mean())) * 100)
        if score > best_score:
            best_score = score
            best_phase = phase
    start = offset + best_phase
    nbytes = n_blocks * 34
    with open(gguf_path, "rb") as f:
        f.seek(start)
        raw = f.read(nbytes)
    return np.frombuffer(raw, dtype=np.uint8).copy()


def generate_real_llama3_kv_cache(seq_len: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
    """Generate real Llama-3.1-8B Layer-0 K and V cache tensors (BF16) on real text tokens."""
    cache_file = CACHE_DIR / f"llama3_l0_kv_seq{seq_len}.npz"
    if cache_file.exists():
        d = np.load(cache_file)
        return d["k_bf16_u16"], d["v_bf16_u16"]

    from transformers import AutoTokenizer
    snap = find_llama3_snap()
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    text = (WORKSPACE / "data" / "source_code.txt").read_text(errors="ignore")
    text += "\n" + (WORKSPACE / "data" / "magnifica_humanitas.txt").read_text(errors="ignore")
    ids = tok.encode(text, add_special_tokens=False)[:seq_len]
    while len(ids) < seq_len:
        ids = (ids + ids)[:seq_len]
    input_ids = torch.tensor(ids, dtype=torch.long)

    embed = load_llama3_tensor("model.embed_tokens.weight")
    ln_w = load_llama3_tensor("model.layers.0.input_layernorm.weight").float()
    k_w = load_llama3_tensor("model.layers.0.self_attn.k_proj.weight")
    v_w = load_llama3_tensor("model.layers.0.self_attn.v_proj.weight")

    with torch.no_grad():
        x = embed[input_ids].float()  # [seq_len, 4096]
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        xn = (x * rms * ln_w).to(torch.bfloat16)
        k = (xn @ k_w.t()).contiguous()  # [seq_len, 1024] BF16 (8 heads x 128)
        v = (xn @ v_w.t()).contiguous()  # [seq_len, 1024] BF16

    k_u16 = k.view(torch.uint16).numpy().copy()
    v_u16 = v.view(torch.uint16).numpy().copy()
    np.savez(cache_file, k_bf16_u16=k_u16, v_bf16_u16=v_u16)
    return k_u16, v_u16


def load_benchmark_suite() -> Dict[str, dict]:
    """Return dictionary of real multi-precision LLM weight & KV-cache tensors.
    Each entry has:
      - 'bytes': np.ndarray (uint8 contiguous)
      - 'shape': tuple (logical matrix shape [rows, cols] in elements, or bytes if packed)
      - 'dtype': str ('bf16', 'fp8_e4m3', 'int8', 'q8_0', 'nvfp4', 'nf4', 'q4_k_m', 'kv_bf16', 'kv_fp8')
      - 'source': str
      - 'scales_bytes': Optional[np.ndarray] (for quantized formats whose scales are stored alongside)
    """
    suite = {}

    # 1. Real Llama-3.1-8B BF16 weights (attn & MLP, early/mid/late layers)
    for key, tname in [
        ("llama3_l0_q_proj_bf16", "model.layers.0.self_attn.q_proj.weight"),
        ("llama3_l15_q_proj_bf16", "model.layers.15.self_attn.q_proj.weight"),
        ("llama3_l15_gate_proj_bf16", "model.layers.15.mlp.gate_proj.weight"),
        ("llama3_l31_o_proj_bf16", "model.layers.31.self_attn.o_proj.weight"),
    ]:
        t = load_llama3_tensor(tname).contiguous()
        u8 = t.view(torch.uint8).numpy().copy()
        suite[key] = {
            "bytes": u8.reshape(-1),
            "u16": t.view(torch.uint16).numpy().copy(),
            "shape": tuple(t.shape),
            "dtype": "bf16",
            "source": f"Llama-3.1-8B/{tname}",
        }

    # 2. Real FP8 E4M3 weights (Qwen3.6 native FP8 + Llama-3.1-8B per-channel FP8)
    qsnap = find_qwen_nvfp4_snap()
    with safe_open(str(qsnap / "model-00001-of-00003.safetensors"), framework="pt", device="cpu") as f:
        t_fp8 = f.get_tensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight").contiguous()
        suite["qwen36_l0_qkv_fp8"] = {
            "bytes": t_fp8.view(torch.uint8).numpy().copy().reshape(-1),
            "matrix_u8": t_fp8.view(torch.uint8).numpy().copy(),
            "shape": tuple(t_fp8.shape),
            "dtype": "fp8_e4m3",
            "source": "Qwen3.6-35B-A3B-NVFP4/layers.0.linear_attn.in_proj_qkv",
        }
        # 4. Real NVFP4 packed expert weights (concatenate 32 experts -> 16 MB packed U8 + 2 MB FP8 scales)
        exp_w, exp_s = [], []
        for e in range(32):
            ew = f.get_tensor(f"model.language_model.layers.0.mlp.experts.{e}.down_proj.weight").contiguous()
            es = f.get_tensor(f"model.language_model.layers.0.mlp.experts.{e}.down_proj.weight_scale").contiguous()
            exp_w.append(ew.numpy())
            exp_s.append(es.view(torch.uint8).numpy())
        nvfp4_w = np.concatenate(exp_w, axis=0)  # [65536, 256] U8 = 16 MB
        nvfp4_s = np.concatenate(exp_s, axis=0)  # [65536, 32] F8_E4M3 = 2 MB
        suite["qwen36_l0_experts_nvfp4"] = {
            "bytes": nvfp4_w.reshape(-1).copy(),
            "matrix_u8": nvfp4_w.copy(),
            "scales_u8": nvfp4_s.copy(),
            "shape": tuple(nvfp4_w.shape),
            "dtype": "nvfp4",
            "source": "Qwen3.6-35B-A3B-NVFP4/layers.0.experts[0:32].down_proj",
        }

    # Llama-3.1-8B Layer 15 q_proj quantized to FP8, INT8, NF4
    l15_q = load_llama3_tensor("model.layers.15.self_attn.q_proj.weight").contiguous()
    fp8_u8, fp8_sc = quantize_per_channel_fp8(l15_q)
    suite["llama3_l15_q_proj_fp8"] = {
        "bytes": fp8_u8.reshape(-1),
        "matrix_u8": fp8_u8,
        "scales_fp16": fp8_sc,
        "shape": tuple(fp8_u8.shape),
        "dtype": "fp8_e4m3",
        "source": "Llama-3.1-8B/l15.q_proj (per-channel FP8 E4M3)",
    }

    int8_u8, int8_sc = quantize_per_channel_int8(l15_q)
    suite["llama3_l15_q_proj_int8"] = {
        "bytes": int8_u8.reshape(-1),
        "matrix_u8": int8_u8,
        "scales_fp16": int8_sc,
        "shape": tuple(int8_u8.shape),
        "dtype": "int8",
        "source": "Llama-3.1-8B/l15.q_proj (per-channel INT8)",
    }

    # Real Qwen3.5-9B Q8_0 GGUF blocks (~16.5 MB = 485000 blocks x 34 bytes)
    q8_blocks = extract_q8_0_gguf_blocks(find_qwen_q8_gguf(), n_blocks=485000)
    suite["qwen35_9b_q8_0_gguf"] = {
        "bytes": q8_blocks,
        "blocks_34b": q8_blocks.reshape(-1, 34),
        "shape": (485000, 34),
        "dtype": "q8_0",
        "source": "Qwen3.5-9B-Base.Q8_0.gguf",
    }

    # Real NF4 (group=64) from Llama-3.1-8B l15 q_proj
    nf4_packed, nf4_sc = quantize_nf4_group64(l15_q)
    suite["llama3_l15_q_proj_nf4"] = {
        "bytes": nf4_packed.reshape(-1),
        "matrix_u8": nf4_packed,
        "scales_fp16": nf4_sc,
        "shape": tuple(nf4_packed.shape),
        "dtype": "nf4",
        "source": "Llama-3.1-8B/l15.q_proj (NF4 group=64)",
    }

    # Real Q4_K_M from workspace
    q4km_path = WORKSPACE / "data" / "real_mem_traces" / "heldout_eval__llm_q4km_llamacpp_256B.bin"
    q4km = np.fromfile(q4km_path, dtype=np.uint8)
    suite["llamacpp_q4km"] = {
        "bytes": q4km,
        "shape": (len(q4km),),
        "dtype": "q4_k_m",
        "source": str(q4km_path.name),
    }

    # 6. Real Llama-3.1-8B KV-Cache (BF16 & FP8)
    k_u16, v_u16 = generate_real_llama3_kv_cache(seq_len=2048)
    suite["llama3_l0_k_cache_bf16"] = {
        "bytes": k_u16.view(np.uint8).reshape(-1).copy(),
        "u16": k_u16,
        "shape": tuple(k_u16.shape),
        "dtype": "kv_bf16",
        "source": "Llama-3.1-8B/l0_K_cache (seq=2048, real text)",
    }
    suite["llama3_l0_v_cache_bf16"] = {
        "bytes": v_u16.view(np.uint8).reshape(-1).copy(),
        "u16": v_u16,
        "shape": tuple(v_u16.shape),
        "dtype": "kv_bf16",
        "source": "Llama-3.1-8B/l0_V_cache (seq=2048, real text)",
    }
    k_fp8, _ = quantize_per_channel_fp8(torch.from_numpy(k_u16).view(torch.bfloat16))
    suite["llama3_l0_k_cache_fp8"] = {
        "bytes": k_fp8.reshape(-1),
        "matrix_u8": k_fp8,
        "shape": tuple(k_fp8.shape),
        "dtype": "kv_fp8",
        "source": "Llama-3.1-8B/l0_K_cache (FP8 E4M3)",
    }
    return suite


def shannon_entropy(arr: np.ndarray, n_syms: Optional[int] = None) -> float:
    """Exact empirical 0-order Shannon entropy H(X) in bits/symbol."""
    flat = arr.reshape(-1)
    if n_syms is None:
        _, cnts = np.unique(flat, return_counts=True)
    else:
        cnts = np.bincount(flat, minlength=n_syms)
        cnts = cnts[cnts > 0]
    p = cnts.astype(np.float64) / flat.size
    return float(-np.sum(p * np.log2(p)))


def conditional_entropy(y: np.ndarray, x: np.ndarray, ny: int, nx: int) -> float:
    """Exact empirical H(Y | X) in bits/symbol."""
    y = y.reshape(-1).astype(np.int64)
    x = x.reshape(-1).astype(np.int64)
    joint = x * ny + y
    j_cnts = np.bincount(joint, minlength=nx * ny).reshape(nx, ny)
    x_cnts = j_cnts.sum(axis=1, keepdims=True)
    mask = j_cnts > 0
    p_xy = j_cnts[mask] / float(y.size)
    p_y_given_x = j_cnts[mask] / np.broadcast_to(x_cnts, j_cnts.shape)[mask]
    return float(-np.sum(p_xy * np.log2(p_y_given_x)))


def run_entropy_forensics(suite: Dict[str, dict]) -> Dict[str, dict]:
    """X-ray information-theoretic analysis of every tensor in the suite."""
    report = {}
    print(f"\n{'Tensor':<28} {'Dtype':<9} {'MB':>6} | {'H(byte)':>7} | {'Format-Split Breakdown & Conditional Entropies'}")
    print("-" * 125)
    for name, item in suite.items():
        raw = item["bytes"]
        dtype = item["dtype"]
        mb = len(raw) / 1e6
        h_byte = shannon_entropy(raw, 256)
        info = {"dtype": dtype, "raw_bytes": int(len(raw)), "H_byte": round(h_byte, 4)}

        if dtype in ("bf16", "kv_bf16"):
            u16 = item["u16"]
            sign = (u16 >> 15) & 1
            exp = (u16 >> 7) & 0xFF
            mant = u16 & 0x7F
            sm = (sign << 7) | mant  # 8-bit sign+mantissa

            h_u16 = shannon_entropy(u16, 65536)
            h_exp = shannon_entropy(exp, 256)
            h_sign = shannon_entropy(sign, 2)
            h_mant = shannon_entropy(mant, 128)
            h_sm = shannon_entropy(sm, 256)
            h_sm_given_exp = conditional_entropy(sm, exp, 256, 256)
            h_exp_row = conditional_entropy(exp[:, 1:], exp[:, :-1], 256, 256)
            h_exp_col = conditional_entropy(exp[1:, :], exp[:-1, :], 256, 256)
            h_sm_row = conditional_entropy(sm[:, 1:], sm[:, :-1], 256, 256)
            h_sm_col = conditional_entropy(sm[1:, :], sm[:-1, :], 256, 256)
            # Per-row (output channel) exponent conditioning
            # Bucket rows by mean exponent (16 buckets)
            row_exp_mean = np.clip(np.round((exp.mean(axis=1) - exp.mean()) * 4 + 8), 0, 15).astype(np.int64)
            row_b = np.broadcast_to(row_exp_mean[:, None], exp.shape)
            h_exp_given_row = conditional_entropy(exp, row_b, 256, 16)

            # Bitplane entropies (16 bits)
            bp_h = [shannon_entropy((u16 >> b) & 1, 2) for b in range(16)]
            # Total 0-order split bits/elem = H(exp) + H(sign) + H(mant)
            split_bpe = h_exp + h_sign + h_mant
            cond_bpe = h_exp + h_sm_given_exp
            info.update({
                "H_u16_bpe": round(h_u16, 4),
                "H_exp": round(h_exp, 4),
                "H_sign": round(h_sign, 4),
                "H_mant": round(h_mant, 4),
                "H_sm_given_exp": round(h_sm_given_exp, 4),
                "H_exp_given_left": round(h_exp_row, 4),
                "H_exp_given_up": round(h_exp_col, 4),
                "H_exp_given_rowbucket": round(h_exp_given_row, 4),
                "H_sm_given_left": round(h_sm_row, 4),
                "H_sm_given_up": round(h_sm_col, 4),
                "split_bpb": round(split_bpe / 2.0, 4),
                "split_ratio": round(16.0 / split_bpe, 4),
                "u16_ratio": round(16.0 / h_u16, 4),
                "bitplane_H": [round(x, 4) for x in bp_h],
            })
            detail = (
                f"H(u16)={h_u16:.3f} ({16/h_u16:.3f}x) | "
                f"H(exp)={h_exp:.3f} H(s)={h_sign:.3f} H(m)={h_mant:.3f} -> {split_bpe:.3f}b/el ({16/split_bpe:.3f}x) | "
                f"H(sm|e)={h_sm_given_exp:.3f} H(e|L)={h_exp_row:.3f} H(e|U)={h_exp_col:.3f} H(e|ch)={h_exp_given_row:.3f}"
            )

        elif dtype in ("fp8_e4m3", "kv_fp8"):
            mat = item["matrix_u8"]
            sign = (mat >> 7) & 1
            exp = (mat >> 3) & 0xF
            mant = mat & 0x7
            h_exp = shannon_entropy(exp, 16)
            h_sign = shannon_entropy(sign, 2)
            h_mant = shannon_entropy(mant, 8)
            h_m_given_e = conditional_entropy(mant, exp, 8, 16)
            h_b_left = conditional_entropy(mat[:, 1:], mat[:, :-1], 256, 256)
            h_b_up = conditional_entropy(mat[1:, :], mat[:-1, :], 256, 256)
            info.update({
                "H_exp4": round(h_exp, 4), "H_sign": round(h_sign, 4), "H_mant3": round(h_mant, 4),
                "H_m_given_e": round(h_m_given_e, 4),
                "H_byte_given_left": round(h_b_left, 4), "H_byte_given_up": round(h_b_up, 4),
                "byte_ratio": round(8.0 / h_byte, 4),
            })
            detail = (
                f"ratio={8/h_byte:.3f}x | H(e4)={h_exp:.3f} H(s)={h_sign:.3f} H(m3)={h_mant:.3f} "
                f"H(m|e)={h_m_given_e:.3f} | H(b|L)={h_b_left:.3f} H(b|U)={h_b_up:.3f}"
            )

        elif dtype == "int8":
            mat = item["matrix_u8"]
            h_b_left = conditional_entropy(mat[:, 1:], mat[:, :-1], 256, 256)
            h_b_up = conditional_entropy(mat[1:, :], mat[:-1, :], 256, 256)
            # Row variance bucket
            signed = mat.view(np.int8).astype(np.float32)
            row_std = signed.std(axis=1)
            q_edges = np.quantile(row_std, np.linspace(0, 1, 17)[1:-1])
            rb = np.digitize(row_std, q_edges)
            h_b_ch = conditional_entropy(mat, np.broadcast_to(rb[:, None], mat.shape), 256, 16)
            info.update({
                "H_byte_given_left": round(h_b_left, 4), "H_byte_given_up": round(h_b_up, 4),
                "H_byte_given_rowstd": round(h_b_ch, 4), "byte_ratio": round(8.0 / h_byte, 4),
            })
            detail = (
                f"ratio={8/h_byte:.3f}x | H(b|L)={h_b_left:.3f} H(b|U)={h_b_up:.3f} H(b|row_std)={h_b_ch:.3f}"
            )

        elif dtype == "q8_0":
            blk = item["blocks_34b"]
            sc_lo = blk[:, 0]
            sc_hi = blk[:, 1]
            qs = blk[:, 2:]
            h_sclo = shannon_entropy(sc_lo, 256)
            h_schi = shannon_entropy(sc_hi, 256)
            h_qs = shannon_entropy(qs, 256)
            h_qs_left = conditional_entropy(qs[:, 1:], qs[:, :-1], 256, 256)
            split_bpb = (h_sclo + h_schi + 32 * h_qs) / 34.0
            info.update({
                "H_sc_lo": round(h_sclo, 4), "H_sc_hi": round(h_schi, 4),
                "H_qs": round(h_qs, 4), "H_qs_given_left": round(h_qs_left, 4),
                "split_bpb": round(split_bpb, 4), "split_ratio": round(8.0 / split_bpb, 4),
            })
            detail = (
                f"split={split_bpb:.3f}bpb ({8/split_bpb:.3f}x) | "
                f"H(sc_lo)={h_sclo:.3f} H(sc_hi)={h_schi:.3f} H(qs)={h_qs:.3f} H(qs|L)={h_qs_left:.3f}"
            )

        elif dtype in ("nvfp4", "nf4"):
            mat = item["matrix_u8"]
            n0 = mat & 0xF
            n1 = (mat >> 4) & 0xF
            nibs = np.stack([n0, n1], axis=-1).reshape(mat.shape[0], -1)
            h_nib = shannon_entropy(nibs, 16)
            h_nib_left = conditional_entropy(nibs[:, 1:], nibs[:, :-1], 16, 16)
            h_nib_up = conditional_entropy(nibs[1:, :], nibs[:-1, :], 16, 16)
            extra = ""
            if "scales_u8" in item:
                h_sc = shannon_entropy(item["scales_u8"], 256)
                info["H_scales_fp8"] = round(h_sc, 4)
                extra = f" | H(fp8_scales)={h_sc:.3f} ({8/h_sc:.2f}x)"
            info.update({
                "H_nibble": round(h_nib, 4), "H_nib_given_left": round(h_nib_left, 4),
                "H_nib_given_up": round(h_nib_up, 4),
                "nib_ratio": round(4.0 / h_nib, 4), "byte_ratio": round(8.0 / h_byte, 4),
            })
            detail = (
                f"byte_ratio={8/h_byte:.3f}x | H(nib)={h_nib:.3f}/4b ({4/h_nib:.3f}x) "
                f"H(nib|L)={h_nib_left:.3f} H(nib|U)={h_nib_up:.3f}{extra}"
            )

        else:  # q4_k_m
            n0 = raw & 0xF
            n1 = (raw >> 4) & 0xF
            nibs = np.concatenate([n0, n1])
            h_nib = shannon_entropy(nibs, 16)
            info.update({"H_nibble": round(h_nib, 4), "byte_ratio": round(8.0 / h_byte, 4)})
            detail = f"byte_ratio={8/h_byte:.3f}x | H(nib)={h_nib:.3f}/4b"

        report[name] = info
        print(f"{name:<28} {dtype:<9} {mb:6.2f} | {h_byte:7.4f} | {detail}")

    out_path = RESULTS_DIR / "gpu_vram_compression_forensics.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved forensics -> {out_path}")
    return report


if __name__ == "__main__":
    suite = load_benchmark_suite()
    run_entropy_forensics(suite)
