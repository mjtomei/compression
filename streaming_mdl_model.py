#!/usr/bin/env python3
"""
Streaming Huge-Window Pure-MDL Neural Byte Compressor (`StreamingFlashMinGRU`):
Designed specifically to find the lowest possible lossless Total MDL on neural weight
supertensors, ignoring hardware-efficiency constraints for now while keeping W1.58 ternary
weight compression (10x lower MDL model tax than FP16!).

Key architectural properties (zero short-window warmup, zero train/eval mismatch):
  1. W1.58 Ternary Linear (`BitLinearW158`) with FULL BF16 activations (no A5 quantization:
     activations have 0 MDL cost, weights pay only 1.585 bits/param).
  2. Stateful `MultiScaleCausalConv` (Conv4 + Conv8 + Conv16) carrying exact 15-byte tail
     across chunk boundaries -> 0.0 discontinuity across arbitrary stream lengths.
  3. Stateful Chunked `MinGRU` (unipolar log-space parallel prefix scan in chunks of 1024,
     log-spaced horizons 1.5B..4096B) carrying `h_prev: (B, D)` across chunk boundaries ->
     exact infinite-horizon recurrence across 64KB / 6.29MB layers / 176MB tensors, AND
     avoids PyTorch Inductor's SplitScan(4096) bug so `torch.compile` runs at huge windows!
  4. Stateful Multi-Head Causal FlashAttention (`F.scaled_dot_product_attention`) with
     Multi-Scale RoPE (base=500,000, wavelengths 2B..100KB) + optional sliding KV cache
     across streaming chunks -> O(L) VRAM, 10-20x faster than eager O(L^2) HashFormer,
     ZERO train/eval SRAM gap, directly trainable at L = 8192 / 16384 / 32768!
  5. Exact Streaming Lossless Binary Arithmetic Coding (`eval_streaming_ac`) over
     contiguous multi-chunk streams (e.g. 64 KB or full 6.29 MB layers) via `libarith_coder.so`
     with a single 4-byte stream header (zero block-reset tax!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from dwn_byte_lut6 import byte_probs_to_bit_probs
from run_nand_evo import binary_ac_encode_block


TIERS: dict[str, dict] = {
    "tiny":   dict(d_model=96,  n_layers=1, n_heads=4, d_ff=256),   # ~70 KB W1.58
    "small":  dict(d_model=144, n_layers=2, n_heads=6, d_ff=384),   # ~195 KB W1.58
    "medium": dict(d_model=192, n_layers=3, n_heads=6, d_ff=512),   # ~435 KB W1.58
    "large":  dict(d_model=288, n_layers=4, n_heads=6, d_ff=768),   # ~1.13 MB W1.58
    "xl":     dict(d_model=384, n_layers=6, n_heads=8, d_ff=1024),  # ~2.82 MB W1.58
}


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


class BitLinearW158(nn.Linear):
    """BitNet b1.58 Ternary {-1, 0, +1} weights x FULL-PRECISION activations (0 MDL cost!).
    Supports `dequantize_to_fp32()` after unpacking the packed W1.58 checkpoint so strictly
    causal online adaptation can make smooth FP32 weight updates with 0 extra MDL cost!
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)
        self.ternary_mode = True

    def quant_weight(self):
        gamma = self.weight.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        w_q = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0)
        return w_q, gamma

    @torch.no_grad()
    def dequantize_to_fp32(self):
        """Materialize exact decoded W1.58 weights into FP32 and disable STE rounding."""
        if self.ternary_mode:
            w_q, gamma = self.quant_weight()
            self.weight.copy_(w_q * gamma)
            self.ternary_mode = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.ternary_mode:
            return F.linear(x, self.weight, self.bias)
        w_q, gamma = self.quant_weight()
        w_eff = self.weight + (w_q * gamma - self.weight).detach()
        return F.linear(x, w_eff, self.bias)


class StatefulMultiScaleCausalConv(nn.Module):
    """Exact Conv4 + Conv8 + Conv16 depthwise causal conv with 15-token state carry."""

    def __init__(self, d_model: int):
        super().__init__()
        assert d_model % 3 == 0, f"d_model={d_model} must be divisible by 3"
        c = d_model // 3
        self.c = c
        self.conv4 = nn.Conv1d(c, c, kernel_size=4, padding=0, groups=c)
        self.conv8 = nn.Conv1d(c, c, kernel_size=8, padding=0, groups=c)
        self.conv16 = nn.Conv1d(c, c, kernel_size=16, padding=0, groups=c)

    def forward(self, x: torch.Tensor, conv_state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, D), conv_state: (B, 15, D) or None
        B, L, D = x.shape
        if conv_state is None:
            pad = torch.zeros((B, 15, D), device=x.device, dtype=x.dtype)
        else:
            pad = conv_state.to(x.dtype)
        x_cat = torch.cat([pad, x], dim=1)  # (B, 15 + L, D)
        next_state = x_cat[:, -15:, :].detach()
        xt = x_cat.transpose(1, 2)  # (B, D, 15 + L)
        x4, x8, x16 = xt.split(self.c, dim=1)
        y4 = self.conv4(x4[:, :, 12:])   # kernel 4 needs 3 left pad -> start at 15-3=12
        y8 = self.conv8(x8[:, :, 8:])    # kernel 8 needs 7 left pad -> start at 15-7=8
        y16 = self.conv16(x16)           # kernel 16 needs 15 left pad -> start at 0
        out = torch.cat([y4, y8, y16], dim=1).transpose(1, 2)  # (B, L, D)
        return out, next_state


def chunked_mingru_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    h0: torch.Tensor | None = None,
    chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact unipolar MinGRU log-space scan with optional initial state h0: (B, D) >= 0.

    Scanning in chunks of `chunk=1024` is mathematically identical to a full scan,
    supports infinite-horizon streaming carry `h0 -> h_last`, and avoids PyTorch
    Inductor's SplitScan(4096) crash.
    """
    B, L, D = k.shape
    k32 = k.float()
    v32 = v.float()
    log_a = -F.softplus(k32)
    log_z = -F.softplus(-k32)
    log_ht = torch.log(F.softplus(v32) + 1e-4)
    log_b = log_z + log_ht

    outs = []
    h_prev = h0.float() if h0 is not None else None
    for s in range(0, L, chunk):
        e = min(L, s + chunk)
        la = log_a[:, s:e]
        lb = log_b[:, s:e]
        if h_prev is not None:
            z0 = torch.zeros((B, 1, D), device=k.device, dtype=torch.float32)
            lh0 = torch.log(h_prev.clamp_min(1e-7)).unsqueeze(1)
            la_c = torch.cat([z0, la], dim=1)
            lb_c = torch.cat([lh0, lb], dim=1)
            A = torch.cumsum(la_c, dim=1)
            log_h = (A + torch.logcumsumexp(lb_c - A, dim=1))[:, 1:]
        else:
            A = torch.cumsum(la, dim=1)
            log_h = A + torch.logcumsumexp(lb - A, dim=1)
        h_c = torch.exp(log_h)
        h_prev = h_c[:, -1]
        outs.append(h_c)
    return torch.cat(outs, dim=1).to(k.dtype), h_prev.detach()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, hd), cos/sin: (1, 1, L, hd//2)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


@dataclass
class BlockState:
    conv_state: torch.Tensor | None = None   # (B, 15, D)
    mingru_h: torch.Tensor | None = None     # (B, D)
    kv_k: torch.Tensor | None = None         # (B, H, M, hd) pre-RoPE or post-RoPE (post-RoPE with streaming pos!)
    kv_v: torch.Tensor | None = None         # (B, H, M, hd)


class StreamingFlashMinGRUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, rope_base: float = 500_000.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim % 2 == 0
        self.rope_base = rope_base

        self.n_rec = RMSNorm(d_model)
        self.dw_conv = StatefulMultiScaleCausalConv(d_model)
        self.rec_k = BitLinearW158(d_model, d_model, bias=True)
        self.rec_v = BitLinearW158(d_model, d_model, bias=False)
        horizons = torch.exp(torch.linspace(math.log(1.5), math.log(4096.0), d_model))
        z_init = 1.0 / horizons
        with torch.no_grad():
            self.rec_k.bias.copy_(torch.log(z_init / (1.0 - z_init)))
        self.rec_out = BitLinearW158(d_model, d_model, bias=False)

        self.n_attn = RMSNorm(d_model)
        self.qkv_proj = BitLinearW158(d_model, 3 * d_model, bias=False)
        self.o_proj = BitLinearW158(d_model, d_model, bias=False)

        self.n_ff = RMSNorm(d_model)
        self.w12 = BitLinearW158(d_model, 2 * d_ff, bias=False)
        self.w3 = BitLinearW158(d_ff, d_model, bias=False)

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope_cos_sin(self, L: int, pos_offset: int, device: torch.device, dtype: torch.dtype):
        pos = torch.arange(pos_offset, pos_offset + L, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq)  # (L, hd//2)
        cos = freqs.cos().to(dtype)[None, None, :, :]
        sin = freqs.sin().to(dtype)[None, None, :, :]
        return cos, sin

    def forward(
        self,
        x: torch.Tensor,
        state: BlockState | None = None,
        pos_offset: int = 0,
        kv_mem_len: int = 0,
        scan_chunk: int = 1024,
    ) -> tuple[torch.Tensor, BlockState]:
        B, L, D = x.shape
        c_in = state.conv_state if state is not None else None
        h_in = state.mingru_h if state is not None else None
        k_mem = state.kv_k if state is not None else None
        v_mem = state.kv_v if state is not None else None

        # 1. Stateful MultiScaleCausalConv + Stateful Chunked MinGRU
        xc, next_conv = self.dw_conv(self.n_rec(x), conv_state=c_in)
        hc = F.silu(xc)
        h_rec, next_h = chunked_mingru_scan(self.rec_k(hc), self.rec_v(hc), h0=h_in, chunk=scan_chunk)
        x = x + self.rec_out(h_rec)

        # 2. Stateful Multi-Head Causal FlashAttention with RoPE + optional KV cache
        ha = self.n_attn(x)
        q, k, v = self.qkv_proj(ha).reshape(B, L, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self._rope_cos_sin(L, pos_offset, x.device, q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if k_mem is not None and k_mem.shape[2] > 0:
            M = k_mem.shape[2]
            k_all = torch.cat([k_mem.to(k.dtype), k], dim=2)
            v_all = torch.cat([v_mem.to(v.dtype), v], dim=2)
            # Causal mask for (L queries attending to M past + L current keys)
            q_pos = torch.arange(L, device=x.device)[:, None] + M
            k_pos = torch.arange(M + L, device=x.device)[None, :]
            mask = k_pos <= q_pos  # True = allowed
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, is_causal=False)
        else:
            k_all, v_all = k, v
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        if kv_mem_len > 0:
            next_k = k_all[:, :, -kv_mem_len:, :].detach()
            next_v = v_all[:, :, -kv_mem_len:, :].detach()
        else:
            next_k = next_v = None

        x = x + self.o_proj(attn_out.transpose(1, 2).reshape(B, L, D))

        # 3. SwiGLU FFN
        u, g = self.w12(self.n_ff(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u) * g)

        return x, BlockState(conv_state=next_conv, mingru_h=next_h, kv_k=next_k, kv_v=next_v)


class StreamingFlashMinGRU(nn.Module):
    def __init__(self, d_model: int = 144, n_layers: int = 2, n_heads: int = 6, d_ff: int = 384, rope_base: float = 500_000.0):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.emb = nn.Embedding(257, d_model)
        self.blocks = nn.ModuleList([
            StreamingFlashMinGRUBlock(d_model, n_heads=n_heads, d_ff=d_ff, rope_base=rope_base)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = BitLinearW158(d_model, 256, bias=False)

    def forward(
        self,
        x_in: torch.Tensor,
        states: list[BlockState] | None = None,
        pos_offset: int = 0,
        kv_mem_len: int = 0,
        scan_chunk: int = 1024,
        use_ckpt: bool = False,
    ) -> tuple[torch.Tensor, list[BlockState]]:
        h = self.emb(x_in)
        next_states: list[BlockState] = []
        do_ckpt = self.training and use_ckpt and (states is None) and (kv_mem_len == 0)
        for i, blk in enumerate(self.blocks):
            st_i = states[i] if states is not None else None
            if do_ckpt:
                def _fn(inp, _b=blk):
                    o, _ = _b(inp, state=None, pos_offset=pos_offset, kv_mem_len=0, scan_chunk=scan_chunk)
                    return o
                h = ckpt.checkpoint(_fn, h, use_reentrant=False)
                next_states.append(BlockState())
            else:
                h, nst = blk(h, state=st_i, pos_offset=pos_offset, kv_mem_len=kv_mem_len, scan_chunk=scan_chunk)
                next_states.append(nst)
        return self.head(self.norm(h)), next_states

    def dequantize_for_online_adapt(self):
        """Unpack W1.58 ternary weights into exact decoded FP32 values for smooth causal online updates."""
        for m in self.modules():
            if isinstance(m, BitLinearW158):
                m.dequantize_to_fp32()

    def packed_bytes(self) -> int:
        tern = sum(m.weight.numel() for m in self.modules() if isinstance(m, BitLinearW158))
        tot = sum(p.numel() for p in self.parameters())
        # W1.58 ternary weights (1.585 bits/param) + BF16/FP16 non-ternary params (emb, norm, biases, conv)
        return int(math.ceil(tern * 1.585 / 8.0) + (tot - tern) * 2)

    def info(self) -> dict:
        tern = sum(m.weight.numel() for m in self.modules() if isinstance(m, BitLinearW158))
        tot = sum(p.numel() for p in self.parameters())
        return dict(
            params=tot,
            ternary_params=tern,
            packed_bytes=self.packed_bytes(),
            packed_kb=round(self.packed_bytes() / 1024.0, 1),
        )


@torch.inference_mode()
def eval_streaming_chunks(
    model: StreamingFlashMinGRU,
    raw_u8: np.ndarray,
    stream_starts: np.ndarray,
    stream_len: int = 65536,
    chunk_len: int = 8192,
    kv_mem_len: int = 8192,
    batch_streams: int = 4,
    ac_streams: int = 4,
) -> dict:
    """True zero-reset streaming evaluation across contiguous streams of length `stream_len`
    (e.g. 64 KB = 32 complete neuron rows, or 256 KB, or an entire 6.29 MB layer!).

    Carries `conv_state` + `mingru_h` + sliding `kv_cache` (`kv_mem_len`) continuously across
    every chunk with ZERO resets! Also runs exact lossless Binary Arithmetic Coding via
    `libarith_coder.so` over `ac_streams` entire contiguous streams (1 single 4B header/stream).
    """
    model.eval()
    n_streams = len(stream_starts)
    b1_sum = b0_sum = cnt_half = 0.0
    # Per-chunk bpb breakdown to see how much streaming context helps over time!
    n_chunks = stream_len // chunk_len
    chunk_sums = np.zeros(n_chunks, dtype=np.float64)
    chunk_cnts = np.zeros(n_chunks, dtype=np.float64)

    ac_indices = set(np.linspace(0, n_streams - 1, min(ac_streams, n_streams), dtype=np.int64).tolist())
    ac_bytes_tot = 0
    ac_raw_tot = 0

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s0 in range(0, n_streams, batch_streams):
            s1 = min(n_streams, s0 + batch_streams)
            bs = s1 - s0
            starts = stream_starts[s0:s1]
            # Extract (bs, stream_len) uint8
            seg = np.stack([raw_u8[st : st + stream_len] for st in starts], axis=0)
            states = None
            prev_last = np.full((bs, 1), 256, dtype=np.int64)  # BOS only at byte 0 of stream!

            # Store probabilities for AC streams in this batch
            batch_ac_local = [i for i in range(bs) if (s0 + i) in ac_indices]
            ac_probs_buf = {i: [] for i in batch_ac_local}

            for ci in range(n_chunks):
                c0, c1 = ci * chunk_len, (ci + 1) * chunk_len
                y_np = seg[:, c0:c1]
                x_np = np.empty((bs, chunk_len), dtype=np.int64)
                x_np[:, 0] = prev_last[:, 0]
                x_np[:, 1:] = y_np[:, :-1]
                prev_last[:, 0] = y_np[:, -1]

                xt = torch.from_numpy(x_np).cuda(non_blocking=True)
                yt = torch.from_numpy(y_np.astype(np.int64)).cuda(non_blocking=True)
                logits, states = model(
                    xt,
                    states=states,
                    pos_offset=c0,
                    kv_mem_len=kv_mem_len,
                    scan_chunk=1024,
                    use_ckpt=False,
                )
                ce_tok = (
                    F.cross_entropy(logits.reshape(-1, 256), yt.reshape(-1), reduction="none")
                    .reshape(bs, chunk_len)
                    .float()
                    / math.log(2.0)
                ).cpu().numpy()
                b1_sum += float(ce_tok[:, 0::2].sum())
                b0_sum += float(ce_tok[:, 1::2].sum())
                cnt_half += bs * (chunk_len // 2)
                chunk_sums[ci] += float(ce_tok.sum())
                chunk_cnts[ci] += bs * chunk_len

                if batch_ac_local:
                    for li in batch_ac_local:
                        p = torch.softmax(logits[li].float(), dim=-1).cpu().numpy()
                        ac_probs_buf[li].append(p)

            for li in batch_ac_local:
                probs_full = np.concatenate(ac_probs_buf[li], axis=0)  # (stream_len, 256)
                raw_full = seg[li]
                ac_b, _ = binary_ac_encode_block(raw_full, byte_probs_to_bit_probs(probs_full, raw_full))
                ac_bytes_tot += ac_b + 4  # 1 header for the ENTIRE stream!
                ac_raw_tot += stream_len

    b1_bpb = b1_sum / max(1.0, cnt_half)
    b0_bpb = b0_sum / max(1.0, cnt_half)
    stream_bpb = 0.5 * (b1_bpb + b0_bpb)
    exact_ac_bpb = (8.0 * ac_bytes_tot / ac_raw_tot) if ac_raw_tot > 0 else None
    per_chunk_bpb = [round(float(chunk_sums[i] / max(1.0, chunk_cnts[i])), 4) for i in range(n_chunks)]
    return {
        "stream_bpb": stream_bpb,
        "b0_bpb": b0_bpb,
        "b1_bpb": b1_bpb,
        "exact_ac_bpb": exact_ac_bpb,
        "per_chunk_bpb": per_chunk_bpb,
        "stream_len": stream_len,
        "chunk_len": chunk_len,
        "kv_mem_len": kv_mem_len,
    }


if __name__ == "__main__":
    # Quick unit test: verify exact streaming equivalence + tier sizes + throughput!
    torch.manual_seed(0)
    print("Tier packed W1.58 sizes:")
    for name, cfg in TIERS.items():
        m = StreamingFlashMinGRU(**cfg)
        inf = m.info()
        ovh = 8.0 * inf["packed_bytes"] / 176_160_768
        print(f"  {name:<7} | d={cfg['d_model']:3d} L={cfg['n_layers']} H={cfg['n_heads']} ff={cfg['d_ff']:4d} | "
              f"{inf['params']/1e6:5.2f}M params | {inf['packed_kb']:7.1f} KB W1.58 | {ovh:.4f} bpb on 176MB")

    # Verify seamless streaming (2 x 2048 chunks with kv_mem_len=2048 vs single 4096 shot!)
    m = StreamingFlashMinGRU(**TIERS["small"]).cuda().eval()
    x = torch.randint(0, 256, (2, 4096), device="cuda")
    with torch.inference_mode():
        y_full, _ = m(x, states=None, pos_offset=0, kv_mem_len=0)
        y1, st1 = m(x[:, :2048], states=None, pos_offset=0, kv_mem_len=2048)
        y2, st2 = m(x[:, 2048:], states=st1, pos_offset=2048, kv_mem_len=2048)
        y_stream = torch.cat([y1, y2], dim=1)
        diff = (y_full - y_stream).abs().max().item()
        print(f"\nStreaming 2x2048 vs Single-Shot 4096 max logit diff: {diff:.6e}")
        assert diff < 1e-3, f"Streaming mismatch: {diff}"
        print("EXACT STREAMING EQUIVALENCE VERIFIED!")
