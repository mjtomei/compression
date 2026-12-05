#!/usr/bin/env python3
"""Strict-Lean Real-7nm HBM3E PHY Pure In-Order Dense (E=1) 5-Arm Shootout!

Directive from `%408` following the real-7nm 1 TB/s hardware audit (eliminating the 25 KB/stream Copy4H
SRAM and 112-181 KB/lane SSD input/hi_to_lo ROMs):
  - STRICT LEAN FRONT-END (<= 3.0 KB/lane total ROM @ 4-bit!):
      (a) Keep `nb_emb` (257 x d_nb, ~0.8-1.0 KB @ 4b) + ALL 16 zero-SRAM local wire-gather predictors
          (10 recent bytes up to -32, 0x00/0xFF, 4 linear stride extrapolations).
      (b) DROP all wide 513 x d_in `bi_emb/tri_emb` & 257 x d_in `wd2/4/8_emb` ROMs!
      (c) Replace 4096x16 `hi_to_lo_lut` with FACTORED 256x16 `nn.Embedding(16*16, 16)` indexed by
          `(prev_hi_nibble << 4) | cur_hi_nibble` (~2.0 KB @ 4-bit instead of 96 KB!).
  - 5 Pure-Dense Arms (E=1, sp65, ShiftOnly, c32_lambda=0.0, lr=1.5e-3, 1000 MB real corpus):
      1. `U0_K1_Lean`:        48x96 -> 96x48              (1L,  9.2K, K=1, copy=OFF, head=48)
      2. `U0_K2_Lean`:        48x96 -> 96x96              (1L, 13.8K, K=2 Indep, copy=OFF, head=2x48)
      3. `U1_K2_Lean`:        64x128 -> 128x96            (1L, 20.5K, K=2 Indep, copy=OFF, head=2x48)
      4. `U2_K2_2L_Lean`:     48x96 -> 96x96 -> 96x96     (2L, 23.0K, K=2 Indep, copy=OFF, head=2x48)
      5. `U2_K2_2L_TinyCopy`: 48x96 -> 96x96 -> 96x104    (2L, 23.8K, K=2 Indep + TinyCopy: ngrams=(2,4),
                                                           key_bits=5 [32 slots], ways=2 -> 4 preds/B, ~0.38 KB/stream!)

Evaluates all 5 arms bit-exact on all 29 real files (4KB AC + 512B/256B/128B + Modern-7 breakdown),
exports real `sp65` ternary `.npz` packs to `results/hbm_phy_7nm_lean_npz/`, and saves results to
`results/hbm_phy_7nm_lean_dense_results.json`.
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_ternary_bench import DATA_DIR, RESULTS_DIR
from hbm_moe_models import (
    StackedBitLinearMoE,
    _signoff_7nm_energy_and_area,
    collect_29_files,
    make_norm,
    nibble_probs_to_bit_probs,
    set_weight_sparsity,
)
from run_nand_evo import binary_ac_encode_block
from train_hbm_phy_7nm_u0_vs_u1k2 import compute_copy_lru_k2
from train_v3_canonical import compute_copy_lru


class LeanWireGatherDense(nn.Module):
    """Strict-Lean (<=3 KB/lane ROM) Pure In-Order Dense (E=1) HBM3E PHY Compressor (K=1 or K=2, 1L or 2L)."""

    TAPS_8 = (1, 2, 3, 4, 6, 8, 12, 16)
    LOCAL_OFFS_0 = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)  # relative to pos (all <= pos-1)
    LOCAL_OFFS_1 = (2, 3, 4, 5, 7, 9, 13, 17, 25, 33)  # relative to 2t+1 (all <= 2t-1!)

    def __init__(
        self,
        n_taps: int = 8,
        d_nb: int = 6,
        hidden_dims: tuple[int, ...] = (96,),
        k_bytes: int = 1,
        use_tiny_copy: bool = False,
        copy_ngrams: tuple[int, ...] = (2, 4),
        copy_key_bits: int = 5,
        copy_ways: int = 2,
        shift_only: bool = True,
        shift_norm: bool | None = None,
        shift_rescale: bool | None = None,
    ):
        super().__init__()
        assert k_bytes in (1, 2)
        self.taps = self.TAPS_8
        self.n_taps = len(self.taps)
        self.d_nb = d_nb
        self.d_in = self.n_taps * d_nb
        self.hidden_dims = tuple(hidden_dims)
        self.k_bytes = k_bytes
        self.n_experts = 1
        self.use_tiny_copy = use_tiny_copy
        self.copy_ngrams = tuple(copy_ngrams)
        self.copy_key_bits = copy_key_bits
        self.copy_ways = copy_ways
        self.n_copy_preds = (len(self.copy_ngrams) * copy_ways) if use_tiny_copy else 0
        self.shift_norm = shift_only if shift_norm is None else bool(shift_norm)
        self.shift_rescale = shift_only if shift_rescale is None else bool(shift_rescale)
        self.shift_only = bool(self.shift_norm and self.shift_rescale)

        # Lean ROM #1: ONLY `nb_emb` (257 x d_nb -> ~0.77-1.54 KB @ 4-bit! ZERO wide bi/tri/wd ROMs!)
        self.nb_emb = nn.Embedding(257, d_nb)
        nn.init.normal_(self.nb_emb.weight, std=0.05)

        self.n_in = make_norm(self.d_in, shift_only=self.shift_norm)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        prev_d = self.d_in
        for hd in self.hidden_dims:
            self.layers.append(StackedBitLinearMoE(1, prev_d, hd, act_bits=4, shift_only=self.shift_rescale))
            self.norms.append(make_norm(hd, shift_only=self.shift_norm))
            prev_d = hd

        # Per-byte head dim: 16 (hi) + 16 (lo) + 16 (g_loc) + n_copy_preds (0 or 4) = 48 or 52!
        self.per_byte_out = 48 + self.n_copy_preds
        self.out_dim = self.per_byte_out * k_bytes
        self.head = StackedBitLinearMoE(1, prev_d, self.out_dim, act_bits=4, shift_only=self.shift_rescale)

        # Lean ROM #2: FACTORED 256x16 `hi_to_lo_lut` indexed by `(prev_hi_nibble << 4) | cur_hi_nibble`
        # (~2.0 KB total @ 4-bit instead of 96 KB!)
        self.hi_to_lo_lut0 = nn.Embedding(16 * 16, 16)
        nn.init.zeros_(self.hi_to_lo_lut0.weight)
        if k_bytes == 2:
            self.hi_to_lo_lut1 = nn.Embedding(16 * 16, 16)
            nn.init.zeros_(self.hi_to_lo_lut1.weight)
        else:
            self.hi_to_lo_lut1 = None

    @staticmethod
    def _gather_causal(raw_bytes: torch.Tensor, stride: int, offset: int, fill: int = 256) -> torch.Tensor:
        """Return byte at `stride * t - offset` for `t = 0 .. (L // stride) - 1` (`offset >= 1` => strictly causal!)."""
        B, L = raw_bytes.shape
        T = L // stride
        idx = torch.arange(0, L, stride, device=raw_bytes.device) - offset
        valid = idx >= 0
        gathered = raw_bytes[:, idx.clamp(min=0)]
        return torch.where(valid.unsqueeze(0), gathered, torch.full((B, T), fill, dtype=raw_bytes.dtype, device=raw_bytes.device))

    def _apply_nibble_head(
        self,
        head_out: torch.Tensor,  # [B, T, 48 or 52]
        y_byte: torch.Tensor,    # [B, T]
        prev_hi: torch.Tensor,   # [B, T] in 0..15 (strictly causal <= pos-1!)
        lc_byte: torch.Tensor,   # [B, T, 16]
        lc_val: torch.Tensor,    # [B, T, 16]
        hi_to_lo_lut: nn.Embedding,
        cp_byte: torch.Tensor | None = None,
        cp_hit: torch.Tensor | None = None,
    ):
        y_hi = (y_byte >> 4).clamp(0, 15)
        l_hi = head_out[..., :16].float()
        l_lo = head_out[..., 16:32].float() + hi_to_lo_lut((prev_hi << 4) | y_hi).float()
        g_loc = F.softplus(head_out[..., 32:48].float())

        lc_hi, lc_lo = (lc_byte >> 4).clamp(0, 15), (lc_byte & 0xF).clamp(0, 15)
        l_hi = l_hi.scatter_add(-1, lc_hi, g_loc * lc_val)
        l_lo = l_lo.scatter_add(-1, lc_lo, g_loc * lc_val * (lc_hi == y_hi.unsqueeze(-1)).float())

        if self.use_tiny_copy and cp_byte is not None and cp_hit is not None:
            g_cp = F.softplus(head_out[..., 48 : 48 + self.n_copy_preds].float())
            cp_hi, cp_lo = (cp_byte >> 4).clamp(0, 15), (cp_byte & 0xF).clamp(0, 15)
            l_hi = l_hi.scatter_add(-1, cp_hi, g_cp * cp_hit)
            l_lo = l_lo.scatter_add(-1, cp_lo, g_cp * cp_hit * (cp_hi == y_hi.unsqueeze(-1)).float())
        return l_hi, l_lo

    def forward(
        self,
        raw_bytes: torch.Tensor,
        copy_precomp: tuple | None = None,
        collect_stats: bool = False,
    ):
        B, L = raw_bytes.shape
        S = self.k_bytes
        assert L % S == 0
        exp_idx = torch.zeros(B, dtype=torch.long, device=raw_bytes.device)

        # Strictly causal wire-gather: taps at `S*t - d` (all d >= 1 -> strictly < S*t!)
        h = torch.cat([self.nb_emb(self._gather_causal(raw_bytes, S, d, 256)) for d in self.taps], dim=-1)
        u = self.n_in(h)

        act_zeros = []
        for li, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            u_next = norm(F.relu(layer(u, exp_idx)).square())
            # Residual skip on 2nd hidden layer if dims match (zero extra MACs!)
            if li > 0 and u_next.shape[-1] == u.shape[-1]:
                u = u + u_next
            else:
                u = u_next
            if collect_stats:
                with torch.no_grad():
                    uf = u_next.float()
                    sc = uf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 7.0
                    q = torch.round(uf / sc).clamp(-7, 7)
                    act_zeros.append(float((q == 0).float().mean().item() * 100.0))

        out = self.head(u, exp_idx)  # [B, T, out_dim]

        x1 = self._gather_causal(raw_bytes, S, 1, 256)
        x1c = x1.clamp(0, 255)
        prev_hi = torch.where(x1 < 256, (x1c >> 4).clamp(0, 15), torch.zeros_like(x1c))

        # 16 zero-SRAM local + stride-extrap predictors for Byte 0 (`S*t`)
        lc0_b = [self._gather_causal(raw_bytes, S, d, 0).clamp(0, 255) for d in self.LOCAL_OFFS_0]
        lc0_v = [(self._gather_causal(raw_bytes, S, d, 256) < 256).float() for d in self.LOCAL_OFFS_0]
        lc0_b.extend([torch.zeros_like(x1c), torch.full_like(x1c, 255)])
        lc0_v.extend([torch.ones_like(x1c, dtype=torch.float32), torch.ones_like(x1c, dtype=torch.float32)])
        for st in (1, 2, 4, 8):
            xs = self._gather_causal(raw_bytes, S, st, 256)
            x2s = self._gather_causal(raw_bytes, S, 2 * st, 256)
            lc0_b.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
            lc0_v.append(((xs < 256) & (x2s < 256)).float())
        lc0_byte, lc0_val = torch.stack(lc0_b, dim=-1), torch.stack(lc0_v, dim=-1)

        if S == 1:
            cp0_b = cp0_h = None
            if self.use_tiny_copy:
                if copy_precomp is None:
                    x_in = torch.empty((B, L), dtype=torch.long, device=raw_bytes.device)
                    x_in[:, 0] = 256
                    x_in[:, 1:] = raw_bytes[:, :-1]
                    cp0_b, cp0_h = compute_copy_lru(
                        x_in, ngrams=self.copy_ngrams, copy_key_bits=self.copy_key_bits, copy_ways=self.copy_ways,
                    )
                else:
                    cp0_b, cp0_h = copy_precomp
            l_hi, l_lo = self._apply_nibble_head(
                out, raw_bytes, prev_hi, lc0_byte, lc0_val, self.hi_to_lo_lut0, cp0_b, cp0_h,
            )
            preds = (l_hi, l_lo)
            if collect_stats and self.use_tiny_copy and cp0_h is not None:
                copy_hit_pct = float((cp0_h.sum(dim=-1) > 0).float().mean().item() * 100.0)
            else:
                copy_hit_pct = 0.0
        else:
            cp0_b = cp0_h = cp1_b = cp1_h = None
            if self.use_tiny_copy:
                if copy_precomp is None:
                    cp0_b, cp0_h, cp1_b, cp1_h = compute_copy_lru_k2(
                        raw_bytes, ngrams=self.copy_ngrams, copy_key_bits=self.copy_key_bits, copy_ways=self.copy_ways,
                    )
                else:
                    cp0_b, cp0_h, cp1_b, cp1_h = copy_precomp

            y0 = raw_bytes[:, 0::2]
            y1 = raw_bytes[:, 1::2]
            pbo = self.per_byte_out
            l0_hi, l0_lo = self._apply_nibble_head(
                out[..., :pbo], y0, prev_hi, lc0_byte, lc0_val, self.hi_to_lo_lut0, cp0_b, cp0_h,
            )

            # 16 strictly-causal zero-SRAM local + stride-extrap predictors for Byte 1 (`2t+1`, all <= 2t-1!)
            lc1_b = [self._gather_causal(raw_bytes, 2, d - 1, 0).clamp(0, 255) for d in self.LOCAL_OFFS_1]
            lc1_v = [(self._gather_causal(raw_bytes, 2, d - 1, 256) < 256).float() for d in self.LOCAL_OFFS_1]
            lc1_b.extend([torch.zeros_like(x1c), torch.full_like(x1c, 255)])
            lc1_v.extend([torch.ones_like(x1c, dtype=torch.float32), torch.ones_like(x1c, dtype=torch.float32)])
            for st in (2, 4, 8, 16):
                xs = self._gather_causal(raw_bytes, 2, st - 1, 256)
                x2s = self._gather_causal(raw_bytes, 2, 2 * st - 1, 256)
                lc1_b.append((2 * xs.clamp(0, 255) - x2s.clamp(0, 255)) & 255)
                lc1_v.append(((xs < 256) & (x2s < 256)).float())
            lc1_byte, lc1_val = torch.stack(lc1_b, dim=-1), torch.stack(lc1_v, dim=-1)

            l1_hi, l1_lo = self._apply_nibble_head(
                out[..., pbo : 2 * pbo], y1, prev_hi, lc1_byte, lc1_val, self.hi_to_lo_lut1, cp1_b, cp1_h,
            )
            preds = (l0_hi, l0_lo, l1_hi, l1_lo)
            if collect_stats and self.use_tiny_copy and cp0_h is not None:
                copy_hit_pct = float((((cp0_h.sum(dim=-1) > 0).float().mean() + (cp1_h.sum(dim=-1) > 0).float().mean()) * 50.0).item())
            else:
                copy_hit_pct = 0.0

        stats = {"act_zeros_pct": act_zeros, "copy_hit_pct": copy_hit_pct}
        return preds, stats

    def hw_report(self, act_zeros_pct: list[float]) -> dict:
        dims = [self.d_in, *self.hidden_dims, self.out_dim]
        all_layers = [*self.layers, self.head]
        w_zeros = [ly.weight_zero_pct() for ly in all_layers]
        tot_params_step = sum(dims[i] * dims[i + 1] for i in range(len(all_layers)))
        params_per_byte = tot_params_step // self.k_bytes

        # Exact Lean Front-End ROM (@ 4-bit weights) & TinyCopy SRAM (@ 3B/entry: 2B pair + 1B tag)
        nb_rom_bytes_4b = int(math.ceil(257 * self.d_nb * 0.5))
        h2l_rom_bytes_4b = int(math.ceil(256 * 16 * 0.5)) * self.k_bytes
        tot_rom_kb_4b = round((nb_rom_bytes_4b + h2l_rom_bytes_4b) / 1024.0, 3)
        if self.use_tiny_copy:
            bytes_per_entry = 2 if self.k_bytes == 1 else 3  # K=1: 1B data+1B tag; K=2: 2B pair+1B tag
            tiny_copy_bytes = len(self.copy_ngrams) * (1 << self.copy_key_bits) * self.copy_ways * bytes_per_entry
        else:
            tiny_copy_bytes = 0

        dense_macs_1b = (dims[0] * dims[1]) // self.k_bytes
        sparse_1b = []
        for i in range(1, len(all_layers)):
            nom_1b = (dims[i] * dims[i + 1]) // self.k_bytes
            sparse_1b.append((nom_1b, w_zeros[i], 0.0))

        sig = _signoff_7nm_energy_and_area(
            dense_macs=dense_macs_1b,
            sparse_mac_layers=sparse_1b,
            dense_w_zero_pct=w_zeros[0],
            n_experts=1,
            n_rescale_rows=sum(dims[1:]) // self.k_bytes,
            n_norm_lanes=sum(dims[:-1]) // self.k_bytes,
            n_relu2_ch=sum(self.hidden_dims) // self.k_bytes,
            n_mingru_ch=0,
            is_nibble=True,
            shift_only=self.shift_only,
            shift_norm=self.shift_norm,
            shift_rescale=self.shift_rescale,
            is_hfv3=False,
        )
        return {
            "family": "LeanWireGatherDense",
            "k_bytes": self.k_bytes,
            "n_layers": len(self.hidden_dims),
            "dims": dims,
            "active_params_per_step": int(tot_params_step),
            "active_params_per_byte": int(params_per_byte),
            "total_ternary_params": int(tot_params_step),
            "lean_rom_kb_4bit": tot_rom_kb_4b,
            "nb_rom_bytes_4bit": nb_rom_bytes_4b,
            "hi_to_lo_rom_bytes_4bit": h2l_rom_bytes_4b,
            "copy_sram_bytes_per_stream": int(tiny_copy_bytes),
            "w_zero_pct": [round(z, 1) for z in w_zeros],
            "act_zero_pct": [round(z, 1) for z in act_zeros_pct],
            **sig,
        }

    def export_w158_npz(self, path: Path):
        arrays = {}
        with torch.no_grad():
            for i, ly in enumerate(self.layers):
                wq, _ = ly.quant_weight_all()
                arrays[f"w{i+1}"] = wq[0].cpu().numpy().astype(np.int8)
            wq_h, _ = self.head.quant_weight_all()
            arrays["head"] = wq_h[0].cpu().numpy().astype(np.int8)
        np.savez(path, **arrays)


@torch.inference_mode()
def eval_lean_29_suites(model: LeanWireGatherDense, suites: dict, n_blocks_4k: int = 16) -> dict:
    """Bit-exact 4KB Binary AC (+4B hdr) + 512B/256B/128B sub-blocks across all 29 real files."""
    model.eval()
    S = model.k_bytes
    ac_out, ac_byp_out, sub512_out, sub256_out, sub128_out = {}, {}, {}, {}, {}
    z_all, h_all = [], []

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for sname, flist in suites.items():
            ac_4k, ac_4k_byp, s512, s256, s128 = {}, {}, {}, {}, {}
            for fname, path in flist:
                if not path.exists():
                    continue
                raw = np.frombuffer(path.read_bytes()[: n_blocks_4k * 4096], dtype=np.uint8)
                nb4 = min(len(raw) // 4096, n_blocks_4k)
                if nb4 == 0:
                    continue
                data = raw[: nb4 * 4096]
                raw4 = data.reshape(nb4, 4096)
                tot_ac = tot_ac_byp = tot_hdr_bits = 0

                for bi in range(nb4):
                    yt = torch.from_numpy(raw4[bi : bi + 1].astype(np.int64)).cuda()
                    preds, st = model(yt, collect_stats=True)
                    z_all.append(st["act_zeros_pct"])
                    h_all.append(st["copy_hit_pct"])
                    if S == 1:
                        lhi, llo = preds
                        p_hi = torch.softmax(lhi[0].float(), dim=-1).cpu().numpy()
                        p_lo = torch.softmax(llo[0].float(), dim=-1).cpu().numpy()
                    else:
                        l0_hi, l0_lo, l1_hi, l1_lo = preds
                        p_hi = np.empty((4096, 16), dtype=np.float32)
                        p_lo = np.empty((4096, 16), dtype=np.float32)
                        p_hi[0::2] = torch.softmax(l0_hi[0].float(), dim=-1).cpu().numpy()
                        p_hi[1::2] = torch.softmax(l1_hi[0].float(), dim=-1).cpu().numpy()
                        p_lo[0::2] = torch.softmax(l0_lo[0].float(), dim=-1).cpu().numpy()
                        p_lo[1::2] = torch.softmax(l1_lo[0].float(), dim=-1).cpu().numpy()
                    bp = nibble_probs_to_bit_probs(p_hi, p_lo, raw4[bi])
                    ac_b, _ = binary_ac_encode_block(raw4[bi], bp)
                    tot_ac += ac_b
                    tot_ac_byp += min(ac_b, 4096)
                    tot_hdr_bits += 32

                ac_4k[fname] = round((tot_ac * 8.0 + tot_hdr_bits) / (nb4 * 4096), 4)
                ac_4k_byp[fname] = round((tot_ac_byp * 8.0 + tot_hdr_bits) / (nb4 * 4096), 4)

                # Sub-blocks: 512B, 256B, 128B (with per-chunk zero-expansion bypass + framing hdr)
                nb_s = min(nb4, 8)
                data_s = data[: nb_s * 4096]
                for bsz, out_d in ((512, s512), (256, s256), (128, s128)):
                    P = 4096 // bsz
                    chunks = data_s.reshape(nb_s * P, bsz)
                    ce_acc = 0.0
                    for i in range(0, len(chunks), 64):
                        yt = torch.from_numpy(chunks[i : i + 64].astype(np.int64)).cuda()
                        preds, _ = model(yt)
                        if S == 1:
                            lhi, llo = preds
                            ce_b = (
                                F.cross_entropy(lhi.float().transpose(1, 2), (yt >> 4), reduction="none").mean(dim=1)
                                + F.cross_entropy(llo.float().transpose(1, 2), (yt & 0xF), reduction="none").mean(dim=1)
                            )
                        else:
                            l0_hi, l0_lo, l1_hi, l1_lo = preds
                            y0, y1 = yt[:, 0::2], yt[:, 1::2]
                            ce0 = (
                                F.cross_entropy(l0_hi.float().transpose(1, 2), (y0 >> 4), reduction="none").mean(dim=1)
                                + F.cross_entropy(l0_lo.float().transpose(1, 2), (y0 & 0xF), reduction="none").mean(dim=1)
                            )
                            ce1 = (
                                F.cross_entropy(l1_hi.float().transpose(1, 2), (y1 >> 4), reduction="none").mean(dim=1)
                                + F.cross_entropy(l1_lo.float().transpose(1, 2), (y1 & 0xF), reduction="none").mean(dim=1)
                            )
                            ce_b = 0.5 * (ce0 + ce1)
                        hdr_bits = 8.0 if bsz <= 128 else 16.0
                        bpb_b = torch.clamp(ce_b / math.log(2.0), max=8.0) + hdr_bits / bsz
                        ce_acc += float(bpb_b.sum().item())
                    out_d[fname] = round(ce_acc / len(chunks), 4)

            ac_out[sname] = {"mean_bpb": round(float(np.mean(list(ac_4k.values()))), 4), "datasets": ac_4k}
            ac_byp_out[sname] = round(float(np.mean(list(ac_4k_byp.values()))), 4)
            sub512_out[sname] = round(float(np.mean(list(s512.values()))), 4)
            sub256_out[sname] = round(float(np.mean(list(s256.values()))), 4)
            sub128_out[sname] = round(float(np.mean(list(s128.values()))), 4)

    ac_out["avg3"] = round(float(np.mean([ac_out[s]["mean_bpb"] for s in suites])), 4)
    ac_byp_out["avg3"] = round(float(np.mean([ac_byp_out[s] for s in suites])), 4)
    sub512_out["avg3"] = round(float(np.mean([sub512_out[s] for s in suites])), 4)
    sub256_out["avg3"] = round(float(np.mean([sub256_out[s] for s in suites])), 4)
    sub128_out["avg3"] = round(float(np.mean([sub128_out[s] for s in suites])), 4)
    mean_z = [round(float(np.mean([zs[i] for zs in z_all])), 1) for i in range(len(z_all[0]))]
    return {
        "ac_4kb_16blk": ac_out,
        "ac_4kb_16blk_bypass": ac_byp_out,
        "sub_512b": sub512_out,
        "sub_256b": sub256_out,
        "sub_128b": sub128_out,
        "act_zeros_pct": mean_z,
        "copy_hit_pct": round(float(np.mean(h_all)), 1) if h_all else 0.0,
    }


LEAN_ARMS = [
    {
        "tag": "U0_K1_Lean",
        "cfg": dict(n_taps=8, d_nb=6, hidden_dims=(96,), k_bytes=1, use_tiny_copy=False, shift_only=True),
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U0_K2_Lean",
        "cfg": dict(n_taps=8, d_nb=6, hidden_dims=(96,), k_bytes=2, use_tiny_copy=False, shift_only=True),
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U1_K2_Lean",
        "cfg": dict(n_taps=8, d_nb=8, hidden_dims=(128,), k_bytes=2, use_tiny_copy=False, shift_only=True),
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U2_K2_2L_Lean",
        "cfg": dict(n_taps=8, d_nb=6, hidden_dims=(96, 96), k_bytes=2, use_tiny_copy=False, shift_only=True),
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
    {
        "tag": "U2_K2_2L_TinyCopy",
        "cfg": dict(
            n_taps=8, d_nb=6, hidden_dims=(96, 96), k_bytes=2,
            use_tiny_copy=True, copy_ngrams=(2, 4), copy_key_bits=5, copy_ways=2, shift_only=True,
        ),
        "target_sp": 0.65, "train_mb": 1000.0, "lr": 1.5e-3, "bs": 64, "ga": 1,
    },
]


def train_lean_arm(arm: dict, corp_mm: np.memmap, suites: dict, use_compile: bool, ckpt_dir: Path, npz_dir: Path, steps_override: int | None = None) -> dict:
    t0 = time.perf_counter()
    tag = arm["tag"]
    cfg = arm["cfg"]
    S = cfg["k_bytes"]
    bs, ga = arm["bs"], arm["ga"]
    L = 512
    bytes_per_step = bs * ga * L
    steps = steps_override if steps_override else int(round(arm["train_mb"] * 1e6 / bytes_per_step))
    lr_max = arm["lr"]
    target_sp = arm["target_sp"]

    torch.manual_seed(42)
    np.random.seed(42)
    model = LeanWireGatherDense(**cfg).cuda()
    set_weight_sparsity(model, target_sp)

    fn = None
    if use_compile:
        if S == 1:
            class _W1(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, y):
                    preds, _ = self.m(y, collect_stats=False)
                    return preds[0], preds[1]
            fn = torch.compile(_W1(model))
        elif cfg["use_tiny_copy"]:
            class _W2C(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, y, cp):
                    preds, _ = self.m(y, copy_precomp=cp, collect_stats=False)
                    return preds[0], preds[1], preds[2], preds[3]
            fn = torch.compile(_W2C(model))
        else:
            class _W2(torch.nn.Module):
                def __init__(self, m): super().__init__(); self.m = m
                def forward(self, y):
                    preds, _ = self.m(y, collect_stats=False)
                    return preds[0], preds[1], preds[2], preds[3]
            fn = torch.compile(_W2(model))

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    n_blks = len(corp_mm) // 4096
    rng = np.random.default_rng(20261228 + abs(hash(tag)) % 10000)
    warmup = min(500, max(50, steps // 15))
    log_every = max(1, steps // 10)

    print(
        f"\n=== [LEAN-HBM-PHY:{tag}] K={S} L={len(cfg['hidden_dims'])} copy={cfg['use_tiny_copy']} "
        f"sp={target_sp:.2f} ShiftOnly lr={lr_max:.1e} | {steps} steps ({steps*bytes_per_step/1e6:.0f} MB) ===",
        flush=True,
    )

    model.train()
    ema = None
    t_tr = time.perf_counter()

    for step in range(1, steps + 1):
        cur_lr = (
            lr_max * step / warmup
            if step <= warmup
            else lr_max * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(ga):
            b_sel = rng.integers(0, n_blks, size=bs)
            offs = rng.integers(0, (4096 - L) // 2 + 1, size=bs) * 2
            offs[: bs // 2] = 0
            raw = np.stack([corp_mm[b * 4096 + o : b * 4096 + o + L] for b, o in zip(b_sel, offs)], axis=0)
            yt = torch.from_numpy(raw.astype(np.int64)).cuda(non_blocking=True)

            if S == 1:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lhi, llo = fn(yt) if use_compile else model(yt, collect_stats=False)[0]
                    ce = (
                        F.cross_entropy(lhi.float().reshape(-1, 16), (yt >> 4).reshape(-1))
                        + F.cross_entropy(llo.float().reshape(-1, 16), (yt & 0xF).reshape(-1))
                    )
            else:
                cp = compute_copy_lru_k2(
                    yt, ngrams=cfg["copy_ngrams"], copy_key_bits=cfg["copy_key_bits"], copy_ways=cfg["copy_ways"],
                ) if cfg["use_tiny_copy"] else None
                y0, y1 = yt[:, 0::2], yt[:, 1::2]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if use_compile:
                        l0_hi, l0_lo, l1_hi, l1_lo = fn(yt, cp) if cfg["use_tiny_copy"] else fn(yt)
                    else:
                        l0_hi, l0_lo, l1_hi, l1_lo = model(yt, copy_precomp=cp, collect_stats=False)[0]
                    ce0 = (
                        F.cross_entropy(l0_hi.float().reshape(-1, 16), (y0 >> 4).reshape(-1))
                        + F.cross_entropy(l0_lo.float().reshape(-1, 16), (y0 & 0xF).reshape(-1))
                    )
                    ce1 = (
                        F.cross_entropy(l1_hi.float().reshape(-1, 16), (y1 >> 4).reshape(-1))
                        + F.cross_entropy(l1_lo.float().reshape(-1, 16), (y1 & 0xF).reshape(-1))
                    )
                    ce = 0.5 * (ce0 + ce1)

            (ce / ga).backward()
            step_ce += ce.item() / ga

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bpb = step_ce / math.log(2.0)
        ema = bpb if ema is None else (0.98 * ema + 0.02 * bpb)
        if step % log_every == 0 or step == steps:
            dt = time.perf_counter() - t_tr
            sps = step / max(dt, 1e-6)
            eta = (steps - step) / max(sps, 1e-6) / 60.0
            print(f"  [{tag:20s}] {step:6d}/{steps} | ema={ema:.4f} | {sps:.1f} step/s | ETA {eta:.1f}m", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "cfg": cfg, "target_sp": target_sp, "state_dict": model.state_dict()}, ckpt_dir / f"{tag}.pt")
    model.export_w158_npz(npz_dir / f"{tag}_sp65.npz")

    ev = eval_lean_29_suites(model, suites, n_blocks_4k=16)
    hw = model.hw_report(ev["act_zeros_pct"])

    el = round(time.perf_counter() - t0, 1)
    a4 = ev["ac_4kb_16blk"]
    a4b = ev["ac_4kb_16blk_bypass"]
    s256 = ev["sub_256b"]
    print(
        f"==> [{tag}] params={hw['active_params_per_step']} ({hw['active_params_per_byte']}/B) ROM={hw['lean_rom_kb_4bit']}KB Copy={hw['copy_sram_bytes_per_stream']}B | "
        f"4KB AC={a4['avg3']:.4f} (byp={a4b['avg3']:.4f}, {8.0/a4b['avg3']:.2f}x | "
        f"Sil={a4['Silesia-12']['mean_bpb']:.3f} Mod={a4['Modern-7']['mean_bpb']:.3f} Orig={a4['Orig-10']['mean_bpb']:.3f}) | "
        f"512B={ev['sub_512b']['avg3']:.3f} 256B={s256['avg3']:.3f} ({8.0/s256['avg3']:.2f}x) 128B={ev['sub_128b']['avg3']:.3f} | "
        f"act_z={ev['act_zeros_pct']} copy_hit={ev['copy_hit_pct']}% | {el}s",
        flush=True,
    )

    del model, fn, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "cfg": cfg,
        "target_sp": target_sp,
        "lr": lr_max,
        "steps": steps,
        "train_mb": round(steps * bytes_per_step / 1e6, 1),
        "hw_lean": hw,
        "eval": ev,
        "elapsed_s": el,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--merge", type=str, default="")
    args = ap.parse_args()

    final_out = RESULTS_DIR / "hbm_phy_7nm_lean_dense_results.json"
    if args.merge:
        merged = {}
        gpus = []
        for p_str in [s.strip() for s in args.merge.split(",") if s.strip()]:
            d = json.loads(Path(p_str).read_text())
            if d.get("gpu") and d["gpu"] not in gpus:
                gpus.append(d["gpu"])
            for r in d.get("results", []):
                merged[r["tag"]] = r
        final_out.write_text(json.dumps({
            "schema_version": "hbm_phy_7nm_lean_dense_1.0",
            "gpus": gpus,
            "results": [merged[a["tag"]] for a in LEAN_ARMS if a["tag"] in merged],
        }, indent=2))
        print(f"MERGED {len(merged)}/5 Lean PHY arms -> {final_out}", flush=True)
        return

    out_path = Path(args.out) if args.out else final_out
    ckpt_dir = RESULTS_DIR / "hbm_phy_7nm_lean_ckpts"
    npz_dir = RESULTS_DIR / "hbm_phy_7nm_lean_npz"
    corp_path = DATA_DIR / "_corpus_v2_real_2.5gb.bin"
    if not corp_path.exists():
        corp_path = DATA_DIR / "_corpus_v2_real_22gb.bin"
    corp_mm = np.memmap(corp_path, dtype=np.uint8, mode="r")
    suites = collect_29_files()

    print(f"GPU: {torch.cuda.get_device_name(0)} | corpus={corp_path.name} | compile={args.compile} | out={out_path.name}", flush=True)
    existing = {}
    if out_path.exists() and not args.steps:
        try:
            for r in json.loads(out_path.read_text()).get("results", []):
                existing[r["tag"]] = r
        except Exception:
            pass

    sel = [s.strip() for s in args.only.split(",") if s.strip()]
    for arm in LEAN_ARMS:
        if sel and not any(f == arm["tag"] or f in arm["tag"] for f in sel):
            continue
        if arm["tag"] in existing and not args.steps:
            print(f"[SKIP] {arm['tag']} already done", flush=True)
            continue
        res = train_lean_arm(arm, corp_mm, suites, args.compile, ckpt_dir, npz_dir, args.steps)
        existing[arm["tag"]] = res
        out_path.write_text(json.dumps({
            "schema_version": "hbm_phy_7nm_lean_dense_1.0",
            "gpu": torch.cuda.get_device_name(0),
            "results": [existing[a["tag"]] for a in LEAN_ARMS if a["tag"] in existing],
        }, indent=2))
        print(f"Saved incremental ({len(existing)} arms) -> {out_path}", flush=True)

    print("\n=== LEAN HBM3E PHY SHARD COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
