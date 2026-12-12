"""vLLM QuantizationConfig & Dual-Path Multi-Precision LinearMethod for vllm-lossless-mdl.

Features:
  - Auto-profiling GPU micro-tuner (optimal K_TILE & B_switch per GPU, cached)
  - Zero-peak-spike CPU-staged streaming load (`VLLM_LOSSLESS_MDL_STREAM_LOAD=1`, default ON):
      Allocates raw weights in host RAM during safetensors loading (0 GPU VRAM spike!),
      packs with OpenMP (or instant disk cache), and uploads ONLY compressed tensors to VRAM!
  - Multi-precision bit-exact support:
      * BF16 (V4.1 2-state ILP rANS10 + SMEM-preconverted x for B=3,4,8 + prefill cuBLAS)
      * FP8-E4M3 (V4.1 2-state ILP rANS10 + FP8->FP32 LUT + prefill cuBLAS)
      * NVFP4 helper ops (16-ctx vertical-nibble rANS9, 1.43x on 4-bit FP4!)
"""
import logging
import os
import time
from typing import Any, Optional

import torch
import torch.nn as nn

from vllm.model_executor.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs

from . import kernels as _kernels  # registers torch.ops.lossless_mdl.*
from .profiler import (
    get_or_tune_gpu_profile,
    pack_or_load_bf16,
    pack_or_load_fp8,
    scout_bf16_tensor,
    scout_fp8_tensor,
)

logger = logging.getLogger("vllm_lossless_mdl")


class _CompressionStats:
    def __init__(self):
        self.layers_compressed = 0
        self.layers_bypassed = 0
        self.raw_bytes = 0
        self.comp_bytes = 0
        self.pack_time_s = 0.0

    def reset(self):
        self.__init__()


_GLOBAL_STATS = _CompressionStats()


class LosslessMDLLinearMethod(UnquantizedLinearMethod):
    """Bit-Exact Lossless V4.1 Dual-Path Multi-Precision Linear Method for vLLM."""

    def __init__(self, quant_config: "LosslessMDLConfig"):
        super().__init__()
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if not self.quant_config.stream_load:
            return super().create_weights(
                layer, input_size_per_partition, output_partition_sizes,
                input_size, output_size, params_dtype, **extra_weight_attrs,
            )

        # ZERO-PEAK-SPIKE STREAMING LOAD:
        # Allocate raw parameter on CPU RAM (0 bytes of GPU VRAM during safetensors loading!).
        # vLLM's standard weight_loader populates it on CPU, and process_weights_after_loading()
        # packs it with OpenMP (or instant disk cache) and uploads ONLY the compressed buffers to GPU!
        weight = nn.Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
                device="cpu",
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        w = getattr(layer, "weight", None)
        if w is None or not isinstance(w, torch.Tensor):
            layer._rans_mode = "none"
            super().process_weights_after_loading(layer)
            return

        dev_idx = w.device.index if w.is_cuda else torch.cuda.current_device()
        dev = torch.device(f"cuda:{dev_idx}")

        # --- Path A: BF16 Weights ---
        if w.dtype == torch.bfloat16:
            prof = get_or_tune_gpu_profile(dev_idx)
            k_tile = self.quant_config.k_tile_override or prof.best_k_tile
            b_switch = self.quant_config.b_switch_override or prof.b_switch

            M_rows, K_cols = w.shape
            if K_cols % k_tile != 0 and K_cols % 128 == 0:
                k_tile = 128

            should_comp, _ = scout_bf16_tensor(w, k_tile=k_tile, min_ratio=self.quant_config.min_ratio)
            if not should_comp:
                if not w.is_cuda:
                    layer.weight = nn.Parameter(w.data.to(dev), requires_grad=False)
                layer._rans_mode = "none"
                _GLOBAL_STATS.layers_bypassed += 1
                super().process_weights_after_loading(layer)
                return

            t0 = time.perf_counter()
            raw_bytes = w.numel() * w.element_size()
            packed = pack_or_load_bf16(
                w, k_tile=k_tile,
                use_disk_cache=self.quant_config.use_disk_cache,
                verify=self.quant_config.verify_bit_exact,
            )
            dt = time.perf_counter() - t0

            sm_packed = packed["sm_packed"].to(dev)
            init_states = packed["init_states"].to(dev)
            tile_bases = packed["tile_bases"].to(dev)
            lane_rel_off = packed["lane_rel_off"].to(dev)
            stream = packed["stream"].to(dev)
            lut = packed["lut"].to(dev)
            comp_bytes = (
                sm_packed.nbytes + init_states.nbytes + tile_bases.nbytes +
                lane_rel_off.nbytes + stream.nbytes + lut.nbytes
            )

            delattr(layer, "weight")
            layer.register_buffer("rans_sm_packed", sm_packed, persistent=False)
            layer.register_buffer("rans_init_states", init_states, persistent=False)
            layer.register_buffer("rans_tile_bases", tile_bases, persistent=False)
            layer.register_buffer("rans_lane_rel_off", lane_rel_off, persistent=False)
            layer.register_buffer("rans_stream", stream, persistent=False)
            layer.register_buffer("rans_lut", lut, persistent=False)

            layer._rans_mode = "bf16"
            layer._rans_M = int(M_rows)
            layer._rans_K = int(K_cols)
            layer._rans_kt = int(k_tile)
            layer._rans_max_tile_u16 = int(packed["max_tile_u16"])
            layer._rans_b_switch = int(b_switch)

            _kernels.ensure_f32_accum_preallocated(dev_idx, max_B=8, max_M=int(M_rows))
            self._record_stats(raw_bytes, comp_bytes, dt)
            return

        # --- Path B: FP8-E4M3 Weights ---
        if w.dtype == torch.float8_e4m3fn:
            k_tile = 128
            M_rows, K_cols = w.shape
            should_comp, _ = scout_fp8_tensor(w, k_tile=k_tile, min_ratio=1.08)
            w_scale = getattr(layer, "weight_scale", None)
            if not should_comp or w_scale is None:
                if not w.is_cuda:
                    layer.weight = nn.Parameter(w.data.to(dev), requires_grad=False)
                layer._rans_mode = "none"
                _GLOBAL_STATS.layers_bypassed += 1
                super().process_weights_after_loading(layer)
                return

            t0 = time.perf_counter()
            raw_bytes = w.numel()
            packed = pack_or_load_fp8(
                w, k_tile=k_tile,
                use_disk_cache=self.quant_config.use_disk_cache,
                verify=self.quant_config.verify_bit_exact,
            )
            dt = time.perf_counter() - t0

            init_states = packed["init_states"].to(dev)
            tile_bases = packed["tile_bases"].to(dev)
            lane_rel_off = packed["lane_rel_off"].to(dev)
            stream = packed["stream"].to(dev)
            lut = packed["lut"].to(dev)
            comp_bytes = init_states.nbytes + tile_bases.nbytes + lane_rel_off.nbytes + stream.nbytes + lut.nbytes

            delattr(layer, "weight")
            layer.register_buffer("rans_init_states", init_states, persistent=False)
            layer.register_buffer("rans_tile_bases", tile_bases, persistent=False)
            layer.register_buffer("rans_lane_rel_off", lane_rel_off, persistent=False)
            layer.register_buffer("rans_stream", stream, persistent=False)
            layer.register_buffer("rans_lut", lut, persistent=False)
            if not w_scale.is_cuda:
                layer.weight_scale = nn.Parameter(w_scale.data.to(dev), requires_grad=False)

            layer._rans_mode = "fp8"
            layer._rans_M = int(M_rows)
            layer._rans_K = int(K_cols)
            layer._rans_kt = int(k_tile)
            layer._rans_max_tile_u16 = int(packed["max_tile_u16"])
            layer._rans_b_switch = 4

            _kernels.ensure_f32_accum_preallocated(dev_idx, max_B=8, max_M=int(M_rows))
            self._record_stats(raw_bytes, comp_bytes, dt)
            return

        # Fallback: move to GPU if staged on CPU
        if not w.is_cuda:
            layer.weight = nn.Parameter(w.data.to(dev), requires_grad=False)
        layer._rans_mode = "none"
        super().process_weights_after_loading(layer)

    def _record_stats(self, raw_bytes: int, comp_bytes: int, dt: float):
        _GLOBAL_STATS.layers_compressed += 1
        _GLOBAL_STATS.raw_bytes += raw_bytes
        _GLOBAL_STATS.comp_bytes += comp_bytes
        _GLOBAL_STATS.pack_time_s += dt
        if _GLOBAL_STATS.layers_compressed % 32 == 0:
            torch.cuda.empty_cache()
            if self.quant_config.stream_load:
                import ctypes, gc
                gc.collect()
                try:
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
            saved_gb = (_GLOBAL_STATS.raw_bytes - _GLOBAL_STATS.comp_bytes) / 1e9
            ratio = _GLOBAL_STATS.raw_bytes / max(_GLOBAL_STATS.comp_bytes, 1)
            print(
                f"[lossless_mdl] Compressed {_GLOBAL_STATS.layers_compressed} layers: "
                f"{_GLOBAL_STATS.raw_bytes/1e9:.2f} GB -> {_GLOBAL_STATS.comp_bytes/1e9:.2f} GB "
                f"({ratio:.3f}x, saved {saved_gb:.2f} GB VRAM, pack={_GLOBAL_STATS.pack_time_s:.1f}s)",
                flush=True,
            )

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mode = getattr(layer, "_rans_mode", "none")
        if mode == "bf16":
            return torch.ops.lossless_mdl.bf16_rans_linear(
                x,
                layer.rans_sm_packed,
                layer.rans_init_states,
                layer.rans_tile_bases,
                layer.rans_lane_rel_off,
                layer.rans_stream,
                layer.rans_lut,
                bias,
                layer._rans_M,
                layer._rans_K,
                layer._rans_kt,
                layer._rans_max_tile_u16,
                layer._rans_b_switch,
            )
        if mode == "fp8":
            return torch.ops.lossless_mdl.fp8_rans_linear(
                x,
                layer.rans_init_states,
                layer.rans_tile_bases,
                layer.rans_lane_rel_off,
                layer.rans_stream,
                layer.rans_lut,
                layer.weight_scale,
                bias,
                layer._rans_M,
                layer._rans_K,
                layer._rans_kt,
                layer._rans_max_tile_u16,
                layer._rans_b_switch,
            )
        return super().apply(layer, x, bias)


@register_quantization_config("lossless_mdl")
class LosslessMDLConfig(QuantizationConfig):
    """vLLM QuantizationConfig for Bit-Exact Idle-Compute Lossless Weight Compression."""

    def __init__(
        self,
        k_tile_override: Optional[int] = None,
        b_switch_override: Optional[int] = None,
        min_ratio: float = 1.12,
        use_disk_cache: bool = True,
        verify_bit_exact: bool = True,
        stream_load: bool = True,
        compress_lm_head: bool = False,
    ):
        super().__init__()
        env_kt = os.environ.get("VLLM_LOSSLESS_MDL_K_TILE", "auto").strip().lower()
        env_bs = os.environ.get("VLLM_LOSSLESS_MDL_B_SWITCH", "auto").strip().lower()
        self.k_tile_override = k_tile_override if k_tile_override is not None else (
            int(env_kt) if env_kt not in ("", "auto") else None
        )
        self.b_switch_override = b_switch_override if b_switch_override is not None else (
            int(env_bs) if env_bs not in ("", "auto") else None
        )
        self.min_ratio = float(os.environ.get("VLLM_LOSSLESS_MDL_MIN_RATIO", str(min_ratio)))
        self.use_disk_cache = os.environ.get("VLLM_LOSSLESS_MDL_DISK_CACHE", "1") != "0" and use_disk_cache
        self.verify_bit_exact = os.environ.get("VLLM_LOSSLESS_MDL_VERIFY", "1") != "0" and verify_bit_exact
        self.stream_load = os.environ.get("VLLM_LOSSLESS_MDL_STREAM_LOAD", "1") != "0" and stream_load
        self.compress_lm_head = compress_lm_head

    def get_name(self) -> str:
        return "lossless_mdl"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "LosslessMDLConfig":
        return cls(
            k_tile_override=config.get("k_tile", None),
            b_switch_override=config.get("b_switch", None),
            min_ratio=float(config.get("min_ratio", 1.12)),
            use_disk_cache=bool(config.get("use_disk_cache", True)),
            verify_bit_exact=bool(config.get("verify_bit_exact", True)),
            stream_load=bool(config.get("stream_load", True)),
        )

    def get_quant_method(self, layer: nn.Module, prefix: str) -> Optional[QuantizeMethodBase]:
        if isinstance(layer, LinearBase):
            if not self.compress_lm_head and "lm_head" in prefix:
                return UnquantizedLinearMethod()
            return LosslessMDLLinearMethod(self)
        return None

    def get_scaled_act_names(self) -> list[str]:
        return []
