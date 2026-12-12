"""vllm-lossless-mdl: Bit-Exact Idle-Compute Lossless Weight Compression Plugin for vLLM."""
from .plugin import register

__all__ = ["register"]
__version__ = "0.1.0"
