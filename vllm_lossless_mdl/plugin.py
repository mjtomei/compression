"""vLLM general plugin entry point for vllm-lossless-mdl.

Automatically registered when installed via pip (`vllm.general_plugins` entry point)
or activated explicitly via `VLLM_PLUGINS=lossless_mdl`.
"""
_REGISTERED = False


def register():
    """Idempotent registration hook invoked by vllm.plugins.load_general_plugins()."""
    global _REGISTERED
    if _REGISTERED:
        return
    # Importing quant_config executes @register_quantization_config("lossless_mdl")
    # and registers torch.ops.lossless_mdl.* custom ops.
    from . import quant_config  # noqa: F401
    _REGISTERED = True
