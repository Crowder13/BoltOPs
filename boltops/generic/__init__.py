# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Public interfaces for the Generic operator family.

Operators without a dedicated subpackage declare their public signatures here
and lazily import the Triton implementation (matching the GEMM / MoE family
convention). The causal_conv1d family is re-exported lazily from
``boltops.generic.triton.causal_conv1d`` via :func:`__getattr__`: the
signatures live in one place (``api.py`` / ``sglang.py`` / ``vllm.py``), so
they cannot drift from the implementation, and ``import boltops.generic``
still works without Triton installed (it is an optional dependency).
"""

from __future__ import annotations

import torch

def attn_res(
    prefix: torch.Tensor,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    num_blocks: int,
    eps: float,
) -> torch.Tensor:
    """Normalize, score, and mix residual sources with one Triton kernel."""
    from boltops.generic.triton.attn_res import attn_res as impl

    return impl(prefix, blocks, norm_weight, qk_weight, num_blocks, eps)


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused HyperConnection gated-residual combine + grouped Gemma RMSNorm."""
    from boltops.generic.triton.hc_combine import hc_combine_norm as impl

    return impl(
        residual, block_output, injection_logits, norm_weight, eps, hc_count
    )


def hc_combine_and_mix(
    block_output: torch.Tensor,
    hidden_states: torch.Tensor,
    prev_injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
    eps: float = 1e-6,
    hc_count: int = 4,
    use_combine: bool = True,
    out_hidden_states: torch.Tensor | None = None,
    out_block_input: torch.Tensor | None = None,
    out_new_injection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused HyperConnection gated-residual ``combine_and_mix``."""
    from boltops.generic.triton.hc_combine import hc_combine_and_mix as impl

    return impl(
        block_output,
        hidden_states,
        prev_injection,
        norm_weight,
        w_down_inject,
        w_up,
        eps=eps,
        hc_count=hc_count,
        use_combine=use_combine,
        out_hidden_states=out_hidden_states,
        out_block_input=out_block_input,
        out_new_injection=out_new_injection,
    )


def hc_mix(
    hidden_states: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
    eps: float = 1e-6,
    hc_count: int = 4,
    use_combine: bool = True,
    out_block_input: torch.Tensor | None = None,
    out_new_injection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused HyperConnection gated-residual ``mix``."""
    from boltops.generic.triton.hc_combine import hc_mix as impl

    return impl(
        hidden_states,
        norm_weight,
        w_down_inject,
        w_up,
        eps=eps,
        hc_count=hc_count,
        use_combine=use_combine,
        out_block_input=out_block_input,
        out_new_injection=out_new_injection,
    )


def fused_mamba_state_scatter_with_mask(
    dst: torch.Tensor,
    src: torch.Tensor,
    dst_indices_raw: torch.Tensor,
    step_indices_raw: torch.Tensor,
) -> None:
    """Scatter selected speculative Mamba states into ``dst`` in place."""
    from boltops.generic.triton.mamba_state_scatter import (
        fused_mamba_state_scatter_with_mask as impl,
    )

    return impl(dst, src, dst_indices_raw, step_indices_raw)


def swiglu_fwd(
    x: torch.Tensor,
    weights: torch.Tensor | None = None,
    clamp: float | None = None,
) -> torch.Tensor:
    """Apply bias-free SwiGLU to ``[..., 2F]``, optionally scaling each row."""
    from boltops.generic.triton.swiglu import swiglu_fwd as impl

    return impl(x, weights, clamp)


def swiglu_bwd(
    grad: torch.Tensor,
    x: torch.Tensor,
    out_dtype: torch.dtype | None = None,
    weights: torch.Tensor | None = None,
    clamp: float | None = None,
    *,
    clamp_includes_boundaries: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return ``dx`` or ``(dx, dw)``; clamp boundaries default to PyTorch's rule."""
    from boltops.generic.triton.swiglu import swiglu_bwd as impl

    return impl(
        grad, x, out_dtype, weights, clamp,
        clamp_includes_boundaries=clamp_includes_boundaries,
    )


_CAUSAL_CONV1D_EXPORTS = frozenset(
    {
        "causal_conv1d_fn",
        "causal_conv1d_update",
    }
)


def __getattr__(name: str):
    """Lazily re-export the causal_conv1d entry points.

    ``boltops.generic.triton.causal_conv1d`` already exposes these names with
    their real signatures; this keeps ``boltops.generic`` importable without
    Triton while avoiding duplicated wrapper signatures in this module.
    """
    if name in _CAUSAL_CONV1D_EXPORTS:
        import importlib

        mod = importlib.import_module("boltops.generic.triton.causal_conv1d")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "attn_res",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "fused_mamba_state_scatter_with_mask",
    "hc_combine_and_mix",
    "hc_combine_norm",
    "hc_mix",
    "swiglu_bwd",
    "swiglu_fwd",
]
