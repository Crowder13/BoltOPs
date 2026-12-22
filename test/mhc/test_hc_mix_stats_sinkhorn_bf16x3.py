# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Correctness and benchmark tests for ``hc_mix_stats_sinkhorn_bf16x3``."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")

from boltops.mhc import hc_mix_stats_sinkhorn_bf16x3  # noqa: E402

GPU_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="HCU device is required"
)


def _sinkhorn_matrix_torch(
    comb: torch.Tensor, sinkhorn_iters: int, eps: float
) -> torch.Tensor:
    row_max = comb.max(dim=2, keepdim=True).values
    comb = torch.exp(comb - row_max)
    comb = comb / comb.sum(dim=2, keepdim=True) + eps
    comb = comb / (comb.sum(dim=1, keepdim=True) + eps)

    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=2, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=1, keepdim=True) + eps)
    return comb


def reference(
    x: torch.Tensor,
    weight_parts,
    scale: torch.Tensor,
    base: torch.Tensor,
    sinkhorn_iters: int,
    rms_eps: float,
    hc_eps: float,
    hc_mult: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = x.float()
    fn = sum(part.float() for part in weight_parts)
    mixes = xf @ fn.t()
    rsqrt = torch.rsqrt(
        xf.square().sum(-1, keepdim=True) * (1.0 / xf.shape[-1]) + rms_eps
    )
    pre = torch.sigmoid(
        mixes[:, :hc_mult] * rsqrt * scale[0] + base[:hc_mult]
    ) + hc_eps
    post = 2.0 * torch.sigmoid(
        mixes[:, hc_mult : 2 * hc_mult] * rsqrt * scale[1]
        + base[hc_mult : 2 * hc_mult]
    )
    comb = mixes[:, 2 * hc_mult :] * rsqrt * scale[2] + base[2 * hc_mult :]
    comb = _sinkhorn_matrix_torch(
        comb.view(-1, hc_mult, hc_mult), sinkhorn_iters, hc_eps
    )
    return pre, post, comb


def generate_test_data(
    tokens: int, hidden_size: int, mhc_mult: int = 4, seed: int = 0
):
    torch.manual_seed(seed)
    device = "cuda"
    k = mhc_mult * hidden_size
    mix = (2 + mhc_mult) * mhc_mult
    x = torch.randn((tokens, k), device=device, dtype=torch.bfloat16)
    weight_parts = []
    for _ in range(3):
        w = torch.zeros((mix, k), device=device, dtype=torch.bfloat16)
        w.normal_(0.0, 0.02)
        weight_parts.append(w)
    scale = torch.randn((3,), device=device) * 0.1
    base = torch.randn((mix,), device=device) * 0.1
    return x, weight_parts, scale, base


@GPU_REQUIRED
@pytest.mark.parametrize("tokens", [1, 65, 128])
@pytest.mark.parametrize("hidden_size", [4096, 5120, 7168])
def test_correctness(tokens: int, hidden_size: int) -> None:
    x, weight_parts, scale, base = generate_test_data(tokens, hidden_size)
    args = (20, 1e-6, 1e-6)

    pre, post, comb = hc_mix_stats_sinkhorn_bf16x3(
        x, weight_parts, scale, base, *args
    )
    pre_ref, post_ref, comb_ref = reference(
        x, weight_parts, scale, base, *args
    )

    for name, got, want in (
        ("pre", pre, pre_ref),
        ("post", post, post_ref),
        ("comb", comb, comb_ref),
    ):
        rel = (got - want).abs().max() / want.abs().max().clamp_min(1e-6)
        assert rel < 1e-2, f"{name} rel diff {rel.item():.3e}"


@GPU_REQUIRED
def test_empty_tokens() -> None:
    k = 4 * 5120
    x = torch.empty((0, k), device="cuda", dtype=torch.bfloat16)
    weight_parts = [
        torch.zeros((24, k), device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    scale = torch.ones((3,), device="cuda")
    base = torch.zeros((24,), device="cuda")
    pre, post, comb = hc_mix_stats_sinkhorn_bf16x3(
        x, weight_parts, scale, base, 20, 1e-6, 1e-6
    )
    assert pre.shape == (0, 4)
    assert post.shape == (0, 4)
    assert comb.shape == (0, 4, 4)


def test_rejects_unsupported_inputs() -> None:
    x = torch.zeros((64, 1024), dtype=torch.bfloat16)
    weight_parts = [
        torch.zeros((24, 1024), dtype=torch.bfloat16) for _ in range(3)
    ]
    scale = torch.ones((3,), dtype=torch.float32)
    base = torch.zeros((24,), dtype=torch.float32)

    with pytest.raises(AssertionError):
        hc_mix_stats_sinkhorn_bf16x3(
            x, weight_parts, scale, base, 20, 1e-6, 1e-6, hc_mult=2
        )
    with pytest.raises(AssertionError):
        hc_mix_stats_sinkhorn_bf16x3(x.float(), weight_parts, scale, base, 20, 1e-6, 1e-6)
    with pytest.raises(AssertionError):
        hc_mix_stats_sinkhorn_bf16x3(x, weight_parts[:2], scale, base, 20, 1e-6, 1e-6)
    with pytest.raises(AssertionError):
        hc_mix_stats_sinkhorn_bf16x3(x, weight_parts, scale[:2], base, 20, 1e-6, 1e-6)
    with pytest.raises(AssertionError):
        hc_mix_stats_sinkhorn_bf16x3(x, weight_parts, scale, base[:23], 20, 1e-6, 1e-6)
    with pytest.raises(AssertionError):
        hc_mix_stats_sinkhorn_bf16x3(x, weight_parts, scale, base, 0, 1e-6, 1e-6)
    with pytest.raises(AssertionError):
        hc_mix_stats_sinkhorn_bf16x3(x.T, weight_parts, scale, base, 20, 1e-6, 1e-6)

    x_zero_k = torch.zeros((64, 0), dtype=torch.bfloat16)
    parts_zero_k = [
        torch.zeros((24, 0), dtype=torch.bfloat16) for _ in range(3)
    ]
    with pytest.raises(AssertionError):
        hc_mix_stats_sinkhorn_bf16x3(
            x_zero_k, parts_zero_k, scale, base, 20, 1e-6, 1e-6
        )


@GPU_REQUIRED
def test_rejects_cross_device_tensors() -> None:
    x = torch.zeros((64, 1024), device="cuda", dtype=torch.bfloat16)
    weight_parts = [
        torch.zeros((24, 1024), device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    scale_cpu = torch.ones((3,), dtype=torch.float32)
    base_cpu = torch.zeros((24,), dtype=torch.float32)
    weight_parts_cpu = [
        torch.zeros((24, 1024), dtype=torch.bfloat16) for _ in range(3)
    ]

    with pytest.raises(AssertionError):
        hc_mix_stats_sinkhorn_bf16x3(
            x, weight_parts, scale_cpu, base_cpu, 20, 1e-6, 1e-6
        )
    with pytest.raises(AssertionError):
        hc_mix_stats_sinkhorn_bf16x3(
            x, weight_parts_cpu, scale_cpu, base_cpu, 20, 1e-6, 1e-6
        )


@GPU_REQUIRED
@pytest.mark.bench
@pytest.mark.parametrize(
    "tokens,hidden_size,mhc_mult",
    [(tokens, 5120, 4) for tokens in (1, 128, 1024, 4096, 8192)]
    + [(4096, 7168, 4)],
)
def test_bench_hc_mix_stats_sinkhorn_bf16x3(
    tokens: int,
    hidden_size: int,
    mhc_mult: int,
    time_ms,
    bench_warmup: int,
    bench_repeat: int,
) -> None:
    x, weight_parts, scale, base = generate_test_data(tokens, hidden_size, mhc_mult)
    fn = lambda: hc_mix_stats_sinkhorn_bf16x3(
        x, weight_parts, scale, base, 20, 1e-6, 1e-6, mhc_mult
    )
    fn()
    ms = time_ms(fn, bench_warmup, bench_repeat)
    print(
        f"[bench] hc_mix_stats_sinkhorn_bf16x3 tokens={tokens} "
        f"H={hidden_size} MHC={mhc_mult}: {ms * 1000:.2f} us"
    )
