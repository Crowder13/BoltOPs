# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Whole-K Triton prefill projection for the DeepSeek-V4.1 mHC mix stats.

The mix stats kernel predicts the (pre, post, comb) triplet from the residual
``R [T, hc_mult, hidden]``: a projection onto ``(2 + hc_mult) * hc_mult = 24``
columns from three bf16 weight parts, the row sum of squares, then sinkhorn.
A sliced implementation cuts K into 80 compensated slices and round-trips an
fp32 partial buffer per slice, about 1.0 ms for the live ``[4096, 20480]``
chunk on BW1100 / gfx938.

This version reads X once per K loop, accumulates the three bf16 parts with
three ``tl.dot`` calls over the same operand tile, and keeps the sum of squares
on that same load, so the projection and the RMS statistic cost one pass.
Sinkhorn runs on the resulting ``[M, 24]`` mix in a second, tiny kernel.

Tile ``BM=64, BK=128, BN=32, 4 warps, 2 stages`` is the measured point for that
shape; ``BN`` is 32 because the mfma tile is 16 and the mix width is 24.
Split-K, weight pre-padding and epilogue fusion were each measured at rows=4096
and none of them helped, so this stays a single-pass kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_HC = 4
_MIX = 24
_BM = 64
_BK = 128
_BN = 32


@triton.jit
def _project(
    X,
    WH,
    WM,
    WL,
    MIX_OUT,
    SQ,
    M,
    K,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM).to(tl.int64)
    cols = tl.arange(0, BN)
    row_mask = rows < M
    col_mask = cols < 24
    hi = tl.zeros((BM, BN), tl.float32)
    mid = tl.zeros((BM, BN), tl.float32)
    lo = tl.zeros((BM, BN), tl.float32)
    sq = tl.zeros((BM,), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + ks[None, :], row_mask[:, None], 0)
        offs = cols[None, :] * K + ks[:, None]
        wh = tl.load(WH + offs, col_mask[None, :], 0)
        wm = tl.load(WM + offs, col_mask[None, :], 0)
        wl = tl.load(WL + offs, col_mask[None, :], 0)
        hi = tl.dot(x, wh, hi)
        mid = tl.dot(x, wm, mid)
        lo = tl.dot(x, wl, lo)
        xf = x.to(tl.float32)
        sq += tl.sum(xf * xf, 1)
    tl.store(
        MIX_OUT + rows[:, None] * 24 + cols[None, :],
        (hi + mid) + lo,
        row_mask[:, None] & col_mask[None, :],
    )
    tl.store(SQ + rows, sq, row_mask)


@triton.jit
def _sinkhorn(
    MIX_OUT,
    SQ,
    SCALE,
    BASE,
    PRE,
    POST,
    COMB,
    M,
    INV_K,
    RMS_EPS,
    HC: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    j = tl.arange(0, HC)
    jj = j[:, None]
    kk = j[None, :]
    rsqrt = 1.0 / tl.sqrt(tl.load(SQ + row) * INV_K + RMS_EPS)
    off = row * ((2 + HC) * HC)
    s0 = tl.load(SCALE + 0)
    s1 = tl.load(SCALE + 1)
    s2 = tl.load(SCALE + 2)
    pre = tl.sigmoid(tl.load(MIX_OUT + off + j) * rsqrt * s0 + tl.load(BASE + j)) + EPS
    post = 2.0 * tl.sigmoid(
        tl.load(MIX_OUT + off + HC + j) * rsqrt * s1 + tl.load(BASE + HC + j)
    )
    tl.store(PRE + row * HC + j, pre)
    tl.store(POST + row * HC + j, post)
    comb = tl.load(MIX_OUT + off + 2 * HC + jj * HC + kk) * rsqrt * s2 + tl.load(
        BASE + 2 * HC + jj * HC + kk
    )
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + EPS
    comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + EPS)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    tl.store(COMB + row * HC * HC + jj * HC + kk, comb)


def hc_mix_stats_sinkhorn_bf16x3(
    x: torch.Tensor,
    weight_parts,
    scale: torch.Tensor,
    base: torch.Tensor,
    sinkhorn_iters: int,
    rms_eps: float,
    hc_eps: float,
    hc_mult: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return fp32 ``pre [M, hc_mult]``, ``post [M, hc_mult]``, ``comb [M, hc_mult, hc_mult]``.

    Aligned with the SGLang / lightop call of the same name: ``x`` is the
    flattened residual ``[M, hc_mult * hidden]`` and ``weight_parts`` are the
    three contiguous bf16 ``[24, hc_mult * hidden]`` parts of the projection
    weight.
    """
    assert x.dim() == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert hc_mult == _HC
    assert sinkhorn_iters >= 1
    m, k = x.shape
    assert k > 0
    assert k % _BK == 0
    assert len(weight_parts) == 3
    assert all(
        w.shape == (_MIX, k)
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and w.device == x.device
        for w in weight_parts
    )
    assert scale.dtype == torch.float32 and base.dtype == torch.float32
    assert scale.shape == (3,) and base.shape == (_MIX,)
    assert scale.device == x.device and base.device == x.device
    scale = scale.contiguous()
    base = base.contiguous()
    dev = x.device
    mix_out = torch.empty((m, _MIX), device=dev, dtype=torch.float32)
    sq = torch.empty((m,), device=dev, dtype=torch.float32)
    pre = torch.empty((m, _HC), device=dev, dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((m, _HC, _HC), device=dev, dtype=torch.float32)
    if m == 0:
        return pre, post, comb
    _project[(triton.cdiv(m, _BM),)](
        x,
        weight_parts[0],
        weight_parts[1],
        weight_parts[2],
        mix_out,
        sq,
        m,
        k,
        BM=_BM,
        BK=_BK,
        BN=_BN,
        num_warps=4,
        num_stages=2,
    )
    _sinkhorn[(m,)](
        mix_out,
        sq,
        scale,
        base,
        pre,
        post,
        comb,
        m,
        1.0 / k,
        rms_eps,
        HC=_HC,
        ITERS=sinkhorn_iters,
        EPS=hc_eps,
        num_warps=1,
    )
    return pre, post, comb
