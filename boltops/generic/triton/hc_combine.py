# Modified by Hygon in 2026 for BoltOPs HCU integration.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This combined module is licensed under Apache-2.0. The mix kernels and
# launchers from hc_combine_mix.py retain their original MIT notice below.
#
# MIT License
#
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Single-GPU Triton kernels for HyperConnection combine, norm and mix.

``hc_combine_norm`` is the qwen4_exp (qwen3.8-flash) HyperConnection boundary
op: for every token row and hc-stream ``s`` it computes

    gate_s = 2 * sigmoid(injection_logits[s] / HC)
    out_s  = bf16(residual_s + block_output * gate_s)   # rounded here
    y_s    = rmsnorm(out_s) * (1 + w_s)                 # Gemma-style affine

and returns both tensors in one launch: ``out`` is the new residual stream
(read by the next combine), ``y`` feeds the next down/gate projections.

Two kernels implement combine + norm:

- ``_hc_combine_norm_kernel``: the production vLLM AMD kernel, kept verbatim
  (grid ``(N, HC)``, one program per (row, stream) tile; ``launch_pdl`` is
  always False because gfx936 has no PDL, matching the production wrapper).
- ``_hc_combine_norm_row_split_kernel``: grid ``(N,)``, one program per
  full row — four streams of loads are in flight before the RMSNorm
  reduction, the per-stream reductions collapse into one ``[HC]`` vector
  reduction, and the row is split into two power-of-two segments
  (2560 = 2048 + 512) so no lane is masked off (101 -> 65 VGPRs vs the
  padded one-row variant).

The public ``hc_combine_norm`` dispatches v4 -> baseline. v4 needs
``N >= _MIN_ROW_TOKENS`` (below that the one-row-per-program grid quantizes
badly against the 80 CUs: it loses 4-10% at N=96-192), a contiguous
row-major residual (its flat address fuses row and stream),
``HCDIM <= _MAX_HC_DIM`` (one program holds the full-row fp32 tile), and
``HCDIM = 2^k + 2^m`` (both segments load unmasked). Everything else —
including hidden sizes that do not split into two power-of-two segments —
falls back to the baseline kernel.

Measured on BW151/gfx936 (qwen3.8-flash dims, bf16; see docs/ops/generic/
hc_combine.md): N=8192 goes 574 -> 448 us (1.28x, 1.22 TB/s = 90% of
the device's 1.35 TB/s copy ceiling); N < 256 stays on the baseline so
decode regresses nothing.

``hc_combine_and_mix`` reuses these kernels with preallocated outputs and
its own row-split threshold (320 tokens). ``hc_mix`` starts with grouped
RMSNorm only. Both then run the same projection and mixing stages:

- T = 1: fused down-projection + SiLU GEMV, then up-projection + mix GEMV.
- T >= 2: ``F.linear`` + split/SiLU, then MFMA ``tl.dot`` + mix.

Both up-projection paths fuse sigmoid and the weighted stream mean so the
full ``[T, HC * H]`` gate tensor is never materialized.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# Measured crossover on BW151: the row kernel wins from N=256 up (1.12x
# at 256, 1.28x at 8192); below that the grid under-fills the 80 CUs (it
# loses 4-10% at N=96-192), so small batches stay on the fine-grained
# baseline kernel.
_MIN_ROW_TOKENS = 256
# One program holds the full-row fp32 tile ([HC, A] + [HC, B]); 4096 is the
# largest that stays spill-free at num_warps=4 on gfx936. Larger hidden
# sizes fall back to the baseline.
_MAX_HC_DIM = 4096


@triton.jit
def _hc_combine_norm_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)

    row = tl.program_id(0)
    stream = tl.program_id(1)
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    # Shared norm weights repeat across streams; per-branch weights use the
    # same flattened HC layout as the residual.
    w_offs = offs_inner if W_SHARED else offs

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # Start the uncached residual load first, then issue the other combine
    # loads before consuming any of them.
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    inj = tl.sum(tl.where(offs_hc == stream, inj, 0.0))
    # Round the materialized combine result before normalization. This
    # matches the unfused combine -> RMSNorm boundary.
    out = (res.to(tl.float32) + block.to(tl.float32) * inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

    out = out.to(tl.float32)
    # Keep the two-axis reduction: flattening the padded tile is ~40% slower
    # at decode sizes.
    sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    # Loading the weight earlier helps decode but keeps the tile live across
    # the reduction and regresses larger batches, so defer it to the norm.
    w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


@triton.jit
def _hc_combine_norm_row_split_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_inj,
    DIM: tl.constexpr,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    s = tl.arange(0, HC)
    ia = tl.arange(0, BLOCK_A)
    ib = tl.arange(0, BLOCK_B)
    s_off = s[:, None] * HC_DIM
    base = row * DIM + s_off

    offs_a = base + ia[None, :]
    offs_b = base + (BLOCK_A + ib)[None, :]
    # Weight offsets are stream-relative: the row term must NOT be added
    # here (w is DIM or HC_DIM long, not N*DIM — adding it was an instant
    # GPU VM fault during development).
    offs_w_a = ia[None, :] if W_SHARED else s_off + ia[None, :]
    offs_w_b = (BLOCK_A + ib)[None, :] if W_SHARED else s_off + (BLOCK_A + ib)[None, :]

    res_a = tl.load(res_ptr + offs_a)
    res_b = tl.load(res_ptr + offs_b)
    inj = tl.load(inj_ptr + row * stride_inj + s)
    blk_a = tl.load(block_ptr + row * stride_block + ia)
    blk_b = tl.load(block_ptr + row * stride_block + BLOCK_A + ib)

    gate = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    out_a = (res_a.to(tl.float32) + blk_a[None, :].to(tl.float32) * gate[:, None]).to(
        out_ptr.dtype.element_ty
    )
    out_b = (res_b.to(tl.float32) + blk_b[None, :].to(tl.float32) * gate[:, None]).to(
        out_ptr.dtype.element_ty
    )
    tl.store(out_ptr + offs_a, out_a)
    tl.store(out_ptr + offs_b, out_b)

    of_a = out_a.to(tl.float32)
    of_b = out_b.to(tl.float32)
    # The norm reduction is the sum of the two segment reductions; the only
    # numeric difference vs the baseline is that reduction order (bf16
    # noise-level in y).
    sum_sq = tl.sum(of_a * of_a, axis=1) + tl.sum(of_b * of_b, axis=1)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    w_a = tl.load(w_ptr + offs_w_a)
    w_b = tl.load(w_ptr + offs_w_b)
    y_a = of_a * rrms[:, None]
    y_a += y_a * w_a.to(tl.float32)
    y_b = of_b * rrms[:, None]
    y_b += y_b * w_b.to(tl.float32)
    tl.store(y_ptr + offs_a, y_a)
    tl.store(y_ptr + offs_b, y_b)


def _hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream kernel verbatim: grid ``(N, HC)``, ``BLOCK_SIZE=512``, 4 warps."""
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert injection_logits.shape == (N, hc_count)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    assert injection_logits.stride(1) == 1
    assert norm_weight.is_contiguous()
    assert norm_weight.numel() in (hc_dim, DIM)

    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    _hc_combine_norm_kernel[(N, hc_count)](
        block_output,
        residual,
        injection_logits,
        norm_weight,
        out,
        y,
        block_output.stride(0),
        residual.stride(0),
        injection_logits.stride(0),
        out.stride(0),
        y.stride(0),
        hc_dim,
        hc_count,
        W_SHARED=norm_weight.numel() == hc_dim,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        launch_pdl=False,
    )
    return out, y


def _split(hc_dim: int) -> tuple[int, int]:
    """Two power-of-two segments covering the row exactly, else any pair."""
    if hc_dim & (hc_dim - 1) == 0:
        half = hc_dim // 2
        return half, half
    a = 1 << (hc_dim.bit_length() - 1)
    return a, triton.next_power_of_2(hc_dim - a)


def _split_supported(hc_dim: int) -> bool:
    a, b = _split(hc_dim)
    return a + b == hc_dim and hc_dim <= _MAX_HC_DIM


def _hc_combine_norm_row_split(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One row per program, split into two unmasked power-of-two tiles;
    needs ``HCDIM = 2^k + 2^m``."""
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert injection_logits.shape == (N, hc_count)
    assert norm_weight.is_contiguous()
    assert norm_weight.numel() in (hc_dim, DIM)
    assert residual.stride(1) == 1 and residual.stride(0) == DIM
    assert block_output.stride(1) == 1
    assert injection_logits.stride(1) == 1

    block_a, block_b = _split(hc_dim)
    # Both segments are loaded unmasked (they cover the row exactly), so
    # this variant only supports HCDIM = 2^k + 2^m; anything else must use
    # the baseline.
    assert block_a + block_b == hc_dim
    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    _hc_combine_norm_row_split_kernel[(N,)](
        block_output,
        residual,
        injection_logits,
        norm_weight,
        out,
        y,
        block_output.stride(0),
        injection_logits.stride(0),
        DIM,
        hc_dim,
        hc_count,
        BLOCK_A=block_a,
        BLOCK_B=block_b,
        W_SHARED=norm_weight.numel() == hc_dim,
        EPS=eps,
        num_warps=num_warps,
    )
    return out, y


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ship entry: v4 for large splittable rows, the baseline kernel for
    everything else (small batches, strided residuals, hidden sizes that do
    not split into two power-of-two segments or exceed _MAX_HC_DIM).

    Fallback outputs are bitwise identical to ``_hc_combine_norm``
    (same kernel); the row_split path differs from it only by bf16 reduction-order
    noise in ``y`` (``out`` is bitwise identical).
    """
    N, DIM = residual.shape
    hc_dim = DIM // hc_count
    if N >= _MIN_ROW_TOKENS and residual.is_contiguous() and _split_supported(hc_dim):
        impl = _hc_combine_norm_row_split
    else:
        impl = _hc_combine_norm
    return impl(residual, block_output, injection_logits, norm_weight, eps, hc_count)


# Mix paths: crossover thresholds tuned on gfx936 inside CUDA Graph.
_COMBINE_NORM_ROW_SPLIT_MIN_T = 320
_DOWN_SILU_FUSED_MAX_T = 1
_UP_GATE_MIX_GEMV_MAX_T = 1


# ---------------------------------------------------------------------------
# 1. Grouped Gemma RMSNorm (for `hc_mix`)
# ---------------------------------------------------------------------------


@triton.jit
def _hc_grouped_rmsnorm_kernel(
    res_ptr,
    w_ptr,
    y_ptr,
    stride_res,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)

    row = tl.program_id(0)
    stream = tl.program_id(1)
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    w_offs = offs_inner if W_SHARED else offs

    x = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0).to(tl.float32)
    sum_sq = tl.sum(tl.sum(x * x, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    w = tl.load(w_ptr + w_offs, mask_inner, other=0.0).to(tl.float32)
    y = x * rrms
    y += y * w
    tl.store(y_ptr + row * stride_y + offs, y, mask=mask_inner)


@triton.jit
def _hc_grouped_rmsnorm_row_split_kernel(
    res_ptr,
    w_ptr,
    y_ptr,
    DIM: tl.constexpr,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    s = tl.arange(0, HC)
    ia = tl.arange(0, BLOCK_A)
    ib = tl.arange(0, BLOCK_B)
    s_off = s[:, None] * HC_DIM
    base = row * DIM + s_off

    offs_a = base + ia[None, :]
    offs_b = base + (BLOCK_A + ib)[None, :]
    offs_w_a = ia[None, :] if W_SHARED else s_off + ia[None, :]
    offs_w_b = (BLOCK_A + ib)[None, :] if W_SHARED else s_off + (BLOCK_A + ib)[None, :]

    xa = tl.load(res_ptr + offs_a).to(tl.float32)
    xb = tl.load(res_ptr + offs_b).to(tl.float32)
    sum_sq = tl.sum(xa * xa, axis=1) + tl.sum(xb * xb, axis=1)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    wa = tl.load(w_ptr + offs_w_a).to(tl.float32)
    wb = tl.load(w_ptr + offs_w_b).to(tl.float32)
    ya = xa * rrms[:, None]
    ya += ya * wa
    yb = xb * rrms[:, None]
    yb += yb * wb
    tl.store(y_ptr + offs_a, ya)
    tl.store(y_ptr + offs_b, yb)


# ---------------------------------------------------------------------------
# 2. Zero-copy split + SiLU (post `F.linear`) & fused small-T `down_proj + silu`
# ---------------------------------------------------------------------------


@triton.jit
def _hc_split_silu_kernel(
    down_ptr,
    lora_ptr,
    inj_ptr,
    stride_down,
    stride_lora,
    stride_inj,
    N_TOKENS,
    LOWRANK: tl.constexpr,
    LOWRANK_PAD: tl.constexpr,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    WRITE_INJ: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    rows = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < N_TOKENS

    cols = tl.arange(0, LOWRANK_PAD)
    col_mask = cols < LOWRANK
    mask = row_mask[:, None] & col_mask[None, :]

    x = tl.load(
        down_ptr + rows[:, None] * stride_down + cols[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    xs = x * (1.0 / HC)
    y = xs * tl.sigmoid(xs)
    tl.store(
        lora_ptr + rows[:, None] * stride_lora + cols[None, :],
        y.to(lora_ptr.dtype.element_ty),
        mask=mask,
    )

    if WRITE_INJ:
        icols = tl.arange(0, HC_PAD)
        imask = row_mask[:, None] & (icols[None, :] < HC)
        inj = tl.load(
            down_ptr + rows[:, None] * stride_down + (LOWRANK + icols)[None, :],
            mask=imask,
            other=0.0,
        )
        tl.store(
            inj_ptr + rows[:, None] * stride_inj + icols[None, :],
            inj,
            mask=imask,
        )


@triton.jit
def _hc_down_silu_gemv_kernel(
    xn_ptr,
    w_down_ptr,
    lora_ptr,
    inj_ptr,
    stride_xn,
    stride_w,
    stride_lora,
    stride_inj,
    N_USEFUL,
    HYPER_H: tl.constexpr,
    LOWRANK: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WRITE_INJ: tl.constexpr,
) -> None:
    """Fused ``xn[t] @ w_down[:N_USEFUL]^T`` + ``split_silu`` for ultra-small T."""
    pid_n = tl.program_id(0)
    t = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N_USEFUL

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    xn_row = xn_ptr + t * stride_xn
    w_base = w_down_ptr + offs_n[:, None] * stride_w

    for k0 in tl.static_range(0, HYPER_H, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < HYPER_H
        x = tl.load(xn_row + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        w = tl.load(
            w_base + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)

    lora_mask = offs_n < LOWRANK
    xs = acc * (1.0 / HC)
    lora_val = (xs * tl.sigmoid(xs)).to(lora_ptr.dtype.element_ty)
    tl.store(lora_ptr + t * stride_lora + offs_n, lora_val, mask=mask_n & lora_mask)

    if WRITE_INJ:
        inj_mask = mask_n & (offs_n >= LOWRANK) & (offs_n < LOWRANK + HC)
        tl.store(
            inj_ptr + t * stride_inj + (offs_n - LOWRANK),
            acc.to(inj_ptr.dtype.element_ty),
            mask=inj_mask,
        )


# ---------------------------------------------------------------------------
# 3. Fused `up_proj + sigmoid + gate_mix` (ZERO `[T, HC*H]` gate HBM traffic!)
# ---------------------------------------------------------------------------


@triton.jit
def _hc_up_gate_mix_gemv_kernel(
    lora_ptr,
    w_up_ptr,
    xn_ptr,
    out_ptr,
    stride_lora,
    stride_w,
    stride_xn,
    stride_out,
    H: tl.constexpr,
    LOWRANK: tl.constexpr,
    LOWRANK_PAD: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
) -> None:
    """Fused ``up_proj + gate_mix`` for ultra-small ``T`` (1 CTA per (H-tile, t))."""
    pid_h = tl.program_id(0)
    t = tl.program_id(1)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    offs_r = tl.arange(0, LOWRANK_PAD)
    mask_r = offs_r < LOWRANK

    # Load lora_silu[t, :LOWRANK] once and reuse across all HC streams.
    lv = tl.load(lora_ptr + t * stride_lora + offs_r, mask=mask_r, other=0.0).to(
        tl.float32
    )

    mix = tl.zeros((BLOCK_H,), dtype=tl.float32)
    xn_row = xn_ptr + t * stride_xn
    for s in tl.static_range(0, HC):
        row_ids = s * H + offs_h
        w = tl.load(
            w_up_ptr + row_ids[:, None] * stride_w + offs_r[None, :],
            mask=mask_h[:, None] & mask_r[None, :],
            other=0.0,
        ).to(tl.float32)
        g = tl.sum(w * lv[None, :], axis=1)
        xv = tl.load(xn_row + row_ids, mask=mask_h, other=0.0).to(tl.float32)
        mix += tl.sigmoid(g) * xv

    out = (mix * (1.0 / HC)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + t * stride_out + offs_h, out, mask=mask_h)


@triton.jit
def _hc_up_gate_mix_dot_kernel(
    lora_ptr,
    w_up_ptr,
    xn_ptr,
    out_ptr,
    stride_lora,
    stride_w,
    stride_xn,
    stride_out,
    N_TOKENS,
    H: tl.constexpr,
    LOWRANK: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """MFMA ``tl.dot`` fused ``up_proj + sigmoid + gate_mix``.

    Computes ``out[m, h] = (1/HC) * sum_s sigmoid(lora[m] @ w_up[s*H + h]^T) * xn[m, s*H + h]``
    directly in registers with zero ``[T, HC*H]`` gate HBM traffic.
    """
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_m = offs_m < N_TOKENS
    mask_h = offs_h < H
    mask_mh = mask_m[:, None] & mask_h[None, :]

    mix = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)

    if LOWRANK <= BLOCK_K:
        # Single-shot load of lora [BLOCK_M, LOWRANK] reused across all HC streams!
        offs_k = tl.arange(0, BLOCK_K)
        mask_k = offs_k < LOWRANK
        a = tl.load(
            lora_ptr + offs_m[:, None] * stride_lora + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        for s in tl.static_range(0, HC):
            w_rows = s * H + offs_h
            b = tl.load(
                w_up_ptr + w_rows[None, :] * stride_w + offs_k[:, None],
                mask=mask_k[:, None] & mask_h[None, :],
                other=0.0,
            )
            g = tl.dot(a, b, out_dtype=tl.float32)
            xv = tl.load(
                xn_ptr + offs_m[:, None] * stride_xn + w_rows[None, :],
                mask=mask_mh,
                other=0.0,
            ).to(tl.float32)
            mix += tl.sigmoid(g) * xv
    else:
        for s in tl.static_range(0, HC):
            w_rows = s * H + offs_h
            g = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
            for k0 in tl.static_range(0, LOWRANK, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                mask_k = offs_k < LOWRANK
                a = tl.load(
                    lora_ptr + offs_m[:, None] * stride_lora + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                b = tl.load(
                    w_up_ptr + w_rows[None, :] * stride_w + offs_k[:, None],
                    mask=mask_k[:, None] & mask_h[None, :],
                    other=0.0,
                )
                g = tl.dot(a, b, acc=g, out_dtype=tl.float32)
            xv = tl.load(
                xn_ptr + offs_m[:, None] * stride_xn + w_rows[None, :],
                mask=mask_mh,
                other=0.0,
            ).to(tl.float32)
            mix += tl.sigmoid(g) * xv

    out = (mix * (1.0 / HC)).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + offs_m[:, None] * stride_out + offs_h[None, :],
        out,
        mask=mask_mh,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _run_combine_norm_into(
    block_output: torch.Tensor,
    hidden_states: torch.Tensor,
    prev_injection: torch.Tensor,
    norm_weight: torch.Tensor,
    out_hidden_states: torch.Tensor,
    out_xn: torch.Tensor,
    eps: float,
    hc_count: int,
) -> None:
    T, dim = hidden_states.shape
    hc_dim = dim // hc_count
    w_shared = norm_weight.numel() == hc_dim
    if (
        T >= _COMBINE_NORM_ROW_SPLIT_MIN_T
        and hidden_states.is_contiguous()
        and out_hidden_states.is_contiguous()
        and out_xn.is_contiguous()
        and _split_supported(hc_dim)
    ):
        block_a, block_b = _split(hc_dim)
        _hc_combine_norm_row_split_kernel[(T,)](
            block_output,
            hidden_states,
            prev_injection,
            norm_weight,
            out_hidden_states,
            out_xn,
            block_output.stride(0),
            prev_injection.stride(0),
            dim,
            hc_dim,
            hc_count,
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            W_SHARED=w_shared,
            EPS=eps,
            num_warps=4,
        )
    else:
        _hc_combine_norm_kernel[(T, hc_count)](
            block_output,
            hidden_states,
            prev_injection,
            norm_weight,
            out_hidden_states,
            out_xn,
            block_output.stride(0),
            hidden_states.stride(0),
            prev_injection.stride(0),
            out_hidden_states.stride(0),
            out_xn.stride(0),
            hc_dim,
            hc_count,
            W_SHARED=w_shared,
            EPS=eps,
            BLOCK_SIZE=512,
            launch_pdl=False,
        )


def _run_grouped_rmsnorm_into(
    hidden_states: torch.Tensor,
    norm_weight: torch.Tensor,
    out_xn: torch.Tensor,
    eps: float,
    hc_count: int,
) -> None:
    T, dim = hidden_states.shape
    hc_dim = dim // hc_count
    w_shared = norm_weight.numel() == hc_dim
    if (
        T >= _COMBINE_NORM_ROW_SPLIT_MIN_T
        and hidden_states.is_contiguous()
        and out_xn.is_contiguous()
        and _split_supported(hc_dim)
    ):
        block_a, block_b = _split(hc_dim)
        _hc_grouped_rmsnorm_row_split_kernel[(T,)](
            hidden_states,
            norm_weight,
            out_xn,
            dim,
            hc_dim,
            hc_count,
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            W_SHARED=w_shared,
            EPS=eps,
            num_warps=4,
        )
    else:
        _hc_grouped_rmsnorm_kernel[(T, hc_count)](
            hidden_states,
            norm_weight,
            out_xn,
            hidden_states.stride(0),
            out_xn.stride(0),
            hc_dim,
            hc_count,
            W_SHARED=w_shared,
            EPS=eps,
            BLOCK_SIZE=512,
            num_warps=4,
        )


def _run_mix_tail(
    xn: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
    out_block_input: torch.Tensor,
    out_new_injection: torch.Tensor | None,
    hc_count: int,
    use_combine: bool,
) -> None:
    T, hyper_h = xn.shape
    h = hyper_h // hc_count
    lowrank = w_up.size(1)
    lowrank_pad = triton.next_power_of_2(lowrank)
    hc_pad = triton.next_power_of_2(hc_count)

    lora_silu = xn.new_empty((T, lowrank))
    inj_arg = out_new_injection if (use_combine and out_new_injection is not None) else lora_silu
    inj_stride = inj_arg.stride(0)

    # Step 2: down_proj + split_silu
    if T <= _DOWN_SILU_FUSED_MAX_T:
        n_useful = (lowrank + hc_count) if use_combine else lowrank
        block_n = 4
        block_k = 512
        grid = (triton.cdiv(n_useful, block_n), T)
        _hc_down_silu_gemv_kernel[grid](
            xn,
            w_down_inject,
            lora_silu,
            inj_arg,
            xn.stride(0),
            w_down_inject.stride(0),
            lora_silu.stride(0),
            inj_stride,
            n_useful,
            HYPER_H=hyper_h,
            LOWRANK=lowrank,
            HC=hc_count,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            WRITE_INJ=use_combine,
            num_warps=4,
        )
    else:
        down_all = F.linear(xn, w_down_inject)
        rows_per_cta = 4 if T >= 16 else 1
        grid = (triton.cdiv(T, rows_per_cta),)
        _hc_split_silu_kernel[grid](
            down_all,
            lora_silu,
            inj_arg,
            down_all.stride(0),
            lora_silu.stride(0),
            inj_stride,
            T,
            LOWRANK=lowrank,
            LOWRANK_PAD=lowrank_pad,
            HC=hc_count,
            HC_PAD=hc_pad,
            ROWS_PER_CTA=rows_per_cta,
            WRITE_INJ=use_combine,
            num_warps=4,
        )

    # Step 3: fused up_proj + sigmoid + gate_mix
    if T <= _UP_GATE_MIX_GEMV_MAX_T:
        block_h = 16
        grid = (triton.cdiv(h, block_h), T)
        _hc_up_gate_mix_gemv_kernel[grid](
            lora_silu,
            w_up,
            xn,
            out_block_input,
            lora_silu.stride(0),
            w_up.stride(0),
            xn.stride(0),
            out_block_input.stride(0),
            H=h,
            LOWRANK=lowrank,
            LOWRANK_PAD=lowrank_pad,
            HC=hc_count,
            BLOCK_H=block_h,
            num_warps=4,
        )
    else:
        block_k = min(256, lowrank_pad)
        if T <= 16:
            block_m, block_h, num_warps = 16, 32, 4
        elif T <= 64:
            block_m, block_h, num_warps = 32, 32, 4
        else:
            block_m, block_h, num_warps = 64, 64, 8
        grid = (triton.cdiv(h, block_h), triton.cdiv(T, block_m))
        _hc_up_gate_mix_dot_kernel[grid](
            lora_silu,
            w_up,
            xn,
            out_block_input,
            lora_silu.stride(0),
            w_up.stride(0),
            xn.stride(0),
            out_block_input.stride(0),
            T,
            H=h,
            LOWRANK=lowrank,
            HC=hc_count,
            BLOCK_M=block_m,
            BLOCK_H=block_h,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )


# ---------------------------------------------------------------------------
# Public mix APIs
# ---------------------------------------------------------------------------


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
    """Fused HyperConnection ``combine_and_mix`` (combine + norm + down/silu + up/gate_mix)."""
    T, hyper_h = hidden_states.shape
    assert hyper_h % hc_count == 0
    h = hyper_h // hc_count
    assert block_output.shape == (T, h)
    assert prev_injection.shape == (T, hc_count)
    assert norm_weight.is_contiguous() and norm_weight.numel() in (h, hyper_h)
    assert w_up.size(0) == hyper_h and w_down_inject.size(1) == hyper_h

    if out_hidden_states is None:
        out_hidden_states = torch.empty_like(hidden_states)
    if out_block_input is None:
        out_block_input = hidden_states.new_empty((T, h))
    if use_combine and out_new_injection is None:
        out_new_injection = hidden_states.new_empty((T, hc_count))
    if T == 0:
        return out_hidden_states, out_block_input, (out_new_injection if use_combine else None)

    xn = hidden_states.new_empty(hidden_states.shape)
    _run_combine_norm_into(
        block_output,
        hidden_states,
        prev_injection,
        norm_weight,
        out_hidden_states,
        xn,
        eps,
        hc_count,
    )
    _run_mix_tail(
        xn,
        w_down_inject,
        w_up,
        out_block_input,
        out_new_injection if use_combine else None,
        hc_count,
        use_combine,
    )
    return out_hidden_states, out_block_input, (out_new_injection if use_combine else None)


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
    """Fused HyperConnection ``mix`` (grouped norm + down/silu + up/gate_mix)."""
    T, hyper_h = hidden_states.shape
    assert hyper_h % hc_count == 0
    h = hyper_h // hc_count
    assert norm_weight.is_contiguous() and norm_weight.numel() in (h, hyper_h)
    assert w_up.size(0) == hyper_h and w_down_inject.size(1) == hyper_h

    if out_block_input is None:
        out_block_input = hidden_states.new_empty((T, h))
    if use_combine and out_new_injection is None:
        out_new_injection = hidden_states.new_empty((T, hc_count))
    if T == 0:
        return hidden_states, out_block_input, (out_new_injection if use_combine else None)

    xn = hidden_states.new_empty(hidden_states.shape)
    _run_grouped_rmsnorm_into(hidden_states, norm_weight, xn, eps, hc_count)
    _run_mix_tail(
        xn,
        w_down_inject,
        w_up,
        out_block_input,
        out_new_injection if use_combine else None,
        hc_count,
        use_combine,
    )
    return hidden_states, out_block_input, (out_new_injection if use_combine else None)


__all__ = ["hc_combine_and_mix", "hc_combine_norm", "hc_mix"]
