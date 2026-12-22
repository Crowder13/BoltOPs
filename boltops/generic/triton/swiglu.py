# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2019-2025, NVIDIA CORPORATION. All rights reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Bias-free SwiGLU training kernels. See docs/ops/generic/swiglu.md for provenance."""

from __future__ import annotations

from functools import cache

import torch
import triton
import triton.language as tl


_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_TILE_COLS = 2048
_MR_MAX_COLS = 1024
_INT32_MAX = (1 << 31) - 1
_BWD_ALIGNMENT = 16  # Vectorized build audited for NaN bit patterns.
_FP32_MIN_NORMAL = 2.0 ** -126
_RECIP_MIN_GATE = tl.constexpr(-87.0)


def _config(n_cols: int, cap: int = 2048):
    """Tile size: the row length rounded up to a power of two, capped; warps scale with the tile."""
    block = min(cap, max(64, triton.next_power_of_2(n_cols)))
    return block, (4 if block >= 1024 else 2)


@triton.jit
def _sigmoid_fast(x):
    """Exp2 and non-IEEE division used by the generic optimized path."""
    return tl.fdiv(1.0, 1.0 + tl.exp2(-x * 1.4426950408889634), ieee_rounding=False)


@triton.jit
def _act(gate_raw, up_raw, clamp, CLAMP: tl.constexpr):
    if CLAMP:
        gate = tl.minimum(gate_raw, clamp)
        up = tl.minimum(tl.maximum(up_raw, -clamp), clamp)
    else:
        gate = gate_raw
        up = up_raw
    sig = _sigmoid_fast(gate)
    return gate, up, sig


@triton.jit
def _masks(gate_raw, up_raw, clamp, INCL: tl.constexpr):
    if INCL:
        gm = (gate_raw <= clamp).to(tl.float32)
        lm = ((up_raw >= -clamp) & (up_raw <= clamp)).to(tl.float32)
    else:
        gm = (gate_raw < clamp).to(tl.float32)
        lm = ((up_raw > -clamp) & (up_raw < clamp)).to(tl.float32)
    return gm, lm


@triton.jit
def _fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    n_cols,
    x_row_stride,
    out_row_stride,
    clamp,
    BLOCK: tl.constexpr,
    CLAMP: tl.constexpr,
    WEIGHTED: tl.constexpr,
    MASKED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x_row = x_ptr + row * x_row_stride
    if MASKED:
        mask = cols < n_cols
        gate_raw = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        up_raw = tl.load(x_row + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        gate_raw = tl.load(x_row + cols).to(tl.float32)
        up_raw = tl.load(x_row + n_cols + cols).to(tl.float32)
    gate, up, sig = _act(gate_raw, up_raw, clamp, CLAMP)
    out = gate * sig * up
    if WEIGHTED:
        out = out * tl.load(w_ptr + row).to(tl.float32)
    if MASKED:
        tl.store(out_ptr + row * out_row_stride + cols,
                 out.to(out_ptr.dtype.element_ty), mask=cols < n_cols)
    else:
        tl.store(out_ptr + row * out_row_stride + cols, out.to(out_ptr.dtype.element_ty))


@triton.jit
def _bwd_kernel(
    grad_ptr,
    x_ptr,
    dx_ptr,
    n_cols,
    grad_row_stride,
    x_row_stride,
    dx_row_stride,
    clamp,
    BLOCK: tl.constexpr,
    CLAMP: tl.constexpr,
    INCL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    x_row = x_ptr + row * x_row_stride
    g = tl.load(grad_ptr + row * grad_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    gate_raw = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    up_raw = tl.load(x_row + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    gate, up, sig = _act(gate_raw, up_raw, clamp, CLAMP)
    d_gate = g * sig * (1.0 + gate * (1.0 - sig)) * up
    d_up = g * (gate * sig)
    if CLAMP:
        gm, lm = _masks(gate_raw, up_raw, clamp, INCL)
        d_gate = d_gate * gm
        d_up = d_up * lm
    dx_row = dx_ptr + row * dx_row_stride
    out_ty = dx_ptr.dtype.element_ty
    tl.store(dx_row + cols, d_gate.to(out_ty), mask=mask)
    tl.store(dx_row + n_cols + cols, d_up.to(out_ty), mask=mask)


@triton.jit
def _wbwd_tile(
    g_row, x_row, dx_row, w, clamp, n_cols, start,
    BLOCK: tl.constexpr, CLAMP: tl.constexpr, INCL: tl.constexpr, MASKED: tl.constexpr,
):
    """One BLOCK-wide column tile of the weighted backward; returns its d_w contribution."""
    cols = start + tl.arange(0, BLOCK)
    out_ty = dx_row.dtype.element_ty
    mask = cols < n_cols
    if MASKED:
        g = tl.load(g_row + cols, mask=mask, other=0.0).to(tl.float32)
        gate_raw = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        up_raw = tl.load(x_row + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        g = tl.load(g_row + cols).to(tl.float32)
        gate_raw = tl.load(x_row + cols).to(tl.float32)
        up_raw = tl.load(x_row + n_cols + cols).to(tl.float32)
    gate, up, sig = _act(gate_raw, up_raw, clamp, CLAMP)
    contrib = gate * sig * up * g
    gw = g * w
    d_gate = gw * sig * (1.0 + gate * (1.0 - sig)) * up
    d_up = gw * (gate * sig)
    if CLAMP:
        gm, lm = _masks(gate_raw, up_raw, clamp, INCL)
        d_gate = d_gate * gm
        d_up = d_up * lm
    if MASKED:
        tl.store(dx_row + cols, d_gate.to(out_ty), mask=mask)
        tl.store(dx_row + n_cols + cols, d_up.to(out_ty), mask=mask)
        contrib = tl.where(mask, contrib, 0.0)
    else:
        tl.store(dx_row + cols, d_gate.to(out_ty))
        tl.store(dx_row + n_cols + cols, d_up.to(out_ty))
    return contrib


@triton.jit
def _weighted_bwd_kernel(
    grad_ptr,
    x_ptr,
    w_ptr,
    dx_ptr,
    dw_ptr,
    n_cols,
    grad_row_stride,
    x_row_stride,
    dx_row_stride,
    clamp,
    BLOCK: tl.constexpr,
    CLAMP: tl.constexpr,
    INCL: tl.constexpr,
    MASKED: tl.constexpr,
    TILES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * x_row_stride
    g_row = grad_ptr + row * grad_row_stride
    dx_row = dx_ptr + row * dx_row_stride
    w = tl.load(w_ptr + row).to(tl.float32)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    if TILES > 0:
        # Tile count known at compile time: unroll so the loads/stores of the usual
        # single tile schedule as straight-line code instead of a runtime loop.
        for ti in tl.static_range(TILES):
            acc += _wbwd_tile(g_row, x_row, dx_row, w, clamp, n_cols, ti * BLOCK,
                              BLOCK, CLAMP, INCL, MASKED)
    else:
        for start in range(0, n_cols, BLOCK):
            acc += _wbwd_tile(g_row, x_row, dx_row, w, clamp, n_cols, start,
                              BLOCK, CLAMP, INCL, MASKED)
    tl.store(dw_ptr + row, tl.sum(acc, axis=0).to(dw_ptr.dtype.element_ty))


# HIP contiguous fast paths.


@triton.jit
def _sigmoid_normal_reciprocal(gate):
    # In this domain the denominator is in [1, 2**126).
    d = 1.0 + tl.exp2(gate * -1.4426950408889634)
    r = tl.inline_asm_elementwise('v_rcp_f32 $0, $1', '=v,v', [d], tl.float32,
                                  is_pure=True, pack=1)
    return tl.fma(tl.fma(-d, r, 1.0), r, r)


@triton.jit
def _sigmoid_guarded(gate):
    # If any lane fails the range check (including NaN and -inf), keep the
    # baseline division for the whole tile. Do not enable FTZ.
    if tl.min((gate >= _RECIP_MIN_GATE).to(tl.int32), 0):
        sig = _sigmoid_normal_reciprocal(gate)
    else:
        sig = _sigmoid_fast(gate)
    return sig


@triton.jit
def _reciprocal_scaled(d):
    # For this sigmoid d >= 1. Scaling by a power of two keeps the seed
    # reciprocal normal for any finite d. Rescale *before* refinement so the
    # final FMA rounds directly to the subnormal result when needed.
    r = tl.inline_asm_elementwise('v_rcp_f32 $0, $1', '=v,v', [d * 0.125],
                                  tl.float32, is_pure=True, pack=1)
    q = r * 0.125
    return tl.fma(tl.fma(-d, q, 1.), q, q)


@triton.jit
def _reciprocal_fixup(q, d):
    # exp2 can overflow for very negative gates: fixup returns +0 for 1/+inf.
    return tl.inline_asm_elementwise('v_div_fixup_f32 $0, $1, $2, 1.0', '=v,v,v',
                                     [q, d], tl.float32, is_pure=True, pack=1)


@triton.jit
def _sigmoid_scaled_reciprocal(gate):
    d = 1.0 + tl.exp2(gate * -1.4426950408889634)
    return _reciprocal_fixup(_reciprocal_scaled(d), d)


@triton.jit
def _minnum(a, b):
    return tl.minimum(a, b, propagate_nan=tl.PropagateNan.NONE)


@triton.jit
def _sigmoid_guarded_clamped_bf16(gate_raw, gate):
    # Positive clamp remains above the threshold, and minnum replaces NaNs
    # with clamp. The ordered comparison is false for an all-NaN raw tile,
    # so it still uses the normal path. The set of slow tiles is unchanged.
    if tl.reduce(gate_raw, 0, _minnum) < _RECIP_MIN_GATE:
        sig = _sigmoid_scaled_reciprocal(gate)
    else:
        sig = _sigmoid_normal_reciprocal(gate)
    return sig


@triton.jit
def _fwd_kernel_opt(
    x,
    w,
    y,
    clamp,
    F: tl.constexpr,
    WEIGHTED: tl.constexpr,
    CLAMP: tl.constexpr,
    BLOCK: tl.constexpr = _TILE_COLS,
    SCALED_GUARD: tl.constexpr = False,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    xo = row * (2 * F) + col
    gate_raw = tl.load(x + xo).to(tl.float32)
    up = tl.load(x + xo + F).to(tl.float32)
    gate = gate_raw
    if CLAMP:
        gate = tl.minimum(gate_raw, clamp, propagate_nan=tl.PropagateNan.NONE)
        up = tl.minimum(tl.maximum(up, -clamp), clamp)
    if SCALED_GUARD:
        tl.static_assert(CLAMP and WEIGHTED and F == BLOCK)
        sig = _sigmoid_guarded_clamped_bf16(gate_raw, gate)
    else:
        sig = _sigmoid_guarded(gate)
    val = (gate * sig) * up
    if WEIGHTED:
        val = val * tl.load(w + row).to(tl.float32)
    tl.store(y + row * F + col, val.to(y.dtype.element_ty))


def _launch_fwd(x, w, out, clamp):
    rows, f = out.shape
    clamped = clamp > 0
    # Audited 1-tile BF16 router path; keep the general and unclamped paths.
    scaled_guard = w is not None and clamped and f == _TILE_COLS
    # gfx938 tuning: dense without clamp uses four warps; the other cases use two.
    return _fwd_kernel_opt[(rows, f // _TILE_COLS)](
        x, w if w is not None else x, out, clamp, f, w is not None, clamped,
        SCALED_GUARD=scaled_guard, num_warps=2 if w is not None or clamped else 4,
    )


@triton.jit
def _bwd_kernel_opt(
    g_ptr, x_ptr, dx_ptr, clamp, F: tl.constexpr, BLOCK: tl.constexpr,
    CLAMP: tl.constexpr, INCL: tl.constexpr, REUSE_CLAMP_MASKS: tl.constexpr = False,
):
    tl.static_assert(F % BLOCK == 0)
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    i = row * (2 * F) + col
    g = tl.load(g_ptr + row * F + col).to(tl.float32)
    gate_raw = tl.load(x_ptr + i).to(tl.float32)
    up_raw = tl.load(x_ptr + i + F).to(tl.float32)
    gate, up = gate_raw, up_raw
    if REUSE_CLAMP_MASKS:
        tl.static_assert(CLAMP)
        if INCL:
            gm, lm = gate_raw <= clamp, tl.abs(up_raw) <= clamp
        else:
            gm, lm = gate_raw < clamp, tl.abs(up_raw) < clamp
        gate = tl.where(gm, gate_raw, clamp)
        # NaN fails both ordered tests, so gate becomes +clamp and up -clamp
        # as in the minnum/maxnum path. In-range signed zeros pass unchanged.
        up = tl.where(lm, up_raw, tl.where(up_raw >= 0., clamp, -clamp))
    elif CLAMP:
        gate = tl.minimum(gate_raw, clamp)
        up = tl.minimum(tl.maximum(up_raw, -clamp), clamp)

    # Use the original tl.sigmoid denominator spelling. Changing it to
    # exp2(gate * -log2e) can change the sign of an unclamped NaN.
    d = 1.0 + tl.exp(-gate)
    sig = _reciprocal_fixup(_reciprocal_scaled(d), d)
    d_gate = g * sig * (1.0 + gate * (1.0 - sig)) * up
    d_up = g * (gate * sig)
    if CLAMP:
        if not REUSE_CLAMP_MASKS:
            if INCL:
                gm, lm = gate_raw <= clamp, tl.abs(up_raw) <= clamp
            else:
                gm, lm = gate_raw < clamp, tl.abs(up_raw) < clamp
        # Keep the original multiplies, including when the masks are zero.
        gm, lm = gm.to(tl.float32), lm.to(tl.float32)
        d_gate, d_up = d_gate * gm, d_up * lm
    tl.store(dx_ptr + i, d_gate.to(dx_ptr.dtype.element_ty))
    tl.store(dx_ptr + i + F, d_up.to(dx_ptr.dtype.element_ty))


def _launch_unweighted_bwd(g, x, dx, clamp, incl):
    rows, cols = g.shape
    # Larger complete tiles improve throughput on wider rows; M is not specialized.
    block = 2 * _TILE_COLS if cols % (2 * _TILE_COLS) == 0 else _TILE_COLS
    clamped = clamp > 0
    warps = 2 if clamped and block == _TILE_COLS else 4
    # Strict bounds can substitute +/-clamp at equality only when the FP32
    # clamp stays positive (not +0, which could lose a raw -0). Keep all tiny
    # strict clamps and the 4-wave layout on the pre-reuse path.
    reuse = clamped and block == _TILE_COLS and (
        incl or clamp >= _FP32_MIN_NORMAL
    )
    return _bwd_kernel_opt[(rows, cols // block)](
        g, x, dx, clamp, F=cols, BLOCK=block, CLAMP=clamped, INCL=incl if clamped else False,
        REUSE_CLAMP_MASKS=reuse,
        num_warps=warps,
    )


@triton.jit
def _logical_or(a, b):
    return a | b


@triton.jit
def _weighted_bwd_kernel_opt(
    g_ptr, x_ptr, w_ptr, dx_ptr, dw_ptr, clamp, F: tl.constexpr, INCL: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, F)
    i = row * (2 * F) + col
    w = tl.load(w_ptr + row).to(tl.float32)
    g = tl.load(g_ptr + row * F + col).to(tl.float32)
    gate_raw = tl.load(x_ptr + i).to(tl.float32)
    up_raw = tl.load(x_ptr + i + F).to(tl.float32)
    gate = tl.minimum(gate_raw, clamp, propagate_nan=tl.PropagateNan.NONE)
    up = tl.minimum(tl.maximum(up_raw, -clamp), clamp)

    # clamp is nonnegative in FP32 and above the negative threshold. minnum
    # maps a NaN gate to clamp, so the ordered test below picks the same rows
    # for full division as testing the clamped gate. No FTZ or per-lane split.
    if tl.reduce(gate_raw < _RECIP_MIN_GATE, 0, _logical_or):
        sig = _sigmoid_fast(gate)
    else:
        sig = _sigmoid_normal_reciprocal(gate)

    gs = gate * sig
    gw = g * w
    d_gate = gw * sig * (1.0 + gate * (1.0 - sig)) * up
    d_up = gw * gs
    # One ordered comparison is equivalent to the two-sided up interval.
    # Keep the 0/1 multiplies: selecting literal zero could lose -0 or NaN.
    if INCL:
        gm, lm = gate_raw <= clamp, tl.abs(up_raw) <= clamp
    else:
        gm, lm = gate_raw < clamp, tl.abs(up_raw) < clamp
    gm, lm = gm.to(tl.float32), lm.to(tl.float32)
    d_gate = d_gate * gm
    d_up = d_up * lm
    # Match the previous one-tile accumulation and one-wave reduction order.
    contrib = 0.0 + (gs * up * g)
    tl.store(dx_ptr + i, d_gate.to(dx_ptr.dtype.element_ty))
    tl.store(dx_ptr + i + F, d_up.to(dx_ptr.dtype.element_ty))
    tl.store(dw_ptr + row, tl.sum(contrib, axis=0).to(dw_ptr.dtype.element_ty))


def _launch_weighted_bwd_clamped(g, x, w, dx, dw, clamp, incl):
    return _weighted_bwd_kernel_opt[(w.numel(),)](
        g, x, w, dx, dw, clamp, F=_TILE_COLS, INCL=incl, num_warps=1,
    )


# Short rows: tile several rows per program.


def _mr_config(n_cols: int):
    block = max(64, triton.next_power_of_2(n_cols))
    rows = max(1, min(16, 4096 // block))
    return rows, block, (8 if rows * block >= 8192 else 4)


@triton.jit
def _fwd_kernel_mr(
    x_ptr,
    w_ptr,
    out_ptr,
    n_rows,
    n_cols,
    x_row_stride,
    out_row_stride,
    clamp,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    CLAMP: tl.constexpr,
    WEIGHTED: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    rmask = rows < n_rows
    mask = rmask[:, None] & (cols < n_cols)[None, :]
    r64 = rows.to(tl.int64)
    xo = r64[:, None] * x_row_stride + cols[None, :]
    gate_raw = tl.load(x_ptr + xo, mask=mask, other=0.0).to(tl.float32)
    up_raw = tl.load(x_ptr + xo + n_cols, mask=mask, other=0.0).to(tl.float32)
    gate, up, sig = _act(gate_raw, up_raw, clamp, CLAMP)
    out = gate * sig * up
    if WEIGHTED:
        w = tl.load(w_ptr + r64, mask=rmask, other=0.0).to(tl.float32)
        out = out * w[:, None]
    oo = r64[:, None] * out_row_stride + cols[None, :]
    tl.store(out_ptr + oo, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _bwd_kernel_mr(
    grad_ptr,
    x_ptr,
    w_ptr,
    dx_ptr,
    dw_ptr,
    n_rows,
    n_cols,
    grad_row_stride,
    x_row_stride,
    dx_row_stride,
    clamp,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    CLAMP: tl.constexpr,
    INCL: tl.constexpr,
    WEIGHTED: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    rmask = rows < n_rows
    mask = rmask[:, None] & (cols < n_cols)[None, :]
    r64 = rows.to(tl.int64)
    xo = r64[:, None] * x_row_stride + cols[None, :]
    g = tl.load(grad_ptr + r64[:, None] * grad_row_stride + cols[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    gate_raw = tl.load(x_ptr + xo, mask=mask, other=0.0).to(tl.float32)
    up_raw = tl.load(x_ptr + xo + n_cols, mask=mask, other=0.0).to(tl.float32)
    gate, up, sig = _act(gate_raw, up_raw, clamp, CLAMP)
    if WEIGHTED:
        w = tl.load(w_ptr + r64, mask=rmask, other=0.0).to(tl.float32)
        dw = tl.sum(tl.where(mask, gate * sig * up * g, 0.0), axis=1)
        tl.store(dw_ptr + r64, dw.to(dw_ptr.dtype.element_ty), mask=rmask)
        g = g * w[:, None]
    d_gate = g * sig * (1.0 + gate * (1.0 - sig)) * up
    d_up = g * (gate * sig)
    if CLAMP:
        gm, lm = _masks(gate_raw, up_raw, clamp, INCL)
        d_gate = d_gate * gm
        d_up = d_up * lm
    do = r64[:, None] * dx_row_stride + cols[None, :]
    out_ty = dx_ptr.dtype.element_ty
    tl.store(dx_ptr + do, d_gate.to(out_ty), mask=mask)
    tl.store(dx_ptr + do + n_cols, d_up.to(out_ty), mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    """View t as [rows, last_dim] with a unit stride along the last dim (copies only if needed)."""
    t2 = t.reshape(-1, t.shape[-1])
    return t2 if t2.stride(-1) == 1 else t2.contiguous()


@cache
def _clamp_includes_boundaries() -> bool:
    """Read the installed PyTorch scalar-clamp subgradient once, on CPU."""
    from torch._subclasses.fake_tensor import unset_fake_temporarily

    with unset_fake_temporarily(), torch.inference_mode(False), torch.enable_grad():
        gate = torch.tensor(1.0, dtype=torch.float32, device="cpu", requires_grad=True)
        up = torch.tensor([-1.0, 1.0], dtype=torch.float32, device="cpu", requires_grad=True)
        dg, du = torch.autograd.grad(gate.clamp(max=1.0) + up.clamp(-1.0, 1.0).sum(), (gate, up))
        values = [dg.item(), *du.tolist()]
    if values not in ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]):
        raise RuntimeError(f"Unsupported scalar-clamp boundary gradients: {values}")
    return values[0] == 1.0


def _validate_x(x, *, backward=False):
    if x.ndim == 0 or x.shape[-1] == 0 or x.shape[-1] % 2:
        raise ValueError("x must have a positive even last dimension (2 * F)")
    if not x.is_cuda or x.layout != torch.strided:
        raise ValueError("x must be a strided CUDA/HIP tensor")
    if x.dtype not in _FLOAT_DTYPES and not (backward and x.dtype == torch.float8_e4m3fn):
        raise TypeError(f"unsupported SwiGLU input dtype: {x.dtype}")
    return x.numel() // x.shape[-1], x.shape[-1] // 2


def _row_weights(weights, x, rows):
    if weights is None:
        return None
    if weights.device != x.device or weights.layout != torch.strided or weights.numel() != rows:
        raise ValueError("weights must be strided, on x.device, and have one element per row")
    if weights.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"unsupported SwiGLU weights dtype: {weights.dtype}")
    return weights.reshape(-1).contiguous()


def _can_use_fast_path(x, cols):
    # Wide BF16 HIP rows with complete tiles and signed 32-bit byte offsets.
    # No arch allowlist: the inline assembly and tuning were audited on gfx938.
    return (
        torch.version.hip is not None and x.dtype == torch.bfloat16
        and x.is_contiguous() and cols % _TILE_COLS == 0
        and x.numel() * x.element_size() <= _INT32_MAX
    )


def swiglu_fwd(
    x: torch.Tensor, weights: torch.Tensor | None = None, clamp: float | None = None,
) -> torch.Tensor:
    rows, cols = _validate_x(x)
    w = _row_weights(weights, x, rows)
    c = float(clamp) if clamp is not None and clamp > 0 else 0.0
    out = torch.empty((rows, cols), dtype=x.dtype, device=x.device)
    if rows:
        with torch.cuda.device(x.device):
            if _can_use_fast_path(x, cols) and (w is None or w.dtype == torch.float32):
                _launch_fwd(x, w, out, c)
            else:
                x2 = _as_rows(x)
                if cols <= _MR_MAX_COLS:
                    r, block, warps = _mr_config(cols)
                    _fwd_kernel_mr[(triton.cdiv(rows, r),)](
                        x2, w if w is not None else x2, out, rows, cols,
                        x2.stride(0), out.stride(0), c,
                        ROWS=r, BLOCK=block, CLAMP=c > 0, WEIGHTED=w is not None, num_warps=warps,
                    )
                else:
                    block, warps = _config(cols)
                    _fwd_kernel[(rows, triton.cdiv(cols, block))](
                        x2, w if w is not None else x2, out, cols, x2.stride(0), out.stride(0), c,
                        BLOCK=block, CLAMP=c > 0, WEIGHTED=w is not None,
                        MASKED=bool(cols % block), num_warps=1 if 512 <= block <= 2048 else warps,
                    )
    return out.view(*x.shape[:-1], cols)


def _launch_bwd(g, x, w, dx, dw, c, incl):
    rows, cols = g.shape
    if cols <= _MR_MAX_COLS:
        r, block, warps = _mr_config(cols)
        _bwd_kernel_mr[(triton.cdiv(rows, r),)](
            g, x, w if w is not None else x, dx, dw if dw is not None else x,
            rows, cols, g.stride(0), x.stride(0), dx.stride(0), c,
            ROWS=r, BLOCK=block, CLAMP=c > 0, INCL=incl, WEIGHTED=w is not None, num_warps=warps,
        )
    elif w is None:
        block, warps = _config(cols)
        _bwd_kernel[(rows, triton.cdiv(cols, block))](
            g, x, dx, cols, g.stride(0), x.stride(0), dx.stride(0), c,
            BLOCK=block, CLAMP=c > 0, INCL=incl, num_warps=warps,
        )
    else:
        block, warps = _config(cols, cap=4096)
        tiles = triton.cdiv(cols, block)
        _weighted_bwd_kernel[(rows,)](
            g, x, w, dx, dw, cols, g.stride(0), x.stride(0), dx.stride(0), c,
            BLOCK=block, CLAMP=c > 0, INCL=incl, MASKED=bool(cols % block),
            TILES=tiles if tiles <= 8 else 0, num_warps=1 if 512 <= block <= 2048 else warps,
        )


def swiglu_bwd(
    grad: torch.Tensor, x: torch.Tensor, out_dtype: torch.dtype | None = None,
    weights: torch.Tensor | None = None, clamp: float | None = None, *,
    clamp_includes_boundaries: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    rows, cols = _validate_x(x, backward=True)
    if grad.device != x.device or grad.layout != torch.strided or grad.shape != (*x.shape[:-1], cols):
        raise ValueError("grad must be strided, on x.device, and have shape [..., F]")
    out_dtype = grad.dtype if out_dtype is None else out_dtype
    if grad.dtype not in _FLOAT_DTYPES or out_dtype not in _FLOAT_DTYPES:
        raise TypeError("grad and out_dtype must be BF16, FP16, or FP32")
    w = _row_weights(weights, x, rows)
    dx = torch.empty((rows, 2 * cols), dtype=out_dtype, device=x.device)
    dw = torch.empty_like(w) if w is not None else None
    if rows:
        c = float(clamp) if clamp is not None and clamp > 0 else 0.0
        incl = c > 0 and (
            _clamp_includes_boundaries() if clamp_includes_boundaries is None else clamp_includes_boundaries
        )
        fast = (
            _can_use_fast_path(x, cols) and grad.is_contiguous()
            and grad.dtype == out_dtype == torch.bfloat16
        )
        with torch.cuda.device(x.device):
            g2, x2 = _as_rows(grad), _as_rows(x)
            if fast and w is None and (x.data_ptr() | grad.data_ptr()) % _BWD_ALIGNMENT == 0:
                _launch_unweighted_bwd(g2, x2, dx, c, incl)
            elif fast and w is not None and w.dtype == torch.float32 and c > 0 and cols == _TILE_COLS:
                _launch_weighted_bwd_clamped(g2, x2, w, dx, dw, c, incl)
            else:
                _launch_bwd(g2, x2, w, dx, dw, c, incl)
    return dx.view(x.shape) if dw is None else (dx.view(x.shape), dw.view(weights.shape))
