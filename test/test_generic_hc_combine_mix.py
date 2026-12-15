# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Correctness, CUDA Graph replay, and optional performance tests for
``hc_combine_and_mix`` and ``hc_mix``.

Default ``pytest``: functional / edge-case correctness against an eager fp32
reference plus 50-replay CUDA/HIP Graph bit-exactness across dispatch regimes.
``pytest --bench``: CUDA-Graph timing across decode and prefill token counts.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from boltops.generic import hc_combine_and_mix, hc_combine_norm, hc_mix  # noqa: E402

DEVICE = "cuda"
GPU_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA/HIP device is required"
)

EPS = 1e-6
HC = 4
LORA_RANK = 256


def _make_inputs(
    num_tokens: int,
    hidden: int = 2048,
    *,
    weight_mode: str = "per-branch",
    w_down_rows: int = 272,
    seed: int = 2026,
):
    torch.manual_seed(seed)
    hyper_h = HC * hidden
    hs = (torch.randn((num_tokens, hyper_h), device=DEVICE, dtype=torch.bfloat16) * 0.5).contiguous()
    bo = (torch.randn((num_tokens, hidden), device=DEVICE, dtype=torch.bfloat16) * 0.5).contiguous()
    pinj = (torch.randn((num_tokens, HC), device=DEVICE, dtype=torch.bfloat16) * 0.5).contiguous()
    nw_len = hidden if weight_mode == "shared" else hyper_h
    nw = (torch.randn((nw_len,), device=DEVICE, dtype=torch.bfloat16) * 0.2).contiguous()
    w_down = (
        torch.randn((w_down_rows, hyper_h), device=DEVICE, dtype=torch.bfloat16)
        * (hyper_h ** -0.5)
    ).contiguous()
    w_up = (
        torch.randn((hyper_h, LORA_RANK), device=DEVICE, dtype=torch.bfloat16)
        * (LORA_RANK ** -0.5)
    ).contiguous()
    return bo, hs, pinj, nw, w_down, w_up


def _reference_fp32(
    bo: torch.Tensor | None,
    hs: torch.Tensor,
    pinj: torch.Tensor | None,
    nw: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    use_combine: bool = True,
):
    T, hyper_h = hs.shape
    hidden = hyper_h // HC
    if bo is not None:
        inj = 2.0 * torch.sigmoid(pinj.float() / HC)
        new_hs = (
            hs.view(T, HC, hidden).float() + bo.float().unsqueeze(1) * inj.unsqueeze(-1)
        ).to(torch.bfloat16)
    else:
        new_hs = hs.view(T, HC, hidden)

    nw_f = nw.float().view(1, hidden) if nw.numel() == hidden else nw.float().view(HC, hidden)
    nhf = new_hs.float()
    rrms = torch.rsqrt((nhf * nhf).mean(dim=-1, keepdim=True) + EPS)
    xn = (nhf * rrms * (1.0 + nw_f)).to(torch.bfloat16).view(T, hyper_h)

    down_all = F.linear(xn.float(), w_down.float())
    lora_raw = down_all[:, :LORA_RANK]
    new_inj = down_all[:, LORA_RANK : LORA_RANK + HC].to(torch.bfloat16) if use_combine else None
    xs = lora_raw / HC
    lora_silu = (xs * torch.sigmoid(xs)).to(torch.bfloat16)
    gate = F.linear(lora_silu.float(), w_up.float()).view(T, HC, hidden)
    bi = (torch.sigmoid(gate) * xn.view(T, HC, hidden).float()).mean(dim=1).to(torch.bfloat16)
    return new_hs.view(T, hyper_h), bi, new_inj


def _assert_cos_close(got: torch.Tensor, ref: torch.Tensor, min_cos: float = 0.9999):
    cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos >= min_cos, f"cosine similarity {cos:.7f} < {min_cos}"


@GPU_REQUIRED
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("weight_mode", ["per-branch", "shared"])
@pytest.mark.parametrize("use_combine", [True, False])
def test_hc_combine_and_mix_matches_reference(num_tokens, weight_mode, use_combine):
    w_down_rows = 272 if use_combine else LORA_RANK
    bo, hs, pinj, nw, w_down, w_up = _make_inputs(
        num_tokens, hidden=2048, weight_mode=weight_mode, w_down_rows=w_down_rows
    )
    ref_hs, ref_bi, ref_inj = _reference_fp32(
        bo, hs, pinj, nw, w_down, w_up, use_combine=use_combine
    )
    got_hs, got_bi, got_inj = hc_combine_and_mix(
        bo, hs, pinj, nw, w_down, w_up, eps=EPS, hc_count=HC, use_combine=use_combine
    )
    _assert_cos_close(got_hs, ref_hs)
    _assert_cos_close(got_bi, ref_bi)
    if use_combine:
        assert got_inj is not None
        _assert_cos_close(got_inj, ref_inj)
    else:
        assert got_inj is None


@GPU_REQUIRED
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("weight_mode", ["per-branch", "shared"])
@pytest.mark.parametrize("use_combine", [True, False])
def test_hc_mix_matches_reference(num_tokens, weight_mode, use_combine):
    w_down_rows = 260 if use_combine else LORA_RANK
    _, hs, _, nw, w_down, w_up = _make_inputs(
        num_tokens, hidden=2048, weight_mode=weight_mode, w_down_rows=w_down_rows
    )
    _, ref_bi, ref_inj = _reference_fp32(
        None, hs, None, nw, w_down, w_up, use_combine=use_combine
    )
    got_hs, got_bi, got_inj = hc_mix(
        hs, nw, w_down, w_up, eps=EPS, hc_count=HC, use_combine=use_combine
    )
    assert got_hs is hs
    _assert_cos_close(got_bi, ref_bi)
    if use_combine:
        assert got_inj is not None
        _assert_cos_close(got_inj, ref_inj)
    else:
        assert got_inj is None


@GPU_REQUIRED
@pytest.mark.parametrize("hidden", [2048, 2560])
def test_other_hidden_sizes_and_empty(hidden):
    # Empty T=0
    bo0, hs0, pinj0, nw0, w_down0, w_up0 = _make_inputs(0, hidden=hidden)
    oh0, ob0, oi0 = hc_combine_and_mix(bo0, hs0, pinj0, nw0, w_down0, w_up0, eps=EPS, hc_count=HC)
    assert oh0.shape == (0, HC * hidden) and ob0.shape == (0, hidden) and oi0.shape == (0, HC)
    _, mb0, mi0 = hc_mix(hs0, nw0, w_down0, w_up0, eps=EPS, hc_count=HC)
    assert mb0.shape == (0, hidden) and mi0.shape == (0, HC)

    # Non-power-of-two hidden=2560 at decode and prefill sizes
    for num_tokens in (1, 16, 320):
        bo, hs, pinj, nw, w_down, w_up = _make_inputs(num_tokens, hidden=hidden)
        ref_hs, ref_bi, ref_inj = _reference_fp32(bo, hs, pinj, nw, w_down, w_up)
        got_hs, got_bi, got_inj = hc_combine_and_mix(
            bo, hs, pinj, nw, w_down, w_up, eps=EPS, hc_count=HC
        )
        _assert_cos_close(got_hs, ref_hs)
        _assert_cos_close(got_bi, ref_bi)
        _assert_cos_close(got_inj, ref_inj)


@GPU_REQUIRED
@pytest.mark.parametrize("num_tokens", [1, 4, 32, 128, 256])
def test_cudagraph_replay_bit_exact(num_tokens):
    bo, hs, pinj, nw, w_down, w_up = _make_inputs(num_tokens, hidden=2048)
    ghs = torch.empty_like(hs)
    gbi = torch.empty((num_tokens, 2048), device=DEVICE, dtype=torch.bfloat16)
    ginj = torch.empty((num_tokens, HC), device=DEVICE, dtype=torch.bfloat16)

    for _ in range(3):
        hc_combine_and_mix(
            bo, hs, pinj, nw, w_down, w_up,
            eps=EPS, hc_count=HC, use_combine=True,
            out_hidden_states=ghs, out_block_input=gbi, out_new_injection=ginj,
        )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hc_combine_and_mix(
            bo, hs, pinj, nw, w_down, w_up,
            eps=EPS, hc_count=HC, use_combine=True,
            out_hidden_states=ghs, out_block_input=gbi, out_new_injection=ginj,
        )
    ehs, ebi, einj = hc_combine_and_mix(
        bo, hs, pinj, nw, w_down, w_up, eps=EPS, hc_count=HC, use_combine=True
    )
    torch.cuda.synchronize()

    for _ in range(50):
        ghs.zero_()
        gbi.zero_()
        ginj.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(ghs, ehs)
        assert torch.equal(gbi, ebi)
        assert torch.equal(ginj, einj)


# ---------------------------------------------------------------------------
# Performance benchmarks (skipped unless ``pytest --bench``).
# ---------------------------------------------------------------------------

_BENCH_TOKENS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def _unfused_combine_and_mix(bo, hs, pinj, nw, w_down, w_up):
    out_h, xn = hc_combine_norm(hs, bo, pinj, nw, EPS, HC)
    down_all = F.linear(xn, w_down)
    lowrank = down_all[:, :LORA_RANK]
    inj = down_all[:, LORA_RANK : LORA_RANK + HC].contiguous()
    xs = lowrank.float() * (1.0 / HC)
    lowrank = (xs * torch.sigmoid(xs)).to(torch.bfloat16)
    gate = F.linear(lowrank, w_up).view(-1, HC, bo.size(1))
    bi = (torch.sigmoid(gate.float()) * xn.view(-1, HC, bo.size(1)).float()).mean(dim=1).to(
        torch.bfloat16
    )
    return out_h, bi, inj


@GPU_REQUIRED
@pytest.mark.bench
@pytest.mark.parametrize("num_tokens", _BENCH_TOKENS)
def test_bench_hc_combine_and_mix(num_tokens, time_ms, bench_warmup, bench_repeat):
    bo, hs, pinj, nw, w_down, w_up = _make_inputs(num_tokens, hidden=2048)
    oh = torch.empty_like(hs)
    ob = torch.empty((num_tokens, 2048), device=DEVICE, dtype=torch.bfloat16)
    oi = torch.empty((num_tokens, HC), device=DEVICE, dtype=torch.bfloat16)

    base_ms = time_ms(
        lambda: _unfused_combine_and_mix(bo, hs, pinj, nw, w_down, w_up),
        bench_warmup,
        bench_repeat,
    )
    ship_ms = time_ms(
        lambda: hc_combine_and_mix(
            bo, hs, pinj, nw, w_down, w_up,
            eps=EPS, hc_count=HC, use_combine=True,
            out_hidden_states=oh, out_block_input=ob, out_new_injection=oi,
        ),
        bench_warmup,
        bench_repeat,
    )
    print(
        f"[bench] hc_combine_and_mix T={num_tokens}: "
        f"unfused {base_ms * 1000:.2f} us, fused {ship_ms * 1000:.2f} us "
        f"({base_ms / ship_ms:.2f}x)"
    )
