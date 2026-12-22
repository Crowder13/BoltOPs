# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""SwiGLU dispatch, numerical checks, and model-sized graph benchmarks."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from boltops.generic import swiglu_bwd, swiglu_fwd  # noqa: E402
from boltops.generic.triton import swiglu as impl  # noqa: E402

DEVICE = "cuda"
GPU_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP device is required")


def _torch_fwd(x, weights=None, clamp=None):
    a, b = x.float().chunk(2, dim=-1)
    if clamp is not None and clamp > 0:
        a, b = a.clamp(max=clamp), b.clamp(-clamp, clamp)
    y = F.silu(a) * b
    if weights is not None:
        y = y * weights.float().reshape(*x.shape[:-1], 1)
    return y.to(x.dtype)


def _torch_bwd(g, x, out_dtype, weights=None, clamp=None, *, inclusive=True):
    a, b = x.float().chunk(2, dim=-1)
    g = g.float()
    ga, gb = a, b
    if clamp is not None and clamp > 0:
        a, b = ga.clamp(max=clamp), gb.clamp(-clamp, clamp)
    sig = a.sigmoid()
    act = F.silu(a)
    gw = g if weights is None else g * weights.float().reshape(*x.shape[:-1], 1)
    da = gw * b * (sig + a * sig * (1 - sig))
    db = gw * act
    if clamp is not None and clamp > 0:
        da = da * (ga <= clamp if inclusive else ga < clamp)
        db = db * (gb.abs() <= clamp if inclusive else gb.abs() < clamp)
    dx = torch.cat((da, db), dim=-1).to(out_dtype)
    if weights is None:
        return dx
    dw = (g * act * b).sum(dim=-1).reshape(weights.shape).to(weights.dtype)
    return dx, dw


def _assert_activation_close(actual, expected):
    # Up to roughly one low-precision ULP; the reference is not the same codegen.
    rtol = {torch.bfloat16: 8e-3, torch.float16: 1e-3, torch.float32: 3e-6}[expected.dtype]
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=rtol)


def _assert_bwd_close(actual, expected):
    if isinstance(expected, tuple):
        dx, dw = actual
        _assert_activation_close(dx, expected[0])
        # Router gradients reduce across F, so their FP32 error budget is separate.
        torch.testing.assert_close(dw, expected[1], atol=1e-4, rtol=3e-5)
    else:
        _assert_activation_close(actual, expected)


def _watch_launches(monkeypatch, names):
    launched = []
    for name in names:
        class KernelSpy:
            def __init__(self, name, kernel):
                self.name, self.kernel = name, kernel

            def __getitem__(self, grid):
                launched.append(self.name)
                return self.kernel[grid]

        monkeypatch.setattr(impl, name, KernelSpy(name, getattr(impl, name)))
    return launched


@GPU_REQUIRED
@pytest.mark.parametrize(
    ("cols", "dtype", "layout", "weighted", "clamp", "incl", "fwd_path", "bwd_path"),
    [
        (2048, torch.bfloat16, "contiguous", False, None, True, "opt", "opt"),
        (2048, torch.bfloat16, "contiguous", False, 2.0, False, "opt", "opt"),
        (2048, torch.bfloat16, "contiguous", True, 2.0, True, "opt", "opt"),
        (2048, torch.bfloat16, "contiguous", True, 2.0, False, "opt", "opt"),
        (2048, torch.bfloat16, "contiguous", True, None, True, "opt", "generic"),
        (12288, torch.bfloat16, "contiguous", False, None, True, "opt", "opt"),
        (2048, torch.bfloat16, "offset", False, None, True, "opt", "generic"),
        (2048, torch.bfloat16, "strided", True, 2.0, True, "generic", "generic"),
        (2051, torch.float16, "contiguous", True, None, True, "generic", "generic"),
        (1025, torch.float32, "contiguous", False, 2.0, True, "generic", "generic"),
        (65, torch.bfloat16, "strided", True, 2.0, False, "mr", "mr"),
    ],
)
def test_swiglu_values_and_dispatch(cols, dtype, layout, weighted, clamp, incl, fwd_path, bwd_path, monkeypatch):
    torch.manual_seed(42)

    def rand(width):
        if layout == "offset":
            return torch.randn(10 * width + 1, device=DEVICE, dtype=dtype)[1:].view(2, 5, width)
        if layout == "strided":
            return torch.randn(2, 5, 2 * width, device=DEVICE, dtype=dtype)[..., ::2]
        return torch.randn(2, 5, width, device=DEVICE, dtype=dtype)

    x, g = rand(2 * cols), rand(cols)
    # Include exact clamp boundaries, both input halves, and signed zeros.
    x[0, 0, :4] = x.new_tensor([2.0, 2.0, 2.0, -0.0])
    x[0, 0, cols:cols + 4] = x.new_tensor([-2.0, 2.0, 1.0, 0.0])
    w = torch.rand(5, 2, device=DEVICE).T.unsqueeze(-1) if weighted else None
    fwd_kernels = {"opt": "_fwd_kernel_opt", "generic": "_fwd_kernel", "mr": "_fwd_kernel_mr"}
    bwd_kernels = {
        "opt": "_weighted_bwd_kernel_opt" if weighted else "_bwd_kernel_opt",
        "generic": "_weighted_bwd_kernel" if weighted else "_bwd_kernel",
        "mr": "_bwd_kernel_mr",
    }
    launched = _watch_launches(monkeypatch, (*fwd_kernels.values(), *bwd_kernels.values()))
    y = swiglu_fwd(x, w, clamp)
    dx = swiglu_bwd(g, x, dtype, w, clamp, clamp_includes_boundaries=incl)
    if torch.version.hip is None:
        fwd_path = "generic" if fwd_path == "opt" else fwd_path
        bwd_path = "generic" if bwd_path == "opt" else bwd_path
    assert launched == [fwd_kernels[fwd_path], bwd_kernels[bwd_path]]
    _assert_activation_close(y, _torch_fwd(x, w, clamp))
    _assert_bwd_close(dx, _torch_bwd(g, x, dtype, w, clamp, inclusive=incl))


def test_clamp_policy_matches_torch_in_inference_mode():
    impl._clamp_includes_boundaries.cache_clear()
    x = torch.tensor([-2.0, 2.0], device="cpu", requires_grad=True)
    (expected,) = torch.autograd.grad(x.clamp(-2.0, 2.0).sum(), x)
    with torch.inference_mode():
        assert impl._clamp_includes_boundaries() == bool(expected[0].item())


@GPU_REQUIRED
def test_swiglu_default_clamp_policy_and_out_dtype():
    # Installed PyTorch determines equality gradients if not overridden.
    x = torch.tensor([2.0, 2.0, 1.0, -2.0, 2.0, 1.0], device=DEVICE, requires_grad=True)
    g = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float16, device=DEVICE)
    (expected,) = torch.autograd.grad(_torch_fwd(x, clamp=2.0), x, g.float())
    dx = swiglu_bwd(g, x.detach(), torch.float32, clamp=2.0)
    _assert_activation_close(dx, expected)
    assert swiglu_bwd(g, x.detach()).dtype == g.dtype


@GPU_REQUIRED
@pytest.mark.parametrize("cols", [65, 2048])
def test_swiglu_fp8_saved_input(cols, monkeypatch):
    if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("float8_e4m3fn requires sm89 or newer on CUDA")
    x = torch.randn(7, 2 * cols, device=DEVICE).to(torch.float8_e4m3fn)
    g = torch.randn(7, cols, device=DEVICE, dtype=torch.bfloat16)
    w = torch.rand(7, 1, device=DEVICE)
    launched = _watch_launches(monkeypatch, ("_weighted_bwd_kernel_opt", "_weighted_bwd_kernel", "_bwd_kernel_mr"))
    dx = swiglu_bwd(g, x, torch.bfloat16, w, 2.0, clamp_includes_boundaries=True)
    assert launched == ["_bwd_kernel_mr" if cols == 65 else "_weighted_bwd_kernel"]
    _assert_bwd_close(dx, _torch_bwd(g, x, torch.bfloat16, w, 2.0))


@GPU_REQUIRED
@pytest.mark.parametrize("weighted", [False, True])
def test_swiglu_empty(weighted):
    x = torch.empty(0, 3, 4096, device=DEVICE, dtype=torch.bfloat16)
    g = torch.empty(0, 3, 2048, device=DEVICE, dtype=x.dtype)
    w = torch.empty(0, 3, 1, device=DEVICE) if weighted else None
    y = swiglu_fwd(x, w)
    assert y.shape == g.shape and y.dtype == x.dtype
    dx = swiglu_bwd(g, x, weights=w)
    if weighted:
        dx, dw = dx
        assert dw.shape == w.shape and dw.dtype == w.dtype
    assert dx.shape == x.shape and dx.dtype == g.dtype


@GPU_REQUIRED
def test_swiglu_rejects_invalid_inputs():
    x = torch.empty(3, 10, device=DEVICE)
    g = torch.empty(3, 5, device=DEVICE)
    with pytest.raises(ValueError, match="positive even"):
        swiglu_bwd(g, x[:, :9])
    with pytest.raises(ValueError, match="positive even"):
        swiglu_fwd(x[:, :0])
    with pytest.raises(ValueError, match="CUDA/HIP"):
        swiglu_fwd(torch.empty(3, 10, device="cpu"))
    with pytest.raises(ValueError, match="grad must"):
        swiglu_bwd(g[:, :4], x)
    with pytest.raises(TypeError, match="out_dtype"):
        swiglu_bwd(g, x, out_dtype=torch.int32)
    w = torch.empty(2, device=DEVICE)
    for cols in (65, 2048):
        a = torch.empty(3, 2 * cols, device=DEVICE)
        with pytest.raises(ValueError, match="one element per row"):
            swiglu_fwd(a, w)
        with pytest.raises(ValueError, match="one element per row"):
            swiglu_bwd(a[:, :cols], a, weights=w)
    with pytest.raises(ValueError, match="on x.device"):
        swiglu_fwd(x, torch.empty(3, device="cpu"))


@GPU_REQUIRED
@pytest.mark.slow
@pytest.mark.parametrize("rows", [32163, 70225])
def test_swiglu_routed_rows(rows):
    torch.manual_seed(42)
    x = torch.randn(rows, 4096, device=DEVICE, dtype=torch.bfloat16)
    g, w = torch.randn_like(x[:, :2048]).contiguous(), torch.rand(rows, device=DEVICE)
    y = swiglu_fwd(x, w, 2.0)
    dx, dw = swiglu_bwd(g, x, weights=w, clamp=2.0, clamp_includes_boundaries=True)
    # Compare all rows in chunks without holding an FP32 reference for the entire batch.
    for a, b, p, expected_y, expected_dx, expected_dw in zip(
        *(v.split(1024) for v in (x, g, w, y, dx, dw))
    ):
        _assert_activation_close(expected_y, _torch_fwd(a, p, 2.0))
        _assert_bwd_close((expected_dx, expected_dw), _torch_bwd(b, a, x.dtype, p, 2.0))


@GPU_REQUIRED
@pytest.mark.bench
@pytest.mark.parametrize("implementation", ["boltops", "torch"])
@pytest.mark.parametrize(
    ("stage", "rows", "cols", "weighted", "clamp"),
    [
        ("fwd", 4096, 12288, False, 0.0),  # F1
        ("fwd", 4096, 2048, False, 0.0),   # F2
        ("fwd", 32768, 2048, True, 2.0),   # F3
        ("bwd", 32768, 2048, False, 2.0),  # Activation dx
        ("bwd", 32768, 2048, True, 0.0),   # Activation dx and router dw
        ("bwd", 32768, 2048, True, 2.0),
    ],
)
def test_bench_swiglu(stage, rows, cols, weighted, clamp, implementation, time_ms, bench_warmup, bench_repeat):
    x = torch.randn(rows, 2 * cols, device=DEVICE, dtype=torch.bfloat16)
    w = torch.rand(rows, device=DEVICE) if weighted else None
    if stage == "fwd":
        fwd = swiglu_fwd if implementation == "boltops" else _torch_fwd

        def run():
            return fwd(x, w, clamp)
    else:
        g = torch.randn(rows, cols, device=DEVICE, dtype=x.dtype)
        if implementation == "boltops":
            def run():
                return swiglu_bwd(g, x, x.dtype, w, clamp, clamp_includes_boundaries=True)
        else:
            def run():
                return _torch_bwd(g, x, x.dtype, w, clamp, inclusive=True)

    ms = time_ms(run, bench_warmup, bench_repeat, dtype=x.dtype)
    print(f"swiglu {implementation} {stage} {rows}x{cols} weighted={weighted} clamp={clamp}: {ms:.4f} ms")
