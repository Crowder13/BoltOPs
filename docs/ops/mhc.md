# Multi-Head Connection (MHC)

MHC is implemented with TileLang kernels, plus one Triton kernel for the
DeepSeek-V4.1 `bf16x3` prefill mix stats. The current `common` TileLang
implementation family supports HCU `gfx936` and `gfx938`; architecture dispatch
prefers an exact implementation and then falls back to the architecture family.
Future `gfx94x` or exact-architecture kernels can be added without changing the
public API.

## Public API

```python
from boltops.mhc import (
    hc_mix_stats_sinkhorn_bf16x3,
    hc_split_sinkhorn,
    mhc_fused_tilelang,
    mhc_post_fwd,
    mhc_pre_big_fuse,
    pre_big_fuse_tilelang,
)
```

The public package lazy-loads TileLang and queries device properties on first
use. Device architecture and CU count are cached per device. `mhc_post_fwd`
and `mhc_pre_big_fuse` are allocation-owning high-level interfaces;
`pre_big_fuse_tilelang` and `mhc_fused_tilelang` expose preallocated-buffer
interfaces used by fused call sites.

The migrated kernels currently validate BF16 residual/input tensors, FP32 mix
and weight tensors, and `mhc_mult=4` model configurations.

## Triton bf16x3 prefill mix stats

`hc_mix_stats_sinkhorn_bf16x3(x, weight_parts, scale, base, sinkhorn_iters,
rms_eps, hc_eps, hc_mult=4)` is the Triton implementation of the DeepSeek-V4.1
prefill mix stats, aligned with the SGLang / lightop call of the same name:

- `x`: contiguous BF16 `[M, hc_mult * hidden]`, with `hc_mult * hidden` a
  positive multiple of 128.
- `weight_parts`: three contiguous BF16 `[24, hc_mult * hidden]` tensors, the
  compensated high/mid/low parts of the FP32 projection weight, on the same
  device as `x`.
- `scale`: FP32 `[3]`; `base`: FP32 `[24]`, on the same device as `x`.
- `hc_mult` must be 4.

Returns FP32 `pre [M, hc_mult]`, `post [M, hc_mult]` and
`comb [M, hc_mult, hc_mult]`. One K loop reads `x` once, accumulates the three
bf16 parts with three `tl.dot` calls over the same operand tile, and keeps the
row sum of squares on that same load; sinkhorn then runs on the single
`[M, 24]` mix. Tile `BM=64, BK=128, BN=32, 4 warps, 2 stages`. Row offsets are
computed in int64, so `M * K` may exceed `2**31` without wrapping.

Measured on BW1100 / gfx938 at `M=4096, K=20480`: 0.362 ms for the projection
and 0.411 ms including sinkhorn, against ~1.0 ms for the sliced lightop
implementation. Split-K, weight pre-padding and epilogue fusion were measured
at that row count and none of them helped. The operator is Triton-only and has
no architecture dispatch.

## Tests

```bash
pytest test/mhc
pytest test/mhc --bench -s
```

Correctness and benchmark cases are separated by purpose rather than tensor
size. Default correctness tests use a small CI subset (decode-like `tokens=1`
plus a modest aligned batch, and production `hidden_size` 4096/7168). The
original AITER regression grids remain commented in the test files for local
full sweeps. Benchmark tests use the AITER benchmark shape sets, carry the
`bench` marker, and report kernel latency (and bandwidth where applicable).
`--bench` controls collection of those timing tests; it does not classify a
shape as correctness or performance based on its size.

`mhc_pre_big_fuse` follows the original AITER CUDA Graph replay timing because
its allocation-owning Python API launches multiple kernels. Eager end-to-end
timing also includes Python dispatch, output allocation, and host launch gaps,
so it must not be interpreted as GPU kernel latency.
