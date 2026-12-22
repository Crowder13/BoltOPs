# BoltOPs

Backend Optimized Low-latency Triton/TileLang Operators

**English** | [中文](README.zh-CN.md)

## Introduction

**BoltOPs** (*Backend Optimized Low-latency Triton/TileLang Operators*) is the AI Compiler team's high-performance operator library for HCU. The name also nods to the **lightning bolt** — low latency and lightning-fast execution by design. It delivers production-ready, benchmark-driven kernels written in Triton, TileLang, and other DSLs behind clean Python APIs, giving inference frameworks and model-side callers tuned HCU throughput without backend-specific glue.

The library focuses on latency-critical fused operators, correctness-first validation, and deployment-friendly packaging: fast paths where they matter, minimal friction where callers integrate.

![BoltOp is Fastest](docs/boltop_is_fastest.jpg)

|            | Name              |
| ---------- | ----------------- |
| Repository | `BoltOPs`       |
| DAS        | `boltops`       |
| PyPI / pip | `boltops`       |
| Wheel      | `boltops-*.whl` |
| Import     | `boltops`       |

## Install

```bash
pip install -e ".[triton]"          # common
pip install -e ".[triton,dev]"      # develop / test
pip install -e ".[tune]"            # MoE autotune / benchmark tools
pip install -e ".[all]"             # Triton + TileLang
./build_wheel.sh                    # pure-Python wheel → dist/
# MoE autotune / benchmark entry (shipped with the package)
# boltops-fused-moe-tune-cli <device_name> <test_type> [--benchmark]
```

Dependencies: `torch`; Triton ops also need a working Triton install (HCU build). For MoE tuning see
`[docs/ops/fused_moe/fused_moe.md](docs/ops/fused_moe/fused_moe.md)` and
`[tune_moe_triton_user_guide.md](boltops/tools/fused_moe_triton_tune/tune_moe_triton_user_guide.md)`.

## Usage

Callers should import public APIs from the corresponding operator package.
The root `boltops` package exposes version metadata only:

```python
from boltops.generic import (
    attn_res,
    causal_conv1d_fn,
    causal_conv1d_update,
    fused_mamba_state_scatter_with_mask,
    hc_combine_and_mix,
    hc_combine_norm,
    hc_mix,
    swiglu_bwd,
    swiglu_fwd,
)
from boltops.fused_moe import (
    fused_experts,
    moe_activation,
)
from boltops.gemm import (
    matmul_persistent,
    gemm_a16w16,
    w8a8_triton_block_scaled_mm,
    triton_scaled_mm,
    awq_gemm_triton,
    gemm_a8w8_blockscale,
    gemm_afp4wfp4,
    batched_gemm_a16wfp4,
    w8a8_block_int8_matmul,
)
from boltops.mla import (
    decode_attention_fwd,
    compute_num_kv_splits,
)
from boltops.fa import (
    extend_attention_fwd,
    extend_attention_fwd_unified,
    dense_prefill_attention_fwd,
    dense_prefill_attention_fwd_4d,
    dense_prefill_attention_fwd_segmented,
    decode_attention_fwd_4d,
    build_unified_kv_indices,
    can_use_dense_prefill_fp8,
    unified_attention,
    reshape_and_cache_int4,
    triangle_attention_fwd,
    KVQuantMode,
)
from boltops.sparse_gqa import (
    qwen_sparse_kv_extraction_compact_hcu_fa_triton,
    sparse_gqa_packed_decode_triton,
)
from boltops.mqa_logits import (
    triton_mqa_logits,
    triton_fp8_paged_mqa_logits,
)
from boltops.qsa import (
    qsa_mqa_paged,
    qsa_select_paged_tokens,
    expand_qsa_block_indices,
    qsa_sparse_paged_attention,
)
from boltops.step4_dsa import (
    triton_indexer_logits,
    triton_sparse_attention_prefill,
    triton_sparse_attention_decode,
)
from boltops.fla.kda import (
    chunk_gla_fwd_o_gk,
    chunk_kda_fwd_intra,
    chunk_kda_fwd_intra_token_parallel,
    fused_kda_gate,
    fused_kda_gate_chunk_cumsum,
    fused_recurrent_kda,
    fused_recurrent_kda_fwd,
    fused_recurrent_kda_packed_decode,
    recompute_w_u_fwd as recompute_w_u_fwd_kda,
)
from boltops.fla.gdn import (
    chunk_fwd_o,
    chunk_gated_delta_rule_fwd_h,
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_sigmoid_gating_delta_rule_update,
    recompute_w_u_fwd as recompute_w_u_fwd_gdn,
)

mixed = attn_res(prefix, blocks, norm_weight, qk_weight, num_blocks, eps)

# GDN / SGLang WY recomputation
w, u = recompute_w_u_fwd_gdn(
    k=k, v=v, beta=beta, g_cumsum=g_cumsum, A=A, cu_seqlens=cu_seqlens
)

# KDA / vLLM WY recomputation
w, u, qg, kg = recompute_w_u_fwd_kda(k=k, v=v, beta=beta, A=A, gk=gk)

fused_mamba_state_scatter_with_mask(dst, src, dst_indices_raw, step_indices_raw)

out = fused_experts(hidden_states, w1, w2, topk_weights, topk_ids)

moe_activation(activated, ffn1_out, activation="silu")

# Gemm family (layouts match vLLM / aiter call sites)
c = matmul_persistent(a, b, bias)         # vLLM Triton persistent; B[K,N]
y = gemm_a16w16(x, weight, bias)          # aiter A16W16; weight [N,K]
c = w8a8_triton_block_scaled_mm(A, B, As, Bs, [128, 128])
c = triton_scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.float16)
c = awq_gemm_triton(x, qweight, scales, qzeros, split_k_iters)
y = gemm_a8w8_blockscale(x, w, x_scale, w_scale)
y = gemm_afp4wfp4(x, w, x_scales, w_scales)          # needs FP4 GPU
y = batched_gemm_a16wfp4(x, w, w_scales)             # needs FP4 GPU
c = w8a8_block_int8_matmul(A, B, As, Bs, [128, 128]) # SGLang INT8 block

# MLA decode (aligned with vLLM TRITON_MLA; pass is_mla=True for absorb MLA)
splits = compute_num_kv_splits(max_seq_len)
decode_attention_fwd(
    q, k_buffer, v_buffer, o, lse,
    block_table, seq_lens, attn_logits, splits, sm_scale,
    page_size=64, is_mla=True,
)

# Triangle Attention forward; BF16 q/k/v are [B, H, N, D], q scaled by 1/sqrt(D)
out = triangle_attention_fwd(q, k, v, [mask_bias, triangle_bias])

# Step-4 DSA (vendor contract step4-dsa-ops-v1)
logits = triton_indexer_logits(index_q, weights, index_k)
out, lse = triton_sparse_attention_decode(
    q, k_cache, v_cache, packed, counts, kv_seqlens,
    num_kv_groups=1,
)
```

For A/B of backends, import the backend module directly — do not go around the public API:

```python
from boltops.generic.triton.attn_res import attn_res as triton_impl
```

## Public ops (+ planned)

| Category                                                                             | API                                                                                                                                                                                                                                                      | DSLs                  | Maintainers                            | Default backend                         | Intro & docs                                                                                                                                                                   |
| ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- | -------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Generic                                                                              | `attn_res` `fused_mamba_state_scatter_with_mask`<br>`causal_conv1d_fn`<br>`causal_conv1d_update`<br>`hc_combine_norm` `hc_combine_and_mix` `hc_mix`<br>`swiglu_fwd` `swiglu_bwd`                                                                                                            | Triton ✅ TileLang ❌ | Triton @all                            | Triton                                  | [docs](docs/ops/generic/generic.md)                                                                                                                                             |
| FLA/KDA family                                                                       | `chunk_gla_fwd_o_gk` `chunk_kda_fwd_intra` `chunk_kda_fwd_intra_token_parallel` `fused_kda_gate` `fused_kda_gate_chunk_cumsum` `fused_recurrent_kda` `fused_recurrent_kda_fwd` `fused_recurrent_kda_packed_decode` `recompute_w_u_fwd` | Triton ✅ TileLang ❌ | Triton @liji                           | Triton                                  | [docs](docs/ops/fla/kda.md)                                                                                                                                                     |
| FLA/GDN family                                                                       |                                                                                                                                                                                                                                                          |                       | Triton @liji<br />Tilelang @huangteng |                                         |                                                                                                                                                                                |
| MoE family                                                                           | `fused_experts` `moe_activation`                                                                                                                                                                                                                     | Triton ✅ TileLang ❌ | Triton @zhenxin TileLang @xxx          | Triton (`fused_experts` mixed+policy) | [docs](docs/ops/fused_moe/fused_moe.md) [performance](docs/ops/fused_moe/performance_report.md) [tuning guide](boltops/tools/fused_moe_triton_tune/tune_moe_triton_user_guide.md) |
| FA family (UnifiedAttention / PagedAttention / ExtendAttention /...) | `extend_attention_fwd` `extend_attention_fwd_unified` `dense_prefill_attention_fwd` `dense_prefill_attention_fwd_4d` `dense_prefill_attention_fwd_segmented` `decode_attention_fwd_4d` `build_unified_kv_indices` `can_use_dense_prefill_fp8`<br>`unified_attention` `reshape_and_cache_int4` (Quant type: `KVQuantMode`) | Triton ✅ TileLang ❌ | Triton @huangshuang @sunchunhao | Triton | [UnifiedAttention](docs/ops/fa/unified_attention.md) [ExtendAttention](docs/ops/fa/extend_attention.md) [DecodeAttention](docs/ops/fa/decode_attention.md) |
| Triangle Attention | `triangle_attention_fwd` | Triton ✅ TileLang ❌ | Triton @sunchunhao | Triton | [docs](docs/ops/fa/triangle_attention.md) |
| MLA / FlashMLA / Sparse MLA                                                          | `decode_attention_fwd` `decode_attention_fwd_grouped` `decode_attention_fwd_normal` `compute_num_kv_splits`                                                                                                                                      | Triton ✅ TileLang ❌ | Triton @huangshuang @sunchunhao       | Triton                                  | [docs](docs/ops/mla.md) (dense MLA decode now; FlashMLA / Sparse TBD)                                                                                                           |
| Qwen Sparse GQA                                                                      | `qwen_sparse_kv_extraction_compact_hcu_fa_triton` `sparse_gqa_packed_decode_triton`                                                                                                                                                                  | Triton ✅ TileLang ❌ | Triton @huangshuang @sunchunhao       | Triton                                  | [docs](docs/ops/sparse_gqa.md)                                                                                                                                                 |
| Step-4 DSA                                                                           | `triton_build_rope_cache` `triton_indexer_norm_rope` `triton_csa_*` `triton_indexer_logits` `triton_region_topk_ids` `triton_topk_select_and_pack` `triton_*_sparse_meta` `triton_sparse_attention_*` `triton_merge_split_states`      | Triton ✅ TileLang ❌ | Triton @xukang @duyubo                 | Triton                                  | [docs](docs/ops/step4_dsa.md)                                                                                                                                                   |
| MQA Logits                                                                           | `triton_mqa_logits` (fp8 w/ scales; fp16/bf16 w/o)<br>`triton_fp8_paged_mqa_logits` / `_stage1`                                                                                                                                                        | Triton ✅ TileLang ❌ | Triton @fangzx                         | Triton                                  | [docs](docs/ops/mqa_logits_triton.md) (prefill + FP8 paged)                                                                                                                            |
| QSA (paged scoring / selection / sparse attention)                                              | `qsa_mqa_paged` `qsa_select_paged_tokens` `expand_qsa_block_indices` `qsa_sparse_paged_attention`                                                                                                                                | Triton ✅ TileLang ❌ |                                       | Triton              | [docs](docs/ops/qsa.md) (4-step paged pipeline; TileLang scoring entries live in `boltops.mqa_logits`)  |
| MHC                                                                                  | `mhc_pre_big_fuse` `pre_big_fuse_tilelang` `mhc_post_fwd` `hc_split_sinkhorn` `mhc_fused_tilelang`                                                                                                                                             | TileLang ✅           | TileLang @zhouweiwang                  | TileLang                                | [docs](docs/ops/mhc.md)                                                                                                                                                         |
| IHC                                                                                  | `ihc_pre` `ihc_post` `ihc_head`                                                                                                                                                                                                                    | TileLang ✅           | TileLang @zhouweiwang                  | TileLang                                | [docs](docs/ops/ihc.md)                                                                                                                                                         |
| Gemm/AwqGemm family                                                                  | `gemm_a16w16` `gemm_a32w32` `gemm_a8w8` `gemm_a8w8_blockscale` `gemm_a16w4` `gemm_w4a4` `batched_gemm_bf16` `batched_gemm_a16w4`                                            | Triton ✅ Gluon ✅ (FP8 blockscale) TileLang ❌ | Triton @xukang @duyubo                 | Triton                                  | [docs](docs/gemm.md)                                                                                                                                                        |
| DeepGemm family                                                                      |                                                                                                                                                                                                                                                          |                       | Triton @zhenxin Tilelang @zhouweiwang  |                                         |                                                                                                                                                                                |

## Layout

```text
boltops/
  fla/               # Flash Linear Attention umbrella
    kda/             # FLA/KDA family (Triton @liji)
    gdn/             # FLA/GDN family (Triton @huangteng)
    common/          # helpers shared by FLA sub-families
  generic/           # small generic operators
  <category>/        # one directory per operator category
    __init__.py      # public signature + ship-time backend (lazy-import)
    triton/          # Triton impl (incl. configs)
    tilelang/        # TileLang impl (placeholder)
  step4_dsa/         # Step-4 DSA numerical Triton ops (vendor contract v1)
    geometry.py      # model constants (not a kernel)
    triton/          # kernels + launch helpers
    tilelang/        # placeholder
  tools/             # shipped developer tools (incl. MoE autotune)
  utility/           # shared runtime helpers
docs/ops/            # op docs
test/                # correctness + optional --bench; not in wheel
build_wheel.sh       # build wheel
```

## Development

For new operators, API extensions, and backend changes, follow the
[contribution and submission guide](CONTRIBUTING.md) (Chinese), and fill in the
[PR template](.github/pull_request_template.md).

1. **Positioning of BoltOPs operators**
   As a DSL-built operator library, we pursue performance on specific sizes **on top of generality** — that is the design intent. For a given op, different kernels + DSLs(mix) may target specific sizes or scenarios when chasing peak performance.
2. **Triton and TileLang**
   Both are Python-like DSLs and, today, complementary / collaborative — BoltOPs should reflect that:

|           | Triton                                                                                                            | TileLang                                                                                                                       |
| --------- | ----------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Strengths | Strong ecosystem & compatibility; fast performance uplift; light edits can reach ~80%+ of hand-written HIPC / asm | Rising DSL with warp / thread-level fine-grained APIs; fast to develop; scene-specific hand-tuned kernels can match HIPC / asm |
| Limits    | Harder to push further toward peak                                                                                | Ecosystem and generality lag Triton                                                                                            |

   The same op may therefore ship both Triton and TileLang backends; the default backend is chosen after bake-off (or a mixed policy).
3. **API definition**
  Prefer aligning public signatures with latest vLLM, SGLang, and similar open-source frameworks for easier integration. If no matching API exists, align with HIPC / CUDA C counterparts.
4. **Testing**
  Each op has one test file / directory, with `test` and `bench` together: `test` covers interface functionality / generality; `bench` focuses on real-network shapes. They complement each other.

```bash
pip install -e ".[triton,dev]"
pytest test                  # correctness (functional / case coverage)
pytest test --bench -s       # correctness + real model-size performance
# single op:
# pytest test/fla/test_gdn_recompute_w_u.py
# pytest test/fla/test_gdn_recompute_w_u.py --bench -s
```

5. **optest**
  Reuse the existing pytest / optest test framework. Locally, `optest` provides accuracy (pytest over `test/`) and performance (`scripts/run_operator_benchmarks.py`) entry points:

```bash
pip install optest -i http://10.16.1.201:9929/nightly/dtk2604/+simple/ --trusted-host 10.16.1.201  --force-reinstall
optest --op_name boltops --test_dir . --test_mode all      # accuracy + performance
optest --op_name boltops --test_dir . --test_mode acc      # accuracy only
optest --op_name boltops --test_dir . --test_mode per      # benchmarks only
optest --op_name boltops --test_dir . --test_mode all --gpus 0,2  # pin specific HCUs
optest --display                                            # HTML report from latest results
```

  Results land in `/op_test_output/boltops/<branch>_<commit>_<timestamp>/`
  (`.optest-results.json` + per-kernel CSVs) with logs under `/op_test_log/boltops/`.
  GitHub CI runs default correctness tests via pytest against the installed
  wheel, then runs performance with optest (`--test_mode per`) after correctness
  passes. Reports are converted via `scripts/ci/optest_to_junit.py`. Default
  coverage excludes slow grids. Every PR needs a collaborator with Triage or
  higher permissions to approve the current head by adding the `ready-hcu`
  label. Remove and reapply the label after reviewing a new head. See
  [CI details](docs/ci/README.md) for the workflow and approval rules. GitLab jobs
  follow their target branch configuration.
  To add a performance test, write a normal `@pytest.mark.bench` test
  under `test/` -- no perf-specific code, no registration: the perf
  entry (`scripts/run_operator_benchmarks.py`) discovers it
  automatically.  While it runs, the collection layer
  (`test/conftest.py`) observes each timing call and writes one unified
  CSV per op. Full conventions (collection, CSV schema, optional
  enrichment): `docs/optest_perf.md`.
  Run a subset locally with
  `python scripts/run_operator_benchmarks.py --ops causal_conv1d`.
  Tuning scripts that search for and write configs live under
  `scripts/tune/` and are not wired into optest.

**Adding a new op:**

1. Reuse an existing operator category; put small generic operators under `boltops/generic/`. Create a separate top-level directory only for a new category. Implement in `triton/` or `tilelang/` (both are not required), and add tests under `test/` using the existing pytest / optest framework (`acc` / `per` / `all` for optest); model-size benches use `@pytest.mark.bench` and `time_ms`.
2. Prefer public signatures aligned with vLLM / SGLang (or HIPC / CUDA C); wire ship-time backend selection in `boltops/<category>/__init__.py` and export.
3. Export from the operator subpackage only; the root `boltops` package exposes version information. Add `docs/ops/`, update the operator tables, and register new packages and runtime resources in `pyproject.toml`.

## License

BoltOPs original code is licensed under the [MIT License](LICENSE). Portions
adapted from third-party projects retain their original licenses and copyright
notices; see the source file headers and the module source notes in
[gemm](boltops/gemm/triton/SOURCE.md), [MLA](boltops/mla/triton/SOURCE.md),
[MQA logits](boltops/mqa_logits/triton/SOURCE.md), and
[Step-4 DSA](boltops/step4_dsa/triton/SOURCE.md).
