# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Smoke tests for package import and public API facades."""

from __future__ import annotations

import importlib.util

from packaging.version import Version

from boltops import __version__
from boltops.fused_moe import (
    fused_experts,
    moe_activation,
    moe_activation_output_size,
    normalize_moe_activation,
)
from boltops.generic import (
    attn_res,
    fused_mamba_state_scatter_with_mask,
    hc_combine_and_mix,
    hc_combine_norm,
    hc_mix,
    swiglu_bwd,
    swiglu_fwd,
)
from boltops.qsa import (
    expand_qsa_block_indices,
    qsa_mqa_paged,
    qsa_select_paged_tokens,
    qsa_sparse_paged_attention,
)
from boltops.fla.kda import recompute_w_u_fwd as recompute_w_u_fwd_kda
from boltops.fla.gdn import recompute_w_u_fwd as recompute_w_u_fwd_gdn
from boltops.mqa_logits import (
    tilelang_mqa_decode,
    tilelang_mqa_logits,
    tilelang_qsa_mqa_decode,
    tilelang_qsa_mqa_prefill,
    triton_mqa_logits,
)
from boltops.gemm import (
    gemm_a16w16,
    gemm_a32w32,
    gemm_a8w8,
    gemm_a8w8_blockscale,
    gemm_a16w4,
    gemm_w4a4,
    batched_gemm_bf16,
    batched_gemm_a16w4,
)
from boltops.mla import decode_attention_fwd, compute_num_kv_splits
from boltops.sparse_gqa import (
    qwen_sparse_kv_extraction_compact_hcu_fa_triton,
    sparse_gqa_packed_decode_triton,
)
from boltops.fa.extend_attention import (
    build_unified_kv_indices,
    can_use_dense_prefill_fp8,
    dense_prefill_attention_fwd,
    dense_prefill_attention_fwd_4d,
    dense_prefill_attention_fwd_segmented,
    extend_attention_fwd,
    extend_attention_fwd_unified,
)
from boltops.fa.decode_attention import decode_attention_fwd_4d
from boltops.fa import (
    KVQuantMode as fa_KVQuantMode,
    decode_attention_fwd_4d as fa_decode_attention_fwd_4d,
    dense_prefill_attention_fwd_4d as fa_dense_prefill_attention_fwd_4d,
    dense_prefill_attention_fwd_segmented as fa_dense_prefill_attention_fwd_segmented,
    reshape_and_cache_int4 as fa_reshape_and_cache_int4,
    triangle_attention_fwd,
)
from boltops.fa.unified_attention import (
    KVQuantMode,
    reshape_and_cache_int4,
    unified_attention,
)
from boltops.ihc import ihc_head, ihc_post, ihc_pre
from boltops.step4_dsa import (
    triton_build_rope_cache,
    triton_csa_compress_regions,
    triton_csa_region_layout,
    triton_decode_sparse_meta,
    triton_indexer_logits,
    triton_indexer_norm_rope,
    triton_merge_split_states,
    triton_prefill_sparse_meta,
    triton_region_topk_ids,
    triton_sparse_attention_decode,
    triton_sparse_attention_prefill,
    triton_topk_select_and_pack,
)
from boltops.mhc import (
    hc_mix_stats_sinkhorn_bf16x3,
    hc_split_sinkhorn,
    mhc_fused_tilelang,
    mhc_post_fwd,
    mhc_pre_big_fuse,
    pre_big_fuse_tilelang,
)
from boltops.tools.fused_moe_triton_tune.tune_moe_cli import main as moe_tune_main
from boltops.tools.sparse_gqa_triton_tune.tune_sparse_gqa import (
    main as sparse_gqa_tune_main,
)
from boltops.tools.extend_attention_triton_tune.tune_extend_attention import (
    main as extend_attention_tune_main,
)


def test_version():
    assert Version(__version__).public == "0.1.0"


def test_operator_package_exports():
    assert callable(attn_res)
    assert callable(hc_combine_and_mix)
    assert callable(hc_combine_norm)
    assert callable(hc_mix)
    assert callable(triton_mqa_logits)
    assert callable(qsa_mqa_paged)
    assert callable(qsa_select_paged_tokens)
    assert callable(expand_qsa_block_indices)
    assert callable(qsa_sparse_paged_attention)
    assert callable(tilelang_mqa_decode)
    assert callable(tilelang_mqa_logits)
    assert callable(tilelang_qsa_mqa_decode)
    assert callable(tilelang_qsa_mqa_prefill)
    assert callable(fused_mamba_state_scatter_with_mask)
    assert callable(recompute_w_u_fwd_kda)
    assert callable(recompute_w_u_fwd_gdn)
    assert callable(fused_experts)
    assert callable(gemm_a16w16)
    assert callable(gemm_a32w32)
    assert callable(gemm_a8w8)
    assert callable(gemm_a8w8_blockscale)
    assert callable(gemm_a16w4)
    assert callable(gemm_w4a4)
    assert callable(batched_gemm_bf16)
    assert callable(batched_gemm_a16w4)
    assert callable(moe_activation)
    assert callable(moe_activation_output_size)
    assert callable(normalize_moe_activation)
    assert callable(hc_split_sinkhorn)
    assert callable(hc_mix_stats_sinkhorn_bf16x3)
    assert callable(mhc_fused_tilelang)
    assert callable(mhc_post_fwd)
    assert callable(mhc_pre_big_fuse)
    assert callable(pre_big_fuse_tilelang)
    assert callable(ihc_pre)
    assert callable(ihc_post)
    assert callable(ihc_head)
    assert callable(decode_attention_fwd)
    assert callable(compute_num_kv_splits)
    assert callable(qwen_sparse_kv_extraction_compact_hcu_fa_triton)
    assert callable(sparse_gqa_packed_decode_triton)
    assert callable(build_unified_kv_indices)
    assert callable(can_use_dense_prefill_fp8)
    assert callable(dense_prefill_attention_fwd)
    assert callable(dense_prefill_attention_fwd_4d)
    assert callable(dense_prefill_attention_fwd_segmented)
    assert callable(decode_attention_fwd_4d)
    assert fa_dense_prefill_attention_fwd_4d is dense_prefill_attention_fwd_4d
    assert fa_dense_prefill_attention_fwd_segmented is dense_prefill_attention_fwd_segmented
    assert fa_decode_attention_fwd_4d is decode_attention_fwd_4d
    assert callable(extend_attention_fwd)
    assert callable(extend_attention_fwd_unified)
    assert callable(triangle_attention_fwd)
    assert fa_KVQuantMode is KVQuantMode
    assert fa_reshape_and_cache_int4 is reshape_and_cache_int4
    assert callable(unified_attention)
    assert callable(reshape_and_cache_int4)
    assert KVQuantMode.INT4_PER_TOKEN_HEAD == 4
    assert callable(triton_build_rope_cache)
    assert callable(triton_indexer_norm_rope)
    assert callable(triton_csa_region_layout)
    assert callable(triton_csa_compress_regions)
    assert callable(triton_indexer_logits)
    assert callable(triton_region_topk_ids)
    assert callable(triton_topk_select_and_pack)
    assert callable(triton_prefill_sparse_meta)
    assert callable(triton_decode_sparse_meta)
    assert callable(triton_sparse_attention_prefill)
    assert callable(triton_sparse_attention_decode)
    assert callable(triton_merge_split_states)


def test_swiglu_package_exports():
    import boltops
    import boltops.generic as generic

    for op in (swiglu_fwd, swiglu_bwd):
        assert callable(op)
        assert op.__name__ in generic.__all__
        assert not hasattr(boltops, op.__name__)


def test_sparse_gqa_is_no_longer_nested_under_fa():
    assert importlib.util.find_spec("boltops.fa.sparse_gqa") is None


def test_root_package_does_not_reexport_operators():
    import boltops

    assert boltops.__all__ == ["__version__"]
    for name in (
        "attn_res",
        "hc_combine_and_mix",
        "hc_combine_norm",
        "hc_mix",
        "fused_mamba_state_scatter_with_mask",
        "fused_experts",
        "moe_activation",
        "matmul_persistent",
        "gemm_a16w16",
        "triton_indexer_logits",
        "dense_prefill_attention_fwd_4d",
        "dense_prefill_attention_fwd_segmented",
        "decode_attention_fwd_4d",
    ):
        assert not hasattr(boltops, name)


def test_gemm_fp16_not_public():
    import boltops.gemm as gemm

    assert not hasattr(gemm, "gemm_fp16")


def test_moe_tune_cli_is_packaged():
    assert callable(moe_tune_main)


def test_sparse_gqa_tune_cli_is_packaged():
    assert callable(sparse_gqa_tune_main)


def test_extend_attention_tune_cli_is_packaged():
    assert callable(extend_attention_tune_main)
