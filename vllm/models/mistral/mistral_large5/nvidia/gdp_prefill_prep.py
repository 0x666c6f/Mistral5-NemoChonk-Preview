# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused q/k L2 normalization and Householder packing for FLA GDP prefill."""

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.l2norm import USE_DEFAULT_FLA_NORM
from vllm.triton_utils import tl, triton

HEADS, UPDATES, KEY_DIM, VALUE_DIM = 24, 3, 128, 64
MIN_TOKENS = 512
# The row tile, warps and eps of `l2norm_fwd_kernel2`.
_BLOCK_ROWS = 32
_NUM_WARPS = 4
_EPS = 1e-6


@triton.jit
def _pack_prefill_qk_kernel(
    q_ptr: tl.tensor,
    k_ptr: tl.tensor,
    q_out_ptr: tl.tensor,
    k_out_ptr: tl.tensor,
    v_ptr,
    v_out_ptr,
    stride_v_tok,
    stride_v_head,
    stride_v_update,
    num_rows: tl.tensor,
    stride_q_tok: tl.tensor,
    stride_q_head: tl.tensor,
    stride_k_tok: tl.tensor,
    stride_k_head: tl.tensor,
    stride_k_update: tl.tensor,
    eps: tl.tensor,
    HEADS: tl.constexpr,
    UPDATES: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    COMPACT_Q: tl.constexpr,
) -> None:
    # Output row (step * HEADS + head), step = token * UPDATES + update.
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, KEY_DIM)[None, :]
    head = rows % HEADS
    step = rows // HEADS
    tok = step // UPDATES
    update = step % UPDATES
    mask = (rows < num_rows)[:, None]
    out = rows[:, None] * KEY_DIM + cols

    k_off = tok * stride_k_tok + head * stride_k_head + update * stride_k_update
    k = tl.load(k_ptr + k_off[:, None] + cols, mask, other=0.0).to(tl.float32)
    k *= tl.rsqrt(tl.sum(k * k, axis=1) + eps)[:, None]
    tl.store(k_out_ptr + out, k.to(k_out_ptr.dtype.element_ty), mask)
    if v_ptr is not None:
        v_off = tok * stride_v_tok + head * stride_v_head + update * stride_v_update
        v_cols = tl.arange(0, VALUE_DIM)[None, :]
        v = tl.load(v_ptr + v_off[:, None] + v_cols, mask, other=0.0)
        tl.store(v_out_ptr + rows[:, None] * VALUE_DIM + v_cols, v, mask)
    # Only the last update reads the state with q: the others get zeros.
    q_off = tok * stride_q_tok + head * stride_q_head
    q_mask = mask & (update == UPDATES - 1)[:, None]
    q = tl.load(q_ptr + q_off[:, None] + cols, q_mask, other=0.0).to(tl.float32)
    q *= tl.rsqrt(tl.sum(q * q, axis=1) + eps)[:, None]
    if COMPACT_Q:
        out = (tok * HEADS + head)[:, None] * KEY_DIM + cols
        mask = q_mask
    tl.store(q_out_ptr + out, q.to(q_out_ptr.dtype.element_ty), mask)


def pack_prefill_qk(
    q: torch.Tensor, k: torch.Tensor, *, compact_q: bool = False
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The L2-normalized q, [tokens, heads, key_dim], and k, [tokens, heads,
    updates, key_dim], in `_expand_householder_updates`' layout, or None for
    unsupported inputs. With `compact_q`, q has one row per token."""
    if not envs.VLLM_ML5_GDP_PREFILL_PACK_QK:
        return None
    return pack_prefill_qkv(q, k, None, compact_q=compact_q)


def pack_prefill_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor | None, *, compact_q: bool = False
):
    """Pack supported GDP inputs, optionally including unnormalized values."""
    num_tokens = q.shape[0]
    if v is not None and (
        v.shape != (num_tokens, HEADS, UPDATES, VALUE_DIM)
        or v.stride(-1) != 1
        or v.dtype != q.dtype
        or v.device != q.device
    ):
        return None
    if (
        envs.VLLM_BATCH_INVARIANT
        or USE_DEFAULT_FLA_NORM
        or num_tokens < MIN_TOKENS
        or q.shape != (num_tokens, HEADS, KEY_DIM)
        or k.shape != (num_tokens, HEADS, UPDATES, KEY_DIM)
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or q.stride(-1) != 1
        or k.stride(-1) != 1
        or k.device != q.device
        or not current_platform.is_device_capability(121)
    ):
        return None
    return _pack_qk(q, k, v, compact_q=compact_q)


def _pack_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None = None,
    *,
    compact_q: bool = False,
):
    num_tokens = q.shape[0]
    num_queries = num_tokens if compact_q else num_tokens * UPDATES
    q_out = q.new_empty(1, num_queries, HEADS, KEY_DIM)
    k_out = k.new_empty(1, num_tokens * UPDATES, HEADS, KEY_DIM)
    v_out = (
        None if v is None else v.new_empty(1, num_tokens * UPDATES, HEADS, VALUE_DIM)
    )
    v_strides = (0, 0, 0) if v is None else v.stride()[:3]
    num_rows = num_tokens * UPDATES * HEADS
    _pack_prefill_qk_kernel[(triton.cdiv(num_rows, _BLOCK_ROWS),)](
        q, k, q_out, k_out, v, v_out, *v_strides, num_rows,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2), _EPS,
        HEADS=HEADS, UPDATES=UPDATES, KEY_DIM=KEY_DIM, BLOCK_ROWS=_BLOCK_ROWS,
        VALUE_DIM=VALUE_DIM, COMPACT_Q=compact_q,
        num_warps=_NUM_WARPS,
    )  # fmt: skip
    return (q_out, k_out) if v_out is None else (q_out, k_out, v_out)
