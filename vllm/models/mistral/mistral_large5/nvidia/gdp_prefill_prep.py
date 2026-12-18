# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused q/k L2 normalization and Householder packing for FLA GDP prefill."""

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.l2norm import USE_DEFAULT_FLA_NORM
from vllm.triton_utils import tl, triton

HEADS, UPDATES, KEY_DIM = 24, 3, 128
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
    num_tokens = q.shape[0]
    if (
        not envs.VLLM_ML5_GDP_PREFILL_PACK_QK
        or envs.VLLM_BATCH_INVARIANT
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
    return _pack_qk(q, k, compact_q=compact_q)


def _pack_qk(
    q: torch.Tensor, k: torch.Tensor, *, compact_q: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = q.shape[0]
    num_queries = num_tokens if compact_q else num_tokens * UPDATES
    q_out = q.new_empty(1, num_queries, HEADS, KEY_DIM)
    k_out = k.new_empty(1, num_tokens * UPDATES, HEADS, KEY_DIM)
    num_rows = num_tokens * UPDATES * HEADS
    _pack_prefill_qk_kernel[(triton.cdiv(num_rows, _BLOCK_ROWS),)](
        q, k, q_out, k_out, num_rows,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2), _EPS,
        HEADS=HEADS, UPDATES=UPDATES, KEY_DIM=KEY_DIM, BLOCK_ROWS=_BLOCK_ROWS,
        COMPACT_Q=compact_q,
        num_warps=_NUM_WARPS,
    )  # fmt: skip
    return q_out, k_out
