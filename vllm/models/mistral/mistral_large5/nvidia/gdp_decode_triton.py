# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused three-Householder recurrent decode for ML5."""

import torch

from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, tldevice, triton


@triton.jit(do_not_specialize=["num_slots", "num_tokens"])
def _gdp_decode_kernel(
    Q,
    K,
    V,
    G,
    Beta,
    A_log_ptr,
    Dt_bias_ptr,
    DECAY_LOWER_BOUND,
    State,
    Slots,
    Offsets,
    Accepted,
    Out,
    num_slots,
    num_tokens,
    Q_STRIDES: tl.constexpr,
    K_STRIDES: tl.constexpr,
    V_STRIDES: tl.constexpr,
    G_STRIDES: tl.constexpr,
    BETA_STRIDES: tl.constexpr,
    SLOT_STRIDES: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    WINDOW: tl.constexpr,
    H: tl.constexpr,
    BK: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    FUSE_GATES: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
):
    seq, head, tile_v = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(Offsets + seq).to(tl.int64)
    end = tl.load(Offsets + seq + 1).to(tl.int64)
    if start < 0 or end > num_tokens or end <= start or end - start > WINDOW:
        return

    slots = Slots + seq.to(tl.int64) * SLOT_STRIDES[0]
    src_col = 0
    if Accepted is not None:
        src_col = tl.load(Accepted + seq).to(tl.int64) - 1
        if src_col < 0 or src_col >= WINDOW:
            return
    src_slot = tl.load(slots + src_col * SLOT_STRIDES[1]).to(tl.int64)
    if src_slot <= 0 or src_slot >= num_slots:
        return

    key = tl.arange(0, BK)
    value = tile_v * BV + tl.arange(0, BV)
    state_tile = State + (head * VALUE_DIM + value[:, None]) * BK + key[None, :]
    state = tl.load(state_tile + src_slot * STATE_STRIDE)

    if FUSE_GATES:
        # Match PyTorch FP32 gate rounding before the recurrent updates.
        neg_exp_a = -tldevice.exp(tl.load(A_log_ptr + head).to(tl.float32))
        dt_b = tl.load(Dt_bias_ptr + head).to(tl.float32)

    for token in range(start, end):
        g = tl.load(G + token * G_STRIDES[0] + head * G_STRIDES[1])
        if FUSE_GATES:
            x = g.to(tl.float32) + dt_b
            softplus = tl.where(x <= 20.0, tldevice.log1p(tldevice.exp(x)), x)
            g = neg_exp_a * softplus
            if HAS_LOWER_BOUND:
                g = tl.maximum(g, DECAY_LOWER_BOUND)
        state *= exp(g)
        k_ptr = K + token * K_STRIDES[0] + head * K_STRIDES[1] + key
        v_ptr = V + token * V_STRIDES[0] + head * V_STRIDES[1] + value
        beta_ptr = Beta + token * BETA_STRIDES[0] + head * BETA_STRIDES[1]
        for update in tl.static_range(3):
            k = tl.load(k_ptr + update * K_STRIDES[2]).to(tl.float32)
            v = tl.load(v_ptr + update * V_STRIDES[2]).to(tl.float32)
            beta = tl.load(beta_ptr + update * BETA_STRIDES[2])
            if FUSE_GATES:
                beta = tldevice.div_rn(1.0, 1.0 + tldevice.exp(-beta.to(tl.float32)))
            k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
            v -= tl.sum(state * k[None, :], 1)
            v *= beta
            state += v[:, None] * k[None, :]

        q = tl.load(Q + token * Q_STRIDES[0] + head * Q_STRIDES[1] + key)
        q = q.to(tl.float32)
        q = q / tl.sqrt(tl.sum(q * q) + 1e-6)
        q *= SCALE
        result = tl.sum(state * q[None, :], 1)
        tl.store(Out + (token * H + head) * VALUE_DIM + value, result)

        # Snapshot columns are relative to the window, independent of src_col.
        dst_slot = tl.load(slots + (token - start) * SLOT_STRIDES[1]).to(tl.int64)
        if dst_slot > 0 and dst_slot < num_slots:
            tl.store(state_tile + dst_slot * STATE_STRIDE, state)


def try_gdp_decode_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    decay_lower_bound: float | None = None,
) -> bool:
    """Write outputs and FP32 snapshots in place for supported decode layouts."""
    num_tokens = q.shape[0]
    key_dim, value_dim, num_updates = 128, 64, 3
    heads = q.shape[1] if q.ndim == 3 else 0
    if a_log is not None:
        if (
            heads not in (24, 32, 64)
            or dt_bias is None
            or a_log.shape != (heads,)
            or dt_bias.shape != (heads,)
            or not a_log.is_contiguous()
            or not dt_bias.is_contiguous()
            or a_log.device != q.device
            or dt_bias.device != q.device
            or any(
                t.dtype not in (torch.bfloat16, torch.float32)
                for t in (g, beta, a_log, dt_bias)
            )
        ):
            return False
    elif heads != 24 or g.dtype != torch.float32 or beta.dtype != torch.float32:
        return False
    if (
        q.shape != (num_tokens, heads, key_dim)
        or k.shape != (num_tokens, heads, num_updates, key_dim)
        or v.shape != (num_tokens, heads, num_updates, value_dim)
        or g.shape != (num_tokens, heads)
        or beta.shape != (num_tokens, heads, num_updates)
        or output.shape != (num_tokens, heads, value_dim)
        or state.shape[1:] != (heads, value_dim, key_dim)
        or state.dtype != torch.float32
        or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or output.dtype != q.dtype
        or any(t.stride(-1) != 1 for t in (q, k, v))
        or state.stride()[1:] != (value_dim * key_dim, key_dim, 1)
        or state.stride(0) < heads * value_dim * key_dim
        or not output.is_contiguous()
        or state_indices.ndim != 2
    ):
        return False

    num_seqs, window = state_indices.shape
    index_dtypes = (torch.int32, torch.int64)
    if (
        not num_seqs
        or not 1 <= window <= 4
        or (num_accepted_tokens is None and window != 1)
        or query_start_loc.shape != (num_seqs + 1,)
        or not query_start_loc.is_contiguous()
        or query_start_loc.dtype not in index_dtypes
        or state_indices.dtype not in index_dtypes
        or (
            num_accepted_tokens is not None
            and (
                num_accepted_tokens.shape != (num_seqs,)
                or not num_accepted_tokens.is_contiguous()
                or num_accepted_tokens.dtype not in index_dtypes
                or num_accepted_tokens.device != q.device
            )
        )
        or not q.is_cuda
        or any(
            t.device != q.device
            for t in (k, v, g, beta, state, state_indices, query_start_loc, output)
        )
    ):
        return False

    block_v = 32
    _gdp_decode_kernel[(num_seqs, heads, value_dim // block_v)](
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        decay_lower_bound if decay_lower_bound is not None else 0.0,
        state,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        output,
        state.shape[0],
        num_tokens,
        Q_STRIDES=q.stride(),
        K_STRIDES=k.stride(),
        V_STRIDES=v.stride(),
        G_STRIDES=g.stride(),
        BETA_STRIDES=beta.stride(),
        SLOT_STRIDES=state_indices.stride(),
        STATE_STRIDE=state.stride(0),
        WINDOW=window,
        H=heads,
        BK=key_dim,
        VALUE_DIM=value_dim,
        BV=block_v,
        SCALE=key_dim**-0.5,
        FUSE_GATES=a_log is not None,
        HAS_LOWER_BOUND=decay_lower_bound is not None,
        num_warps=4,
    )
    return True
