# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Width-four GDP prefill convolution into compact Householder layout."""

import torch

from vllm import envs
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.l2norm import USE_DEFAULT_FLA_NORM
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from .gdp_prefill_prep import HEADS, KEY_DIM, UPDATES, VALUE_DIM

CHANNELS = HEADS * (KEY_DIM + UPDATES * (KEY_DIM + VALUE_DIM))


@triton.jit
def _conv_pack_kernel(
    X,
    W,
    State,
    Slots,
    HasState,
    Starts,
    Seq,
    Tile,
    Q,
    K,
    V,
    stride_x_token,
    stride_w_channel,
    stride_w_tap,
    stride_state_slot,
    stride_state_channel,
    stride_state_token,
    stride_slot,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
):
    pid = tl.program_id(0)
    seq = tl.load(Seq + pid)
    if seq < 0:
        return
    slot = tl.load(Slots + seq * stride_slot).to(tl.int64)
    if slot <= 0:
        return
    start = tl.load(Starts + seq).to(tl.int64)
    length = tl.load(Starts + seq + 1) - start
    tile = tl.load(Tile + pid)
    t = tile * 8 + tl.arange(0, 8)
    c = tl.arange(0, D)
    group = tl.program_id(1)
    is_v = group >= H * (1 + R)
    width = tl.where(is_v, DV, D)
    base = tl.where(is_v, H * (1 + R) * D + (group - H * (1 + R)) * DV, group * D)
    channel = base + c
    state = State + slot * stride_state_slot + channel * stride_state_channel
    x = X + start * stride_x_token + channel
    has_state = tl.load(HasState + seq).to(tl.int1)
    valid = (t[:, None] < length) & (c[None, :] < width)
    acc = tl.full((8, D), 0, tl.float32)
    for j in tl.static_range(4):
        pos = t[:, None] + j - 3
        value = tl.load(x[None, :] + pos * stride_x_token, valid & (pos >= 0), 0.0)
        if j < 3:
            history = tl.load(
                state[None, :] + (pos + 3) * stride_state_token,
                valid & (pos < 0) & has_state,
                0.0,
            )
            value = tl.where(pos < 0, history, value)
        w = tl.load(W + channel * stride_w_channel + j * stride_w_tap, c < width, 0.0)
        acc += value.to(tl.float32) * w[None, :].to(tl.float32)

    # Only tile zero consumes old history and owns the cache update.
    if tile == 0:
        i = tl.arange(0, 4)[:, None]
        tail = length - 3 + i
        mask = (i < 3) & (c[None, :] < width)
        raw = tl.load(x[None, :] + tail * stride_x_token, mask & (tail >= 0), 0.0)
        prev = tl.load(
            state[None, :] + (tail + 3) * stride_state_token,
            mask & (tail < 0) & has_state,
            0.0,
        )
        tl.debug_barrier()
        tl.store(
            state[None, :] + i * stride_state_token, tl.where(tail < 0, prev, raw), mask
        )

    y = (acc / (1 + tl.exp(-acc))).to(tl.bfloat16)
    token = start + t
    index = (group - H) % (H * R)
    row = (token * R + index % R) * H + index // R
    if is_v:
        tl.store(V + row[:, None] * DV + c[None, :], y, valid)
    else:
        z = y.to(tl.float32)
        z *= tl.rsqrt(tl.sum(z * z, axis=1) + 1e-6)[:, None]
        if group < H:
            tl.store(Q + (token * H + group)[:, None] * D + c[None, :], z, valid)
        else:
            tl.store(K + row[:, None] * D + c[None, :], z, valid)


def conv_pack_prefill(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    metadata: GDNAttentionMetadata,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    slots = metadata.non_spec_state_indices_tensor
    starts = metadata.non_spec_query_start_loc
    has_state = metadata.has_initial_state
    tiles = (metadata.nums_dict or {}).get(8)
    if (
        metadata.num_decode_tokens
        or envs.VLLM_BATCH_INVARIANT
        or USE_DEFAULT_FLA_NORM
        or x.shape[1] != CHANNELS
        or x.stride(1) != 1
        or weight.shape != (CHANNELS, 4)
        or state.shape[1] != CHANNELS
        or state.shape[2] < 3
        or x.dtype != torch.bfloat16
        or state.dtype != x.dtype
        or slots is None
        or slots.ndim != 1
        or starts is None
        or not starts.is_contiguous()
        or has_state is None
        or not has_state.is_contiguous()
        or tiles is None
        or not tiles["tot"]
        or tiles["batch_ptr"] is None
        or tiles["token_chunk_offset_ptr"] is None
        or not current_platform.is_device_capability(121)
    ):
        return None

    n = x.shape[0]
    q = x.new_empty(1, n, HEADS, KEY_DIM)
    k = x.new_empty(1, n * UPDATES, HEADS, KEY_DIM)
    v = x.new_empty(1, n * UPDATES, HEADS, VALUE_DIM)
    _conv_pack_kernel[(tiles["tot"], HEADS * (1 + 2 * UPDATES))](
        x,
        weight,
        state,
        slots,
        has_state,
        starts,
        tiles["batch_ptr"],
        tiles["token_chunk_offset_ptr"],
        q,
        k,
        v,
        x.stride(0),
        *weight.stride(),
        *state.stride(),
        slots.stride(0),
        HEADS,
        UPDATES,
        KEY_DIM,
        VALUE_DIM,
        num_warps=4,
    )
    return q, k, v
