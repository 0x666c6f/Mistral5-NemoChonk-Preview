# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# ruff: noqa: E501


import torch

from vllm import envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .index import prepare_chunk_indices
from .op import exp
from .utils import FLA_CHUNK_SIZE, check_shared_mem, is_nvidia_hopper

BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]
NUM_WARPS = [2, 4] if is_nvidia_hopper else [2, 4, 8]


def _prune_configs(configs, named_args, **kwargs):
    if (
        envs.VLLM_ML5_GDP_PREFILL_ZERO_COPY
        and kwargs["OUTPUT_STRIDE"] > 1
        and kwargs["V"] == 64
        and current_platform.is_device_capability(121)
    ):
        return [c for c in configs if c.kwargs["BV"] == 64 and c.num_warps == 2]
    return configs


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BK": BK, "BV": BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BKV_LIST
        for BV in BKV_LIST
        for num_warps in NUM_WARPS
        for num_stages in [2, 3, 4]
    ],
    prune_configs_by={"early_config_prune": _prune_configs},
    key=["H", "K", "V", "BT", "OUTPUT_STRIDE"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    OUTPUT_STRIDE: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = (
        tl.program_id(1 if OUTPUT_STRIDE > 1 else 0),
        tl.program_id(0 if OUTPUT_STRIDE > 1 else 1).to(tl.int64),
        tl.program_id(2).to(tl.int64),
    )
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    q += ((bos // OUTPUT_STRIDE) * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    v += (bos * H + i_h) * V
    o += ((bos // OUTPUT_STRIDE) * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * V * K

    b_o = tl.zeros([BQ, BV], dtype=tl.float32)
    b_A = tl.zeros([BQ, BT], dtype=tl.float32)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    if OUTPUT_STRIDE > 1:
        # A chunk may start midway through the first query's group of steps.
        o_q = i_t * BT // OUTPUT_STRIDE + tl.arange(0, BQ)
        o_qt = (o_q + 1) * OUTPUT_STRIDE - 1
        m_q = o_qt < tl.minimum(T, (i_t + 1) * BT)
    else:
        o_q, o_qt, m_q = o_t, o_t, m_t
    o_v = i_v * BV + tl.arange(0, BV)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_q = q + o_q[:, None] * (Hg * K) + o_k[None, :]
        p_k = k + o_k[:, None] + o_t[None, :] * (Hg * K)
        p_h = h + o_v[:, None] * K + o_k[None, :]
        # [BQ, BK]
        b_q = tl.load(p_q, mask=m_q[:, None] & m_k[None, :], other=0.0)
        # [BK, BT]
        b_k = tl.load(p_k, mask=m_k[:, None] & m_t[None, :], other=0.0)
        # [BV, BK]
        b_h = tl.load(p_h, mask=(o_v[:, None] < V) & m_k[None, :], other=0.0)

        # [BQ, BK] @ [BK, BV] -> [BQ, BV]
        b_o += tl.dot(b_q, tl.trans(b_h))
        # [BQ, BK] @ [BK, BT] -> [BQ, BT]
        b_A += tl.dot(b_q, b_k)

    if USE_G:
        g += bos * H + i_h
        p_g = g + o_t * H
        b_g = tl.load(p_g, mask=m_t, other=0.0)
        if OUTPUT_STRIDE > 1:
            b_gq = tl.load(g + o_qt * H, mask=m_q, other=0.0)
        else:
            b_gq = b_g
        b_o = b_o * exp(b_gq)[:, None]
        b_A = b_A * exp(b_gq[:, None] - b_g[None, :])

    m_A = (o_qt[:, None] >= o_t[None, :]) & (m_q[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
    p_o = o + o_q[:, None] * (H * V) + o_v[None, :]
    b_v = tl.load(p_v, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)

    # to fix mma -> mma layout conversion
    # already solved by triton v3.2 or higher
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_q[:, None] & (o_v < V)[None, :])


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,  # cumsum of log decay
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    core_attn_out: torch.Tensor | None = None,
    output_stride: int = 1,
) -> torch.Tensor:
    B, TQ, Hg, K = q.shape
    _, T, H, V = v.shape
    BT = chunk_size
    BQ = (
        BT
        if output_stride == 1
        else max(16, triton.next_power_of_2(triton.cdiv(BT, output_stride)))
    )
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if core_attn_out is not None:
        numel = B * TQ * H * V
        assert core_attn_out.numel() >= numel, (
            f"core_attn_out too small: {core_attn_out.numel()} < {numel}"
        )
        o = core_attn_out[:numel].view(B, TQ, H, V)
    elif output_stride > 1:
        o = v.new_empty(B, TQ, H, V)
    else:
        o = torch.empty_like(v)

    def grid(meta):
        NV = triton.cdiv(V, meta["BV"])
        return (NT, NV, B * H) if output_stride > 1 else (NV, NT, B * H)

    chunk_fwd_kernel_o[grid](
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        chunk_indices,
        scale,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BQ=BQ,
        OUTPUT_STRIDE=output_stride,
    )
    return o
