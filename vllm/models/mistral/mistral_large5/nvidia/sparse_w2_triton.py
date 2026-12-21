# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation-sparse indexed MXFP4 down projection for ML5 on GB10."""

import torch

from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _unpack(x):
    halves = tl.inline_asm_elementwise(
        "{ .reg .b8 b; cvt.u8.u32 b, $1; cvt.rn.f16x2.e2m1x2 $0, b; }",
        constraints="=r,r",
        args=[x.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    lo = halves.to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (halves >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return lo.to(tl.float32), hi.to(tl.float32)


@triton.jit
def _scale(e):
    return tl.exp2(e.to(tl.float32) - 127.0)


@triton.jit
def _transpose_kernel(W, S, Col, Scale):
    # Requantize a 32x32 tile from K groups to N groups in registers.
    group = tl.program_id(0)
    row = group // 128 * 32 + tl.arange(0, 32)
    k = group % 128
    x = tl.load(W + row[:, None] * 2048 + k * 16 + tl.arange(0, 16)[None, :])
    lo, hi = _unpack(x)
    values = tl.reshape(tl.join(lo, hi), (32, 32))
    values = tl.trans(values * _scale(tl.load(S + row * 128 + k))[:, None])
    peak = tl.max(tl.abs(values), 1)
    exponent = tl.clamp(tl.ceil(tl.log2(peak / 6.0)), -126.0, 127.0)
    normalized = values / tl.exp2(exponent)[:, None]
    a, b = tl.split(tl.reshape(normalized, (32, 16, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; cvt.u32.u8 $0, b; }",
        constraints="=r,f,f",
        args=[a, b],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    col = group // (24 * 128) * 4096 + k * 32 + tl.arange(0, 32)
    dst = col * 24 + group // 128 % 24
    tl.store(Scale + dst, exponent + 127.0)
    tl.store(Col + dst[:, None] * 16 + tl.arange(0, 16)[None, :], packed)


@triton.jit
def _compact_kernel(X, Ids, Vals, Counts):
    pair = tl.program_id(0)
    k = tl.arange(0, 4096)
    x = tl.load(X + pair * 4096 + k)
    active = x != 0
    pos = tl.cumsum(active.to(tl.int32), 0) - 1
    tl.store(Ids + pair * 4096 + pos, k, active)
    tl.store(Vals + pair * 4096 + pos, x, active)
    tl.store(Counts + pair, tl.sum(active.to(tl.int32), 0))


@triton.jit
def _clamped_relu2_compact_kernel(X, Ids, Vals, Counts, limit):
    """Bit-exact fused clamped-ReLU^2 activation + nonzero compaction.

    Matches `_clamped_relu2_bf16` + `_compact_kernel` identically while skipping
    the intermediate [pairs, 4096] BF16 global write/read and avoiding tanh on
    non-positive pre-activations (~87.7% of elements in decode).
    """
    pair = tl.program_id(0)
    k = tl.arange(0, 4096)
    x = tl.load(X + pair * 4096 + k).to(tl.float32)
    pos_x = x > 0.0
    clamped = tl.where(
        pos_x, (limit * tldevice.tanh(tl.div_rn(x, limit))).to(tl.bfloat16), 0.0
    )
    cf = clamped.to(tl.float32)
    val = (cf * cf).to(tl.bfloat16)
    active = val != 0.0
    pos = tl.cumsum(active.to(tl.int32), 0) - 1
    tl.store(Ids + pair * 4096 + pos, k, active)
    tl.store(Vals + pair * 4096 + pos, val, active)
    tl.store(Counts + pair, tl.sum(active.to(tl.int32), 0))


@triton.jit
def _sparse_w2_decode_kernel(
    Experts, Ids, Vals, Counts, Col, Scale, Out, BN: tl.constexpr, BK: tl.constexpr
):
    pair = tl.program_id(1)
    expert = tl.load(Experts + pair).to(tl.int32)
    n = tl.program_id(0) * (BN // 2) + tl.arange(0, BN // 2)
    count = tl.where((expert >= 0) & (expert < 512), tl.load(Counts + pair), 0)
    even = tl.full((BK, BN // 2), 0.0, tl.float32)
    odd = tl.full((BK, BN // 2), 0.0, tl.float32)
    for start in range(0, count, BK):
        i = start + tl.arange(0, BK)
        offset = pair * 4096 + i
        k = tl.load(Ids + offset, i < count, 0).to(tl.int32)
        val = tl.load(Vals + offset, i < count, 0.0).to(tl.float32)
        col = expert * 4096 + k
        x = tl.load(
            Col + col[:, None] * 384 + n[None, :], eviction_policy="evict_first"
        )
        scale = tl.load(
            Scale + col[:, None] * 24 + n[None, :] // 16, eviction_policy="evict_first"
        )
        lo, hi = _unpack(x)
        factor = val[:, None] * _scale(scale)
        even += lo * factor
        odd += hi * factor
    result = tl.join(tl.sum(even, 0), tl.sum(odd, 0))
    tl.store(
        Out + pair * 768 + tl.program_id(0) * BN + tl.arange(0, BN),
        tl.reshape(result, (BN,)),
    )


class SparseW2:
    def __init__(self, device: torch.device):
        self.w2_col = torch.empty((512, 4096, 384), device=device, dtype=torch.uint8)
        self.w2_col_scale = torch.empty(
            (512, 4096, 24), device=device, dtype=torch.uint8
        )
        self.ids = torch.empty((160, 4096), device=device, dtype=torch.int16)
        self.vals = torch.empty_like(self.ids, dtype=torch.bfloat16)
        self.counts = torch.empty(160, device=device, dtype=torch.int32)

    def pack(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        assert weight.is_contiguous() and scale.is_contiguous()
        _transpose_kernel[(512 * 24 * 128,)](
            weight.view(torch.uint8),
            scale.view(torch.uint8),
            self.w2_col,
            self.w2_col_scale,
        )

    def _run_decode(self, experts: torch.Tensor, out: torch.Tensor) -> None:
        pairs = experts.numel()
        # Cold-L2 GB10 (48 SM) schedule: higher block residency via 2-warp/2-stage
        # tiles with streaming evict_first hints avoids L2 thrashing at c4-c8.
        if pairs <= 40:
            bn, bk, warps, stages = 256, 32, 4, 2
        elif pairs <= 100:
            bn, bk, warps, stages = 128, 32, 2, 2
        else:
            bn, bk, warps, stages = 256, 16, 2, 2
        _sparse_w2_decode_kernel[(768 // bn, pairs)](
            experts,
            self.ids,
            self.vals,
            self.counts,
            self.w2_col,
            self.w2_col_scale,
            out,
            bn,
            bk,
            num_warps=warps,
            num_stages=stages,
        )

    def __call__(
        self, x: torch.Tensor, experts: torch.Tensor, out: torch.Tensor
    ) -> None:
        pairs = experts.numel()
        _compact_kernel[(pairs,)](x, self.ids, self.vals, self.counts)
        self._run_decode(experts, out)

    def fused_clamped_relu2_call(
        self,
        raw_gate_up: torch.Tensor,
        limit: float,
        experts: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        pairs = experts.numel()
        act_warps = 8 if pairs >= 120 else 4
        _clamped_relu2_compact_kernel[(pairs,)](
            raw_gate_up,
            self.ids,
            self.vals,
            self.counts,
            limit,
            num_warps=act_warps,
        )
        self._run_decode(experts, out)
