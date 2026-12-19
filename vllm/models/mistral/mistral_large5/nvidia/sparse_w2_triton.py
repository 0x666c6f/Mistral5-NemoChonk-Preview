# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation-sparse indexed MXFP4 down projection for ML5 on GB10."""

import torch

from vllm.triton_utils import tl, triton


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
def _exact_transpose_nibbles_kernel(W, Col):
    """Bit-exact 32x32 E2M1 nibble transpose without dequantization or requantization.

    Preserves the checkpoint's exact original MXFP4 weights (0% requantization error,
    100% prefill/decode parity) in column-major (E, 4096, 384) layout.
    """
    group = tl.program_id(0)
    e = group // (24 * 128)
    rem = group % (24 * 128)
    n_blk = rem // 128
    k_blk = rem % 128
    row = n_blk * 32 + tl.arange(0, 32)
    kb = k_blk * 16 + tl.arange(0, 16)
    x = tl.load(W + (e * 768 + row[:, None]) * 2048 + kb[None, :])
    lo = x & 0x0F
    hi = (x >> 4) & 0x0F
    nib_nk = tl.reshape(tl.join(lo, hi), (32, 32))
    nib_kn = tl.trans(nib_nk)
    a, b = tl.split(tl.reshape(nib_kn, (32, 16, 2)))
    packed = (a | (b << 4)).to(tl.uint8)
    k_out = k_blk * 32 + tl.arange(0, 32)
    nb_out = n_blk * 16 + tl.arange(0, 16)
    tl.store(Col + (e * 4096 + k_out[:, None]) * 384 + nb_out[None, :], packed)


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
        x = tl.load(Col + col[:, None] * 384 + n[None, :])
        scale = tl.load(Scale + col[:, None] * 24 + n[None, :] // 16)
        lo, hi = _unpack(x)
        factor = val[:, None] * _scale(scale)
        even += lo * factor
        odd += hi * factor
    result = tl.join(tl.sum(even, 0), tl.sum(odd, 0))
    tl.store(
        Out + pair * 768 + tl.program_id(0) * BN + tl.arange(0, BN),
        tl.reshape(result, (BN,)),
    )


@triton.jit
def _exact_sparse_w2_decode_kernel(
    Experts, Ids, Vals, Counts, Col, KScale16, Out, BN: tl.constexpr, BK: tl.constexpr
):
    """Zero-requantization sparse MXFP4 W2 decode using original K-group E8M0 scales.

    KScale16 has shape (512, 128, 384) uint16 — packing (scale[2*n], scale[2*n+1])
    so each coalesced 16-bit load supplies exact scales for both nibbles of `x`.
    Because `Ids` is compacted in ascending `k` order, consecutive active indices
    in the same 32-element K-group reuse the same KScale16 row in L1/L2 cache.
    """
    pair = tl.program_id(1)
    expert = tl.load(Experts + pair).to(tl.int32)
    n_pair = tl.program_id(0) * (BN // 2) + tl.arange(0, BN // 2)
    count = tl.where((expert >= 0) & (expert < 512), tl.load(Counts + pair), 0)
    even = tl.full((BK, BN // 2), 0.0, tl.float32)
    odd = tl.full((BK, BN // 2), 0.0, tl.float32)
    for start in range(0, count, BK):
        i = start + tl.arange(0, BK)
        offset = pair * 4096 + i
        k = tl.load(Ids + offset, i < count, 0).to(tl.int32)
        val = tl.load(Vals + offset, i < count, 0.0).to(tl.float32)
        col = expert * 4096 + k
        g = expert * 128 + (k >> 5)
        x = tl.load(
            Col + col[:, None] * 384 + n_pair[None, :], eviction_policy="evict_first"
        )
        sp = tl.load(KScale16 + g[:, None] * 384 + n_pair[None, :]).to(tl.uint32)
        s_even = sp & 0xFF
        s_odd = (sp >> 8) & 0xFF
        lo, hi = _unpack(x)
        even += lo * (val[:, None] * _scale(s_even))
        odd += hi * (val[:, None] * _scale(s_odd))
    result = tl.join(tl.sum(even, 0), tl.sum(odd, 0))
    tl.store(
        Out + pair * 768 + tl.program_id(0) * BN + tl.arange(0, BN),
        tl.reshape(result, (BN,)),
    )


class SparseW2:
    def __init__(self, device: torch.device, exact: bool = False):
        self.exact = exact
        self.w2_col = torch.empty((512, 4096, 384), device=device, dtype=torch.uint8)
        if exact:
            # Exact same byte footprint as re-quantized (50,331,648 B/layer):
            # (512, 128, 768) uint8 viewed as (512, 128, 384) uint16.
            self.w2_kscale = torch.empty(
                (512, 128, 768), device=device, dtype=torch.uint8
            )
            self.w2_col_scale = None
        else:
            self.w2_col_scale = torch.empty(
                (512, 4096, 24), device=device, dtype=torch.uint8
            )
            self.w2_kscale = None
        self.ids = torch.empty((160, 4096), device=device, dtype=torch.int16)
        self.vals = torch.empty_like(self.ids, dtype=torch.bfloat16)
        self.counts = torch.empty(160, device=device, dtype=torch.int32)

    def pack(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        assert weight.is_contiguous() and scale.is_contiguous()
        if self.exact:
            _exact_transpose_nibbles_kernel[(512 * 24 * 128,)](
                weight.view(torch.uint8),
                self.w2_col,
            )
            self.w2_kscale.copy_(scale.view(torch.uint8).transpose(1, 2))
        else:
            _transpose_kernel[(512 * 24 * 128,)](
                weight.view(torch.uint8),
                scale.view(torch.uint8),
                self.w2_col,
                self.w2_col_scale,
            )

    def __call__(
        self, x: torch.Tensor, experts: torch.Tensor, out: torch.Tensor
    ) -> None:
        pairs = experts.numel()
        _compact_kernel[(pairs,)](x, self.ids, self.vals, self.counts)
        if self.exact:
            if pairs <= 40:
                bn, bk, warps, stages = 256, 64, 4, 3
            elif pairs <= 100:
                bn, bk, warps, stages = 256, 16, 8, 3
            else:
                bn, bk, warps, stages = 256, 64, 4, 2
            _exact_sparse_w2_decode_kernel[(768 // bn, pairs)](
                experts,
                self.ids,
                self.vals,
                self.counts,
                self.w2_col,
                self.w2_kscale.view(torch.uint16),
                out,
                bn,
                bk,
                num_warps=warps,
                num_stages=stages,
            )
            return
        bn, bk, warps = 256, 32, 4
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
        )
