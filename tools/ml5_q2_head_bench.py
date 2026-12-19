#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone microbenchmark & numerical parity check for ML5 Q2Head (INT4-g32 or exact BF16 rescore).

Run on a drained DGX Spark (GB10 sm_121):
  python tools/ml5_q2_head_bench.py \
    --model /path/to/nemochonk-nano \
    --mode bf16 \
    --q2-out ~/.cache/vllm/ml5_q2_head/q2-head-bf16-g64-v1.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from vllm.model_executor.layers.quantization.online.int4 import (
    quantize_int4_to_mp_layout,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    unpack_quantized_values_into_int32,
)
from vllm.models.mistral.mistral_large5.nvidia.q2_head.q2_head import (
    Q2Head,
    quantize_from_bf16,
    quantize_from_int4,
)
from vllm.scalar_type import scalar_types


@torch.no_grad()
def exact_int4_reference(
    hidden: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    zp_u8: torch.Tensor,
) -> torch.Tensor:
    """Reference exact matmul hidden @ dequant(INT4-g32)^T in BF16->FP32."""
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32) * 4
    out = torch.empty(
        (hidden.shape[0], packed.shape[0]), dtype=torch.float32, device=hidden.device
    )
    h_f = hidden.float()
    for start in range(0, packed.shape[0], 4096):
        end = start + 4096
        codes = ((packed[start:end].unsqueeze(-1) >> shifts) & 0xF).reshape(-1, 96, 32)
        deq = (
            (codes - zp_u8[start:end].to(torch.int32).unsqueeze(-1)).to(torch.bfloat16)
            * scales[start:end].unsqueeze(-1)
        ).reshape(-1, 3072)
        out[:, start:end] = (h_f @ deq.float().t()).to(torch.bfloat16).float()
    return out


def time_cuda(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to NemoChonk-Nano checkpoint dir")
    ap.add_argument("--q2-out", required=True, help="Path to save/load Q2 screen .pt")
    ap.add_argument("--mode", choices=["bf16", "int4"], default="bf16")
    ap.add_argument("--margin", type=float, default=10.0)
    ap.add_argument("--cap", type=int, default=512)
    args = ap.parse_args()

    model_dir = Path(args.model)
    q2_path = Path(args.q2_out)

    index = json.loads(
        (model_dir / "consolidated.safetensors.index.json").read_text()
    )["weight_map"]
    key = "output.weight"
    t0 = time.perf_counter()
    with safe_open(model_dir / index[key], framework="pt", device="cpu") as f:
        w_bf16 = f.get_tensor(key).cuda().contiguous()
    print(
        f"Loaded {key} {tuple(w_bf16.shape)} {w_bf16.dtype} in {time.perf_counter()-t0:.2f}s"
    )

    packed = scales = zp_u8 = None
    if args.mode == "int4":
        t0 = time.perf_counter()
        packed, scales, zp_packed = quantize_int4_to_mp_layout(
            w_bf16, group_size=32, mse_clip=True
        )
        zp_u8 = (
            unpack_quantized_values_into_int32(
                zp_packed, scalar_types.uint4, packed_dim=0
            )
            .to(torch.uint8)
            .contiguous()
        )
        del w_bf16, zp_packed
        torch.cuda.synchronize()
        print(f"Quantized INT4-g32 MSE-clip in {time.perf_counter()-t0:.2f}s")

    if q2_path.is_file():
        codes, q2_scales = torch.load(q2_path, weights_only=True)
        print(f"Loaded Q2 screen from {q2_path}")
    else:
        t0 = time.perf_counter()
        if args.mode == "int4":
            codes, q2_scales = quantize_from_int4(packed, scales, zp_u8)
        else:
            codes, q2_scales = quantize_from_bf16(w_bf16)
        q2_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = q2_path.with_suffix(f".{os.getpid()}.tmp")
        torch.save((codes.cpu(), q2_scales.cpu()), tmp)
        os.replace(tmp, q2_path)
        print(f"Built & saved Q2 screen to {q2_path} in {time.perf_counter()-t0:.1f}s")

    q2 = Q2Head(codes.cuda(), q2_scales.cuda())

    torch.manual_seed(0)
    for rows in (1, 2, 4, 8, 12, 16):
        hidden = torch.randn((rows, 3072), dtype=torch.bfloat16, device="cuda") * 0.5
        approx = q2.screen(hidden)
        if args.mode == "int4":
            exact = exact_int4_reference(hidden, packed, scales, zp_u8)
            rescored = q2.rescore_int4(
                hidden, packed, scales, zp_u8, margin=args.margin, cap=args.cap,
                approximate=approx, out_dtype=torch.float32,
            )
            t_full = time_cuda(
                lambda: q2.rescore_int4(
                    hidden, packed, scales, zp_u8, margin=args.margin, cap=args.cap,
                    out_dtype=torch.float32,
                )
            )
        else:
            exact = F.linear(hidden.float(), w_bf16.float())
            rescored = q2.rescore_bf16(
                hidden, w_bf16, margin=args.margin, cap=args.cap,
                approximate=approx, out_dtype=torch.float32,
            )
            t_full = time_cuda(
                lambda: q2.rescore_bf16(
                    hidden, w_bf16, margin=args.margin, cap=args.cap,
                    out_dtype=torch.float32,
                )
            )
        finite = rescored.isfinite()
        max_diff = (rescored[finite] - exact[finite]).abs().max().item()
        argmax_ok = (exact.argmax(-1) == rescored.argmax(-1)).all().item()
        required = exact >= exact.amax(-1, keepdim=True) - (math.log(200) + 0.125)
        set_misses = (required & ~finite).sum().item()
        t_screen = time_cuda(lambda: q2.screen(hidden))
        print(
            f"rows={rows:2d}: screen={t_screen:.3f}ms  screen+rescore={t_full:.3f}ms  "
            f"rescore_overhead={t_full - t_screen:.3f}ms  "
            f"argmax_ok={argmax_ok}  min_p_misses={set_misses}  max_abs_diff={max_diff:.6f}"
        )


if __name__ == "__main__":
    main()
