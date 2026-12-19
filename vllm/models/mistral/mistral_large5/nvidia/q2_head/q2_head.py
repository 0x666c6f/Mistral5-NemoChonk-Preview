# SPDX-License-Identifier: Apache-2.0
# Screening kernel layout and 2-bit quantizer adapted from
# sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark (Apache-2.0).
"""2-bit group-64 lm_head screen + fused exact INT4-g32 rescore for ML5 Nano."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import torch
import triton
import triton.language as tl

VOCAB_SIZE = 262144
HIDDEN_SIZE = 3072
INT4_GROUP_SIZE = 32
INT4_NUM_GROUPS = HIDDEN_SIZE // INT4_GROUP_SIZE  # 96
INT4_PACKED_K = HIDDEN_SIZE // 8  # 384


def _resolve_nvcc() -> str:
    for candidate in (
        os.environ.get("NVCC"),
        os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc"),
        shutil.which("nvcc"),
    ):
        if candidate and os.path.isfile(candidate):
            return candidate
    raise RuntimeError("nvcc not found; cannot compile ML5 Q2 head screen kernel")


def compile_or_load_screen_so(arch: str | None = None) -> Path:
    """Return path to compiled screen.so, building it once into the user cache."""
    override = os.environ.get("VLLM_ML5_Q2_HEAD_SO")
    if override and os.path.isfile(override):
        return Path(override)

    src = Path(__file__).with_name("screen.cu")
    if arch is None:
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"

    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache_root = (
        Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        / "vllm"
        / "ml5_q2_head"
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    so_path = cache_root / f"screen_{arch}_{digest}.so"
    if so_path.is_file():
        return so_path

    tmp_path = so_path.with_suffix(f".{os.getpid()}.tmp.so")
    nvcc = _resolve_nvcc()
    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        f"-arch={arch}",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        str(src),
        "-o",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp_path, so_path)
    return so_path


@triton.jit
def _int4_g32_rescore_scatter_kernel(
    hidden_ptr,
    packed_ptr,
    scales_ptr,
    zp_ptr,
    ids_ptr,
    scores_ptr,
    out_ptr,
    margin,
    CAP: tl.constexpr,
    DUAL: tl.constexpr,
    VOCAB: tl.constexpr,
    ROUND_BF16_OUT: tl.constexpr,
):
    """Exact INT4-g32 asymmetric dot product for screened candidates, fused with margin filter & scatter.

    Grid: (rows, CAP). Candidates outside (rank < 16 or score >= best - margin) return
    immediately without touching the INT4 weight table.
    """
    row = tl.program_id(0).to(tl.int64)
    rank = tl.program_id(1).to(tl.int64)

    score = tl.load(scores_ptr + row * CAP + rank)
    best = tl.load(scores_ptr + row * CAP)
    if DUAL:
        # Widen when fewer than 16 candidates meet the narrow cutoff.
        sixteenth = tl.load(scores_ptr + row * CAP + 15)
        margin = tl.where(sixteenth < best - 3.5, 7.5, 3.5)
    valid = (score > -float("inf")) & ((rank < 16) | (score >= best - margin))
    if not valid:
        return

    token_id = tl.load(ids_ptr + row * CAP + rank).to(tl.int64)
    h_row_ptr = hidden_ptr + row * 3072
    p_row_ptr = packed_ptr + token_id * 384
    s_row_ptr = scales_ptr + token_id * 96
    z_row_ptr = zp_ptr + token_id * 96

    shifts = tl.arange(0, 8) * 4
    acc = tl.zeros((), dtype=tl.float32)

    # 3072 = 3 chunks * 32 groups * 32 elements (128 int32 words per chunk)
    for chunk in tl.static_range(3):
        g_offs = chunk * 32 + tl.arange(0, 32)
        w_offs = chunk * 128 + tl.arange(0, 128)
        k_offs = chunk * 1024 + tl.arange(0, 1024)

        scales = tl.load(s_row_ptr + g_offs)  # [32] bf16
        zp = tl.load(z_row_ptr + g_offs).to(tl.int32)  # [32] int32
        words = tl.load(p_row_ptr + w_offs)  # [128] int32

        codes = (words[:, None] >> shifts[None, :]) & 0xF  # [128, 8] int32
        codes = tl.reshape(codes, (32, 32))
        w_bf16 = (codes - zp[:, None]).to(tl.bfloat16) * scales[:, None]
        w_f32 = tl.reshape(w_bf16, (1024,)).to(tl.float32)

        h_f32 = tl.load(h_row_ptr + k_offs).to(tl.float32)
        acc += tl.sum(w_f32 * h_f32, axis=0)

    if ROUND_BF16_OUT:
        val = acc.to(tl.bfloat16).to(out_ptr.dtype.element_ty)
    else:
        val = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * VOCAB + token_id, val)


@triton.jit
def _bf16_rescore_scatter_kernel(
    hidden_ptr,
    weight_ptr,
    ids_ptr,
    scores_ptr,
    out_ptr,
    margin,
    CAP: tl.constexpr,
    DUAL: tl.constexpr,
    VOCAB: tl.constexpr,
    ROUND_BF16_OUT: tl.constexpr,
):
    """Exact BF16->FP32 dot product for screened candidates, fused with margin filter & scatter.

    Grid: (rows, CAP). Candidates outside (rank < 16 or score >= best - margin) return
    immediately without touching the BF16 lm_head weight table.
    """
    row = tl.program_id(0).to(tl.int64)
    rank = tl.program_id(1).to(tl.int64)

    score = tl.load(scores_ptr + row * CAP + rank)
    best = tl.load(scores_ptr + row * CAP)
    if DUAL:
        sixteenth = tl.load(scores_ptr + row * CAP + 15)
        margin = tl.where(sixteenth < best - 3.5, 7.5, 3.5)
    valid = (score > -float("inf")) & ((rank < 16) | (score >= best - margin))
    if not valid:
        return

    token_id = tl.load(ids_ptr + row * CAP + rank).to(tl.int64)
    h_row_ptr = hidden_ptr + row * 3072
    w_row_ptr = weight_ptr + token_id * 3072

    acc = tl.zeros((), dtype=tl.float32)
    for chunk in tl.static_range(3):
        k_offs = chunk * 1024 + tl.arange(0, 1024)
        w_f32 = tl.load(w_row_ptr + k_offs).to(tl.float32)
        h_f32 = tl.load(h_row_ptr + k_offs).to(tl.float32)
        acc += tl.sum(w_f32 * h_f32, axis=0)

    if ROUND_BF16_OUT:
        val = acc.to(tl.bfloat16).to(out_ptr.dtype.element_ty)
    else:
        val = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * VOCAB + token_id, val)


class Q2Head:
    """2-bit group-64 screening head with exact INT4-g32 rescore."""

    def __init__(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        arch: str | None = None,
    ):
        self.codes = codes
        self.scales = scales
        so_path = compile_or_load_screen_so(arch=arch)
        lib = ctypes.CDLL(str(so_path))
        self.launch = lib.launch_screen
        self.launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
        self.launch.restype = ctypes.c_int
        self._screen_buf = torch.empty(
            (16, VOCAB_SIZE), dtype=torch.float32, device=codes.device
        )

    def screen(self, hidden: torch.Tensor) -> torch.Tensor:
        source = hidden.to(torch.float16).contiguous()
        result = self._screen_buf[: source.shape[0]]
        status = self.launch(
            source.data_ptr(),
            self.codes.data_ptr(),
            self.scales.data_ptr(),
            result.data_ptr(),
            source.shape[0],
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"Q2 screen kernel launch failed: {status}")
        return result

    def rescore_int4(
        self,
        hidden: torch.Tensor,
        packed: torch.Tensor,
        scales: torch.Tensor,
        zp_u8: torch.Tensor,
        margin: float = 10.0,
        cap: int = 512,
        approximate: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        round_bf16_out: bool = True,
    ) -> torch.Tensor:
        if approximate is None:
            approximate = self.screen(hidden)
        scores, ids = approximate.topk(cap, dim=-1)
        hidden_c = hidden.contiguous()
        dtype = out_dtype or hidden_c.dtype
        result = torch.full(
            approximate.shape, -torch.inf, dtype=dtype, device=hidden_c.device
        )
        _int4_g32_rescore_scatter_kernel[(hidden_c.shape[0], cap)](
            hidden_c,
            packed,
            scales,
            zp_u8,
            ids,
            scores,
            result,
            float(margin),
            CAP=cap,
            DUAL=cap >= 16 and os.getenv("VLLM_ML5_Q2_HEAD_DUAL") == "1",
            VOCAB=approximate.shape[1],
            ROUND_BF16_OUT=round_bf16_out,
            num_warps=4,
        )
        return result

    def rescore_bf16(
        self,
        hidden: torch.Tensor,
        weight_bf16: torch.Tensor,
        margin: float = 10.0,
        cap: int = 512,
        approximate: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        round_bf16_out: bool = False,
    ) -> torch.Tensor:
        if approximate is None:
            approximate = self.screen(hidden)
        scores, ids = approximate.topk(cap, dim=-1)
        hidden_c = hidden.contiguous()
        dtype = out_dtype or hidden_c.dtype
        result = torch.full(
            approximate.shape, -torch.inf, dtype=dtype, device=hidden_c.device
        )
        _bf16_rescore_scatter_kernel[(hidden_c.shape[0], cap)](
            hidden_c,
            weight_bf16,
            ids,
            scores,
            result,
            float(margin),
            CAP=cap,
            DUAL=cap >= 16 and os.getenv("VLLM_ML5_Q2_HEAD_DUAL") == "1",
            VOCAB=approximate.shape[1],
            ROUND_BF16_OUT=round_bf16_out,
            num_warps=4,
        )
        return result


@torch.no_grad()
def quantize_rows_to_q2(
    row_dequant_fn,
    num_rows: int = VOCAB_SIZE,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 2-bit group-64 screening weights (codes, scales) in screen.cu MMA layout.

    row_dequant_fn(start, end) returns an fp32 tensor of shape [end - start, 3072]
    on device representing the exact target lm_head rows to track.
    """
    dev = torch.device(device)
    lane = torch.arange(32, device=dev).repeat(2)[:, None]
    slot = torch.arange(8, device=dev)[None, :]
    row = lane // 4 + (slot // 2 % 2) * 8
    col = (torch.arange(64, device=dev)[:, None] // 32) * 32 + (slot // 4) * 8
    col = col + (lane % 4) * 2 + slot % 2
    shifts = slot.to(torch.int32) * 2

    packed_chunks = []
    param_chunks = []
    for start in range(0, num_rows, 4096):
        values = row_dequant_fn(start, start + 4096)
        values = values.reshape(-1, 16, 48, 64).transpose(1, 2).contiguous()
        low = values.amin(-1, keepdim=True)
        high = values.amax(-1, keepdim=True)
        center = values.mean(-1, keepdim=True)
        best_error = torch.full_like(low, torch.inf)
        best_codes = best_step = best_offset = None
        for lower in (0.70, 0.85, 1.00):
            for upper in (0.70, 0.85, 1.00):
                offset = (center + (low - center) * lower).half().float()
                step = (
                    (center + (high - center) * upper - offset) / 3.0
                ).half().float()
                codes = ((values - offset) / step.clamp_min(1e-12)).round().clamp_(0, 3)
                reconstructed = (codes * step + offset).half().float()
                error = (reconstructed - values).square().sum(-1, keepdim=True)
                better = error < best_error
                if best_codes is None:
                    best_codes, best_step, best_offset = codes, step, offset
                else:
                    best_codes = torch.where(better, codes, best_codes)
                    best_step = torch.where(better, step, best_step)
                    best_offset = torch.where(better, offset, best_offset)
                best_error = torch.minimum(best_error, error)
        assert (
            best_codes is not None
            and best_step is not None
            and best_offset is not None
        )
        first = best_codes[..., row, col].to(torch.int32)
        second = best_codes[..., row, col + 16].to(torch.int32)
        packed_chunks.append(
            (((first << shifts).sum(-1) | (second << (shifts + 16)).sum(-1)).int()).cpu()
        )
        param_chunks.append(torch.cat((best_step, best_offset), dim=-1).half().cpu())
    return torch.cat(packed_chunks), torch.cat(param_chunks)


@torch.no_grad()
def quantize_from_int4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zp_u8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize an INT4-g32 asymmetric lm_head into the 2-bit group-64 screening format."""
    device = packed.device
    shifts = torch.arange(8, device=device, dtype=torch.int32) * 4

    def dequant_chunk(start: int, end: int) -> torch.Tensor:
        p = packed[start:end]  # [B, 384] int32
        s = scales[start:end]  # [B, 96] bf16
        z = zp_u8[start:end].to(torch.int32)  # [B, 96] int32
        codes = ((p.unsqueeze(-1) >> shifts) & 0xF).reshape(
            -1, INT4_NUM_GROUPS, INT4_GROUP_SIZE
        )
        deq = ((codes - z.unsqueeze(-1)).to(torch.bfloat16) * s.unsqueeze(-1)).float()
        return deq.reshape(-1, HIDDEN_SIZE)

    return quantize_rows_to_q2(dequant_chunk, num_rows=packed.shape[0], device=device)


@torch.no_grad()
def quantize_from_bf16(
    weight_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Q2 screening weights directly from an unquantized BF16 lm_head."""
    assert weight_bf16.shape == (VOCAB_SIZE, HIDDEN_SIZE)
    assert weight_bf16.dtype == torch.bfloat16

    def dequant_chunk(start: int, end: int) -> torch.Tensor:
        return weight_bf16[start:end].float()

    return quantize_rows_to_q2(
        dequant_chunk, num_rows=weight_bf16.shape[0], device=weight_bf16.device
    )
