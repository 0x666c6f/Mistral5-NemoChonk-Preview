# SPDX-License-Identifier: Apache-2.0
# Request eligibility gate and audit logic adapted from
# sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark (q2head/integration.py, Apache-2.0).
"""GPUModelRunner integration for the 2-bit lm_head screen + exact INT4-g32 rescore."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch

import vllm.envs as envs
from vllm.logger import init_logger

from .q2_head import HIDDEN_SIZE, Q2Head, VOCAB_SIZE, quantize_from_bf16, quantize_from_int4

logger = init_logger(__name__)
_request_logs = 0


def eligible(params, lora, request_id: str) -> bool:
    """Return True iff a request can safely use the screened decode head."""
    global _request_logs
    if request_id.startswith(("_warmup_", "_context_warmup_", "_v2_mixed_warmup")):
        return False
    optional = (
        "logprobs",
        "prompt_logprobs",
        "prompt_logprob_token_ids",
        "logprob_token_ids",
        "thinking_token_budget",
    )
    modifiers = (
        "logit_bias",
        "allowed_token_ids",
        "bad_words",
        "extra_args",
        "watermarking",
        "min_tokens",
        "presence_penalty",
        "frequency_penalty",
    )
    safe = (
        params is not None
        and lora is None
        and (
            params.temperature == 0
            or (0 < params.temperature <= 1 and params.min_p >= 0.005)
        )
        and all(getattr(params, name, None) is None for name in optional)
        and not any(getattr(params, name, None) for name in modifiers)
        and params.repetition_penalty == 1
    )
    if envs.VLLM_ML5_Q2_HEAD_AUDIT and params is not None and _request_logs < 12:
        _request_logs += 1
        logger.info(
            "Q2_REQUEST safe=%s lora=%s temp=%s min_p=%s rep=%s",
            safe,
            lora is not None,
            params.temperature,
            params.min_p,
            params.repetition_penalty,
        )
    return safe


class DecodeHead:
    def __init__(self, runner):
        model = getattr(runner.model, "language_model", runner.model)
        layer, processor = model.lm_head, model.logits_processor
        packed = getattr(layer, "_q2_rescore_packed", None)
        scales = getattr(layer, "_q2_rescore_scales", None)
        zp_u8 = getattr(layer, "_q2_rescore_zp", None)
        weight_bf16 = getattr(layer, "weight", None)

        assert processor.org_vocab_size == VOCAB_SIZE and processor.scale == 1
        assert processor.soft_cap is None and not processor.logits_as_input
        assert processor.head_dtype in (None, torch.bfloat16, torch.float32)
        assert layer.tp_size == 1

        if packed is not None and scales is not None and zp_u8 is not None:
            assert packed.shape == (VOCAB_SIZE, HIDDEN_SIZE // 8) and packed.is_contiguous()
            assert scales.shape == (VOCAB_SIZE, HIDDEN_SIZE // 32) and scales.is_contiguous()
            assert zp_u8.shape == (VOCAB_SIZE, HIDDEN_SIZE // 32) and zp_u8.is_contiguous()
            self.rescore_mode = "int4"
            self.packed = packed
            self.scales = scales
            self.zp_u8 = zp_u8
            self.weight_bf16 = None
            target_device = packed.device
            default_fname = "q2-head-int4-g64-v1.pt"
        elif (
            weight_bf16 is not None
            and weight_bf16.dtype == torch.bfloat16
            and tuple(weight_bf16.shape) == (VOCAB_SIZE, HIDDEN_SIZE)
        ):
            self.rescore_mode = "bf16"
            self.packed = None
            self.scales = None
            self.zp_u8 = None
            self.weight_bf16 = weight_bf16.contiguous()
            target_device = self.weight_bf16.device
            default_fname = "q2-head-bf16-g64-v1.pt"
        else:
            raise RuntimeError(
                "VLLM_ML5_Q2_HEAD requires either an unquantized BF16 target lm_head "
                "or an INT4-g32 target lm_head (VLLM_ML5_ONLINE_INT4=1 VLLM_ML5_INT4_LM_HEAD=1)"
            )

        self.output_dtype = processor.head_dtype

        q2_spec = envs.VLLM_ML5_Q2_HEAD
        if q2_spec in ("1", "auto"):
            cache_root = (
                Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
                / "vllm"
                / "ml5_q2_head"
            )
            q2_path = cache_root / default_fname
        else:
            q2_path = Path(q2_spec)

        if q2_path.is_file():
            codes, q2_scales = torch.load(q2_path, weights_only=True)
            logger.info(
                "Loaded ML5 Q2 head screen weights (%s rescore) from %s",
                self.rescore_mode,
                q2_path,
            )
        else:
            logger.info(
                "Building ML5 Q2 head screen weights (%s rescore) into %s ...",
                self.rescore_mode,
                q2_path,
            )
            if self.rescore_mode == "int4":
                codes, q2_scales = quantize_from_int4(packed, scales, zp_u8)
            else:
                codes, q2_scales = quantize_from_bf16(self.weight_bf16)
            q2_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = q2_path.with_suffix(f".{os.getpid()}.tmp")
            torch.save((codes, q2_scales), tmp)
            os.replace(tmp, q2_path)
            logger.info("Saved ML5 Q2 head screen weights to %s", q2_path)

        assert codes.shape == (16384, 48, 64) and codes.dtype == torch.int32
        assert q2_scales.shape == (16384, 48, 16, 2) and q2_scales.dtype == torch.float16
        self.head = Q2Head(codes.to(target_device), q2_scales.to(target_device))

        self.mask = runner.masked_token_ids
        self.mask_words: dict[int, int] = {}
        if self.mask is not None:
            for token in self.mask.tolist():
                word, bit = divmod(token, 32)
                self.mask_words[word] = self.mask_words.get(word, 0) | (1 << bit)

        self.margin = float(envs.VLLM_ML5_Q2_HEAD_MARGIN)
        self.cap = int(envs.VLLM_ML5_Q2_HEAD_CAP)
        self.audit = int(envs.VLLM_ML5_Q2_HEAD_AUDIT)
        self.gaps: list[float] = []
        self.errors: list[float] = []
        self.ranks: list[int] = []
        self.argmax_misses = 0
        self.set_misses = 0
        self.max_rescore_diff = 0.0

    def _rescore(
        self, hidden: torch.Tensor, approximate: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if self.rescore_mode == "bf16":
            return self.head.rescore_bf16(
                hidden,
                self.weight_bf16,
                margin=self.margin,
                cap=self.cap,
                approximate=approximate,
                out_dtype=out_dtype,
                round_bf16_out=(out_dtype == torch.bfloat16),
            )
        return self.head.rescore_int4(
            hidden,
            self.packed,
            self.scales,
            self.zp_u8,
            margin=self.margin,
            cap=self.cap,
            approximate=approximate,
            out_dtype=out_dtype,
        )

    def mask_logits(self, logits: torch.Tensor, runner, batch, grammar) -> None:
        if self.mask is not None:
            logits.index_fill_(-1, self.mask, -torch.inf)
        if grammar is not None:
            runner.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                batch,
                grammar.structured_output_request_ids,
                grammar.grammar_bitmask,
            )

    def __call__(
        self, hidden: torch.Tensor, full_head, runner, batch, grammar
    ) -> torch.Tensor:
        audit_complete = bool(self.audit and len(self.gaps) >= self.audit)
        if audit_complete and (self.argmax_misses or self.set_misses):
            return full_head(hidden)

        if grammar is not None:
            bitmask = grammar.grammar_bitmask
            if (bitmask == -1).all():
                grammar = None
            else:
                allowed = np.count_nonzero(bitmask, axis=1)
                if self.mask_words:
                    columns = list(self.mask_words)
                    words = bitmask[:, columns].view(np.uint32)
                    keep = ~np.asarray(list(self.mask_words.values()), dtype=np.uint32)
                    allowed -= ((words != 0) & ((words & keep) == 0)).sum(axis=1)
                if not allowed.all():
                    return full_head(hidden)

        approximate = self.head.screen(hidden)
        self.mask_logits(approximate, runner, batch, grammar)
        out_dtype = self.output_dtype or hidden.dtype

        if not self.audit or audit_complete:
            return self._rescore(hidden, approximate, out_dtype)

        exact = full_head(hidden)
        self.mask_logits(exact, runner, batch, grammar)
        exact_float = exact.float()
        required = exact_float.isfinite() & (
            exact_float >= exact_float.amax(-1, keepdim=True) - (math.log(200) + 0.125)
        )
        weakest = approximate.masked_fill(~required, torch.inf).amin(-1, keepdim=True)
        gap = approximate.amax(-1) - weakest.squeeze(-1)
        errors = (approximate - exact_float).abs().masked_fill(~required, 0).amax(-1)
        rescored = self._rescore(hidden, approximate, out_dtype)
        self.gaps.extend(gap.masked_fill(~required.any(-1), 0).tolist())
        self.errors.extend(errors.tolist())
        self.ranks.extend((approximate >= weakest).sum(-1).tolist())
        self.argmax_misses += (
            (required.any(-1) & (exact.argmax(-1) != rescored.argmax(-1))).sum().item()
        )
        self.set_misses += (required & ~rescored.isfinite()).any(-1).sum().item()
        finite = rescored.isfinite()
        if finite.any():
            diff = (rescored[finite].float() - exact[finite].float()).abs().max().item()
            self.max_rescore_diff = max(self.max_rescore_diff, diff)

        if len(self.gaps) >= self.audit:
            gaps_s = sorted(self.gaps)
            errors_s = sorted(self.errors)
            report = dict(
                positions=len(gaps_s),
                margin=self.margin,
                cap=self.cap,
                argmax_misses=self.argmax_misses,
                min_p_position_misses=self.set_misses,
                max_rescore_abs_diff=self.max_rescore_diff,
                margin_p99=gaps_s[int(0.99 * (len(gaps_s) - 1))],
                margin_max=gaps_s[-1],
                rank_max=max(self.ranks),
                required_token_error_p99=errors_s[int(0.99 * (len(errors_s) - 1))],
                required_token_error_max=errors_s[-1],
            )
            logger.info("Q2_AUDIT %s", json.dumps(report))
        return exact


def sample(runner, hidden: torch.Tensor, batch, grammar) -> torch.Tensor:
    full_head = runner.model_state.compute_sample_logits
    modes = getattr(runner, "_q2_safe_slots", {})
    safe = (
        not batch.has_prefill
        and 1 <= hidden.shape[0] <= 16
        and batch.num_reqs > 0
        and all(modes.get(slot, False) for slot in batch.idx_mapping_np)
    )
    if not safe:
        return full_head(hidden)
    if not hasattr(runner, "_q2_decode_head"):
        runner._q2_decode_head = DecodeHead(runner)
    return runner._q2_decode_head(hidden, full_head, runner, batch, grammar)
