# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native sequential MTP drafter (`MistralLarge5MTP`) for Mistral Large 5."""

import copy
import json
from collections.abc import Iterable
from typing import ClassVar

import regex as re
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online.int4 import (
    Int4PerGroup32AsymLMHeadMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    LocalArgmaxMixin,
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.models.mistral.mistral_large5.nvidia.fp8_scales import (
    exclude_ml5_draft_latent_projections_without_fp8_scales,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.model import (
    _map_ml5_layer_subname,
    prepare_ml5_weights,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
    SparseMQAMetadata,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)
_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")


def _overlay_mtp_weights(
    weights: Iterable[tuple[str, torch.Tensor]], path: str
) -> Iterable[tuple[str, torch.Tensor]]:
    from safetensors import safe_open

    count = 0
    with safe_open(path, framework="pt", device="cpu") as overlay:
        keys = set(overlay.keys())
        for name, tensor in weights:
            if name.startswith("mtp_") and name in keys:
                replacement = overlay.get_tensor(name)
                if (
                    replacement.shape != tensor.shape
                    or replacement.dtype != tensor.dtype
                ):
                    raise ValueError(
                        f"Incompatible MTP overlay tensor {name} in {path}"
                    )
                tensor = replacement
                count += 1
            yield name, tensor
    logger.info("Overrode %d ML5 MTP tensors from %s", count, path)


def map_ml5_mtp_weight_name(
    raw_name: str,
    layer_offset: int,
    *,
    latent_moe_shortcut: bool,
) -> str | None:
    """Map a consolidated `mtp_*` checkpoint weight to `MistralLarge5MTP`."""
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not latent_moe_shortcut:
        raise ValueError(
            f"The MTP head has {raw_name}: it was trained with shortcut MoE, "
            "but params.json does not set mtp.shortcut_moe: true."
        )
    if raw_name.startswith("mtp_linear."):
        return "model.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "model.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "model.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "model.norm_h." + raw_name.removeprefix("mtp_norm_h.")
    match = _MTP_LAYER_WEIGHT.match(raw_name)
    if match is None:
        return None
    layer_idx = layer_offset + int(match.group(1))
    subname = _map_ml5_layer_subname(match.group(2))
    return f"model.layers.{layer_idx}.{subname}"


def _shard_eagle_inputs(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end]
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size : end - hidden_size]
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., : end - hidden_size]), dim=-1
    )


class MistralLarge5MTPInputProjection(RowParallelLinear):
    """Project `[inputs_embeds, hidden_states]` -> `hidden_size`."""

    def forward(  # type: ignore[override]
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.input_is_parallel:
            proj_in = _shard_eagle_inputs(
                inputs_embeds, hidden_states, self.tp_rank, self.tp_size
            )
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


def _mtp_active_rows(
    rows: torch.Tensor,
    metadata: SparseMQAMetadata,
    num_tokens: int,
    num_spec_tokens: int,
    full_graph: bool,
) -> torch.Tensor | None:
    num_reqs = metadata.block_table.shape[0]
    if not 0 < num_reqs < num_tokens:
        return None
    if (
        full_graph
        and metadata.prefill is None
        and num_tokens != num_reqs * (1 + num_spec_tokens)
    ):
        return None
    return rows[:num_reqs]


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + MoE/dense decoder block for ML5 MTP."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if getattr(config, "index_topk", None) is None:
            raise ValueError(
                "MistralLarge5MTP requires mtp.dsa with index_topk configured"
            )
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        active_rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        attn_out = self.self_attn(normed_attn)
        if active_rows is not None:
            attn_out = attn_out[active_rows]
            residual = residual[active_rows]
        shortcut_in = residual if self.has_shortcut else None
        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)
class MistralLarge5MTPModel(nn.Module):
    """Inner model container for `MistralLarge5MTP` (shares target embeds/buffer)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        layer_offset: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_offset = layer_offset
        self.prefill_rows: torch.Tensor | None = None
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        self.slice_rows = (
            envs.VLLM_ML5_MTP_SLICE_ROWS == "1"
            and config.num_hidden_layers == 1
            and vllm_config.parallel_config.data_parallel_size == 1
        )
        hidden_size = config.hidden_size

        # Placeholder replaced by `load_eagle_model` with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        norm_strategy = getattr(config, "mtp_norm_strategy", "eagle")
        self.norm_e: RMSNorm | None = None
        self.norm_h: RMSNorm | None = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(f"Unsupported ML5 MTP norm_strategy={norm_strategy!r}")

        self.eagle_linear = MistralLarge5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )

        topk = getattr(config, "index_topk", None)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.empty(
            max_tokens,
            topk if topk is not None else 1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): MistralLarge5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def set_prefill_rows(self, rows: torch.Tensor) -> None:
        self.prefill_rows = rows

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.norm_e is not None:
            assert self.norm_h is not None
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)

        x = self.eagle_linear(inputs_embeds, hidden_states)
        active_rows = None
        if (
            self.slice_rows
            and self.prefill_rows is not None
            and not torch.compiler.is_compiling()
        ):
            ctx = get_forward_context()
            layer_name = self.layers[str(self.layer_offset)].self_attn.attn.layer_name
            metadata = ctx.attn_metadata
            md = metadata.get(layer_name) if isinstance(metadata, dict) else None
            if isinstance(md, SparseMQAMetadata):
                active_rows = _mtp_active_rows(
                    self.prefill_rows,
                    md,
                    x.shape[0],
                    self.num_spec_tokens,
                    ctx.cudagraph_runtime_mode == CUDAGraphMode.FULL,
                )
        residual: torch.Tensor | None = None
        for i in range(self.config.num_hidden_layers):
            layer = self.layers[str(self.layer_offset + i)]
            x, residual = layer(x, residual, active_rows)
        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        if active_rows is not None:
            out = x.new_empty((hidden_states.shape[0], x.shape[1]))
            # Padded slots gather the same row zero, so duplicate writes agree.
            return out.index_copy_(0, active_rows, x)
        return x


def _load_shortlist(path: str, vocab_size: int) -> torch.Tensor:
    if path.endswith(".json"):
        with open(path) as f:
            values = json.load(f)
        if not isinstance(values, list) or not all(
            type(i) is int and 0 <= i < vocab_size for i in values
        ):
            raise ValueError("Expected a list of in-range integer token IDs")
        ids = torch.tensor(values, dtype=torch.int64, device="cpu")
    elif path.endswith(".pt"):
        ids = torch.load(path, map_location="cpu", weights_only=True)
    else:
        raise ValueError("ML5 MTP shortlist must be a .json or .pt file")
    if (
        not isinstance(ids, torch.Tensor)
        or ids.dtype != torch.int64
        or ids.ndim != 1
        or not ids.numel()
        or ids.numel() % 256
        or ids[0] < 0
        or ids[-1] >= vocab_size
        or not torch.all(ids[1:] > ids[:-1])
    ):
        raise ValueError(
            "ML5 MTP shortlist requires strictly increasing in-range int64 IDs "
            "with nonzero length divisible by 256"
        )
    return ids


class MistralLarge5MTP(LocalArgmaxMixin, nn.Module, SupportsMultiModalEmbeddings):
    """vLLM-native sequential MTP drafter for ML5 Nano and Flash."""

    has_own_embed_tokens = False
    has_own_lm_head = False

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None, "ML5 MTP requires a speculative config"
        assert speculative_config.draft_model_config is not None, (
            "ML5 MTP requires a draft model config"
        )

        target_model_config = vllm_config.model_config
        target_quant_config = vllm_config.quant_config
        layer_offset = target_model_config.get_total_num_hidden_layers()

        draft_model_config = copy.copy(speculative_config.draft_model_config)
        draft_hf_config = draft_model_config.hf_config.get_text_config()
        draft_model_config.hf_config = draft_hf_config
        draft_model_config.hf_text_config = draft_hf_config
        # Draft prefill shares the target's SparseMQA metadata and indexer
        # prefill workspaces, so size them from the target's max_model_len.
        draft_model_config.max_model_len = target_model_config.max_model_len

        draft_quant_config = get_draft_quant_config(vllm_config)
        if draft_quant_config is not None:
            configure_quant_config(draft_quant_config, type(self))
            draft_load_config = (
                speculative_config.draft_load_config or vllm_config.load_config
            )
            exclude_ml5_draft_latent_projections_without_fp8_scales(
                draft_quant_config,
                draft_model_config,
                str(draft_load_config.load_format),
            )

        self.config = draft_hf_config
        self.quant_config = draft_quant_config
        self.layer_offset = layer_offset

        vllm_config.model_config = draft_model_config
        vllm_config.quant_config = draft_quant_config
        try:
            self.model = MistralLarge5MTPModel(
                vllm_config=vllm_config,
                config=draft_hf_config,
                layer_offset=layer_offset,
                prefix=maybe_prefix(prefix, "model"),
            )
        finally:
            vllm_config.model_config = target_model_config
            vllm_config.quant_config = target_quant_config

        head_method = None
        vocab_size = draft_hf_config.vocab_size
        shortlist = envs.VLLM_ML5_MTP_HEAD_SHORTLIST
        if shortlist or envs.VLLM_ML5_MTP_INT4_HEAD:
            parallel = vllm_config.parallel_config
            can_quantize = (
                parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
                and vllm_config.lora_config is None
            )
            target_int4 = envs.VLLM_ML5_ONLINE_INT4 and envs.VLLM_ML5_INT4_LM_HEAD
            if shortlist:
                if (
                    not can_quantize
                    or speculative_config.draft_sample_method == "probabilistic"
                ):
                    raise ValueError(
                        "ML5 MTP shortlist requires TP=PP=1, no LoRA and greedy drafts"
                    )
                ids = _load_shortlist(shortlist, vocab_size)
                vocab_size = ids.numel()
                indices = torch.arange(vocab_size, dtype=torch.int64)
                ids = ids.to(indices.device)
                self.register_buffer("shortlist_ids", ids, persistent=False)
                self.draft_id_to_target_id = nn.Parameter(
                    ids - indices, requires_grad=False
                )
                self.has_own_lm_head = True
            else:
                self.has_own_lm_head = can_quantize and not target_int4
            if self.has_own_lm_head:
                if speculative_config.draft_lm_head_quantization is not None:
                    raise ValueError(
                        "ML5 MTP INT4 head cannot be combined with "
                        "draft_lm_head_quantization"
                    )
                head_method = Int4PerGroup32AsymLMHeadMethod(
                    mse_clip=target_int4 and envs.VLLM_ML5_INT4_MSE_CLIP
                )
        # Eagle replaces the placeholder when the drafter shares the head.
        self.lm_head = ParallelLMHead(
            vocab_size,
            draft_hf_config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
            quant_method=head_method,
        )
        self.logits_processor = LogitsProcessor(
            vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )
        if shortlist:
            self.logits_processor.head_dtype = None
        # Pad smaller batches to this many rows so the lm_head runs as a GEMM, not
        # a slower 1-row GEMV (e.g. cuBLAS on sm_12x). 0 disables it.
        self.lm_head_pad_m = envs.VLLM_MTP_LM_HEAD_PAD_M

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
        handle_oov_mm_token: bool = False,
    ) -> torch.Tensor:
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def _pad_head_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        pad = self.lm_head_pad_m - hidden_states.shape[0]
        return F.pad(hidden_states, (0, 0, 0, pad)) if pad > 0 else hidden_states

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        top = super().get_top_tokens(self._pad_head_input(hidden_states))
        return top[: hidden_states.shape[0]]

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(
            self.lm_head, self._pad_head_input(hidden_states)
        )
        if logits is None:
            return None
        if hidden_states.shape[0] < self.lm_head_pad_m:
            logits = logits[: hidden_states.shape[0]]
        if not hasattr(self, "shortlist_ids"):
            return logits
        full = logits.new_full((logits.shape[0], self.config.vocab_size), -torch.inf)
        return full.index_copy_(1, self.shortlist_ids, logits)

    def is_checkpoint_tensor_used(self, name: str) -> bool:
        return name.startswith("mtp_") or (
            self.has_own_lm_head and name == "output.weight"
        )

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for i in range(self.config.num_hidden_layers):
            attn = f"model.layers.{self.layer_offset + i}.self_attn"
            stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
            stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
            stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
            stacked[f"{attn}.indexer.wk."] = (f"{attn}.indexer.wk_weights_proj.", 0)
            stacked[f"{attn}.indexer.weights_proj."] = (
                f"{attn}.indexer.wk_weights_proj.",
                1,
            )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        filtered = getattr(weights, "filtered", None)
        if callable(filtered):
            mtp_weights = filtered(self.is_checkpoint_tensor_used)
        else:
            mtp_weights = (
                (name, w) for name, w in weights if self.is_checkpoint_tensor_used(name)
            )
        latent_shortcut = bool(getattr(self.config, "latent_moe_shortcut", False))

        def map_name(raw_name: str) -> str | None:
            if raw_name == "output.weight":
                return "lm_head.weight"
            return map_ml5_mtp_weight_name(
                raw_name, self.layer_offset, latent_moe_shortcut=latent_shortcut
            )

        def validate_head_weight(
            prepared: Iterable[tuple[str, torch.Tensor]],
        ) -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in prepared:
                if name == "lm_head.weight":
                    if tensor.dtype != torch.bfloat16:
                        raise ValueError(
                            "ML5 MTP INT4 head requires BF16 output.weight"
                        )
                    if hasattr(self, "shortlist_ids"):
                        # INT4 zero points pack eight rows per word.
                        tensor = tensor.index_select(
                            0, self.shortlist_ids.to(tensor.device)
                        )
                yield name, tensor

        if path := envs.VLLM_ML5_MTP_DISTILL_CKPT:
            mtp_weights = _overlay_mtp_weights(mtp_weights, path)
        prepared = prepare_ml5_weights(
            self, self.packed_modules_mapping, mtp_weights, map_name
        )
        if self.has_own_lm_head:
            prepared = validate_head_weight(prepared)
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(prepared, mapper=self._packed_weights_mapper())
        if not self.has_own_lm_head:
            loaded.add("lm_head.weight")
        elif (
            "lm_head.weight" not in loaded
            and getattr(self.lm_head.quant_method, "kernel", None) is None
        ):
            raise ValueError("ML5 MTP INT4 head requires checkpoint output.weight")
        if hasattr(self, "shortlist_ids"):
            loaded.add("draft_id_to_target_id")
        loaded.add("model.embed_tokens.weight")
        return loaded
