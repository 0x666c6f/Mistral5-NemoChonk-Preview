# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import json

import torch

from vllm import envs
from vllm.model_executor.layers.quantization.utils.humming import (
    apply_humming_linear,
    convert_linear_layer_to_humming_standard,
    get_humming_linear_compute_config,
    humming_executed_input_quant_key,
    prepare_humming_linear_layer_config,
    quant_key_to_input_schema,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.humming import create_humming_locks
from vllm.utils.import_utils import has_humming

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

# Shallower pipelines for the SM121 tiles that spill registers, by block_m.
_SM121_SPILL_FIXES = {
    64: {"producer_stage_unroll": 1, "consumer_stage_unroll": 1},
    192: {"num_stages": 2, "producer_stage_unroll": 1, "consumer_stage_unroll": 1},
}


def _sm121_tuning_config(layer_config, compute_config: str, device) -> str:
    """Humming's default tuning intervals with `_SM121_SPILL_FIXES` applied."""
    from vllm.utils.humming import get_heuristics_config

    intervals = copy.deepcopy(
        get_heuristics_config(layer_config, **json.loads(compute_config), device=device)
    )
    for _, _, config in intervals:
        config.update(_SM121_SPILL_FIXES.get(config["block_shape"][0], {}))
    return json.dumps(intervals)


class HummingMxfp8LinearKernel(Mxfp8LinearKernel):
    """Humming GEMM Kernel for MXFP8."""

    weight_quant_config = {
        "quant_method": "humming",
        "dtype": "float8e4m3",
        "scale_dtype": "float8e8m0",
        "group_size": 32,
        "weight_scale_type": "group",
    }

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "Humming only supported on CUDA"

        if not has_humming():
            return False, "Humming is not installed"

        if not current_platform.has_device_capability(75):
            return False, "Humming only supported on SM75+"

        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        # Always converts for MXFP8 activations, whatever the layer requests.
        return humming_executed_input_quant_key(cls.weight_quant_config, kMxfp8Dynamic)

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight_scale.data = layer.weight_scale.data.view(torch.float8_e8m0fnu)
        name_map = {"weight": "weight", "weight_scale": "weight_scale"}

        convert_linear_layer_to_humming_standard(layer=layer, name_map=name_map)
        input_schema = quant_key_to_input_schema(kMxfp8Dynamic)
        self.layer_config = prepare_humming_linear_layer_config(
            layer, self.weight_quant_config, input_schema=input_schema
        )
        self.compute_config = get_humming_linear_compute_config()
        self.locks = create_humming_locks(layer.weight.device)
        self.tuning_config = None
        fix_tiles = envs.VLLM_ML5_HUMMING_MXFP8_TILE_FIX
        if fix_tiles and current_platform.is_device_capability(121):
            self.tuning_config = _sm121_tuning_config(
                self.layer_config, self.compute_config, layer.weight.device
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return apply_humming_linear(
            layer,
            x,
            skip_bias_add=bias is None,
            layer_config=self.layer_config,
            compute_config=self.compute_config,
            locks=self.locks,
            tuning_config=self.tuning_config,
        )
