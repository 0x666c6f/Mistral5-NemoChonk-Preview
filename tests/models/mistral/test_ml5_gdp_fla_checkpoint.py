# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ML5's FLA GDP prefill checkpoints (`VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT`)."""

import pytest
import torch

import vllm.envs as envs
from vllm.config import CacheConfig, VllmConfig
from vllm.models.mistral.mistral_large5.nvidia.gdp import (
    _expand_householder_updates,
    gated_delta_net_prefill,
    gdp_prefill_checkpoint_alignment,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE


@pytest.mark.parametrize("flag", [None, "0", "1"])
@pytest.mark.parametrize("prefills_in_cudnn", [False, True])
@pytest.mark.parametrize("prefix_caching", [False, True])
def test_alignment_needs_prefix_caching_and_a_checkpointing_prefill(
    monkeypatch: pytest.MonkeyPatch,
    flag: str | None,
    prefills_in_cudnn: bool,
    prefix_caching: bool,
):
    """Off by default; the flag makes the FLA prefill report cuDNN's alignment."""
    if flag is None:
        monkeypatch.delenv("VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT", raising=False)
    else:
        monkeypatch.setenv("VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT", flag)
    assert envs.VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT is (flag == "1")
    config = VllmConfig(cache_config=CacheConfig(enable_prefix_caching=prefix_caching))
    emits = prefix_caching and (prefills_in_cudnn or flag == "1")
    assert gdp_prefill_checkpoint_alignment(config, prefills_in_cudnn) == (
        FLA_CHUNK_SIZE if emits else None
    )


def _inputs(num_tokens: int, num_householder: int, device: str = "cpu"):
    torch.manual_seed(num_tokens * num_householder)
    heads, dim = 2, 64
    q = torch.randn(num_tokens, heads, dim, device=device, dtype=torch.bfloat16)
    k = torch.nn.functional.normalize(
        torch.randn(num_tokens, heads, num_householder, dim, device=device), dim=-1
    ).bfloat16()
    v = torch.randn_like(k)
    g = -0.1 * torch.rand(num_tokens, heads, device=device)
    beta = torch.rand(num_tokens, heads, num_householder, device=device).bfloat16()
    return q, k, v, g, beta


@pytest.mark.parametrize("num_householder", [1, 2, 3, 4])
def test_token_offsets_map_to_expanded_chunk_boundaries(num_householder: int):
    """Token offset `o` is expanded step `o * num_householder`: the first steps
    are exactly the first `o` tokens' updates, and every offset on the 64-token
    alignment is a chunk boundary inside the sequence, which FLA stores."""
    num_tokens = 3 * FLA_CHUNK_SIZE + 5
    inputs = _inputs(num_tokens, num_householder)
    expanded = _expand_householder_updates(*inputs)
    for offset in range(FLA_CHUNK_SIZE, num_tokens, FLA_CHUNK_SIZE):
        steps = offset * num_householder
        assert steps % FLA_CHUNK_SIZE == 0
        assert steps < num_tokens * num_householder
        prefix = _expand_householder_updates(*(x[:offset] for x in inputs))
        for full, part in zip(expanded, prefix, strict=True):
            assert torch.equal(full[:, :steps], part)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fla_checkpoints_match_prefix_final_states():
    """A checkpoint at `o` is the final state of a run over the first `o` tokens,
    and storing it leaves the outputs and final states unchanged. Rows without
    a checkpoint, and zero-length padding rows, are left untouched."""
    num_householder = 3
    lengths = [200, 1, 70, 0]
    offsets = [128, 0, 64, 0]
    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    q, k, v, g, beta = _inputs(int(starts[-1]), num_householder, "cuda")
    initial = torch.randn(len(lengths), 2, 64, 64, device="cuda")
    cu, cu_cpu = starts.cuda(), starts

    def run(x, cu, cu_cpu, initial, **checkpoint):
        return gated_delta_net_prefill(
            *x, initial.clone(), cu, cu_seqlens_cpu=cu_cpu, **checkpoint
        )

    ref_out, ref_state = run((q, k, v, g, beta), cu, cu_cpu, initial)
    checkpoints = torch.full_like(initial, float("nan"))
    out, state = run(
        (q, k, v, g, beta),
        cu,
        cu_cpu,
        initial,
        checkpoint_state=checkpoints,
        checkpoint_offsets=torch.tensor(offsets, device="cuda", dtype=torch.int32),
    )
    assert torch.equal(out, ref_out) and torch.equal(state, ref_state)
    for row, offset in enumerate(offsets):
        if not offset:
            assert checkpoints[row].isnan().all()
            continue
        tokens = slice(int(starts[row]), int(starts[row]) + offset)
        prefix_cu = torch.tensor([0, offset], dtype=torch.int32)
        _, prefix_state = run(
            tuple(x[tokens] for x in (q, k, v, g, beta)),
            prefix_cu.cuda(),
            prefix_cu,
            initial[row : row + 1],
        )
        assert torch.equal(checkpoints[row], prefix_state[0])
