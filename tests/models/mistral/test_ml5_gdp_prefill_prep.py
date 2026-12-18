# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ML5's fused GDP prefill q/k pack against the expansion and L2 norm it replaces.

On CPU, run with `TRITON_INTERPRET=1`: the interpreter rounds its float32 to
bfloat16 casts toward zero, so outputs there may differ by one bfloat16 ulp."""

import os
import py_compile

import pytest
import torch

import vllm.models.mistral.mistral_large5.nvidia.gdp_prefill_prep as prep
from vllm.models.mistral.mistral_large5.nvidia.gdp import _expand_householder_updates
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

H, R, D = prep.HEADS, prep.UPDATES, prep.KEY_DIM
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
ON_SM121 = (
    not INTERPRET
    and torch.cuda.is_available()
    and current_platform.is_device_capability(121)
)
DEVICE = "cuda" if ON_SM121 else "cpu"
requires_kernel = pytest.mark.skipif(
    not (ON_SM121 or INTERPRET), reason="needs SM121 or TRITON_INTERPRET=1"
)


def _qk(num_tokens: int, layout: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded q [tokens, H, D] and k [tokens, H, R, D] with zero and tiny rows."""
    torch.manual_seed(num_tokens)
    opts = dict(device=DEVICE, dtype=torch.bfloat16)
    if layout == "split":
        # Views of the conv output, as `MistralGDPAttention._split_qkv` takes.
        mixed = torch.randn(num_tokens, (1 + 2 * R) * H * D + 64, **opts)
        q = mixed[:, : H * D].view(num_tokens, H, D)
        k = mixed[:, H * D : (1 + R) * H * D].view(num_tokens, H, R, D)
    else:
        q = torch.randn(H, num_tokens, D, **opts).transpose(0, 1)
        k = torch.randn(num_tokens, R, H, D, **opts).transpose(1, 2)
    q[:, 1] = 0
    k[:, 2, 1] = 0
    # Squared norms near eps.
    q[:, 3] *= 1e-4
    k[:, 4, 0] *= 1e-4
    return q, k


def _reference(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """`gated_delta_net_prefill`'s unfused q and k."""
    num_tokens = q.shape[0]
    v = q.new_zeros(num_tokens, H, R, 64)
    g = torch.zeros(num_tokens, H, device=q.device)
    beta = q.new_zeros(num_tokens, H, R)
    expanded = _expand_householder_updates(q, k, v, g, beta)[:2]
    if ON_SM121:
        from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

        return tuple(l2norm_fwd(x) for x in expanded)
    # `l2norm_fwd_kernel2`'s math: FP32 sum of squares, rsqrt, one cast.
    return tuple(
        (x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)).bfloat16()
        for x in (x.float() for x in expanded)
    )


def _assert_matches(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.is_contiguous()
    if INTERPRET:
        # Zeros stay exact (atol=0); others are within one bfloat16 ulp.
        torch.testing.assert_close(actual, expected, rtol=2**-7, atol=0)
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_kernel
@pytest.mark.parametrize("num_tokens", [1, 21, 511, 512, 522])
@pytest.mark.parametrize("layout", ["split", "transposed"])
@pytest.mark.parametrize("compact_q", [False, True])
def test_pack_matches_expansion_and_l2norm(
    num_tokens: int, layout: str, compact_q: bool
):
    q, k = _qk(num_tokens, layout)
    expected_q, expected_k = _reference(q, k)
    packed_q, packed_k = prep._pack_qk(q, k, compact_q=compact_q)
    if compact_q:
        expected_q = expected_q[:, R - 1 :: R]
    else:
        # Only the last update of each token reads the state with q.
        assert not packed_q.view(num_tokens, R, H, D)[:, :-1].any()
    _assert_matches(packed_q, expected_q)
    _assert_matches(packed_k, expected_k)


@pytest.fixture
def enabled(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setenv("VLLM_ML5_GDP_PREFILL_PACK_QK", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(prep, "USE_DEFAULT_FLA_NORM", 0)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap: cap == 121
    )
    return monkeypatch


@requires_kernel
def test_dispatch_packs_supported_prefills(enabled: pytest.MonkeyPatch):
    q, k = _qk(prep.MIN_TOKENS, "split")
    packed = prep.pack_prefill_qk(q, k)
    assert packed is not None
    for actual, expected in zip(packed, _reference(q, k)):
        _assert_matches(actual, expected)


@pytest.mark.parametrize(
    "case",
    [
        "flag_off",
        "batch_invariant",
        "default_fla_norm",
        "not_sm121",
        "short",
        "heads",
        "updates",
        "key_dim",
        "fp16",
        "q_stride",
        "k_stride",
    ],
)
def test_dispatch_falls_back(enabled: pytest.MonkeyPatch, case: str):
    num_tokens = prep.MIN_TOKENS - (case == "short")
    q = torch.zeros(num_tokens, H, D, dtype=torch.bfloat16)
    k = torch.zeros(num_tokens, H, R, D, dtype=torch.bfloat16)
    if case == "flag_off":
        enabled.setenv("VLLM_ML5_GDP_PREFILL_PACK_QK", "0")
    elif case == "batch_invariant":
        enabled.setenv("VLLM_BATCH_INVARIANT", "1")
    elif case == "default_fla_norm":
        enabled.setattr(prep, "USE_DEFAULT_FLA_NORM", 1)
    elif case == "not_sm121":
        enabled.setattr(current_platform, "is_device_capability", lambda cap: False)
    elif case == "heads":
        q, k = q[:, :16], k[:, :16]
    elif case == "updates":
        k = k[:, :, :2]
    elif case == "key_dim":
        q, k = q[..., :64], k[..., :64]
    elif case == "fp16":
        q, k = q.half(), k.half()
    elif case == "q_stride":
        q = torch.zeros(num_tokens, H, 2 * D, dtype=torch.bfloat16)[..., ::2]
    elif case == "k_stride":
        k = torch.zeros(num_tokens, H, R, 2 * D, dtype=torch.bfloat16)[..., ::2]
    assert prep.pack_prefill_qk(q, k) is None


def test_expansion_takes_packed_qk():
    """Packed q and k replace theirs; v, g and beta expand as without."""
    num_tokens = 5
    q, k = torch.randn(num_tokens, H, D), torch.randn(num_tokens, H, R, D)
    v, g = torch.randn(num_tokens, H, R, 64), torch.randn(num_tokens, H)
    beta = torch.rand(num_tokens, H, R)
    packed_qk = (torch.empty(1, R * num_tokens, H, D), torch.empty(1, 0))
    unpacked = _expand_householder_updates(q, k, v, g, beta)
    packed = _expand_householder_updates(q, k, v, g, beta, packed_qk)
    assert packed[0] is packed_qk[0] and packed[1] is packed_qk[1]
    for actual, expected in zip(packed[2:], unpacked[2:]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("updates", [2, 3, 5])
@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
def test_compact_query_rows_match_expanded_chunk_layout(
    updates: int, offset_dtype: torch.dtype
):
    # Include empty sequences and spans on both sides of 64-step boundaries.
    lengths = [0, 1, 21, 22, 0, 42, 43, 64, 65, 127, 0]
    cu_seqlens = torch.tensor([0, *lengths], dtype=offset_dtype, device="cpu").cumsum(
        0, dtype=offset_dtype
    )
    cu_steps = cu_seqlens * updates
    chunk_size = FLA_CHUNK_SIZE
    query_rows = (chunk_size + updates - 1) // updates
    query_tile = max(16, 1 << (query_rows - 1).bit_length())
    written = []
    for seq, chunk in prepare_chunk_indices(cu_steps, chunk_size).tolist():
        bos, eos = cu_steps[seq : seq + 2].tolist()
        start = bos + chunk * chunk_size
        end = min(start + chunk_size, eos)
        # Reference: retain the final step of each token from the dense tile.
        expected = [
            (step // updates, step - start)
            for step in range(start, end)
            if step % updates == updates - 1
        ]
        first_query = start // updates
        actual = []
        for token in range(first_query, first_query + query_tile):
            step = (token + 1) * updates - 1
            if step < end:
                actual.append((token, step - start))
                written.append(token)
        assert actual == expected

    assert written == list(range(sum(lengths)))


def test_sources_compile():
    root = os.path.dirname(prep.__file__)
    for name in ("gdp.py", "gdp_prefill_prep.py"):
        py_compile.compile(os.path.join(root, name), doraise=True)
