# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline Spark P3 capture. Run with the Spark kernel environment and --smoke.

For larger runs supply --prompts, --gsm8k-test and --nc-opt-bench as UTF-8
files of one prompt per line (JSON strings also accepted for multiline text).
Use the complete evaluation prompt lists, including any held-out variants.
"""

import argparse
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file


def smoke_prompts():
    for topic in (
        "a tidal clock",
        "an alpine tram",
        "a seed vault",
        "a solar kiln",
        "a ferry terminal",
        "a lunar greenhouse",
        "a coral nursery",
        "a wind tunnel",
    ):
        for task in (
            "Derive a break-even formula with a numerical example for",
            "Write Python to simulate sensor outages and test it for",
            "Design a Rust event enum and parser with examples for",
            "Rédige en français une courte visite guidée du site suivant —",
            "Write a dialogue explaining the engineering behind",
            "Return JSON with four detailed maintenance tickets for",
            "Reason through three conflicting observations about",
            "Propose a controlled experiment to improve efficiency at",
        ):
            yield f"{task} {topic}."


def read_prompts(path):
    for line in path.read_text().splitlines():
        if line := line.strip():
            yield json.loads(line) if line.startswith('"') else line


def prompts(args):
    if args.smoke:
        return list(smoke_prompts())
    if not (args.prompts and args.gsm8k_test and args.nc_opt_bench):
        raise ValueError("Provide training and both evaluation lists or use --smoke")

    def normalize(text):
        return " ".join(text.casefold().split())

    excluded = {
        normalize(p)
        for f in (args.gsm8k_test, args.nc_opt_bench)
        for p in read_prompts(f)
    }
    train = list(dict.fromkeys(read_prompts(args.prompts)))
    if any(normalize(p) in excluded for p in train):
        raise ValueError("Evaluation prompt in training set")
    return train


@torch.inference_mode()
def capture(llm, ids):
    from vllm import SamplingParams
    from vllm.models.mistral.mistral_large5.nvidia.model import MistralLarge5Model
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    def get_models(worker):
        return worker.get_model(), worker.model_runner.speculator

    ((target, speculator),) = llm.collective_rpc(get_models)
    draft = speculator.model
    states = {}

    def record(cls):
        forward = cls.forward

        def wrapped(*args, **kwargs):
            output = forward(*args, **kwargs)
            if cls not in states and len(output) >= len(ids):
                states[cls] = output[: len(ids)].clone()
            return output

        return patch.object(cls, "forward", wrapped)

    # Materialize all prefill rows for offline scoring. Serving only needs the
    # final row, and leaves the other MTP outputs unwritten when slicing rows.
    with (
        record(MistralLarge5Model),
        record(type(draft.model)),
        patch.object(draft.model, "slice_rows", False),
    ):
        llm.generate(
            [{"prompt_token_ids": ids}],
            SamplingParams(temperature=0, max_tokens=2),
            use_tqdm=False,
        )
    h = states[MistralLarge5Model].bfloat16()
    # Row P conditions on the input token at P+1. The final row conditions
    # on a newly sampled token, which is outside the saved input sequence.
    h_draft = states[type(draft.model)][:-1]
    values, indices = [], []
    for chunk in h.split(128):
        v, i = target.compute_logits(chunk).topk(32)
        values.append(v.bfloat16())
        indices.append(i.int())
    greedy = []
    for chunk in h_draft.split(128):
        if speculator.use_local_argmax_reduction:
            ids_chunk = speculator.get_draft_top_tokens(chunk, 0)
        else:
            ids_chunk = greedy_argmax(speculator.compute_draft_logits(chunk, 0))
        greedy.append(ids_chunk.int())
    return dict(
        input_ids=torch.tensor(ids, dtype=torch.int32),
        h_target=h.cpu(),
        teacher_logits=torch.cat(values).cpu(),
        teacher_ids=torch.cat(indices).cpu(),
        served_draft_ids=torch.cat(greedy).cpu(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/tmp/mtp_distill_data"))
    parser.add_argument("--smoke", action="store_true")
    for flag in ("--prompts", "--gsm8k-test", "--nc-opt-bench"):
        parser.add_argument(flag, type=Path)
    parser.add_argument("--max-tokens", type=int, default=224)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--replay", type=Path, nargs="+", help="Replay saved token IDs")
    args = parser.parse_args()
    if args.batch < 1 or args.limit < 0:
        parser.error("--batch must be positive and --limit must be nonnegative")
    texts = [] if args.replay else prompts(args)
    args.out.mkdir(parents=True, exist_ok=True)
    if list(args.out.glob("*.safetensors")):
        raise ValueError("Use an empty output directory")
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_ML5_ONLINE_INT4="1",
        VLLM_ML5_INT4_LM_HEAD="1",
        VLLM_ML5_INT4_GROUP_SIZE="32",
        VLLM_ML5_INT4_MSE_CLIP="1",
        VLLM_ML5_KEEP_ATTN="1",
        VLLM_ML5_KEEP_LATENT="1",
        VLLM_ML5_MTP_DISTILL_CKPT="",
    )
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=str(args.model),
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        max_model_len=4096,
        max_num_seqs=8,
        max_num_batched_tokens=4096,
        kv_cache_memory_bytes=4 * 1024**3,
        mm_encoder_attn_backend="TORCH_SDPA",
        enforce_eager=True,
        enable_prefix_caching=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    )
    if args.replay:
        for i, path in enumerate(args.replay):
            ids = load_file(path)["input_ids"].tolist()
            if not 4 <= len(ids) <= 2048:
                raise ValueError(f"{path}: replay requires 4 to 2048 tokens")
            save_file(capture(llm, ids), args.out / f"{i:06}.safetensors")
            print(f"Replayed {path} ({len(ids)} tokens)", flush=True)
        return
    if args.limit:
        texts = texts[: args.limit]
    total = 0
    skipped = 0
    t0 = time.time()
    for b0 in range(0, len(texts), args.batch):
        outputs = llm.chat(
            [[{"role": "user", "content": p}] for p in texts[b0 : b0 + args.batch]],
            SamplingParams(temperature=0, max_tokens=args.max_tokens),
            use_tqdm=False,
        )
        for j, out in enumerate(outputs):
            i = b0 + j
            ids = list(out.prompt_token_ids) + list(out.outputs[0].token_ids)
            if not 4 <= len(ids) <= 2048:
                skipped += 1
                continue
            save_file(capture(llm, ids), args.out / f"{i:06}.safetensors")
            total += len(ids)
        print(
            f"progress {min(b0 + args.batch, len(texts))}/{len(texts)} "
            f"tokens={total} skipped={skipped} elapsed={time.time() - t0:.0f}s",
            flush=True,
        )
    print(f"Captured {total} tokens from {len(texts) - skipped} sequences")


if __name__ == "__main__":
    main()
