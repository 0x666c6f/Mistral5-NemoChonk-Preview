# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Train Nano's one-layer MTP from --model DIR and --data DIR, without vLLM."""

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.checkpoint import checkpoint

LAYER = "mtp_layers.0."


def load_weights(model, device):
    tensors = {}
    for shard in model.glob("consolidated*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as f:
            names = f.keys()
            for name in names:
                if name in ("tok_embeddings.weight", "output.weight") or (
                    name.startswith("mtp_") and ".indexer." not in name
                ):
                    tensors[name] = f.get_tensor(name).to(device)
    return tensors


@torch.no_grad()
def int4_weight(weight):
    """Simulate the collector's MSE-clipped asymmetric INT4 groups in BF16."""
    result = torch.empty_like(weight)
    for src, dst in zip(weight.split(4096), result.split(4096)):
        groups = src.float().view(-1, 32)
        lo = groups.amin(-1, keepdim=True).clamp(max=0)
        hi = groups.amax(-1, keepdim=True).clamp(min=0)
        best = torch.full_like(lo, torch.inf)
        chosen = torch.zeros_like(groups)
        for shrink in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76):
            scale = ((hi - lo) * shrink / 15).clamp(min=torch.finfo(src.dtype).tiny)
            scale = scale.to(src.dtype).float()
            zero = (-lo * shrink / scale).round().clamp(0, 15)
            codes = ((groups / scale).round() + zero).clamp(0, 15)
            candidate = (codes - zero) * scale
            error = (candidate - groups).square().sum(-1, keepdim=True)
            chosen = torch.where(error < best, candidate, chosen)
            best = torch.minimum(best, error)
        dst.copy_(chosen.view_as(dst))
    return result


def fake_fp8(x, scale=None, group_size=32):
    """Use checkpoint scales for attention weights and dynamic scales otherwise."""
    with torch.no_grad():
        groups = x.float().view(-1, group_size)
        if scale is None:
            amax = groups.abs().amax(-1, keepdim=True)
            scale = torch.exp2(torch.log2(amax / 448).ceil().clamp(-126, 127))
        else:
            scale = scale.view(-1, 1)
        codes = (groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        result = (codes.float() * scale).view_as(x).to(x.dtype)
    return result + (x - x.detach())


def unpack(weight, scale):
    values = weight.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float)
    lut = torch.cat((values, -values))
    codes = torch.stack((weight & 15, weight >> 4), -1)
    blocks = lut[codes.int()].view(*scale.shape, 32)
    return (
        (blocks * torch.exp2(scale.float() - 127).unsqueeze(-1)).flatten(1).bfloat16()
    )


class MistralLarge5MTPTrainable(nn.Module):
    def __init__(self, model, device):
        super().__init__()
        cfg = json.loads((model / "params.json").read_text())
        self.moe = cfg["moe"]
        self.eps = cfg["norm_eps"]
        self.limit = cfg["squared_relu_tanh_clamp_scale"]
        self.max_len = cfg["mtp"]["dsa"]["topk"]
        if cfg["mtp"]["n_layers"] != 1 or cfg["n_kv_heads"] != 1:
            raise ValueError("Expected Nano single-layer MQA")
        self.w = load_weights(model, device)
        self.w["output.weight"] = int4_weight(self.w["output.weight"])
        self.trainable = {}
        for name, tensor in self.w.items():
            if name.startswith("mtp_") and not any(
                s in name for s in (".experts.", ".qscale_weight", ".router_biases")
            ):
                self.trainable[name] = nn.Parameter(tensor.float())
        self.params = nn.ParameterList(self.trainable.values())

    def export(self, path):
        save_file(
            {
                k: p.detach().to(self.w[k].dtype).cpu()
                for k, p in self.trainable.items()
            },
            path,
        )

    def norm(self, x, name):
        return F.rms_norm(
            x.float(), (x.size(-1),), self.trainable[name + ".weight"], self.eps
        ).to(x.dtype)

    def linear(self, x, name):
        weight = self.trainable[name + ".weight"].to(x.dtype)
        if name == "mtp_linear" or name.startswith(LAYER + "shared_experts."):
            # Straight-through gradient to the full-precision overlay parameters.
            weight = int4_weight(weight) + (weight - weight.detach())
        elif name.startswith((LAYER + "attention.", LAYER + "routed_expert_")):
            x = fake_fp8(x)
            weight = fake_fp8(weight, self.w.get(name + ".qscale_weight"))
        return F.linear(x, weight)

    def attention(self, x):
        # Every causal key is selected up to index_topk (Nano uses no RoPE).
        if len(x) > self.max_len:
            raise ValueError("Sequence exceeds MTP index_topk")
        prefix = LAYER + "attention."
        q, k, v = [self.linear(x, prefix + n) for n in ("wq", "wk", "wv")]
        q = q.view(len(x), -1, k.size(-1)).transpose(0, 1)
        # Draft prefill shares the target's FP8 KV cache.
        k, v = fake_fp8(k, group_size=128), fake_fp8(v, group_size=128)
        out = F.scaled_dot_product_attention(q, k[None], v[None], is_causal=True)
        return self.linear(out.transpose(0, 1).flatten(1), prefix + "wo")

    def activate(self, x):
        return (
            (self.limit * (x.float() / self.limit).tanh()).relu().square().to(x.dtype)
        )

    def expert_weight(self, idx, name):
        # Cache only selected experts, never expand weights per routed token.
        key = f"{LAYER}experts.{idx}.{name}.weight"
        if self.w[key].dtype == torch.uint8:
            self.w[key] = unpack(self.w[key], self.w.pop(key + "_scale"))
        return self.w[key]

    def routed(self, x):
        logits = self.linear(x.float(), LAYER + "gate")
        scores = logits.sigmoid()
        keys = logits if self.moe["router_bias_space"] == "logit" else scores
        k = self.moe["num_experts_per_tok"]
        ids = (keys + self.w[LAYER + "router_biases"]).topk(k).indices
        weights = (
            F.normalize(scores.gather(1, ids), p=1, dim=1) * self.moe["routed_scale"]
        )
        latent = self.linear(x, LAYER + "routed_expert_down_proj")
        order = ids.flatten().argsort()
        counts = ids.flatten().bincount(minlength=logits.size(1)).tolist()
        groups = latent[order // k].split(counts)
        outputs = []
        for i, group in enumerate(groups):
            if len(group):
                h = F.linear(group, self.expert_weight(i, "w1"))
                outputs.append(F.linear(self.activate(h), self.expert_weight(i, "w2")))
        out = torch.cat(outputs)[order.argsort()].view(len(x), k, -1)
        mixed = (out * weights.unsqueeze(-1)).sum(1).to(x.dtype)
        return self.linear(
            self.norm(mixed, LAYER + "routed_expert_norm"),
            LAYER + "routed_expert_up_proj",
        )

    def forward(self, data):
        e = F.embedding(data["input_ids"][1:], self.w["tok_embeddings.weight"])
        h = data["h_target"][:-1]
        x = self.linear(
            torch.cat((self.norm(e, "mtp_norm_e"), self.norm(h, "mtp_norm_h")), dim=-1),
            "mtp_linear",
        )
        residual = x + self.attention(self.norm(x, LAYER + "attention_norm"))
        shared = self.linear(
            self.norm(residual, LAYER + "ffn_norm"), LAYER + "shared_experts.w1"
        )
        shared = self.linear(self.activate(shared), LAYER + "shared_experts.w2")
        # Eager fused add + RMSNorm updates the aliased shortcut in place.
        routed = self.routed(self.norm(residual, LAYER + "shortcut_moe_pre_norm"))
        return self.norm(residual + (shared + routed), "mtp_norm")

    def loss(self, h, ids, teacher):
        logits = F.linear(h, self.w["output.weight"]).float()
        logp = logits.log_softmax(-1)
        sparse = logp.gather(1, ids.long())
        kl = F.kl_div(sparse, teacher.float().softmax(-1), reduction="sum")
        return 0.7 * kl - 0.3 * sparse[:, 0].sum()


@torch.no_grad()
def sanity(model, paths, shortlist, device):
    weight = model.w["output.weight"]
    if shortlist is not None:
        weight = weight.index_select(0, shortlist)
    for path in paths:
        data = load_file(path, device=device)
        reference = data.get("served_draft_ids")
        if reference is None or reference.shape != (len(data["input_ids"]) - 1,):
            raise ValueError(f"{path}: replay with the updated collector for sanity")
        if shortlist is not None and not torch.isin(reference.long(), shortlist).all():
            raise ValueError(f"{path}: draft reference disagrees with the shortlist")
        greedy = torch.cat(
            [F.linear(chunk, weight).argmax(-1) for chunk in model(data).split(128)]
        )
        if shortlist is not None:
            greedy = shortlist[greedy]
        matches = (greedy == reference).sum().item()
        agreement = matches / len(greedy)
        print(
            f"Step 0 vLLM draft agreement {agreement:.2%} "
            f"({matches}/{len(greedy)}) {path}",
            flush=True,
        )
        # BF16 matmuls on dequantized weights approximate packed inference kernels.
        if agreement <= 0.95:
            raise ValueError("Step 0 draft agreement must exceed 95%")


@torch.no_grad()
def validate(model, files, shortlist, device):
    agree = agree_s = n = 0
    loss_sum = 0.0
    for f in files:
        data = load_file(f, device=device)
        h = model(data)
        for hc, ids, teacher in zip(
            h.split(128),
            data["teacher_ids"][1:].split(128),
            data["teacher_logits"][1:].split(128),
        ):
            logits = F.linear(hc, model.w["output.weight"]).float()
            tgt = ids[:, 0]
            agree += (logits.argmax(-1) == tgt).sum().item()
            if shortlist is not None:
                pred = shortlist[logits[:, shortlist].argmax(-1)]
                agree_s += (pred == tgt).sum().item()
            n += len(tgt)
            loss_sum += model.loss(hc, ids, teacher).item()
    res = {
        "val_loss_per_token": loss_sum / max(n, 1),
        "val_top1_vs_teacher_top1": agree / max(n, 1),
        "tokens": n,
    }
    if shortlist is not None:
        res["val_top1_shortlist_vs_teacher_top1"] = agree_s / max(n, 1)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("/tmp/mtp_distill_data"))
    parser.add_argument(
        "--output", type=Path, default=Path("mtp_distilled.safetensors")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--val", type=Path, default=None)
    parser.add_argument("--shortlist", type=Path, default=None)
    parser.add_argument(
        "--sanity-data", type=Path, nargs="+", help="Fresh vLLM draft captures"
    )
    args = parser.parse_args()
    files = sorted(args.data.glob("*.safetensors"))
    if not files or min(args.epochs, args.batch_size) < 1:
        parser.error("Need captured sequences and positive epochs and batch size")
    model = MistralLarge5MTPTrainable(args.model, args.device)
    shortlist = (
        torch.tensor(json.loads(args.shortlist.read_text()), device=args.device)
        if args.shortlist
        else None
    )
    sanity(model, args.sanity_data or files[:1], shortlist, args.device)
    val_files = sorted(args.val.glob("*.safetensors")) if args.val else []
    history = []
    if val_files:
        r = validate(model, val_files, shortlist, args.device)
        r["epoch"] = 0
        history.append(r)
        print("VAL", json.dumps(r), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = math.ceil(len(files) / args.batch_size) * args.epochs
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    rng = random.Random(42)
    for ep in range(1, args.epochs + 1):
        rng.shuffle(files)
        for start in range(0, len(files), args.batch_size):
            batch = [
                load_file(f, device=args.device)
                for f in files[start : start + args.batch_size]
            ]
            tokens = sum(len(d["input_ids"]) - 1 for d in batch)
            optimizer.zero_grad(set_to_none=True)
            total = 0
            for data in batch:
                h = model(data)
                # Teacher row P+1 predicts P+2. Normalize CE over the vocabulary.
                loss = (
                    sum(
                        checkpoint(model.loss, *chunk, use_reentrant=False)
                        for chunk in zip(
                            h.split(128),
                            data["teacher_ids"][1:].split(128),
                            data["teacher_logits"][1:].split(128),
                        )
                    )
                    / tokens
                )
                loss.backward()
                total += loss.detach()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            print(
                f"Step {schedule.last_epoch}/{steps} loss {total.item():.5f}",
                flush=True,
            )
        model.export(args.output.with_suffix(f".ep{ep}.safetensors"))
        if val_files:
            r = validate(model, val_files, shortlist, args.device)
            r["epoch"] = ep
            history.append(r)
            print("VAL", json.dumps(r), flush=True)
    model.export(args.output)
    if history:
        Path(str(args.output) + ".history.json").write_text(
            json.dumps(history, indent=1)
        )


if __name__ == "__main__":
    main()
