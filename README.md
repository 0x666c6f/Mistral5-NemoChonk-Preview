# Mistral 5 NemoChonk-Nano on NVIDIA DGX Spark (GB10, sm_121) — optimized vLLM

This fork of [mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) makes **Mistral 5 Nano (NemoChonk-Nano, 95B-A7B)** run fast on a **single NVIDIA DGX Spark** (GB10 Grace Blackwell, compute capability `sm_121`, 128 GB unified memory, 273 GB/s). It starts from the **official Mistral MXFP4 checkpoint** — no repacked or requantized weights — and adds opt-in GB10 kernel fixes, online quantization profiles and latency fixes on top of the reference vLLM engine.

The upstream engine targets Hopper (`sm_90`) and datacenter Blackwell (`sm_100`/`sm_103`). GB10 is `sm_121`: it has no `tcgen05`, so the datacenter Blackwell MoE kernels cannot run. Like the community recipes below, this fork routes GB10 through the Hopper-style **Humming** kernels, then optimizes that path.

The full cumulative stack (Pass 0 → Pass 3, fork PRs [#1](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/1)–[#19](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/19)) is merged into `main`. All optimizations are **opt-in environment flags**; with none of them set, behavior is unchanged.

## TL;DR

All numbers below: **one DGX Spark**, official MXFP4 checkpoint, MTP speculative decoding with **1** speculative token unless stated otherwise.

### Our benchmark suite (`nc_opt_bench.py`, end-to-end tok/s including TTFT)

| Configuration | c1 tok/s | c1 TTFT | c8 aggregate tok/s | Prefill tok/s (~6.7–6.9K tokens) | 6.9K-token prefill (profiled) | Needle 17K |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Stock baseline (Pass 0 base, `sm_121` support only) | 19.74 | — | 91.61 | 2,178.6 | — | — |
| **INT4-g32, Pass 3 mix** | **62.57** (3.17×) | **118.6 ms** | **180.04** (1.97×) | **3,138.5** | **1.982 s** | PASS (7.53 s) |
| INT4-g32, Pass 2 mix (best decode) | 63.58 (3.22×) | 121.9 ms | 182.80 (2.00×) | 3,075.9 | 2.180 s | PASS (7.45 s) |
| **8-bit (MXFP8 trunk + FP8 target `lm_head` + INT4 MTP draft head), Pass 3 mix** | **48.72** (2.47×) | **145.6 ms** | **163.93** (1.79×) | **3,307.8** | **1.941 s** | PASS (7.60 s) |
| TensorFold [`feat/mistral5`](https://github.com/davidkinnes/TensorFold) (native MXFP4, MTP-3 built-in), same suite | 38.14 | 151.0 ms | 117.20 | 2,428.6 | — | — |

- Pass 3 trades about 1–1.5% of decode throughput for a much faster prefill (6.9K prefill 2.180 s → 1.982 s on INT4, 2.135 s → 1.941 s on 8-bit) and a lower c1 TTFT. Use Pass 2 mix if you only care about decode.
- Every mix passed the quality gates (math, strict JSON, Python, tool calling) and the 17K-token needle test.

### Same benchmark script as [tonyd2wild](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (`bench_categories_mistral.py`, 24 prompts, temperature 0, decode-only median, MTP=3)

| Configuration | c1 decode median tok/s | c1 TTFT median | c4 aggregate tok/s | c1 auto score |
| --- | ---: | ---: | ---: | ---: |
| **This fork — INT4-g32 Pass 3, MTP=3** | **77.8** (77.3 excl. summaries) | **0.17 s** | **91.3** | 0.917 |
| **This fork — 8-bit Pass 3, MTP=3** | **64.9** (62.9 excl. summaries) | **0.18 s** | **84.8** | 0.833 |
| This fork — INT4-g32 Pass 3, MTP=1 | 74.9 (74.5 excl. summaries) | 0.15 s | 105.0 | 0.908 |
| [tonyd2wild](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) E32 (INT4), MTP=3 | 71.5 (72.5 excl. summaries) | 0.36 s | 90.8 | 0.875 |
| [tonyd2wild](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) B (8-bit), MTP=3 | 52.0 (52.1 excl. summaries) | 0.38 s | 74.9 | 0.889 |

The three summary documents used by tonyd2wild's script are not published in their repository, so the "excl. summaries" columns drop those three prompts on both sides; the gap is the same (+4.8 tok/s INT4, +10.8 tok/s 8-bit).

## Acknowledgements and prior work

This fork builds on two community recipes for running NemoChonk-Nano on a single DGX Spark. We used them both as **inspiration** (several of their opt-in patches are adapted into our Pass 0 mix, with credit in the commit messages) and as **the reference points we compare against**. Thank you to both authors.

### [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (Tech2Wild)

- **What we adapted** (Apache-2.0):
  - [#5](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/5): the bit-exact Triton clamped ReLU² MoE activation, the fused MTP draft CUDA graph for SparseMQA, and honoring `VLLM_DISABLED_KERNELS` in kernel selection.
  - [#6](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/6): the online MXFP8 trunk on Humming MXFP8 kernels.
  - [#7](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/7): the hybrid INT4-g32 trunk with MSE clipping, keeping SparseMQA attention and the MoE latent projections in MXFP8. This is the basis of our fastest profile.
- **Benchmark**: we ran **their** `bench_categories_mistral.py` (24 prompts, temperature 0, decode-only median) unchanged for the apples-to-apples comparison below.
- **How we compare** (their script, MTP=3):

| | c1 decode median tok/s | c1 TTFT median | c4 aggregate tok/s |
| --- | ---: | ---: | ---: |
| [tonyd2wild](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) E32 (INT4), published | 71.5 | 0.36 s | 90.8 |
| **This fork — INT4-g32 Pass 3** | **77.8** | **0.17 s** | **91.3** |
| [tonyd2wild](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) B (8-bit), published | 52.0 | 0.38 s | 74.9 |
| **This fork — 8-bit Pass 3** | **64.9** | **0.18 s** | **84.8** |

### [sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark)

- **What we adapted** (their patches and scripts are Apache-2.0): the per-channel FP8 CUTLASS `lm_head` in [#6](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/6), which we use in our 8-bit profile instead of an MXFP8 head (in Pass 0 it was +1.54 tok/s c1 and +12.07 tok/s c8 over the MXFP8 head). Their recipe also showed that MTP depth 1 is the sweet spot on GB10, which our MTP sweep confirmed. Unlike their setup, we keep the official Mistral MXFP4 checkpoint and do not use their [NVFP4 repack](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4).
- **How we compare**: sojufx reports decode tok/s after the first token (temp 0, 512 output tokens, MTP=1). Their default mixed NVFP4/FP8 trunk with FP8 head reaches **50.8 tok/s** for one user and **121.2 tok/s** aggregate for 4 users (code prompt); `TRUNK=fp8` reaches **45.8** / **116.2**. On our own suite (end-to-end, TTFT included, so not the same protocol), this fork reaches **62.57 tok/s** c1 and **180.04 tok/s** c8 with INT4-g32, and **48.72** / **163.93** with the 8-bit profile. We did not rerun their setup on our suite.

## Methodology

- **Our suite** (`nc_opt_bench.py`): temperature 0 (greedy), `reasoning_effort=low`. c1 = 4 prompts × 256 generated tokens, one at a time; c8 = 8 concurrent requests × 256 tokens. Throughput is **end-to-end**: `completion_tokens / total wall time`, **TTFT included**. Prefill throughput is measured on a ~6.5–6.9K-token prompt; the "6.9K-token prefill" column is the profiled run (6,922 prompt tokens). Quality gates: math, strict JSON, Python code, tool calling; plus a 17K-token needle-in-a-haystack retrieval test on the mixes.
- **Server settings**: MTP=1 (`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`), `--kv-cache-memory-bytes 8G`, `--max-num-batched-tokens 8192`, `--max-model-len 32768`, `--max-num-seqs 8`. Every run was profiled with NVIDIA Nsight Systems (`nsys`) to confirm which kernels actually ran (Humming linear/MoE kernels, fused GDP decode, etc.).
- **Why numbers differ from decode-only reports**: tonyd2wild reports the median over 24 prompts of `(completion_tokens − 1) / (t_end − t_first_token)`, i.e. **decode only, TTFT excluded**, with up to 600 tokens per answer and MTP=3. Longer answers and higher MTP acceptance on their prompt mix (~45% vs ~30% on our 4 short prompts) raise decode-only tok/s. That is why the same INT4 build shows 62.57 tok/s on our suite and 77.8 tok/s on theirs. Compare numbers only within the same protocol.
- **TensorFold** row: `davidkinnes/TensorFold` branch `feat/mistral5` @ `152b6032` plus the GB10 patches from `davidkinnes/NemoChonk-Nano-95B-DGX-Spark`, official MXFP4 checkpoint, run on the same suite. Upstream TensorFold had not merged NemoChonk support at the time of the test.

## What we changed

One line per fork PR. Each change is opt-in unless noted.

| PR | Change |
| --- | --- |
| [#1](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/1) | `feat(gb10): enable sm_121 support for Mistral 5 NemoChonk` — base GB10 support |
| [#2](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/2) | Allow `draft_lm_head_quantization` with an fp32 `head_dtype`, and pad MTP draft batches so the lm_head runs as a GEMM instead of a GEMV |
| [#3](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/3) | Opt-in small-batch FlashInfer MXFP8 padding on SM12x (`VLLM_MXFP8_FLASHINFER_PAD_M`) |
| [#4](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/4) | Remove a host-device sync in GDP prefill and enable sm12x BF16 projections |
| [#5](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/5) | Bit-exact Triton clamped ReLU² MoE activation (`VLLM_ML5_FAST_MOE_ACT`) and fused MTP draft CUDA graph for SparseMQA |
| [#6](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/6) | Opt-in online MXFP8 trunk and 8-bit lm_head (MXFP8 or FP8) |
| [#7](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/7) | Opt-in online INT4-g32/g16 MSE-clipped hybrid trunk with selective MXFP8 retention (attention, latent projections) |
| [#8](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/8) | **Pass 0 mix**: #1–#7 integrated, profiles behind `vllm.envs` |
| [#9](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/9) | Humming MXFP8 tile fix for `sm_121` register spills (`VLLM_ML5_HUMMING_MXFP8_TILE_FIX`) |
| [#10](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/10) | Fuse the three Householder updates of GDP decode on SM121 (`VLLM_ML5_FAST_GDP_DECODE`) |
| [#11](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/11) | SM121 Humming MoE tuning presets for the routed experts (`VLLM_ML5_HUMMING_MOE_TUNE=sm121_v1/sm121_v2`) |
| [#12](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/12) | **Pass 1 mix** |
| [#13](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/13) | Cache `_build_drop_info` in the Tekken streaming parser (`VLLM_PARSER_DROP_INFO_CACHE`): −63% c1 TTFT, −73% c8 TTFT; a pure-CPU fix that benefits all Mistral/Tekken users, not only GB10 |
| [#14](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/14) | Opt-in INT4-g32 draft `lm_head` for MTP while the target keeps its FP8 head (`VLLM_ML5_MTP_INT4_HEAD`) |
| [#15](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/15) | Fused Triton Q/K L2-norm and Householder pack for GDP prefill (`VLLM_ML5_GDP_PREFILL_PACK_QK`) |
| [#16](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/16) | **Pass 2 mix** (best decode: 63.58 c1 / 182.80 c8) |
| [#17](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/17) | FLA-path prefill checkpoints + startup warmup for GDP (`VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT`): removes the forced 2-chunk split of long prefills |
| [#18](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/18) | Compact Householder Q/O in GDP FLA prefill (`VLLM_ML5_GDP_PREFILL_FUSE`): stop computing and discarding 2 of 3 Q/O rows |
| [#19](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/pull/19) | **Pass 3 mix** (final) |

### Progress by pass (our suite)

| Step | INT4-g32 c1 / c8 | 8-bit c1 / c8 |
| --- | ---: | ---: |
| Baseline | 19.74 / 91.61 | 19.74 / 91.61 |
| Pass 0 mix (#8) | 57.98 / 160.58 | 44.19 / 142.48 |
| Pass 1 mix (#12) | 59.50 / 163.26 | 44.97 / 142.32 |
| Pass 2 mix (#16) | 63.58 / 182.80 | 48.02 / 160.91 |
| Pass 3 mix (#19) | 62.57 / 180.04 | 48.72 / 163.93 |

### What didn't help

- **MTP=2 / MTP=3 on our suite**: slower than MTP=1 on both profiles. INT4: 57.76 c1 / 162.57 c8 (MTP=2), 51.77 / 146.87 (MTP=3). 8-bit: 46.65 / 146.34 (MTP=2), 45.36 / 138.11 (MTP=3). MTP=3 does help on tonyd2wild's longer-prompt, decode-only suite (see table above).
- **Per-batch-size speculative tokens** (`num_speculative_tokens_per_batch_size`, disabling MTP at c4–c8): c8 dropped from 182.80 to 162.89 tok/s (INT4) and from 160.91 to 141.86 tok/s (8-bit).
- **`sm121_v3` Humming MoE tile** (tuned for c8): neutral to slightly slower (INT4 60.43 c1 / 179.22 c8; 8-bit 48.46 / 163.17). `sm121_v2` kept.

## Results

Latest optimizations on top of the Pass 3 mix (INT4-g32, MTP=1). All numbers are measured on one DGX Spark with our suite (`nc_opt_bench.py`, end-to-end tok/s including TTFT, greedy, `reasoning_effort=low`). Baseline = Pass 3 mix INT4-g32 measured in the same session (KV cache 8 GiB, `--max-num-seqs 8`).

| Configuration | c1 tok/s | c1 TTFT | c8 aggregate tok/s | Prefill tok/s (~6.3–6.5K tokens) | GSM8K-300 | Needle 35K |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Baseline — INT4-g32 Pass 3 mix (`a97c056`) | 62.17 | 118.4 ms | 177.55 | 2,876.8 | 293/300 | PASS |
| **Stacked L1+L2+L3+L4+L6+L7+L8, KV 8 GiB** | **77.50** (+24.7%) | 110.8 ms | **281.34** (+58.5%) | **3,452.4** (+20.0%) | **294/300** | **PASS** (9.8 s) |
| **Stacked L1+L2+L3+L4+L6+L7+L8, production config** (KV 16 GiB, `--max-model-len 262144`, `--max-num-seqs 16`) | **73.20** (+17.7%), Spark A; **75.94** Spark B | 93.1 ms | **281.44** (+58.5%), Spark A; **288.51** Spark B | **3,599.4** (+25.1%), Spark A; **3,727.4** Spark B | **292/300** | **PASS** (10.2 s) |

### Kept

L1–L8 were evaluated individually against the KV 8 GiB baseline. L5 is a diagnostic finding. The combo uses a separate same-session Spark B production reference (81.53 c1 / 293.38 c8 tok/s).

| Lead | Change | c1 tok/s | c8 tok/s | Prefill tok/s | GSM8K-300 | Needle 35K | Reason |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| L1 | Draft vocabulary shortlist (32K) | 65.73 (+5.7%) | 185.33 (+4.4%) | 3,353.6 | 293/300 | PASS | Smaller draft projection improves both rates |
| L2 | Skip MTP draft compute on never-sampled rows | 63.74 (+2.5%) | 185.55 (+4.5%) | 3,398.8 (+18.1%) | 295/300 | PASS | Skipping unused rows improves prefill and decode |
| L3 | Fuse GDP decode gate kernels | 63.91 | 184.38 | 2,422.7 | 293/300 | PASS | Lower step time (≈ −1.1% c1 / −1.4% c8 time per step) |
| L4 | GDP prefill zero-copy + conv-pack fusion | 60.95 | 176.96 | 3,589.5 (+24.8%) | 293/300 | PASS (10.0 s) | Faster prefill |
| L5 | Diagnose INT4 P2→P3 KV/Mamba kernel slowdown | — | P2 flags 181.85 vs P3 flags 182.12 | — | — | — | no code change: caused by host swap pressure on one node |
| L6 | 3-bit (`fp3`) routed experts, Hadamard 64 | 66.30 (+6.6%) | 206.25 (+16.2%) | 3,230.3 | 292/300 | PASS | Higher throughput at both concurrencies |
| L7 | Activation-sparse W2 read (87.7% exact zeros after ReLU²) | 70.05 (+12.7%) | 238.73 (+34.5%) | 3,383.4 | 293/300 | PASS | Faster decode (+23.1 GiB RAM) |
| L8 | Adaptive top-k routed experts | 64.86 (+4.3%) | 204.19 (+15.0%) | 2,866.3 | 293/300 | PASS | Fewer routed experts improve decode |
| Combo | Q2 single + `union_40704` | 84.28 (+3.37%) | 299.48 (+2.08%) | 3,563.7 (cold) | 293/300 | PASS | Both gains exceed the reference spread |

### Weight-preserving optimizations

These leads do not change the weights of the target model.

- **L1 — Draft vocabulary shortlist** (`VLLM_ML5_MTP_HEAD_SHORTLIST=<path>`, default empty = off). The MTP draft `lm_head` is restricted to the 32,768 most frequent Tekken tokens. Only the draft changes; rejected drafts are still verified by the full target head. The list used for the results is versioned at [`docs/gb10-results/shortlist_32k.json`](docs/gb10-results/shortlist_32k.json) (SHA-256 `2fc3fabc9e19c5f5243a9edb375b278e9a3885de432ad343c9b8ff911a4e6a04`). It can be regenerated with [`docs/gb10-results/build_shortlist.py`](docs/gb10-results/build_shortlist.py): the script ranks token IDs by frequency over a small FR/EN/code/math/JSON sample plus the prompts of the benchmark suite, always keeps the first 1,024 IDs, and writes sorted lists of 32K and 64K IDs. Requires TP=PP=1, no LoRA and greedy drafts.
- **L2 — Skip MTP draft compute on never-sampled rows** (`VLLM_ML5_MTP_SLICE_ROWS=1`, default `0`). During prefill, the MTP draft only needs the rows that produce the next draft token; the other rows skip the draft FFN/MoE compute.
- **L3 — GDP decode gate fusion** (`VLLM_ML5_GDP_DECODE_FUSE_GATES=1`, default off). Fuses the small gate kernels around the GDP decode kernel and writes the speculative output in place. Bit-exact against the unfused path in GPU unit tests.
- **L4 — GDP prefill copies and conv packing** (`VLLM_ML5_GDP_PREFILL_ZERO_COPY=1`, `VLLM_ML5_GDP_PREFILL_CONV_PACK=1`, default off). Removes redundant copies/zero-fills in GDP prefill and fuses convolution packing. Mostly a prefill/TTFT win.
- **L7 — Activation-sparse W2 read** (`VLLM_ML5_SPARSE_W2=1`, default off). After the clamped ReLU² activation, 87.7% of the routed-expert activations are exactly zero in decode (measured probe). For small decode batches (≤ 16 tokens) a Triton kernel reads only the W2 columns of the non-zero activations, from a column-major MXFP4 copy of W2 built at load time. Cost: **+23.1 GiB** of unified memory. Disable with `VLLM_ML5_SPARSE_W2=0` if memory is tight.
- **L5 — KV/Mamba slowdown diagnosis.** The P2→P3 slowdown seen in earlier traces did not reproduce on the same node with P2 vs P3 flags (c8 181.85 vs 182.12 tok/s); it was traced to host swap pressure. No code change.

### Weight-modifying optimizations

These leads change the computation of the target model (weight precision or number of experts), so they are gated on quality.

- **L6 — 3-bit routed experts** (`VLLM_ML5_MOE_3BIT_MODE=fp3`, default `off`; also `uint3` and `emulate`). Routed expert weights are requantized at load time to Humming `float3e0m2` (native 3-bit kernel on `sm_121`), with a block-Hadamard rotation `VLLM_ML5_MOE_3BIT_HADAMARD=64` (default `0`). Layers in `VLLM_ML5_MOE_3BIT_PROTECT_LAYERS` (default `0,1,26,27`) and the MTP draft layer stay at MXFP4. Without the Hadamard rotation the emulation scored 290/300 on GSM8K-300; with Hadamard 64 the native kernel scored 292/300.
- **L8 — Adaptive top-k routed experts** (`VLLM_ML5_MOE_ADAPTIVE_TOPK=1`, default off). Keeps at least `VLLM_ML5_MOE_TOPK_MIN` experts (default 6) and then as many as needed to reach `VLLM_ML5_MOE_TOPK_CUM_MASS` (default 0.90) of the routing weight; pruned slots are masked with expert id `-1` and the surviving weights are renormalized. Layers in `VLLM_ML5_MOE_ADAPTIVE_EXCLUDE_LAYERS` (default `0,1,27`) and the MTP draft layer keep the full top-10. `VLLM_ML5_MOE_STATIC_TOPK` (default 0) gives a static ablation instead.

### L9 — MTP head distillation (rejected, not enabled)

`VLLM_ML5_MTP_DISTILL_CKPT=<safetensors>` (default empty) loads an overlay of retrained MTP weights. The distillation pipeline (branches [`lead/L9`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/L9) and [`lead/L9-long`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/L9-long), not merged into `main`) was evaluated both on a 10,032-token smoke set (c1 62.30 tok/s, acceptance 0.5485) and on a longer `ep1` run; neither produced a gain beyond run-to-run noise, so L9 is rejected and not enabled.

### Rejected / tried

Throughput pairs are c1 / c8 in tok/s. Rows without figures lack a comparable measurement in the available records.

| Trial | Decision and evidence |
| --- | --- |
| L9 MTP distillation | Smoke run 62.30 / 183.96, prefill 3,479.2. On `lead/L9-long` (`fc726a9`), ep1 reached 81.805 / 304.945 vs 81.295 / 298.50. Both gains fell within baseline spread (2.09 / 6.86). |
| MTP=2 / MTP=3 | Slower than MTP=1 on this suite. INT4 reached 57.76 / 162.57 and 51.77 / 146.87. The 8-bit profile reached 46.65 / 146.34 and 45.36 / 138.11. |
| `num_speculative_tokens_per_batch_size` | Disabling MTP at higher concurrency cut c8 from 182.80 to 162.89 on INT4 and 160.91 to 141.86 on 8-bit. |
| `sm121_v3` | No consistent improvement over v2 at 60.43 / 179.22 on INT4 and 48.46 / 163.17 on 8-bit. |
| Small / 16-row GEMMs | No documented decode advantage over the retained kernels. |
| W4A8 / MXFP8 prefill | No documented prefill gain over the selected path. |
| Removing `KEEP_ATTN` / `KEEP_LATENT` | Retained MXFP8 for attention and latent projections. No verified benefit from quantizing them further. |
| Fusing routed activation into W1 | No demonstrated advantage over the separate Triton activation. |
| c8 coalescing | No verified aggregate throughput gain. |
| SparseMQA final kernel | No demonstrated speedup for the final kernel. The fused MTP draft graph remains enabled in the optimized profile. |
| NVFP4 trunk | No verified advantage over the INT4-g32 hybrid trunk. |
| BF16 KV | No documented speed benefit to justify the extra cache memory. |
| Atlas | AGPL licensing rules out reuse in this fork. |
| Q2 dual (3.5 / 7.5) | 83.69 / 299.33, but 41 required-set misses vs 1 for single over 2,048 positions in the standalone audit. |
| [`sojufx_32k`](docs/lead2-shortlists-results.md) | 78.05 / 292.36. c1 fell below the 78.79 reference. |
| `merged_32k` | 78.495 / 294.04. c1 also fell below reference. |
| `first65536` | Alone, 80.13 / 296.44 qualified at c8. With Q2 single, 82.18 (+0.79%) / 295.27 (+0.65%) missed the 2% threshold at both loads. |
| `ctx-1m` | No reliable speed gain at 80.51 / 289.32. Needle 1M passed at 1,047,988 tokens with 764.52 s TTFT. |
| Chunked prefill 512 | Mixed ITL p99 improved from 1,045 to 150 ms, but p95 rose from 33 to 139 ms. Cold prefill fell 45% and decode fell to 78.76 / 296.57 from 81.81 / 300.32. |

### Follow-up leads (Spark B single-node evaluations)

All follow-up leads below were measured on Spark B (GB10, production config: 16 GiB KV, MTP=1, `--max-num-seqs 16`, `--max-model-len 262144` unless noted) using two consecutive `nc_opt_bench.py` runs per server. Acceptance rule per concurrency: mean tok/s must beat the same-session reference by both **>2%** and the full reference two-run spread, with **GSM8K-300 ≥ 291/300** and **Needle 35K PASS**.

| Lead / Branch | Configuration | c1 tok/s (mean / spread) | c8 tok/s (mean / spread) | Cold prefill (run 1) | GSM8K-300 | Needle 35K | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| [`lead/q2-head-int4`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/q2-head-int4) (`ed36791`) | `single` (margin 10.0, cap 512) vs ref `80.42 / 295.30` | **83.14** / 1.15 (**+3.38%**) | 298.09 / 3.28 (+0.94%) | 3,269.9 | 292/300 | PASS | **ACCEPT c1** (audit: 0 argmax / 1 req-set miss over 2,048 pos) |
| [`lead/q2-head-int4`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/q2-head-int4) (`ed36791`) | `dual` (3.5 / 7.5 nats) vs ref `80.42 / 295.30` | 83.69 / 2.10 (+4.07%) | 299.33 / 4.85 (+1.36%) | 3,670.8 | 291/300 | PASS | Prefer `single` (41/2,048 req-set misses) |
| [`lead/L2-shortlists`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/L2-shortlists) (`11a08a1`) | `union_40704` vs ref `78.79 / 290.00` | 80.77 / 0.88 (+2.52%) | **298.45** / 11.07 (**+2.91%**) | 3,328.3 | 291/300 | PASS | **ACCEPT c8** (high c8 spread) |
| [`lead/L2-shortlists`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/L2-shortlists) (`11a08a1`) | `first65536` vs ref `78.79 / 290.00` | 80.13 / 0.84 (+1.71%) | **296.44** / 4.87 (**+2.22%**) | 3,311.3 | 292/300 | PASS | **ACCEPT c8** (`sojufx_32k` & `merged_32k` rejected) |
| [`lead/ctx-1m`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/ctx-1m) (`39f28be`) | `--max-model-len 1048576` vs ref `78.79 / 290.00` | 80.51 / 2.65 (+2.18%) | 289.32 / 7.56 (−0.23%) | 3,871.9 | 294/300 | PASS | **REJECT** for speed; **1M Needle PASS** at 1,047,988 tok (TTFT 764.52 s) |
| [`lead/L4-closed-loop`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/L4-closed-loop) (`3530011`) | `--max-num-batched-tokens 512` vs `8192` (`81.81 / 300.32`) | 78.76 / 1.39 (−3.73%) | 296.57 / 4.31 (−1.25%) | 2,106.6 (−45%) | 292/300 | PASS | **REJECT** (keep 8192; mixed p99 1,045 → 150 ms, but p95 33 → 139 ms) |

- **1M context capability** ([`lead/ctx-1m`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/ctx-1m)): startup succeeded at `1,048,576` tokens (2,833,412 GPU KV tokens, 2.70× max concurrency). Cold prefill measured 3,334.5 tok/s at 131K tokens (39.32 s) and 2,076.9 tok/s at 524K tokens (252.44 s). The 1M needle test passed at **1,047,988 tokens** (depth 0.499, TTFT **764.52 s**, total 765.53 s, peak KV fraction 36.9%).
- **Closed-loop sweep at `--max-num-batched-tokens 8192`** ([`lead/L4-closed-loop`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/L4-closed-loop), 2 runs, 30 prompts/worker on Spark B): **83.13** tok/s at c1 (spread 2.26), **203.08** tok/s at c4 (spread 2.43), **286.41** tok/s at c8 (spread 0.52), and **313.13** tok/s at c16 (spread 0.48).

#### Combined lead: Q2 `single` + draft shortlist ([`lead/combo-q2single-shortlist`](https://github.com/0x666c6f/Mistral5-NemoChonk-Preview/tree/lead/combo-q2single-shortlist), `bc5b3cb`)

**Merged into `main`, opt-in and off by default.** The recommended pairing is the single Q2 target screen with the [union draft shortlist](docs/gb10-results/shortlist_union_40704.json) (SHA-256 `b1cf433d204e678be04f04211460acbc8768e2704fb5efee2e42f992ab6c9ebe`). The [combo audit](docs/combo-q2-shortlist-results.md) recorded 0 argmax misses and 2 required-set misses in 2,048 positions.

Measured in a single session on Spark B (2 consecutive `nc_opt_bench.py` runs per config, fresh server per config):

| Configuration | c1 tok/s (mean / spread) | Δ c1 | c8 tok/s (mean / spread) | Δ c8 | Cold prefill (run 1) | GSM8K-300 | Needle 35K | Q2 audit (2,048 pos) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- | --- |
| `combo-ref` (prod stack, 32K shortlist) | 81.53 / 0.10 | — | 293.38 / 5.91 | — | 2,054.3 | 294/300 | PASS | — | Reference |
| **`combo-q2-union`** (Q2 `single` + `union_40704`) | **84.28** / 0.22 | **+2.75 (+3.37%)** | **299.48** / 1.57 | **+6.10 (+2.08%)** | 3,563.7 | **293/300** | **PASS** | 0 argmax / 2 req-set misses (max diff 0.125) | **ACCEPT c1 & c8 (winner)** |
| `combo-q2-first65536` (Q2 `single` + `first65536`) | 82.18 / 1.27 | +0.65 (+0.79%) | 295.27 / 2.54 | +1.90 (+0.65%) | 3,707.6 | 292/300 | PASS | — | **REJECT** |

`combo-q2-union` passes the acceptance rule at both c1 and c8 (clearing the 5.91 tok/s c8 reference spread by 0.19 tok/s) with GSM8K 293/300 and Needle 35K PASS. `combo-q2-first65536` does not clear the 2% threshold at either concurrency.

### Rejected prefill and drafter leads (2026-12-19)

All three leads below were benchmarked apples-to-apples against our **\`59b77cc\` production combo** (INT4-g32 hybrid + \`fp3\` Hadamard 3-bit experts + adaptive top-k + L2–L8 + \`shortlist_union_40704\` + Q2 \`single\`, 16 GiB KV, MTP=1, \`--max-num-seqs 16\`, \`--max-num-batched-tokens 8192\`, \`--max-model-len 262144\`), **not against stock**. All three are **rejected**; production stays on \`59b77cc\`. Branches remain local and are not pushed.

#### 8K prefill CUDA profile (\`59b77cc\`, Spark B)

Separate eager 8,192-token request with MTP through sampling. Summed CUDA kernel time: **2,144.35 ms** (copies, idle time and CPU work excluded; overlap counted per kernel).

| Component | ms | % of 8K prefill |
| --- | ---: | ---: |
| **MoE** (total) | **971.55** | **45.31%** |
| MoE / expert GEMM | 395.14 | 18.43% |
| MoE / input prep (\`process_input_kernel\`) | **267.33** | **12.47%** |
| MoE / other GEMM | 148.52 | 6.93% |
| MoE / activation | 139.27 | 6.49% |
| MoE / routing + reduction | 19.20 | 0.90% |
| **GDP** (total) | **779.72** | **36.36%** |
| GDP / FLA | 342.94 | 15.99% |
| GDP / projection | 328.43 | 15.32% |
| GDP / conv + pack | 85.03 | 3.97% |
| GDP / norm + gate (\`RMSNormGated\`) | 12.16 | 0.57% |
| **Attention** (incl. 12.29 ms outside module) | **180.68** | **8.43%** |
| Wide read + RMSNorm | 140.32 | 6.54% |
| Dense | 53.94 | 2.52% |
| LM head GEMM + other | 20.24 | 0.94% |

\`process_input_kernel\` (MoE indexed input preparation) is the largest single MoE kernel and the most promising untouched prefill target on GB10.

#### Prefill A/B (Spark B, \`lead/basalt-prefill\`)

Two references were run: \`exact\` (tracked contents verified identical to \`59b77cc\`) and \`combo\` (prototype \`760be1c\` with both new switches off). Cold prefill is one new 32,768-token request and one 8,192-token request per server (HTTP TTFT, one output token); single observations per length.

| Server | Cold 8K pp/s | Δ vs exact | Cold 32K pp/s | Δ vs exact / combo | c1 tok/s (run 1 / 2) | c8 tok/s (run 1 / 2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| \`exact\` (\`59b77cc\`) | 4,264.7 | — | 3,506.7 | — | 83.53 / 84.12 | 293.31 / 300.78 |
| \`combo\` (switches off) | 4,287.0 | +0.5% | 3,827.5 | +9.1% / — | 82.82 / 81.22 | 293.23 / 291.62 |
| GDP superchunk 128 | 3,689.8 | **−13.5%** | 3,132.1 | **−10.7% / −18.2%** | 86.23 / 85.19 | 298.61 / 299.62 |
| MoE \`HUMMING_PREFILL_STAGES=2\` | 4,077.1 | **−4.4%** | 3,691.4 | +5.3% / −3.6% | 84.51 / 82.93 | 293.46 / 289.86 |

- **Basalt GDP 128-token L2 superchunks + fused norm/quant** (\`VLLM_ML5_GDP_PREFILL_SUPERCHUNK=128\`, prototype \`760be1c\` + checkpoint fix \`7f3ca8d\`): each tile consumes the previous FP32 final state; real CUDA FLA at 8192 × 24, K=128, V=64 was **bit-exact** (max abs diff 0.0 for output, state and checkpoints). GDP allocator scratch fell **~46%** (peak over entry 1,147.5 → 621.1 MB; peak minus exit 1,097.1 → 570.7 MB) and summed GDP kernel time fell 779.72 → 678.90 ms, but per-superchunk FLA launch gaps made wall-clock prefill worse at both lengths (**−13.5% cold 8K, −10.7% to −18.2% cold 32K**). The fused norm/quant half was not implemented: \`RMSNormGated\` is only **12.16 ms (0.57%)** of 8K prefill. **REJECT** (fails zero-regression).
- **Basalt MoE prefill \`tile_m=256\` / MXFP4×MXFP8 / \`HUMMING_PREFILL_STAGES=2\`**: \`tile_m=256\` has no resource fit on SM121 — the SM121 Humming tuner already caps tiles at 64 rows because 128 × 256 × 64 spilled at 255 registers. MXFP4×MXFP8 does not apply to our group-32 3-bit \`fp3\` expert weights (native MXFP4 needs a different packing; payload 3N/8 → N/2 bytes), and keeping a second ~45 GB copy on top of the 78.52 GiB model load and 16 GiB KV would exceed GB10 memory. The compatible variant, \`HUMMING_PREFILL_STAGES=2\` (no weight copy), lost **−4.4% at cold 8K** vs \`exact\` and was mixed at 32K (+5.3% vs \`exact\`, −3.6% vs \`combo\`); reducing GEMM stages leaves \`process_input_kernel\` untouched. **REJECT**.

#### TensorFold DFlash2 drafter (Spark A, \`lead/dflash2-nemochonk\`, \`aa1e320\`)

[\`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2\`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (921.7M params, 81 tensors, 1.84 GB BF16) was wired cleanly into \`MistralLarge5\` (block readout taps at blocks 0, 10, 19, 29, 39; target and draft CUDA graphs; Triton draft attention; linear verification) on top of the full \`59b77cc\` flag set. Single runs: c1 = mean of 5 serial prompts, c8 = aggregate of 8 concurrent prompts (512-token cap, temperature 0), prefill = 8,188-token prompt. Acceptance length = 1 + Δaccepted ÷ Δdrafts from \`/metrics\`.

| Config | c1 tok/s | c8 aggregate tok/s | Prefill 8K pp/s | Accept. c1 (tok/rd) | Accept. c8 (tok/rd) | Δ c1 vs MTP=1 | Δ c8 vs MTP=1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MTP=1 (prod \`59b77cc\`)** | **84.40** | **293.57** | 3,724.00 | 1.64 | 1.62 | — | — |
| DFlash2 \`k=3\` | 59.00 | 171.56 | 3,829.86 | 1.82 | 1.76 | −30.1% | −41.6% |
| DFlash2 \`k=3\` (Q2 off) | 60.27 | 171.28 | 3,831.74 | 1.89 | 1.76 | −28.6% | −41.7% |
| DFlash2 \`k=7\` | 52.38 | 127.55 | 3,796.35 | 1.92 | 1.83 | −37.9% | −56.6% |
| DFlash2 \`k=11\` | 49.16 | 109.37 | 3,818.26 | 1.97 | 1.89 | −41.8% | −62.7% |
| DFlash2 \`k=15\` | 44.31 | 100.57 | 3,813.93 | 1.92 | 1.97 | −47.5% | −65.7% |

Why it loses on GB10: the per-round cost (derived as c1 acceptance length ÷ c1 tok/s) rises to **~30.8 ms at \`k=3\`** and **~43.3 ms at \`k=15\`** vs **~19.4 ms for MTP=1** — the 1.84 GB BF16 drafter plus wide multi-token verification through GDP state snapshots, more touched experts and the shared INT4 \`lm_head\` (no draft-side shortlist). Meanwhile linear-verification acceptance on our INT4 + \`fp3\` target caps at **1.82–1.97 tok/rd**, far too low to amortize it. Greedy outputs also diverged from MTP=1 beyond the smoke prompt (losslessness unproven), and GSM8K / Needle were skipped since no config matched decode. Disabling Q2 at \`k=3\` gave no consistent change (+2.2% c1, −0.2% c8). **REJECT**; keep MTP=1.

#### UMA memory, loader & host tuning (Spark A) and CUDA/speculative leads (Spark B)

Evaluated on 2026-12-19 on top of `59b77cc` (128 GB UMA GB10, MTP=1).

**Spark A (`lead/spark-a-sys-mem-moe`) — cold-load, UMA memory & host tuning:**

| Config | Cold load | Idle Used | UMA Cached | KV tokens | c1 median | c8 median | Prefill 8K mean | Prefill 32K | Math | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Baseline (`59b77cc`, KV 16G) | 123.99 s | 104.19 GiB | 17.36 GiB | 2.68M | 85.80 | 346.49 | 4,322.5 | 4,161.7 | 10/20 | Ref |
| **Stacked combo (KV 12G + `VLLM_ML5_DROP_WEIGHT_PAGECACHE=1` + P-cores `taskset -c 5-9,15-19`)** | **114.46 s (−9.53 s)** | **102.12 GiB (−2.07 GiB)** | **2.41 GiB (−14.95 GiB)** | **2.01M** | **85.14** *(mean 85.07 vs 85.24)* | **356.95 (+3.0%)** | **4,347.7 (+25.2)** | **4,175.0 (+13.3)** | **12/20** | **KEEP** |
| Opt 1 — MoE 3-bit tail-guard removal + Top-6 (`12,13,14,17,22,27`) | 119.86 s | 105.63 GiB (+1.43) | 15.96 GiB | 2.68M | 83.50 (−2.30) | 355.54 (+9.06) | 4,279.5 | — | 13/20 | **REJECT** |
| Opt 2b — Sequential `readinto` safetensors loader (512 MiB rolling `DONTNEED`) | 145.68 s (+21.69 s) | 105.72 GiB (+1.53) | 13.17 GiB | 2.68M | 84.18 | 345.68 | 4,330.6 | — | — | **REJECT** |
| Opt 2c — Pre-repacked `fp3`/INT4 disk cache (reuse) | 99.10 s (−24.89 s) | 105.27 GiB (+1.08) | 16.29 GiB | 2.68M | 86.60 | 345.01 | 4,339.8 | — | 12/20 | **REJECT** |

- **KEPT**: `--kv-cache-memory-bytes 12G` + `VLLM_ML5_DROP_WEIGHT_PAGECACHE=1` (post-load `POSIX_FADV_DONTNEED` on safetensors shards) + GB10 P-core pinning (`taskset -c 5-9,15-19`). Cuts cold load by **9.53 s**, drops **14.95 GiB** of UMA page cache while retaining **2.01M KV tokens**, and gains **+3.0%** at c8 with neutral c1 and slightly higher 8K/32K prefill. *(Root-only host tweaks `/dev/cpu_dma_latency=0` and `nvidia-smi -lgc 300,2400` were skipped.)*
- **REJECTED on Spark A**: Opt 1 (better math 13/20 and c8, but −2.30 tok/s c1 and +1.43 GiB idle RAM), Opt 2b (+21.69 s slower cold load), Opt 2c reuse (−24.89 s cold load, but ~26 GB disk footprint and failed exact text parity: 0/19 decode strings matched).

**Spark B (`lead/spark-b-cuda-kernels`, vs `59b77cc` baseline: 86.53 c1 · 352.89 c8 · 101.38 repetitive c1 · 4,224 8K warm · 4,080 32K warm):**

- **Under validation — Dual-stream `aux_stream` Humming TP1 (`0f050e6`)**: reached **92.23 tok/s c1 (+6.6%)**, **361.51 tok/s c8 (+2.4%)**, and **108.79 tok/s repetitive c1 (+7.3%)** with unchanged warm prefill (**4,237** 8K, **4,060** 32K; cold 32K 3,790). Held back for teacher-forced logit parity and GSM8K validation before merging.
- **`q2-head` Zero-LUT FP16 + MXFP8 rescore**: `screen.cu` in `59b77cc` already uses LUT-free FP16 (`0x64006400`) dequantization (1.38 ms for 2 rows, 1.45 ms for 8 rows), and MXFP8 rescore is not equivalent to our asymmetric INT4-g32 head. Kept existing Q2 path.
- **REJECTED — SplitMix64 bigram speculative cache (`b200791`)**: regressed decode (**79.48** c1, **86.93** repetitive) because MTP still runs its forward pass before substitution.
- **REJECTED — Direct W4A4 `kind::mxf4` (`m16n8k64` `UE8M0`) prefill kernel (`spark_mxf4.cu`)**: instruction verified exact on SM121a (0.15 ms standalone), but incompatible directly with Humming's repacked `fp3` + asymmetric INT4 weights.

### `spark.cu` exploration & W25 v3 (2.25 bpw WHT64-LDLQ MoE in vLLM) (2026-12-20, Spark A)

Spark A (`gx10-24a6`, GB10 SM121). Baseline = current **prod vLLM** (`MTP=2`, FR shortlist 44800, 512K, `KV=12G`, MXFP8 SMQA/Latent/Indexer, INT4-g32 GDP, `VLLM_ML5_MOE_ADAPTIVE_TOPK=1`). GSM8K-300 is paired (`c16`, T=0) with exact McNemar vs baseline. Kernels and the 2.25 bpw checkpoint come from [@andginja](https://github.com/andginja) ([`andginja/spark.cu`](https://github.com/andginja/spark.cu) @ `dfad3e2` and [`andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw`](https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw), MIT). Production on Spark A was restored after each run; branch is local, not pushed.

**Deployment-bench suite** (harder, varied prompts). Throughput and GSM8K-300 figures in the table below are from that suite: W25 v3 (`f3884eb`) **92.94 tok/s** c1 T=0, **79.74** c1 T=0.6, **180.69** c4 T=0, **237.96** c8 T=0, GSM8K-300 **289/300** @ `max_tokens=1024` (`p=0.727` vs **291/300** baseline). GSM8K-300 @ `max_tokens=2048`: **295/300**. A follow-up **warm-decode suite** on the same W25 v3 (`f3884eb`) commit with `MTP=2` is reported in the subsection below; the two c1 T=0 figures (`92.94` vs `108.78 tok/s`) come from those two protocols.

| Config | Weights | Host RAM free | Load | GSM8K-300 | GSM8K tok/s | c1 T=0 | c1 T=0.6 | c4 T=0 | c8 T=0 | validate / Needle 32K | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Prod vLLM (baseline)** | 78.27 GiB | 18 GiB | 86.13 s | 291/300 (97.00%) | 392.12 | 83.54 | 75.36 | 179.34 | 220.98 | 13/13 · 3/3 | Kept |
| Track 3 — `spark.cu` standalone `crown99` | — | — | — | 294/300 (`p=0.453`) | 293.53 | — | — | — | — | — | Dropped |
| Track 3 — `spark.cu` standalone `turbo` | — | — | — | 285/300 (`p=0.146`) | 341.16 | — | — | — | — | — | Dropped |
| Track 2 — LExI fixed top-k K6 | — | — | — | 288/300 (+5,860 tok generated) | — | — | — | — | — | — | Rejected |
| Track 2 — LExI fixed top-k K8 | — | — | — | 292/300 | −0.89% vs prod | — | — | — | — | — | Rejected |
| **Track 1 — W25 v3 (`f3884eb`)** | **34.87 GiB (−43.40)** | **63 GiB (+45)** | **58.60 s (−27.53)** | 289/300 (96.33%, `p=0.727`) | **402.35 (+2.6%)** | **92.94 (+11.3%)** | **79.74 (+5.8%)** | **180.69 (+0.8%)** | **237.96 (+7.7%)** | 13/13 · 3/3 | Opt-in, test deploy on Spark A |

- **Track 3 (`spark.cu` standalone @ `dfad3e2`)**: `SPARK_FREE_MXFP4_PREFILL=1` frees memory (`39.70 GiB`) but costs **−76%** cold prefill → dropped for prod.
- **Track 2 (LExI fixed top-k)**: superseded by prod `VLLM_ML5_MOE_ADAPTIVE_TOPK=1` (`min=6`, mass `0.90`, exclude `0,1,27`) → rejected.
- **Track 1 (`moe_wht64_ldlq_225.bin` ported into vLLM, branch `lead/moe-wht64-ldlq-225`, v1 `5379b32` → v2 `2fd7d0d` → **v3 `f3884eb`**)**: native PyTorch/CUDA op `ml5w25::experts`, masked-slot skip (`id<0` / `w=0`), grouped `m16` path (`M<256`), WMMA Tensor Core `16x64` FP16 tiled prefill (`M>=256`) with 32-route weight-tile reuse + 3,200-row chunks (~349 MiB bounded scratch), CUDA Graph bit-exact (33/33 shapes).
  - `c4 T=0` 5-pass mean: 176.24 ± 2.15 tok/s (−1.7% vs prod).
  - Cold prefill: **3,291 tok/s** on 5,960 tok (1.811 s, +28% vs v2) and **3,276 tok/s** on 8,139 tok (2.485 s).
  - Microbench (6 active routes vs Humming MXFP4): **1.92×** faster at `M=1` (59.6 vs 114.2 µs), **1.47×** at `M=12` (526.4 vs 773.6 µs), **1.10×** at `M=512` (7.10 vs 7.83 ms); still **1.42× / 1.64×** slower at `M=4096 / 8192` (18.14 / 32.67 ms vs 12.76 / 19.98 ms; W2 −38.8% vs v2).
  - Quality: `validate.py` 13/13, Needle 32K 3/3, GSM8K-300 **289/300** @ `max_tokens=1024` (McNemar `p=0.727` vs **291/300** baseline; W25 v2 scored 291/300, `p=1.000`). GSM8K-300 @ `max_tokens=2048`: **295/300**.

#### W25 v3 (`f3884eb`) warm-decode suite (`bench_suite.py`)

Follow-up run on the exact same W25 v3 `f3884eb` commit with `MTP=2` and no dual-stream.

**Protocol:** prepared 5,633-token cached prompt, `max_tokens=256`, `ignore_eos=True`. Decode-only throughput `255 * c / (t_last - t_first)`, TTFT excluded. 5 passes after 1 excluded warmup.

**Results** (aggregate tok/s, `r0` control on `f3884eb`):

| Temperature | c1 | c4 | c8 |
| --- | ---: | ---: | ---: |
| `T=0` | **108.78 ± 2.02** (range `106.62–110.73`, MTP acceptance `50.79%`) | **279.68 ± 28.63** (`53.21%` MTP) | **365.52 ± 51.19** (`51.32%` MTP) |
| `T=0.6` | 102.87 | 254.78 | 350.55 |

The gap between `92.94` and `108.78 tok/s` is purely due to the benchmark harness/prompt differences (cached warm prompt + decode-only timing + ~50.8% MTP acceptance vs harder varied prompts in the earlier deployment-bench suite), not a different commit, MTP config, or dual-stream.


### Enabling or disabling the stack

Add these to the Pass 3 INT4-g32 environment (Quick start below). Every flag defaults to off, so the Pass 3 behavior is unchanged when they are unset.

```bash
# Recommended combo. Run from the repository root.
# Point this at the --q2-out artifact from tools/ml5_q2_head_bench.py.
export VLLM_ML5_Q2_HEAD=/path/to/q2-head-int4-g64-v1.pt
export VLLM_ML5_Q2_HEAD_DUAL=0
export VLLM_ML5_Q2_HEAD_MARGIN=10.0
export VLLM_ML5_Q2_HEAD_CAP=512
export VLLM_ML5_Q2_HEAD_AUDIT=0
export VLLM_ML5_MTP_HEAD_SHORTLIST=docs/gb10-results/shortlist_union_40704.json

# To restore the production reference, uncomment both lines below.
# unset VLLM_ML5_Q2_HEAD
# export VLLM_ML5_MTP_HEAD_SHORTLIST=docs/gb10-results/shortlist_32k.json
# To disable draft shortlisting entirely, unset VLLM_ML5_MTP_HEAD_SHORTLIST.

export VLLM_ML5_MTP_SLICE_ROWS=1                 # L2
export VLLM_ML5_GDP_DECODE_FUSE_GATES=1          # L3
export VLLM_ML5_GDP_PREFILL_ZERO_COPY=1          # L4
export VLLM_ML5_GDP_PREFILL_CONV_PACK=1          # L4
export VLLM_ML5_SPARSE_W2=1                      # L7 (set 0 to disable; saves ~23 GiB RAM)
export VLLM_ML5_MOE_3BIT_MODE=fp3                # L6 (set off to disable)
export VLLM_ML5_MOE_3BIT_PROTECT_LAYERS=0,1,26,27
export VLLM_ML5_MOE_3BIT_HADAMARD=64
export VLLM_ML5_MOE_ADAPTIVE_TOPK=1              # L8 (set 0 to disable)
export VLLM_ML5_MOE_TOPK_MIN=6
export VLLM_ML5_MOE_TOPK_CUM_MASS=0.90
export VLLM_ML5_MOE_ADAPTIVE_EXCLUDE_LAYERS=0,1,27
export VLLM_ML5_DROP_WEIGHT_PAGECACHE=1          # post-load POSIX_FADV_DONTNEED (-15 GiB UMA page cache)
```

Measured on the production config (KV 16 GiB, 262K context, 16 sequences) on Spark A: the **weight-preserving stack L1+L2+L3+L4+L7** (L6 and L8 off) reached **69.92** tok/s c1 (TTFT 110.1 ms), **228.32** tok/s c8 and 3,234.7 tok/s prefill, with GSM8K-300 **292/300** and Needle 35K PASS (10.4 s).

Weight-preserving only: keep L1, L2, L3, L4 and L7, and leave `VLLM_ML5_MOE_3BIT_MODE=off` and `VLLM_ML5_MOE_ADAPTIVE_TOPK=0`.

## Quick start

Build this fork from source as described in the upstream instructions below ([Install](#install)), then launch one of the two profiles.

Common settings for both profiles (force the Humming kernels, which are the fast path on `sm_121`; the FlashInfer/CUTLASS MXFP8 and Marlin kernels are much slower there):

```bash
export VLLM_DISABLED_KERNELS=FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel,B12xMxfp8LinearKernel,EmulationMxfp8LinearKernel,B12xNvFp4W4A16LinearKernel,FlashInferCuteDslNvFp4W4A16LinearKernel,MarlinNvFp4LinearKernel,MarlinLinearKernel,ConchLinearKernel,CutlassW4A8LinearKernel,MacheteLinearKernel

# Pass 3 optimizations (both profiles)
export VLLM_ML5_FAST_MOE_ACT=1
export VLLM_ML5_HUMMING_MXFP8_TILE_FIX=1
export VLLM_ML5_FAST_GDP_DECODE=1
export VLLM_ML5_HUMMING_MOE_TUNE=sm121_v2
export VLLM_PARSER_DROP_INFO_CACHE=1
export VLLM_ML5_GDP_PREFILL_PACK_QK=1
export VLLM_ML5_GDP_FLA_PREFILL_CHECKPOINT=1
export VLLM_ML5_GDP_PREFILL_FUSE=1
```

### Profile A — INT4-g32 hybrid (fastest)

```bash
export VLLM_ML5_ONLINE_INT4=1
export VLLM_ML5_INT4_LM_HEAD=1
export VLLM_ML5_INT4_GROUP_SIZE=32
export VLLM_ML5_INT4_MSE_CLIP=1
export VLLM_ML5_KEEP_ATTN=1      # keep attention in MXFP8
export VLLM_ML5_KEEP_LATENT=1    # keep MoE latent projections in MXFP8

vllm serve mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 32768 --max-num-seqs 8 --mm-encoder-attn-backend TORCH_SDPA \
  --kv-cache-memory-bytes 8G --max-num-batched-tokens 8192 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

### Profile B — 8-bit (MXFP8 trunk, FP8 target head, INT4 MTP draft head)

```bash
unset VLLM_ML5_ONLINE_INT4 VLLM_ML5_INT4_LM_HEAD VLLM_ML5_INT4_MSE_CLIP VLLM_ML5_KEEP_ATTN VLLM_ML5_KEEP_LATENT
export VLLM_ML5_ONLINE_MXFP8=1
export VLLM_ML5_FP8_LM_HEAD=1
export VLLM_ML5_MTP_INT4_HEAD=1

vllm serve mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 32768 --max-num-seqs 8 --mm-encoder-attn-backend TORCH_SDPA \
  --kv-cache-memory-bytes 8G --max-num-batched-tokens 8192 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

Point `vllm serve` at your local checkpoint directory if you downloaded the weights from Mistral directly (Mistral consolidated format). For tonyd2wild's protocol, use `"num_speculative_tokens":3`.

## Credits and related work

The two recipes this fork was inspired by and compared against, [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (Tech2Wild) and [sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark), are credited in detail in [Acknowledgements and prior work](#acknowledgements-and-prior-work).

Other related community efforts to run NemoChonk-Nano on DGX Spark:

- [benjaminpetit/nemochonk-gb10](https://github.com/benjaminpetit/nemochonk-gb10): early GB10 work on NemoChonk.
- basecampbernie: MXFP4 + MTP=3 runs on a single DGX Spark.
- dkpeall / ashxhart and the `davidkinnes/TensorFold` `feat/mistral5` branch: native NemoChonk-Nano support in TensorFold, benchmarked above.
- [@andginja](https://github.com/andginja): [`spark.cu`](https://github.com/andginja/spark.cu) (`dfad3e2`) and the `Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw` checkpoint (MIT), basis of the W25 2.25 bpw MoE path.

Parts of the Pass 0 mix were adapted from the tonyd2wild and sojufx repositories (Apache-2.0).

Hardware: NVIDIA DGX Spark, GB10, 128 GB unified memory, 273 GB/s memory bandwidth.

Raw results (sanitized): [`docs/gb10-results/`](docs/gb10-results/) — Pass 3 mix runs on our suite, the tonyd2wild-script comparison, and the TensorFold benchmark.

---

# Upstream README (Mistral)

<p align="center">
  <a href="https://mistral.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/mistral-logo-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="assets/mistral-logo-light.svg">
      <img src="assets/mistral-logo-light.svg" alt="Mistral" height="72">
    </picture>
  </a>
</p>

<h1 align="center">Mistral 5 — NemoChonk Preview on vLLM</h1>

<p align="center">
  <strong>Native vLLM serving engine for Mistral 5 Nano (95B-A7B) and Mistral 5 Flash (422B-A24B)</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Models-Nano%2095B--A7B%20%7C%20Flash%20422B--A24B-FF8205?style=flat-square" alt="Models">
  <img src="https://img.shields.io/badge/Context-1M%20Tokens-FA500F?style=flat-square" alt="1M Context">
  <img src="https://img.shields.io/badge/GPUs-Blackwell%20%26%20Hopper-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Blackwell and Hopper">
  <img src="https://img.shields.io/badge/Weights-MXFP4%20MoE%20%2B%20MTP-FFAF00?style=flat-square" alt="MXFP4 and MTP">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="Apache 2.0"></a>
</p>

<br>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="assets/mistral-5-nano.gif" alt="Mistral 5 Nano" width="140"><br><br>
      <strong>Mistral 5 Nano</strong><br>
      <sub>95B total · 7B active · 1M context · Multimodal</sub><br>
      <sub>~58 GiB MXFP4 · Runs on <strong>1× GPU</strong></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/mistral-5-flash.gif" alt="Mistral 5 Flash" width="140"><br><br>
      <strong>Mistral 5 Flash</strong><br>
      <sub>422B total · 24B active · 1M context · Multimodal</sub><br>
      <sub>~241 GiB MXFP4 · Runs on <strong>2–4× Blackwell</strong> / <strong>4× H200</strong> / <strong>8× H100</strong></sub>
    </td>
  </tr>
</table>

<br>

This repository is a [vLLM](https://github.com/vllm-project/vllm) fork maintained by **Mistral** with the model implementations, quantization kernels, and sparse attention kernels required to serve **Mistral 5 Nano** and **Mistral 5 Flash** through an OpenAI-compatible API.

> [!WARNING]
> **Disclaimer: this is not max brrrr.** This repository is a *reference implementation*.

### Highlights

- **Hybrid GDP + Sparse MQA architecture:** combines linear-attention throughput with sparse full-attention recall up to **1M tokens** (`1,048,576`).
- **MXFP4 Mixture-of-Experts:** 512 routed experts (10 active + 1 shared) running on FlashInfer CuTe-DSL W4A8 kernels on **Blackwell** and Humming kernels on **Hopper**.
- **Built-in 3-token MTP:** multi-token prediction speculative decoding drafter shipped directly inside the checkpoints.
- **Native multimodal, reasoning & tools:** Pixtral vision encoder (native resolution up to 1540 px), configurable `reasoning_effort` (`low`, `high`, `max`), and native function calling.
- **Zero-config quantization:** quantization schemes are auto-detected from the checkpoint metadata — no manual `--quantization` flag required.

---

## Contents

- [Requirements](#requirements)
- [Weights](#weights)
- [Install](#install)
- [Serve the models](#serve-the-models)
- [Query the server](#query-the-server)
- [Reference results](#reference-results)
- [Known limitations](#known-limitations)
- [License](#license)

---

## Requirements

### Hardware

Both **NVIDIA Blackwell** (`SM100` / `SM103`) and **NVIDIA Hopper** (`SM90`) GPUs are supported.

| Model | Params (Total / Active) | Checkpoint Size | Blackwell (`B200` / `GB200` / `B300` / `GB300`) | Hopper (`H100` / `H200`) |
| --- | --- | --- | --- | --- |
| **Mistral 5 Nano** | 95B / 7B | ~58 GiB | **1× GPU** (`TP=1`) | **1× H100 / H200** (`TP=1`) |
| **Mistral 5 Flash** | 422B / 24B | ~241 GiB | **2× minimum**, **4× recommended** (`TP=4`) | **4× H200** (`TP=4`) or **8× H100** (`TP=8`) |

- **Blackwell (recommended):** unlocks FlashInfer CuTe-DSL W4A8 MoE kernels, compiled FlashMLA SM100 sparse-MQA kernels, and cuDNN Frost GDP prefill for maximum throughput.
- **Hopper:** runs MXFP4 routed experts through Humming kernels, sparse-MQA through Triton kernels, and GDP through FLA.

### Software

- **Python:** `>= 3.11, < 3.15`
- **CUDA:** 13.x toolchain (`nvcc 13.2` tested; CUDA `>= 12.8` required for SM100 FlashMLA)
- **Core stack:** PyTorch `2.14.0`, FlashInfer `0.7.6.post1`, `mistral-common >= 2.0.0rc1` (`tekken.json` v15)
- **Source-build prerequisites (for `--no-build-isolation`):** `git` plus `requirements/build/cuda.txt` (`cmake >= 3.26.1`, `ninja`, `setuptools >= 78.1.1,<81.0.0`, `setuptools-rust >= 1.9.0`, `torch`, ...)

---

## Weights

If you're here, you've probably already found the BitTorrent magnets — nicely done (and remember to seed!).

Once downloaded, each checkpoint directory should contain Mistral's sharded consolidated format:

```text
mistral-5-nano-mxfp4/                           # ~58 GiB (7 files)
├── consolidated-00001-of-00004.safetensors
├── ...
├── consolidated-00004-of-00004.safetensors
├── consolidated.safetensors.index.json
├── params.json
└── tekken.json

mistral-5-flash-mxfp4/                          # ~241 GiB (16 files)
├── consolidated-00001-of-00013.safetensors
├── ...
├── consolidated-00013-of-00013.safetensors
├── consolidated.safetensors.index.json
├── params.json
└── tekken.json
```

---

## Install

### Blackwell (build from source — recommended)

This repository pins FlashMLA (`cmake/external_projects/flashmla.cmake`) to a commit with optimized **SM100 sparse-MQA** attention kernels that are only included in a source build.

```bash
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git
cd Mistral5-NemoChonk-Preview

# Build tools (cmake, ninja, setuptools<81, setuptools-rust, torch, ...).
# --no-build-isolation below builds against this environment, so install them first.
pip install -r requirements/build/cuda.txt

# Compile for Blackwell only (B200/GB200 = 10.0, B300/GB300 = 10.3): much faster
# than the default list of architectures.
export TORCH_CUDA_ARCH_LIST="10.0;10.3"

# Full CUDA build, with the Run:ai model streamer extra for fast multi-GPU loading.
pip install -e '.[runai]' --no-build-isolation
```

- `uv pip install` works for both steps too, as long as the second one remains a source build.
- Set `MAX_JOBS` (e.g. `MAX_JOBS=8`) if parallel CUDA compilation runs low on host RAM. A Rust toolchain is optional.
- Omit `[runai]` (`pip install -e . --no-build-isolation`) if you only serve Mistral 5 Nano on 1 GPU.

Check the server startup logs to confirm the compiled SM100 attention kernels are active:

- **Optimized (source build):** `SPARSE_MQA runs vLLM's FlashMLA kernels on SM100.`
- **Fallback (precompiled wheel):** `This vLLM build's FlashMLA has no sparse-MQA kernels; SPARSE_MQA runs its Triton kernels on SM100.`

### Hopper (or quick start with precompiled binaries)

On **Hopper (H100 / H200)**, sparse-MQA uses Triton kernels rather than SM100 FlashMLA, so you can skip the CUDA compilation step with `VLLM_USE_PRECOMPILED=1` (this also works on Blackwell if you want a fast setup using Triton sparse-MQA):

```bash
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git
cd Mistral5-NemoChonk-Preview
pip install 'setuptools>=78.1.1,<81.0.0' 'setuptools-rust>=1.9.0,<1.14'
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \
  pip install -e '.[runai]' --no-build-isolation
```

*(Pinning `VLLM_PRECOMPILED_WHEEL_COMMIT` matches the upstream vLLM base commit directly without fetching upstream git history or drifting to a newer nightly ABI. If you need a full source build on Hopper, install `requirements/build/cuda.txt` and build with `TORCH_CUDA_ARCH_LIST="9.0"`.)*

---

## Serve the models

Both checkpoints auto-detect their quantization scheme from `params.json` and safetensors headers — no `--quantization` flag is needed.

### Mistral 5 Nano (1× GPU)

```bash
vllm serve ./mistral-5-nano-mxfp4 \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  --enable-auto-tool-choice \
  --max-model-len 1048576
```

### Mistral 5 Flash (4× Blackwell or 4× H200)

Adjust `--tensor-parallel-size` to your setup (`2` on 2× B200/B300, `4` on 4× B200/GB200/B300/GB300/H200, or `8` on 8× H100):

```bash
vllm serve ./mistral-5-flash-mxfp4 \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format runai_streamer \
  --model-loader-extra-config '{"distributed": true}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  --enable-auto-tool-choice \
  --tensor-parallel-size 4 \
  --max-model-len 1048576
```

> [!TIP]
> `--load-format runai_streamer` with `'{"distributed": true}'` speeds up multi-GPU checkpoint loading. If you did not install the `[runai]` extra, replace those two flags with `--load-format mistral`.

### Serving notes

- **Auto-detected quantization:** vLLM automatically selects `mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts` for Nano (MXFP8 trunk + MXFP4 routed experts) and `mistral_bf16_mxfp4_mxfp8_routed_experts` for Flash (BF16 trunk + MXFP4 routed experts).
- **KV cache:** defaults to `fp8_ds_mla` (`block_size=64`) for both models to halve KV-cache memory and maximize throughput. Pass `--kv-cache-dtype bfloat16` if you prefer full-precision KV cache.
- **1M context window:** at `--max-model-len 1048576`, 1× GB300 holds KV cache for ~27 concurrent full-length Nano requests, and 4× GB300 hold ~19 full-length Flash requests. Lower `--max-model-len` to free memory for higher concurrency (especially on 80 GB H100s). If you serve past a checkpoint's recorded `max_position_embeddings`, prefix the command with `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`.
- **Multi-token prediction (MTP):** 3 speculative tokens are built into both checkpoints and recommended for lower latency.
- **Reasoning & tool parsing:** `--reasoning-parser mistral` extracts `[THINK]...[/THINK]` traces into `message.reasoning` (omit it to keep reasoning inline inside `message.content`). `--tool-call-parser mistral --enable-auto-tool-choice` enables native OpenAI tool calling.
- **Expected startup logs:** `Error parsing config ... model_type` lines during startup are harmless — vLLM logs them before falling back to `params.json`.

The server listens on `http://localhost:8000` by default.

---

## Query the server

The server exposes an OpenAI-compatible API. The model ID is the path passed to `vllm serve` unless you set `--served-model-name`.

> [!NOTE]
> **Recommended sampling:** `temperature=1.0`, `top_p=1.0`, `min_p=0.005`. Lower `top_p` values such as `0.95` increase the chance of endless generations. `temperature` and `top_p` are already the server defaults; `min_p` is not, so pass it with each request, as in the examples below.
> **`reasoning_effort`:** accepts `"low"`, `"high"`, and `"max"` (defaults to `"low"` when omitted).

### Quick `curl` check

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./mistral-5-nano-mxfp4",
    "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
    "reasoning_effort": "high",
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005
  }'
```

<details>
<summary><strong>Python (OpenAI SDK) — Reasoning</strong></summary>

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
model = client.models.list().data[0].id

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "How many primes are there below 100?"}],
    extra_body={"reasoning_effort": "high", "min_p": 0.005},  # effort: "low", "high", or "max"
    temperature=1.0,
    top_p=1.0,
)

print("REASONING:\n", response.choices[0].message.reasoning)
print("CONTENT:\n", response.choices[0].message.content)
```

</details>

<details>
<summary><strong>Vision (Pixtral vision encoder)</strong></summary>

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./mistral-5-nano-mxfp4",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
      ]
    }],
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005
  }'
```

</details>

<details>
<summary><strong>Tool calling (Python OpenAI SDK)</strong></summary>

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
model = client.models.list().data[0].id

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
    tools=tools,
    tool_choice="auto",
    temperature=1.0,
    top_p=1.0,
    extra_body={"min_p": 0.005},
)

print(response.choices[0].message.tool_calls)
```

</details>

---

## Reference results

Indicative scores measured with this repository on GB300 (tensor parallelism only, `temperature=1.0`, `top_p=0.95` prior to the `top_p=1.0` recommendation, `reasoning_effort="high"`, MTP with 3 speculative tokens). Because this evaluation harness differs from Mistral's official benchmark pipeline, expect small variations.

| Model | GSM8K (`avg@4`) | AIME25 (`avg@8`) | AIME24 (`avg@8`) |
| --- | :---: | :---: | :---: |
| **Mistral 5 Nano** | 97.0 | 94.2 | 96.7 |
| **Mistral 5 Flash** | 97.6 | 93.8 | 99.2 |

---

## Known limitations

- **Tensor parallelism only:** decode-context, data, and expert parallelism have not been validated with these models yet.
- **Ongoing performance tuning:** Blackwell gets peak throughput from source-built FlashMLA SM100 + CuTe-DSL W4A8 kernels; Hopper runs via Humming + Triton kernels and optimization is ongoing.

---

## License

This fork, like upstream [vLLM](https://github.com/vllm-project/vllm), is licensed under the Apache License 2.0. See [LICENSE](LICENSE).
