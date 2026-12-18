# L9 long MTP distillation evaluation

**REJECT ep1.** Both throughput gains fell within the measured spread.
GSM8K scored 289/300 and 292/300 on ep1, straddling the 291 cutoff.
Baseline and ep1 passed Needle 35K. Greedy completion token IDs matched on
2/10 prompts.

## Setup

Spark B (gx10-2536), NVIDIA GB10. Both arms used serving code from
`lead/L9-long` at `ece9d20dabb78e71d545a0d6d9cb0d8fa35afc0e` and the restored
production venv (Python 3.12.3). This retains the deployed Python runtime for the
comparison. The baseline had `VLLM_ML5_MTP_DISTILL_CKPT` unset. ep1 set it to
`$B/l9-long/mtp_distilled_long.ep1.safetensors`. The loader overlays MTP tensors
before online quantization. The evaluation used the existing checkpoint,
SHA-256 `699d5cd7826002f3293d38cdb28b38c30a60667bf2ac7c7d58f609d5392b9beb`.

The production reference was `0cb63284b627297249f0a27569e46c12399a8f26`. The
serving-source diff from that revision was confined to the optional overlay
and its environment registration in `mtp.py` and `envs.py`. Baseline logs
confirmed one-token MTP, the 32K shortlist, Humming INT4 group size 32,
SM121 Humming tuning level 2, and fp3 with the configured protected layers.
Row slicing, GDP fusions, sparse W2 and adaptive top-k were verified in the
supplied stack environment. The running baseline and ep1 processes had all
29 stack flag values checked against that environment. The baseline was
measured on the worktree during this session.

```bash
B=$HOME/.cache/spark-bench-grok/nemochonk
source "$B/l9-long/eval/l9long_env.sh"
export PYTHONPATH="$B/worktrees/l9-long"
"$B/venv/bin/vllm" serve "$HOME/.cache/spark-bench-grok/hf/nemochonk-nano" \
  --served-model-name spark nemochonk-nano --host 127.0.0.1 --port 18022 \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 262144 --max-num-seqs 16 --max-num-batched-tokens 8192 \
  --mm-encoder-attn-backend TORCH_SDPA --kv-cache-memory-bytes 16G \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

Each ep1 launch recorded this overlay. The 17 replaced tensors account for
all tensors in the ep1 checkpoint.

```text
ep1-1  (EngineCore pid=19029) INFO 12-18 18:28:45 [mtp.py:85] Overrode 17 ML5 MTP tensors from /home/hanane/.cache/spark-bench-grok/nemochonk/l9-long/mtp_distilled_long.ep1.safetensors
ep1-2  (EngineCore pid=23590) INFO 12-18 18:36:50 [mtp.py:85] Overrode 17 ML5 MTP tensors from /home/hanane/.cache/spark-bench-grok/nemochonk/l9-long/mtp_distilled_long.ep1.safetensors
ep1-repeat  (EngineCore pid=24998) INFO 12-18 18:39:31 [mtp.py:85] Overrode 17 ML5 MTP tensors from /home/hanane/.cache/spark-bench-grok/nemochonk/l9-long/mtp_distilled_long.ep1.safetensors
```

## Collection and training

| Split | Files | Captured tokens |
| --- | ---: | ---: |
| Train | 3,739 | 1,847,682 |
| Held out | 311 | 152,360 |
| Sanity replay | 4 | 1,916 |

Training used learning rate 2e-5, batch size 4, and a two-epoch schedule.
The run saved ep1 and stopped during epoch 2. Step-zero agreement with
the served draft was 1,873/1,912 positions (97.96%).

| Validation epoch | Scored tokens | Loss/token | Full-vocabulary top-1 fraction | Shortlist top-1 fraction |
| --- | ---: | ---: | ---: | ---: |
| 0 | 152,049 | 2.3568053040647956 | 0.5402468940933515 | 0.47996369591381727 |
| 1 | 152,049 | 1.4394116785159528 | 0.6411288466218127 | 0.5646534998585983 |

Held-out shortlist top-1 agreement against the teacher is the offline
acceptance proxy. Online acceptance below is accepted draft tokens divided
by proposed draft tokens.

## Throughput and latency

Runs are in execution order. Each repetition started a fresh server and
used the restored `nc_opt_bench.py` and its warmup. Raw values are reproduced
at the benchmark's emitted precision. TTFT is the median across prompts.

| Run | c1 tok/s | c1 TTFT (ms) | c1 acceptance | c8 tok/s | c8 TTFT (ms) | c8 acceptance | Prefill tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline-1 | 82.34 | 96.1 | 0.5408 | 301.93 | 492.2 | 0.5842 | 3814.7 |
| ep1-1 | 81.46 | 96.8 | 0.5353 | 305.41 | 375.6 | 0.5916 | 2943.8 |
| baseline-2 | 80.25 | 91.4 | 0.5133 | 295.07 | 377.2 | 0.5636 | 3632.4 |
| ep1-2 | 82.15 | 94.1 | 0.5502 | 304.48 | 382.5 | 0.6011 | 3472.0 |

| Metric | Baseline mean | Baseline spread | ep1 mean | ep1 spread |
| --- | --- | --- | --- | --- |
| c1 tok/s | 81.295 | 2.09 | 81.805 | 0.69 |
| c1 TTFT (ms) | 93.75 | 4.7 | 95.45 | 2.7 |
| c1 acceptance | 0.52705 | 0.0275 | 0.54275 | 0.0149 |
| c8 tok/s | 298.50 | 6.86 | 304.945 | 0.93 |
| c8 TTFT (ms) | 434.7 | 115.0 | 379.05 | 6.9 |
| c8 acceptance | 0.5739 | 0.0206 | 0.59635 | 0.0095 |
| Prefill tok/s | 3723.55 | 182.3 | 3207.9 | 528.2 |

Spread is maximum minus minimum across repeats. Acceptance is a fraction.
Prefill prompts include the run label in each paragraph. Their input token
counts and time to first token are recorded below. Server logs show some
Triton JIT compilation during inference despite the supplied warmup.

| Run | Prefill input tokens | Prefill TTFT (ms) | c1 MTP drafts | c8 MTP drafts |
| --- | --- | --- | --- | --- |
| baseline-1 | 6295 | 1650.2 | 662 | 1289 |
| ep1-1 | 6295 | 2138.4 | 665 | 1283 |
| baseline-2 | 6295 | 1733.0 | 676 | 1306 |
| ep1-2 | 6295 | 1813.1 | 658 | 1276 |

The throughput gate required both c1 and c8 mean gains to exceed 2% and the
larger within-arm relative spread (spread divided by that arm's mean).
The percentages below are displayed to six decimal places. The gate uses
the underlying ratios. Prefill was measured as a separate outcome.

| Metric | Mean gain (%) | Larger relative spread (%) | Gate |
| --- | --- | --- | --- |
| c1 tok/s | 0.627345 | 2.570884 | fail |
| c8 tok/s | 2.159129 | 2.298157 | fail |

## Quality

GSM8K used the restored 300-item set with low reasoning effort, temperature
0, and concurrency 8. Needle used the restored 35K script at depth 0.5.
The candidate quality gates were at least 291 correct on GSM8K and a
Needle pass. The candidate quality checks were repeated because its first
GSM8K score was two correct answers below the threshold. For acceptance,
each candidate quality run had to clear both gates.

| Run | Correct | Total | GSM8K fraction | GSM8K wall (s) | Needle prompt tokens | Depth | Needle wall (s) | Needle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline-1 | 293 | 300 | 0.9766666666666667 | 120.8 | 35152 | 0.5 | 9.9 | PASS |
| ep1-1 | 289 | 300 | 0.9633333333333334 | 122.2 | 35152 | 0.5 | 9.4 | PASS |
| ep1-repeat | 292 | 300 | 0.9733333333333334 | 123.6 | 35152 | 0.5 | 12.4 | PASS |

The same 10 English and French chat, code, math, and translation prompts
were sent sequentially to each arm at temperature 0 with seed 0. Equality
was checked on the API's returned completion token IDs. Visible answer
text matched on 4/10 prompts. The two ep1 launches
used for quality checks matched each other on 0/10
greedy outputs. The quality-only ep1 launch skipped the throughput benchmark
before sending the prompts, so this within-arm comparison had a different
warmup history. The cause of the cross-arm token differences remains unresolved.

| Prompt | Baseline tokens | ep1 tokens | First differing index (0-based) |
| --- | --- | --- | --- |
| 1 | 156 | 156 | identical |
| 2 | 215 | 250 | 5 |
| 3 | 256 | 256 | 3 |
| 4 | 256 | 256 | 57 |
| 5 | 256 | 256 | 45 |
| 6 | 256 | 256 | 78 |
| 7 | 181 | 181 | 56 |
| 8 | 132 | 108 | 35 |
| 9 | 256 | 256 | 55 |
| 10 | 132 | 132 | identical |

## Memory

Host sampling read `MemAvailable`, `SwapTotal`, and `SwapFree` from
`/proc/meminfo` about once per second from before startup through teardown.
All values below are KiB.

| Run | Samples | Min available RAM | Swap capacity | Swap used at start | Min swap used | Peak swap used | Swap used at end |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline-1 | 316 | 13319064 | 16777212 | 203388 | 203160 | 294316 | 294280 |
| ep1-1 | 327 | 15131996 | 16777212 | 294280 | 294264 | 2963032 | 1397296 |
| baseline-2 | 158 | 16491168 | 16777212 | 362836 | 362704 | 371448 | 371228 |
| ep1-2 | 162 | 16153088 | 16777212 | 371228 | 371224 | 404004 | 403960 |
| ep1-repeat | 298 | 15785156 | 16777212 | 396432 | 395924 | 2189960 | 810568 |

## Artifacts

The evaluation directory is `$B/l9-long/eval/session-ece9d20`. It contains
the server logs, benchmark JSON, per-item GSM8K JSON, Needle logs, both
greedy response JSON files with prompt text and completion token IDs,
and memory samples. The standalone report includes the full flag set.
The script changes were checked with Python compilation and pre-commit.
Repository-wide `ty` and dead-code checks reported issues outside the
two scripts. The remaining applicable hooks passed. All five evaluation
servers were stopped. Port 18022 had no listener and GPU process enumeration
was empty after teardown. Git commits use a local Codex
identity because the checkout had no configured commit identity.
