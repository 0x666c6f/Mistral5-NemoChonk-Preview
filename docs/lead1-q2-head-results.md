# Lead 1 — Q2 screen and INT4-g32 rescore

Spark B, GB10, localhost 18022, 16G KV, MTP depth one, 16 sequences. Two consecutive nc_opt_bench calls per server. Repeat prefill can reuse prefixes. Compare first runs for prefill. The mixed first/repeat average is descriptive only. MTP is accepted drafts divided by drafts.

|Configuration|Run|c1 tok/s|c8 tok/s|Prefill tok/s|c1 TTFT ms|c8 TTFT ms|c1 MTP|c8 MTP|
|---|---|---|---|---|---|---|---|---|
|qbase-1|1|81.03|290.46|3464.9|92.4|387.6|0.5307|0.556|
|qbase-1|2|79.8|300.14|13086.1|90.6|277.4|0.5111|0.5561|
|single-1|1|83.71|296.45|3269.9|92.3|395.1|0.5307|0.556|
|single-1|2|82.56|299.73|13385.4|93.4|277.5|0.5066|0.5502|
|dual-1|1|82.64|296.9|3670.8|91.3|389.3|0.4942|0.5631|
|dual-1|2|84.74|301.75|13781.9|92.9|273.1|0.5431|0.5684|

Each speed cell gives mean / absolute spread. Deltas are candidate minus reference means in tok/s.

|Configuration|c1|c8|Prefill|Δ c1|Δ c8|
|---|---|---|---|---|---|
|qbase-1|80.415 / 1.23|295.30 / 9.68|8275.5 / 9621.2|0.000|0.00|
|single-1|83.135 / 1.15|298.09 / 3.28|8327.65 / 10115.5|2.720|2.79|
|dual-1|83.69 / 2.10|299.325 / 4.85|8726.35 / 10111.1|3.275|4.025|

A speed verdict applies only to the named concurrency. Its mean must beat the reference by both 2% and the full reference spread, with GSM8K ≥291 and Needle 35K PASS. Two runs cannot establish statistical significance. Greedy matches count identical completion ID sequences at temperature 0, seed 0, low effort and a 256-token limit.

|Configuration|GSM8K /300|Needle 35K|Greedy vs reference|Speed verdict|
|---|---|---|---|---|
|qbase-1|292|PASS|Reference|Reference|
|single-1|292|PASS|1/10|ACCEPT c1|
|dual-1|291|PASS|1/10|ACCEPT c1|

The baseline left VLLM_ML5_Q2_HEAD unset. The candidate runs used q2-head-int4-g64-v1.pt built by tools/ml5_q2_head_bench.py, CAP 512 and AUDIT 0 for speed. Both speed logs confirmed the Q2 weights loaded. Only eligible pure decode batches of up to eight rows use the screen. Prefills and unsupported requests retain the full head. A missing DeepGEMM package prevented the first baseline launch. The retry used the existing local build.

Commit 7298bc0 adds VLLM_ML5_Q2_HEAD_DUAL=1. Single uses margin 10.0. Dual takes the sorted approximate top 512 per row. If rank 16 (one-based) is strictly below best minus 3.5, it uses 7.5 nats, otherwise 3.5. Both keep finite top 16 and additional scores at or above the selected cutoff within the cap. The decision is fused into Triton scatter. The CUDA screen is unchanged.

## Audit

|Mode|Positions|Argmax misses|Required-set miss positions|Max absolute rescore difference|Max required rank|Max required gap|
|---|---|---|---|---|---|---|
|single-extra-audit|2048|0|1|0.125|1508|8.756950378417969|
|dual-audit|2048|0|41|0.125|2544|8.60932445526123|

AUDIT 2048 compares to full INT4. A position misses the required set if any finite exact score within ln(200) + 0.125 of best is absent. The initial single audit did not reach the logging threshold. The extended single and dual audits used the same greedy suite before the benchmark. These are separate from speed runs. Audit mode falls back after a failed audit. AUDIT 0 does not provide that protection. Neither variant preserves the entire required set. Prefer single over dual for its lower observed miss count. The c1 verdict does not imply sampling equivalence. Even the two unmodified production runs in Lead 2 matched only 1/10 token sequences.

## Kernel timing

The supplied standalone script times Q2 only. The paired test used a temporary instrumented copy during the extended audit, running the loaded Humming head via layer.quant_method.apply and Q2 rescore including screening with margin 10.0 on matching random BF16 inputs, 10 warmups and 50 CUDA-event iterations. All times are milliseconds. No timing hooks were used in speed runs.

|Rows|Full INT4|Q2 plus rescore|
|---|---|---|
|1|2.006438446044922|1.3562066650390625|
|2|1.9936408996582031|1.377535400390625|
|4|2.01061767578125|1.3701478576660155|
|8|2.0269056701660157|1.4501408386230468|

Standalone output on synthetic hidden states follows. Its min_p_misses counts individual omitted tokens on random inputs, distinct from audit positions on actual requests.

```
rows=1: screen=1.270ms  screen+rescore=1.356ms  rescore_overhead=0.086ms  argmax_ok=True  min_p_misses=261632  max_abs_diff=0.000000
rows=2: screen=1.258ms  screen+rescore=1.365ms  rescore_overhead=0.107ms  argmax_ok=True  min_p_misses=523264  max_abs_diff=0.000000
rows=4: screen=1.265ms  screen+rescore=1.375ms  rescore_overhead=0.111ms  argmax_ok=True  min_p_misses=1046528  max_abs_diff=0.000000
rows=8: screen=1.288ms  screen+rescore=1.494ms  rescore_overhead=0.206ms  argmax_ok=True  min_p_misses=2093056  max_abs_diff=0.000000
```
