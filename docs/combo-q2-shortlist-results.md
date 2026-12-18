# Combo — Q2 single and draft shortlists

Spark B, GB10, 127.0.0.1:18022. One session in table order with a fresh server per configuration. 16G KV, MTP depth one, 262144 context, 16 sequences and 8192 batched tokens. l9long_env.sh with the distillation checkpoint unset. Each server ran nc_opt_bench twice consecutively before quality tests. Compare cold prefill on run 1. Run 2 can reuse prefixes. MTP is accepted drafts divided by drafts.

The reference left Q2 unset. Server logs confirmed 32768, 40704 and 65536 draft rows respectively and both candidates loaded q2-head-int4-g64-v1.pt in single mode with margin 10.0, cap 512 and audit disabled.

|Configuration|Run|c1 tok/s|c8 tok/s|Prefill tok/s|c1 TTFT ms|c8 TTFT ms|c1 MTP|c8 MTP|
|---|---|---|---|---|---|---|---|---|
|combo-ref|1|81.58|290.42|2054.3|90.9|396.3|0.5277|0.5372|
|combo-ref|2|81.48|296.33|8465.3|93.9|275.7|0.5262|0.5627|
|combo-q2-union|1|84.39|300.26|3563.7|93.4|389.4|0.547|0.5998|
|combo-q2-union|2|84.17|298.69|13609.1|90.5|276.5|0.5423|0.574|
|combo-q2-first65536|1|81.54|294.0|3707.6|95.9|499.8|0.5208|0.5911|
|combo-q2-first65536|2|82.81|296.54|99379.1|91.7|369.7|0.54|0.5627|

Decode speeds show mean / absolute spread in tok/s. Deltas compare means with combo-ref. Fractional percentages preserve the exact ratios.

|Configuration|Concurrency|Mean / spread|Δ tok/s|Δ %|Cold prefill tok/s|
|---|---|---|---|---|---|
|combo-ref|c1|81.53 / 0.10|0.00|0|2054.3|
|combo-ref|c8|293.375 / 5.91|0.000|0|2054.3|
|combo-q2-union|c1|84.28 / 0.22|2.75|27500/8153|3563.7|
|combo-q2-union|c8|299.475 / 1.57|6.100|4880/2347|3563.7|
|combo-q2-first65536|c1|82.175 / 1.27|0.645|6450/8153|3707.6|
|combo-q2-first65536|c8|295.27 / 2.54|1.895|1516/2347|3707.6|

Greedy matches require identical completion IDs across each prompt pair at temperature 0, seed 0, low effort and a 256-token limit. The separate audit ran two greedy suites followed by nc_opt_bench. Required-set misses count positions missing at least one required token.

|Configuration|GSM8K /300|Needle 35K|Greedy vs combo-ref|Audit positions|Argmax misses|Required-set misses|Max absolute rescore difference|
|---|---|---|---|---|---|---|---|
|combo-ref|294|PASS|10/10|—|—|—|—|
|combo-q2-union|293|PASS|1/10|2048|0|2|0.125|
|combo-q2-first65536|292|PASS|1/10|—|—|—|—|

## Verdict

**Recommend combo-q2-union for c1 and c8.** Acceptance requires GSM8K ≥291/300, a Needle pass and a mean gain strictly above both 2% of the reference mean and its full two-run spread.

|Concurrency|2% gain (tok/s)|Reference spread (tok/s)|Required mean (tok/s)|Union|First 65536|
|---|---|---|---|---|---|
|c1|1.6306|0.10|>83.1606|ACCEPT|REJECT|
|c8|5.8675|5.91|>299.285|ACCEPT|REJECT|

Union gained 2.75 tok/s at c1 and 6.10 tok/s at c8. Its c8 gain cleared the spread by only 0.19 tok/s. Two runs cannot establish statistical significance. First 65536 failed the speed rule at both levels.

The first union startup stopped before any requests because the runner checked for Q2 weights at readiness. The measured launch verified the draft size at startup and the lazily loaded weights after decode. No extra warmup requests preceded the measured runs.
Both candidates reproduced only 1/10 reference completions exactly. Union preserved the audited argmax at all 2048 positions but missed required tokens at two positions. The speed recommendation does not establish output equivalence.
