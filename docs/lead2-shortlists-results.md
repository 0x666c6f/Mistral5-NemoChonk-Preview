# Lead 2 — Draft shortlists

Spark B, GB10, localhost 18022, 16G KV, MTP depth one, 16 sequences. Two consecutive nc_opt_bench calls per server. Repeat prefill can reuse prefixes. Compare first runs for prefill. The mixed first/repeat average is descriptive only. MTP is accepted drafts divided by drafts.

|Configuration|Run|c1 tok/s|c8 tok/s|Prefill tok/s|c1 TTFT ms|c8 TTFT ms|c1 MTP|c8 MTP|
|---|---|---|---|---|---|---|---|---|
|baseline-1|1|77.74|287.7|3774.9|90.7|487.4|0.4876|0.5454|
|baseline-1|2|79.83|292.29|14014.4|96.2|362.3|0.5353|0.5635|
|sojufx_32k|1|77.53|290.24|3511.5|98.5|375.0|0.4956|0.566|
|sojufx_32k|2|78.57|294.48|33518.8|90.2|275.9|0.5074|0.5732|
|union_40704|1|80.33|292.91|3328.3|94.6|394.2|0.5485|0.5862|
|union_40704|2|81.21|303.98|13571.9|95.5|279.5|0.5636|0.5998|
|merged_32k|1|78.68|292.3|3806.1|92.1|382.5|0.4876|0.54|
|merged_32k|2|78.31|295.78|13667.4|91.5|276.8|0.4797|0.5404|
|first65536|1|80.55|294.0|3311.3|98.0|384.2|0.5478|0.5667|
|first65536|2|79.71|298.87|13216.8|91.8|284.1|0.5322|0.5684|

Each speed cell gives mean / absolute spread. Deltas are candidate minus reference means in tok/s.

|Configuration|c1|c8|Prefill|Δ c1|Δ c8|
|---|---|---|---|---|---|
|baseline-1|78.785 / 2.09|289.995 / 4.59|8894.65 / 10239.5|0.000|0.000|
|sojufx_32k|78.05 / 1.04|292.36 / 4.24|18515.15 / 30007.3|-0.735|2.365|
|union_40704|80.77 / 0.88|298.445 / 11.07|8450.1 / 10243.6|1.985|8.450|
|merged_32k|78.495 / 0.37|294.04 / 3.48|8736.75 / 9861.3|-0.290|4.045|
|first65536|80.13 / 0.84|296.435 / 4.87|8264.05 / 9905.5|1.345|6.440|

A speed verdict applies only to the named concurrency. Its mean must beat the reference by both 2% and the full reference spread, with GSM8K ≥291 and Needle 35K PASS. Two runs cannot establish statistical significance. Greedy matches count identical completion ID sequences at temperature 0, seed 0, low effort and a 256-token limit.

|Configuration|GSM8K /300|Needle 35K|Greedy vs reference|Speed verdict|
|---|---|---|---|---|
|baseline-1|291|PASS|Reference|Reference|
|sojufx_32k|NOT MEASURED|NOT MEASURED|NOT MEASURED|REJECT|
|union_40704|291|PASS|1/10|ACCEPT c8|
|merged_32k|NOT MEASURED|NOT MEASURED|NOT MEASURED|REJECT|
|first65536|292|PASS|1/10|ACCEPT c8|

Production 0cb6328 with the distillation checkpoint unset. Only VLLM_ML5_MTP_HEAD_SHORTLIST varied. The server quantization logs show draft head rows 32768, 32768, 40704, 32768 and 65536 respectively, each with width 3072. Paths come from the driver. The last list is IDs 0 through 65535 inclusive. Union ranked first by the equal-weight average of relative c1 and c8 means. Its c8 spread exceeded its mean gain. First65536 also passed the c8 speed threshold and received a separate quality run.

Greedy output invariance was not established. Repeating the original production shortlist on the later 8192 server gave 1/10 exact matches against the initial baseline. Differences cannot be attributed solely to draft selection. The later 8192 baseline also demonstrates drift across launches. Treat narrow wins as provisional.
