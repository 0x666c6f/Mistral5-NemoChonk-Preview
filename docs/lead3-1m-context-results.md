# Lead 3 — One-million-token context

Spark B, GB10, localhost 18022, 16G KV, MTP depth one, 16 sequences. Two consecutive nc_opt_bench calls per server. Repeat prefill can reuse prefixes. Compare first runs for prefill. The mixed first/repeat average is descriptive only. MTP is accepted drafts divided by drafts.

|Configuration|Run|c1 tok/s|c8 tok/s|Prefill tok/s|c1 TTFT ms|c8 TTFT ms|c1 MTP|c8 MTP|
|---|---|---|---|---|---|---|---|---|
|baseline-1|1|77.74|287.7|3774.9|90.7|487.4|0.4876|0.5454|
|baseline-1|2|79.83|292.29|14014.4|96.2|362.3|0.5353|0.5635|
|ctx|1|79.18|285.54|3871.9|96.2|395.2|0.5299|0.5532|
|ctx|2|81.83|293.1|14296.1|91.7|275.1|0.5708|0.5438|

Each speed cell gives mean / absolute spread. Deltas are candidate minus reference means in tok/s.

|Configuration|c1|c8|Prefill|Δ c1|Δ c8|
|---|---|---|---|---|---|
|baseline-1|78.785 / 2.09|289.995 / 4.59|8894.65 / 10239.5|0.000|0.000|
|ctx|80.505 / 2.65|289.32 / 7.56|9084.0 / 10424.2|1.720|-0.675|

A speed verdict applies only to the named concurrency. Its mean must beat the reference by both 2% and the full reference spread, with GSM8K ≥291 and Needle 35K PASS. Two runs cannot establish statistical significance. Greedy matches count identical completion ID sequences at temperature 0, seed 0, low effort and a 256-token limit.

|Configuration|GSM8K /300|Needle 35K|Greedy vs reference|Speed verdict|
|---|---|---|---|---|
|baseline-1|291|PASS|Reference|Reference|
|ctx|294|PASS|NOT MEASURED|REJECT|

Production code 0cb6328. Startup succeeded at 1,048,576 vs 262,144 tokens. vLLM reported 2,833,412 GPU KV tokens and maximum concurrency 2.70x. Both retrieval tests passed. The 35,152-token request took 13.3 s. The longer request used depth 0.499, reached TTFT 764.52 s and finished in 765.53 s at 1,047,988 tokens. Peak reported KV fraction was 0.36891054030115145. Retrieval capability verified at this depth. This single test gives no assurance at other depths or under concurrent long requests.

|Cold target|Actual tokens|Wall s|TTFT s|tok/s|Min available MiB|
|---|---|---|---|---|---|
|131072|131111|39.32|None|3334.5|14939|
|524288|524282|252.44|None|2076.9|13956|

One-second /proc/meminfo samples. Startup ends at the logged API launch second (21:51:49 CET). Needle covers the full script including prompt construction. Swap figures are system-wide used KiB.

|Phase|Min available KiB|Initial swap KiB|Peak swap KiB|Final swap KiB|
|---|---|---|---|---|
|Startup|18885100|697432|7852844|3554936|
|1M Needle|12611556|3552620|3552620|3549792|
