# Lead 4 — Closed loop and chunked prefill

Spark B, GB10, localhost 18022, 16G KV, MTP depth one, 16 sequences. Two consecutive nc_opt_bench calls per server. Repeat prefill can reuse prefixes. Compare first runs for prefill. The mixed first/repeat average is descriptive only. MTP is accepted drafts divided by drafts.

|Configuration|Run|c1 tok/s|c8 tok/s|Prefill tok/s|c1 TTFT ms|c8 TTFT ms|c1 MTP|c8 MTP|
|---|---|---|---|---|---|---|---|---|
|batch8192|1|81.91|300.23|3861.8|94.5|276.1|0.554|0.5679|
|batch8192|2|81.7|300.41|15343.3|92.4|269.4|0.5493|0.5687|
|batch512|1|78.06|294.41|2106.6|91.8|285.6|0.4769|0.5497|
|batch512|2|79.45|298.72|11445.7|92.6|275.4|0.5029|0.5708|

Each speed cell gives mean / absolute spread. Deltas are candidate minus reference means in tok/s.

|Configuration|c1|c8|Prefill|Δ c1|Δ c8|
|---|---|---|---|---|---|
|batch8192|81.805 / 0.21|300.32 / 0.18|9602.55 / 11481.5|0.000|0.00|
|batch512|78.755 / 1.39|296.565 / 4.31|6776.15 / 9339.1|-3.050|-3.755|

A speed verdict applies only to the named concurrency. Its mean must beat the reference by both 2% and the full reference spread, with GSM8K ≥291 and Needle 35K PASS. Two runs cannot establish statistical significance. Greedy matches count identical completion ID sequences at temperature 0, seed 0, low effort and a 256-token limit.

|Configuration|GSM8K /300|Needle 35K|Greedy vs reference|Speed verdict|
|---|---|---|---|---|
|batch8192|291|PASS|Reference|Reference|
|batch512|292|PASS|NOT MEASURED|REJECT|

The 8192 quality scores are from the Lead 2 production reference. The 512 configuration started with all other arguments unchanged. REJECT for speed. It lowered p99 stalls but raised p95 and reduced first-run prefill throughput.

## Mixed load

Four concurrent greedy completions of 768 tokens each, ignoring EOS. After all streams started, three serial 16,384-token cold prompts arrived with a one-second pause before each. Each requested one output token. All four streams spanned the load. Client time uses a monotonic clock, with co-delivered token IDs assigned the same timestamp. Percentiles pool 3,068 gaps per run including zero gaps. These measure client delivery, not individual GPU steps.

|Batch limit|Run|Median ms|p95 ms|p99 ms|Max ms|
|---|---|---|---|---|---|
|8192|1|21.8454305013438|33.39716360078456|1046.9250451217886|2217.0273199990334|
|8192|2|22.5019984991377|32.90923514996393|1043.729244920578|1951.8402989997412|
|512|1|21.561360999839962|139.53364780027186|150.47235691246897|264.2863130022306|
|512|2|21.564577000390273|138.550836450122|149.8116054392085|154.41582299899892|

## Closed loop at 8192

Tony's staged bench_sweep.py, supplied documents, unique cache salts, 30 prompts per worker, temperature 0, effort low and cap 600. Tony's supplied figures of 60/126/168/220 aggregate tok/s are cross-system context only. This workload characterizes the reference and has no candidate verdict.

|C|Run|Requests|Errors|Wall tok/s|Steady tok/s|Median stream tok/s|Median TTFT s|p90 TTFT s|MTP rate|Mean length|
|---|---|---|---|---|---|---|---|---|---|---|
|1|1|30|0|82.0|82.0|90.6|0.1275|0.3994000000000005|0.645|1.645|
|1|2|30|0|84.26|84.26|91.02000000000001|0.1185|0.18490000000000015|0.643|1.643|
|4|1|120|0|204.29|205.48|55.685|0.1805|0.3442|0.644|1.644|
|4|2|120|0|201.86|204.77|55.31|0.1795|0.342|0.641|1.641|
|8|1|240|0|286.67|289.47|38.555|0.225|0.543|0.639|1.639|
|8|2|240|0|286.15|289.71|38.925|0.225|0.39869999999999944|0.645|1.645|
|16|1|480|0|313.37|314.58|20.74|0.353|0.82|0.64|1.64|
|16|2|480|0|312.89|314.88|20.715|0.348|0.8233|0.641|1.641|

|C|Wall mean tok/s|Spread|
|---|---|---|
|1|83.13|2.26|
|4|203.075|2.43|
|8|286.41|0.52|
|16|313.13|0.48|

### Category medians

|C|Run|Category|Decode tok/s|TTFT s|First answer s|Tokens|
|---|---|---|---|---|---|---|
|1|1|coding|91.52|0.128|3.082|305|
|1|1|reasoning|87.72|0.127|0.839|72|
|1|1|json|93.81|0.12|0.813|92|
|1|1|html|96.15|0.134|0.961|199|
|1|1|prose|88.04|0.104|3.655|452|
|1|1|narrative|84.84|0.111|4.025|600|
|1|1|summary|88.6|0.718|6.369|600|
|1|1|format|93.44|0.106|1.047|93|
|1|1|sql|86.28|0.262|2.2729999999999997|267|
|1|1|math|93.89|0.131|1.053|147|
|1|2|coding|91.44|0.114|2.477|314|
|1|2|reasoning|88.97|0.108|0.949|74|
|1|2|json|91.48|0.122|0.789|92|
|1|2|html|95.02|0.122|1.055|238|
|1|2|prose|85.61|0.103|3.997|479|
|1|2|narrative|81.98|0.111|None|600|
|1|2|summary|90.51|0.603|4.976|600|
|1|2|format|93.14|0.108|1.05|93|
|1|2|sql|85.97|0.172|1.9569999999999999|222|
|1|2|math|94.46|0.126|1.214|145|
|4|1|coding|54.945|0.179|4.274|309.5|
|4|1|reasoning|57.06999999999999|0.1705|1.431|73.5|
|4|1|json|57.91|0.184|1.2635|92.0|
|4|1|html|58.355000000000004|0.181|1.831|237.5|
|4|1|prose|52.485|0.165|6.739|502.0|
|4|1|narrative|50.43|0.172|6.744|600.0|
|4|1|summary|55.295|0.676|9.934|600.0|
|4|1|format|56.739999999999995|0.17149999999999999|1.6895|93.0|
|4|1|sql|52.84|0.2275|3.173|217.0|
|4|1|math|59.015|0.181|1.7185000000000001|137.5|
|4|2|coding|52.985|0.1735|3.7824999999999998|292.0|
|4|2|reasoning|56.64|0.173|1.3295|72.5|
|4|2|json|56.665|0.1785|1.2555|92.0|
|4|2|html|59.345|0.18|1.7145000000000001|234.0|
|4|2|prose|53.1|0.1635|7.3995|517.5|
|4|2|narrative|50.04|0.1695|7.255|600.0|
|4|2|summary|55.35|0.675|8.073|600.0|
|4|2|format|58.965|0.179|1.7565|93.0|
|4|2|sql|52.31|0.226|3.024|225.0|
|4|2|math|58.765|0.1825|1.911|155.0|
|8|1|coding|38.85|0.2195|5.585|312.5|
|8|1|reasoning|39.735|0.225|2.229|74.0|
|8|1|json|41.105000000000004|0.2245|1.721|92.0|
|8|1|html|40.725|0.2245|2.266|232.0|
|8|1|prose|36.864999999999995|0.211|9.791|500.0|
|8|1|narrative|35.43|0.216|8.9405|600.0|
|8|1|summary|37.295|0.716|12.158|600.0|
|8|1|format|39.935|0.218|2.385|93.0|
|8|1|sql|37.545|0.27|4.588|233.0|
|8|1|math|40.55|0.2265|2.715|138.5|
|8|2|coding|38.85|0.2185|6.109999999999999|317.0|
|8|2|reasoning|40.245000000000005|0.226|2.3594999999999997|74.0|
|8|2|json|42.135|0.223|1.7035|92.0|
|8|2|html|41.165|0.227|2.21|229.5|
|8|2|prose|36.18|0.2095|9.963000000000001|469.5|
|8|2|narrative|35.980000000000004|0.2165|10.714|600.0|
|8|2|summary|37.095|0.716|12.338|600.0|
|8|2|format|40.435|0.213|2.3315|93.0|
|8|2|sql|36.695|0.27|4.327|222.0|
|8|2|math|40.19|0.225|2.5140000000000002|138.5|
|16|1|coding|20.950000000000003|0.34450000000000003|9.861|301.5|
|16|1|reasoning|20.95|0.316|3.712|74.0|
|16|1|json|21.865000000000002|0.349|3.0949999999999998|92.0|
|16|1|html|22.195|0.351|4.2015|228.0|
|16|1|prose|20.185|0.3375|17.871|493.0|
|16|1|narrative|18.9|0.338|19.433|600.0|
|16|1|summary|20.68|0.8254999999999999|21.39|597.5|
|16|1|format|21.64|0.338|4.7445|94.0|
|16|1|sql|19.770000000000003|0.388|8.2045|220.0|
|16|1|math|22.009999999999998|0.3525|5.085|123.0|
|16|2|coding|20.759999999999998|0.345|10.842500000000001|318.5|
|16|2|reasoning|21.29|0.3175|3.777|74.0|
|16|2|json|22.075000000000003|0.3475|3.1390000000000002|92.0|
|16|2|html|21.95|0.3505|4.2135|230.0|
|16|2|prose|19.994999999999997|0.3335|19.266|514.0|
|16|2|narrative|19.12|0.338|19.943|600.0|
|16|2|summary|20.634999999999998|0.8374999999999999|22.113|594.5|
|16|2|format|21.535|0.3445|4.2415|91.0|
|16|2|sql|19.725|0.3905|8.3885|224.0|
|16|2|math|21.91|0.349|4.945|123.0|
