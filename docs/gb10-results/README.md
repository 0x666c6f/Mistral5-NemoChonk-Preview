# GB10 benchmark results

Sanitized raw outputs behind the numbers in the top-level README (host names and local paths removed).

- `pass3_mix_int4_g32_mtp1.json`, `pass3_mix_8bit_fp8head_mtp1.json`: Pass 3 mix on our suite (`nc_opt_bench.py`, MTP=1).
- `greedy_mtp3_comparison.json`: runs of tonyd2wild's `bench_categories_mistral.py` (24 prompts, temperature 0, MTP=3 and MTP=1) next to their published results.
- `tensorfold_nemochonk_bench.json`: TensorFold `feat/mistral5` on our suite and on the protocol published by dkpeall.
