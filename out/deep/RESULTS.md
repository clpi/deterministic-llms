# Pretrained nonlinear reconfiguration results

All columns cover 16 passages with 64 held-out targets each. Lower loss is better.
Seconds include selection and scoring. Concurrent CPU jobs shared this host.
Use the paired replay measurements and layer counts for the execution comparison.
See [protocol and limits](../../docs/DEEP_RECONFIGURATION.md).

## pythia-70m

|Method|NLL|Perplexity|Correct / 1024|Seconds|
|---|---:|---:|---:|---:|
|frozen|4.31261|74.635|281|3.21|
|temperature|4.32871|75.846|281|11.51|
|activation_gradient|4.31060|74.485|282|18.38|
|joint_gradient|4.31489|74.805|283|18.71|
|joint_pattern|4.31469|74.790|283|12.88|
|joint_hybrid|4.31256|74.631|283|18.00|
|unigram_cache|4.32710|75.724|282|4.35|
|lora_last_projection|4.31177|74.573|278|14.50|
|soft_prompt|4.30550|74.106|275|16.69|
|profiled_joint|4.32926|75.888|283|24.10|
|robust_profiled_joint|4.32874|75.849|280|23.83|
|deep_only|4.31261|74.635|281|21.14|
|deep_predictive|4.27954|72.208|274|42.54|
|predictive_only|4.27954|72.208|274|17.71|
|suffix_cache|4.32686|75.706|282|5.29|
|neural_cache|4.32332|75.439|282|6.05|
|response_only|4.31253|74.629|281|15.89|
|response_predictive|4.27949|72.203|274|19.76|

The guard admitted edits on 0/16 passages. All 144 prefix logits tensors
matched full replay. Layer calls fell from 864 to 448. Cold and shared runs took
20.33 and 17.45 seconds. Median paired speed ratio was 1.12×.
Cold enumeration confirmed the constructed guarded minimum of 64 ticks
and a minimum total displacement of 256 ticks for a two-step schedule.

Paired loss differences with descriptive 95% intervals follow. Negative favors the first method.

|First|Second|Difference|Interval|Passage wins|
|---|---|---:|---:|---:|
|deep_only|frozen|-0.00000|[-0.00000, +0.00000]|8/16|
|response_only|frozen|-0.00008|[-0.00038, +0.00012]|7/16|
|deep_predictive|predictive_only|+0.00000|[+0.00000, +0.00000]|0/16|
|response_predictive|predictive_only|-0.00006|[-0.00032, +0.00016]|8/16|
|deep_predictive|soft_prompt|-0.02595|[-0.05054, -0.00057]|12/16|
|response_predictive|soft_prompt|-0.02601|[-0.05065, -0.00054]|12/16|
|predictive_only|soft_prompt|-0.02595|[-0.05054, -0.00057]|12/16|

## SmolLM2-135M

|Method|NLL|Perplexity|Correct / 1024|Seconds|
|---|---:|---:|---:|---:|
|frozen|3.13605|23.013|413|11.38|
|temperature|3.15746|23.511|413|25.89|
|activation_gradient|3.13844|23.068|411|74.14|
|joint_gradient|3.13776|23.052|414|66.39|
|joint_pattern|3.14449|23.208|413|28.98|
|joint_hybrid|3.14676|23.261|414|68.24|
|unigram_cache|3.14520|23.224|413|11.52|
|lora_last_projection|3.13478|22.983|420|45.12|
|soft_prompt|3.12931|22.858|410|58.12|
|profiled_joint|3.14441|23.206|413|63.88|
|robust_profiled_joint|3.14067|23.119|413|61.05|
|deep_only|3.15270|23.399|408|45.70|
|deep_predictive|3.16320|23.646|410|66.02|
|predictive_only|3.14665|23.258|410|28.59|
|suffix_cache|3.14903|23.314|413|13.82|
|neural_cache|3.13823|23.063|412|11.51|
|response_only|3.13600|23.012|413|45.51|
|response_predictive|3.14667|23.259|410|47.88|

The guard admitted edits on 14/16 passages. All 144 prefix logits tensors
matched full replay. Layer calls fell from 4320 to 1984. Cold and shared runs took
62.28 and 34.48 seconds. Median paired speed ratio was 1.80×.
Cold enumeration confirmed the constructed guarded minimum of 256 ticks
and a minimum total displacement of 256 ticks for a two-step schedule.

Paired loss differences with descriptive 95% intervals follow. Negative favors the first method.

|First|Second|Difference|Interval|Passage wins|
|---|---|---:|---:|---:|
|deep_only|frozen|+0.01665|[+0.00489, +0.03174]|4/16|
|response_only|frozen|-0.00005|[-0.00048, +0.00040]|8/16|
|deep_predictive|predictive_only|+0.01655|[+0.00480, +0.03065]|5/16|
|response_predictive|predictive_only|+0.00002|[-0.00041, +0.00047]|9/16|
|deep_predictive|soft_prompt|+0.03389|[+0.01374, +0.05531]|3/16|
|response_predictive|soft_prompt|+0.01736|[-0.00212, +0.03575]|5/16|
|predictive_only|soft_prompt|+0.01734|[-0.00217, +0.03587]|5/16|

## gpt2

|Method|NLL|Perplexity|Correct / 1024|Seconds|
|---|---:|---:|---:|---:|
|frozen|3.65122|38.522|329|13.64|
|temperature|3.66704|39.136|329|32.29|
|activation_gradient|3.65232|38.564|328|74.78|
|joint_gradient|3.65103|38.515|329|84.94|
|joint_pattern|3.65743|38.762|329|35.80|
|joint_hybrid|3.65797|38.783|330|68.09|
|unigram_cache|3.65363|38.615|329|10.59|
|lora_last_projection|3.64465|38.270|329|45.89|
|soft_prompt|3.65342|38.606|328|60.74|
|profiled_joint|3.65340|38.606|328|70.38|
|robust_profiled_joint|3.65382|38.622|328|59.97|
|deep_only|3.67522|39.457|326|56.85|
|deep_predictive|3.64429|38.256|333|81.08|
|predictive_only|3.62912|37.680|335|28.73|
|suffix_cache|3.65294|38.588|329|12.17|
|neural_cache|3.65245|38.569|329|12.18|
|response_only|3.65018|38.482|329|36.00|
|response_predictive|3.62854|37.658|335|37.79|

The guard admitted edits on 15/16 passages. All 144 prefix logits tensors
matched full replay. Layer calls fell from 1728 to 832. Cold and shared runs took
81.03 and 42.65 seconds. Median paired speed ratio was 1.58×.
Cold enumeration confirmed the constructed guarded minimum of 256 ticks
and a minimum total displacement of 256 ticks for a two-step schedule.

Paired loss differences with descriptive 95% intervals follow. Negative favors the first method.

|First|Second|Difference|Interval|Passage wins|
|---|---|---:|---:|---:|
|deep_only|frozen|+0.02400|[-0.00310, +0.05388]|5/16|
|response_only|frozen|-0.00103|[-0.00171, -0.00044]|14/16|
|deep_predictive|predictive_only|+0.01517|[-0.00533, +0.03652]|6/16|
|response_predictive|predictive_only|-0.00059|[-0.00123, -0.00005]|8/16|
|deep_predictive|lora_last_projection|-0.00036|[-0.02197, +0.02140]|9/16|
|response_predictive|lora_last_projection|-0.01612|[-0.03522, +0.00168]|10/16|
|predictive_only|lora_last_projection|-0.01553|[-0.03460, +0.00237]|10/16|
