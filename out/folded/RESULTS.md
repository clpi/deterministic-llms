# Folded activation results

[Methods, timing and limits](../../docs/FOLDED_ACTIVATIONS.md)

The longer panel uses 4,096 targets per checkpoint. The direct rerun of the prior
24 methods uses the first 1,024 of those targets. Lower loss is better.
The suffix _cal adds causal readout calibration. The coupled method combines
the activation warp with a compressed low-rank projection update.
The longer table reports process CPU time. The shorter table reports elapsed
time on a shared CPU. Training and selection are separate.

## Results at a glance

Each comparison uses the same target tokens within one model. The final column
counts correct predictions. The NLL and correct-count baselines are selected
independently. Each is the strongest observed score in the comparison set.

|Model|Passages|Compared with|Combined + counts NLL|Best other NLL|Correct vs best other|
|---|---:|---|---:|---:|---:|
|pythia-70m|29|3 follow-up controls|3.84098|3.91482|626 vs 610|
|pythia-70m|64|12 variants, post hoc|3.86735|3.92843|1331 vs 1320|
|pythia-70m|16|36 variants, post hoc|3.97083|4.02957|306 vs 303|
|SmolLM2-135M|29|3 follow-up controls|2.82630|2.85628|826 vs 825|
|SmolLM2-135M|64|12 variants, post hoc|3.02181|3.03806|1739 vs 1726|
|SmolLM2-135M|16|36 variants, post hoc|3.18749|3.20550|420 vs 415|
|gpt2|29|3 follow-up controls|3.36296|3.40460|695 vs 695|
|gpt2|64|12 variants, post hoc|3.39401|3.42261|1575 vs 1572|
|gpt2|16|36 variants, post hoc|3.49334|3.52737|379 vs 382|

Against the best recorded scores in 21 archived model and campaign pairs,
the combined recipe with counts had lower loss in 17, more correct predictions
in 11 and an equal number correct in 2. These are separate historical
comparisons. Only the frozen reference and both new variants were rerun there.
The passage sets above overlap. Do not add their sample sizes.

## pythia-70m

### Longer comparison

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|base|4.25541|70.486|1183|17.83|
|base_cal|4.00938|55.113|1288|21.46|
|gain|4.13880|62.728|1258|22.94|
|gain_cal|3.98111|53.577|1298|34.07|
|prompt|4.16044|64.100|1236|18.80|
|prompt_cal|3.97424|53.209|1320|22.92|
|lora|4.01962|55.680|1299|18.83|
|lora_cal|3.92930|50.871|1315|22.62|
|warp|4.05203|57.514|1283|19.85|
|warp_cal|3.95390|52.138|1298|23.70|
|coupled|4.01951|55.674|1299|19.23|
|coupled_cal|3.92843|50.827|1309|22.58|

Paired loss differences, first minus second. Intervals resample passages.
Negative favors the first method.

|First|Second|Difference|95% interval|Wins / 64|
|---|---|---:|---:|---:|
|warp|base|-0.20338|[-0.24794, -0.16102]|59|
|warp|gain|-0.08677|[-0.11555, -0.05906]|49|
|warp|lora|+0.03241|[+0.01629, +0.04887]|25|
|coupled|lora|-0.00011|[-0.00843, +0.00816]|32|
|coupled_cal|coupled|-0.09108|[-0.10859, -0.07399]|55|
|coupled_cal|base_cal|-0.08095|[-0.10269, -0.05955]|53|
|coupled_cal|lora_cal|-0.00087|[-0.00789, +0.00607]|35|

Validation selected activation scale 0.5 and projection scale 0.5.
The combined fit, selection and readout used 165.4 CPU seconds.
The recipe occupies 121,489 bytes. Hot-swappable projection tensors add 48.0 MiB.
Folding the activation warp changed 0/512 raw argmax decisions on the guard.
The largest absolute logit difference was 0.0266724.

### Direct rerun on the first 16 passages

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|frozen|4.39604|81.129|270|3.68|
|temperature|4.41378|82.581|270|12.97|
|activation_gradient|4.39922|81.388|274|21.32|
|joint_gradient|4.40044|81.487|271|19.85|
|joint_pattern|4.40186|81.602|273|14.12|
|joint_hybrid|4.41222|82.452|270|19.88|
|unigram_cache|4.39056|80.686|269|4.58|
|lora_last_projection|4.39454|81.008|274|15.16|
|soft_prompt|4.37693|79.593|270|17.39|
|profiled_joint|4.39460|81.012|270|27.43|
|robust_profiled_joint|4.39908|81.376|270|22.51|
|deep_only|4.47786|88.046|268|20.78|
|deep_predictive|4.40261|81.664|267|38.36|
|predictive_only|4.32917|75.881|270|17.59|
|suffix_cache|4.39022|80.658|270|5.00|
|neural_cache|4.38960|80.608|269|5.26|
|response_only|4.39596|81.122|271|13.74|
|response_predictive|4.32907|75.873|270|15.74|
|portfolio_full|4.34380|76.999|271|68.96|
|portfolio_neural|4.39509|81.052|272|68.33|
|portfolio_readout|4.34460|77.062|272|18.39|
|projection_neural|4.38990|80.632|270|33.26|
|projection_portfolio|4.34327|76.959|272|33.70|
|admitted_portfolio|4.32711|75.725|274|80.58|
|base|4.39604|81.129|270|4.63|
|base_cal|4.12126|61.637|294|5.74|
|gain|4.27060|71.564|285|6.05|
|gain_cal|4.08809|59.626|297|21.44|
|prompt|4.29007|72.972|284|5.08|
|prompt_cal|4.08885|59.672|303|6.20|
|lora|4.15895|64.005|296|4.54|
|lora_cal|4.03364|56.466|295|5.49|
|warp|4.17883|65.289|294|5.53|
|warp_cal|4.05555|57.717|295|7.14|
|coupled|4.15055|63.469|297|5.13|
|coupled_cal|4.02957|56.237|298|5.88|


### Alternating live settings

The same eight steps took 1.913 CPU seconds rebuilding on each change
and 0.520 seconds with prepared levels plus 0.367 seconds of preparation.
Including setup, the measured ratio was 2.16×.
Retained replacement storage grew from 48.0 to 96.1 MiB.
Every next-token logits vector matched bit for bit.

With the full recipe active, all nine program branches matched independent
execution exactly. They used 28 decoder block evaluations against
54 for independent execution. The branches produced 3 distinct
greedy next token(s). Inverse search found all 4 branches
yielding the last branch’s next token.


### Corpus counts as a logit correction

Index construction over 2,408,076 training tokens took 28.53 CPU seconds.
The two readouts were fit independently on 40 additional validation passages.
Timings below are process CPU seconds including the shared model pass for each method.

#### All 32 follow-up passages (2,048 targets)

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|base|4.15973|64.055|618|10.12|
|base_suffix|4.01022|55.159|657|19.12|
|coupled_cal|3.89875|49.341|671|13.13|
|coupled_cal_suffix|3.82567|45.864|689|15.59|

Adding counts to the combined recipe changed NLL by -0.07307
(paired 95% interval [-0.10597, -0.04452]).

#### 29 outside the archived comparisons (1,856 targets)

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|base|4.16998|64.714|562|9.33|
|base_suffix|4.02122|55.769|593|17.58|
|coupled_cal|3.91482|50.140|610|11.99|
|coupled_cal_suffix|3.84098|46.571|626|13.86|

Adding counts to the combined recipe changed NLL by -0.07384
(paired 95% interval [-0.10993, -0.04196]).

#### Post hoc replay on the original 64 passages (4,096 targets)

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|coupled_cal|3.92843|50.827|1309|26.00|
|coupled_cal_suffix|3.86735|47.816|1331|43.61|

Adding counts to the combined recipe changed NLL by -0.06108
(paired 95% interval [-0.08387, -0.03979]).

#### Post hoc comparison on the shared first 16 passages

This subset allows comparison with all 36 entries on identical inputs.
The best prior entry is selected separately by loss and by correct count.

|Method|NLL|Top-1 correct / 1,024|
|---|---:|---:|
|coupled_cal_suffix|3.97083|306|
|coupled_cal|4.02957|298|
|prompt_cal|4.08885|303|

### Transfer to archived prompts

Both recipes were run fresh on the archived inputs. The other
scores are the original records. No cross-run timing comparison is made.

|Campaign|Method|NLL|Top-1 correct|Targets|
|---|---|---:|---:|---:|
|PORTFOLIO|coupled_cal|3.96310|155|512|
|PORTFOLIO|coupled_cal_suffix|3.91304|159|512|
|PORTFOLIO|lora_last_projection|4.17699|154|512|
|PORTFOLIO|portfolio_full|4.19862|150|512|
|PORTFOLIO|portfolio_neural|4.22371|147|512|
|PORTFOLIO|portfolio_readout|4.19884|150|512|
|PROJECTION|coupled_cal|3.56726|88|256|
|PROJECTION|coupled_cal_suffix|3.46806|92|256|
|PROJECTION|lora_last_projection|3.88874|81|256|
|PROJECTION|portfolio_readout|3.92524|79|256|
|PROJECTION|projection_neural|3.90096|81|256|
|PROJECTION|projection_portfolio|3.89677|82|256|
|ADMITTED|coupled_cal|3.51817|91|256|
|ADMITTED|coupled_cal_suffix|3.52609|87|256|
|ADMITTED|profiled_joint|3.80291|85|256|
|ADMITTED|admitted_portfolio|3.81322|83|256|
|ADMITTED|projection_portfolio|3.80661|86|256|
|CORPUS_FIELD|coupled_cal|3.97425|160|512|
|CORPUS_FIELD|coupled_cal_suffix|3.88236|155|512|
|CORPUS_FIELD|field_all|3.93955|157|512|
|CORPUS_FIELD|projection_portfolio|4.40345|135|512|
|CORPUS_CONFIRM|coupled_cal|3.93373|204|640|
|CORPUS_CONFIRM|coupled_cal_suffix|3.88547|208|640|
|CORPUS_CONFIRM|field_all|3.99411|208|640|
|CORPUS_CONFIRM|projection_portfolio|4.19051|190|640|
|JOINT_COMPUTATION|coupled_cal|4.01397|77|256|
|JOINT_COMPUTATION|coupled_cal_suffix|3.95162|76|256|
|JOINT_COMPUTATION|frozen_field|4.12052|75|256|
|JOINT_COMPUTATION|meta|4.12075|75|256|
|RESPONSE_FIT|coupled_cal|3.28658|91|256|
|RESPONSE_FIT|coupled_cal_suffix|3.20732|97|256|
|RESPONSE_FIT|admitted|3.18965|97|256|
|RESPONSE_FIT|fitted_field|3.18998|96|256|
|RESPONSE_FIT|meta|3.18975|98|256|

## SmolLM2-135M

### Longer comparison

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|base|3.20151|24.570|1653|44.41|
|base_cal|3.08228|21.808|1686|49.45|
|gain|3.11739|22.587|1707|70.92|
|gain_cal|3.06049|21.338|1714|74.07|
|prompt|3.18202|24.095|1666|54.08|
|prompt_cal|3.07047|21.552|1692|56.77|
|lora|3.09645|22.119|1719|45.64|
|lora_cal|3.05144|21.146|1721|49.40|
|warp|3.06595|21.455|1724|48.41|
|warp_cal|3.04470|21.004|1721|51.99|
|coupled|3.06489|21.432|1716|46.03|
|coupled_cal|3.03806|20.865|1726|51.00|

Paired loss differences, first minus second. Intervals resample passages.
Negative favors the first method.

|First|Second|Difference|95% interval|Wins / 64|
|---|---|---:|---:|---:|
|warp|base|-0.13555|[-0.17650, -0.09808]|52|
|warp|gain|-0.05143|[-0.07378, -0.03089]|47|
|warp|lora|-0.03049|[-0.05048, -0.01209]|39|
|coupled|lora|-0.03156|[-0.04600, -0.01835]|47|
|coupled_cal|coupled|-0.02682|[-0.03392, -0.02010]|54|
|coupled_cal|base_cal|-0.04421|[-0.06565, -0.02400]|47|
|coupled_cal|lora_cal|-0.01338|[-0.02567, -0.00203]|38|

Validation selected activation scale 0.625 and projection scale 0.625.
The combined fit, selection and readout used 399.7 CPU seconds.
The recipe occupies 457,870 bytes. Hot-swappable projection tensors add 202.7 MiB.
Folding the activation warp changed 0/512 raw argmax decisions on the guard.
The largest absolute logit difference was 0.000128746.

### Direct rerun on the first 16 passages

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|frozen|3.35005|28.504|397|10.70|
|temperature|3.38314|29.463|397|27.67|
|activation_gradient|3.34698|28.417|400|91.33|
|joint_gradient|3.34994|28.501|397|85.68|
|joint_pattern|3.36136|28.828|400|31.06|
|joint_hybrid|3.36172|28.839|395|62.83|
|unigram_cache|3.34976|28.496|398|11.56|
|lora_last_projection|3.34924|28.481|400|43.95|
|soft_prompt|3.33884|28.186|400|61.43|
|profiled_joint|3.34828|28.454|399|91.39|
|robust_profiled_joint|3.34790|28.443|398|77.17|
|deep_only|3.38800|29.607|397|46.41|
|deep_predictive|3.37720|29.289|400|62.59|
|predictive_only|3.34178|28.269|400|28.35|
|suffix_cache|3.35008|28.505|398|11.62|
|neural_cache|3.35137|28.542|397|11.82|
|response_only|3.34956|28.490|398|33.93|
|response_predictive|3.34137|28.258|400|35.70|
|portfolio_full|3.34006|28.221|398|128.35|
|portfolio_neural|3.34719|28.423|398|125.70|
|portfolio_readout|3.34054|28.234|398|31.63|
|projection_neural|3.34937|28.485|397|52.66|
|projection_portfolio|3.34203|28.277|397|52.37|
|admitted_portfolio|3.33709|28.137|400|172.95|
|base|3.35005|28.504|397|10.31|
|base_cal|3.22774|25.223|406|11.60|
|gain|3.28093|26.601|411|16.71|
|gain_cal|3.21827|24.985|414|17.65|
|prompt|3.32499|27.799|399|15.62|
|prompt_cal|3.21692|24.951|403|16.30|
|lora|3.25261|25.858|406|11.57|
|lora_cal|3.20749|24.717|409|12.06|
|warp|3.24358|25.625|408|12.76|
|warp_cal|3.21768|24.970|410|13.73|
|coupled|3.23140|25.315|413|11.96|
|coupled_cal|3.20550|24.668|415|13.20|


### Alternating live settings

The same eight steps took 6.321 CPU seconds rebuilding on each change
and 1.366 seconds with prepared levels plus 1.699 seconds of preparation.
Including setup, the measured ratio was 2.06×.
Retained replacement storage grew from 202.7 to 405.4 MiB.
Every next-token logits vector matched bit for bit.

With the full recipe active, all nine program branches matched independent
execution exactly. They used 124 decoder block evaluations against
270 for independent execution. The branches produced 1 distinct
greedy next token(s). Inverse search found all 9 branches
yielding the last branch’s next token.


### Corpus counts as a logit correction

Index construction over 2,543,197 training tokens took 28.16 CPU seconds.
The two readouts were fit independently on 40 additional validation passages.
Timings below are process CPU seconds including the shared model pass for each method.

#### All 32 follow-up passages (2,048 targets)

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|base|3.01442|20.377|871|27.29|
|base_suffix|2.96312|19.358|889|35.62|
|coupled_cal|2.85364|17.351|908|28.85|
|coupled_cal_suffix|2.82559|16.871|904|30.94|

Adding counts to the combined recipe changed NLL by -0.02805
(paired 95% interval [-0.04423, -0.01325]).

#### 29 outside the archived comparisons (1,856 targets)

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|base|3.01560|20.401|790|23.59|
|base_suffix|2.96469|19.389|806|31.25|
|coupled_cal|2.85628|17.397|825|26.29|
|coupled_cal_suffix|2.82630|16.883|826|28.22|

Adding counts to the combined recipe changed NLL by -0.02998
(paired 95% interval [-0.04722, -0.01412]).

#### Post hoc replay on the original 64 passages (4,096 targets)

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|coupled_cal|3.03806|20.865|1726|65.35|
|coupled_cal_suffix|3.02181|20.528|1739|81.04|

Adding counts to the combined recipe changed NLL by -0.01625
(paired 95% interval [-0.02961, -0.00407]).

#### Post hoc comparison on the shared first 16 passages

This subset allows comparison with all 36 entries on identical inputs.
The best prior entry is selected separately by loss and by correct count.

|Method|NLL|Top-1 correct / 1,024|
|---|---:|---:|
|coupled_cal_suffix|3.18749|420|
|coupled_cal|3.20550|415|

### Transfer to archived prompts

Both recipes were run fresh on the archived inputs. The other
scores are the original records. No cross-run timing comparison is made.

|Campaign|Method|NLL|Top-1 correct|Targets|
|---|---|---:|---:|---:|
|PORTFOLIO|coupled_cal|2.93063|216|512|
|PORTFOLIO|coupled_cal_suffix|2.91578|219|512|
|PORTFOLIO|lora_last_projection|3.03343|208|512|
|PORTFOLIO|portfolio_full|3.03511|208|512|
|PORTFOLIO|portfolio_neural|3.03490|208|512|
|PORTFOLIO|portfolio_readout|3.03636|207|512|
|PROJECTION|coupled_cal|2.58581|121|256|
|PROJECTION|coupled_cal_suffix|2.55930|121|256|
|PROJECTION|projection_portfolio|2.73714|118|256|
|PROJECTION|portfolio_readout|2.74136|115|256|
|PROJECTION|projection_neural|2.77943|118|256|
|ADMITTED|coupled_cal|2.56989|124|256|
|ADMITTED|coupled_cal_suffix|2.59085|122|256|
|ADMITTED|lora_last_projection|2.72902|123|256|
|ADMITTED|admitted_portfolio|2.73453|123|256|
|ADMITTED|projection_portfolio|2.73525|123|256|
|CORPUS_FIELD|coupled_cal|3.02812|202|512|
|CORPUS_FIELD|coupled_cal_suffix|2.98995|202|512|
|CORPUS_FIELD|field_all|3.02310|202|512|
|CORPUS_FIELD|projection_portfolio|3.34227|187|512|
|CORPUS_CONFIRM|coupled_cal|3.11291|264|640|
|CORPUS_CONFIRM|coupled_cal_suffix|3.10931|273|640|
|CORPUS_CONFIRM|field_all|3.16677|263|640|
|CORPUS_CONFIRM|projection_portfolio|3.27323|244|640|
|JOINT_COMPUTATION|coupled_cal|3.10230|100|256|
|JOINT_COMPUTATION|coupled_cal_suffix|3.08553|98|256|
|JOINT_COMPUTATION|meta|3.09283|96|256|
|RESPONSE_FIT|coupled_cal|2.33700|124|256|
|RESPONSE_FIT|coupled_cal_suffix|2.32417|123|256|
|RESPONSE_FIT|frozen_field|2.28908|127|256|
|RESPONSE_FIT|fitted_field|2.28956|126|256|
|RESPONSE_FIT|meta|2.28924|126|256|

## gpt2

### Longer comparison

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|base|3.62707|37.602|1426|46.41|
|base_cal|3.44107|31.220|1553|51.21|
|gain|3.51332|33.560|1544|64.46|
|gain_cal|3.42749|30.799|1569|67.13|
|prompt|3.57166|35.576|1468|64.70|
|prompt_cal|3.42261|30.649|1533|68.08|
|lora|3.50254|33.200|1521|44.76|
|lora_cal|3.43100|30.907|1572|49.97|
|warp|3.49201|32.852|1548|47.73|
|warp_cal|3.44503|31.344|1556|52.92|
|coupled|3.48546|32.637|1531|46.96|
|coupled_cal|3.42807|30.817|1572|52.15|

Paired loss differences, first minus second. Intervals resample passages.
Negative favors the first method.

|First|Second|Difference|95% interval|Wins / 64|
|---|---|---:|---:|---:|
|warp|base|-0.13506|[-0.17513, -0.09763]|54|
|warp|gain|-0.02131|[-0.04533, +0.00222]|36|
|warp|lora|-0.01052|[-0.02618, +0.00428]|34|
|coupled|lora|-0.01708|[-0.02506, -0.00959]|46|
|coupled_cal|coupled|-0.05739|[-0.07288, -0.04257]|54|
|coupled_cal|base_cal|-0.01300|[-0.03304, +0.00603]|35|
|coupled_cal|prompt_cal|+0.00546|[-0.01194, +0.02277]|27|

Validation selected activation scale 0.5 and projection scale 0.5.
The combined fit, selection and readout used 456.5 CPU seconds.
The recipe occupies 334,308 bytes. Hot-swappable projection tensors add 216.1 MiB.
Folding the activation warp changed 0/512 raw argmax decisions on the guard.
The largest absolute logit difference was 0.000274658.

### Direct rerun on the first 16 passages

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|frozen|3.75383|42.684|334|29.51|
|temperature|3.77089|43.419|334|48.25|
|activation_gradient|3.75405|42.694|334|82.70|
|joint_gradient|3.75354|42.672|334|96.34|
|joint_pattern|3.76321|43.086|334|37.44|
|joint_hybrid|3.76644|43.226|334|78.38|
|unigram_cache|3.75664|42.804|334|18.36|
|lora_last_projection|3.74555|42.332|335|80.55|
|soft_prompt|3.74814|42.442|335|84.18|
|profiled_joint|3.75591|42.773|334|89.72|
|robust_profiled_joint|3.75395|42.690|334|65.05|
|deep_only|3.76912|43.342|336|73.49|
|deep_predictive|3.72303|41.390|345|102.39|
|predictive_only|3.71201|40.936|343|28.85|
|suffix_cache|3.75913|42.911|334|15.68|
|neural_cache|3.75467|42.720|334|13.39|
|response_only|3.75272|42.637|334|38.61|
|response_predictive|3.71142|40.912|343|39.72|
|portfolio_full|3.73989|42.093|334|130.28|
|portfolio_neural|3.75380|42.683|334|126.76|
|portfolio_readout|3.74056|42.122|334|41.51|
|projection_neural|3.75311|42.654|336|67.09|
|projection_portfolio|3.73949|42.077|336|69.36|
|admitted_portfolio|3.73370|41.834|338|210.70|
|base|3.75383|42.684|334|13.02|
|base_cal|3.55803|35.094|372|14.20|
|gain|3.62179|37.404|370|13.39|
|gain_cal|3.53177|34.184|379|14.04|
|prompt|3.68389|39.801|350|15.43|
|prompt_cal|3.53101|34.158|366|16.05|
|lora|3.61263|37.063|366|11.61|
|lora_cal|3.53314|34.231|381|13.68|
|warp|3.59538|36.429|377|11.99|
|warp_cal|3.54192|34.533|374|13.74|
|coupled|3.59189|36.303|372|13.45|
|coupled_cal|3.52737|34.034|382|14.79|


### Alternating live settings

The same eight steps took 3.530 CPU seconds rebuilding on each change
and 1.135 seconds with prepared levels plus 1.415 seconds of preparation.
Including setup, the measured ratio was 1.38×.
Retained replacement storage grew from 216.1 to 432.3 MiB.
Every next-token logits vector matched bit for bit.

With the full recipe active, all nine program branches matched independent
execution exactly. They used 52 decoder block evaluations against
108 for independent execution. The branches produced 1 distinct
greedy next token(s). Inverse search found all 9 branches
yielding the last branch’s next token.


### Corpus counts as a logit correction

Index construction over 2,391,884 training tokens took 28.86 CPU seconds.
The two readouts were fit independently on 40 additional validation passages.
Timings below are process CPU seconds including the shared model pass for each method.

#### All 32 follow-up passages (2,048 targets)

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|base|3.53572|34.320|730|37.66|
|base_suffix|3.43581|31.057|766|48.99|
|coupled_cal|3.38177|29.423|764|37.23|
|coupled_cal_suffix|3.34117|28.252|765|39.66|

Adding counts to the combined recipe changed NLL by -0.04060
(paired 95% interval [-0.06316, -0.02017]).

#### 29 outside the archived comparisons (1,856 targets)

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|base|3.55002|34.814|662|34.54|
|base_suffix|3.45068|31.522|693|45.10|
|coupled_cal|3.40460|30.102|695|32.80|
|coupled_cal_suffix|3.36296|28.874|695|34.41|

Adding counts to the combined recipe changed NLL by -0.04164
(paired 95% interval [-0.06625, -0.01884]).

#### Post hoc replay on the original 64 passages (4,096 targets)

|Method|NLL|Perplexity|Top-1 correct|Seconds|
|---|---:|---:|---:|---:|
|coupled_cal|3.42807|30.817|1572|61.95|
|coupled_cal_suffix|3.39401|29.785|1575|75.57|

Adding counts to the combined recipe changed NLL by -0.03407
(paired 95% interval [-0.05091, -0.01828]).

#### Post hoc comparison on the shared first 16 passages

This subset allows comparison with all 36 entries on identical inputs.
The best prior entry is selected separately by loss and by correct count.

|Method|NLL|Top-1 correct / 1,024|
|---|---:|---:|
|coupled_cal_suffix|3.49334|379|
|coupled_cal|3.52737|382|

### Transfer to archived prompts

Both recipes were run fresh on the archived inputs. The other
scores are the original records. No cross-run timing comparison is made.

|Campaign|Method|NLL|Top-1 correct|Targets|
|---|---|---:|---:|---:|
|PORTFOLIO|coupled_cal|3.41886|195|512|
|PORTFOLIO|coupled_cal_suffix|3.39168|198|512|
|PORTFOLIO|lora_last_projection|3.54597|180|512|
|PORTFOLIO|portfolio_full|3.54947|178|512|
|PORTFOLIO|portfolio_neural|3.55025|177|512|
|PORTFOLIO|portfolio_readout|3.55028|178|512|
|PROJECTION|coupled_cal|3.02108|107|256|
|PROJECTION|coupled_cal_suffix|2.96997|107|256|
|PROJECTION|projection_portfolio|3.28132|92|256|
|PROJECTION|portfolio_readout|3.29479|92|256|
|PROJECTION|projection_neural|3.30383|92|256|
|ADMITTED|coupled_cal|3.14236|99|256|
|ADMITTED|coupled_cal_suffix|3.14139|99|256|
|ADMITTED|temperature|3.31348|97|256|
|ADMITTED|admitted_portfolio|3.32742|97|256|
|ADMITTED|projection_portfolio|3.32883|96|256|
|CORPUS_FIELD|coupled_cal|3.36210|201|512|
|CORPUS_FIELD|coupled_cal_suffix|3.32756|202|512|
|CORPUS_FIELD|field_all|3.30256|210|512|
|CORPUS_FIELD|projection_portfolio|3.64815|176|512|
|CORPUS_CONFIRM|coupled_cal|3.54345|232|640|
|CORPUS_CONFIRM|coupled_cal_suffix|3.52988|233|640|
|CORPUS_CONFIRM|field_all|3.56489|224|640|
|CORPUS_CONFIRM|projection_portfolio|3.70001|213|640|
|JOINT_COMPUTATION|coupled_cal|3.25465|90|256|
|JOINT_COMPUTATION|coupled_cal_suffix|3.22341|95|256|
|JOINT_COMPUTATION|meta|3.33102|99|256|
|RESPONSE_FIT|coupled_cal|2.77292|109|256|
|RESPONSE_FIT|coupled_cal_suffix|2.75490|103|256|
|RESPONSE_FIT|frozen_field|2.72839|110|256|
|RESPONSE_FIT|fitted_field|2.73168|110|256|
|RESPONSE_FIT|meta|2.72933|110|256|
