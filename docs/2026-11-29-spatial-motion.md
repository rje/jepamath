# Does a learned spatial motion correction repair ordinary approach forecasts?

The preceding 71-million diagnostic routed early moving movies to the original patch-weighted forecast and settled movies to the varied-phase forecast. Seed 1’s early incoming lower confidence bound under shadows was 59.0%. Both constituent heads incorrectly preferred an unchanged box on 162 of 512 incoming judgments in that condition. Train a new correction on existing ordinary transfer experiences and confirm on 512 fresh layouts in the 77-million seed range, 128 for each starting-count and hopper-side combination, with both light conditions on every test layout.

Freeze both independently pretrained JEPA parents, each original correctly located patch head, the varied-phase head and the 2,048-layout reference anchor. Preserve the existing per-query decision on the last three hopper-masked observed frames. When stationary, retain the varied-phase head exactly. When moving, add the learned correction to the located head’s prediction. Form six 16×16 motion-energy maps by taking absolute RGB differences between the last of 20 observed frames and lags 1, 2, 4, 8, 12 and 16, and averaging over the three channels and each 8×8 pixel patch. Scale values by 255. A three-layer convolutional network with eight channels, 3×3 kernels, dilations 1, 2 and 4, zero padding and GELU activations maps these channels to eight spatial features. A zero-initialized linear output maps them to the parent’s feature space. The aligned arm uses the output at each box patch. The pooled arm averages the same output across the full 16×16 grid, then broadcasts it to all box patches. A linear projection can be applied after averaging without changing the mathematical prediction. The correction uses the observed frames and existing box tokens. It does not receive future outcomes, route labels, object labels, claw positions, time or candidate images.

Use the 2,048 original ordinary training layouts, keeping their existing lights, actual three matched futures and fit-only located patch weights. Use only the natural early movie for fitting. Both arms use the same 100,000 draws of minibatches of 16 complete layout groups with RNG seed 741911, the same random initialization with seed 830451, the existing weighted L1 and group-ranking loss, AdamW, cosine learning rate from 0.0003 to 0.00003, weight decay 0.01 and gradient clipping at 1.0. Optimize only the new spatial correction. At inference every box patch has equal weight; candidate averaging still uses four independent ending jitters. All repeated-image, pre-action and revealed controls and both ordinary cutoffs follow the 71-million procedure. The corrected system applies the same motion decision to every individual history.

Primary decisions use the 100,000-update checkpoints. Report 5,000 and 30,000 updates as intermediate diagnostics. Use the established paired two-sided 95% bootstrap over complete layouts. A repair requires both parents to clear all existing absolute visible thresholds in both lights and phases: revealed site lower bounds above 75% on both sites; natural movie site lower bounds above 60% on both sites, and incoming and return lower bounds above 60%. In addition, aligned must improve seed 1 early incoming accuracy by at least five percentage points relative to the frozen located head in each light, with paired lower bounds strictly above zero. Require aligned balanced accuracy to retain the prior frozen routed baseline within five points in both parents, phases and lights, using paired lower bounds at least −5 points. Separately require positive paired lower bounds for aligned minus pooled on early balanced accuracy in each light and parent to attribute improvement to spatially resolved output. Report aligned and pooled against both constituents and the routed baseline, plus control histories and routing counts. Only the full primary repair result qualifies this model for a separately reserved, new screened panel. A threshold crossing on the larger panel alone is insufficient.

## Results on 512 new ordinary layouts

The learned spatial correction met the prespecified repair criterion in both parents. All eight parent–phase–light combinations passed the absolute site, incoming, return and revealed thresholds, and balanced accuracy met the retention bound in all eight. For seed 1, early additions improved by 14.7 points with shadows and 13.6 without, with both paired lower bounds above 11 points. The separate mechanism comparison also passed for both parents in both lights. Spatially aligned output improved early balanced accuracy over the parameter-matched pooled output by 2.5–3.8 points in seed 0 and 6.6–6.7 points in seed 1.

All entries use percentages and two-sided 95% whole-layout bootstrap intervals. Paired changes are percentage points.

| Seed | Phase and light | Aligned incoming | Aligned return | Aligned balanced | Site 1 / site 2 lower bounds | Revealed site lower bounds | Absolute result |
|---|---|---:|---:|---:|---:|---:|---|
| 0 | early/lit | 89.8 [87.8, 91.9] | 97.1 [95.8, 98.2] | 93.5 [92.2, 94.6] | 88.3 / 84.4 | 100.0 / 100.0 | pass |
| 0 | early/unshadowed | 90.6 [88.7, 92.5] | 97.4 [96.2, 98.4] | 94.0 [92.9, 95.1] | 89.5 / 85.9 | 100.0 / 100.0 | pass |
| 0 | late/lit | 99.7 [99.3, 100.0] | 99.0 [98.2, 99.7] | 99.4 [98.9, 99.7] | 100.0 / 98.6 | 100.0 / 100.0 | pass |
| 0 | late/unshadowed | 99.5 [99.0, 99.9] | 98.7 [97.9, 99.4] | 99.1 [98.6, 99.5] | 100.0 / 98.6 | 100.0 / 100.0 | pass |
| 1 | early/lit | 80.1 [77.4, 82.6] | 96.1 [94.5, 97.5] | 88.1 [86.6, 89.5] | 80.9 / 83.2 | 100.0 / 100.0 | pass |
| 1 | early/unshadowed | 79.4 [76.7, 82.0] | 97.0 [95.7, 98.1] | 88.2 [86.7, 89.6] | 83.8 / 83.8 | 100.0 / 100.0 | pass |
| 1 | late/lit | 99.2 [98.6, 99.7] | 97.6 [96.4, 98.6] | 98.4 [97.8, 99.0] | 98.6 / 99.4 | 100.0 / 100.0 | pass |
| 1 | late/unshadowed | 99.1 [98.5, 99.6] | 97.6 [96.4, 98.5] | 98.3 [97.7, 98.9] | 98.0 / 100.0 | 100.0 / 100.0 | pass |

### Matched early comparisons

| Seed | Light | Located incoming | Varied incoming | Pooled incoming | Aligned − located incoming | Aligned − routed balanced | Aligned − pooled balanced | Movie − repeated balanced, aligned |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | lit | 82.7 | 80.2 | 82.3 | 7.1 [5.5, 8.9] | 3.7 [2.8, 4.6] | 3.8 [2.9, 4.6] | 40.8 [39.5, 42.1] |
| 0 | unshadowed | 86.1 | 84.5 | 85.7 | 4.5 [3.2, 5.9] | 2.4 [1.7, 3.1] | 2.5 [1.9, 3.3] | 41.0 [39.7, 42.3] |
| 1 | lit | 65.3 | 64.4 | 66.9 | 14.7 [12.5, 17.0] | 7.5 [6.3, 8.6] | 6.7 [5.6, 7.9] | 26.6 [24.7, 28.4] |
| 1 | unshadowed | 65.8 | 63.4 | 66.3 | 13.6 [11.4, 15.9] | 6.8 [5.8, 8.0] | 6.6 [5.5, 7.7] | 26.0 [24.2, 27.7] |

### Learning with matched budgets

| Seed | Light | 5k aligned / pooled incoming | 30k aligned / pooled | 100k aligned / pooled |
|---|---|---:|---:|---:|
| 0 | lit | 87.3 / 81.9 | 89.7 / 81.9 | 89.8 / 82.3 |
| 0 | unshadowed | 89.9 / 85.6 | 90.4 / 85.5 | 90.6 / 85.7 |
| 1 | lit | 76.6 / 66.1 | 79.4 / 66.5 | 80.1 / 66.9 |
| 1 | unshadowed | 76.1 / 65.6 | 79.3 / 65.7 | 79.4 / 66.3 |

### Compute and frozen checkpoints

- Seed 0 used host 116486 for 27.5 minutes, costing $0.0755. The aligned head SHA-256 is `e2f860f2373c536eaed937bb6becf474de2bffe08a37993467f5b423ee0a6c51`.
- Seed 1 used host 156632 for 28.9 minutes, costing $0.1193. The aligned head SHA-256 is `740f6e4a61827c30c860740d19a96562a64ecfdd0771d2a1156b871bf3b39cde`.


On these same 512 layouts, the seed 0 versus seed 1 gap in early addition accuracy narrowed by 7.6 points [4.9, 10.4] with shadows and 9.1 points [6.6, 11.7] without shadows after the aligned correction. A gap remained between the two parents. Both trained arms used the same layout draws, inputs, output size, objective and number of updates. Pooling removed the location dependence of the output; the paired contrast measures its contribution here. [Across-parent paired comparison](/mnt/data/jepamath/spatial-motion/parent-gap.json) · [Learning curves](figures/spatial-motion-learning.png)

All 512 layouts qualified, 128 per cell with no exclusions. The 2,048 fit groups preserve their original true futures, lighting and located patch weights. All ordinary early moving histories selected the corrected branch and the late stationary histories retained the varied-phase predictor. The repeated-current and pre-action controls likewise retained the original stationary output. Late aligned and routed distance matrices were identical. Unit checks reproduced the existing bootstrap using 512-layout draws and verified the pooling operation and zero-initialized correction. The fresh confirmation manifest is `1083c173636d4f0b16d207e1564788993a9b6fc22d99db630b9561f7ebb262ce`. Both completed cloud jobs ran the prespecified source at `9aa804f`; combined cost was $0.1948 and both instances were verifiably destroyed. The two repaired heads qualified for the independently reserved 78-million screened study. [Raw qualification](/mnt/data/jepamath/spatial-motion/qualification.json) · [Seed 0 results](/mnt/data/jepamath/spatial-motion/s0/analysis-100000.json) · [Seed 1 results](/mnt/data/jepamath/spatial-motion/s1/analysis-100000.json)
