# Does scoring against a different settled ending account for low addition accuracy?

Freeze the original expanded adapter and both mixed-motion 100,000-update continuations for each of two pretrained seeds. Use all 512 previously scored transfer layouts in both lighting conditions. Run the same early movie and repeated-cutoff forecasts as in the mixed-motion study. For each forecast compare the same predicted box patches with two target sets. One set contains the actual final four frames of each query in the matched group, encoded with the training target encoder and geometry. The other contains the four independent jittered candidate endings for each outcome, averaged in distance as before. Carry the visible final-four-frames control through both comparisons. The realized-target visible control contains its own target and serves as an identity check.

On the 128 exact-order pairs, compare return and addition classification separately, their balanced mean and the fraction of layouts ordering addition above return. On the 128 crossed layouts, repeat for the two fixed penultimate positions, the pair with a shared cutoff pose, and the straight control. In each comparison both forecasts use identical candidate alternatives and an identical box mask. For the shared-cutoff pair, use the actual return of row 2 and actual addition of row 1. On the 256 ordinary layouts, compare return to each incoming destination separately using its matched target pair, and retain three-way candidate distances for ordinary site-choice analysis. Use ties worth half a choice. Preserve all paired forecast, repeated-cutoff and revealed distances by layout. Report 95% percentile intervals over 10,000 paired whole-layout resamples, separately by parent and light, for each candidate set and their within-layout difference.

The primary diagnostic is the intact model's exact-order absolute addition accuracy. Attribute a substantial part of its floor to the choice of comparator only if the actual-minus-jittered lower bound exceeds 10 percentage points in both parents and lights. Test separately whether the forecast distinguishes both outcomes under its training target, requiring exact-order actual addition, correct return and relative ordering all to exceed 60% at the lower bound in both seeds and lights. Report crossed and ordinary transfer, shuffled and original baselines, and paired movie-minus-still differences as secondary evidence. The dataset, checkpoints and forecast are reused, so these results diagnose the existing transfer gap. The previously declared ordinary and screened criteria remain independent.

The numerical replay check allows at most 0.001 absolute distance drift and 2 percentage points of difference in each reported mean judgment against the saved independent-candidate scores. An independent CPU/GPU smoke run on one real layout per family produced distance differences up to 0.000175. The final comparison uses a single forward pass per forecast for both candidate sets.

The two comparators differ in both endpoint realization and number of exemplars per class. A gain identifies sensitivity to that combined change. Under actual targets, success can come from matching an individual clip's settled geometry. An inventory-level claim still requires transfer to independent realizations.

As a secondary check on the exact-order pairs, select one independent jitter per class using the same index for return and addition, calculate classification and ordering, and average the four independent judgments within each layout. Compare this matched one-exemplar score with the realized single future to examine whether averaging four candidates explains the primary result.

## Conclusion

Using the clip's actual settled ending left addition accuracy at 8.6–18.8% across both models and lighting conditions on the exact-order panel. The actual-minus-independent changes ranged from −3.1 to +1.6 percentage points. Every paired upper confidence bound was at most +7.0 points, below the prespecified +10-point threshold. Both diagnostic criteria failed for every seed and light. The low accuracy persists even with targets defined exactly as in training. This narrows the source of the failure to the forecast, the embedding distance used to read it, or an interaction between them. Distinguishing those mechanisms requires a change to the forecast or readout. [Paired results and intervals](/mnt/data/jepamath/endpoint-targets/analysis.json)

The choice of one versus four independent jitters made little difference to this conclusion. Actual-target balanced accuracy on the exact pairs was 49.2–54.7%. On crossed same-cutoff pairs the actual-target relative order was 69.5–81.2%, alongside absolute addition accuracy of 10.9–12.5%. At the ordinary timing, changing targets preserved the seed gap, with incoming recognition at 65.6–69.3% for seed 0 and 45.3–46.1% for seed 1. These are the same held-out scenes reused for a fixed-forecast diagnostic. The mixed model's earlier two-seed ordinary eligibility and frame-order results continue to govern those separate decisions. [Compact endpoint summary](/mnt/data/jepamath/endpoint-targets/summary.json)

The GPU reproduced every saved independent-candidate distance exactly across the original, shuffled and intact heads, both parents and both lighting conditions. Every realized-target visible distance to its own outcome was exactly zero. Pixel checks confirmed that no actual ending exactly matched any same-label jitter in the scored box, and different actual outcomes were distinguishable in every layout. Across the 128 crossed layouts the actual box pixels matched across all three return trajectories in 128 cases, and across all three addition trajectories in 125 cases, in both lights. [Pixel checks](/mnt/data/jepamath/endpoint-targets/pixel-checks.json)

## Frozen comparison

The primary endpoint was absolute addition accuracy on the same 128 exact-order pairs used in the mixed-motion study. Each early forecast was held fixed while its two candidate targets changed. All rows give percentage accuracy, with paired whole-layout 95% confidence intervals in brackets.

| Seed | Shadows | Actual addition | Jittered addition | Difference, pp | Actual return | Actual order |
|---|---|---|---|---|---|---|
| 0 | On | 10.2 [5.5, 15.6] | 8.6 [3.9, 14.1] | 1.6 [-2.3, 5.5] | 89.8 [84.4, 94.5] | 61.7 [53.1, 70.3] |
| 0 | Off | 8.6 [3.9, 14.1] | 8.6 [3.9, 14.1] | 0.0 [-3.1, 3.1] | 89.8 [84.4, 94.5] | 53.9 [45.3, 62.5] |
| 1 | On | 17.2 [10.9, 24.2] | 20.3 [13.3, 27.3] | -3.1 [-7.8, 1.6] | 87.5 [81.2, 93.0] | 57.8 [49.2, 66.4] |
| 1 | Off | 18.8 [12.5, 25.8] | 17.2 [10.9, 24.2] | 1.6 [-3.9, 7.0] | 90.6 [85.2, 95.3] | 60.9 [52.3, 69.5] |

| Seed | Shadows | Actual addition | Single jitter addition | Four-jitter addition | Actual minus single jitter, pp | Single jitter order |
|---|---|---|---|---|---|---|
| 0 | On | 10.2 | 10.2 | 8.6 | 0.0 [-3.1, 2.9] | 59.0 |
| 0 | Off | 8.6 | 10.5 | 8.6 | -2.0 [-4.9, 0.8] | 51.0 |
| 1 | On | 17.2 | 21.5 | 20.3 | -4.3 [-8.6, 0.0] | 55.9 |
| 1 | Off | 18.8 | 20.7 | 17.2 | -2.0 [-6.2, 2.5] | 61.1 |

### Prior and continuation checkpoints

Each cell gives actual / jittered accuracy. Correctly ranking the histories and correctly choosing each outcome are distinct judgments.

| Seed | Shadows | Checkpoint | Exact addition | Exact return | Exact balanced | Exact relative order |
|---|---|---|---|---|---|---|
| 0 | On | original | 3.9 / 3.1 | 96.1 / 97.7 | 50.0 / 50.4 | 42.2 / 43.8 |
| 0 | On | shuffled | 7.8 / 6.2 | 91.4 / 89.8 | 49.6 / 48.0 | 46.1 / 47.7 |
| 0 | On | intact | 10.2 / 8.6 | 89.8 / 91.4 | 50.0 / 50.0 | 61.7 / 58.6 |
| 0 | Off | original | 4.7 / 4.7 | 95.3 / 97.7 | 50.0 / 51.2 | 42.2 / 39.8 |
| 0 | Off | shuffled | 8.6 / 8.6 | 91.4 / 89.1 | 50.0 / 48.8 | 46.1 / 45.3 |
| 0 | Off | intact | 8.6 / 8.6 | 89.8 / 89.8 | 49.2 / 49.2 | 53.9 / 53.1 |
| 1 | On | original | 8.6 / 9.4 | 92.2 / 86.7 | 50.4 / 48.0 | 29.7 / 30.5 |
| 1 | On | shuffled | 4.7 / 6.2 | 92.2 / 89.8 | 48.4 / 48.0 | 30.5 / 28.9 |
| 1 | On | intact | 17.2 / 20.3 | 87.5 / 85.9 | 52.3 / 53.1 | 57.8 / 57.0 |
| 1 | Off | original | 7.8 / 8.6 | 91.4 / 90.6 | 49.6 / 49.6 | 30.5 / 30.5 |
| 1 | Off | shuffled | 5.5 / 5.5 | 92.2 / 90.6 | 48.8 / 48.0 | 30.5 / 31.2 |
| 1 | Off | intact | 18.8 / 17.2 | 90.6 / 88.3 | 54.7 / 52.7 | 60.9 / 61.7 |

### Frozen controls

Revealed scores compare a clip’s observed ending directly to the candidates. Repeated-cutoff and movie-minus-repeated-cutoff scores use the same two candidate sets.

| Seed | Shadows | Input | Exact addition | Exact return | Exact balanced | Exact relative order |
|---|---|---|---|---|---|---|
| 0 | On | Revealed | 100.0 / 99.2 | 100.0 / 100.0 | 100.0 / 99.6 | 100.0 / 100.0 |
| 0 | On | Repeated cutoff | 3.1 / 2.3 | 96.9 / 97.7 | 50.0 / 50.0 | 50.0 / 50.0 |
| 0 | On | Movie minus repeated cutoff | 7.0 / 6.2 | -7.0 / -6.2 | 0.0 / 0.0 | 11.7 / 8.6 |
| 0 | Off | Revealed | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| 0 | Off | Repeated cutoff | 2.3 / 2.3 | 97.7 / 97.7 | 50.0 / 50.0 | 50.0 / 50.0 |
| 0 | Off | Movie minus repeated cutoff | 6.2 / 6.2 | -7.8 / -7.8 | -0.8 / -0.8 | 3.9 / 3.1 |
| 1 | On | Revealed | 100.0 / 98.4 | 100.0 / 100.0 | 100.0 / 99.2 | 100.0 / 100.0 |
| 1 | On | Repeated cutoff | 37.5 / 39.8 | 62.5 / 60.2 | 50.0 / 50.0 | 50.0 / 50.0 |
| 1 | On | Movie minus repeated cutoff | -20.3 / -19.5 | 25.0 / 25.8 | 2.3 / 3.1 | 7.8 / 7.0 |
| 1 | Off | Revealed | 100.0 / 98.4 | 100.0 / 99.2 | 100.0 / 98.8 | 100.0 / 100.0 |
| 1 | Off | Repeated cutoff | 40.6 / 44.5 | 59.4 / 55.5 | 50.0 / 50.0 | 50.0 / 50.0 |
| 1 | Off | Movie minus repeated cutoff | -21.9 / -27.3 | 31.2 / 32.8 | 4.7 / 2.7 | 10.9 / 11.7 |

### Crossed and ordinary transfer

Each crossed pair shares the selected actual return and addition as candidate endings. The last column reports the paired actual-minus-jittered difference in addition accuracy.

| Seed | Shadows | Trajectory comparison | Addition | Return | Balanced | Order | Addition difference, pp |
|---|---|---|---|---|---|---|---|
| 0 | On | hopper | 12.5 / 13.3 | 98.4 / 98.4 | 55.5 / 55.9 | 93.8 / 88.3 | -0.8 [-4.7, 3.1] |
| 0 | On | box | 33.6 / 31.2 | 91.4 / 90.6 | 62.5 / 60.9 | 92.2 / 93.8 | 2.3 [-2.3, 7.8] |
| 0 | On | same cutoff | 12.5 / 13.3 | 91.4 / 90.6 | 52.0 / 52.0 | 76.6 / 75.0 | -0.8 [-4.7, 3.1] |
| 0 | On | straight | 22.7 / 24.2 | 99.2 / 99.2 | 60.9 / 61.7 | 97.7 / 96.1 | -1.6 [-7.0, 3.9] |
| 0 | Off | hopper | 10.9 / 13.3 | 99.2 / 98.4 | 55.1 / 55.9 | 93.0 / 90.6 | -2.3 [-5.5, 0.0] |
| 0 | Off | box | 38.3 / 39.1 | 94.5 / 93.0 | 66.4 / 66.0 | 94.5 / 95.3 | -0.8 [-6.2, 3.9] |
| 0 | Off | same cutoff | 10.9 / 13.3 | 94.5 / 93.0 | 52.7 / 53.1 | 81.2 / 78.9 | -2.3 [-5.5, 0.0] |
| 0 | Off | straight | 28.1 / 30.5 | 99.2 / 99.2 | 63.7 / 64.8 | 99.2 / 98.4 | -2.3 [-7.0, 2.3] |
| 1 | On | hopper | 10.9 / 14.8 | 98.4 / 98.4 | 54.7 / 56.6 | 85.2 / 83.6 | -3.9 [-9.4, 1.6] |
| 1 | On | box | 34.4 / 34.4 | 94.5 / 94.5 | 64.5 / 64.5 | 89.1 / 89.1 | 0.0 [-5.5, 5.5] |
| 1 | On | same cutoff | 10.9 / 14.8 | 94.5 / 94.5 | 52.7 / 54.7 | 69.5 / 68.0 | -3.9 [-9.4, 1.6] |
| 1 | On | straight | 18.8 / 18.8 | 96.9 / 98.4 | 57.8 / 58.6 | 94.5 / 89.8 | 0.0 [-4.7, 4.7] |
| 1 | Off | hopper | 12.5 / 16.4 | 96.9 / 98.4 | 54.7 / 57.4 | 88.3 / 89.8 | -3.9 [-9.4, 1.6] |
| 1 | Off | box | 33.6 / 39.8 | 95.3 / 94.5 | 64.5 / 67.2 | 90.6 / 92.2 | -6.2 [-13.3, 0.0] |
| 1 | Off | same cutoff | 12.5 / 16.4 | 95.3 / 94.5 | 53.9 / 55.5 | 73.4 / 71.9 | -3.9 [-9.4, 1.6] |
| 1 | Off | straight | 14.8 / 17.2 | 96.9 / 97.7 | 55.9 / 57.4 | 93.8 / 93.0 | -2.3 [-6.2, 1.6] |

| Seed | Shadows | Ordinary incoming | Ordinary return | Balanced | Site | Site order |
|---|---|---|---|---|---|---|
| 0 | On | 65.6 / 67.4 | 99.6 / 99.6 | 82.6 / 83.5 | 79.1 / 79.5 | 96.1 / 96.1 |
| 0 | Off | 69.3 / 72.7 | 99.6 / 99.4 | 84.5 / 86.0 | 81.1 / 82.6 | 96.9 / 96.9 |
| 1 | On | 45.3 / 45.1 | 98.0 / 98.6 | 71.7 / 71.9 | 68.6 / 69.7 | 86.3 / 86.3 |
| 1 | Off | 46.1 / 47.3 | 97.7 / 98.0 | 71.9 / 72.7 | 71.1 / 72.3 | 87.5 / 87.9 |

The successful RTX 3090 rental ran 10.1 minutes and cost an estimated $0.03468 including transfer. The supervisor verified instance destruction and confirmed that the account had zero running instances. [Market quote](/mnt/data/jepamath/endpoint-targets/quote.json) · [Cloud ledger](/mnt/data/jepamath/endpoint-targets/status.log)
