# Can the predictor use its starting and current frames to forecast future occupancy?

The previous matched experiment improved single-movie forecasts of additions to 45–48% at 100k from 8–11% under ordinary regression. A separately fitted comparison of end candidates reached 81–90% on two plain seeds using the movie, initial context and repeated current frame. Test whether these reference contexts can improve a single predicted future embedding before any ending candidates are supplied.

Use the same frozen parent, 512 fit layouts, true video futures, hard negatives, schedule and objective as the earlier contrast arm. Match two 32-unit residuals with identical numbers of parameters and identical initialization. Both receive the original movie forecast. One additionally receives the difference between that forecast and each of its pre-action and repeated-current-frame forecasts. Supply zeros for these two differences in the matched ablation. Normalize each block independently across channels and add the output to the unmodified movie forecast. Use the same 100,000 updates, measuring at 5k and 30k as intermediate checkpoints. Report exact-future fit and test retrieval on each route to help distinguish failure to learn from failure to generalize.

Use 128 new held-out layouts (47-million seed range), balanced by count and side, with matched shadowed and shadow-free renders, independent jittered ending candidates and the same visible and pre-action checks. The 100k full model advances only if, in both lighting conditions, both site directions, incoming and return lower 95% layout-bootstrap bounds exceed 60%, visible per-site lower bounds exceed 75%, and paired improvements in both single-movie site choice and balanced occupancy over the ablation have positive lower bounds. Report performance when the movie is replaced by its repeated last frame. Success only without the movie would support a comparison of static layouts. An independent pretrained seed is required before progressing to occluded transfers.

## Results

All 128 fresh test layouts qualified. Supplying the two reference contexts improved both prespecified paired comparisons in both lighting conditions. At 100k the full model's site-choice gain over the ablation was 6.2 percentage points [1.2, 11.3] with shadows and 5.5 [0.8, 10.2] without. Its balanced occupancy gain was 6.8 [3.3, 10.2] and 6.2 [2.7, 9.8]. Single-movie incoming accuracy reached 61.3% with shadows and 62.1% without. The respective lower 95% bounds, 54.7% and 55.9%, fell below the predeclared 60% requirement.

| Model at 100k | Shadows | Correct site | Expects an addition | Correct return |
|---|---|---:|---:|---:|
| Untouched | On / off | 58.6 / 60.9 | 19.9 / 25.0 | 96.1 / 96.5 |
| Matched ablation | On / off | 68.8 / 70.7 | 48.4 / 51.2 | 98.4 / 98.0 |
| Reference contexts | On / off | 75.0 / 76.2 | 61.3 / 62.1 | 99.2 / 99.6 |

The full model chose an addition on 26.2% and 27.0% of incoming trials from the repeated current frame. Both site directions passed their individual lower bounds with the full movie. At 5k, 30k and 100k its shadow-on incoming rates were 60.5%, 62.5% and 61.3%. The smaller fit set shows evidence of a generalization gap on a like-for-like measurement. In training, the actual incoming future beat an alternative actual future on 85.4% and 89.3% of the two incoming routes. On fresh layouts the corresponding figures were 69.1% and 66.0% with shadows, and 71.9% and 66.4% without. These use the actual settled movies as alternatives on both splits. [All endpoint intervals and exact retrieval](/mnt/data/jepamath/context-future-s0/analysis-100000.json)

The next controlled intervention varies the number of distinct fit layouts while holding optimization length fixed. [Data-diversity protocol](2026-11-28-layout-scale.md) Both training arms completed and the supervisor verified teardown. The estimated rental cost was $0.0447. [Cloud ledger](/mnt/data/jepamath/context-future-s0/status.log)

For the reference-context predictor on 512 fit layouts, incoming accuracy moved only +0.8 points [−4.3, 5.9] from 5k to 100k on the lit test. The 30k-to-100k change was −1.2 [−3.9, 1.6]. The improvement over the movie-only model and the training-versus-test retrieval gap motivate the data-size experiment. [Paired changes over training](/mnt/data/jepamath/context-future-s0/training-intervals.json)

At the secondary 4.75 s descent cutoff, the reference-context model retained 75.8% and 82.8% incoming accuracy, above the untouched parent's 60.9% and 68.4%. Its 81.6% site accuracy at each light was lower than its ablation's 89.5%. Improving the early forecast can therefore carry a later localization cost. Track both phases as the work proceeds. [Secondary descent comparisons](/mnt/data/jepamath/context-future-s0/descent-contrasts.json)
