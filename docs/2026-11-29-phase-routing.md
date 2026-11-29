# Can two frozen predictors selected by observed movement pass both ordinary views?

The 69-million confirmation identified complementary weaknesses in two previously frozen predictors. An exploratory input-only check on previously used movies suggested that observed movement in the last three frames distinguishes the ordinary approach from rest. The new confirmatory test uses 256 independent ordinary layouts in the 71-million range, 64 for each combination of one or two starting objects and left or right hopper. Render each in both lights with the unchanged physical protocol. Neither inputs nor weights are selected by the 71-million model outcomes.

Each forecast uses its 20 observed 128-pixel RGB frames with the hopper masked. For that individual forecast, inspect the last three frames. If any pixel outside the hopper changes by more than 10 in any channel on either successive frame interval, use its pretrained parent’s original, correctly located patch-weighted 100,000-update MotionForecast. Otherwise use the same parent’s 100,000-update varied-phase MotionForecast. Apply this rule to every natural, repeated-current and pre-action view. The rule sees no clock, route labels, candidate images or site metadata. Score the chosen forecast and both frozen constituents with the unchanged uniform whole-box distance and balanced set of four jitters per candidate. The revealed ending uses the native target encoder directly.

The early natural context ends at 4.00 seconds and the late context takes frames 7 through 26 inclusive, ending at 6.50 seconds. For the routed system require lower two-sided 95% whole-layout bootstrap bounds above 75% on both revealed site choices and above 60% on both movie site choices, pooled incoming occupancy, and return occupancy. Each pretrained parent must pass every criterion at both times under both lights. Report the individual thresholds, each constituent and paired within-layout comparisons with both, all control views and route counts for each history. The result judges an explicitly engineered, frozen system. No optimizer updates or intermediate checkpoints enter it.

## Results on 256 independent 71-million layouts

The frozen system cleared seven of eight parent, phase and illumination combinations. Seed 1's early incoming accuracy with shadows was 63.7% [59.0, 68.2], missing the required lower bound above 60%. Its unshadowed counterpart passed. Seed 0 passed both early conditions and both parents passed both late conditions. The two-parent requirement for the 72-million screened confirmation remains unmet.

Each entry is a percentage or a paired percentage-point difference, with 95% whole-layout bootstrap intervals. Both parents saw the same 256 layouts and both lights.

| Seed | Phase | Lighting | Incoming | Return | Balanced | Site 1 | Site 2 | Revealed sites (lower bounds) | Pass |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| 0 | early | lit | 85.4 [81.8, 88.7] | 98.4 [97.1, 99.4] | 91.9 [90.1, 93.6] | 79.7 [74.6, 84.4] | 80.1 [75.0, 84.8] | 100.0/100.0 | pass |
| 0 | early | unshadowed | 87.3 [84.2, 90.2] | 97.9 [96.1, 99.2] | 92.6 [90.8, 94.1] | 82.4 [77.3, 87.1] | 81.6 [77.0, 86.3] | 100.0/100.0 | pass |
| 0 | late | lit | 99.8 [99.4, 100.0] | 99.0 [98.0, 99.8] | 99.4 [98.9, 99.8] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0/100.0 | pass |
| 0 | late | unshadowed | 99.8 [99.4, 100.0] | 99.4 [98.6, 100.0] | 99.6 [99.2, 99.9] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0/100.0 | pass |
| 1 | early | lit | 63.7 [59.0, 68.2] | 97.5 [95.7, 98.8] | 80.6 [78.2, 82.9] | 72.7 [67.2, 78.1] | 68.4 [62.5, 73.8] | 100.0/100.0 | incoming missed |
| 1 | early | unshadowed | 65.8 [61.1, 70.3] | 98.0 [96.5, 99.4] | 81.9 [79.6, 84.2] | 75.8 [70.3, 80.9] | 67.6 [61.7, 73.4] | 100.0/100.0 | pass |
| 1 | late | lit | 98.4 [97.3, 99.4] | 97.5 [95.7, 98.8] | 97.9 [97.0, 98.8] | 100.0 [100.0, 100.0] | 99.6 [98.8, 100.0] | 100.0/100.0 | pass |
| 1 | late | unshadowed | 98.0 [96.9, 99.2] | 98.0 [96.5, 99.4] | 98.0 [97.1, 98.9] | 99.6 [98.8, 100.0] | 99.2 [98.0, 100.0] | 100.0/100.0 | pass |

### Paired comparisons with each fixed head

The constituent columns show incoming and return accuracy in that order. The paired differences concern balanced accuracy on the same movies. The full reports include paired differences for each endpoint, the static and pre-action controls, and the route-wise results.

| Seed | Phase | Lighting | Located incoming / return | Varied incoming / return | Routed − located balanced | Routed − varied balanced | Routed movie − still balanced |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | early | lit | 85.4 / 98.4 | 81.6 / 98.0 | 0.0 [0.0, 0.0] | 2.1 [0.7, 3.4] | 39.6 [37.6, 41.6] |
| 0 | early | unshadowed | 87.3 / 97.9 | 86.5 / 98.6 | 0.0 [0.0, 0.0] | 0.0 [-1.2, 1.2] | 40.4 [38.5, 42.3] |
| 0 | late | lit | 99.8 / 3.5 | 99.8 / 99.0 | 47.8 [46.7, 48.7] | 0.0 [0.0, 0.0] | -0.6 [-1.1, -0.2] |
| 0 | late | unshadowed | 99.8 / 2.9 | 99.8 / 99.4 | 48.2 [47.3, 49.1] | 0.0 [0.0, 0.0] | -0.4 [-0.8, -0.1] |
| 1 | early | lit | 63.7 / 97.5 | 64.5 / 97.9 | 0.0 [0.0, 0.0] | -0.6 [-2.0, 0.9] | 20.0 [17.5, 22.5] |
| 1 | early | unshadowed | 65.8 / 98.0 | 64.1 / 98.0 | 0.0 [0.0, 0.0] | 0.9 [-0.8, 2.5] | 20.6 [18.2, 23.0] |
| 1 | late | lit | 91.0 / 35.0 | 98.4 / 97.5 | 35.0 [31.9, 37.9] | 0.0 [0.0, 0.0] | 0.0 [-0.8, 0.8] |
| 1 | late | unshadowed | 92.6 / 29.7 | 98.0 / 98.0 | 36.9 [34.2, 39.6] | 0.0 [0.0, 0.0] | 0.5 [-0.3, 1.4] |

### Expert selection from the actual masked observations

Counts give the number of queries sent to the original located head, in the order return, site A, site B. Each cell contains 256 queries per route. The remaining queries went to the varied-phase head. Both parents received identical selections.

| Phase and lighting | Natural movie | Repeated current frame | Pre-action |
|---|---:|---:|---:|
| early/lit | 256 / 256 / 256 | 0 / 0 / 0 | 0 / 0 / 0 |
| early/unshadowed | 256 / 256 / 256 | 0 / 0 / 0 | 0 / 0 / 0 |
| late/lit | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| late/unshadowed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

On these movies the per-query movement flag separated the two natural phases exactly. Accordingly the system inherited the located head’s early forecasts and the varied head’s late forecasts, including their individual errors. All pre-action site and balanced scores were 50%. The late complete movie’s balanced advantage over a repeated current image ranged from −0.6 to +0.5 points. Late ordinary accuracy alone gives limited evidence about dependence on earlier motion.

After the primary decision, we counted disagreement on the specific failed early/shadow incoming condition. Of its 512 incoming judgments, both heads were correct on 306 (59.8%), only the located head was correct on 20 (3.9%), only the varied head on 24 (4.7%), and both chose the unchanged box on 162 (31.6%). These descriptive counts suggest largely shared errors for this parent and condition.

### Provenance and compute

The 256 layouts qualified without exclusions. The input manifest SHA-256 is `8d1d6c4b215fa2f5c9527e7dee9743614defc416d3037377a80b150aba5547c0`. Each source checkpoint was verified against its original training step, parent-specific stamp and raw-result certificate. Every routed score row agreed exactly with its selected constituent. As a separate implementation check, all 16 combinations of model, phase and view reproduced archived candidate orderings on one 69-million movie, with maximum CPU-versus-GPU distance discrepancy below 0.00017.

The pre-rental 30-minute estimate including transfer was $0.0792 on demand and $0.0878 interruptible. The selected RTX 3090 completed in 5.35 minutes, at $0.0156 total with transfer. Instance 63111230 was destroyed and the supervisor verified an empty account inventory. The scoring commit is `a969e1d` on `experiment/phase-routing`. The 70-million and 72-million screen panels retain independent allocation rules. [Physical qualification](/mnt/data/jepamath/phase-routing/qualification.json) · [Seed 0](/mnt/data/jepamath/phase-routing/analysis-plain0.json) · [Seed 1](/mnt/data/jepamath/phase-routing/analysis-plain1.json) · [Rental ledger](/mnt/data/jepamath/phase-routing/status.log)
