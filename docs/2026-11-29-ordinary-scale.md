# Does broader ordinary experience replicate across pretrained seeds?

The prior increase from 512 to 2,048 distinct training layouts improved incoming forecasts on both pretrained seeds. Seed 1 still missed the visible criterion. The mixed-motion study changes both the curriculum and predictor to address a separate weakness on reversed paths. If either intact mixed-motion seed misses the ordinary visible criterion at 100,000 updates, test the original architecture with 8,192 ordinary training layouts. If both mixed-motion seeds pass, prioritize their frozen screened evaluation. Rendering possible future inputs can proceed while that decision is pending.

Keep the first 2,048 fit layouts exactly as archived. Add 6,144 from the 64-million seed range, equally distributed over the four starting-count and hopper-side combinations and two lighting conditions. Interleave the additions in groups of 512 laid out like the original pool. Fix the rank-32 context residual, pretrained parents, actual-future contrastive objective, initialization, learning-rate schedule, batch size, and 100,000 updates used in the earlier layout-size experiment. Draw integer training indices from the larger set with the earlier generator seed. Taking those indices modulo 2,048 reproduces every draw in the earlier expanded arm, so its saved heads supply the matched comparison on new test movies. Both dataset sizes see the same number of updates.

Before evaluating, reserve 256 unseen ordinary layouts from the 65-million seed range. Test identical layouts and both lights on both pretrained seeds. Freeze all inputs and checkpoint hashes. At 5,000, 30,000 and 100,000 updates report site choice by incoming route, incoming occupancy, return occupancy, pooled balanced occupancy, repeated-frame and pre-action controls, revealed controls, and paired differences between data sizes. The 100,000-update evaluation governs decisions.

For a replicated diversity effect, require the paired 95% lower bound for the incoming gain to exceed zero for both seeds in both lights. Require site choice to stay within the previously used five-point noninferiority margin. For screened eligibility use the same absolute visible criteria as before. The lower bounds must exceed 75% on both revealed site choices and 60% on both early site choices, pooled incoming occupancy and return occupancy, on each seed in each light. A layout-bootstrap interval measures precision over scenes. Report the two pretrained seeds individually. If either fails, preserve the result and reassess the first failed ability before further training. A successful ordinary result qualifies these frozen checkpoints for the screened test. It cannot establish sensitivity to matched frame order or abstract quantity.

The local render and hash checks incur no rental cost. Any cloud launch will be preceded by a current interruptible/on-demand cost comparison under the cumulative budget.

## Results on 256 fresh ordinary layouts

Increasing the ordinary fit set from 2,048 to 8,192 improved seed 0’s incoming forecasts at the primary 100,000-update checkpoint. Seed 1 gained 0.2 and 0.8 percentage points, with intervals crossing zero. The incoming lower bounds on seed 1 were 53.1% under shadows and 56.8% without shadows, below the 60% criterion. Both seeds preserved site choice and correctly scored most returns. The replicated diversity and screened-evaluation gates stayed closed.

Both parents used the same 256 reserved layouts in both lighting conditions. Entries are percentages with paired layout-bootstrap 95% intervals. The cutoffs and diversity tests above were fixed in advance. Each arrow follows the change from the archived 2,048-layout head to the 8,192-layout head at the same optimizer step.

| Seed | Lighting | 5k incoming | 30k incoming | 100k incoming | 100k paired gain (points) |
|---|---|---:|---:|---:|---:|
| 0 | Shadow | 61.9 → 67.6 | 69.1 → 72.7 | 68.9 → 74.4 | 5.5 [2.7, 8.2] |
| 0 | No shadow | 68.2 → 70.3 | 72.7 → 73.2 | 73.8 → 77.7 | 3.9 [1.0, 6.8] |
| 1 | Shadow | 48.8 → 51.4 | 52.5 → 58.4 | 58.0 → 58.2 | 0.2 [-2.5, 2.9] |
| 1 | No shadow | 49.4 → 53.5 | 55.9 → 59.4 | 60.5 → 61.3 | 0.8 [-1.8, 3.3] |

### Absolute thresholds at 100,000 updates

The first two site columns use the two box-landing routes in their archived order. The revealed control is the weaker route’s lower confidence bound. Every early site, incoming and return lower bound must exceed 60%, and both revealed site lower bounds must exceed 75%.

| Seed | Lighting | Early site 1 | Early site 2 | Incoming | Correct return | Balanced | Revealed lower bound | Eligible |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 0 | Shadow | 86.3 [82.0, 90.6] | 83.2 [78.5, 87.5] | 74.4 [70.1, 78.5] | 99.6 [99.0, 100.0] | 87.0 [84.9, 89.1] | 100.0 | pass |
| 0 | No shadow | 85.9 [81.2, 90.2] | 84.4 [79.7, 88.7] | 77.7 [73.8, 81.6] | 99.2 [98.4, 99.8] | 88.5 [86.4, 90.4] | 100.0 | pass |
| 1 | Shadow | 72.3 [66.8, 77.7] | 73.4 [68.0, 78.9] | 58.2 [53.1, 63.3] | 98.2 [96.7, 99.4] | 78.2 [75.7, 80.7] | 100.0 | miss |
| 1 | No shadow | 75.8 [70.7, 80.9] | 74.6 [69.1, 79.7] | 61.3 [56.8, 66.0] | 97.9 [96.1, 99.2] | 79.6 [77.2, 81.9] | 100.0 | miss |

### Controls and paired site changes

Site difference and movie–still balanced difference are scene-paired percentage points. Still and pre-action values are the balanced occupancy point estimates. A site-difference lower bound above −5 points passes the prespecified margin.

| Seed | Lighting | 100k site change | Movie − still balanced | Still balanced | Pre-action balanced | Revealed balanced |
|---|---|---:|---:|---:|---:|---:|
| 0 | Shadow | 1.8 [-0.4, 3.9] | 25.1 [22.7, 27.5] | 61.9 | 50.0 | 100.0 |
| 0 | No shadow | 1.6 [-0.2, 3.3] | 25.9 [23.5, 28.2] | 62.6 | 50.0 | 100.0 |
| 1 | Shadow | 0.2 [-2.0, 2.3] | 9.1 [6.4, 11.7] | 69.1 | 50.0 | 99.4 |
| 1 | No shadow | 1.4 [-0.8, 3.5] | 7.8 [5.3, 10.4] | 71.8 | 50.0 | 99.3 |

### Checkpoints and compute

- Seed 0 used machine 134131, 35.8 minutes, and $0.1228 including logged transfer. Manifest `81dc0a60fe050f6a88eef02ac249187922a31ab61e89803570b5121736c1ce3d`, 100k head `7d8eba7d517ce66361e3ea3ee90ee64e087fe460facf58c4c6c5383790add3c8`.
- Seed 1 used machine 156632, 30.1 minutes, and $0.1530 including logged transfer. Manifest `c31766fc270916e3af49fdbe7111461c1c27c6b9d67a4d49b0852f2e7c96f451`, 100k head `bdd2ac8230de5d571dd8c7e7e61e62e592e046591beabe397249c69b7ecae42c`.

The detailed test reports and scored arrays are under `/mnt/data/jepamath/ordinary-scale/s{0,1}/`. The source branch is `experiment/ordinary-scale`. Both controls, every early checkpoint and every per-stratum estimate are retained there. The input archive was uploaded once and both instances used it.

At 30,000 updates the larger training set helped seed 1 by 5.9 points under shadows and 3.5 points without shadows. Between 30,000 and 100,000 updates its smaller-set head reached almost the same incoming accuracy as its larger-set head on these same held-out scenes. A transient training advantage on this parent accounts for the difference between checkpoints.

The 01:18 UTC pre-rental comparison projected $0.3430 and $0.3992 on the selected proven on-demand machines at 1.75 hours including transfer, against $0.3073 for the cheapest proven interruptible alternative. The faster host finished 5.7 minutes sooner and incurred $0.0535 in transfer charges. The two jobs ran to completion on the first attempt and cost $0.2758 combined. Each job had a $1.50 ceiling and a three-hour wall limit. The account inventory confirmed teardown of both ordinary instances, 63103448 and 63103450. Final reports include native, repeated-frame, pre-action, descent and revealed views.
