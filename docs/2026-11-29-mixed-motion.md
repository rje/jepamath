# Can true correspondence between moving histories and their futures improve a forecast across trajectories?

The experiment trains two copies of each already expanded 100k local forecast adapter. The encoder, original predictor, and target encoder stay frozen. Both arms add the same rank-32 correction: average the original expanded adapter's movie-minus-repeated-frame embedding difference across the box's valid patches, normalize its channels and project it through a bias-free two-layer network. Initialize the second projection to zero so all initial forecasts reproduce the prior model. Add the projected vector to each predicted patch. No candidate or simulator count enters prediction. Train the inherited local adapter and the new projection jointly.

Use 100k AdamW updates per arm, batch 16 groups, the earlier cosine schedule and the existing patchwise actual-future distance plus a contrast against the other actual futures in each group. Take 50% of draws from the existing 2,048 ordinary training layouts, 25% from 256 exact-order layouts (56-million seed range), and 25% from 512 crossed layouts (59-million). A crossed draw uses either the hopper-side return and addition or the box-side return and addition. Exclude both straight-control routes from crossed training. Keep the two complete histories and candidate-independent actual future targets in each binary group. Assign one lighting condition per new fit layout, balanced by cell. In the control arm exchange the two true futures for a fixed, balanced half of exact and crossed fit pairs within each scene/lighting stratum. Half the assignments remain intact. Ordinary targets always retain true correspondence. Use identical groups, optimizer schedule, and initialization in both arms. Save 5k, 30k and 100k milestones. The 100k checkpoint is primary.

Reserve three disjoint confirmation panels in both lights before scoring. The 61-million ordinary panel has 256 layouts. Retain the existing lower 95% bounds above 75% for revealed per-site choices, above 60% for early per-site choices, pooled incoming occupancy, and returns. Report the intact-minus-shuffled and intact-minus-starting-checkpoint differences. Flag any loss exceeding the prespecified 5-point noninferiority allowance at the lower bound for site or incoming performance relative to the starting parent. Report full per-endpoint results even if a combined criterion fails.

Use 128 exact-order layouts from the 62-million range and 128 crossed layouts from the 63-million range. On the exact pairs require lower bounds above 60% on movie ordering and the absolute incoming and return judgments. On the crossed pairs require these three lower bounds separately at both penultimate positions, plus ordering above 60% on the identical-cutoff diagonal. Require positive lower bounds on intact-minus-shuffled movie ordering on exact pairs and the crossed diagonal. Check the revealed controls for each class at the 75% bound. Report the crossed straight controls and repeated-current-frame performance separately. The original ordinary visible threshold alone governs eligibility for the bounded screened pilot: both independent seeds must pass its four absolute endpoints in both lights at 100k. Report ordinary retention separately. The new exact and crossed gates establish whether the mixed intervention learned generalizable frame order, and the contrast with shuffled futures tests its dependence on correct correspondence. A visible pass on its own supports the screened pilot; the frame-order claim needs the independent trajectory evidence. All intervals resample whole layouts, preserving their route/lighting correspondence. Variation across these two pretraining seeds is reported individually.

## Results on 512 held-out layouts

Each row describes one independently pretrained model and one lighting condition at the prespecified 100,000-update checkpoint. Values are percentages, with paired whole-layout 95% intervals in brackets. All 2,816 fit layouts and 512 confirmation layouts had distinct scene seeds. The simulation rejected 207 of the exact-order fit draws and 82 of the exact-order confirmation draws because their observed frame multisets differed. The retained exact and crossed trajectories passed the image-based direction check in both lights. [Scene qualification](/mnt/data/jepamath/mixed-motion/qualification.json)

### Ordinary visible forecast

| Seed | Shadows | Revealed site A | Revealed site B | Early site A | Early site B | Early incoming, 95% CI | Early return |
|---|---|---|---|---|---|---|---|
| 0 | On | 100.0 | 100.0 | 80.1 | 78.9 | 67.4 [62.9, 71.7] | 99.6 |
| 0 | Off | 100.0 | 100.0 | 84.0 | 81.2 | 72.7 [68.6, 76.6] | 99.4 |
| 1 | On | 100.0 | 100.0 | 66.8 | 72.7 | 45.1 [40.2, 50.0] | 98.6 |
| 1 | Off | 100.0 | 100.0 | 69.1 | 75.4 | 47.3 [42.2, 52.3] | 98.0 |

### Trajectory transfer

Exact ordering and shared-cutoff ordering measure how often two histories rank in the correct relative order. Addition and return accuracy measure the decision for one history.

| Seed | Shadows | Exact order, 95% CI | Exact addition, 95% CI | Exact return | Shared cutoff order, 95% CI | Hopper-side order | Box-side order |
|---|---|---|---|---|---|---|---|
| 0 | On | 58.6 [50.0, 67.2] | 8.6 [3.9, 14.1] | 91.4 | 75.0 [67.2, 82.0] | 88.3 | 93.8 |
| 0 | Off | 53.1 [44.5, 61.7] | 8.6 [3.9, 14.1] | 89.8 | 78.9 [71.9, 85.9] | 90.6 | 95.3 |
| 1 | On | 57.0 [48.4, 65.6] | 20.3 [13.3, 27.3] | 85.9 | 68.0 [59.4, 75.8] | 83.6 | 89.1 |
| 1 | Off | 61.7 [53.1, 70.3] | 17.2 [10.9, 24.2] | 88.3 | 71.9 [64.1, 79.7] | 89.8 | 92.2 |

| Seed | Shadows | Hopper-side return | Hopper-side addition | Box-side return | Box-side addition | Straight return | Straight addition | Straight order |
|---|---|---|---|---|---|---|---|---|
| 0 | On | 98.4 | 13.3 | 90.6 | 31.2 | 99.2 | 24.2 | 96.1 |
| 0 | Off | 98.4 | 13.3 | 93.0 | 39.1 | 99.2 | 30.5 | 98.4 |
| 1 | On | 98.4 | 14.8 | 94.5 | 34.4 | 98.4 | 18.8 | 89.8 |
| 1 | Off | 98.4 | 16.4 | 94.5 | 39.8 | 97.7 | 17.2 | 93.0 |

### Paired checkpoint contrasts

All values are percentage-point differences with 95% intervals. The first two columns compare the two 100k continuations. The last two compare the intact continuation with its starting adapter.

| Seed | Shadows | Exact order vs shuffled | Shared cutoff order vs shuffled | Ordinary incoming vs start | Ordinary site vs start |
|---|---|---|---|---|---|
| 0 | On | 10.9 [0.8, 21.9] | 25.8 [14.8, 36.7] | -3.7 [-6.8, -0.6] | -4.3 [-7.0, -1.6] |
| 0 | Off | 7.8 [-3.1, 18.8] | 26.6 [15.6, 36.7] | -2.7 [-5.7, 0.0] | -3.1 [-5.9, -0.6] |
| 1 | On | 28.1 [16.4, 39.8] | 46.9 [37.5, 56.2] | -8.6 [-12.5, -4.9] | -3.3 [-6.2, -0.6] |
| 1 | Off | 30.5 [18.0, 42.2] | 50.8 [40.6, 60.2] | -7.6 [-11.7, -3.5] | -0.6 [-3.5, 2.3] |

### Learning milestones

Each cell gives ordinary incoming recognition, exact order and shared-cutoff order in that sequence.

| Seed | Shadows | 5k | 30k | 100k |
|---|---|---|---|---|
| 0 | On | 69.1 / 50.0 / 78.1 | 68.2 / 56.2 / 75.0 | 67.4 / 58.6 / 75.0 |
| 0 | Off | 73.6 / 49.2 / 76.6 | 73.2 / 48.4 / 77.3 | 72.7 / 53.1 / 78.9 |
| 1 | On | 43.8 / 48.4 / 68.8 | 45.5 / 53.9 / 68.8 | 45.1 / 57.0 / 68.0 |
| 1 | Off | 45.3 / 52.3 / 67.2 | 47.7 / 56.2 / 69.5 | 47.3 / 61.7 / 71.9 |

### Decisions

Only seed 0 cleared the four absolute ordinary visible thresholds in both light conditions. Seed 1 cleared the revealed site, early site and return thresholds in both, and missed incoming occupancy in both. This mixed-motion model therefore falls short of the two-seed condition for a bounded screened pilot. Both parents also missed the separate five-point noninferiority condition for ordinary retention. Seed 1 lost 8.6 percentage points of incoming recognition with shadows and 7.6 points without relative to its pre-continuation forecast. [Endpoint summaries and intervals](/mnt/data/jepamath/mixed-motion/endpoint-summary.json)

Neither parent passed the independent trajectory-generalization test. All revealed trajectory controls qualified. Both learned a sizable preference for the correct direction in the crossed geometry, especially relative to the shuffled control, yet each forecast continued to select an unchanged ending for most genuine additions. On exact-order pairs seed 1 showed a positive intact-minus-shuffled ordering advantage in both light settings, while seed 0's shadow-free interval included zero. This experiment supports learning some correspondence between motion and outcomes, specifically the crossed comparisons in both parents. The observed absolute addition accuracy leaves reliable incoming-event prediction unresolved. [Seed 0 results](/mnt/data/jepamath/mixed-motion/s0/analysis-100000.json) · [Seed 1 results](/mnt/data/jepamath/mixed-motion/s1/analysis-100000.json)

Both on-demand RTX 3090 jobs completed 200,000 optimizer updates apiece and returned the original, 5k, 30k and 100k score files and trained checkpoints. The supervisor estimated $0.13165 for seed 0 and $0.15030 for seed 1, a total of $0.28195. Both instance destructions were verified. No running instance remained at the close of the second job. [Seed 0 ledger](/mnt/data/jepamath/mixed-motion/s0/status.log) · [Seed 1 ledger](/mnt/data/jepamath/mixed-motion/s1/status.log)
