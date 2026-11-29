# Can the visible-trained patch-weighted forecasts predict one transfer behind a screen?

**Both independently trained models missed the screened confirmation.** Seed 0 correctly recognized 79.3% of incoming transfers and 39.1% of returns at the concealed 6.50 s cutoff. Its balanced accuracy improved by 9.2 percentage points over the repeated opaque image, with a 95% interval of 7.1–11.3 points. The prespecified lower bound was 10 points. Seed 1 recognized 51.4% of incoming transfers and 48.0% of returns. Its balanced accuracy was 49.7%, with a movie-minus-static difference of −0.3 points [−1.8, 1.2]. Both models chose both sites correctly when shown the settled ending. These results leave the prerequisite for a numerical-violation experiment unmet. [Frozen protocol](2026-11-28-screened-transfer.md) · [Original paired scores](/mnt/data/jepamath/hidden-one/patch-focus-results/screened.json)

The 52-million panel was allocated under the frozen ordinary-first decision. The 8,192-layout study missed its two-parent eligibility criterion. Both correctly located 100k heads passed the four ordinary endpoints in both lights, verified against their 256-layout raw scores. All 256 reserved layouts qualified with equal cell sizes, physically matched screened and open trajectories, shared candidate images, and identical final three frames across masked screened histories. The container used the ordinary candidate-independent forecast and uniform inference distance for all windows. [Panel allocation](2026-11-29-screened-patch-priority.md) · [Physical audit](/mnt/data/jepamath/hidden-one/qualification.json) · [Qualified weights and provenance](/mnt/data/jepamath/hidden-one/qualified-patch-focus/weights.json)

The open controls locate a second failure. At the 4.00 s cutoff the models recognized 96.3% and 97.3% of returns. At 6.50 s, when the tray was still visible, the full movies recognized 3.9% and 21.3%. Repeating the same late open picture restored return accuracy to 98.0% and 85.9%. The original adapter had been trained on early forecasts. The panel tests transfer to a later action phase as well as transfer behind an occluder. Late open histories produced large errors on their own. The paired tables report the separate effect of adding a screen and the timing differences. [All window, route and comparator scores](/mnt/data/jepamath/hidden-one/patch-screen-summary.json)

The repeated late opaque image yielded exactly 50% balanced accuracy and 50% site choice for each model. Keeping visible transport through 4.00 s and then repeating the common screen image gave 50.8% and 50.3% balanced accuracy. Seed 0 gained 8.4 points [6.2, 10.7] from the complete late movie relative to that truncated input, and seed 1 changed by −0.6 points [−2.2, 1.1]. The test supports some usable history for seed 0 and exposes poor return recognition. Reliable single-transfer prediction behind this screen failed to replicate.

## Primary concealed cutoff at 6.50 s

All outcomes are percentages. The balance contrast is a percentage-point change relative to the repeated opaque cutoff picture. Brackets give 95% confidence intervals from 10,000 whole-layout bootstrap samples.

| Seed | Incoming | Return | Balanced presence | Movie minus static balanced, pp | Site | Seed pass |
|---|---|---|---|---|---|---|
| 0 | 79.3 [74.6, 83.8] | 39.1 [33.6, 44.5] | 59.2 [57.1, 61.3] | 9.2 [7.1, 11.3] | 59.4 [57.0, 61.9] | Miss |
| 1 | 51.4 [46.1, 56.6] | 48.0 [42.6, 53.5] | 49.7 [48.2, 51.2] | -0.3 [-1.8, 1.2] | 52.0 [50.2, 53.7] | Miss |

| Seed | Revealed site A | Revealed site B | Revealed gate | Incoming gate | Return gate | History gate |
|---|---|---|---|---|---|---|
| 0 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | pass | pass | miss | miss |
| 1 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | pass | miss | miss | miss |

## Control contrasts

Every comparison uses the same 256 layouts and model checkpoint. The carry-only control retains visible transport through 4.00 s and repeats the common screen image for the rest of the input. All changes below are percentage points.

| Seed | Comparison | Incoming | Return | Balanced presence | Site |
|---|---|---|---|---|---|
| 0 | Screened movie minus repeated late frame | 64.1 [59.0, 69.1] | -45.7 [-51.0, -40.4] | 9.2 [7.1, 11.3] | 9.4 [7.0, 11.9] |
| 0 | Screened late minus open late | -20.7 [-25.4, -16.2] | 35.2 [29.3, 41.0] | 7.2 [4.9, 9.7] | -28.9 [-32.4, -25.4] |
| 0 | Full screened movie minus carry only | 7.4 [4.9, 10.2] | 9.4 [5.9, 13.1] | 8.4 [6.2, 10.7] | 8.4 [5.7, 11.3] |
| 1 | Screened movie minus repeated late frame | 13.7 [8.2, 19.1] | -14.3 [-20.3, -8.4] | -0.3 [-1.8, 1.2] | 2.0 [0.2, 3.7] |
| 1 | Screened late minus open late | -40.8 [-46.5, -35.2] | 26.8 [19.9, 33.6] | -7.0 [-9.9, -4.3] | -40.6 [-43.4, -37.9] |
| 1 | Full screened movie minus carry only | -5.9 [-8.4, -3.3] | 4.7 [1.8, 7.6] | -0.6 [-2.2, 1.1] | 3.5 [1.6, 5.5] |

## All frozen input windows

Early and late are the 4.00 s and 6.50 s cutoffs. The revealed comparison uses the actual settled observation and independent candidate endings. The static and pre-action comparisons use repeated or shared starting frames.

| Seed | Condition | Input | Incoming | Return | Balanced presence | Site |
|---|---|---|---|---|---|---|
| 0 | open | Revealed | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | open | Pre-action | 2.0 [0.8, 3.5] | 98.0 [96.5, 99.2] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 0 | open | Early movie | 87.7 [84.4, 90.8] | 96.3 [94.1, 98.2] | 92.0 [90.0, 93.8] | 81.6 [78.5, 84.6] |
| 0 | open | Repeated early | 17.6 [14.1, 21.3] | 97.5 [95.7, 99.0] | 57.5 [55.8, 59.4] | 64.1 [61.1, 67.2] |
| 0 | open | Late movie | 100.0 [100.0, 100.0] | 3.9 [2.0, 6.1] | 52.0 [51.0, 53.0] | 88.3 [85.5, 90.8] |
| 0 | open | Repeated late | 100.0 [100.0, 100.0] | 98.0 [96.5, 99.2] | 99.0 [98.2, 99.6] | 99.8 [99.4, 100.0] |
| 0 | hidden | Revealed | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | hidden | Pre-action | 2.0 [0.8, 3.5] | 98.0 [96.5, 99.2] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 0 | hidden | Early movie | 76.6 [72.1, 80.9] | 62.5 [57.0, 67.8] | 69.5 [67.0, 72.1] | 70.1 [67.0, 73.0] |
| 0 | hidden | Repeated early | 44.3 [38.9, 49.6] | 67.0 [61.9, 72.1] | 55.7 [53.6, 57.8] | 58.8 [55.9, 61.7] |
| 0 | hidden | Late movie | 79.3 [74.6, 83.8] | 39.1 [33.6, 44.5] | 59.2 [57.1, 61.3] | 59.4 [57.0, 61.9] |
| 0 | hidden | Repeated late | 15.2 [11.7, 18.9] | 84.8 [81.1, 88.3] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 0 | hidden | Transport then covered | 71.9 [66.8, 76.8] | 29.7 [24.6, 34.8] | 50.8 [49.4, 52.1] | 51.0 [49.4, 52.7] |
| 1 | open | Revealed | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 1 | open | Pre-action | 14.1 [10.5, 17.6] | 85.9 [82.4, 89.5] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 1 | open | Early movie | 64.8 [60.4, 69.5] | 97.3 [95.5, 98.6] | 81.1 [78.7, 83.4] | 72.9 [69.7, 76.0] |
| 1 | open | Repeated early | 68.6 [64.1, 73.0] | 68.0 [63.1, 72.9] | 68.3 [65.9, 70.7] | 58.8 [56.1, 61.5] |
| 1 | open | Late movie | 92.2 [89.5, 94.7] | 21.3 [17.0, 26.0] | 56.7 [54.3, 59.3] | 92.6 [90.2, 94.7] |
| 1 | open | Repeated late | 98.8 [97.7, 99.8] | 85.9 [82.4, 89.5] | 92.4 [90.5, 94.1] | 97.5 [96.1, 98.6] |
| 1 | hidden | Revealed | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 1 | hidden | Pre-action | 14.1 [10.5, 17.6] | 85.9 [82.4, 89.5] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 1 | hidden | Early movie | 37.5 [32.4, 42.6] | 78.1 [73.4, 82.6] | 57.8 [56.1, 59.7] | 56.4 [54.1, 58.8] |
| 1 | hidden | Repeated early | 68.0 [63.3, 72.7] | 41.6 [36.5, 46.7] | 54.8 [53.1, 56.4] | 53.5 [51.2, 55.9] |
| 1 | hidden | Late movie | 51.4 [46.1, 56.6] | 48.0 [42.6, 53.5] | 49.7 [48.2, 51.2] | 52.0 [50.2, 53.7] |
| 1 | hidden | Repeated late | 37.7 [32.6, 43.0] | 62.3 [57.0, 67.4] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 1 | hidden | Transport then covered | 57.2 [52.0, 62.3] | 43.4 [38.1, 48.8] | 50.3 [49.3, 51.4] | 48.4 [46.9, 50.0] |

## Exploratory timing contrasts

After inspecting the prespecified results, we compared the same layouts across the standard timing windows. The intervals below describe paired percentage-point differences. The screened confirmation decision uses the original late-cutoff tests above.

| Seed | Window comparison | Incoming | Return | Balanced presence | Site |
|---|---|---|---|---|---|
| 0 | Open late movie minus repeated late frame | 0.0 [0.0, 0.0] | -94.1 [-96.5, -91.6] | -47.1 [-48.2, -45.8] | -11.5 [-14.3, -9.0] |
| 0 | Open late movie minus early movie | 12.3 [9.2, 15.6] | -92.4 [-95.1, -89.5] | -40.0 [-42.2, -37.7] | 6.6 [2.7, 10.5] |
| 0 | Screened late movie minus early movie | 2.7 [-3.1, 8.6] | -23.4 [-30.3, -16.4] | -10.4 [-13.6, -7.0] | -10.7 [-14.6, -6.8] |
| 0 | Screened early movie minus open early movie | -11.1 [-15.8, -6.6] | -33.8 [-39.3, -28.3] | -22.5 [-25.4, -19.5] | -11.5 [-14.8, -8.2] |
| 1 | Open late movie minus repeated late frame | -6.6 [-9.4, -4.1] | -64.6 [-69.9, -59.2] | -35.6 [-38.6, -32.7] | -4.9 [-7.0, -2.9] |
| 1 | Open late movie minus early movie | 27.3 [22.3, 32.4] | -76.0 [-80.5, -71.1] | -24.3 [-27.8, -20.7] | 19.7 [15.8, 23.6] |
| 1 | Screened late movie minus early movie | 13.9 [7.2, 20.3] | -30.1 [-36.3, -24.0] | -8.1 [-10.4, -5.9] | -4.5 [-7.4, -1.8] |
| 1 | Screened early movie minus open early movie | -27.3 [-33.4, -21.3] | -19.1 [-23.6, -14.6] | -23.2 [-25.9, -20.5] | -16.4 [-19.9, -12.9] |

The fresh market comparison projected $0.0746 for 30 minutes on demand and $0.0878 for interruptible compute. The one on-demand RTX 3090 ran on machine 110498, at $0.1452/hour with disk. All 512 model-layout evaluations completed, taking 5.9 minutes of rental time at an estimated $0.01664 including transfer. The supervisor verified destruction of instance 63106882 and confirmed that the account had zero running instances. [Market comparison](/mnt/data/jepamath/hidden-one/quote-patch-focus.json) · [Cloud ledger](/mnt/data/jepamath/hidden-one/status-patch-focus.log)
