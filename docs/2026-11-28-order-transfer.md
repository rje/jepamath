# Transfer of exact-order learning to the fixed position and direction panel

Freeze this forward-only study before inspecting either fitting outcome. Use the previously fixed 96 position-direction layouts in both lights, the original two pretrained parents and their 100k expanded-layout forecast corrections. Apply the four frozen linear corrections trained on the separate 56M exact-order set: matched and shuffled future correspondences, each with and without the ordinary retention term. The source and target panel identities are fixed in the scorer. Each single-movie prediction is produced before viewing its candidate endings.

Use the six original routes in their fixed order and the independent two-ending bank. Report incoming-over-return preference at both matched penultimate locations, on the common-cutoff diagonal and on ordinary direct transfers. Report per-route incoming/return accuracy, returned versus added margins, balanced accuracy and position effects. Repeat the last image, repeat the penultimate image, and use the true settled endings as controls. The two static modes are calibrated as static inputs through each frozen correction. Quantify changes against the original predictor and the corresponding shuffled fit using paired layout bootstrap intervals. All intervention arms and both seeds are reported. A descriptive improvement transferred if the paired fit's direction-order advantage over shuffled is positive at its lower 95% bound in all three crossed comparisons in both lights; report absolute ordering and retention separately. Reusing this existing development panel cannot establish performance on an untouched advancement test.

Maximum cloud cost is $0.40 with 12 minutes total walltime. Stage the dataset and code first; check the current interruptible and on-demand market immediately before an authorized launch.

## Outcome

All 96 layouts were scored for both parents in both lighting conditions. Values below report percentage ordering the incoming movie above the returning movie, with shadows on / off. The three crossed measures require discriminating direction at two fixed penultimate locations and across the diagonal where the cutoff image is identical.

| Seed | Correction | Near hopper | Near box | Identical cutoff | Ordinary straight |
|---|---|---:|---:|---:|---:|
| 0 | Original | 79.2 / 81.2 | 90.6 / 89.6 | 55.2 / 57.3 | 92.7 / 94.8 |
| 0 | Paired | 40.6 / 39.6 | 55.2 / 56.2 | 35.4 / 39.6 | 34.4 / 31.2 |
| 0 | Shuffled | 54.2 / 53.1 | 60.4 / 60.4 | 54.2 / 53.1 | 62.5 / 65.6 |
| 0 | Paired, with retention | 67.7 / 63.5 | 77.1 / 81.2 | 46.9 / 43.8 | 74.0 / 69.8 |
| 0 | Shuffled, with retention | 68.8 / 68.8 | 82.3 / 85.4 | 58.3 / 60.4 | 80.2 / 84.4 |
| 1 | Original | 59.4 / 55.2 | 64.6 / 68.8 | 14.6 / 19.8 | 93.8 / 93.8 |
| 1 | Paired | 44.8 / 45.8 | 69.8 / 69.8 | 81.2 / 81.2 | 19.8 / 21.9 |
| 1 | Shuffled | 42.7 / 35.4 | 40.6 / 36.5 | 35.4 / 26.0 | 70.8 / 69.8 |
| 1 | Paired, with retention | 57.3 / 65.6 | 79.2 / 81.2 | 80.2 / 81.2 | 44.8 / 41.7 |
| 1 | Shuffled, with retention | 51.0 / 49.0 | 61.5 / 59.4 | 22.9 / 21.9 | 83.3 / 87.5 |

The predeclared transfer criterion failed for both seeds. For seed 1 the paired correspondence advantage over shuffled on the identical-cutoff diagonal was 45.8 points [33.3, 58.3] with shadows and 55.2 [42.7, 66.7] without. At the fixed near-hopper position the differences were 2.1 [−11.5, 14.6] and 10.4 [−3.1, 24.0]. On ordinary straight routes the differences were −51.0 [−62.5, −38.5] and −47.9 [−60.4, −35.4]. The retention term preserved some ordinary ordering on both seeds but did not recover original accuracy. Seed 0's matched correction weakened the identical-cutoff comparison as well as ordinary straight ordering.

A model can rank movies differently while choosing unchanged for both. The paired correction correctly chose added on only 2.1–6.3% of incoming trials across the two seeds, three route types and two lights. Correct returns ranged from 93.8% to 97.9%. Balanced occupancy on the four crossed routes remained 49.5–50.5%. Both repeated-frame controls reproduced their designed ties. Accuracy with the true settled ending was at least 96.9% for each seed, route and light. [Full estimates and layout-paired intervals](/mnt/data/jepamath/order-transfer/analysis.json)

All four original movie ordering contrasts reproduced on all 96 layouts in each seed and light. Use of the same precision path as the fitted linear corrections changed two of 9,216 original single-movie or control ending choices. Both were seed 1 unshadowed repeated-cutoff choices. The largest absolute distance difference was 0.000375. Keep the supplemental panel as evidence of selective transfer and a substantial cost to ordinary trajectories. It does not justify advancing to hidden quantity.

The final 12-minute quote including estimated transfer and disk was $0.031 interruptible or $0.039 on demand. The supervisor rented a previously successful on-demand RTX 3090 and verified teardown after completion. Estimated charge was $0.0186. [Ledger](/mnt/data/jepamath/order-transfer/status.log) · [Quote](/mnt/data/jepamath/order-transfer/quote.json)
