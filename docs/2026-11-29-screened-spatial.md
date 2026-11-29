# Does the spatial-motion predictor transfer to an independently screened box?

Test the aligned moving predictor at its final 100,000 updates only if the complete 77M repair criteria pass for both parents, including the paired gain over the original moving predictor. Consume a separate 78M panel with 256 fresh shadow-free matched open and physically screened layouts, 64 per starting-stock and hopper-side combination. Keep both models and all inference settings frozen. No screened examples were used to train this moving correction. The two 70M and 72M reservations keep their original decisions and remain sealed.

Use the actual early (4.00 s), late (6.50 s), repeated-current, shared pre-action, revealed and carry-then-covered windows from the original screened protocol. Apply the same trained spatial correction to the original head when the masked three-frame suffix contains movement under the registered >10-pixel-channel intensity rule. At rest use the varied-phase head exactly. Score every natural and control movie on its own; candidate distances remain the uniform whole-box distance. Report the constituent starting routed system on the same items and verify equality at rest. Because the late opaque views share a stationary suffix, the primary late test specifically measures transfer of the late predictor. Any gain from the spatial correction on naturally moving earlier windows is a separate comparison.

For each parent require revealed site-specific lower bounds above 75%, both late opaque movie incoming and return lower bounds above 60%, and a lower bound of at least 10 percentage points for the paired balanced advantage of the late movie over its repeated last frame. Use two-sided 95% bootstrap intervals over whole layouts, averaging incoming destinations within each layout. Require both parents to pass separately. Report open controls, early occupancy and both site choices, and every failed gate. Success qualifies this family for the predeclared 79M matched loaded/empty comparison. It provides one-transfer evidence under fixed camera and task conditions. [77M intervention](2026-11-29-spatial-motion.md) · [Original screened task](2026-11-28-screened-transfer.md) · [Payload comparison](2026-11-29-empty-claw-confirmation.md)

## Independent 78-million screened confirmation

Both independent parents missed the late screened confirmation. Seed 0 missed incoming occupancy and the ten-point lower bound on the movie’s advantage over its repeated opaque image. Seed 1 missed incoming, return, and that history advantage. Both passed the revealed site controls. The spatial family therefore remains ineligible for its separate 79-million loaded/empty test.

The table gives percentages with 95% whole-layout bootstrap intervals. The final column gives the paired balanced difference in percentage points against the repeated current opaque image.

| Seed | Late screened incoming | Late screened return | Balanced | Revealed sites lower bounds | Movie − opaque still | Pass |
|---|---:|---:|---:|---:|---:|---|
| 0 | 50.4 [45.1, 55.9] | 73.2 [68.4, 77.9] | 61.8 [59.6, 64.2] | 100.0 / 100.0 | 11.8 [9.6, 14.2] | miss |
| 1 | 42.0 [36.7, 47.1] | 59.4 [54.1, 64.8] | 50.7 [49.3, 52.1] | 98.8 / 100.0 | 0.7 [-0.7, 2.1] | miss |

### Natural and control histories

| Seed | Environment | History | Aligned incoming | Aligned return | Aligned balanced | Site A | Site B | Aligned − routed balanced (points) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 0 | open | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| 0 | open | pre | 1.2 [0.2, 2.3] | 98.8 [97.7, 99.8] | 50.0 [50.0, 50.0] | 48.0 [41.8, 53.9] | 52.0 [46.1, 58.2] | 0.0 [0.0, 0.0] |
| 0 | open | early | 90.6 [87.7, 93.4] | 97.3 [95.5, 98.8] | 93.9 [92.4, 95.5] | 90.6 [86.7, 94.1] | 93.4 [90.2, 96.1] | 3.1 [2.1, 4.2] |
| 0 | open | still_early | 7.4 [5.1, 10.0] | 98.0 [96.5, 99.2] | 52.7 [51.8, 53.8] | 55.1 [48.8, 60.9] | 64.5 [58.2, 70.3] | 0.0 [0.0, 0.0] |
| 0 | open | late | 99.2 [98.4, 99.8] | 98.4 [97.1, 99.6] | 98.8 [98.0, 99.5] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| 0 | open | still_late | 99.8 [99.4, 100.0] | 98.8 [97.7, 99.8] | 99.3 [98.7, 99.8] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| 0 | hidden | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| 0 | hidden | pre | 1.2 [0.2, 2.3] | 98.8 [97.7, 99.8] | 50.0 [50.0, 50.0] | 48.0 [41.8, 53.9] | 52.0 [46.1, 58.2] | 0.0 [0.0, 0.0] |
| 0 | hidden | early | 91.0 [88.1, 93.8] | 58.2 [52.7, 63.5] | 74.6 [72.1, 77.2] | 85.9 [81.6, 90.2] | 85.9 [81.6, 90.2] | 4.7 [2.7, 6.6] |
| 0 | hidden | still_early | 29.1 [24.4, 34.0] | 85.4 [81.4, 89.1] | 57.2 [55.4, 59.2] | 55.9 [49.6, 61.7] | 64.1 [58.2, 69.9] | 0.0 [0.0, 0.0] |
| 0 | hidden | late | 50.4 [45.1, 55.9] | 73.2 [68.4, 77.9] | 61.8 [59.6, 64.2] | 59.0 [52.7, 64.8] | 58.6 [52.3, 64.8] | 0.0 [0.0, 0.0] |
| 0 | hidden | still_late | 5.7 [3.5, 8.0] | 94.3 [92.0, 96.5] | 50.0 [50.0, 50.0] | 48.8 [42.6, 55.1] | 51.2 [44.9, 57.4] | 0.0 [0.0, 0.0] |
| 0 | hidden | carry_then_covered | 38.7 [33.4, 44.1] | 70.3 [65.2, 75.2] | 54.5 [53.0, 56.1] | 50.8 [44.5, 57.0] | 49.6 [43.4, 55.9] | 0.0 [0.0, 0.0] |
| 1 | open | visible | 99.4 [98.6, 100.0] | 100.0 [100.0, 100.0] | 99.7 [99.3, 100.0] | 99.6 [98.8, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| 1 | open | pre | 3.3 [1.8, 5.1] | 96.7 [94.9, 98.2] | 50.0 [50.0, 50.0] | 50.4 [44.1, 56.6] | 49.6 [43.4, 55.9] | 0.0 [0.0, 0.0] |
| 1 | open | early | 79.5 [75.8, 83.2] | 97.5 [95.9, 98.8] | 88.5 [86.5, 90.4] | 80.5 [75.4, 85.2] | 85.9 [81.6, 89.8] | 7.9 [6.4, 9.5] |
| 1 | open | still_early | 27.9 [23.6, 32.2] | 94.3 [92.0, 96.5] | 61.1 [59.1, 63.3] | 57.8 [51.6, 63.7] | 58.6 [52.3, 64.5] | 0.0 [0.0, 0.0] |
| 1 | open | late | 98.2 [96.9, 99.4] | 97.5 [95.9, 98.8] | 97.9 [96.9, 98.8] | 99.2 [98.0, 100.0] | 99.2 [98.0, 100.0] | 0.0 [0.0, 0.0] |
| 1 | open | still_late | 98.4 [97.1, 99.4] | 96.7 [94.9, 98.2] | 97.6 [96.5, 98.5] | 98.8 [97.3, 100.0] | 98.4 [96.9, 99.6] | 0.0 [0.0, 0.0] |
| 1 | hidden | visible | 99.4 [98.6, 100.0] | 100.0 [100.0, 100.0] | 99.7 [99.3, 100.0] | 99.6 [98.8, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |
| 1 | hidden | pre | 3.3 [1.8, 5.1] | 96.7 [94.9, 98.2] | 50.0 [50.0, 50.0] | 50.4 [44.1, 56.6] | 49.6 [43.4, 55.9] | 0.0 [0.0, 0.0] |
| 1 | hidden | early | 57.6 [52.5, 62.7] | 77.0 [72.3, 81.4] | 67.3 [64.9, 69.5] | 74.6 [69.1, 79.7] | 69.5 [63.7, 75.0] | 5.8 [4.2, 7.4] |
| 1 | hidden | still_early | 58.8 [53.9, 63.7] | 52.3 [47.3, 57.4] | 55.6 [53.9, 57.3] | 56.2 [50.0, 62.1] | 52.3 [46.1, 58.6] | 0.0 [0.0, 0.0] |
| 1 | hidden | late | 42.0 [36.7, 47.1] | 59.4 [54.1, 64.8] | 50.7 [49.3, 52.1] | 57.0 [50.8, 62.9] | 52.0 [45.7, 57.8] | 0.0 [0.0, 0.0] |
| 1 | hidden | still_late | 34.4 [29.5, 39.5] | 65.6 [60.5, 70.5] | 50.0 [50.0, 50.0] | 50.4 [44.1, 56.6] | 49.6 [43.4, 55.9] | 0.0 [0.0, 0.0] |
| 1 | hidden | carry_then_covered | 45.3 [39.6, 50.8] | 57.6 [52.1, 63.1] | 51.5 [50.3, 52.6] | 53.1 [46.9, 59.4] | 47.3 [41.4, 53.5] | 0.0 [0.0, 0.0] |

### Carry and matched opening controls

- Seed 0 full screened history minus carry-then-covered balanced accuracy was 7.3 [5.2, 9.6] points. Late screened minus late open balanced accuracy was -37.0 [-39.5, -34.5] points.
- Seed 1 full screened history minus carry-then-covered balanced accuracy was -0.8 [-2.3, 0.9] points. Late screened minus late open balanced accuracy was -47.2 [-48.8, -45.4] points.


The masked movement rule selected the spatial correction for every natural early route in both environments. At the early cutoff its balanced advantage over the original routed system transferred to the physically screened scenes, reaching 4.7 points [2.7, 6.6] for seed 0 and 5.8 [4.2, 7.4] for seed 1. The stationary suffix selected the same varied-phase head for every late and carry-then-covered route. Both systems produced exactly matching distances for these late and stationary controls. The spatial correction improved the moving approach while the complete system still struggled to anticipate whether the box had gained an object after it became opaque.

Reconstruction from the individual query distances reproduced every summary for both parents. The complete independent 77-million ordinary repair had been verified before the 78-million panel was released. A separate 79-million spatial binder subsequently rejected the failed 78-million outcome before staging weights, uploading data or renting a GPU. The independently trained direct family has its own allocation. [78-million decision audit](/mnt/data/jepamath/screen-spatial/independent-audit.json) · [Original scored arrays](/mnt/data/jepamath/screen-spatial/results/screened.json) · [79-million spatial closure](/mnt/data/jepamath/payload-spatial/stage.log)

Scoring one GPU for both parents took 8.81 minutes on machine 156632 and cost $0.0389 including transfer. The pre-rental estimate was $0.1072 on the selected on-demand host and $0.0878 on the lowest projected interruptible offer. The job exited successfully at 512 parent–layout combinations and instance 63115870 was verifiably destroyed. The scoring commit was `7292480` on `experiment/screen-spatial`. [Rental ledger](/mnt/data/jepamath/screen-spatial/status.log)
