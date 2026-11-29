# Direct experience with opaque transfers improves post-landing forecasts in both seeds

On 256 independent layouts, both models learned to use the movie history to forecast whether one object had been added to a screened tray or returned to its hopper. At the 6.50 s cutoff, balanced accuracy was **92.2% [90.4, 93.8]** for seed 0 and **83.2% [81.0, 85.4]** for seed 1. Repeating the last opaque picture gave exactly 50% on each layout. Both seeds passed every preregistered open and opaque absolute criterion and both paired tests of a learned effect. Brackets show 95% whole-layout bootstrap intervals. [Preregistration](2026-11-29-postlanding-80m.md) · [Full endpoint archive](/mnt/data/jepamath/postlanding-80m/endpoint-summary.json)

The intact models saw correctly matched hidden histories and later revealed outcomes during training on 1,024 distinct layouts. The matched training control retained the same open histories and correct open outcomes, and shuffled opaque outcomes within layout. At test, the intact models gained **42.5 [40.1, 44.8]** and **31.25 [28.7, 33.8]** percentage points over those controls. Relative to their frozen starting forecasts, the gains were **30.8 [28.0, 33.4]** and **31.25 [28.8, 33.7]** points. Matched and shuffled training had similar accuracy on late open movies. These contrasts attribute the opaque improvement to learning which histories go with which outcomes. [Training fit](/mnt/data/jepamath/late-experience/frozen-protocol.md) · [Weight and scene identities](/mnt/data/jepamath/postlanding-80m/weights/weights.json)

The concealed cutoff remained harder than its physically matched open counterpart. Adding the screen reduced intact balanced accuracy by 7.2 points for seed 0 and 14.5 for seed 1. When footage through 4.00 s was preserved and the rest replaced with the same opaque image, balanced accuracy fell to 54.3% and 51.1%. Full late movies improved on those controls by 37.9 and 32.1 points. All natural 6.50 s histories selected the trained rest head. Every repeated cutoff used that same head. This comparison tests one transfer on familiar action paths after direct opaque experience. The separate matched-path loaded/empty-claw test asks whether the learned forecast depends on a payload being carried. A numerical-violation test remains a separate experiment. [Matched physics and visibility checks](/mnt/data/jepamath/postlanding-80m/qualification.json) · [Loaded/empty protocol](2026-11-29-empty-claw-confirmation.md)

All 256 attempted layouts passed the physical checks, with 64 in each starting-count and hopper-side cell. Independent audit reproduced each endpoint from the raw scores for both parents. The open-only rental on machine 134131 cost $0.03685. After both open passes, the opaque rental on machine 116486 cost $0.01121. Both machines were destroyed and checked. Scoring cost $0.04806, with a separate $0.20633 for training both intact and shuffled arms of both parents. [Open audit](/mnt/data/jepamath/postlanding-80m/open-audit.json) · [Opaque audit](/mnt/data/jepamath/postlanding-80m/opaque-audit.json) · [Open ledger](/mnt/data/jepamath/postlanding-80m/status-open.log) · [Opaque ledger](/mnt/data/jepamath/postlanding-80m/status-opaque.log)

## Open qualification on the 6.50 s natural movie

Values are percentages. Brackets show 95% whole-layout bootstrap intervals. Revealed and movie site columns give both individual site choices.

| Seed | Composite | Incoming | Return | Balanced | Site | Movie site A | Movie site B | Revealed site A | Revealed site B |
|---|---|---|---|---|---|---|---|---|---|
| 0 | intact | 99.6 [99.0, 100.0] | 99.2 [98.4, 99.8] | 99.4 [98.9, 99.8] | 99.8 [99.4, 100.0] | 100.0 [100.0, 100.0] | 99.6 [98.8, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | permuted | 100.0 [100.0, 100.0] | 98.8 [97.9, 99.6] | 99.4 [98.9, 99.8] | 99.8 [99.4, 100.0] | 100.0 [100.0, 100.0] | 99.6 [98.8, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | starting | 100.0 [100.0, 100.0] | 99.2 [98.4, 99.8] | 99.6 [99.2, 99.9] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 1 | intact | 97.5 [95.9, 98.8] | 97.9 [96.3, 99.2] | 97.7 [96.6, 98.5] | 99.4 [98.6, 100.0] | 99.6 [98.8, 100.0] | 99.2 [98.0, 100.0] | 99.6 [98.8, 100.0] | 100.0 [100.0, 100.0] |
| 1 | permuted | 97.3 [95.7, 98.6] | 97.9 [96.3, 99.2] | 97.6 [96.5, 98.5] | 99.4 [98.6, 100.0] | 99.6 [98.8, 100.0] | 99.2 [98.0, 100.0] | 99.6 [98.8, 100.0] | 100.0 [100.0, 100.0] |
| 1 | starting | 98.0 [96.9, 99.2] | 97.9 [96.3, 99.2] | 97.9 [97.0, 98.8] | 99.6 [99.0, 100.0] | 100.0 [100.0, 100.0] | 99.2 [98.0, 100.0] | 99.6 [98.8, 100.0] | 100.0 [100.0, 100.0] |

## Opaque primary decisions

| Seed | Composite | Incoming | Return | Balanced | Site | Movie site A | Movie site B | Movie minus static, pp | Movie minus carry, pp |
|---|---|---|---|---|---|---|---|---|---|
| 0 | intact | 88.3 [85.0, 91.2] | 96.1 [94.3, 97.7] | 92.2 [90.4, 93.8] | 87.7 [85.0, 90.2] | 89.5 [85.5, 93.0] | 85.9 [81.6, 89.8] | 42.2 [40.4, 43.8] | 37.9 [35.8, 39.9] |
| 0 | permuted | 36.5 [31.8, 41.4] | 62.9 [58.0, 67.8] | 49.7 [47.9, 51.5] | 52.1 [50.6, 53.7] | 57.0 [50.8, 63.3] | 47.3 [41.0, 53.5] | -0.3 [-2.1, 1.5] | -0.5 [-2.2, 1.5] |
| 0 | starting | 49.4 [44.1, 54.9] | 73.4 [68.4, 77.9] | 61.4 [59.3, 63.7] | 60.5 [58.0, 63.3] | 63.3 [57.4, 69.1] | 57.8 [52.0, 63.7] | 11.4 [9.3, 13.7] | 9.6 [7.2, 12.0] |
| 1 | intact | 76.2 [71.9, 80.3] | 90.2 [87.1, 93.2] | 83.2 [81.0, 85.4] | 81.6 [78.7, 84.6] | 82.4 [77.7, 87.1] | 80.9 [75.8, 85.5] | 33.2 [31.0, 35.4] | 32.1 [29.5, 34.7] |
| 1 | permuted | 36.3 [31.6, 41.2] | 67.6 [62.9, 72.3] | 52.0 [50.5, 53.5] | 51.8 [50.2, 53.3] | 56.2 [50.0, 62.1] | 47.3 [41.0, 53.5] | 2.0 [0.5, 3.5] | 2.2 [0.7, 3.9] |
| 1 | starting | 41.2 [36.1, 46.3] | 62.7 [57.4, 67.8] | 52.0 [50.6, 53.4] | 52.5 [50.6, 54.5] | 55.5 [49.2, 61.7] | 49.6 [43.7, 55.9] | 2.0 [0.6, 3.4] | 0.0 [-1.6, 1.7] |

## Paired late opaque training contrasts

| Seed | Difference | Incoming, pp | Return, pp | Balanced, pp | Site, pp |
|---|---|---|---|---|---|
| 0 | Intact minus permuted | 51.8 [46.7, 56.8] | 33.2 [28.5, 37.7] | 42.5 [40.1, 44.8] | 35.5 [32.6, 38.5] |
| 0 | Intact minus starting | 38.9 [32.8, 44.7] | 22.7 [18.4, 27.3] | 30.8 [28.0, 33.4] | 27.1 [23.8, 30.5] |
| 1 | Intact minus permuted | 39.8 [35.0, 44.7] | 22.7 [18.4, 27.1] | 31.2 [28.7, 33.8] | 29.9 [26.6, 33.0] |
| 1 | Intact minus starting | 35.0 [29.1, 40.6] | 27.5 [22.7, 32.6] | 31.2 [28.8, 33.7] | 29.1 [25.8, 32.4] |

## Opaque minus physically matched open

| Seed | Composite | Incoming, pp | Return, pp | Balanced, pp | Site, pp |
|---|---|---|---|---|---|
| 0 | starting | -50.6 [-55.9, -45.1] | -25.8 [-30.7, -21.3] | -38.2 [-40.3, -35.9] | -39.5 [-42.0, -36.7] |
| 0 | permuted | -63.5 [-68.2, -58.6] | -35.9 [-40.8, -31.2] | -49.7 [-51.6, -47.9] | -47.7 [-49.2, -46.1] |
| 0 | intact | -11.3 [-14.6, -8.2] | -3.1 [-4.7, -1.8] | -7.2 [-9.0, -5.6] | -12.1 [-14.8, -9.6] |
| 1 | starting | -56.8 [-61.9, -51.6] | -35.2 [-40.4, -30.3] | -46.0 [-47.6, -44.3] | -47.1 [-49.0, -44.9] |
| 1 | permuted | -60.9 [-65.8, -55.9] | -30.3 [-35.0, -25.8] | -45.6 [-47.4, -43.8] | -47.7 [-49.2, -45.9] |
| 1 | intact | -21.3 [-25.6, -17.2] | -7.6 [-10.4, -4.9] | -14.5 [-16.7, -12.2] | -17.8 [-20.7, -14.8] |

## Intact composite across observed windows

| Seed | View | Window | Incoming | Return | Balanced | Site |
|---|---|---|---|---|---|---|
| 0 | open | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | open | pre | 0.2 [0.0, 0.6] | 99.8 [99.4, 100.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 0 | open | early | 86.1 [82.8, 89.3] | 99.0 [98.0, 99.8] | 92.6 [90.9, 94.1] | 80.5 [77.3, 83.4] |
| 0 | open | still_early | 4.5 [2.7, 6.4] | 99.6 [99.0, 100.0] | 52.1 [51.3, 52.9] | 55.7 [53.5, 57.8] |
| 0 | open | late | 99.6 [99.0, 100.0] | 99.2 [98.4, 99.8] | 99.4 [98.9, 99.8] | 99.8 [99.4, 100.0] |
| 0 | open | still_late | 100.0 [100.0, 100.0] | 99.8 [99.4, 100.0] | 99.9 [99.7, 100.0] | 99.8 [99.4, 100.0] |
| 0 | opaque | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | opaque | pre | 0.2 [0.0, 0.6] | 99.8 [99.4, 100.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 0 | opaque | early | 82.6 [78.7, 86.3] | 61.9 [56.6, 67.2] | 72.3 [69.7, 74.8] | 72.5 [69.3, 75.6] |
| 0 | opaque | still_early | 12.9 [10.0, 16.0] | 96.3 [94.3, 98.0] | 54.6 [53.2, 56.0] | 55.3 [52.9, 57.6] |
| 0 | opaque | late | 88.3 [85.0, 91.2] | 96.1 [94.3, 97.7] | 92.2 [90.4, 93.8] | 87.7 [85.0, 90.2] |
| 0 | opaque | still_late | 1.8 [0.6, 3.1] | 98.2 [96.9, 99.4] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 0 | opaque | carry_then_covered | 15.2 [11.9, 18.8] | 93.4 [90.6, 95.9] | 54.3 [53.0, 55.7] | 51.4 [50.0, 52.9] |
| 1 | open | visible | 99.6 [99.0, 100.0] | 99.6 [98.8, 100.0] | 99.6 [99.1, 100.0] | 99.8 [99.4, 100.0] |
| 1 | open | pre | 2.0 [0.8, 3.3] | 98.0 [96.7, 99.2] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 1 | open | early | 69.7 [65.4, 74.0] | 97.9 [96.3, 99.2] | 83.8 [81.5, 85.9] | 74.0 [70.9, 77.1] |
| 1 | open | still_early | 3.5 [2.0, 5.3] | 97.7 [96.1, 99.0] | 50.6 [50.2, 51.1] | 54.5 [52.3, 56.8] |
| 1 | open | late | 97.5 [95.9, 98.8] | 97.9 [96.3, 99.2] | 97.7 [96.6, 98.5] | 99.4 [98.6, 100.0] |
| 1 | open | still_late | 97.7 [96.3, 98.8] | 98.0 [96.7, 99.2] | 97.9 [96.9, 98.6] | 99.4 [98.6, 100.0] |
| 1 | opaque | visible | 99.6 [99.0, 100.0] | 99.6 [98.8, 100.0] | 99.6 [99.1, 100.0] | 99.8 [99.4, 100.0] |
| 1 | opaque | pre | 2.0 [0.8, 3.3] | 98.0 [96.7, 99.2] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 1 | opaque | early | 41.4 [35.9, 46.9] | 78.9 [74.2, 83.4] | 60.2 [58.1, 62.2] | 58.4 [56.1, 60.7] |
| 1 | opaque | still_early | 14.5 [11.3, 17.8] | 94.7 [92.4, 96.7] | 54.6 [53.3, 56.0] | 54.9 [52.5, 57.2] |
| 1 | opaque | late | 76.2 [71.9, 80.3] | 90.2 [87.1, 93.2] | 83.2 [81.0, 85.4] | 81.6 [78.7, 84.6] |
| 1 | opaque | still_late | 7.0 [4.7, 9.6] | 93.0 [90.4, 95.3] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| 1 | opaque | carry_then_covered | 19.7 [15.8, 23.8] | 82.4 [78.3, 86.3] | 51.1 [49.7, 52.5] | 49.8 [48.0, 51.6] |

## Routing on the observed input

Each cell counts how often the fixed routing rule used the moving head among 256 layouts. The two parents agree on every count. Each remaining input uses the corresponding late head.

| View | Input | Return | Incoming A | Incoming B |
|---|---|---|---|---|
| open | pre | 0 | 0 | 0 |
| open | early | 256 | 256 | 256 |
| open | still_early | 0 | 0 | 0 |
| open | late | 0 | 0 | 0 |
| open | still_late | 0 | 0 | 0 |
| opaque | pre | 0 | 0 | 0 |
| opaque | early | 256 | 256 | 256 |
| opaque | still_early | 0 | 0 | 0 |
| opaque | late | 0 | 0 | 0 |
| opaque | still_late | 0 | 0 | 0 |
| opaque | carry_then_covered | 0 | 0 | 0 |
