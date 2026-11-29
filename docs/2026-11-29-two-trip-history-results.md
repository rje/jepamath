# A predictor that learned one carried object misses the two-trip count

**Neither 81M-trained predictor passed the independent 90M two-trip test.** On 256 fresh layouts, each with the four possible loaded/empty patterns, exact final-count accuracy was **40.5% [38.7, 42.3]** for seed 0 and **39.6% [37.1, 42.0]** for seed 1. With two equally frequent load bits, knowing just one bit permits 50% exact-count accuracy. Both upper confidence bounds fell below that benchmark. The models recognized the actual endings when those endings were revealed, with **99.9%** and **98.5%** exact-count accuracy. Intervals use 10,000 paired whole-layout bootstrap samples. [Preregistered test](2026-11-29-two-trip-confirmation.md) · [All raw matrices](/mnt/data/jepamath/two-trip-score/results-history) · [Local audit](/mnt/data/jepamath/two-trip-score/audit-history.log)

Seed 0 favored an addition on the second trip. It correctly classified 99.4% of second loaded trips but only 11.3% of second empty trips. Its first-trip decision was 49.0% balanced. Seed 1 reached 56.4% first-trip and 60.1% second-trip balanced accuracy. It passed the individual first-loaded threshold, while the other three class lower bounds fell below 60%. All four revealed load-class lower bounds cleared 75% for both models.

The paired removal controls isolate what each trip added to its own decision. Keeping the first trip improved first-bit balanced accuracy by **−1.0 [−2.6, 0.6]** and **+6.4 [4.2, 8.7]** percentage points relative to retaining only the second trip. Keeping the second trip improved second-bit balanced accuracy by **+5.4 [4.0, 6.8]** and **+10.1 [7.6, 12.5]** points relative to retaining only the first. Each registered lower bound needed to reach +10 points. Every repeated-frame and deliberately removed-bit control gave exactly 50% balanced accuracy on each layout.

The eligible history models had previously reached 89.4% and 88.3% balanced accuracy for one concealed load versus one empty trip along matched paths. This new test changes the number of trips and the temporal sampling. The 20-frame two-trip input spans 3.00–12.50 seconds at two frames per second. The result establishes a missing transfer to this particular two-event forecast. It leaves open the effect of the longer history, the changed sampling interval and the four competing endings on that transfer. Both starting-stock groups missed the count benchmark. The original 73M direct family remained ineligible after its separate matched-payload failure. [Single-trip evidence](2026-11-29-history-confirm-results.md) · [Input and model identities](/mnt/data/jepamath/two-trip-score/weights-history/models.json)

The panel contained 1,024 true histories and 4,096 independently simulated candidate exemplars. Eighty-one attempted layouts were excluded before model scoring because the masked pixels of one trip depended on the other load. All 256 retained layouts supplied matched truncations and all four banks. The on-demand RTX 3090 on machine 110498 cost $0.01938. The supervisor verified that instance 63127243 was destroyed. [Physical qualification](/mnt/data/jepamath/two-trip-confirm/qualification.json) · [Live price and contract](/mnt/data/jepamath/two-trip-score/contract-two-trip-history.json) · [Teardown](/mnt/data/jepamath/two-trip-score/status-history.log)

## Full history and controls

| Seed | View | First loaded | First empty | Second loaded | Second empty | First balanced | Second balanced | Four-way pattern | Four-way final count |
|---|---|---|---|---|---|---|---|---|---|
| 0 | visible | 100.0 [100.0, 100.0] | 99.8 [99.4, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 99.9 [99.7, 100.0] | 100.0 [100.0, 100.0] | 99.9 [99.7, 100.0] | 99.9 [99.7, 100.0] |
| 0 | pre | 0.4 [0.0, 1.0] | 99.6 [99.0, 100.0] | 0.4 [0.0, 1.0] | 99.6 [99.0, 100.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] |
| 0 | late | 37.5 [32.4, 42.8] | 60.5 [55.3, 65.8] | 99.4 [98.6, 100.0] | 11.3 [8.4, 14.5] | 49.0 [47.4, 50.6] | 55.4 [54.0, 56.8] | 26.3 [25.1, 27.5] | 40.5 [38.7, 42.3] |
| 0 | still | 2.5 [1.0, 4.3] | 97.5 [95.7, 99.0] | 0.6 [0.0, 1.4] | 99.4 [98.6, 100.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 25.6 [25.2, 26.1] |
| 0 | second_only | 33.8 [28.5, 39.1] | 66.2 [60.9, 71.5] | 98.2 [96.7, 99.4] | 7.2 [4.3, 10.5] | 50.0 [50.0, 50.0] | 52.7 [51.3, 54.4] | 26.6 [25.8, 27.4] | 41.7 [40.2, 43.2] |
| 0 | first_only | 18.9 [14.6, 23.4] | 89.5 [85.7, 93.0] | 8.0 [5.5, 10.5] | 92.0 [89.5, 94.5] | 54.2 [51.9, 56.6] | 50.0 [50.0, 50.0] | 27.1 [25.8, 28.4] | 30.9 [29.5, 32.3] |
| 1 | visible | 99.2 [98.2, 100.0] | 99.6 [98.8, 100.0] | 98.4 [97.1, 99.6] | 99.4 [98.6, 100.0] | 99.4 [98.7, 99.9] | 98.9 [98.0, 99.6] | 98.5 [97.6, 99.4] | 98.5 [97.6, 99.4] |
| 1 | pre | 2.5 [1.0, 4.3] | 97.5 [95.7, 99.0] | 2.9 [1.2, 5.1] | 97.1 [94.9, 98.8] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 26.2 [25.6, 26.9] |
| 1 | late | 66.6 [61.3, 71.9] | 46.3 [41.4, 51.2] | 60.4 [54.9, 65.6] | 59.8 [54.9, 64.6] | 56.4 [54.2, 58.7] | 60.1 [57.6, 62.5] | 33.9 [31.6, 36.1] | 39.6 [37.1, 42.0] |
| 1 | still | 5.3 [3.1, 7.6] | 94.7 [92.4, 96.9] | 5.9 [3.5, 8.4] | 94.1 [91.6, 96.5] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 26.9 [26.1, 27.6] |
| 1 | second_only | 28.5 [24.2, 33.0] | 71.5 [67.0, 75.8] | 71.1 [65.8, 76.2] | 54.1 [48.4, 59.8] | 50.0 [50.0, 50.0] | 62.6 [59.2, 66.0] | 31.5 [29.6, 33.5] | 39.2 [37.4, 40.8] |
| 1 | first_only | 60.9 [55.3, 66.4] | 28.7 [23.4, 34.2] | 43.8 [39.5, 48.0] | 56.2 [52.0, 60.5] | 44.8 [41.6, 48.0] | 50.0 [50.0, 50.0] | 22.3 [20.5, 23.9] | 30.9 [29.0, 32.6] |

## Full movie advantage, percentage points

| Seed | First bit vs second trip only | Second bit vs first trip only | All criteria |
|---|---|---|---|
| 0 | -1.0 [-2.6, 0.6] | 5.4 [4.0, 6.8] | False |
| 1 | 6.4 [4.2, 8.7] | 10.1 [7.6, 12.5] | False |

## Starting inventory

| Seed | Starting stock | View | First loaded | First empty | Second loaded | Second empty | First balanced | Second balanced | Four-way pattern | Four-way final count |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | 1 | pre | 0.8 [0.0, 2.0] | 99.2 [98.0, 100.0] | 0.4 [0.0, 1.2] | 99.6 [98.8, 100.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] |
| 0 | 1 | late | 40.2 [32.8, 47.7] | 59.8 [52.3, 67.2] | 100.0 [100.0, 100.0] | 11.7 [7.8, 16.0] | 50.0 [47.9, 52.1] | 55.9 [53.9, 58.0] | 27.3 [25.6, 29.1] | 41.4 [38.9, 43.9] |
| 0 | 1 | still | 3.5 [1.2, 6.6] | 96.5 [93.4, 98.8] | 0.4 [0.0, 1.2] | 99.6 [98.8, 100.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 26.0 [25.2, 27.0] |
| 0 | 1 | second_only | 35.9 [28.5, 43.4] | 64.1 [56.6, 71.5] | 99.2 [97.7, 100.0] | 8.2 [3.9, 12.9] | 50.0 [50.0, 50.0] | 53.7 [51.8, 56.1] | 27.1 [26.0, 28.5] | 40.6 [38.5, 42.8] |
| 0 | 1 | first_only | 16.4 [10.9, 22.3] | 90.2 [85.5, 94.5] | 8.2 [4.3, 12.5] | 91.8 [87.5, 95.7] | 53.3 [50.2, 56.6] | 50.0 [50.0, 50.0] | 26.4 [24.8, 28.1] | 30.3 [28.3, 32.2] |
| 0 | 2 | visible | 100.0 [100.0, 100.0] | 99.6 [98.8, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 99.8 [99.4, 100.0] | 100.0 [100.0, 100.0] | 99.8 [99.4, 100.0] | 99.8 [99.4, 100.0] |
| 0 | 2 | pre | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 0.4 [0.0, 1.2] | 99.6 [98.8, 100.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 25.0 [25.0, 25.0] |
| 0 | 2 | late | 34.8 [27.7, 42.2] | 61.3 [53.9, 68.4] | 98.8 [97.3, 100.0] | 10.9 [7.0, 14.8] | 48.0 [45.7, 50.4] | 54.9 [52.9, 56.8] | 25.2 [23.6, 27.0] | 39.6 [37.1, 42.2] |
| 0 | 2 | still | 1.6 [0.0, 3.5] | 98.4 [96.5, 100.0] | 0.8 [0.0, 2.0] | 99.2 [98.0, 100.0] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 25.2 [25.0, 25.6] |
| 0 | 2 | second_only | 31.6 [24.6, 39.1] | 68.4 [60.9, 75.4] | 97.3 [94.9, 99.2] | 6.2 [2.3, 10.9] | 50.0 [50.0, 50.0] | 51.8 [49.8, 54.1] | 26.0 [24.8, 27.1] | 42.8 [40.6, 44.7] |
| 0 | 2 | first_only | 21.5 [15.2, 28.1] | 88.7 [82.8, 93.8] | 7.8 [4.7, 11.3] | 92.2 [88.7, 95.3] | 55.1 [51.6, 58.8] | 50.0 [50.0, 50.0] | 27.7 [25.8, 29.9] | 31.4 [29.5, 33.4] |
| 1 | 1 | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 98.8 [96.9, 100.0] | 99.2 [98.0, 100.0] | 100.0 [100.0, 100.0] | 99.0 [97.7, 100.0] | 99.0 [97.7, 100.0] | 99.0 [97.7, 100.0] |
| 1 | 1 | pre | 2.3 [0.4, 5.1] | 97.7 [94.9, 99.6] | 2.7 [0.8, 5.5] | 97.3 [94.5, 99.2] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 26.0 [25.2, 27.0] |
| 1 | 1 | late | 71.1 [64.1, 78.1] | 46.5 [39.8, 53.1] | 62.9 [55.5, 69.9] | 60.9 [54.3, 67.2] | 58.8 [55.9, 61.7] | 61.9 [58.6, 65.4] | 35.9 [33.0, 39.1] | 42.0 [38.7, 45.5] |
| 1 | 1 | still | 3.9 [1.6, 7.0] | 96.1 [93.0, 98.4] | 5.5 [2.3, 9.0] | 94.5 [91.0, 97.7] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 26.6 [25.6, 27.7] |
| 1 | 1 | second_only | 27.0 [20.7, 33.2] | 73.0 [66.8, 79.3] | 70.3 [62.9, 77.3] | 58.2 [50.0, 66.0] | 50.0 [50.0, 50.0] | 64.3 [59.4, 68.9] | 32.6 [29.9, 35.2] | 39.6 [37.3, 42.0] |
| 1 | 1 | first_only | 64.8 [57.4, 72.3] | 25.0 [18.0, 32.4] | 42.6 [36.7, 48.8] | 57.4 [51.2, 63.3] | 44.9 [40.6, 49.2] | 50.0 [50.0, 50.0] | 22.1 [19.7, 24.4] | 31.6 [29.1, 34.0] |
| 1 | 2 | visible | 98.4 [96.5, 100.0] | 99.2 [97.7, 100.0] | 98.0 [95.7, 99.6] | 99.6 [98.8, 100.0] | 98.8 [97.5, 99.8] | 98.8 [97.7, 99.8] | 98.0 [96.5, 99.4] | 98.0 [96.5, 99.4] |
| 1 | 2 | pre | 2.7 [0.8, 5.5] | 97.3 [94.5, 99.2] | 3.1 [0.8, 6.2] | 96.9 [93.8, 99.2] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 26.4 [25.4, 27.3] |
| 1 | 2 | late | 62.1 [54.3, 69.9] | 46.1 [39.1, 53.1] | 57.8 [50.0, 65.2] | 58.6 [51.6, 65.6] | 54.1 [51.0, 57.4] | 58.2 [54.9, 61.5] | 31.8 [28.7, 35.0] | 37.1 [33.6, 40.6] |
| 1 | 2 | still | 6.6 [3.1, 10.5] | 93.4 [89.5, 96.9] | 6.2 [2.7, 10.2] | 93.8 [89.8, 97.3] | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] | 25.0 [25.0, 25.0] | 27.1 [26.0, 28.5] |
| 1 | 2 | second_only | 30.1 [23.8, 36.3] | 69.9 [63.7, 76.2] | 71.9 [64.5, 78.9] | 50.0 [42.2, 57.8] | 50.0 [50.0, 50.0] | 60.9 [55.9, 66.0] | 30.5 [27.7, 33.4] | 38.7 [36.1, 41.0] |
| 1 | 2 | first_only | 57.0 [48.8, 64.9] | 32.4 [24.6, 40.6] | 44.9 [39.1, 51.2] | 55.1 [48.8, 60.9] | 44.7 [40.0, 49.4] | 50.0 [50.0, 50.0] | 22.5 [19.9, 24.8] | 30.1 [27.3, 32.8] |
