# Learning whether the claw carried an object

**Both models learned to distinguish loaded and empty trips along the same claw path.** On 256 fresh 82M layouts the coherent 100k predictors achieved **89.4% [87.4, 91.2]** and **88.3% [86.2, 90.3]** balanced accuracy after the transfer was concealed. They chose correctly on both members of 78.7% and 76.6% of paired paths. The repeated cutoff gave exactly 50% balanced accuracy on every layout. Both models passed all clean revealed, loaded, empty and movie-versus-still criteria. Intervals are two-sided 95% whole-layout bootstrap intervals. [Preregistration](2026-11-29-history-confirm.md) · [Starting-forecast rule](2026-11-29-history-start.md) · [Raw scored matrices](/mnt/data/jepamath/history-confirm/payload-results)

The fit used 1,024 physically matched loaded/empty layouts. The control saw identical footage and training draws with outcomes shuffled within a claw path. Seed 0 gained **30.2 [27.2, 33.1]** percentage points in balanced accuracy over this control and **37.7 [35.3, 40.1]** over its frozen starting predictor. Seed 1 gained **31.2 [28.4, 34.0]** and **26.2 [23.6, 28.8]** points. The fit retained conventional single-transfer experience on 1,024 separate rehearsal layouts. All learned and starting models received the same canonical hopper fill in every observed history, revealed future and jittered candidate. This tests the learned relationship between a visible load and its later landing on that path. [Fit design](2026-11-29-payload-history.md) · [Verified model and data identities](/mnt/data/jepamath/history-confirm/weights/models.json)

**The single-transfer forecast also held up on fresh conventional scenes.** Both models passed all ordinary criteria on 256 open 83M layouts. Only then were the corresponding opaque movies released. The coherent models recognized 95.1% and 88.3% of incoming transfers and 93.8% and 89.8% of returns. Balanced accuracy reached **94.4% [93.0, 95.8]** and **89.1% [86.8, 91.2]**. Replacing the movie with its final opaque image reduced those figures by 44.4 and 39.1 points. On movies truncated at 4.00 s and filled with the common covered frame for the remaining slots, the losses were 40.4 and 36.9 points. The frozen starting predictors scored 89.6% and 81.0% on the intact opaque movies. [Open raw evidence](/mnt/data/jepamath/history-confirm/open-results) · [Opaque raw evidence](/mnt/data/jepamath/history-confirm/opaque-results)

The fixed 195-pixel foreground rule from earlier development scored 97.4% [96.3, 98.4] balanced accuracy on the 82M approach when its value was remembered. The experiment demonstrates acquired payload sensitivity under these rendering conditions. The learned signal could be foreground area. The 82M fit and test used the same default-Vulkan renderer policy. The conventional 83M test used the same explicitly selected software-Vulkan policy as 80M. The two tasks also differ in their physical scenes. The preregistered two-trip 90M test separately asks whether either of two loads changes the final forecast when the other load is held fixed. [Input and renderer evidence](2026-11-29-history-inputs.md) · [Two-trip protocol](2026-11-29-two-trip-confirmation.md)

All three independent rental teardowns were verified, with $0.02235 for 82M, $0.03953 for 83M open and $0.01817 for 83M opaque, totaling **$0.08005** for scoring. Each reported decision reproduced locally from the raw matrices. Percentages below are rounded for display. [Endpoint and price archive](/mnt/data/jepamath/history-confirm/endpoint-summary.json)

## 82M matched-path payload

| Seed | Predictor | Loaded | Empty | Balanced | Pair both correct | Loaded ranks higher | Movie minus still, pp |
|---|---|---|---|---|---|---|---|
| 0 | coherent | 96.7 [95.1, 98.0] | 82.0 [78.3, 85.5] | 89.4 [87.4, 91.2] | 78.7 [74.8, 82.4] | 98.2 [96.9, 99.4] | 39.4 [37.4, 41.2] |
| 0 | swapped | 71.3 [66.4, 75.8] | 47.1 [42.2, 52.0] | 59.2 [56.2, 62.2] | 29.1 [25.0, 33.4] | 61.7 [56.8, 66.6] | 9.2 [6.2, 12.2] |
| 0 | starting | 86.7 [83.4, 89.8] | 16.6 [13.1, 20.3] | 51.7 [49.7, 53.6] | 10.0 [7.0, 12.9] | 46.3 [41.2, 51.4] | 1.7 [-0.3, 3.6] |
| 1 | coherent | 87.5 [84.4, 90.4] | 89.1 [85.9, 92.0] | 88.3 [86.2, 90.3] | 76.6 [72.5, 80.7] | 95.5 [93.6, 97.3] | 38.3 [36.2, 40.3] |
| 1 | swapped | 60.4 [55.3, 65.2] | 53.9 [48.8, 58.8] | 57.1 [54.1, 60.1] | 26.4 [22.1, 30.7] | 60.2 [55.5, 64.8] | 7.1 [4.1, 10.1] |
| 1 | starting | 69.9 [65.4, 74.4] | 54.3 [49.2, 59.2] | 62.1 [59.4, 64.9] | 31.8 [27.3, 36.3] | 66.4 [61.7, 71.1] | 12.1 [9.4, 14.9] |

### Coherent minus control, percentage points

| Seed | Control | Loaded | Empty | Balanced |
|---|---|---|---|---|
| 0 | swapped | 25.4 [21.1, 29.9] | 35.0 [30.7, 39.5] | 30.2 [27.2, 33.1] |
| 0 | starting | 10.0 [7.2, 12.9] | 65.4 [61.1, 69.7] | 37.7 [35.3, 40.1] |
| 1 | swapped | 27.1 [23.0, 31.4] | 35.2 [30.7, 39.6] | 31.2 [28.4, 34.0] |
| 1 | starting | 17.6 [14.3, 21.1] | 34.8 [30.3, 39.3] | 26.2 [23.6, 28.8] |

### Natural histories and controls

| Seed | Predictor | Input | Loaded | Empty | Balanced |
|---|---|---|---|---|---|
| 0 | coherent | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | coherent | pre | 0.2 [0.0, 0.6] | 99.8 [99.4, 100.0] | 50.0 [50.0, 50.0] |
| 0 | coherent | early | 81.6 [77.5, 85.5] | 49.6 [44.3, 54.9] | 65.6 [63.1, 68.1] |
| 0 | coherent | late | 96.7 [95.1, 98.0] | 82.0 [78.3, 85.5] | 89.4 [87.4, 91.2] |
| 0 | coherent | still_late | 1.8 [0.6, 3.3] | 98.2 [96.7, 99.4] | 50.0 [50.0, 50.0] |
| 0 | swapped | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | swapped | pre | 0.2 [0.0, 0.6] | 99.8 [99.4, 100.0] | 50.0 [50.0, 50.0] |
| 0 | swapped | early | 81.6 [77.5, 85.5] | 49.6 [44.3, 54.9] | 65.6 [63.1, 68.1] |
| 0 | swapped | late | 71.3 [66.4, 75.8] | 47.1 [42.2, 52.0] | 59.2 [56.2, 62.2] |
| 0 | swapped | still_late | 1.8 [0.6, 3.3] | 98.2 [96.7, 99.4] | 50.0 [50.0, 50.0] |
| 0 | starting | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | starting | pre | 0.2 [0.0, 0.6] | 99.8 [99.4, 100.0] | 50.0 [50.0, 50.0] |
| 0 | starting | early | 81.6 [77.5, 85.5] | 49.6 [44.3, 54.9] | 65.6 [63.1, 68.1] |
| 0 | starting | late | 86.7 [83.4, 89.8] | 16.6 [13.1, 20.3] | 51.7 [49.7, 53.6] |
| 0 | starting | still_late | 1.8 [0.6, 3.3] | 98.2 [96.7, 99.4] | 50.0 [50.0, 50.0] |
| 1 | coherent | visible | 99.8 [99.4, 100.0] | 100.0 [100.0, 100.0] | 99.9 [99.7, 100.0] |
| 1 | coherent | pre | 1.2 [0.4, 2.1] | 98.8 [97.9, 99.6] | 50.0 [50.0, 50.0] |
| 1 | coherent | early | 42.8 [37.7, 47.9] | 68.8 [63.7, 73.6] | 55.8 [53.5, 58.0] |
| 1 | coherent | late | 87.5 [84.4, 90.4] | 89.1 [85.9, 92.0] | 88.3 [86.2, 90.3] |
| 1 | coherent | still_late | 3.9 [2.3, 5.7] | 96.1 [94.3, 97.7] | 50.0 [50.0, 50.0] |
| 1 | swapped | visible | 99.8 [99.4, 100.0] | 100.0 [100.0, 100.0] | 99.9 [99.7, 100.0] |
| 1 | swapped | pre | 1.2 [0.4, 2.1] | 98.8 [97.9, 99.6] | 50.0 [50.0, 50.0] |
| 1 | swapped | early | 42.8 [37.7, 47.9] | 68.8 [63.7, 73.6] | 55.8 [53.5, 58.0] |
| 1 | swapped | late | 60.4 [55.3, 65.2] | 53.9 [48.8, 58.8] | 57.1 [54.1, 60.1] |
| 1 | swapped | still_late | 3.9 [2.3, 5.7] | 96.1 [94.3, 97.7] | 50.0 [50.0, 50.0] |
| 1 | starting | visible | 99.8 [99.4, 100.0] | 100.0 [100.0, 100.0] | 99.9 [99.7, 100.0] |
| 1 | starting | pre | 1.2 [0.4, 2.1] | 98.8 [97.9, 99.6] | 50.0 [50.0, 50.0] |
| 1 | starting | early | 42.8 [37.7, 47.9] | 68.8 [63.7, 73.6] | 55.8 [53.5, 58.0] |
| 1 | starting | late | 69.9 [65.4, 74.4] | 54.3 [49.2, 59.2] | 62.1 [59.4, 64.9] |
| 1 | starting | still_late | 3.9 [2.3, 5.7] | 96.1 [94.3, 97.7] | 50.0 [50.0, 50.0] |

## 83M conventional open

| Seed | Predictor | Incoming | Return | Balanced | Movie site A | Movie site B | Revealed site A | Revealed site B | Movie minus still, pp |
|---|---|---|---|---|---|---|---|---|---|
| 0 | coherent | 99.0 [98.0, 99.8] | 99.4 [98.6, 100.0] | 99.2 [98.6, 99.7] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | -0.2 [-0.7, 0.3] |
| 0 | swapped | 99.0 [98.0, 99.8] | 99.4 [98.6, 100.0] | 99.2 [98.6, 99.7] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | -0.2 [-0.7, 0.3] |
| 0 | starting | 99.0 [98.0, 99.8] | 99.2 [98.4, 99.8] | 99.1 [98.5, 99.6] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | -0.3 [-0.8, 0.2] |
| 1 | coherent | 96.7 [95.1, 98.0] | 98.0 [96.7, 99.2] | 97.4 [96.3, 98.3] | 98.8 [97.3, 100.0] | 98.8 [97.3, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.4 [-0.7, 1.6] |
| 1 | swapped | 96.5 [94.7, 97.9] | 98.0 [96.7, 99.2] | 97.3 [96.2, 98.2] | 98.8 [97.3, 100.0] | 98.8 [97.3, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.3 [-0.8, 1.5] |
| 1 | starting | 96.5 [94.7, 97.9] | 98.0 [96.7, 99.2] | 97.3 [96.2, 98.2] | 98.8 [97.3, 100.0] | 98.8 [97.3, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.3 [-0.8, 1.4] |

### Coherent minus control, percentage points

| Seed | Control | Incoming | Return | Balanced |
|---|---|---|---|---|
| 0 | swapped | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 0 | starting | 0.0 [0.0, 0.0] | 0.2 [0.0, 0.6] | 0.1 [0.0, 0.3] |
| 1 | swapped | 0.2 [0.0, 0.6] | 0.0 [0.0, 0.0] | 0.1 [0.0, 0.3] |
| 1 | starting | 0.2 [0.0, 0.6] | 0.0 [-0.6, 0.6] | 0.1 [-0.2, 0.5] |

### Natural histories and controls

| Seed | Predictor | Input | Incoming | Return | Balanced |
|---|---|---|---|---|---|
| 0 | coherent | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | coherent | pre | 0.6 [0.0, 1.4] | 99.4 [98.6, 100.0] | 50.0 [50.0, 50.0] |
| 0 | coherent | early | 81.4 [77.5, 85.4] | 97.1 [95.1, 98.8] | 89.3 [87.2, 91.3] |
| 0 | coherent | still_early | 3.9 [2.1, 5.9] | 99.2 [98.4, 99.8] | 51.6 [50.8, 52.4] |
| 0 | coherent | late | 99.0 [98.0, 99.8] | 99.4 [98.6, 100.0] | 99.2 [98.6, 99.7] |
| 0 | coherent | still_late | 99.4 [98.6, 100.0] | 99.4 [98.6, 100.0] | 99.4 [98.9, 99.8] |
| 0 | swapped | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | swapped | pre | 0.6 [0.0, 1.4] | 99.4 [98.6, 100.0] | 50.0 [50.0, 50.0] |
| 0 | swapped | early | 81.4 [77.5, 85.4] | 97.1 [95.1, 98.8] | 89.3 [87.2, 91.3] |
| 0 | swapped | still_early | 3.9 [2.1, 5.9] | 99.2 [98.4, 99.8] | 51.6 [50.8, 52.4] |
| 0 | swapped | late | 99.0 [98.0, 99.8] | 99.4 [98.6, 100.0] | 99.2 [98.6, 99.7] |
| 0 | swapped | still_late | 99.4 [98.6, 100.0] | 99.4 [98.6, 100.0] | 99.4 [98.9, 99.8] |
| 0 | starting | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | starting | pre | 0.6 [0.0, 1.4] | 99.4 [98.6, 100.0] | 50.0 [50.0, 50.0] |
| 0 | starting | early | 81.4 [77.5, 85.4] | 97.1 [95.1, 98.8] | 89.3 [87.2, 91.3] |
| 0 | starting | still_early | 3.9 [2.1, 5.9] | 99.2 [98.4, 99.8] | 51.6 [50.8, 52.4] |
| 0 | starting | late | 99.0 [98.0, 99.8] | 99.2 [98.4, 99.8] | 99.1 [98.5, 99.6] |
| 0 | starting | still_late | 99.4 [98.6, 100.0] | 99.4 [98.6, 100.0] | 99.4 [98.9, 99.8] |
| 1 | coherent | visible | 99.6 [99.0, 100.0] | 99.6 [99.0, 100.0] | 99.6 [99.2, 99.9] |
| 1 | coherent | pre | 2.1 [1.0, 3.5] | 97.9 [96.5, 99.0] | 50.0 [50.0, 50.0] |
| 1 | coherent | early | 64.6 [60.2, 69.1] | 97.3 [95.7, 98.6] | 81.0 [78.6, 83.3] |
| 1 | coherent | still_early | 3.1 [1.6, 4.9] | 98.2 [97.1, 99.2] | 50.7 [50.0, 51.5] |
| 1 | coherent | late | 96.7 [95.1, 98.0] | 98.0 [96.7, 99.2] | 97.4 [96.3, 98.3] |
| 1 | coherent | still_late | 96.1 [93.9, 98.0] | 97.9 [96.5, 99.0] | 97.0 [95.7, 98.0] |
| 1 | swapped | visible | 99.6 [99.0, 100.0] | 99.6 [99.0, 100.0] | 99.6 [99.2, 99.9] |
| 1 | swapped | pre | 2.1 [1.0, 3.5] | 97.9 [96.5, 99.0] | 50.0 [50.0, 50.0] |
| 1 | swapped | early | 64.6 [60.2, 69.1] | 97.3 [95.7, 98.6] | 81.0 [78.6, 83.3] |
| 1 | swapped | still_early | 3.1 [1.6, 4.9] | 98.2 [97.1, 99.2] | 50.7 [50.0, 51.5] |
| 1 | swapped | late | 96.5 [94.7, 97.9] | 98.0 [96.7, 99.2] | 97.3 [96.2, 98.2] |
| 1 | swapped | still_late | 96.1 [93.9, 98.0] | 97.9 [96.5, 99.0] | 97.0 [95.7, 98.0] |
| 1 | starting | visible | 99.6 [99.0, 100.0] | 99.6 [99.0, 100.0] | 99.6 [99.2, 99.9] |
| 1 | starting | pre | 2.1 [1.0, 3.5] | 97.9 [96.5, 99.0] | 50.0 [50.0, 50.0] |
| 1 | starting | early | 64.6 [60.2, 69.1] | 97.3 [95.7, 98.6] | 81.0 [78.6, 83.3] |
| 1 | starting | still_early | 3.1 [1.6, 4.9] | 98.2 [97.1, 99.2] | 50.7 [50.0, 51.5] |
| 1 | starting | late | 96.5 [94.7, 97.9] | 98.0 [96.7, 99.2] | 97.3 [96.2, 98.2] |
| 1 | starting | still_late | 96.1 [93.9, 98.0] | 97.9 [96.5, 99.0] | 97.0 [95.7, 98.0] |

## 83M conventional opaque

| Seed | Predictor | Incoming | Return | Balanced | Movie site A | Movie site B | Revealed site A | Revealed site B | Movie minus still, pp |
|---|---|---|---|---|---|---|---|---|---|
| 0 | coherent | 95.1 [93.2, 97.1] | 93.8 [91.4, 96.1] | 94.4 [93.0, 95.8] | 96.1 [93.4, 98.4] | 95.7 [93.0, 98.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 44.4 [43.0, 45.8] |
| 0 | swapped | 66.0 [61.1, 70.7] | 93.9 [91.6, 96.1] | 80.0 [77.5, 82.4] | 83.6 [78.9, 87.9] | 87.9 [84.0, 91.8] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 30.0 [27.5, 32.4] |
| 0 | starting | 85.4 [81.8, 88.7] | 93.9 [91.6, 96.1] | 89.6 [87.7, 91.5] | 90.6 [86.7, 94.1] | 89.5 [85.5, 93.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 39.6 [37.7, 41.5] |
| 1 | coherent | 88.3 [85.0, 91.4] | 89.8 [86.7, 93.0] | 89.1 [86.8, 91.2] | 91.0 [87.5, 94.5] | 92.2 [88.7, 95.3] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 39.1 [36.8, 41.2] |
| 1 | swapped | 61.3 [56.2, 66.0] | 89.6 [86.3, 92.8] | 75.5 [72.9, 78.0] | 84.4 [79.7, 88.7] | 84.8 [80.1, 89.1] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 25.5 [22.9, 28.0] |
| 1 | starting | 73.4 [68.9, 77.7] | 88.5 [85.2, 91.8] | 81.0 [78.4, 83.4] | 80.9 [75.8, 85.5] | 82.8 [78.1, 87.1] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 31.0 [28.4, 33.4] |

### Coherent minus control, percentage points

| Seed | Control | Incoming | Return | Balanced |
|---|---|---|---|---|
| 0 | swapped | 29.1 [24.6, 33.6] | -0.2 [-1.0, 0.6] | 14.5 [12.2, 16.7] |
| 0 | starting | 9.8 [7.2, 12.5] | -0.2 [-0.8, 0.4] | 4.8 [3.5, 6.2] |
| 1 | swapped | 27.0 [22.7, 31.4] | 0.2 [-0.4, 0.8] | 13.6 [11.4, 15.8] |
| 1 | starting | 14.8 [11.7, 18.4] | 1.4 [0.4, 2.5] | 8.1 [6.4, 9.9] |

### Natural histories and controls

| Seed | Predictor | Input | Incoming | Return | Balanced |
|---|---|---|---|---|---|
| 0 | coherent | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | coherent | pre | 0.6 [0.0, 1.4] | 99.4 [98.6, 100.0] | 50.0 [50.0, 50.0] |
| 0 | coherent | early | 76.0 [71.9, 80.1] | 62.5 [57.2, 67.8] | 69.2 [66.8, 71.7] |
| 0 | coherent | still_early | 13.5 [10.2, 17.0] | 95.3 [93.4, 97.1] | 54.4 [52.9, 56.1] |
| 0 | coherent | late | 95.1 [93.2, 97.1] | 93.8 [91.4, 96.1] | 94.4 [93.0, 95.8] |
| 0 | coherent | still_late | 1.4 [0.4, 2.5] | 98.6 [97.5, 99.6] | 50.0 [50.0, 50.0] |
| 0 | coherent | carry_then_covered | 14.1 [10.9, 17.4] | 93.9 [91.6, 96.1] | 54.0 [52.7, 55.4] |
| 0 | swapped | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | swapped | pre | 0.6 [0.0, 1.4] | 99.4 [98.6, 100.0] | 50.0 [50.0, 50.0] |
| 0 | swapped | early | 76.0 [71.9, 80.1] | 62.5 [57.2, 67.8] | 69.2 [66.8, 71.7] |
| 0 | swapped | still_early | 13.5 [10.2, 17.0] | 95.3 [93.4, 97.1] | 54.4 [52.9, 56.1] |
| 0 | swapped | late | 66.0 [61.1, 70.7] | 93.9 [91.6, 96.1] | 80.0 [77.5, 82.4] |
| 0 | swapped | still_late | 1.4 [0.4, 2.5] | 98.6 [97.5, 99.6] | 50.0 [50.0, 50.0] |
| 0 | swapped | carry_then_covered | 18.9 [15.2, 22.9] | 87.3 [84.0, 90.4] | 53.1 [51.8, 54.6] |
| 0 | starting | visible | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| 0 | starting | pre | 0.6 [0.0, 1.4] | 99.4 [98.6, 100.0] | 50.0 [50.0, 50.0] |
| 0 | starting | early | 76.0 [71.9, 80.1] | 62.5 [57.2, 67.8] | 69.2 [66.8, 71.7] |
| 0 | starting | still_early | 13.5 [10.2, 17.0] | 95.3 [93.4, 97.1] | 54.4 [52.9, 56.1] |
| 0 | starting | late | 85.4 [81.8, 88.7] | 93.9 [91.6, 96.1] | 89.6 [87.7, 91.5] |
| 0 | starting | still_late | 1.4 [0.4, 2.5] | 98.6 [97.5, 99.6] | 50.0 [50.0, 50.0] |
| 0 | starting | carry_then_covered | 16.4 [13.1, 19.9] | 92.6 [90.0, 94.9] | 54.5 [53.1, 56.0] |
| 1 | coherent | visible | 99.6 [99.0, 100.0] | 99.6 [99.0, 100.0] | 99.6 [99.2, 99.9] |
| 1 | coherent | pre | 2.1 [1.0, 3.5] | 97.9 [96.5, 99.0] | 50.0 [50.0, 50.0] |
| 1 | coherent | early | 35.9 [30.9, 41.0] | 81.4 [77.1, 85.5] | 58.7 [56.8, 60.6] |
| 1 | coherent | still_early | 13.7 [10.4, 17.2] | 93.0 [90.2, 95.5] | 53.3 [52.0, 54.8] |
| 1 | coherent | late | 88.3 [85.0, 91.4] | 89.8 [86.7, 93.0] | 89.1 [86.8, 91.2] |
| 1 | coherent | still_late | 6.1 [3.7, 8.6] | 93.9 [91.4, 96.3] | 50.0 [50.0, 50.0] |
| 1 | coherent | carry_then_covered | 17.4 [13.5, 21.3] | 86.9 [83.4, 90.4] | 52.1 [50.8, 53.6] |
| 1 | swapped | visible | 99.6 [99.0, 100.0] | 99.6 [99.0, 100.0] | 99.6 [99.2, 99.9] |
| 1 | swapped | pre | 2.1 [1.0, 3.5] | 97.9 [96.5, 99.0] | 50.0 [50.0, 50.0] |
| 1 | swapped | early | 35.9 [30.9, 41.0] | 81.4 [77.1, 85.5] | 58.7 [56.8, 60.6] |
| 1 | swapped | still_early | 13.7 [10.4, 17.2] | 93.0 [90.2, 95.5] | 53.3 [52.0, 54.8] |
| 1 | swapped | late | 61.3 [56.2, 66.0] | 89.6 [86.3, 92.8] | 75.5 [72.9, 78.0] |
| 1 | swapped | still_late | 6.1 [3.7, 8.6] | 93.9 [91.4, 96.3] | 50.0 [50.0, 50.0] |
| 1 | swapped | carry_then_covered | 13.7 [10.2, 17.2] | 87.3 [83.8, 90.6] | 50.5 [49.4, 51.7] |
| 1 | starting | visible | 99.6 [99.0, 100.0] | 99.6 [99.0, 100.0] | 99.6 [99.2, 99.9] |
| 1 | starting | pre | 2.1 [1.0, 3.5] | 97.9 [96.5, 99.0] | 50.0 [50.0, 50.0] |
| 1 | starting | early | 35.9 [30.9, 41.0] | 81.4 [77.1, 85.5] | 58.7 [56.8, 60.6] |
| 1 | starting | still_early | 13.7 [10.4, 17.2] | 93.0 [90.2, 95.5] | 53.3 [52.0, 54.8] |
| 1 | starting | late | 73.4 [68.9, 77.7] | 88.5 [85.2, 91.8] | 81.0 [78.4, 83.4] |
| 1 | starting | still_late | 6.1 [3.7, 8.6] | 93.9 [91.4, 96.3] | 50.0 [50.0, 50.0] |
| 1 | starting | carry_then_covered | 16.8 [12.9, 20.7] | 87.1 [83.6, 90.4] | 52.0 [50.6, 53.4] |

## Coherent opaque minus matched open, percentage points

| Seed | Incoming | Return | Balanced | Site |
|---|---|---|---|---|
| 0 | -3.9 [-6.1, -1.8] | -5.7 [-8.0, -3.5] | -4.8 [-6.2, -3.3] | -4.1 [-5.9, -2.5] |
| 1 | -8.4 [-11.5, -5.5] | -8.2 [-11.3, -5.3] | -8.3 [-10.4, -6.3] | -7.2 [-9.6, -5.1] |
