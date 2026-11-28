# Can a supervised readout recover the order of two moving frames?

The earlier exact-frame diagnostic contains 128 qualified layouts with the same frame multiset and identical cutoff pixels for incoming and returning routes. Their native ending preferences were near chance or reversed. This development diagnostic asks whether training a linear readout on other layouts recovers route order from the already frozen networks. The readout is given paired movies and hopper side. It receives route labels in its training folds. Success would establish that these pooled features contain recoverable information correlated with the order of the two positions on this trajectory family.

## Fixed protocol

Keep the original images, hopper masking, 20-frame window, two parent checkpoints, and 100k adapters. Every endpoint has one 384-channel feature vector per route. Pool the context encoder by spatially averaging its last observed temporal slot. Pool the uncorrected and corrected predicted embeddings by averaging the existing box patch set at the forecast slot. Use the same procedures for the repeated cutoff frame. Save incoming minus returning differences. The identical repeated-frame representations must yield zero differences for every layout, lighting and model, and 50% ordering under the same classifier.

Create four fixed scene-held-out folds by sorting layout IDs and assigning ranks modulo four within each of the four starting-inventory and hopper-side cells. Both lights and both routes stay together. Use one ridge direction readout per hopper side, learned jointly across both lights and inventories. Scale each channel by the train-fold RMS of the signed paired difference (floor 1e-8), equivalent to standardization on mirrored pairs. Use a zero-intercept linear ridge predictor with the kernel X Xᵀ divided by feature dimension and unit ridge penalty. Apply identical folds and regularization at all stages and both seeds. No cutoff selection or tuning.

Primary accuracy is the fraction of held-out layouts whose incoming movie receives the higher readout score, averaging lights within layout and counting ties as half. Report results in each light too. Refit with 999 independently drawn route-label sign flips per layout, shared across its light renders, models and stages. Correct the six primary tests by using the maximum pooled accuracy from each permutation. Require corrected p ≤ 0.05 and both lighting point estimates above 50% for a positive result. Use scene bootstrap intervals of the fixed out-of-fold scores as descriptive intervals conditional on these fitted readouts. A negative result leaves information in other features or nonlinear readouts unresolved. Compare the two seeds descriptively.

## Results

All six static controls produced identical route vectors and 50% held-out ordering. The familywise permutation null's 95th percentile was 62.1%. Lit and unshadowed trials share layouts, and both lights from each layout stayed in the same train/test fold.

| Seed | Pooled representation | Lit | Shadows off | Both lights, 95% descriptive CI | Familywise permutation p |
|---|---|---:|---:|---:|---:|
| 0 | Last context slot | 71.1% | 75.0% | 73.0% [65.6, 80.1] | .002 |
| 0 | Predicted box | 62.5% | 61.7% | 62.1% [54.3, 69.9] | .058 |
| 0 | Corrected predicted box | 65.6% | 61.7% | 63.7% [55.5, 71.5] | .029 |
| 1 | Last context slot | 53.1% | 56.3% | 54.7% [46.5, 62.9] | .645 |
| 1 | Predicted box | 87.5% | 86.7% | 87.1% [81.6, 92.2] | .001 |
| 1 | Corrected predicted box | 84.4% | 85.9% | 85.2% [79.3, 90.6] | .001 |

Seed 1's trained readout recovered paired route order from its predicted box in every fold. Its own corrected ending-distance comparison on these movies selected the correct ordering on only 36.7% of layouts averaged over lights. In a post hoc comparison, merely reversing that score reached 63.3%. The supervised readout exceeded even this reversed comparison by 21.9 points, with a descriptive paired interval of 12.1 to 31.3 points. Seed 0's corrected box forecast also passed the prespecified evidence criterion. Seed 0's uncorrected forecast and seed 1's pooled context gave inconclusive evidence. The nonlinear predictor accesses spatially distributed context tokens that the context readout discarded through averaging.

The two endpoints answer different questions. The supervised readout distinguishes two supplied histories after learning from the correct route labels on other layouts. The native model must anticipate the actual future using its own distance to candidate endings. The result localizes a gap between recoverable information and the ending preference. Further forecasting work can directly test how forecast features are compared with the true future. Hidden quantity remains untested. [Fold assignments, out-of-fold choices and permutation results](/mnt/data/jepamath/order-representation/analysis.json) · [Descriptive native-score comparison](/mnt/data/jepamath/order-representation/native-descriptive.json)

The inference rental completed all 256 model-layout evaluations. Its estimated cost was $0.0168. The supervisor verified teardown of instance 63092795. [Ledger](/mnt/data/jepamath/order-representation/status.log) · [Prelaunch comparison](/mnt/data/jepamath/order-representation/quote.json)

### Single-movie inference remains open

All 16 feature archives contain layout IDs, the manifest hash and one incoming-minus-returning vector per layout, light, input mode and stage. The movie mode stores the difference between routes. Its repeated-cutoff counterpart is identically zero. These records cannot reconstruct either individual movie vector relative to its own repeated-cutoff vector. The original distance-score files do contain per-movie candidate distances, but they do not contain the 384-channel vectors. Evaluating a single-movie readout in this representation would require a new extraction that retains each route separately. The current paired result establishes no single-movie classification accuracy.
