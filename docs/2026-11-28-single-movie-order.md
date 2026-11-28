# Can one movie support a supervised direction judgment?

The prior diagnostic decoded the ordering of two supplied histories. This secondary diagnostic scores one history at a time under the same trained 100k forecast correction, before the new order-learning fit. Use the spatial mean of the predicted box patches for the observed movie minus that same route's repeated-cutoff forecast. Hopper side determines which of two fixed readouts is used. No opposite route, test labels, candidate endings, test-set feature moments or other layout enters a movie's score.

Train one 384-dimensional linear ridge model for each pretrained seed and hopper side. Fit once on the 256 reserved training layouts, one balanced lighting condition per layout and both routes with labels −1 (return) and +1 (addition). Center and standardize each feature on training rows alone with a standard deviation floor of 1e-8. The training labels are balanced and the centered feature mean receives score zero. Set the ridge penalty to one in a training kernel divided by feature count, mirroring the prior paired decoder. Fix the decision threshold at zero. Use half-credit for exact ties. Hold out all 96 new evaluation layouts, each under both lights.

Primary evidence for single-movie decoding for a seeded model requires the lower 95% layout-bootstrap bound on balanced accuracy above 50% in each light plus above-chance point estimates for each class in each light. Also report each class accuracy, strict paired successes, within-layout ordering, pooled lighting results and the repeated-cutoff control. For the static control subtract the repeated-cutoff representation from itself and apply the same fitted readout. Balanced accuracy and paired ordering must equal 50%, even when an intercept produces a class preference. Native behavioral advancement thresholds still apply only to the model's own ending judgment. This is a supervised, within-trajectory-family test on new layouts.

For a descriptive scalar reference, freeze a one-feature readout on the 128 earlier diagnostic layouts in the 54-million range, using both lights, class labels, and a side-specific ridge and threshold as above. Its input is the original movie's native margin for the added ending minus that route's repeated-cutoff margin for the added ending. Score it on the identical 96 new test layouts. It requires the two candidate banks at inference. Also report the unmodified native margin without a supervised readout. Differences between supervised feature readouts are descriptive because their fitting layouts differ.

## Results on 96 fresh layouts

| Seed | Scoring rule | Correct returns | Correct additions | Balanced accuracy [95% CI] | Paired ordering [95% CI] |
|---|---|---:|---:|---:|---:|
| 0 | Native ending distance | 95.8% | 1.6% | 48.7% [46.9, 50.3] | 43.8% [34.9, 52.6] |
| 0 | Supervised native-margin readout | 55.2% | 47.4% | 51.3% [48.2, 54.4] | 46.9% [38.0, 55.7] |
| 0 | Supervised box-vector readout | 58.9% | 49.5% | 54.2% [50.8, 57.6] | 66.1% [57.3, 75.0] |
| 1 | Native ending distance | 87.5% | 11.5% | 49.5% [46.6, 52.1] | 29.2% [20.8, 38.0] |
| 1 | Supervised native-margin readout | 58.3% | 47.9% | 53.1% [49.7, 56.5] | 70.8% [62.0, 79.2] |
| 1 | Supervised box-vector readout | 58.3% | 63.0% | 60.7% [56.2, 65.1] | 80.7% [72.9, 88.0] |

Seed 1 passed the single-movie evidence rule in both lights. Its balanced accuracy was 60.4% [55.7, 65.1] with shadows and 60.9% [56.2, 66.1] without. Seed 0 missed the criterion. Its unshadowed balanced-accuracy lower bound was exactly 50%, and it classified 49.5% of additions correctly when averaged over lighting. Both static controls reached exactly 50% on balanced occupancy and pair ordering. A calibration threshold applied independently to each movie remains harder than ordering the two movie scores after inference.

The first static-control audit detected a numerical artifact: a batched matrix-vector implementation summed identical floating-point coordinates in different orders, creating differences below 7 × 10⁻¹⁷ between equal vectors. Using an explicit sum along each feature vector’s channel axis made the mathematically identical scores bitwise equal. The fitting data, ridge solution, decision thresholds, and declared metrics stayed fixed. A fixture verified that replacing every companion return movie leaves every addition score unchanged. The two parents’ feature and distance archives were validated against the manifest. [Single-movie held-out scores and layout intervals](/mnt/data/jepamath/order-learning/single-movie-analysis.json)
