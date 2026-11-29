# When did the directly trained late forecast improve?

This retrospective analysis describes 5k, 30k and 100k updates on the retired 80M layout panel. Keep both verified 73M pretrained parents, the exact stored head checkpoints, their frozen context and moving experts, all 256 layouts and both open and opaque views. The original 100k outcomes and gates remain fixed.

Evaluate the native model at the natural 6.50-second cutoff and its own repeated-current cutoff. Keep the unchanged state and both prespecified occupied site banks, original RGB masking and ordinary scene-level choices. Evaluate seven resting heads for each parent, the 0-update starting head and coherent or shuffled continuations at 5k, 30k and 100k. Native encoder features are shared between the seven heads. Compare all fresh 100k and starting scores, layout by layout, to the archived records. Numerical deviations on another GPU should be reported; reconstruct the original discrete choices and their paired differences.

For each parent, window type and stage report incoming additions, correct returns, site selection by path, equal-weight incoming/return balanced accuracy, and late minus static balanced accuracy. Summarize coherent 5k to 30k, 30k to 100k and 5k to 100k changes on each layout, plus coherent minus shuffled at 5k, 30k and 100k. Use the original 10,000 whole-layout bootstrap resamples and keep each seed separate. Intermediate scores are retrospective descriptive results. None can change a checkpoint or claim.

## Observed learning curve

On the opaque panel, coherent training improved balanced accuracy from 87.2% at 5k updates to 91.1% at 30k and 92.2% at 100k for parent 0. Parent 1 progressed from 73.5% to 80.6% and 83.2%. Paired 5k-to-100k gains were 5.0 percentage points [3.1, 6.9] and 9.7 [7.3, 12.1]. From 30k to 100k, parent 0 gained 1.1 points [0.0, 2.1] and parent 1 gained 2.6 [1.0, 4.3]. The controls with shuffled opaque futures remained near 50% balanced. Both open curves were already near their final values at 5k. Every archived starting and 100k raw native distance matched the re-evaluation exactly. The separate retrospective GPU rental cost $0.02137 and closed with verified teardown.

[Full tables and paired intervals](/mnt/data/jepamath/late-learning-curve/learning-curve.md) · [Figure](/mnt/data/jepamath/late-learning-curve/learning-curve.png) · [Raw-block checks and numerical results](/mnt/data/jepamath/late-learning-curve/learning-curve.json)
