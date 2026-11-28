# Does a placement forecast follow the physical phase across transfer speeds?

## Protocol fixed before model scoring

Use both frozen seed-0 endpoints. Test 128 new layouts, with 32 in each combination of one or two starting cylinders and hopper on left or right. Exclude the eight feasibility layouts. Within each fresh layout reuse the same objects, routes, colors, camera and eight independent candidate endings at both speeds. Render the original action (4.25 s) and the same action taking 25% longer (5.3125 s), starting at 1 s. Score each return, incoming placement and shuffle separately. No readout fitting or JEPA updates are part of this experiment.

| Physical phase | Original last observed time | Slower last observed time |
|---|---:|---:|
| Approaching horizontally | 4.000 s | 4.750 s |
| Descending above the destination | 4.750 s | 5.6875 s |

Score both speeds at all three clock times. Each input has 20 frames at 4 fps; render the fractional-offset window at its own camera times and fill any missing pre-action history with the same pre-action footage as before. Use the same forecast slot, hopper mask, shared ending candidates and native box-patch score throughout. Repeat the final frame as a static control. Physically validate the grasp, release, final inventory and matched object poses within 1 mm. Require an incoming horizontal gap over 2 cm during approach and an object still above its destination during descent.

The primary outcome is single-movie incoming accuracy. Report scene-paired 95% bootstrap intervals for descent minus approach at each speed, the original-minus-slower contrast at the shared 4.75 s clock time, and slower-minus-original at each matched pose. Positive lower bounds for both within-speed descent gains and the same-clock contrast support a phase-dependent change across these schedules. Fixed elapsed time alone cannot account for a reliable same-clock difference. Position, speed, time since grasp and recent motion can still contribute. A non-significant tempo difference alone cannot establish equivalence. Report return, shuffle, initial count, tray side, visible qualification and repeated-frame controls.

Advance a checkpoint toward a single hidden-transfer confirmation only if the visible controls qualify (per-route lower bounds above 75%) and both incoming and return lower bounds exceed 60% during horizontal approach at both speeds. The two endpoints share the same parent seed. Treat their agreement as within-seed evidence.

As an auxiliary appearance control, compare the current box-region RGB pixels to the last frame of each of the eight candidate endings using mean absolute pixel distance, averaging the four distances per count. This readout has no fitted parameters and receives no previous frames. Include settled-ending accuracy to verify the candidates work in pixel space. Its scores describe how informative the visible arrangement already is.

## Independent occupancy calibration

Before inspecting either new study's model scores, use the earlier 128 timing layouts to fit one additive decision threshold per continuation. Use only whole-box margins at 4.00 s on the common-pickup returns and additions. Maximize equally weighted class accuracy, breaking ties toward the native zero threshold. Freeze the constants and evaluate them on the original and slower physical approaches and on the same-count study's two correct-site versus unchanged-ending choices. Report return and incoming accuracy separately and the paired change in balanced accuracy. An externally calibrated score is a diagnostic for a decision bias. The native advancement rule remains the criterion for hidden transfer. [Frozen fit](/mnt/data/jepamath/destination-tempo/frozen-occupancy-thresholds.json)

## Fresh-layout results

All 128 layouts qualified, with 32 per starting-count and hopper-side combination. The maximum discrepancy in simulated object positions at the paired physical phases was 0.021 mm. Both checkpoints qualified on the revealed endings. The table gives native accuracy for an incoming placement with a 95% interval obtained by resampling entire layouts.

| Last observed phase | Time | Ordinary continuation | Extra mid-carry masking |
|---|---:|---:|---:|
| Original approach | 4.00 s | 35.2% [26.6, 43.8] | 19.5% [13.3, 26.6] |
| Slower approach | 4.75 s | 31.2% [23.4, 39.1] | 20.3% [13.3, 27.3] |
| Original descent | 4.75 s | 72.7% [64.8, 80.5] | 81.2% [74.2, 87.5] |
| Slower descent | 5.6875 s | 78.1% [71.1, 85.2] | 78.1% [70.3, 85.2] |

At 4.75 s the original-minus-slower incoming difference was 41.4 percentage points [32.0, 50.8] for ordinary training and 60.9 [52.3, 69.5] for extra masking. Both within-speed descent gains also had positive lower bounds. These forecasts depend on information about the stage of the transfer. Elapsed time alone cannot distinguish the two movies at 4.75 s. The same physical phases produced broadly similar point estimates under the different schedules, with enough uncertainty for several points of tempo effect. At the two approach times, returns were chosen correctly on 93.0–98.4% of movies and shuffles on 83.6–89.1%. [All per-route results, matched differences and subgroup intervals](/mnt/data/jepamath/destination-tempo/results/tempo-summary.json) · [Phase comparison figure](figures/placement-tempo.png)

The ordinary model benefited from seeing motion at both approach times (16.4 and 12.5 points above the repeated frame). The extra-masking model's approach differences were −3.9 and −3.1 points with intervals spanning zero. The descent benefit from history was positive in three of four model and speed combinations. A current-frame raw-pixel distance chose the higher count on 0% of incoming approaches and 5.5% of descents at either speed, yet correctly classified every revealed ending. [Raw RGB control](/mnt/data/jepamath/destination-tempo/pixel-control.json)

The independently fitted threshold raised incoming approach accuracy to 53.9% and 54.7% for ordinary training and 46.1% and 48.4% for extra masking (original and slower schedules respectively). Return accuracy fell to 78.9–89.8%. The change in balanced accuracy was +2.3 points [−2.0, 7.0] and +8.2 [4.7, 12.1] for ordinary training, and +7.0 [2.3, 11.3] and +9.0 [4.3, 13.7] for extra masking. A global preference for the unchanged ending contributes, but correcting it leaves substantial errors on incoming trials. Both arms share the same starting training seed. Keep hidden transfer deferred and use the predeclared same-count site comparison to distinguish difficulty localizing a destination from difficulty predicting new occupancy. [Frozen-threshold transfer](/mnt/data/jepamath/destination-tempo/threshold-transfer.json) · [Same-count protocol](2026-11-28-site-choice.md)

Both checkpoints finished on one on-demand RTX 3090. The supervisor recorded an estimated $0.0428 and verified teardown. Each reported accuracy reconciled to the complete set of per-layout distance vectors. [Cloud ledger](/mnt/data/jepamath/destination-tempo/status.log)
