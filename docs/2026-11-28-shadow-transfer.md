# Does early destination and occupancy evidence transfer without cast shadows?

## Protocol

The first two-site set retained only 128 of 1,767 attempted layouts. Its 1 cm landing tolerance selected somewhat larger cylinders and smaller trays. A lighting audit further established that every route-specific change in the lower image vanished when cast shadows were disabled. Freeze this confirmation before examining the seven checkpoints' site-choice results. Use 128 new layouts, 32 per initial count and side, from the 44-million seed range. Use the actual settled locations as the centers of independently jittered alternatives, accept scripted-to-achieved discrepancies up to 4 cm, and require the two achieved sites to remain at least 8 cm apart. Preserve the existing grasp, visibility, approach-distance and route-divergence checks. Render each eligible scene twice with identical physics, once with and once without cast shadows. Match candidate illumination to its query. Use the original full-box native distances and verify the revealed control separately for each lighting condition.

At 4.00 s, assess site A versus B at the same count, incoming versus the unchanged ending, and returns versus the two possible additions. Report each route and paired lighting differences. The two independent plain video-only 100k seeds are primary. The two longer seed-0 continuations, two privileged renderer-ID checkpoints and single v5 motion-group model are descriptive. A native advance requires visible per-site lower bounds above 75% and lower bounds above 60% for both early sites, incoming and returns in both lighting conditions. A single successful training seed warrants replication. Attribute a paired lighting effect to the rendering intervention, which also changes static shadows on trays and objects.

## Can a small trained readout recover the missing behavior?

On the earlier 128 distinct shadowed site-choice layouts, fit one three-coefficient score per checkpoint. Its inputs are the negative whole-box distances to each candidate from the movie, the repeated current frame, and the pre-action context. Train a pairwise logistic regression with no intercept on differences between the known legal ending and its alternative. The same three weights score all candidates in both tasks. No count, site, box side, simulator coordinate, or lighting indicator enters this score. The true correspondence between a route and the independently rendered candidate is supervision for this diagnostic. Earlier layouts become training data for this readout only. Fresh layouts receive one frozen evaluation. Include a second fit with only the last-frame and pre-action distances, and the original unfitted movie distance.

Give equal weight to site choice and occupancy, and to returns and incoming movies within occupancy. Mirror each pair during fitting, scale features by their fit-set weighted RMS without centering, and use L2 regression with C=1. Use the same rule for all models. Report the above per-route bounds and the paired improvement in occupancy over native scoring and over the control without the movie. The learned score has its own result in the report. It cannot meet a native-model milestone. Archive weights and training-scene IDs so future runs can hold the decision fixed.

## Confirmation on the full fresh sample

All 128 attempted layouts passed the physics and rendering checks. All seven checkpoints qualified on the revealed endings with shadows both on and off. The frozen three-weight readout generalized from the more selective training layouts to this new geometry. The table gives 4.00 s single-movie percentages for the independent plain video-only seeds. Here “static contexts” uses the pre-action context and the repeated current frame. “Movie readout” adds the movie forecast. Each lighting condition uses its own independently rendered legal candidates.

| Seed | Cast shadows | Score | Correct site | Expects an addition | Correct return |
|---|---|---|---:|---:|---:|
| 0 | On | Native | 60.9 | 24.2 | 92.2 |
| 0 | On | Static contexts | 62.1 | 69.1 | 75.8 |
| 0 | On | Movie readout | 71.1 | 89.1 | 83.2 |
| 0 | Off | Native | 63.3 | 28.1 | 94.1 |
| 0 | Off | Static contexts | 60.2 | 71.5 | 78.9 |
| 0 | Off | Movie readout | 69.1 | 90.2 | 88.3 |
| 1 | On | Native | 58.2 | 8.6 | 98.0 |
| 1 | On | Static contexts | 60.2 | 64.5 | 68.8 |
| 1 | On | Movie readout | 63.3 | 82.0 | 85.9 |
| 1 | Off | Native | 57.8 | 8.2 | 97.3 |
| 1 | Off | Static contexts | 60.9 | 59.0 | 69.5 |
| 1 | Off | Movie readout | 63.3 | 81.2 | 87.1 |

Balanced occupancy accuracy from the fitted movie score exceeded its static-context counterpart on both independent seeds. With shadows on, the paired gains were 13.7 points [8.8, 18.6] and 17.4 [12.5, 22.1]. With shadows off, they were 14.1 [9.8, 18.4] and 19.9 [15.6, 24.2]. Seed 0 also gained 9.0 points on site choice at each lighting setting. Seed 1's site gains were smaller and their intervals included zero. Robust information about a forthcoming addition is present in the movie distances. True route-to-ending correspondences trained the readout, and it scores supplied alternatives. The unmodified model's forecast often still favors an unchanged box. [Per-route and paired intervals for all seven checkpoints](/mnt/data/jepamath/site-shadow-s0/analysis.json) · [Summary figure](figures/shadow-transfer.png) · [Frozen weights and fit IDs](/mnt/data/jepamath/site-shadow-s0/frozen.json)

None of the seven original native predictors passed the combined early-forecast criterion at either lighting setting. Both seed-0 continuations and both renderer-ID references passed the criterion with the trained readout in both lighting settings. On renderer-ID seed 1 and the motion-group model, adding the movie to the static-context readout produced little additional balanced occupancy information. The two longer continuations share a parent. For the plain parents, the full readout met all bounds only on seed 0 without shadows. Early site choice remains the limiting condition there.

The natural next intervention is to train the model's predicted patch embeddings themselves against the correct video ending and closely matched alternatives. This can make a future prediction before it is shown the test candidates. The matched training study uses 512 new training layouts and another 128 reserved test layouts. The two 100k arms share samples and initialization. [Matched future-training protocol](2026-11-28-paired-future.md)

The seven-model lighting confirmation cost an estimated $0.0338 on one on-demand RTX 3090. The supervisor verified teardown. Both lighting conditions and every model's reported native incoming rate reconciled to the stored distances. [Cloud ledger](/mnt/data/jepamath/site-shadow-s0/status.log)
