# Research plan for learning number from video

Two independently pretrained video models improved at anticipating a visible addition when the predictor trained on 2,048 distinct layouts instead of 512. Only the first model met the threshold for advancing to a screened transfer. At 100,000 predictor updates the first model anticipated 72–75% of additions and the second anticipated 58–60%, depending on lighting. The next research question is why their use of the approach movie differs. The screened behavioral study remains deferred. [Visible replication](2026-11-28-layout-scale.md) · [Screened protocol](2026-11-28-screened-transfer.md)

## Goal

Can a vision-only JEPA learn number through experience with objects, use that knowledge to anticipate the effects of adding or removing them, and eventually ground counting signs and written arithmetic in those experiences? The developmental sequence is a hypothesis to test. The model may develop a useful sense of quantity before our tests show reliable object identity. Measure both and let their failures determine what to teach next.

The first milestone is concrete. A model watches objects go into or come out of a screened box. Before the reveal, it should expect the appropriate quantity, even when the objects change size or position. If the action changes, its preferred ending should change. Its own prediction should distinguish a numerical violation from a legal rearrangement.

Keep three training conditions identifiable throughout. Plain JEPA receives video. The motion-group model also receives groups inferred from the pixels by a hand-designed algorithm. The renderer-ID model receives privileged information about which pixels belong to each object during training. It establishes what object supervision makes possible. Simulator state supplies evaluation truth. Count labels may fit a diagnostic readout on separate scenes. The behavioral test uses the frozen model's own prediction error. [Original project intent](superpowers/specs/2026-11-19-data-generator-design.md) · [Developmental roadmap](/home/rje/.claude/projects/-home-rje-src-python-jepamath/memory/developmental-roadmap.md)

## Starting evidence

| Observation | Decision it supports |
|---|---|
| On 600 visible endings, plain v5 got 203 exact box counts at 30k steps. Two motion-group seeds got 369 and 354. The 100k motion checkpoint got 470. | Take the existing motion checkpoint into hidden prediction. Keep the matched 30k runs for attributing any difference to the training recipe. |
| On the C10 comparisons where more objects occupied less total area, two renderer-ID seeds ranked the counts correctly 91.9% and 92.8% of the time. Plain v4b reached 51.5%. The 100k motion checkpoint was absent. | Preserve C10 as a reference. On its own it cannot settle the pixel-only question. |
| An independent metadata calculation ranked all four C10 comparisons perfectly by tracking box area and dividing by the first carried object's area. Each C10 history uses a single size band. The same calculation failed every original C9 conflict pair. | Build one test in which the known explanations compete on the same scenes. Each existing test still constrains the explanation. |
| In the original C9 conflict comparison, replacing the prediction with the actual revealed ending yielded 52.1% and 50.8% across the two renderer-ID seeds. | Qualify the ending comparison with visible evidence before interpreting another behavioral failure. |

[Visible-count battery](/mnt/data/jepamath/trackb/battery/table.md) · [C10 results](/mnt/data/jepamath/trackb/c10/c10_v1.json) · [C10 size assignment](../scripts/c10_items.py) · [C9 revealed-ending control](/mnt/data/jepamath/trackb/p3/p3_v1.json)

## 1. Evaluate the missing pixel-only model

**Question.** Does the strongest visible-count checkpoint retain quantity information when the ending is still hidden?

Use the archived 100k motion-group weights. Fit the same linear count readout on C8 training scenes separately for each checkpoint, with the existing scene-grouped choice of regularization. Freeze it. Apply it unchanged to C9 and C10, reporting C9's original and size-swapped conflicts and all four C10 comparisons. Also report per-count predictions alongside pair rankings so that a model ranking two above one gets credit for exactly that achievement.

Report the existing untrained, plain v4b and renderer-ID 100k scores as references. For a comparison of training recipes, use plain v5 and motion-group v5 at 30k on identical test scenes. Report the second motion seed separately. The 100k motion and plain v4b runs differ in training scenes and masking schedule. A 100k score describes that checkpoint. It cannot isolate the effect of motion groups.

**Deliverable and decision.** One table with checkpoint, training condition, step, seed, endpoint, and scene-level uncertainty. A motion-model success makes it the leading pixel-derived candidate. A failure despite its visible-count gain puts object persistence and transfer perception on the diagnostic list. Carry the 100k motion checkpoint through the fresh behavioral test either way. A weak linear probe cannot establish what the native predictor can do. Use the existing scorers and weights for this step. [Probe fitting](../scripts/p1_count_probe.py) · [C10 scorer](../scripts/c10_score.py)

## 2. Build one fresh test that separates number from amount

Start with a small development set of roughly 24 independent base scenes. Vary object sizes **within** each history, randomize starting positions, and cross starting count with the transfer sequence. Include additions, removals, box-to-box shuffles, the same route ending at different counts, and different routes ending at the same count. Construct both agreement and disagreement cases for relative area. For example, two large objects can occupy more area than three small ones, while changing the first carried object's size can reverse the relative-area rule again.

Before scoring a checkpoint, compute these controls from saved scenes:

- A state counter must recover every intended ending. Verify both releases before the input cutoff, visible cues to transfer direction at model resolution, and a covered box until the reveal.
- Evaluate the exact shortcut found in review: starting box area, plus incoming area, minus outgoing area, divided by the area of the first carried object. Also evaluate total area, volume, initial count alone, route alone, and a last-frame pixel baseline. Freeze the rules and their orientations on development scenes. Balance their agreement and disagreement with count on the primary test. A consistently reversed cue is still informative.
- Save example inputs and competing endings for both action signs. Show one case each where count and relative area agree and disagree. Inspect the actual cropped and masked frames supplied to the model.

**Proposed decision rule.** Freeze 240 fresh, disjoint base scenes, the comparisons, minimum per-condition coverage and exclusions after the pilot and before viewing model scores. Use equal scene weights and paired 95% scene-bootstrap intervals. On the designated balanced comparison, require the upper bounds of the frozen shortcut accuracies, including their reverse where applicable, to be below 0.60. For the count readout, retain C10's lower-bound threshold of 0.60 on the predeclared route-, start- and size-conflict comparisons and require a positive paired advantage over the strongest applicable shortcut on the balanced comparison. When a control fails, revise on development scenes and reserve new seeds for confirmation. A wide interval is inconclusive. A one-training-seed success is provisional. [Existing edge definitions](2026-11-27-c10-count-vs-route-size.md)

## 3. Ask whether number changes the model's own prediction

Reuse the fresh scene families to construct two histories and two candidate endings in the **same scene**. In one example both histories begin with two objects. A transfer into the box makes the three-object ending legal. A transfer out makes the one-object ending legal. Both histories are judged against the same two endings. Across other items, vary the starting count so that an “addition means choose the larger ending” rule fails. Vary positions, identities and legal rearrangements independently of the correct answer.

Use only pre-reveal frames for prediction. Encode each candidate ending independently of its history, use the same box region for both candidates, and prespecify a single prediction-error metric. First supply a genuinely revealed legal ending as a positive control. Use an independent legal rendering with modest position or appearance variation so that matching identical pixels cannot pass the control.

**Proposed decision rule.** Require the revealed-ending control's lower 95% bound to exceed 0.75 for both additions and removals before interpreting a hidden result. Report the share of histories preferring their legal ending for each sign, the share of paired histories where **both** preferences reverse correctly, and the margin between an impossible count and a count-preserving rearrangement. For a behavioral pass, require the per-sign lower bounds to exceed 0.60 and the paired improvements over shuffled-history and prespecified shortcut baselines to exceed zero on reversal and on the violation-versus-rearrangement comparison. Keep the comparison paired by base scene. A passing diagnostic readout and a failing native prediction are two separate results. [Existing revealed-ending implementation](../scripts/p3_readout.py) · [History reversal design](2026-11-26-history-reversal-design.md)

## 4. Choose the next training experiment from the result

| Result on the qualified test | Next action |
|---|---|
| The visible positive control or a shortcut invalidates the test | Repair the item or scoring defect on the pilot. Use the existing weights for the recheck. |
| A pixel-only model passes the native behavioral test | Confirm on fresh layouts and held-out start/action combinations. Replicate with an independent training seed before advancing the developmental claim. |
| The count readout passes and native behavior fails | Compare visible placement, visible pickup and the same events at increasing occlusion delays. If immediate visible events work, change only the delay or memory demand in the next pilot. If they fail, focus first on predicting the transfer itself. |
| Only renderer supervision succeeds, and pixel-only grouping or moved identity is weak | Use existing clips to measure how many coherent object tracks actually reach the training loss. Pilot one change that samples positive token pairs along pixel-derived tracks at matched training cost. Compare with the unchanged motion-group recipe on grouping, moved identity and the hidden behavioral test. |
| Both model families fail hidden prediction despite a qualified test | Step back to one visible object and one transfer. Find the first failed ability among recognizing the object, following it while moving, retaining it behind the screen, and updating box contents. Train only at the first demonstrated failure. |

The proposed first three steps use existing checkpoints, CPU scoring and capped local rendering, with **zero cloud training spend**. For any later paid comparison, record the hypothesis, matched control, primary outcome, maximum spend and scientific stop condition before launch. Report verified checkpoint steps, saved outputs and actual spend. Keep training-seed variation separate from uncertainty over scenes.

## Beyond the first milestone

After replicated hidden updating on new scenes, introduce a visible hand that points once to each object while producing a conventional ordered sequence of signs. Test transfer to new objects and arrangements, compare with scrambled sign order, and ask whether a requested sign supports choosing or giving that many objects. Then introduce written numerals paired with signs and test the unseen numeral-to-quantity relation. Finally, test whether grounded symbols support addition and subtraction on held-out combinations. Build each stage's pilot when the preceding stage produces its predicted behavior. That keeps the central question alive all the way from watching an object disappear to understanding what a written sum means.

## November 28 research update

Changing transfer speed on fresh layouts separated elapsed time from physical phase. Both seed-0 continuations usually anticipated an addition during descent and usually missed it on horizontal approach. The original plain 100k seeds nevertheless shifted their landing-site preference when just the airborne path changed while the floor shadow was held fixed. A three-weight comparison trained on separate movies recovered early incoming-object forecasts in 81–90% of trials across both plain seeds and both lighting conditions. Adding the movie to the static-context score improved balanced occupancy by 14–20 points. The unmodified predictors still favored the unchanged box. This establishes a gap between information present in the forecasts and the ending the model selects on its own. [Timing](2026-11-28-placement-tempo.md) · [Path and shadow conflict](2026-11-28-site-choice.md) · [Independent confirmation](2026-11-28-shadow-transfer.md)

Training a small residual on matched future video endings raised native incoming accuracy to 45–48% at 100k, compared with 8–11% under ordinary regression. Supplying reference forecasts from the starting state and repeated current frame raised early incoming accuracy to 61–62% and site choice to 75–76% on a fresh test. Motion contributed substantially. The incoming lower bounds remained below 60% and the same future-retrieval task was easier on fit than held-out layouts. The subsequent 512-versus-2,048-layout experiment kept the predictor, update count and matched sampling schedule fixed. On 256 fresh layouts per pretrained seed, increasing training diversity improved early incoming accuracy by 7–12 percentage points across the two seeds and lighting conditions. Both lighting conditions passed the absolute advancement rule for seed 0. Both missed for seed 1. [Matched future training](2026-11-28-paired-future.md) · [Reference-context results](2026-11-28-context-future.md) · [Data-size study](2026-11-28-layout-scale.md)

On the same 512 held-out layouts the stronger model led by 13–19 points in every panel and lighting condition. Giving it the approach movie instead of the repeated final frame improved incoming forecasts by 42–47 points. For the weaker model that gain was 5–12 points. Next, compare the movie-induced change in the incoming-versus-unchanged distance margin before and after the trained predictor correction, on development layouts. This identifies which training stage to change before a fresh two-seed replication. [Both models on the same movies](2026-11-28-layout-scale.md#both-models-on-the-same-movies)
