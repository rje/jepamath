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
