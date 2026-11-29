# Screened confirmation for the 8,192-layout forecasts

The 8,192-layout study can qualify for the same screened single-transfer test reserved for the earlier studies. The 256 layouts were previously rendered in the 52-million range under shadow-free lighting, with 64 per starting-count × hopper-side cell. The screened and open versions share physical trajectories, candidate images, initial states and ending inventories. The final three masked frames in each screened history are identical across routes. The complete manifest and archive are pinned by SHA-256 in the binding script. [Physical qualification](/mnt/data/jepamath/hidden-one/qualification.json) · [Screened protocol](2026-11-28-screened-transfer.md)

## Eligibility

Use the expanded 100,000-step checkpoint from each independently pretrained parent. Under **each** ordinary lighting condition, both revealed-ending site choices must have lower 95% bounds above 75%. The two movie site choices, incoming choice and correct return must each have lower bounds above 60%. The 2,048-layout comparators establish the identities of the baseline comparisons. The incoming-gain and site-noninferiority comparisons measure the effect of training-set size and play no role in screened eligibility.

For each parent the binding script reads its training manifest, the checkpoint, the completion record and the final report. It verifies the two parent files, the scored expanded head and archived comparator hashes under both lights, agreement on parent, milestone and manifest stamp, full 8,192/256 train/test inventory disjoint from the reserved layouts, and exact ContextResidual parameter compatibility. Only after verifying both parents can it publish a weights directory. The subsequent scorer verifies the scene manifest, both eligibility entries, the frozen parent and head identities, and each scene's checksum.

## Frozen scoring

The trained correction receives each query's JEPA forecast patches, their normalized values, the normalized difference from that movie's own repeated-cutoff reference and the normalized difference from that movie's pre-action reference. The encoder and candidate comparison follow the original local-head scorer. Parent inference uses the original precision and the adapter uses its training precision. Each candidate's mean absolute patch error is averaged across four independently jittered endings. The open, screened, pre-action, still and carry-only controls and layout bootstrap match the original protocol.

For each parent the screened test requires revealed-ending site lower bounds above 75% on both choices, complete concealed-movie incoming and correct-return lower bounds above 60% at 6.50 s, and a paired balanced occupancy gain over the repeated-frame control with a lower bound of at least 10 percentage points. The static control must tie at 50% on site and balanced occupancy. Both parents must pass before opening a numerical-violation study. This panel tests a single retained transfer.

## Status and commands

A CPU fixture bound both synthetic parents when their relative training-size comparisons failed and their absolute gates passed. It rejected a failed seed, an earlier milestone, an incoming lower bound equal to 60% and substitution of the archived head for the expanded head. All six synthetic query windows matched direct application of the original ContextResidual, and the existing mixed interface passed its six-window regression check. At preparation, the actual seed-0 and seed-1 conclusions were absent. The live binding command rejected the missing report before writing any heads. The checks used zero cloud compute and produced no scores on the reserved panel. [CPU checks](/mnt/data/jepamath/hidden-one/ordinary8192-interface-test.log) · [Live closed-gate check](/mnt/data/jepamath/hidden-one/ordinary8192-closed-gate.log)

Once both ordinary reports are available and the lead confirms eligibility, use the dedicated helper from any directory. The local-only check is:

```bash
bash /mnt/data/jepamath/hidden-one/ordinary8192.sh bind
```

To push the scored revision, upload the verified scene and head directories to their B2 prefixes, and compare current on-demand and interruptible prices on recently successful machines, run:

```bash
bash /mnt/data/jepamath/hidden-one/ordinary8192.sh stage
```

The comparison includes requested disk, expected runtime and two-way transfer and writes `/mnt/data/jepamath/hidden-one/quote-ordinary8192.json`. Select the quoted mode and host after reviewing costs. For example, with the selected numeric machine ID in `machine_id`:

```bash
bash /mnt/data/jepamath/hidden-one/ordinary8192.sh run --mode on-demand --machines "$machine_id"
```

Use `--mode bid` for a selected interruptible offer. The supervisor caps this conditional job at $0.35 and 30 minutes. It uses the shared qualified scene prefix, dedicated `data/hidden-one-ordinary8192-weights-v1` heads and the two existing parent prefixes. It pulls results into `/mnt/data/jepamath/hidden-one/ordinary8192-results`, with one final `screened.json` containing both parents.
