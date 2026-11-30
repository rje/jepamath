"""Separate partition losses from downstream comparator losses on reciprocal matched edits."""

import argparse
from pathlib import Path
import json
import numpy as np
from quantity_material.analyze import outcomes
from motion_grouping.analyze import describe


def run(root):
    rng = np.random.default_rng(302761)
    draw = np.concatenate(
        [rng.integers(i * 16, (i + 1) * 16, (10000, 16)) for i in range(4)], axis=1
    )
    bench = {}
    for s in (0, 1):
        with (
            np.load(root / "count-transfer" / f"seed-{s}.npz") as z,
            np.load(
                root.parent / "proposal-confirmation/count-transfer" / f"seed-{s}.npz"
            ) as prior,
        ):
            assert all(
                np.array_equal(z[k], prior[k])
                for k in ("ids", "native", "small_addition", "small_addition_masks")
            )
            result = {}
            for mode in ("small_addition", "completion"):
                m = z[mode + "_masks"]
                n = m[:, :, 0]
                exp = np.array([5, 5, 6] * 2 + [5, 6] * 5)
                exact = (m == exp[None, :, None]).all(-1)
                q_ok = exact[:, :6].reshape(128, 2, 3)[:, :, 1:].all(-1)
                donor = np.arange(128) ^ 1
                b_ok = exact[donor, 6:].all(-1)
                bank = n[donor, 6:].reshape(128, 5, 2)
                q = n[:, :6].reshape(128, 2, 3)
                dist = ((q[:, :, :, None, None] - bank[:, None, None]) ** 2).mean(-2)
                tally = outcomes(dist[..., 1] - dist[..., 0])
                learned = outcomes(z[mode])
                stat = lambda x: describe(x.reshape(64, -1).mean(1), draw)
                metrics = {}
                for label, mask in [
                    ("all", np.ones_like(q_ok)),
                    ("verified_queries", q_ok),
                    ("verified_queries_and_all_ten_references", q_ok & b_ok[:, None]),
                    ("incomplete_queries", ~q_ok),
                ]:
                    count = int(mask.sum())
                    metrics[label] = dict(
                        pairs=count,
                        reciprocal_blocks=int(mask.reshape(64, -1).any(1).sum()),
                        learned=float(learned["both"][mask].mean()) if count else None,
                        tally=float(tally["both"][mask].mean()) if count else None,
                    )
                both_grown = learned["enlarged_five"]
                both_added = learned["added_six"]
                result[mode] = dict(
                    groups=metrics,
                    learned=stat(learned["both"]),
                    external_region_tally=stat(tally["both"]),
                    tally_minus_learned=stat(tally["both"] - learned["both"]),
                    correctly_partitioned_queries=stat(q_ok),
                    both_wrong=int(((both_grown == 0) & (both_added == 0)).sum()),
                    only_added_wrong=int(((both_grown == 1) & (both_added == 0)).sum()),
                    only_enlarged_wrong=int(
                        ((both_grown == 0) & (both_added == 1)).sum()
                    ),
                )
            bench[s] = result
    (root / "count-trace.json").write_text(json.dumps(bench, indent=2) + "\n")
    for s, v in bench.items():
        print(
            s,
            v["completion"]["external_region_tally"],
            v["completion"]["groups"]["verified_queries_and_all_ten_references"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
