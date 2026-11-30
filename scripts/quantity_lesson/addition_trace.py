"""Hold the answer banks fixed while an otherwise identical query gains one visible object."""

import argparse
import json
from pathlib import Path

import numpy as np
from motion_grouping.analyze import describe


def run(root):
    rng = np.random.default_rng(230021)
    draw = np.concatenate(
        [rng.integers(32 * c, 32 * (c + 1), (10000, 32)) for c in range(4)], 1
    )
    result = {}
    for name, offsets in (("primary", (0, 1, 2)), ("six", (2, 3))):
        result[name] = {}
        for seed in (0, 1):
            with np.load(root / "scores" / f"{name}-{seed}.npz") as z:
                models = {}
                for arm in (
                    "narrow_detected",
                    "varied_detected",
                    "varied_reference",
                    "tally",
                    "oracle",
                ):
                    classes = {}
                    for source in offsets[:-1]:
                        for role in (0, 1):
                            bank = source + role
                            # Growing a query by one should flip the bank choice from low to high.
                            before = z[f"{arm}_{source}_{bank}"][..., role]
                            after = z[f"{arm}_{source+1}_{bank}"][..., role]
                            # Reserve ties as their own category when either choice is tied.
                            events = dict(
                                correct_switch=(before > 0) & (after < 0),
                                reversed=(before < 0) & (after > 0),
                                stayed_low=(before > 0) & (after > 0),
                                stayed_high=(before < 0) & (after < 0),
                                tied=(before == 0) | (after == 0),
                            )
                            assert np.all(
                                sum(e.astype(int) for e in events.values()) == 1
                            )
                            group = {
                                k: describe(v.mean((1, 2)), draw)
                                for k, v in events.items()
                            }
                            group["toward_larger"] = describe(
                                (after < before).mean((1, 2)), draw
                            )
                            if arm == "oracle":
                                assert group["correct_switch"][0] == 1
                            classes[f"{3+bank}_to_{4+bank}_query_role{role}"] = group
                    models[arm] = classes
                result[name][seed] = models
    (root / "addition-trace.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
