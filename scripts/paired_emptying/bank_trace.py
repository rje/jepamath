"""Keep queries fixed while crossing source, material family, and donor layout."""

import argparse, json
from pathlib import Path
import numpy as np
from motion_grouping.analyze import describe


def rate(query, bank):
    # Each layout has independent repeated five/six query pairs and K exemplars per bank.
    dist = (
        np.square(query[:, :, :, None, None, :] - bank[:, None, None, :, :, :])
        .sum(-1)
        .mean(3)
    )
    m = (dist[..., 1] - dist[..., 0]) * np.array([1, -1])
    hit = (m > 0) + 0.5 * (m == 0)
    return np.concatenate((hit, hit.prod(-1, keepdims=True)), axis=-1).mean(1)


def run(root):
    rng = np.random.default_rng(330241)
    draw = np.concatenate(
        [rng.integers(i * 8, (i + 1) * 8, (10000, 8)) for i in range(4)], 1
    )
    stat = lambda vals: describe(vals.reshape(32, 4).mean(1), draw)
    idx = np.arange(128)
    res = {}
    for s in (0, 1):
        seed = {}
        with np.load(root / f"bank-embeddings-{s}.npz") as z:
            for source in ("model", "reference"):
                e = z[source]
                edits = e[:, :6].reshape(128, 2, 3, 32)[:, :, 1:]
                ordinary = e[:, 6:].reshape(128, 5, 2, 32)
                actual = rate(edits, ordinary[idx ^ 1])
                with np.load(root / f"source-trace-{s}.npz") as hist:
                    m = hist[f"paired_{source}_{source}"][:, :, 1:] * np.array([1, -1])
                    assert np.array_equal(
                        actual[:, 2], ((m > 0) + 0.5 * (m == 0)).prod(-1).mean(1)
                    )
                # Rows sort by camera, rank, then family. Four-layout blocks are independent.
                rows = {}
                raw = {}
                short = ordinary[
                    idx[:, None], np.stack((idx // 2 % 5, (idx // 2 + 2) % 5), axis=1)
                ]
                for name, donor in (("same", idx ^ 2), ("opposite", idx ^ 3)):
                    assert np.all(idx // 4 == donor // 4) and np.all(
                        idx // 2 != donor // 2
                    )
                    for qname, q in (("edits", edits), ("ordinary", ordinary)):
                        for bname, b in (
                            ("five_ordinary", ordinary),
                            ("two_ordinary", short),
                            ("two_edits", edits),
                        ):
                            k = f"{name}_{qname}_{bname}"
                            raw[k] = rate(q, b[donor])
                            rows[k] = {
                                lab: stat(raw[k][:, j])
                                for j, lab in enumerate(("five", "six", "joint"))
                            }
                contrasts = {}
                for k, a, b in [
                    (
                        "same_family_rescue",
                        "same_edits_five_ordinary",
                        "opposite_edits_five_ordinary",
                    ),
                    (
                        "ordinary_queries_same_family",
                        "same_ordinary_five_ordinary",
                        "same_edits_five_ordinary",
                    ),
                    (
                        "ordinary_queries_opposite_family",
                        "opposite_ordinary_five_ordinary",
                        "opposite_edits_five_ordinary",
                    ),
                    (
                        "edited_references_opposite_family",
                        "opposite_edits_two_edits",
                        "opposite_edits_two_ordinary",
                    ),
                    (
                        "edited_references_same_family",
                        "same_edits_two_edits",
                        "same_edits_two_ordinary",
                    ),
                ]:
                    contrasts[k] = stat(raw[a][:, 2] - raw[b][:, 2])
                seed[source] = dict(cells=rows, contrasts=contrasts)
                print(
                    s,
                    source,
                    {k: round(v[0], 3) for k, v in contrasts.items()},
                    flush=True,
                )
        res[s] = seed
    (root / "bank-trace.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
