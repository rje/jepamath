"""Check paired RGB motion and quantify the geometry actually visible to the detector."""

import argparse
from pathlib import Path
import json

import numpy as np

from motion_grouping.audit import audit as audit_motion


def audit(root, n):
    for arm in ("ordinary", "broader"):
        audit_motion(root / arm, n)
    panels = {}
    for f in sorted((root / "ordinary").glob("cell-*/manifest.json")):
        other = root / "broader" / f.parent.name / f.name
        ref = json.loads(f.read_text())["rows"]
        alt = json.loads(other.read_text())["rows"]
        for a, b in zip(ref, alt, strict=True):
            keys = ("seed", "objects", "focal", "large", "elongated")
            assert [a[k] for k in keys] == [b[k] for k in keys]
            k = a["focal"]
            cond = f"large_{int(a['large'])}_long_{int(a['elongated'])}"
            filename = f"{a['seed']}.npz"
            with (
                np.load(f.parent / filename) as c,
                np.load(other.parent / filename) as t,
            ):
                for x in ("empty", "box", "hopper", "ring"):
                    assert np.array_equal(c[x], t[x])
                idx = np.arange(a["objects"]) != k
                assert np.array_equal(c["reference"][idx], t["reference"][idx])
                # Only the changed focal piece can differ between the arms when any neighbor moves.
                allowed = c["reference"][k] | t["reference"][k]
                away = (
                    np.max(
                        abs(
                            c["clips"][idx].astype(np.int16)
                            - t["clips"][idx].astype(np.int16)
                        ),
                        axis=-1,
                    )
                    > 10
                )
                assert not (away & ~allowed).any()
                row = []
                for z in (c, t):
                    m = z["reference"][k]
                    hw = np.ptp(np.argwhere(m), axis=0) + 1
                    row.extend([int(m.sum()), hw.max() / hw.min()])
                panels.setdefault(cond, []).append(row)
    result = {
        key: dict(
            layouts=len(rows), mean_area_and_aspect_by_arm=np.mean(rows, 0).tolist()
        )
        for key, rows in panels.items()
    }
    assert sum(x["layouts"] for x in result.values()) == n
    (root / "paired-audit.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("n", type=int)
    audit(**vars(p.parse_args()))
