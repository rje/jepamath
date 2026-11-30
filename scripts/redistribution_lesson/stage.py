"""Lock the four profile endpoints and the common frozen perceptual front end."""

import argparse, json, tarfile
from pathlib import Path
from geometry_lesson.stage import add, digest
from inventory_static.model import read


def stage(root, weights, lesson="redistribution_lesson"):
    alignment = lesson == "origin_alignment"
    a = read(root / "fit" / ("schedule-audit.json" if alignment else "audit.json"))
    assert a["cue_pass"] and a["layouts"] == 256 and a["min_core"] >= 8
    stocks = {"2": 256, "3": 768, "4": 768, "5": 256}
    assert a["stock_counts"] == {
        n: k * (2 if alignment else 1) for n, k in stocks.items()
    }
    out = root / "bundle"
    out.mkdir(exist_ok=True)
    lock = {}
    with tarfile.open(out / "scenes.tar", "w") as tar:

        def store(n, b):
            add(tar, n, b)
            lock[n] = digest(b)

        prior = read(Path("scripts/quantity_lesson/lock.json"))
        for seed in (0, 1):
            for kind in ("patch", "wide"):
                n = f"plain{seed}-{kind}.pt"
                store(n, (weights / n).read_bytes())
                assert lock[n] == prior[n]
        rows = []
        for m in sorted((root / "fit").glob("cell-*/manifest.json")):
            for row in read(m)["rows"]:
                n = f"{row['seed']}.npz"
                store(n, (m.parent / n).read_bytes())
                rows.append(n)
        assert len(set(rows)) == len(rows) == 256
        store("rows.json", json.dumps(rows).encode())
    (Path(__file__).resolve().parent.parent / lesson / "lock.json").write_text(
        json.dumps(lock, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "weights"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--lesson",
        choices=("redistribution_lesson", "shared_origin", "origin_alignment"),
        default="redistribution_lesson",
    )
    stage(**vars(p.parse_args()))
