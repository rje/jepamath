"""Verify the independent scene sources and seal motion-only training inputs."""

import argparse, io, json, tarfile
from pathlib import Path
import numpy as np
from geometry_lesson.stage import add, digest
from inventory_static.model import read
from motion_grouping.footprints import motion_target


def run(root, prior):
    summary = read(root / "thin-confirm/summary.json")
    assert all(v["qualified"] for v in summary["seeds"].values())
    old = read(Path("scripts/gap_lesson/lock.json"))
    lock = {"layer": "early"}
    bundle = root / "bundle"
    bundle.mkdir(exist_ok=True)
    totals = {}
    with tarfile.open(bundle / "scenes.tar", "w") as dst, tarfile.open(prior) as src:
        for name in ("base", "broader", "wide"):
            manifest = src.extractfile(name + "/manifest.json").read()
            assert digest(manifest) == old[name]
            entries = json.loads(manifest)
            assert len(entries) == 256
            for fn, h in entries:
                path = name + "/" + fn
                b = src.extractfile(path).read()
                assert digest(b) == h
                add(dst, path, b)
            add(dst, name + "/manifest.json", manifest)
            lock[name] = old[name]
        for s in (0, 1):
            n = f"plain{s}-patch.pt"
            b = src.extractfile(n).read()
            assert digest(b) == old[n]
            lock[n] = old[n]
            add(dst, n, b)
        for name in ("ordinary", "small", "six"):
            entries = []
            count = 0
            lo = 1.0
            min_core = 10000
            is_test = name == "six"
            for cell in range(4):
                folder = f"cell-{cell}"
                input_dir = root / "heldout-six" if is_test else root / "fit"
                rows = read(input_dir / folder / "manifest.json")["rows"]
                if is_test:
                    assert (
                        len(rows) == 32
                        and all(r["count"] == 6 for r in rows)
                        and sum(r["near"] for r in rows) == 16
                    )
                else:
                    assert len(rows) == 64 and all(
                        sum(r["count"] == n and r["near"] == k for r in rows) == 8
                        for n in range(2, 6)
                        for k in (True, False)
                    )
                for row in rows:
                    fn = f"{row['seed']}.npz"
                    if is_test:
                        b = (input_dir / folder / fn).read_bytes()
                    else:
                        idx = int(name == "small")
                        for v in row["motion"][idx]["measures"]:
                            min_core = min(min_core, v["min_core"])
                        with np.load(input_dir / name / folder / fn) as z:
                            clips = z["clips"]
                            assert len(clips) == row["count"]
                            count += len(clips)
                            for j, (clip, ref) in enumerate(
                                zip(clips, z["reference"], strict=True)
                            ):
                                mask = motion_target(clip)
                                iou = float((mask & ref).sum() / (mask | ref).sum())
                                lo = min(lo, iou)
                                assert (
                                    iou >= 0.95
                                    and not (
                                        mask
                                        & z["reference"][
                                            np.arange(len(clips)) != j
                                        ].any(0)
                                    ).any()
                                )
                            buf = io.BytesIO()
                            np.savez_compressed(
                                buf,
                                **{
                                    k: z[k]
                                    for k in ("clips", "empty", "box", "ring", "hopper")
                                },
                            )
                            b = buf.getvalue()
                    add(dst, name + "/" + fn, b)
                    entries.append([fn, digest(b)])
            assert len({fn for fn, h in entries}) == len(entries)
            if not is_test:
                assert count == 896 and min_core >= 8
                totals[name] = dict(
                    layouts=len(entries), clips=count, min_core=min_core, min_iou=lo
                )
            b = json.dumps(entries).encode()
            add(dst, name + "/manifest.json", b)
            lock[name] = digest(b)
    (root / "fit-audit.json").write_text(json.dumps(totals, indent=2) + "\n")
    Path(__file__).with_name("thin-lock.json").write_text(
        json.dumps(lock, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    run(**vars(p.parse_args()))
