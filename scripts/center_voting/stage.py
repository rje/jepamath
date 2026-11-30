"""Bundle registered fitting inputs, archived detectors and newly audited test layouts."""

import argparse, hashlib, io, json, tarfile
from pathlib import Path


def stage(root, lock_file, extra_checkpoints=()):
    def add(t, k, b):
        entry = tarfile.TarInfo(k)
        entry.size = len(b)
        t.addfile(entry, io.BytesIO(b))

    sha = lambda b: hashlib.sha256(b).hexdigest()
    lesson = root.parent / "geometry-lesson"
    lock = json.loads(
        (Path(__file__).parents[1] / "geometry_lesson/lock.json").read_text()
    )["heads"].copy()
    for k in ("dominant", "dispersed"):
        v = json.loads((root / k / "audit.json").read_text())
        assert (
            v["layouts"] == 128
            and v["maximum_component_aspect_matched"]
            and v["exact_rgb_extreme_areas"]
        )
    assert all(
        v["layouts"] == 128
        for v in json.loads((root / "audit.json").read_text()).values()
    )
    (root / "bundle").mkdir(exist_ok=True)
    with tarfile.open(root / "bundle/scenes.tar", "w") as out:
        with tarfile.open(lesson / "bundle/scenes.tar") as src:
            for entry in src:
                k, fn = entry.name.split("/", 1)
                if k not in ("base", "broader", "dev"):
                    continue
                blob = src.extractfile(entry).read()
                add(out, entry.name, blob)
                if fn == "manifest.json":
                    lock[k] = sha(blob)
        for seed in range(2):
            file = lesson / "results" / f"plain{seed}-broader-detector.pt"
            blob = file.read_bytes()
            add(out, file.name, blob)
            lock[file.name] = sha(blob)
        for file in extra_checkpoints:
            assert file.name not in lock
            blob = file.read_bytes()
            add(out, file.name, blob)
            lock[file.name] = sha(blob)
        for k in ("dominant", "dispersed", "box", "cylinder"):
            pairs = []
            for f in sorted((root / k).glob("cell-*/manifest.json")):
                for row in json.loads(f.read_text())["rows"]:
                    p = f.parent / f"{row['seed']}.npz"
                    blob = p.read_bytes()
                    add(out, k + "/" + p.name, blob)
                    pairs.append([p.name, sha(blob)])
            assert len(pairs) == 128
            blob = json.dumps(pairs).encode()
            add(out, k + "/manifest.json", blob)
            lock[k] = sha(blob)
    lock_file.write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--lock-file", type=Path, default=Path(__file__).with_name("lock.json")
    )
    p.add_argument(
        "--extra-checkpoint",
        dest="extra_checkpoints",
        type=Path,
        action="append",
        default=[],
    )
    stage(**vars(p.parse_args()))
