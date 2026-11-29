"""Package approved RGB motion clips and independent evaluation scenes with content hashes."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def add(tar, key, blob):
    entry = tarfile.TarInfo(key)
    entry.size = len(blob)
    tar.addfile(entry, io.BytesIO(blob))


def stage(root):
    paired = json.loads((root / "fit/paired-audit.json").read_text())
    assert sum(v["layouts"] for v in paired.values()) == 256
    for k in ("dominant", "dispersed"):
        a = json.loads((root / k / "audit.json").read_text())
        assert (
            a["layouts"] == 128
            and a["exact_rgb_extreme_areas"]
            and a["maximum_component_aspect_matched"]
        )
    assert all(
        v["layouts"] == 128
        for v in json.loads((root / "audit.json").read_text()).values()
    )
    folder = root / "bundle"
    folder.mkdir(exist_ok=True)
    lock = {
        "heads": json.loads(
            (Path(__file__).parents[1] / "instance_discovery/lock.json").read_text()
        )["heads"]
    }
    with tarfile.open(folder / "scenes.tar", "w") as dst:
        with tarfile.open(root.parent / "discovery/bundle/scenes.tar") as orig:
            for entry in orig:
                src, file = entry.name.split("/", 1)
                if src not in ("fit", "dev"):
                    continue
                key = "base" if src == "fit" else src
                blob = orig.extractfile(entry).read()
                add(dst, key + "/" + file, blob)
                if file == "manifest.json":
                    lock[key] = digest(blob)
        for key in ("ordinary", "broader", "box", "cylinder", "dominant", "dispersed"):
            training = key in ("ordinary", "broader")
            source = root / "fit" / key if training else root / key
            rows = []
            for f in sorted(source.glob("cell-*/manifest.json")):
                for rec in json.loads(f.read_text())["rows"]:
                    name = f"{rec['seed']}.npz"
                    file = f.parent / name
                    if training:
                        with np.load(file) as z:
                            buf = io.BytesIO()
                            # Empty is used only by the existing encoder helper for the tray ring color.
                            # Fill it from the observed image to prevent any empty-reference leakage.
                            np.savez_compressed(
                                buf,
                                clips=z["clips"],
                                box=z["box"],
                                ring=z["ring"],
                                hopper=z["hopper"],
                                empty=z["clips"][0, 0],
                            )
                            blob = buf.getvalue()
                    else:
                        blob = file.read_bytes()
                    add(dst, f"{key}/{name}", blob)
                    rows.append([name, digest(blob)])
            assert len(rows) == (256 if training else 128)
            blob = json.dumps(rows).encode()
            add(dst, key + "/manifest.json", blob)
            lock[key] = digest(blob)
    Path(__file__).with_name("lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(folder / "scenes.tar", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    stage(**vars(p.parse_args()))
