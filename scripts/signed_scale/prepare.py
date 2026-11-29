"""Build the expanded signed training table and independently fingerprint the fresh test panel."""

import argparse
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import os
import tarfile
import numpy as np
import torch
from paired_future_train import atomic_json
from parent_crosscheck import sha
from signed_visual.forecast import canonical
from signed_visual.train import draws

ROOT = Path("/mnt/data/jepamath/signed-scale")
SOURCE = ROOT.parent / "signed-learning"
HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def prepare(fit):
    protocol = sha(ROOT / "frozen-protocol.md")
    if protocol != sha(HERE.parents[1] / "docs/2026-11-29-signed-layout-scale.md"):
        raise ValueError("Protocol changed")
    src = ROOT / ("additional" if fit else "heldout")
    out = ROOT / ("payload" if fit else "test")
    out.mkdir(exist_ok=True)
    quota = 768 if fit else 64
    rows = []
    exclusions = Counter()
    for c in range(4):
        m = read(src / f"cell-{c}/manifest.json")
        if len(m["rows"]) != quota:
            raise ValueError("Incomplete physical cell")
        exclusions.update(m["exclusions"])
        for j, r in enumerate(m["rows"]):
            first = (111000000 + c * 100000) if fit else (112000000 + c * 10000)
            n = 1 + c // 2
            if (
                not first <= r["seed"] < first + quota * 20
                or r["cell"] != c
                or r["starting_count"] != n
                or r["final_counts"] != [n + 1, n, n - 1, n]
                or min(r["loaded_pixels_at_4s"]) < 6
                or r["max_undisturbed_stock_shift_m"] > 1e-5
            ):
                raise ValueError("Incorrect signed scene")
            rows.append((j // 256, c, j, r))
    rows.sort(key=lambda x: x[:3])
    archive = out / ("fit.tar" if fit else "test.tar")
    old = read(SOURCE / "payload/manifest.json")
    old_pin = sha(SOURCE / "payload/manifest.json")
    if old_pin != read(HERE.parent / "signed_visual/fit-identity.json")["manifest"]:
        raise ValueError("Original fit data changed")
    final = []
    with tarfile.open(archive.with_suffix(".part"), "w") as tar:
        if fit:
            old_archive = SOURCE / "payload/fit.tar"
            if sha(old_archive) != old["fit_archive"]:
                raise ValueError("Original training archive changed")
            with tarfile.open(old_archive) as previous:
                for r in old["fit"]:
                    meta = previous.getmember(r["file"])
                    buff = previous.extractfile(meta).read()
                    if hashlib.sha256(buff).hexdigest() != r["sha256"]:
                        raise ValueError("Changed original movie")
                    tar.addfile(meta, io.BytesIO(buff))
                    final.append(r)
        for _, c, _, r in rows:
            p = src / r["file"]
            if sha(p) != r["sha256"] or r["file"] != f"cell-{c}/{r['seed']}.npz":
                raise ValueError("Movie changed")
            with np.load(p) as z:
                q, fill = canonical(z["queries"], z["hopper"], z["ring"])
                if (
                    (q[:, :4] != q[:1, :4]).any()
                    or (q[:, 24:27] != q[:1, 24:27]).any()
                    or z["alternatives"].shape != (12, 4, 128, 128, 3)
                ):
                    raise ValueError("Context/ending checks failed")
                if fit:
                    buf = io.BytesIO()
                    np.savez_compressed(
                        buf, **{k: z[k] for k in ("queries", "hopper", "ring", "box")}
                    )
                    data = buf.getvalue()
                    meta = tarfile.TarInfo(r["file"])
                    meta.size = len(data)
                    tar.addfile(meta, io.BytesIO(data))
                    final.append(
                        dict(
                            seed=r["seed"],
                            cell=c,
                            file=r["file"],
                            source_sha256=r["sha256"],
                            sha256=hashlib.sha256(data).hexdigest(),
                        )
                    )
                else:
                    tar.add(p, arcname=r["file"])
                    final.append(r)
    archive.with_suffix(".part").replace(archive)
    size = 4096 if fit else 256
    if len(final) != size or len({x["seed"] for x in final}) != size:
        raise ValueError("Unexpected population")
    cert = dict(protocol=protocol, exclusions=exclusions)
    if fit:
        indices, flips = draws(4096)
        old_indices, old_flips = draws()
        if not torch.equal(indices % 1024, old_indices) or not torch.equal(
            flips, old_flips
        ):
            raise ValueError("Original sample path changed")
        for block in range(4):
            if [
                r["cell"] for r in final[1024 * block : 1024 * (block + 1)]
            ] != np.repeat(np.arange(4), 256).tolist():
                raise ValueError("Nested layout ordering changed")
        cert.update(
            fit=final,
            fit_archive=sha(archive),
            original_fit=old_pin,
            draws=[
                hashlib.sha256(a.numpy().tobytes()).hexdigest()
                for a in (indices, flips)
            ],
            **{k: old[k] for k in ("parents", "anchors", "rest")},
        )
        for parent in ("plain0", "plain1"):
            for suffix, kind in (("anchor", "anchors"), ("rest", "rest")):
                p = SOURCE / "payload" / f"{parent}-{suffix}.pt"
                if sha(p) != old[kind][parent]["sha256"]:
                    raise ValueError("Wrong frozen head")
                if not (out / p.name).exists():
                    os.link(p, out / p.name)
    else:
        cert.update(rows=final, archive=sha(archive))
    atomic_json(out / "manifest.json", cert)
    atomic_json(
        HERE / ("fit-identity.json" if fit else "test-identity.json"),
        dict(manifest=sha(out / "manifest.json")),
    )
    print(size, "independent layouts verified", dict(exclusions), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("fit", "test"))
    prepare(p.parse_args().split == "fit")
