"""Bind physically qualified train/test layouts and omit alternatives from the fit data."""

import argparse
import hashlib
import io
import os
import tarfile
from pathlib import Path
from collections import Counter
import numpy as np
from paired_future_train import atomic_json
from parent_crosscheck import sha
from payload_history_cache import read
from signed_visual.forecast import canonical
from signed_visual.train import draws
from signed_visual.rules import verify_rows

ROOT = Path("/mnt/data/jepamath/signed-learning")


def prepare(stage):
    fit = stage == "fit"
    count = 256 if fit else 64
    family = 97 if fit else 99
    source = ROOT / ("scenes" if fit else "test")
    out = ROOT / ("payload" if fit else "heldout")
    out.mkdir(exist_ok=True)
    archive = out / ("fit.tar" if fit else "test.tar")
    rows = []
    exclusions = Counter()
    with tarfile.open(archive.with_suffix(".part"), "w") as tar:
        for c in range(4):
            m = read(source / f"cell-{c}/manifest.json")
            exclusions.update(m["exclusions"])
            if len(m["rows"]) != count:
                raise ValueError("Incomplete cell")
            for r in m["rows"]:
                seed = r["seed"]
                p = source / r["file"]
                start = 1 + c // 2
                if (
                    r["cell"] != c
                    or r["starting_count"] != start
                    or r["final_counts"] != [start + 1, start, start - 1, start]
                    or seed // 1000000 != family
                    or sha(p) != r["sha256"]
                ):
                    raise ValueError("Unexpected inventory")
                with np.load(p) as z:
                    q, _ = canonical(z["queries"], z["hopper"], z["ring"])
                    if (
                        (q[:, 24:27] != q[:1, 24:27]).any()
                        or (q[:, :4] != q[:1, :4]).any()
                        or min(r["loaded_pixels_at_4s"]) < 6
                    ):
                        raise ValueError("Aligned scene controls failed")
                    if fit:
                        buff = io.BytesIO()
                        np.savez_compressed(
                            buff,
                            **{k: z[k] for k in ("queries", "hopper", "ring", "box")},
                        )
                        cropped = buff.getvalue()
                        meta = tarfile.TarInfo(r["file"])
                        meta.size = len(cropped)
                        tar.addfile(meta, io.BytesIO(cropped))
                        rows.append(
                            dict(
                                seed=seed,
                                cell=c,
                                file=r["file"],
                                source_sha256=r["sha256"],
                                sha256=hashlib.sha256(cropped).hexdigest(),
                            )
                        )
                    else:
                        if z["alternatives"].shape != (12, 4, 128, 128, 3):
                            raise ValueError("Unexpected candidates")
                        tar.add(p, arcname=r["file"])
                        rows.append(r)
    archive.with_suffix(".part").replace(archive)
    if len({r["seed"] for r in rows}) != 4 * count:
        raise ValueError("Duplicate fit/test layouts")
    sources = ROOT.parent / "payload-history/payload"
    s = read(sources / "manifest.json")
    protocol = sha(ROOT / "frozen-protocol.md")
    if (
        sha(
            Path(__file__).resolve().parents[2]
            / "docs/2026-11-29-signed-visual-learning.md"
        )
        != protocol
    ):
        raise ValueError("Protocol mismatch")
    if fit:
        d = dict(
            fit=rows,
            fit_archive=sha(archive),
            protocol=protocol,
            exclusions=exclusions,
            draws=[hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in draws()],
            **{k: s[k] for k in ("parents", "anchors", "rest")},
        )
        for parent in ("plain0", "plain1"):
            for k, role in (("anchors", "anchor"), ("rest", "rest")):
                p = sources / f"{parent}-{role}.pt"
                if sha(p) != s[k][parent]["sha256"]:
                    raise ValueError("Wrong starting heads")
                dest = out / p.name
                if not dest.exists():
                    os.link(p, dest)
    else:
        verify_rows(rows)
        d = dict(
            rows=rows, archive=sha(archive), protocol=protocol, exclusions=exclusions
        )
    atomic_json(out / "manifest.json", d)
    pin = dict(manifest=sha(out / "manifest.json"))
    atomic_json(Path(__file__).with_name(stage + "-identity.json"), pin)
    print(stage, len(rows), pin, exclusions, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fit", "test"))
    prepare(p.parse_args().stage)
