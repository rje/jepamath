"""Package only observations; preserve independent layout hashes and exact role order."""

import io
import json
from pathlib import Path
import tarfile
import numpy as np

from parent_crosscheck import sha
from paired_future_train import atomic_json
from postlanding_score import read


def pack(root):
    out = root / "inputs"
    out.mkdir(exist_ok=True)
    archive = out / "observations.tar"
    panels = {}
    with tarfile.open(archive.with_suffix(".part"), "w") as tar:
        for family in (79, 98):
            source = (
                root.parent / "empty-claw-confirm" if family == 79 else root / "scenes"
            )
            if family == 79:
                manifest = source / "manifest.json"
                if (
                    sha(manifest)
                    != "851257ada56ace10e0800f1325cffd81eb8a0170886d1ad24b47592ea069d783"
                ):
                    raise ValueError("Different retired incoming panel")
                rows = read(manifest)["rows"]
            else:
                rows = [
                    r
                    for c in range(4)
                    for r in read(source / f"cell-{c}/manifest.json")["rows"]
                ]
            if len({r["seed"] for r in rows}) != 256 or len(rows) != 256:
                raise ValueError("Incomplete panel")
            records = []
            for i, r in enumerate(rows):
                seed = r["seed"]
                c = i // 64
                if (
                    seed // 1000000 != family
                    or r["cell"] != c
                    or not 0 <= seed - family * 1000000 - c * 10000 < 1280
                ):
                    raise ValueError("Inconsistent panel identity")
                path = source / r["file"]
                if sha(path) != r["sha256"]:
                    raise ValueError("Changed physical example")
                with np.load(path) as z:
                    q = z["queries"].reshape(4, 32, 128, 128, 3)
                    if family == 79:
                        q = q[[0, 2, 1, 3]]
                    ring, hopper = z["ring"], z["hopper"]
                    fill = np.median(q[:, 0][:, ring], axis=1).astype(np.uint8)
                    if not np.all(fill == fill[0]):
                        raise ValueError("Outcome-dependent hopper fill")
                    obs = q[:, 7:27].copy()
                    obs[:, :, hopper] = fill[0]
                    if not np.array_equal(
                        obs[:, -3:], np.repeat(obs[:1, -3:], 4, axis=0)
                    ):
                        raise ValueError("Static suffix discloses the answer")
                    # The 4 s slot has index 16 - 7 relative to the 1.75 s observation.
                    area = (
                        np.abs(
                            obs[:, 9].astype(np.int16) - obs[:, 0].astype(np.int16)
                        ).max(-1)
                        > 10
                    ).sum((1, 2))
                    buff = io.BytesIO()
                    np.savez_compressed(buff, observations=obs)
                    member = tarfile.TarInfo(f"{seed}.npz")
                    member.size = buff.tell()
                    buff.seek(0)
                    tar.addfile(member, buff)
                    records.append(
                        dict(
                            seed=seed,
                            cell=c,
                            raw=r["sha256"],
                            foreground_area=area.tolist(),
                        )
                    )
            panels[str(family)] = records
    archive.with_suffix(".part").replace(archive)
    atomic_json(
        out / "manifest.json",
        dict(
            panels=panels,
            archive_sha256=sha(archive),
            parents=read(root.parent / "payload-history/payload/manifest.json")[
                "parents"
            ],
            protocol_sha256=sha(root / "frozen-protocol.md"),
        ),
    )
    print(sha(out / "manifest.json"), archive.stat().st_size, flush=True)


if __name__ == "__main__":
    pack(Path("/mnt/data/jepamath/payload-representation"))
