"""Package open and opaque arrays into independently addressable archives."""

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
from history_confirmation.common import verify_rows
from paired_future_train import atomic_json
from parent_crosscheck import sha


def split(root):
    paired_manifest = root / "reserved/manifest.json"
    layouts = json.loads(paired_manifest.read_text())["rows"]
    verify_rows(layouts, 83)
    qa = json.loads((root / "qualification.json").read_text())
    if qa["manifest_sha256"] != sha(paired_manifest) or qa["archive_sha256"] != sha(
        root / "reserved/scenes.tar"
    ):
        raise ValueError("Unqualified matched archive")
    fit = root.parent / "screen-experience/fit"
    training_ids = set()
    for c in range(4):
        rows = json.loads((fit / f"cell-{c}/manifest.json").read_text())["rows"]
        training_ids.update(row["seed"] for row in rows)
    if len(training_ids) != 1024 or any(row["seed"] in training_ids for row in layouts):
        raise ValueError("Expected 1,024 unique 73M training layouts disjoint from 83M")
    for stage, prefix in (("open", "open_"), ("opaque", "hidden_")):
        folder = root / stage
        folder.mkdir(exist_ok=True)
        tmp = folder / "scenes.tar.tmp"
        result = []
        with tarfile.open(tmp, "w") as tar:
            for item in layouts:
                path = root / "scenes" / item["file"]
                if sha(path) != item["sha256"]:
                    raise ValueError("Source scene changed")
                with np.load(path) as src:
                    fields = {
                        prefix + k: src[prefix + k]
                        for k in (
                            "queries",
                            "box",
                            "hopper",
                            "ring",
                            "alternatives",
                            "union",
                        )
                    }
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **fields)
                buffer.seek(0)
                import hashlib

                h = hashlib.sha256(buffer.getbuffer()).hexdigest()
                name = f"scenes/{item['seed']}.npz"
                tar_record = tarfile.TarInfo(name)
                tar_record.size = buffer.getbuffer().nbytes
                tar.addfile(tar_record, buffer)
                result.append(
                    dict(
                        seed=item["seed"],
                        start=item["start"],
                        hopper=item["hopper"],
                        file=name,
                        sha256=h,
                        paired_source=item["sha256"],
                    )
                )
        tarpath = folder / "scenes.tar"
        tmp.replace(tarpath)
        atomic_json(
            folder / "manifest.json",
            dict(
                stage=stage,
                rows=result,
                paired_manifest=sha(paired_manifest),
                archive_sha256=sha(tarpath),
            ),
        )
        with tarfile.open(tarpath) as tar:
            for row in result:
                member = tar.extractfile(row["file"])
                raw = member.read()
                if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError("Archive round-trip")
                with np.load(io.BytesIO(raw)) as z:
                    assert set(z.files) == {
                        prefix + k
                        for k in (
                            "queries",
                            "box",
                            "hopper",
                            "ring",
                            "alternatives",
                            "union",
                        )
                    }
        print(
            stage, len(result), sha(folder / "manifest.json"), sha(tarpath), flush=True
        )


if __name__ == "__main__":
    split(Path(sys.argv[1]).resolve())
