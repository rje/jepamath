"""Bind completed 8,192-layout heads to the untouched screened panel after visible replication."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import torch

from context_future_train import ContextResidual


RESERVED_STAMP = "34fb1b40a85e13fec8db6bced1cd505d2de1abf33197f18cfb35b6a0ba9d399c"
ARCHIVE_STAMP = "da665f00efee8626e4d03e4e4c5e15629e660adfe66f496d58c3b2f77afce3f2"


def sha(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def read(path):
    if not path.is_file():
        raise ValueError(f"Required confirmation file is missing: {path}")
    return json.loads(path.read_text())


def check_eligibility(report, arm, stamp):
    if report["parent"] != arm or report["stamp"] != stamp:
        raise ValueError("Parent or 8,192-layout training manifest mismatch")
    if report["criteria"]["eligibility"] is not True:
        raise ValueError(f"{arm} missed its ordinary absolute endpoints")
    for light in ("lit", "unshadowed"):
        control = report["conditions"][f"100000/{light}"]
        if any(
            len(control[k]) != 2 for k in ("revealed_site_by_route", "site_by_route")
        ):
            raise ValueError("Expected both site choices")
        lower_revealed = min(v[1] for v in control["revealed_site_by_route"])
        lower_early = min(v[1] for v in control["site_by_route"])
        if (
            control["eligibility"] is not True
            or not lower_revealed > 0.75
            or not lower_early > 0.60
            or not control["incoming"][1] > 0.60
            or not control["correct_return"][1] > 0.60
        ):
            raise ValueError(f"{arm} missed an ordinary absolute endpoint with {light}")


def bind(study, panel, refs, target):
    reserved = panel / "reserved/manifest.json"
    qual = read(panel / "qualification.json")
    reserved_stamp = sha(reserved)
    reserved_ids = {row["seed"] for row in read(reserved)["rows"]}
    if (
        len(reserved_ids) != 256
        or qual["layouts"] != 256
        or reserved_stamp != RESERVED_STAMP
        or qual["archive_sha256"] != ARCHIVE_STAMP
        or reserved_stamp != qual["manifest_sha256"]
        or sha(panel / "reserved/scenes.tar") != qual["archive_sha256"]
    ):
        raise ValueError("Unqualified screened panel")
    result = dict(
        architecture="ContextResidual",
        training_layouts=8192,
        step=100000,
        reserved_manifest=reserved_stamp,
        parents={},
        heads={},
        ordinary_passes={},
    )
    sources = {}
    for i, arm in enumerate(("plain0", "plain1")):
        arm_root = study / f"s{i}"
        evidence = arm_root / "conclusion.json"
        report = read(evidence)
        manifest = study / "payload" / arm / "manifest.json"
        m = read(manifest)
        stamp = sha(manifest)
        check_eligibility(report, arm, stamp)
        train_ids = [row["seed"] for row in m["rows"] if row["split"] == "fit"]
        test_ids = [row["seed"] for row in m["rows"] if row["split"] == "test"]
        ids = set(train_ids + test_ids)
        if (
            m["parent"] != arm
            or (len(train_ids), len(test_ids), len(ids), len(m["rows"]))
            != (8192, 256, 8448, 8448)
            or reserved_ids.intersection(ids)
        ):
            raise ValueError("Incorrect or overlapping train and confirmation panels")
        complete = read(arm_root / "results/complete.json")
        if complete != dict(stamp=stamp, parent=arm, steps=100000):
            raise ValueError("Incomplete 100k run")
        root = refs / arm
        parent = m[arm]
        if set(parent) != {"args.json", "weights_100000.pt"}:
            raise ValueError("Missing frozen parent or architecture")
        if any(sha(root / fname) != digest for fname, digest in parent.items()):
            raise ValueError("Parent checkpoint or architecture changed")
        head = arm_root / "results/head-expanded-100000.pt"
        head_hash = sha(head)
        baseline_hash = sha(study / f"payload/{arm}-100000.pt")
        for light in ("lit", "unshadowed"):
            c = report["conditions"][f"100000/{light}"]
            if (
                c["expanded_head_sha256"] != head_hash
                or c["original_head_sha256"] != baseline_hash
            ):
                raise ValueError("Gate evidence does not match the two scored heads")
        if m["heads"][arm]["100000"] != baseline_hash:
            raise ValueError("Wrong archival 2,048-layout comparator")
        trained = torch.load(head, map_location="cpu", weights_only=True)
        if trained["step"] != 100000 or trained["stamp"] != stamp:
            raise ValueError("Wrong 8,192-layout adapter identity")
        model = ContextResidual(read(root / "args.json")["dim"])
        model.load_state_dict(trained["head"], strict=True)
        if any(not torch.isfinite(v).all() for v in model.parameters()):
            raise ValueError("Nonfinite adapter")
        result["parents"][arm] = parent
        result["heads"][arm] = dict(
            sha256=head_hash, training_manifest=stamp, ordinary_evidence=sha(evidence)
        )
        result["ordinary_passes"][arm] = True
        sources[arm] = head
    if target.exists():
        if read(target / "weights.json") != result or any(
            sha(target / f"{arm}-head.pt") != result["heads"][arm]["sha256"]
            for arm in sources
        ):
            raise ValueError("An existing frozen binding has a different identity")
        return
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "binding"
        stage.mkdir()
        for arm, p in sources.items():
            shutil.copyfile(p, stage / f"{arm}-head.pt")
        (stage / "weights.json").write_text(json.dumps(result, indent=2))
        stage.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "panel", "references", "target"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    bind(a.study, a.panel, a.references, a.target)
    print(
        f"Qualified 8,192-layout ContextResidual heads and matched both ordinary confirmation reports: {a.target}"
    )
