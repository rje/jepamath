"""Freeze a physically and visually qualified cross-shape panel before inference."""

from pathlib import Path
import json
import tarfile

import numpy as np
from paired_future_train import atomic_json
from parent_crosscheck import sha
from shape_transfer.controls import run, DIRECTIONS

ROOT = Path("/mnt/data/jepamath/shape-confirmation")
HERE = Path(__file__).resolve().parent


def qualify():
    d = ROOT / "confirmation"
    source = d / "scenes"
    rows = []
    for c in range(4):
        m = json.loads((source / f"cell-{c}/manifest.json").read_text())
        if len(m["rows"]) != 64:
            raise ValueError("Wrong cell count")
        for r in m["rows"]:
            seed = r["seed"]
            if (
                not 119000000 + c * 10000 <= seed < 119000000 + c * 10000 + 768
                or r["file"] != f"cell-{c}/{seed}.npz"
            ):
                raise ValueError("Wrong population")
            rows.append(r)
    controls = d / "controls.json"
    run(source, 256, controls)
    v = json.loads(controls.read_text())
    summary = v["methods"]["mean_four"]
    ok = all(
        a["feasible"]
        and a["effective"] >= 16
        and all(
            0.40 < stat[1] <= stat[2] < 0.60
            for ds in map(str, DIRECTIONS[:2])
            for k, stat in a["by_direction"][ds].items()
            if k != "rgb_components"
        )
        for a in summary.values()
    )
    report = dict(
        qualified=ok,
        layouts=256,
        displays=20480,
        controls=sha(controls),
        class_summary=summary,
        model_results=None,
    )
    atomic_json(d / "qualification.json", report)
    if not ok:
        raise SystemExit("Appearance controls failed before inference")
    out = ROOT / "inputs"
    out.mkdir(exist_ok=True)
    w = np.stack([np.load(d / f"controls-{i}-0.npy") for i in (0, 1)], axis=1).reshape(
        256, 2, 4, 4, 4
    )
    if (
        np.min(w) < 0
        or np.max(w) > 4 / 64 + 1e-9
        or not np.allclose(w.sum((-1, -2)), 0.25, rtol=0, atol=1e-8)
    ):
        raise ValueError("Wrong contrast weights")
    ids = [r["seed"] for r in rows]
    np.savez_compressed(out / "weights.npz", weights=w, seeds=ids)
    with tarfile.open(out / "scenes.tar.part", "w") as t:
        for r in rows:
            p = source / r["file"]
            if sha(p) != r["sha256"]:
                raise ValueError("Changed pair")
            t.add(p, arcname=r["file"])
    (out / "scenes.tar.part").replace(out / "scenes.tar")
    old = ROOT.parent / "visible-rearrangements"
    heads = sha(old / "weights/models.json")
    if (
        heads
        != json.loads((HERE.parent / "rearrangement/models-identity.json").read_text())[
            "manifest"
        ]
    ):
        raise ValueError("Unbound model")
    protocol = sha(ROOT / "frozen-protocol.md")
    if protocol != sha(HERE.parents[1] / "docs/2026-11-29-cross-shape-confirmation.md"):
        raise ValueError("Changed protocol")
    atomic_json(
        out / "manifest.json",
        dict(
            protocol=protocol,
            archive=sha(out / "scenes.tar"),
            weights=sha(out / "weights.npz"),
            qualification=sha(d / "qualification.json"),
            models=heads,
            parents=json.loads((old / "arrays/inputs/manifest.json").read_text())[
                "parents"
            ],
            rows=[{k: r[k] for k in ("seed", "file", "sha256")} for r in rows],
        ),
    )
    atomic_json(HERE / "identity.json", dict(manifest=sha(out / "manifest.json")))
    print(
        "Qualified 20,480 displays, all 14 appearance controls, both cross directions"
    )


if __name__ == "__main__":
    qualify()
