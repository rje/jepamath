"""Release the 78M forecasts after recomputing both 77M primary repair gates."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from parent_crosscheck import sha
from spatial_motion_results import summarize, bootstrap_weights

FROZEN = {
    "panel": "21866b4bcd2372b1a7100ec9a8d9f0575206d2d3caa6d3bcce34b5a0d507ea08",
    "archive": "c23df4b1a6037bfca553a69d1c6dbf59e4b77907034dfc36a085b8ff389d48e7",
    "qualification": "8410ee3063e4aaaf8c21f51d121c8356a9362a574962b54dfab8d56f0c0407a2",
    "routes": "5c02d1b8ec427189987494365fd49de255e3b632fe58b654d330317038cdd0ee",
    "screen_protocol": "b8d7f5e46da48b516895444d36f2d434275288e9895a137527002c7416d6c45f",
    "ordinary": "1083c173636d4f0b16d207e1564788993a9b6fc22d99db630b9561f7ebb262ce",
    "ordinary_protocol": "74d98a4ec96049f15c05f54d1ceb62ff4e6afd7033458ac5c75abf6ef94fa22a",
}


def read(path):
    return json.loads(path.read_text())


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Changed frozen input: {path}")


def bind(panel, study):
    mp = study / "payload/manifest.json"
    for path, key in (
        (panel / "reserved/manifest.json", "panel"),
        (panel / "reserved/scenes.tar", "archive"),
        (panel / "qualification.json", "qualification"),
        (panel / "motion-route-qa.json", "routes"),
        (panel / "frozen-protocol.md", "screen_protocol"),
        (mp, "ordinary"),
        (study / "frozen-protocol.md", "ordinary_protocol"),
    ):
        checked(path, FROZEN[key])
    manifest = read(mp)
    src = {}
    rel = {k: manifest[k] for k in ("anchors", "located", "varied", "parents")}
    rel.update(
        pinned=FROZEN,
        gate={},
        aligned={},
        expected_routes=read(panel / "motion-route-qa.json")["counts_located_by_route"],
    )
    B = bootstrap_weights()
    for i, arm in enumerate(("plain0", "plain1")):
        root = study / f"s{i}"
        result = root / "results"
        scores = root / "analysis-100000.json"
        cert = root / "aligned-100000-provenance.json"
        saved = read(cert)
        paths = dict(
            manifest=mp,
            head=result / "head-aligned-100000.pt",
            scores=result / "aligned-100000.json",
            analysis=scores,
            complete=result / "complete.json",
        )
        if saved != dict(
            parent=arm,
            step=100000,
            treatment="aligned",
            sha256={k: sha(p) for k, p in paths.items()},
            frozen={
                k: sha(result / f"{k}.json") for k in ("located", "varied", "routed")
            },
            route_counts_sha256=sha(result / "moving-counts.json"),
        ):
            raise ValueError("77M certificate changed")
        report = summarize(study, arm, 100000, B)
        if report != read(scores) or report["repair_pass"] is not True:
            raise ValueError(
                f"{arm} failed the full 77M primary repair gate or raw scores disagree"
            )
        rel["gate"][arm] = dict(
            repair=True,
            absolute=report["ordinary_visible_pass"],
            retention=report["retention"],
            incoming=report["incoming_repair"],
            certificate=sha(cert),
        )
        rel["aligned"][arm] = dict(
            sha256=saved["sha256"]["head"], stamp=report["stamp"]
        )
        src[f"{arm}-aligned.pt"] = paths["head"]
        for k in ("anchor", "located", "varied"):
            name = f"{arm}-{k}.pt"
            p = study / "payload" / name
            checked(p, rel["anchors" if k == "anchor" else k][arm]["sha256"])
            src[name] = p
    dest = panel / "qualified"
    if dest.exists():
        if read(dest / "weights.json") != rel or any(
            sha(dest / name) != sha(p) for name, p in src.items()
        ):
            raise ValueError("Inconsistent former release")
    else:
        with TemporaryDirectory(dir=panel) as tmp:
            staged = Path(tmp) / "weights"
            staged.mkdir()
            for n, p in src.items():
                shutil.copyfile(p, staged / n)
            (staged / "weights.json").write_text(json.dumps(rel, indent=1))
            staged.rename(dest)
    print("Both 77M repair gates verified from raw 100k outcomes.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", type=Path)
    p.add_argument("study", type=Path)
    a = p.parse_args()
    bind(a.panel, a.study)
