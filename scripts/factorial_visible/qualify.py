"""Bind the independent camera/shortcut checks and conditional trial weights before evaluating encoders."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np
from jepatrain.placement_eval import intervals
from paired_future_train import atomic_json
from parent_crosscheck import sha
from visible_factorial_controls import analyze
from visible_factorial_balance import compute


def qualify(root, *, first=103000000, registration=None, identity=None):
    registration = registration or root
    identity = identity or Path(__file__).with_name("input-identity.json")
    scenes = root / "scenes"
    m = [json.loads((scenes / f"cell-{c}/manifest.json").read_text()) for c in range(4)]
    rows = [r for j in m for r in j["rows"]]
    if len(rows) != 256 or len({r["seed"] for r in rows}) != 256:
        raise ValueError("Wrong panel inventory")
    for i, r in enumerate(rows):
        c = i // 64
        s = r["seed"]
        if (
            not first + c * 10000 <= s < first + c * 10000 + 768
            or r["file"] != f"cell-{c}/{s}.npz"
        ):
            raise ValueError("Wrong seed block")
    controls = analyze(scenes, 256, workers=8)
    atomic_json(root / "unweighted-controls.json", controls)
    out = root / "inputs"
    out.mkdir(exist_ok=True)
    balanced = compute(controls, (1,))
    weights = np.asarray(balanced.pop("weights"))
    ids = np.asarray([r["seed"] for r in rows])
    if weights.shape != (256, 1, 2, 4, 4, 4):
        raise ValueError("Incorrect trial count")
    # All query settings contribute equally; the model never sees comparison weights.
    w = weights[:, 0]
    if (
        not np.allclose(w.sum((-2, -1)), 0.25, rtol=0, atol=1e-8)
        or w.max() > 0.062500001
    ):
        raise ValueError("Incorrect trial weighting")
    np.savez_compressed(out / "weights.npz", weights=w, seeds=ids)
    obs = controls["records"]
    n = np.asarray([r["count"] for r in obs]).reshape(256, 60)
    c = np.asarray([r["rgb_components"] for r in obs]).reshape(256, 60)
    visible = {str(k): intervals(((n == c) & (n == k)).sum(1) / 20) for k in (3, 4)}
    # Pure component-count distances go through the same candidate comparisons as the encoders.
    from visible_factorial_balance import independent_trials

    estimates = np.stack([independent_trials(a)[1] for a in c.reshape(256, 3, 4, 5)])
    read = (estimates * w).sum((-3, -2, -1))
    pos = {str(k + 3): intervals(read[:, k]) for k in (0, 1)}
    criteria = dict(
        camera=all(row[1] > 0.99 for row in visible.values()),
        reader=all(row[1] > 0.99 for row in pos.values()),
        controls=all(
            0.4 < v[1] <= v[2] < 0.6
            for d in balanced["by_class"].values()
            for v in d.values()
        ),
    )
    status = dict(
        criteria=criteria,
        passed=all(criteria.values()),
        visible=visible,
        component_choices=pos,
        matched_controls=balanced,
        layout_exclusions=dict(sum((Counter(j["exclusions"]) for j in m), Counter())),
        layouts=256,
        total_displays=15360,
        model_counts=[3, 4],
        included_displays=10240,
        source_commit=(registration / "generator-commit").read_text().strip(),
        weights=sha(out / "weights.npz"),
        model_results=None,
    )
    atomic_json(root / "qualification.json", status)
    if not status["passed"]:
        raise SystemExit("Physical/shortcut gate failed before model scoring")
    archive = out / "scenes.tar"
    with tarfile.open(archive.with_suffix(".part"), "w") as tar:
        for r in rows:
            tar.add(scenes / r["file"], arcname=r["file"])
    archive.with_suffix(".part").replace(archive)
    protocol = sha(registration / "frozen-protocol.md")
    m = dict(
        rows=[{k: r[k] for k in ("file", "seed", "sha256")} for r in rows],
        qualification=sha(root / "qualification.json"),
        protocol=protocol,
        weights=sha(out / "weights.npz"),
        archive=sha(archive),
        parents=json.loads(
            (root.parents[1] / "payload-history/payload/manifest.json").read_text()
        )["parents"],
    )
    atomic_json(out / "manifest.json", m)
    atomic_json(
        identity,
        dict(manifest=sha(out / "manifest.json"), qualified=True),
    )
    print(
        status["criteria"],
        status["visible"],
        status["component_choices"],
        status["matched_controls"]["mean_effective_comparisons_per_layout"],
        flush=True,
    )


if __name__ == "__main__":
    qualify(Path("/mnt/data/jepamath/visible-factorial/confirmation"))
