"""Bind primary intact mixed-adapter checkpoints after both ordinary confirmation gates pass."""

import hashlib, json, shutil
from pathlib import Path

import sys

r = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


target = r / "qualified-weights"
run = r.parent / "mixed-motion"
snapshot = r / "reserved/manifest.json"
qual = json.loads((r / "qualification.json").read_text())
assert sha(snapshot) == qual["manifest_sha256"] and qual["layouts"] == 256
src = run / "payload/manifest.json"
m = json.loads(src.read_text())
out = dict(
    parents=m["parents"],
    heads={},
    mixed_heads={},
    ordinary_passes={},
    reserved_manifest=sha(snapshot),
)
paths = []
for i in (0, 1):
    arm = f"plain{i}"
    results = run / f"s{i}"
    a = results / "analysis-100000.json"
    summary = json.loads(a.read_text())
    assert (
        summary["parent"] == arm
        and summary["steps"] == 100000
        and summary["ordinary_visible_pass"] is True
    )
    for l in ("lit", "unshadowed"):
        assert all(
            summary["criteria"][l][c] is True
            for c in (
                "ordinary_revealed",
                "ordinary_site",
                "ordinary_incoming",
                "ordinary_return",
            )
        )
    out["ordinary_passes"][arm] = True
    base = run / f"payload/{arm}-head.pt"
    base_meta = m["heads"][arm]
    assert sha(base) == base_meta["sha256"]
    trained = results / "results/head-intact-100000.pt"
    stamp = hashlib.sha256((sha(src) + arm).encode()).hexdigest()
    complete = json.loads((results / "results/complete.json").read_text())
    assert complete == dict(steps=100000, parent=arm, stamp=stamp)
    out["heads"][arm] = dict(sha256=sha(base), training_manifest=base_meta["stamp"])
    out["mixed_heads"][arm] = dict(
        sha256=sha(trained), training_manifest=stamp, ordinary_evidence=sha(a)
    )
    paths.extend(((base, f"{arm}-head.pt"), (trained, f"{arm}-intact.pt")))
target.mkdir(exist_ok=True)
for src, dst in paths:
    shutil.copyfile(src, target / dst)
(target / "weights.json").write_text(json.dumps(out, indent=2))
print("Both ordinary gates passed and all frozen model and input identities verified.")
