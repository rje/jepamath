"""Bind a stratified training sample, the retired test, and every fitted checkpoint."""
from pathlib import Path
import os
import tarfile
import numpy as np
from parent_crosscheck import sha
from paired_future_train import atomic_json
from payload_history_cache import read

root = Path("/mnt/data/jepamath/signed-fit-audit")
source = root.parent / "signed-learning"
out = root / "inputs"
out.mkdir(exist_ok=True)
spec = read(source / "weights/models.json")
fit = read(source / "payload/manifest.json")
held = read(source / "heldout/manifest.json")
assert sha(source / "payload/manifest.json") == spec["fit_manifest"] == read(Path("scripts/signed_visual/fit-identity.json"))["manifest"]
assert sha(source / "heldout/manifest.json") == read(Path("scripts/signed_visual/test-identity.json"))["manifest"]
models = {}
for i, parent in enumerate(("plain0","plain1")):
    dest = source / f"s{i}/results"
    cert = read(dest / "complete.json")
    models[parent] = {}
    for arm in ("true","swapped"):
        for step in (5000,30000,100000):
            p = dest / f"head-{arm}-{step:06}.pt"
            digest = sha(p)
            assert digest == cert["arms"][arm]["checkpoints"][str(step)]
            if step == 100000:
                assert digest == spec["fit"][parent][arm]
            name = f"{parent}-{arm}-{step}.pt"
            if not (out/name).exists():
                os.link(p, out/name)
            models[parent][name] = digest
rng = np.random.default_rng(110090)
train_rows = []
for cell in range(4):
    candidates = [r for r in fit["fit"] if r["cell"] == cell]
    assert len(candidates) == 256
    train_rows.extend(candidates[i] for i in sorted(rng.choice(256,64,replace=False)))
rows = []
with tarfile.open(out / "scenes.tar.part", "w") as tar:
    for split, folder, items, field in (("fit","scenes", train_rows,"source_sha256"),("test","test",held["rows"],"sha256")):
        for rec in items:
            p = source / folder / rec["file"]
            assert sha(p) == rec[field]
            name = f"{split}/{rec['file']}"
            tar.add(p,arcname=name)
            rows.append(dict(seed=rec["seed"],cell=rec["cell"],file=name,split=split,sha256=rec[field]))
(out / "scenes.tar.part").replace(out/"scenes.tar")
assert len(rows) == len({r["seed"] for r in rows}) == 512
atomic_json(out/"manifest.json", dict(models=models, rows=rows, archive=sha(out/"scenes.tar"), weights=sha(source/"weights/models.json")))
atomic_json(Path(__file__).with_name("identity.json"),dict(manifest=sha(out/"manifest.json")))
