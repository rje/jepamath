"""Stage retained intermediate 73M heads with their exact fit certificates."""

import json, shutil
from pathlib import Path
import torch
from parent_crosscheck import sha
from paired_future_train import atomic_json

r = Path("/mnt/data/jepamath/late-learning-curve")
old = r.parent / "late-experience"
panel = r.parent / "postlanding-80m"
out = r / "weights"


def read(p):
    return json.loads(p.read_text())


spec = read(panel / "weights/weights.json")
m = dict(
    registered_weights_sha256=sha(panel / "weights/weights.json"),
    source_fit_sha256=sha(old / "payload/manifest.json"),
    parents={},
)
for i in (0, 1):
    arm = f"plain{i}"
    d = old / f"s{i}/results"
    cert = read(d / "certificate.json")
    verified = read(d.parent / "verified.json")
    assert (
        sha(d / "certificate.json") == verified["certificate_sha256"]
        and cert["manifest_sha256"] == m["source_fit_sha256"]
    )
    h = {}
    for method in ("intact", "permuted"):
        for step in (5000, 30000, 100000):
            f = d / f"head-{method}-{step:06d}.pt"
            digest = sha(f)
            assert cert["methods"][method]["heads"][str(step)] == digest
            ck = torch.load(f, weights_only=True, map_location="cpu")
            assert (ck["parent"], ck["treatment"], ck["step"], ck["stamp"]) == (
                arm,
                method,
                step,
                cert["stamp"],
            )
            if step == 100000:
                assert spec[method][arm]["sha256"] == digest
            else:
                shutil.copyfile(f, out / f"{arm}-{method}-{step}.pt")
            h[f"{method}-{step}"] = digest
    m["parents"][arm] = dict(
        heads=h, stamp=cert["stamp"], certificate_sha256=sha(d / "certificate.json")
    )
atomic_json(out / "manifest.json", m)
print(sha(out / "manifest.json"))
