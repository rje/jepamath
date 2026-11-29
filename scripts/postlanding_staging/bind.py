"""Publish one immutable set of 73M-trained model identities for both 80M stages."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import torch
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
from parent_crosscheck import sha
from postlanding_rules import PARENTS, verify_checkpoint, verify_rows
from postlanding_score import read

REGISTERED = {
    "docs/2026-11-29-postlanding-80m.md": "db4a5538e47c088bd7da1903f316ffaf1438a7b3ccb0b6e2e0358eb2c2a6eb92",
    "scripts/postlanding_rules.py": "128723734dc1cc9224a754e6b00bf3d0d339582bd221169ca3e403e5115199df",
}


def verify(p, digest):
    if sha(p) != digest:
        raise ValueError(f"Identity mismatch: {p.name}")


def bind(root, study, refs):
    inputs = study / "payload"
    mp = inputs / "manifest.json"
    m = read(mp)
    stamp = sha(mp)
    pin = read(Path(__file__).with_name("frozen-inputs.json"))
    if read(root / "frozen-inputs.json") != pin:
        raise ValueError("Frozen fit/panel identity changed")
    verify(root / "qualification.json", pin["qualification"])
    for name, digest in REGISTERED.items():
        verify(root / "code" / name, digest)
    if (
        m["study"] != "73M-fit-only-for-80M"
        or m["outcome_protocol"]["files"] != REGISTERED
        or not m["outcome_protocol"]["commit"].startswith("a7c0a86")
        or m["outcome_protocol"]["time_utc"] != "2026-11-29 03:02:05"
    ):
        raise ValueError("Training did not bind the independent outcome registration")
    if pin["training_manifest"] != stamp:
        raise ValueError("Different 73M training manifest")
    fit_ids = {r["seed"] for r in m["fit"]}
    if (
        len(m["fit"]) != 1024
        or len(fit_ids) != 1024
        or any(i // 1_000_000 != 73 for i in fit_ids)
    ):
        raise ValueError("Incorrect training inventory")
    verify(study / "frozen-protocol.md", m["protocol_sha256"])
    verify(
        root.parent / "screen-experience/fit-qualification.json",
        m["fit_qualification_sha256"],
    )
    spec = {k: m[k] for k in ("parents", "anchors", "located", "varied")}
    spec.update(
        study=m["study"],
        registration="a7c0a86",
        training_manifest=stamp,
        training_protocol=m["protocol_sha256"],
        qualified_pair=pin["paired_manifest"],
        panel_manifests={},
        intact={},
        permuted={},
        certificates={},
    )
    ids = None
    for stage in ("open", "opaque"):
        fp = root / stage / "manifest.json"
        verify(fp, pin[stage + "_manifest"])
        mt = read(fp)
        current = verify_rows(mt["rows"])
        if (
            mt["stage"] != stage
            or mt["paired_manifest"] != pin["paired_manifest"]
            or set(current) & fit_ids
        ):
            raise ValueError("Stage/fit data mismatch")
        if ids is not None and current != ids:
            raise ValueError("Different layouts across paired views")
        ids = current
        spec["panel_manifests"][stage] = sha(fp)
        verify(root / stage / "scenes.tar", mt["archive_sha256"])
    paths = {}
    for i, arm in enumerate(PARENTS):
        results = study / f"s{i}/results"
        cp = results / "certificate.json"
        cert = read(cp)
        digest = hashlib.sha256((stamp + arm).encode()).hexdigest()
        if read(results / "complete.json") != dict(
            stamp=digest, steps=100000, parent=arm, certificate_sha256=sha(cp)
        ):
            raise ValueError("Invalid 73M completion")
        expected = dict(
            study=m["study"],
            parent=arm,
            step=100000,
            stamp=digest,
            manifest_sha256=stamp,
            parent_files=m["parents"][arm],
            frozen_models={k: m[k][arm] for k in ("anchors", "located", "varied")},
        )
        expected.update(
            {
                k: m[k]
                for k in (
                    "fit_archive_sha256",
                    "fit_weights_sha256",
                    "fit_qualification_sha256",
                    "protocol_sha256",
                    "outcome_protocol",
                    "draws",
                )
            }
        )
        if any(cert[k] != v for k, v in expected.items()):
            raise ValueError(
                "Changed source training certificate, assignments or starting heads"
            )
        spec["certificates"][arm] = sha(cp)
        for name, d in m["parents"][arm].items():
            verify(refs / arm / name, d)
        dim = read(refs / arm / "args.json")["dim"]
        anchor = ContextResidual(dim)
        for kind, stem in (
            ("anchors", "anchor"),
            ("located", "located"),
            ("varied", "varied"),
            ("intact", "intact"),
            ("permuted", "permuted"),
        ):
            learned = kind in ("intact", "permuted")
            if learned:
                source = results / f"head-{kind}-100000.pt"
                record = dict(
                    sha256=cert["methods"][kind]["heads"]["100000"], stamp=digest
                )
                spec[kind][arm] = record
            else:
                source = inputs / f"{arm}-{stem}.pt"
                record = m[kind][arm]
            verify(source, record["sha256"])
            saved = torch.load(source, map_location="cpu", weights_only=True)
            if learned:
                verify_checkpoint(saved, arm, kind, digest)
            if saved["step"] != 100000 or saved["stamp"] != record["stamp"]:
                raise ValueError("Invalid source checkpoint")
            module = anchor if kind == "anchors" else MotionForecast(dim, anchor)
            module.load_state_dict(saved["head"], strict=True)
            if any(not w.isfinite().all() for w in module.parameters()):
                raise ValueError("Non-finite source weights")
            paths[f"{arm}-{stem}.pt"] = source
    dest = root / "weights"
    if dest.exists():
        if read(dest / "weights.json") != spec or any(
            sha(dest / k) != sha(v) for k, v in paths.items()
        ):
            raise ValueError("Existing weights differ from qualified checksums")
    else:
        with TemporaryDirectory(dir=root) as d:
            tmp = Path(d) / "binding"
            tmp.mkdir()
            for k, p in paths.items():
                shutil.copyfile(p, tmp / k)
            (tmp / "weights.json").write_text(json.dumps(spec, indent=2))
            tmp.rename(dest)
    print(
        "Bound 10 frozen, source-certified model heads, two exact parent backbones and both independent 80M view identities."
    )


if __name__ == "__main__":
    bind(*(Path(k).resolve() for k in sys.argv[1:]))
