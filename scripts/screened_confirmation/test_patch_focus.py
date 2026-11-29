"""Synthetic, CPU-only binding checks using temporary models and score records."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
import prepare_patch_focus as binder
from test_ordinary8192 import make_parent, write
from prepare_ordinary_scale import read, sha


def run(root):
    focus, scale, panel, mixed, refs, target = [
        root / k for k in ("focus", "scale", "panel", "mixed", "refs", "bound")
    ]
    torch.manual_seed(71)
    for i in range(2):
        make_parent(scale, refs, i)
    ordinary_final = scale / "s1/conclusion.json"
    pass_report = read(ordinary_final)

    def close_scale():
        d = json.loads(json.dumps(pass_report))
        d["conditions"]["100000/lit"]["incoming"] = [0.59, 0.55, 0.63]
        d["conditions"]["100000/lit"]["eligibility"] = d["criteria"]["eligibility"] = (
            False
        )
        write(ordinary_final, d)

    close_scale()
    for p in (
        scale / "frozen-protocol.md",
        focus / "frozen-protocol.md",
        panel / "code/docs/2026-11-28-screened-transfer.md",
        mixed / "payload/manifest.json",
        focus / "payload/weights.npz",
        panel / "reserved/scenes.tar",
        focus / "qualification.json",
    ):
        write(p, {"fixture": p.name})
    reserved = panel / "reserved/manifest.json"
    write(reserved, dict(rows=[dict(seed=i + 100) for i in range(256)]))
    write(
        panel / "qualification.json",
        dict(
            layouts=256,
            manifest_sha256=sha(reserved),
            archive_sha256=sha(panel / "reserved/scenes.tar"),
        ),
    )
    meta = dict(
        rows=[dict(seed=i) for i in range(2)],
        parents={},
        heads={},
        mixed_manifest_sha256=sha(mixed / "payload/manifest.json"),
        weights_sha256=sha(focus / "payload/weights.npz"),
        qualification_sha256=sha(focus / "qualification.json"),
    )
    bases = {}
    for i, arm in enumerate(binder.ARMS):
        base = bases[arm] = ContextResidual(32)
        p = mixed / f"payload/{arm}-head.pt"
        torch.save(dict(stamp=arm, step=100000, head=base.state_dict()), p)
        meta["parents"][arm] = {
            k: sha(refs / arm / k) for k in ("args.json", "weights_100000.pt")
        }
        meta["heads"][arm] = dict(stamp=arm, sha256=sha(p))
    manifest = focus / "payload/manifest.json"
    write(manifest, meta)
    for i, arm in enumerate(binder.ARMS):
        stamp = hashlib.sha256((sha(manifest) + arm).encode()).hexdigest()
        results = focus / f"s{i}/results"
        results.mkdir(parents=True)
        located = MotionForecast(32, bases[arm])
        torch.nn.init.normal_(located.global_motion[-1].weight, std=0.05)
        head = results / "head-located-100000.pt"
        torch.save(dict(stamp=stamp, step=100000, head=located.state_dict()), head)
        complete = results / "complete.json"
        write(complete, dict(parent=arm, steps=100000, stamp=stamp))
        values = np.broadcast_to(1.0 - np.eye(3), (256, 3, 3)).tolist()
        raw = results / "located-100000.json"
        write(
            raw,
            dict(
                stamp=stamp,
                scenes={
                    "ordinary": {
                        light: {"visible": values, "movie": values}
                        for light in binder.LIGHTS
                    }
                },
            ),
        )
        one = [1.0, 1.0, 1.0]
        summary = dict(
            visible=dict(site_by_route=[one, one]),
            movie=dict(site_by_route=[one, one], incoming=one, return_correct=one),
        )
        report = results.parent / "analysis-100000.json"
        g = dict(
            ordinary_revealed=True,
            ordinary_site=True,
            ordinary_incoming=True,
            ordinary_return=True,
            exact_incoming_vs_permuted=False,
        )
        write(
            report,
            dict(
                parent=arm,
                steps=100000,
                ordinary_visible_pass=True,
                matched_training_advantage_pass=False,
                criteria={light: g for light in binder.LIGHTS},
                by_method={
                    "located": {f"ordinary/{light}": summary for light in binder.LIGHTS}
                },
            ),
        )
        files = dict(
            head=head, scores=raw, analysis=report, complete=complete, manifest=manifest
        )
        write(
            results.parent / "located-100000-provenance.json",
            dict(
                parent=arm,
                step=100000,
                treatment="located",
                sha256={k: sha(p) for k, p in files.items()},
            ),
        )

    def bind():
        binder.bind(focus, scale, panel, mixed, refs, target)

    def rejected(reason):
        try:
            bind()
        except (ValueError, FileNotFoundError, KeyError) as error:
            assert not target.exists()
            print(reason, "rejected:", error)
        else:
            raise AssertionError(reason)

    with patch.multiple(
        binder,
        FOCUS=sha(manifest),
        FOCUS_PROTOCOL=sha(focus / "frozen-protocol.md"),
        SCALE_PROTOCOL=sha(scale / "frozen-protocol.md"),
        SCREEN_PROTOCOL=sha(panel / "code/docs/2026-11-28-screened-transfer.md"),
        SCALE={arm: sha(scale / f"payload/{arm}/manifest.json") for arm in binder.ARMS},
        RESERVED_STAMP=sha(reserved),
        ARCHIVE_STAMP=sha(panel / "reserved/scenes.tar"),
    ):
        write(ordinary_final, pass_report)
        rejected("ordinary pair qualified")
        ordinary_final.unlink()
        rejected("ordinary conclusion still pending")
        close_scale()
        history = panel.parent / "cloud/state/hidden-one-ordinary8192.json"
        write(history, dict(episodes=[dict(max_step=16)]))
        rejected("earlier panel exposure")
        history.unlink()
        result = focus / "s1/results/located-100000.json"
        cert = focus / "s1/located-100000-provenance.json"
        original = result.read_text()
        original_cert = cert.read_text()
        d = read(result)
        d["scenes"]["ordinary"]["lit"]["movie"] = np.zeros((256, 3, 3)).tolist()
        write(result, d)
        c = read(cert)
        c["sha256"]["scores"] = sha(result)
        write(cert, c)
        rejected("raw ordinary failure with claimed pass")
        result.write_text(original)
        cert.write_text(original_cert)
        bind()
        bind()
        bound = read(target / "weights.json")
        assert bound["ordinary_passes"] == {"plain0": True, "plain1": True}
        for arm in binder.ARMS:
            assert (
                sha(target / f"{arm}-located.pt")
                == bound["located_heads"][arm]["sha256"]
            )
        print(
            "Both located synthetic heads bound despite failed secondary comparisons; idempotent."
        )


if __name__ == "__main__":
    with TemporaryDirectory() as temporary:
        run(Path(temporary))
