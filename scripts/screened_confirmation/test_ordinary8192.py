"""CPU test of the two-parent gate and the ContextResidual scoring interface."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from context_future_train import ContextResidual, pack
from hidden_one_score import score_windows
from prepare_ordinary_scale import bind, sha


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_parent(study, refs, index):
    arm = f"plain{index}"
    root = refs / arm
    write(root / "args.json", {"dim": 32})
    (root / "weights_100000.pt").write_bytes(arm.encode())
    payload = study / "payload"
    payload.mkdir(exist_ok=True, parents=True)
    old = payload / f"{arm}-100000.pt"
    old.write_bytes(b"Old adapter")
    manifest = payload / arm / "manifest.json"
    rows = [{"seed": i, "split": "fit" if i < 8192 else "test"} for i in range(8448)]
    write(
        manifest,
        {
            "rows": rows,
            "parent": arm,
            arm: {f.name: sha(f) for f in root.iterdir()},
            "heads": {arm: {"100000": sha(old)}},
        },
    )
    stamp = sha(manifest)
    results = study / f"s{index}/results"
    write(results / "complete.json", {"parent": arm, "stamp": stamp, "steps": 100000})
    head = ContextResidual(32)
    torch.nn.init.normal_(head.correction[-1].weight, std=0.1)
    file = results / "head-expanded-100000.pt"
    torch.save({"step": 100000, "stamp": stamp, "head": head.state_dict()}, file)
    site, early = [0.86, 0.80, 0.92], [0.72, 0.65, 0.80]
    condition = dict(
        eligibility=True,
        incoming_gain=False,
        site_noninferior=False,
        expanded_head_sha256=sha(file),
        original_head_sha256=sha(old),
        revealed_site_by_route=[site, site],
        site_by_route=[early, early],
        incoming=early,
        correct_return=early,
    )
    report = dict(
        parent=arm,
        stamp=stamp,
        criteria=dict(eligibility=True, incoming_gain=False, site_noninferior=False),
        conditions={f"100000/{l}": condition for l in ("lit", "unshadowed")},
    )
    report_path = results.parent / "conclusion.json"
    write(report_path, report)
    return report_path


def run(panel):
    torch.manual_seed(15)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        study, refs, target = root / "study", root / "refs", root / "bound"
        make_parent(study, refs, 0)
        p = make_parent(study, refs, 1)
        source = p.read_text()
        for failure in (
            "one_failed",
            "early_milestone",
            "boundary",
            "substituted_head",
        ):
            report = json.loads(source)
            conditions = report["conditions"]
            if failure == "one_failed":
                report["criteria"]["eligibility"] = False
            elif failure == "early_milestone":
                conditions["30000/lit"] = conditions.pop("100000/lit")
            elif failure == "boundary":
                conditions["100000/unshadowed"]["incoming"][1] = 0.60
            else:
                control = conditions["100000/lit"]
                control["expanded_head_sha256"] = control["original_head_sha256"]
            write(p, report)
            try:
                bind(study, panel, refs, target)
            except (ValueError, KeyError):
                assert not target.exists()
            else:
                raise AssertionError(failure)
        p.write_text(source)
        bind(study, panel, refs, target)
        bind(study, panel, refs, target)
        result = json.loads((target / "weights.json").read_text())
        assert result["ordinary_passes"] == {"plain0": True, "plain1": True}
        assert result["training_layouts"] == 8192
        for arm in ("plain0", "plain1"):
            f = target / f"{arm}-head.pt"
            assert sha(f) == result["heads"][arm]["sha256"]
            head = ContextResidual(32)
            head.load_state_dict(torch.load(f, weights_only=True)["head"])
            keys = [
                "visible",
                "pre",
                "early",
                "still_early",
                "late",
                "still_late",
                "carry_then_covered",
            ]
            reps = {k: torch.randn(3, 7, 32) for k in keys}
            with torch.inference_mode():
                actual = score_windows(keys, reps, head, None, {}, lambda x: x)
                for k, ref in zip(
                    keys[1:],
                    [
                        "pre",
                        "still_early",
                        "still_early",
                        "still_late",
                        "still_late",
                        "still_late",
                    ],
                    strict=True,
                ):
                    assert torch.equal(
                        actual[k], head(pack(reps[k], reps[ref], reps["pre"], True))
                    )
    print(
        "Four invalid bindings rejected. Two synthetic eligible parents with both relative criteria false bound successfully. Rebinding preserved identity. All six random-tensor windows reproduced the original-state scoring path for each parent."
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
