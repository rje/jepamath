"""Contrast archived payload learning milestones and matched history interventions."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from paired_future_train import atomic_json
from parent_crosscheck import sha
from history_confirmation.run import load, validate
from history_confirmation.score import score_item
from history_confirmation.empty_results import measures
from jepatrain.placement_eval import intervals
from payload_history import HistoryCorrection, history_grids
from site_choice_score import wins
from postlanding_score import read
from postlanding_rules import verify_block, identity


class MatchedDonor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, grid, tokens):
        if grid.shape != (1, 4, 8, 16, 16):
            raise ValueError("Expected matched loaded A/B, empty A/B histories")
        return self.model(grid[:, [2, 3, 0, 1]], tokens)


def run(data, out, primary=None):
    extra = data / "extra"
    weights = data / "models"
    panel = data / "diagnostic"
    refs = data / "reference"
    spec = read(weights / "models.json")
    m = read(extra / "manifest.json")
    msha = sha(extra / "manifest.json")
    if (
        msha != read(Path(__file__).with_name("identity.json"))["manifest"]
        or sha(weights / "models.json") != m["registered"]
        or sha(panel / "manifest.json") != m["panel"]
    ):
        raise ValueError("Unbound inputs")
    if m["protocol"] != sha(
        Path(__file__).resolve().parents[2]
        / "docs/2026-11-29-payload-checkpoint-audit.md"
    ):
        raise ValueError("Different research question")
    if primary and sha(primary / "complete.json") != m["primary"]:
        raise ValueError("Wrong primary score reference")
    meta, ids = validate(spec, panel / "manifest.json", "payload")
    reports = {}
    out.mkdir(exist_ok=True, parents=True)
    for i in (0, 1):
        parent = f"plain{i}"
        proof = identity([msha, parent])
        if primary is None:
            args = load(parent, spec, weights, refs)
            nets = args[-1]
            extra_heads = {"donor": MatchedDonor(nets["intact"])}
            for a, k in (("true", "intact"), ("swapped", "permuted")):
                for step in (5000, 30000):
                    name = f"{parent}-{a}-{step}.pt"
                    p = extra / name
                    if sha(p) != m["extra"][name]:
                        raise ValueError("Changed milestone")
                    ck = torch.load(p, map_location="cpu", weights_only=True)
                    if (ck["stamp"], ck["parent"], ck["arm"], ck["step"]) != (
                        spec[a][parent]["stamp"],
                        parent,
                        a,
                        step,
                    ):
                        raise ValueError("Wrong milestone")
                    h = HistoryCorrection(read(refs / parent / "args.json")["dim"])
                    h.load_state_dict(ck["head"])
                    extra_heads[f"{k}-{step}"] = h.cuda().eval()
        rows = []
        registered = []
        max_diff = 0.0
        for begin in range(0, 256, 16):
            f = out / f"{parent}-{begin:03}.json"
            if primary is None and not f.exists():
                part = []
                for rec in meta["rows"][begin : begin + 16]:
                    src = panel / rec["file"]
                    if sha(src) != rec["sha256"]:
                        raise ValueError("Changed scene")
                    with np.load(src) as z:
                        raw = score_item(
                            z,
                            "payload",
                            *args,
                            history_grids,
                            extra_corrections=extra_heads,
                        )
                    methods = ("starting", "intact", "permuted", *extra_heads)
                    part.append(
                        dict(
                            seed=rec["seed"],
                            **{
                                k: {w: raw[k][w] for w in ("late", "still_late")}
                                for k in methods
                            },
                        )
                    )
                atomic_json(
                    f, dict(stage="payload", parent=parent, proof=proof, rows=part)
                )
            block = read(f)
            verify_block(block, proof, parent, "payload", ids[begin : begin + 16])
            rows.extend(block["rows"])
            if primary is None:
                print("scenes_done", i * 256 + len(rows), flush=True)
            else:
                orig = read(primary / f.name)["rows"]
                registered.extend(orig)
        names = [k for k in rows[0] if k != "seed"]
        stats = {}
        late = {}
        for name in names:
            late[name] = measures([r[name]["late"] for r in rows])
            static = measures([r[name]["still_late"] for r in rows])
            if not np.all(static["balanced"] == 0.5):
                raise ValueError("Inconsistent still histories")
            stats[name] = {k: intervals(v) for k, v in late[name].items()}
            if primary and name in ("starting", "intact", "permuted"):
                if [r["seed"] for r in registered] != ids:
                    raise ValueError("Wrong original layout order")
                for win in ("late", "still_late"):
                    first = np.array([r[name][win] for r in registered])
                    second = np.array([r[name][win] for r in rows])

                    def decisions(d):
                        nominated = np.stack((d[:, :, 0, 1], d[:, :, 1, 2]), axis=-1)
                        margin = d[:, :, :, 0] - nominated
                        return wins(margin), wins(margin[:, 0] - margin[:, 1])

                    if any(
                        not np.array_equal(a, b)
                        for a, b in zip(
                            decisions(first), decisions(second), strict=True
                        )
                    ):
                        raise ValueError(
                            "Original path-level decisions differ", name, win
                        )
                    max_diff = max(max_diff, float(np.max(np.abs(first - second))))
        comparisons = {}
        for a, b in (
            ("intact-30000", "intact-5000"),
            ("intact", "intact-30000"),
            ("permuted-30000", "permuted-5000"),
            ("permuted", "permuted-30000"),
            ("intact-5000", "permuted-5000"),
            ("intact-30000", "permuted-30000"),
            ("intact", "permuted"),
            ("intact", "donor"),
        ):
            comparisons[f"{a}_minus_{b}"] = {
                k: intervals(late[a][k] - late[b][k]) for k in late[a]
            }
        report = dict(methods=stats, paired=comparisons)
        dest = out / f"{parent}-summary.json"
        if primary is None:
            atomic_json(dest, report)
        elif report != read(dest):
            raise ValueError("Wrong aggregate report")
        reports[parent] = dict(report=sha(dest))
        if primary:
            print(
                parent,
                "primary outcomes reproduced; maximum absolute distance difference",
                max_diff,
                flush=True,
            )
    d = dict(reports=reports, manifest=msha, layouts=256)
    if primary is None:
        atomic_json(out / "complete.json", d)
    elif d != read(out / "complete.json"):
        raise ValueError("Incomplete replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--primary", type=Path)
    a = p.parse_args()
    run(a.data, a.out, a.primary)
