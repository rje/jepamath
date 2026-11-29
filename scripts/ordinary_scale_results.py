"""Validate completion and summarize distinct absolute and diversity gates."""

import argparse
import json
from pathlib import Path
import torch
from ordinary_scale_train import digest, validate
from paired_future_train import MILESTONES, atomic_json
from paired_future_results import evaluate


def report(data, results, parent, out):
    root = data / parent
    mp = root / "manifest.json"
    m = json.loads(mp.read_text())
    validate(m["rows"])
    stamp = digest(mp)
    c = json.loads((results / "complete.json").read_text())
    if c != {"stamp": stamp, "parent": parent, "steps": 100000}:
        raise ValueError("incomplete trained arm")
    end = {}
    for step in MILESTONES:
        cp = results / f"head-expanded-{step:06}.pt"
        trained = torch.load(cp, map_location="cpu")
        if trained["step"] != step or trained["stamp"] != stamp:
            raise ValueError("bad trained head identity")
        old = data / f"{parent}-{step}.pt"
        if digest(old) != m["heads"][parent][str(step)]:
            raise ValueError("bad baseline identity")
        res = evaluate(root, results, step, ("small", "expanded"))
        atomic_json(out / f"analysis-{step}.json", res)
        for light in ("lit", "unshadowed"):
            v = res["by_model"]["expanded"][light]
            diff = res["contrasts"]["expanded_minus_small"][light]
            end[f"{step}/{light}"] = dict(
                expanded_head_sha256=digest(cp),
                original_head_sha256=digest(old),
                eligibility=bool(v["passes"]),
                incoming_gain=bool(diff["incoming"][1] > 0),
                site_noninferior=bool(diff["site"][1] > -0.05),
                revealed_site_by_route=v["visible"]["site_by_route"],
                site_by_route=v["movie"]["site_by_route"],
                incoming=v["movie"]["incoming"],
                correct_return=v["movie"]["return_correct"],
                balanced=v["movie"]["balanced_presence"],
                paired_contrasts=diff,
            )
    criteria = {}
    for k in ("eligibility", "incoming_gain", "site_noninferior"):
        criteria[k] = all(end[f"100000/{l}"][k] for l in ("lit", "unshadowed"))
    atomic_json(
        out / "conclusion.json",
        dict(parent=parent, stamp=stamp, criteria=criteria, conditions=end),
    )
    return criteria


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "results", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("parent", choices=("plain0", "plain1"))
    a = p.parse_args()
    print(report(a.data, a.results, a.parent, a.out), flush=True)
