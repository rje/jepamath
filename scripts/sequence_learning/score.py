"""Forecast final box patches across uninterrupted blocks, then compare physical endings."""

import numpy as np
import torch
from jepatrain.placement_eval import intervals
from payload_history import masked_images
from sequence_learning.forecast import canonical, observations, reference, view
from sequence_learning.rules import WINDOWS, summarize
from signed_visual.forecast import endings
from two_trip_choices import choices


@torch.inference_mode()
def score_layout(z, models, heads):
    device = next(models[0].parameters()).device
    full, fill = canonical(z["queries"], z["hopper"], z["ring"])
    q = full[:, :51]
    tok = np.flatnonzero(z["box"])
    ref = reference(q, tok, models)
    base, ids, still = [ref[k][None].to(device) for k in ("base", "tokens", "still")]
    predicted = {arm: {} for arm in heads}
    for name in WINDOWS[1:]:
        if name == "still":
            grids = still[:, None, None].expand(-1, 4, 3, -1, -1)
        else:
            grids = observations(view(q, name), models[0])[None].to(device)
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("high")
            for arm, head in heads.items():
                predicted[arm][name] = head(base, ids, grids, still)[0]
        finally:
            torch.set_float32_matmul_precision(previous)
    alts = masked_images(z["alternatives"], z["hopper"], fill)
    represented = endings(np.concatenate([full[:, -4:], alts]), tok, models).to(device)

    def distance(x):
        d = (x[:, None] - represented[None, 4:]).abs().mean(-1).mean(-1)
        return d.reshape(4, 4, 4).mean(-1).cpu().tolist()

    return {
        arm: {
            name: distance(x) for name, x in dict(visible=represented[:4], **d).items()
        }
        for arm, d in predicted.items()
    }


def report(rows, ids):
    arms = {}
    raw = {}
    for arm in ("true", "swapped"):
        arms[arm] = summarize([dict(seed=r["seed"], scores=r[arm]) for r in rows], ids)
        raw[arm] = choices([r[arm]["late"] for r in rows])
    gains = {k: intervals(raw["true"][k] - raw["swapped"][k]) for k in raw["true"]}
    passed = arms["true"]["passed"] and all(
        gains[k][1] > 0 for k in ("four_way_final_count", "first_balanced")
    )
    return dict(arms=arms, coherent_minus_shuffled=gains, passed=passed)
