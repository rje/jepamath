"""Equivalence check on previously used 51M development images with synthetic models."""

import ast
import json
from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
from jepatrain.model import Encoder, Predictor
from hidden_one_score import score_scene
from screened_confirmation.routing import moving
import sys

r = Path(sys.argv[1]).resolve()
external = (r.parent / "phase-routing/code/scripts/phase_routing.py").read_text()
node = next(
    n
    for n in ast.parse(external).body
    if isinstance(n, ast.FunctionDef) and n.name == "moving"
)
env = {"np": np}
exec(
    compile(ast.Module(body=[node], type_ignores=[]), "<71M motion rule>", "exec"), env
)
rng = np.random.default_rng(127)
q = np.zeros((3, 20, 128, 128, 3), np.uint8)
h = np.zeros((128, 128), bool)
h[:, 0] = True
q[0, -2, 0, 1, 0] = 10
q[1, -1, 0, 1, 2] = 11
q[2, -2, 0, 0, 1] = 255
assert np.array_equal(moving(q, h), [False, True, False])
assert np.array_equal(moving(q, h), env["moving"](q, h))
q[0, -3, 0, 1, 0] = 255
q[1, -2, 0, 1, 1] = 11
assert np.array_equal(moving(q, h), [True, True, False])
assert np.array_equal(moving(q, h), env["moving"](q, h))
torch.manual_seed(168)
enc, tgt = (Encoder(img=128, patch=8, dim=64, depth=1, heads=1).eval() for _ in (1, 2))
nets = enc, tgt, Predictor(enc, dim=64, depth=1, heads=2).eval()
anchor = ContextResidual(64)
heads = [MotionForecast(64, anchor).eval() for _ in (1, 2)]
for h in heads:
    torch.nn.init.normal_(h.local.correction[-1].weight, std=0.025)
    torch.nn.init.normal_(h.global_motion[-1].weight, std=0.01)
with np.load(next((r.parent / "hidden-one/dev").rglob("*.npz"))) as z:
    for ctx in ("open", "hidden"):
        scored = score_scene(z, ctx, nets, heads[0], anchor, heads[1])
        for j, model in enumerate(("located", "varied")):
            ref = score_scene(z, ctx, nets, heads[j], anchor)
            assert ref == scored[model], model
        for k, v in scored["routes"].items():
            a, b = [np.array(scored[m][k]) for m in ("located", "varied")]
            assert np.array_equal(
                np.where(np.array(v)[:, None], a, b), scored["routed"][k]
            )
            if k.startswith("still") or k == "carry_then_covered":
                assert not any(v), k
        assert (
            scored["routed"]["visible"]
            == scored["located"]["visible"]
            == scored["varied"]["visible"]
        )
print(
    "Threshold and mask boundaries matched the 71M implementation. Both fixed synthetic heads reproduced their native scores exactly in every open/screened window; each routed distance equaled its independently selected component."
)
