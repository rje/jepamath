"""Exercise four native banks, both trip removals and clean revealed controls on 84M dev."""

from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
from payload_history import HistoryCorrection
from jepatrain.model import Encoder, Predictor
from two_trip_confirmation.scoring import raw_score, views
from two_trip_confirmation.rules import summarize

r = Path("/mnt/data/jepamath/two-trip-development")
p = next((r / "qualified").glob("*.npz"))
with np.load(p) as q, np.load(r / "ending-banks" / p.name) as b:
    data = {k: a[k] for a in (q, b) for k in a.files}
torch.manual_seed(90)
enc, tgt = (
    Encoder(img=128, patch=8, dim=64, depth=1, heads=1).eval() for _ in range(2)
)
models = (enc, tgt, Predictor(enc, dim=64, depth=1, heads=2).eval())
anchor = ContextResidual(64)
located = MotionForecast(64, anchor)
rest = MotionForecast(64, anchor)
res = HistoryCorrection(64)
first = raw_score(data, models, anchor, located, rest)
assert first == raw_score(data, models, anchor, located, rest, res)
for k, matrix in first["scores"].items():
    assert np.array(matrix).shape == (4, 4)
h = data["hopper"]
data["queries"][..., -4:, :, :, :][..., h, :] = 255
data["alternatives"][..., h, :] = 1
assert raw_score(data, models, anchor, located, rest) == first
q = data["queries"].copy()
q[..., h, :] = 0
w = dict(views(q))
assert np.array_equal(w["first_only"][0], w["first_only"][1]) and np.array_equal(
    w["first_only"][2], w["first_only"][3]
)
assert np.array_equal(w["second_only"][0], w["second_only"][2]) and np.array_equal(
    w["second_only"][1], w["second_only"][3]
)
assert (w["still"][0] == w["still"]).all()
print(
    "84M RGB dev: four clean revealed banks and all native predictions shape 4×4. Zero residual equals direct. Hidden hopper perturbations in teachers/candidates leave every score identical."
)
ids = list(range(256))
proper = 1 - np.eye(4)
allzero = np.zeros((4, 4))
a = np.arange(4)
fixed = {
    k: np.broadcast_to((a[:, None] & 2) != (a & 2), (4, 4)).astype(float)
    if k == "first_only"
    else ((a[:, None] & 1) != (a & 1)).astype(float)
    if k == "second_only"
    else allzero
    for k in ["pre", "still", "first_only", "second_only"]
}
rows = [dict(seed=i, scores={**fixed, "late": proper, "visible": proper}) for i in ids]
assert summarize(rows, ids)["passed"]
for v in rows:
    v["scores"]["late"] = v["scores"]["second_only"]
out = summarize(rows, ids)
assert not out["passed"] and out["windows"]["late"]["four_way_final_count"][0] == 0.5
print(
    "Synthetic both-trips perfect passes; second-only has exactly 50% four-way final-count credit and fails the first-trip memory gate."
)
