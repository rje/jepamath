"""CPU interface check on one 81M and one 73M fit layout using real seed-zero heads."""

import hashlib
import io
import tarfile
from pathlib import Path
import numpy as np
import torch
from jepatrain.reeval import load_run
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
from payload_history import HistoryCorrection, canonical_fill, corrected_forecast
from payload_history_cache import cached_view, read

r = Path("/mnt/data/jepamath")
old = r / "late-experience/payload"
fit = r / "payload-fit-81m"
p = r / "site-choice-s0/payload/plain0"
*nets, st = load_run(str(p), "weights_100000.pt", device="cpu")
assert st == 100000
models = tuple(x.eval() for x in nets)
dim = read(p / "args.json")["dim"]


def load(model, path):
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["head"]
    )
    return model.eval()


anc = load(ContextResidual(dim), old / "plain0-anchor.pt")
loc = load(MotionForecast(dim, anc), old / "plain0-located.pt")
rest = load(
    MotionForecast(dim, anc), r / "late-experience/s0/results/head-intact-100000.pt"
)
args = models, anc, loc, rest


def first(path):
    with tarfile.open(path) as f:
        member = next(a for a in f if a.isfile())
        return np.load(io.BytesIO(f.extractfile(member).read()))


with first(fit / "fit.tar") as z:
    q = z["queries"].reshape(4, 32, 128, 128, 3)
    cache, teacher = cached_view(
        q, z["hopper"], z["box"], z["ring"], z["fill_rgb"], *args
    )
    expected = (
        np.asarray(read(fit / "manifest.json")["rows"][0]["clean_teacher_sha256"])
        .flatten()
        .tolist()
    )
    assert [hashlib.sha256(x.tobytes()).hexdigest() for x in teacher] == expected
    assert (
        cache["base"].shape == (4, int(z["box"].sum()), dim)
        and not cache["moving"].any()
    )
    h = HistoryCorrection(dim)
    assert torch.equal(
        cache["base"][None],
        corrected_forecast(
            cache["base"][None],
            cache["moving"][None],
            cache["grids"][None],
            cache["tokens"][None],
            h,
        ),
    )
    print(
        "81M",
        cache["base"].shape,
        "grid",
        cache["grids"].shape,
        "canonical actual teachers verified",
        flush=True,
    )
with first(old / "fit.tar") as z:
    both = []
    for prefix in ("open_", "hidden_"):
        q = z[prefix + "queries"]
        ring = z[prefix + "ring"]
        both.append(
            cached_view(
                q,
                z[prefix + "hopper"],
                z[prefix + "box"],
                ring,
                canonical_fill(q, ring),
                *args,
            )
        )
    assert np.array_equal(both[0][1], both[1][1]) and torch.equal(
        both[0][0]["target"], both[1][0]["target"]
    )
    print(
        "73M",
        both[0][0]["base"].shape,
        "open and opaque masked actual teachers agree exactly",
        flush=True,
    )
