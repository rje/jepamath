"""Train paired footage arms with common-camera, common-layout optimizer draws."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from inventory_static.model import read, sha, load_nets
from layer_readout.train import score
from geometry_lesson.train import training_data
from appearance_lesson.train import transformed_features
from motion_grouping.learn import cache
from instance_discovery.detect import fit

PANELS = ("box", "cylinder", "dominant", "dispersed")
ARMS = ("ordinary", "small")


def train_pair(
    data,
    out,
    device,
    lock,
    arms,
    encoder_for_seed,
    *,
    progress_base=0,
    shared_extra=(),
    panels=PANELS,
    score_panel=score,
):
    layer = lock["layer"]
    assert layer in ("early", "final")
    out.mkdir(exist_ok=True, parents=True)
    files = {}
    for k in ("base", "broader", *shared_extra, *arms, *panels):
        m = data / k / "manifest.json"
        assert sha(m) == lock[k]
        rows = read(m)
        files[k] = [m.parent / name for name, _ in rows]
        assert len(rows) == (128 if k in panels else 256)
        assert all(sha(p) == h for p, (_, h) in zip(files[k], rows, strict=True))
    assert [p.stem for p in files[arms[0]]] == [p.stem for p in files[arms[1]]]
    ids = [p.stem for k in files if k != arms[0] for p in files[k]]
    assert len(ids) == len(set(ids))
    for seed in (0, 1):
        enc = encoder_for_seed(seed)
        shared = training_data(
            cache(data / "base", enc, device, True),
            cache(data / "broader", enc, device, True, max_extent=None),
        )
        shared_files = files["base"] + files["broader"]
        for subset in shared_extra:
            shared = training_data(
                shared, cache(data / subset, enc, device, True, max_extent=None)
            )
            shared_files += files[subset]
        base_views = transformed_features(shared_files, enc)
        rng = torch.Generator(device=device).manual_seed(168911 + seed)
        schedule = torch.randint(3, (4000, 24), generator=rng, device=device)
        for i, arm in enumerate(arms):
            extra = cache(data / arm, enc, device, True, max_extent=None)
            tr = training_data(shared, extra)
            assert np.array_equal(
                tr["ids"],
                [int(p.stem) for p in shared_files + files[arm]],
            )
            extra_views = transformed_features(files[arm], enc)
            views = torch.stack(
                [
                    tr["grid"],
                    *[
                        torch.cat([b, e])
                        for b, e in zip(base_views, extra_views, strict=True)
                    ],
                ]
            )
            det, curve = fit(tr, seed, view_grids=views, view_schedule=schedule)
            del extra, tr, extra_views, views
            torch.save(
                dict(
                    detector=det.state_dict(),
                    layer=layer,
                    seed=seed,
                    loss=curve,
                    lock=lock,
                ),
                out / f"plain{seed}-{arm}.pt",
            )
            arrays = {}
            done = 0
            for k in panels:
                rows = []
                for f in files[k]:
                    rows.append(score_panel(f, k, enc, det))
                    done += 1
                    if done % 32 == 0:
                        print(
                            "small_step",
                            progress_base + (2 * seed + i) * 5000 + 4000 + done,
                            flush=True,
                        )
                arrays[k] = np.array(rows)
                arrays[k + "_ids"] = [int(p.stem) for p in files[k]]
            np.savez_compressed(out / f"plain{seed}-{arm}.npz", **arrays)


def run(data, models, refs, out, device):
    lock = read(Path(__file__).with_name("lock.json"))

    def encoder_for_seed(seed):
        enc, _ = load_nets(refs, models, f"plain{seed}", device)
        if lock["layer"] == "early":
            assert len(enc.blocks) == 8
            enc.blocks = torch.nn.ModuleList()
        return enc

    train_pair(data, out, device, lock, ARMS, encoder_for_seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("data", "models", "refs", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
