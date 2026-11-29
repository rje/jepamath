"""Verify canonical references, unchanged outside-mask pixels and independent manifests."""

import argparse
import json
from pathlib import Path

import numpy as np
from history_confirmation.common import canonical, checksum, verify_rows
from paired_future_train import atomic_json
from parent_crosscheck import sha


def read(p):
    return json.loads(p.read_text())


def main(root, million):
    manifest = root / ("manifest.json" if million == 82 else "reserved/manifest.json")
    m = read(manifest)
    ids = set(verify_rows(m["rows"], million))
    data = root if million == 82 else root / "scenes"
    known = [
        root.parent / "empty-claw-confirm/manifest.json",
        root.parent / "postlanding-80m/reserved/manifest.json",
        root.parent / "screen-spatial/reserved/manifest.json",
        root.parent / "late-experience/payload/manifest.json",
    ]
    used = {}
    for p in known:
        src = read(p)
        source = src.get("rows", src.get("fit"))
        other = {row["seed"] for row in source}
        if other & ids:
            raise ValueError("Layout collision")
        used[str(p.relative_to(root.parent))] = sha(p)
    details = []
    for row in m["rows"]:
        path = data / row["file"]
        assert sha(path) == row["sha256"]
        by = {}
        with np.load(path) as z:
            for pre in ("",) if million == 82 else ("open_", "hidden_"):
                cleaned, fill = canonical(z, pre)
                h = z[pre + "hopper"]
                q = z[pre + "queries"]
                put = cleaned[pre + "queries"]
                bank = z[pre + "alternatives"]
                b = cleaned[pre + "alternatives"]
                assert (put[..., h, :] == fill).all() and (b[..., h, :] == fill).all()
                assert np.array_equal(
                    put[..., ~h, :], q[..., ~h, :]
                ) and np.array_equal(b[..., ~h, :], bank[..., ~h, :])
                by[pre or "payload"] = dict(
                    fill_rgb=fill.tolist(),
                    revealed_sha256=checksum(put[..., -4:, :, :, :].tobytes()),
                    bank_sha256=checksum(b.tobytes()),
                )
        if million == 83 and by["open_"]["fill_rgb"] != by["hidden_"]["fill_rgb"]:
            raise ValueError("Different canonical open/opaque colors")
        details.append(dict(seed=row["seed"], clean=by))
    detail_file = root / "canonical-inputs.json"
    atomic_json(detail_file, details)
    atomic_json(
        root / "canonical-qualification.json",
        dict(
            namespace=million,
            layouts=len(ids),
            raw_manifest=sha(manifest),
            protocol=sha(root / "frozen-protocol.md"),
            source_qualification=sha(root / "qualification.json"),
            known_disjoint=used,
            clean_ledger=sha(detail_file),
            same_fill_for_all_routes=True,
            all_other_pixels_unchanged=True,
        ),
    )
    print(
        "Canonical reference and raw inventory certified",
        million,
        len(ids),
        sha(detail_file),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("million", type=int, choices=[82, 83])
    a = p.parse_args()
    main(a.root, a.million)
