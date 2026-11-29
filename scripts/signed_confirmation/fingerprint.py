"""Verify the signed physical panel and archive exactly the files used by the model."""

from collections import Counter
from pathlib import Path
import tarfile
import numpy as np
from paired_future_train import atomic_json
from parent_crosscheck import sha
from postlanding_score import read
from postlanding_rules import identity
from signed_confirmation.rules import verify_rows
from history_confirmation.common import canonical


def freeze(root):
    code = Path(__file__).resolve().parents[2]
    protocol = sha(root / "frozen-protocol.md")
    if sha(code / "docs/2026-11-29-signed-transfer.md") != protocol:
        raise ValueError("Signed protocol changed")
    meta = [read(root / f"scenes/cell-{c}/manifest.json") for c in range(4)]
    rows = [r for cell in meta for r in cell["rows"]]
    rejected = sum((Counter(cell["exclusions"]) for cell in meta), Counter())
    ids = verify_rows(rows)
    out = root / "reserved"
    out.mkdir(exist_ok=True)
    archive = out / "scenes.tar"
    with tarfile.open(archive.with_suffix(".part"), "w") as tar:
        for r in rows:
            p = root / "scenes" / r["file"]
            if sha(p) != r["sha256"]:
                raise ValueError("Changed physical scene")
            with np.load(p) as z:
                if set(z.files) != {"box", "ring", "hopper", "alternatives", "queries"}:
                    raise ValueError("Unexpected model fields")
                c, _ = canonical(z)
                q = c["queries"]
                if (
                    q.shape != (4, 32, 128, 128, 3)
                    or c["alternatives"].shape != (12, 4, 128, 128, 3)
                    or (q[:, :4] != q[:1, :4]).any()
                    or (q[:, 24:27] != q[:1, 24:27]).any()
                ):
                    raise ValueError("Bad scene dimensions or observed control")
                if (q[0, 16] == q[1, 16]).all() or (q[2, 16] == q[3, 16]).all():
                    raise ValueError("No matched approach difference")
            tar.add(p, arcname=r["file"])
    archive.with_suffix(".part").replace(archive)
    m = out / "manifest.json"
    atomic_json(
        m,
        dict(
            protocol=protocol,
            generator_commit=(root / "generator-commit").read_text().strip(),
            rows=rows,
            exclusions=rejected,
        ),
    )
    pin = dict(
        protocol=protocol, ids=identity(ids), manifest=sha(m), archive=sha(archive)
    )
    atomic_json(Path(__file__).with_name("frozen-96m.json"), pin)
    summary = dict(
        **pin,
        layouts=256,
        histories=1024,
        ending_movies=3072,
        min_loaded_pixels=np.min(
            [r["loaded_pixels_at_4s"] for r in rows], axis=0
        ).tolist(),
        exclusions=rejected,
        max_undisturbed_stock_shift_m=max(
            r["max_undisturbed_stock_shift_m"] for r in rows
        ),
        model_scores=None,
    )
    atomic_json(root / "qualification.json", summary)
    print(summary)


if __name__ == "__main__":
    freeze(Path("/mnt/data/jepamath/signed-payload/confirm"))
