"""Journal seed enumeration; continue the exact geometry-qualified sample across the whole cell namespace."""

import argparse
import ast
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import numpy as np
from jepagen.limiter import RenderLimiter
from jepagen.sampler import Template, load_yaml
from visible_number_items import Ineligible, render_layout


def read(p):
    return json.loads(p.read_text())


def put(p, v):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(v, indent=1) + "\n")
    t.replace(p)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def draw(seed, cell, template, limiter):
    arrays, row = render_layout(seed, cell, template, limiter, clear=True)
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue(), row


def run(root, cell, family, original_log=None):
    quota = 4 if family == 93 else 64
    first = family * 1_000_000 + cell * 10_000
    folder = root / f"cell-{cell}"
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / "manifest.json"
    if dest.exists():
        assert len(read(dest)["rows"]) == quota
        return
    journal = root / "enumeration" / f"cell-{cell}"
    journal.mkdir(exist_ok=True, parents=True)
    limiter = RenderLimiter(str(root / ".limiter"), 60)
    template = load_yaml("configs/v4b_small.yaml", Template)
    template = template.model_copy(
        update={
            "scene": template.scene.model_copy(
                update={"hopper_sides": (("left", "right")[cell % 2],)}
            )
        }
    )
    failed = Counter()
    rows = []
    offset = 0
    if original_log is not None:
        saved = journal / "initial-40.json"
        if not saved.exists():
            log = original_log.read_text()
            match = re.search(r"Cell incomplete: Counter\((\{[^\n]+\})\)", log)
            if not match:
                raise ValueError(
                    "The original renderer still has not completed its 40 attempts"
                )
            failed.update(ast.literal_eval(match.group(1)))
            for p in sorted(folder.glob("*.npz")):
                seed = int(p.stem)
                if not 0 <= seed - first < 40:
                    raise ValueError("Unexpected original seed")
                payload, row = draw(seed, cell, template, limiter)
                if p.read_bytes() != payload:
                    raise ValueError(
                        f"Replay changed previously accepted layout {seed}"
                    )
                rows.append(
                    dict(**row, file=str(p.relative_to(root)), sha256=sha(payload))
                )
            if len(rows) + sum(failed.values()) != 40:
                raise ValueError("Initial exclusion ledger inconsistent")
            put(saved, dict(rows=rows, layout_exclusions=failed))
        else:
            v = read(saved)
            rows = v["rows"]
            failed = Counter(v["layout_exclusions"])
        offset = 40
    for j in range(offset, 10000):
        if len(rows) == quota:
            break
        seed = first + j
        record = journal / f"{j:04d}.json"
        p = folder / f"{seed}.npz"
        if record.exists():
            rec = read(record)
            if rec["seed"] != seed:
                raise ValueError("Attempt order mismatch")
        else:
            try:
                payload, row = draw(seed, cell, template, limiter)
            except Ineligible as e:
                rec = dict(seed=seed, rejected=str(e))
            else:
                if p.exists():
                    if sha(p.read_bytes()) != sha(payload):
                        raise ValueError("Interrupted accepted seed differs")
                else:
                    tmp = p.with_suffix(".part")
                    tmp.write_bytes(payload)
                    tmp.replace(p)
                rec = dict(
                    seed=seed,
                    row=dict(**row, file=str(p.relative_to(root)), sha256=sha(payload)),
                )
            put(record, rec)
        if "rejected" in rec:
            failed[rec["rejected"]] += 1
        else:
            v = rec["row"]
            if sha(p.read_bytes()) != v["sha256"]:
                raise ValueError("Changed accepted layout")
            rows.append(v)
            print("accepted", cell, len(rows), "after attempts", j + 1, flush=True)
    if len(rows) != quota:
        raise ValueError("Entire disjoint cell namespace exhausted")
    put(dest, dict(rows=rows, layout_exclusions=failed))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int, choices=range(4))
    p.add_argument("family", type=int, choices=[93, 94])
    p.add_argument("--original-log", type=Path)
    a = p.parse_args()
    run(a.root, a.cell, a.family, a.original_log)
