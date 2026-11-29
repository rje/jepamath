import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from site_choice_score import wins

from jepatrain.placement_eval import intervals


import sys
import tarfile

from history_confirmation.common import verify_rows
from paired_future_train import atomic_json


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


r = Path(sys.argv[1]).resolve()
threshold = json.loads(
    (r.parent / "hidden-one/screened-motion-memory.json").read_text()
)["threshold_pixels"]
rows = []
reject = Counter()
for i in range(4):
    folder = r / f"cell-{i}"
    m = json.loads((folder / "manifest.json").read_text())
    assert len(m["rows"]) == 64
    reject.update(m["exclusions"])
    for row in m["rows"]:
        assert row["seed"] // 1000000 == 82 and row["cell"] == i
        p = folder / f"{row['seed']}.npz"
        assert sha(p) == row["sha256"]
        rows.append({**row, "file": str(p.relative_to(r))})
assert len({x["seed"] for x in rows}) == 256
verify_rows(rows, 82)
mp = r / "manifest.json"
mp.write_text(
    json.dumps(
        dict(
            rows=rows,
            exclusions=dict(reject),
            protocol_sha256=sha(r / "frozen-protocol.md"),
        ),
        indent=1,
    )
    + "\n"
)
a = np.array([x["rgb_motion_pixels"] for x in rows])
load = wins(a[:, 0] - threshold)
empty = wins(threshold - a[:, 1])
balanced = (load + empty) / 2
o = dict(
    layouts=len(rows),
    accepted_by_cell=[64] * 4,
    exclusions=dict(reject),
    path_pairs=int(load.size),
    unchanged_stock_maximum_m=max(x["max_stock_difference_m"] for x in rows),
    min_visible_payload_pixels=min(min(x["payload_pixels"]) for x in rows),
    cutoff=threshold,
    fixed_cutoff=dict(
        loaded=intervals(load.mean(1)),
        empty=intervals(empty.mean(1)),
        balanced=intervals(balanced.mean(1)),
        both_correct=intervals((load * empty).mean(1)),
        loaded_correct_count=int(load.sum()),
        empty_correct_count=int(empty.sum()),
    ),
    within_path_relative_order=intervals(wins(a[:, 0] - a[:, 1]).mean(1)),
    rank_higher_count=int((a[:, 0] > a[:, 1]).sum()),
    protocol_sha256=sha(r / "frozen-protocol.md"),
    manifest_sha256=sha(mp),
    scorer_evaluated=False,
)
(r / "qualification.json").write_text(json.dumps(o, indent=2) + "\n")
print(o)

dest = r / "reserved"
dest.mkdir(exist_ok=True)
with tarfile.open(dest / "scenes.tmp", "w") as tar:
    for row in rows:
        tar.add(r / row["file"], arcname=row["file"])
(dest / "scenes.tmp").replace(dest / "scenes.tar")
(dest / "manifest.json").write_bytes(mp.read_bytes())
o.update(archive_sha256=sha(dest / "scenes.tar"))
atomic_json(r / "qualification.json", o)
