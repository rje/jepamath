"""Verify physical identities, event isolation, shared anchors, and the 110M cloud archive."""
from collections import Counter
import json
from pathlib import Path
import tarfile
import numpy as np
from paired_future_train import atomic_json
from parent_crosscheck import sha
from postlanding_rules import identity
from two_trip_confirmation.rules import verify_rows

r = Path("/mnt/data/jepamath/windowed-memory")
out = r/"inputs"
out.mkdir(exist_ok=True)
rows = []
exclusions = Counter()
anchors = Counter()
for cell in range(4):
    m = json.loads((r/f"scenes/cell-{cell}/manifest.json").read_text())
    if len(m["rows"]) != 64:
        raise ValueError("Cell incomplete")
    rows.extend(m["rows"])
    exclusions.update(m["exclusions"])
ids = verify_rows(rows, 110000000)
with tarfile.open(out/"scenes.tar.part", "w") as t:
    for rec in rows:
        p = r/rec["file"]
        if sha(p) != rec["sha256"]:
            raise ValueError("Movie hash mismatch")
        n = rec["starting_count"]
        if rec["final_counts"] != [n,n+1,n+1,n+2]:
            raise ValueError("Wrong physical stock")
        with np.load(p) as z:
            q,bank,h = z["queries"],z["alternatives"],z["hopper"]
            if q.shape!=(4,56,128,128,3) or bank.shape!=(16,4,128,128,3) or not np.all(z["box"].shape==(16,16)):
                raise ValueError("Wrong renderer layout")
            for lo,hi,missing in ((0,26,1),(26,51,2)):
                x=q[:,lo:hi]
                if ((x!=x[np.arange(4)^missing]).any(-1)&~h).any():
                    raise ValueError("Other event leaks into isolated trip")
            for k in (25,47,50):
                if ((q[:,k]!=q[:1,k]).any(-1)&~h).any():
                    raise ValueError("Ending anchor varies by load")
                anchors[k] += int(not ((q[:,k]!=q[:,50]).any(-1)&~h).any())
        t.add(p,arcname=rec["file"])
(out/"scenes.tar.part").replace(out/"scenes.tar")
protocol=sha(r/"frozen-protocol.md")
if sha(Path("docs/2026-11-29-windowed-memory.md")) != protocol:
    raise ValueError("Registration changed")
atomic_json(out/"manifest.json",dict(protocol_sha256=protocol,rows=rows,exclusions=exclusions,generator=sha(r/"generator-hashes.json")))
weights=json.loads((r.parent/"two-trip-score/weights-history/models.json").read_text())
q=dict(layouts=256, histories=1024, alternatives=4096, exclusions=exclusions, same_anchors=dict(anchors),
       min_loaded_pixels=min(x["min_payload_pixels"] for x in rows), max_route_error_m=max(x["max_claw_path_error_m"] for x in rows),
       max_undisturbed_m=max(x["max_final_stock_difference_m"] for x in rows),model_results=None)
atomic_json(r/"qualification.json",q)
atomic_json(Path(__file__).with_name("identity.json"),dict(manifest=sha(out/"manifest.json"),archive=sha(out/"scenes.tar"),ids=identity(ids),protocol=protocol,models=identity(weights),qualification=sha(r/"qualification.json")))
print(q)
