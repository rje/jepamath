"""Record observed-input route selections on all 72M windows; no models or candidates."""

import ast, json
from pathlib import Path
import numpy as np
from hidden_one_score import windows
from screened_confirmation.routing import moving
import sys

r = Path(sys.argv[1]).resolve()
src = (r.parent / "phase-routing/code/scripts/phase_routing.py").read_text()
node = next(
    n
    for n in ast.parse(src).body
    if isinstance(n, ast.FunctionDef) and n.name == "moving"
)
environment = {"np": np}
exec(
    compile(ast.Module(body=[node], type_ignores=[]), "<71M selector>", "exec"),
    environment,
)
rows = json.loads((r / "reserved/manifest.json").read_text())["rows"]
out = {name: {} for name in ("hidden", "open")}
for row in rows:
    with np.load(r / "scenes" / row["file"]) as z:
        for region in out:
            h = z[region + "_hopper"]
            q = z[region + "_queries"]
            q[:, :, h] = np.median(q[0, 0][z[region + "_ring"]], axis=0).astype(q.dtype)
            for mode, frames in windows(q, region == "hidden"):
                flags = moving(frames, h)
                assert np.array_equal(flags, environment["moving"](frames, h))
                if mode.startswith("still") or mode == "carry_then_covered":
                    assert not flags.any()
                total = out[region].setdefault(mode, np.zeros(3, dtype=int))
                total += flags
values = {
    region: {mode: total.tolist() for mode, total in d.items()}
    for region, d in out.items()
}
(r / "motion-route-qa.json").write_text(
    json.dumps(
        dict(
            layouts=len(rows),
            counts_located_by_route=values,
            reference="71M moving(frames,hopper)",
        ),
        indent=1,
    )
)
print(json.dumps(values))
