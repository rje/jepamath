import copy
import numpy as np
from screened_confirmation.prepare_routing import check_gate, CONDITIONS

arm = "plain0"
digest = "synthetic"
report = dict(
    parent=arm,
    steps=100000,
    stamp=digest,
    ordinary_visible_pass=True,
    by_method={"routed": {}},
    criteria={},
)
raw = dict(
    parent=arm,
    stamp=digest,
    scenes={h: {} for h in ("varied", "located", "routed")},
    routes={},
)
correct = 1.0 - np.tile(np.eye(3), (256, 1, 1))
one = [1.0, 1.0, 1.0]
flag = np.tile(np.array([True, False, True]), (256, 1))
for name in sorted(CONDITIONS):
    phase, light = name.split("/")
    raw["routes"].setdefault(phase, {})[light] = {"movie": flag}
    for h, delta in [
        ("varied", 0.05),
        ("located", 0.10),
        ("routed", np.where(flag[:, :, None], 0.10, 0.05)),
    ]:
        raw["scenes"][h].setdefault(phase, {})[light] = {
            "visible": correct.copy(),
            "movie": correct + delta,
        }
    report["by_method"]["routed"][name] = {
        "visible": {"site_by_route": [one, one]},
        "movie": {"site_by_route": [one, one], "incoming": one, "return_correct": one},
    }
    report["criteria"][name] = dict(
        revealed=True, site=True, incoming=True, **{"return": True}
    )
assert all(check_gate(raw, report, arm, digest).values())
for reason in ("wrong parent", "failed late return", "wrong selected head"):
    altered = copy.deepcopy(raw)
    conclusion = copy.deepcopy(report)
    if reason == "wrong parent":
        altered["parent"] = "plain1"
    elif reason == "failed late return":
        conclusion["by_method"]["routed"]["late/lit"]["movie"]["return_correct"] = [
            0.59,
            0.55,
            0.62,
        ]
    else:
        altered["scenes"]["routed"]["early"]["lit"]["movie"] = altered["scenes"][
            "varied"
        ]["early"]["lit"]["movie"]
    try:
        check_gate(altered, conclusion, arm, digest)
    except ValueError as e:
        print(reason, "rejected")
    else:
        raise AssertionError(reason)
print("All four conditions accepted from consistent, fully synthetic input records.")
