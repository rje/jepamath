"""Replay the established four-timepoint physical pairing and terminal inventory audit."""

import numpy as np
from destination_items import define_scene
from hidden_one_items import screened
from jepagen.backends.rust_backend import RustBackend


def physics(row, temp):
    (ret, first, shuf), _, _, _, _ = define_scene(row["seed"], row["start"], temp)
    act = first.actions[0]
    other = first.model_copy(
        update={
            "actions": [act.model_copy(update={"drop_xy": shuf.actions[0].drop_xy})]
        }
    )
    scene = first.scene.model_copy(
        update={
            "lights": [
                l.model_copy(update={"castshadow": False}) for l in first.scene.lights
            ]
        }
    )
    maxdiff = 0.0
    for j, route in enumerate((ret, first, other)):
        ep = route.model_copy(update={"scene": scene})
        simpair = [RustBackend(e, None) for e in (ep, screened(ep))]
        for t in (4.0, 5.25, 6.5, 7.75):
            states = []
            for sim in simpair:
                sim.step_to(t)
                states.append(sim.frame_state())
            a, b = states
            ids = [e["id"] for e in a.objects]
            assert ids == [e["id"] for e in b.objects] and len(ids) == row["start"] + 1
            assert [e["region"] for e in a.objects] == [e["region"] for e in b.objects]
            diff = np.abs(
                np.array([e["pos"] for e in a.objects])
                - np.array([e["pos"] for e in b.objects])
            ).max()
            maxdiff = max(maxdiff, float(diff))
            if t >= 6.5:
                assert [o["region"] for o in b.objects] == ["box"] * row["start"] + [
                    ["hopper", "box", "box"][j]
                ]
        events = lambda sim: [
            (e["event"], e["object_id"], e["t"])
            for e in sim.events
            if e["event"] in ("grasp", "release")
        ]
        assert events(simpair[0]) == events(simpair[1])
        assert [(k, id_) for k, id_, t in events(simpair[0])] == [
            ("grasp", row["start"]),
            ("release", row["start"]),
        ]
    assert maxdiff <= 1e-6
    return maxdiff
