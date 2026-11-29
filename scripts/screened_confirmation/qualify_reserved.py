"""Independently verify the reserved screened inputs and reproduce all physical endpoints on CPU."""

import hashlib, json, tarfile
from pathlib import Path
import numpy as np
from destination_items import define_scene
from hidden_one_items import screened
from jepagen.backends.rust_backend import RustBackend
from jepagen.sampler import load_yaml, Template

import sys

r = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
first_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 52000000
dest = r / "reserved"
dest.mkdir(exist_ok=True)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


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


rows = []
rejected = {}
summary = []
known = set()
source_manifests = []
for study in (
    "layout-scale-s0",
    "layout-scale-s1",
    "direction-pair",
    "position-direction",
    "order-learning",
    "mixed-motion",
):
    p = r.parent / study / "payload/manifest.json"
    if p.exists():
        known.update(x["seed"] for x in json.loads(p.read_text())["rows"])
        source_manifests.append((study, digest(p)))
if first_seed in (70000000, 72000000, 80000000):
    extra_paths = [
        r.parent / "hidden-one/reserved/manifest.json",
        r.parent / "ordinary-scale/payload/plain0/manifest.json",
        r.parent / "patch-focus/payload/manifest.json",
        *(
            r.parent / f"phase-coverage/ordinary-confirm/test-{c}/manifest.json"
            for c in range(4)
        ),
    ]
    if first_seed in (72000000, 80000000):
        extra_paths.append(r.parent / "screen-phase/reserved/manifest.json")
        extra_paths.extend(
            r.parent / f"phase-routing/ordinary-confirm/test-{c}/manifest.json"
            for c in range(4)
        )
    if first_seed == 80000000:
        extra_paths.append(r.parent / "screen-routing/reserved/manifest.json")
        for namespace in ("fit", "ordinary", "confirm"):
            extra_paths.extend(
                (r.parent / "screen-experience" / namespace).glob("*/manifest.json")
            )
    for path in extra_paths:
        inventory = json.loads(path.read_text())["rows"]
        known.update(row["seed"] for row in inventory)
        source_manifests.append((str(path.relative_to(r.parent)), digest(path)))
with tarfile.open(dest / "scenes.tar.tmp", "w") as tar:
    for c in range(4):
        manifest = json.loads((r / "scenes" / f"cell-{c}/manifest.json").read_text())
        part = manifest["rows"]
        rejected[c] = manifest["rejects"]
        assert len(part) == 64
        temp = load_yaml("configs/v4b_small.yaml", Template)
        temp = temp.model_copy(
            update={
                "scene": temp.scene.model_copy(
                    update={"hopper_sides": (("left", "right")[c % 2],)}
                )
            }
        )
        for row in part:
            seed = row["seed"]
            assert (
                seed not in known
                and first_seed + c * 10000 <= seed < first_seed + c * 10000 + 640
                and row["start"] == 1 + c // 2
                and row["hopper"] == ("left", "right")[c % 2]
            )
            known.add(seed)
            p = r / "scenes" / row["file"]
            assert digest(p) == row["sha256"]
            a = row["audit"]
            assert (
                len(a["suffix_diff"]) == 3
                and not any(a["suffix_diff"])
                and a["stock_leaks"] == a["placed_leaks"] == 0
            )
            assert len(a["airborne_visible"]) == 2 and min(a["airborne_visible"]) >= 3
            with np.load(p) as z:
                for key in ("alternatives", "box", "hopper", "ring", "union"):
                    assert np.array_equal(z["open_" + key], z["hidden_" + key])
                h = z["hidden_hopper"]
                open_q = z["open_queries"]
                q = z["hidden_queries"]
                assert q.shape == (3, 32, 128, 128, 3) and np.array_equal(
                    q[:, :4], open_q[:, :4]
                )
                mask = np.median(q[0, 0, z["hidden_ring"]], axis=0).astype(q.dtype)
                q[:, :, h] = mask
                assert all(np.array_equal(q[1, 24:27], s[24:27]) for s in q)
                assert not np.array_equal(q[0, 16], open_q[0, 16])
                divergence = int((q[1, 16] != q[2, 16]).any(-1).sum())
                assert divergence >= 6
            maxdiff = physics(row, temp)
            summary.append(
                dict(
                    seed=seed,
                    cell=c,
                    max_physical_delta_m=maxdiff,
                    approach_differing_pixels=divergence,
                )
            )
            rows.append(row)
            tar.add(p, arcname="scenes/" + row["file"])
        print("verified cell", c, flush=True)
(dest / "scenes.tar.tmp").replace(dest / "scenes.tar")
assert len(rows) == 256
(dest / "manifest.json").write_text(json.dumps(dict(rows=rows), indent=1))
report = dict(
    layouts=256,
    cell_counts=[64] * 4,
    verified_route_pairs=768,
    rejected=rejected,
    excluded_total=sum(sum(x.values()) for x in rejected.values()),
    peak_physical_delta_m=max(x["max_physical_delta_m"] for x in summary),
    minimum_differing_approach_pixels=min(
        x["approach_differing_pixels"] for x in summary
    ),
    minimum_airborne_visible_pixels=min(
        min(x["audit"]["airborne_visible"]) for x in rows
    ),
    stock_pixels_leaked=0,
    placed_pixels_leaked=0,
    identical_masked_suffix_frames_per_route=3,
    identical_candidate_banks=256,
    identity_inventory_verified_routes=1536,
    disjoint_manifests=source_manifests,
    manifest_sha256=digest(dest / "manifest.json"),
    archive_sha256=digest(dest / "scenes.tar"),
)
(r / "physical-comparison.json").write_text(json.dumps(summary, indent=1))
(r / "qualification.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report), flush=True)
