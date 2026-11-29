"""Mixed-size count study. Uses the C10 timing, simulator checks and data format."""

import numpy as np

from c10_items import HISTORIES, R, ROUTES, main, name
from c6_items import BB, _with, retime
from c9_items import SHAPES, _floor, _obj
from reversal_items import _drop


# The larger-count candidate is an addition in one pair and a removal in the other.
BEHAVIOR = ((1, "HB-BB"), (2, "BH-BB"), (0, "HB-BB"), (3, "BH-BB"))
SMALL = (0.030, 0.033)
BIG = (0.059, 0.064)


def radii_for(rng):
    bands = [SMALL, BIG, BIG if rng.integers(2) else SMALL, BIG if rng.integers(2) else SMALL]
    return rng.permutation([rng.uniform(*band) for band in bands]).tolist()


def make_sources(base, seed):
    base = retime(base)
    rng = np.random.default_rng([seed, 111])
    shape = SHAPES[seed % 3]
    bx, hp = base.scene.box, base.scene.hopper
    prototypes = sorted(base.objects, key=lambda o: o.id)
    if len(prototypes) < 4:
        raise ValueError("need four object prototypes")
    objects = [prototypes[i % len(prototypes)].model_copy(update={"id": i}) for i in range(5)]
    # Permute and reflect the separated sites in each scene. Both candidate
    # histories share this assignment, so position cannot name the starting count.
    offsets = np.array([[-0.071, -0.046], [0.071, -0.046], [0.0, 0.069]])
    offsets = rng.permutation(offsets) * rng.choice([-1.0, 1.0], 2)
    offsets += rng.uniform(-0.004, 0.004, offsets.shape)
    hopper = _floor(hp, *hp.center[:2])

    def drop_hints():
        return [{"box": _drop(rng, bx), "hopper": _drop(rng, hp)} for _ in range(2)]

    hints = drop_hints()

    def episode(label, n0, route, radii, positions, targets, heights=None):
        kind = shape if heights is None else "cylinder"
        steps = tuple(R[k] for k in route.split("-"))
        boxes = [_floor(bx, *(np.asarray(bx.center[:2]) + xy)) for xy in positions]
        objs = [
            _obj(objects[i], kind, radius, "box" if i < n0 else "reserve", boxes[i])
            for i, radius in enumerate(radii[:3])
        ]
        objs.extend(
            [
                _obj(objects[3], kind, radii[3], "hopper", hopper),
                _obj(objects[4], kind, SMALL[0], "reserve", None),
            ]
        )
        if heights is not None:
            # Vary cylinder radius and thickness independently. This permits the
            # one- and two-object alternatives to have exactly the same volume.
            adjusted = []
            for o, h in zip(objs, [*heights, 0.024]):
                radius, old_h = o.size
                x, y, z = o.start_pos
                adjusted.append(
                    o.model_copy(
                        update={
                            "size": (radius, h),
                            "mass": 600 * 2 * np.pi * radius**2 * h,
                            "start_pos": (x, y, z + h - old_h),
                            "color": objects[0].color,
                        }
                    )
                )
            objs = adjusted
        net = ROUTES[route]
        meta = dict(
            base.meta,
            n0=n0,
            n_hopper=1,
            net=net,
            k=abs(net),
            final=n0 + net,
            op={-1: "remove", 0: "none", 1: "add"}[net],
            shuffles=steps.count(BB),
            route=list(steps),
            route_name=route,
            shape=shape,
            radii=radii,
            scene_seed=seed,
        )
        return _with(base, objs, steps, targets, meta, f"mixed-{seed:09d}-{label}")

    # A route-opposed pair with two small survivors versus one large survivor.
    # Its initial-count-opposed companion has two larger survivors versus one small.
    # Randomly choose the shuffle slot where physics permits both orders.
    e2_high = name(3, rng.choice(["BH-BB", "BB-BH"]))
    e3_high = name(1, rng.choice(["HB-BB", "BB-HB"]))
    e3_low = name(2, rng.choice(["BH-BB", "BB-BH"]))

    def draw(lo, hi):
        return float(rng.uniform(lo, hi))

    profiles = {
        e2_high: [draw(0.026, 0.028), draw(0.031, 0.033), draw(0.061, 0.064), draw(0.032, 0.040)],
        name(1, "BH-HB"): [draw(0.063, 0.065), draw(0.032, 0.038), draw(0.036, 0.040), draw(0.033, 0.038)],
        e3_high: [draw(0.040, 0.045), draw(0.031, 0.038), draw(0.036, 0.040), draw(0.058, 0.063)],
        e3_low: [draw(0.033, 0.037), draw(0.059, 0.064), draw(0.033, 0.038), draw(0.034, 0.040)],
    }
    result = {}
    for n0, route in HISTORIES:
        key = name(n0, route)
        radii = radii_for(rng)
        # Mix sizes among physically present objects even at the smallest start.
        if (radii[0] < 0.045) == (radii[3] < 0.045):
            other = next(i for i in (1, 2) if (radii[i] < 0.045) != (radii[0] < 0.045))
            radii[other], radii[3] = radii[3], radii[other]
        result[key] = episode(key, n0, route, profiles.get(key, radii), offsets, hints)

    # Each behavioral pair has a physically legal alternate placement. Geometry
    # matches total volume in both families, and either summed radius or footprint.
    # The first carried object has the same radius across the competing histories.
    sa, sb = draw(0.026, 0.029), draw(0.031, 0.034)
    footprint = seed % 2 == 0
    single = float(np.hypot(sa, sb)) if footprint else sa + sb
    h = draw(0.023, 0.027)
    single_h = h * (sa**2 + sb**2) / single**2
    tall = 0.041
    geometry = [
        ([sa, 0.032, 0.035, sb], [h, h, h, h]),  # add to one -> two
        ([single, sb, 0.035, 0.033], [single_h, tall, h, h]),  # remove tall -> one
        ([0.036, 0.032, 0.035, single], [h, h, h, single_h]),  # add to empty -> one
        ([sa, sb, single, 0.033], [h, h, tall, h]),  # remove tall -> two
    ]
    # Identical scene and object pool for both possible histories. The legal
    # companion is independently rendered with shifted starts and drop hints.
    # A locally displaced legal landing tests rearrangement without replacing the
    # entire spatial arrangement. The same jitter applies to both candidate counts.
    alternate = [{k: tuple(np.asarray(xy)+rng.uniform(-.014,.014,2)) for k,xy in step.items()}
                 for step in hints]
    for variant, positions, targets in [
        ("seen", offsets, hints),
        ("candidate", offsets + rng.uniform(-0.006, 0.006, offsets.shape), alternate),
    ]:
        for (n0, route), (radii, heights) in zip(BEHAVIOR, geometry):
            key = f"{variant}/{name(n0, route)}"
            result[key] = episode(key, n0, route, radii, positions, targets, heights)
    return result


if __name__ == "__main__":
    main(make_sources, len(HISTORIES) + 2 * len(BEHAVIOR))
