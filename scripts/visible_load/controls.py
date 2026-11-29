import numpy as np
from scenes import centers


def observed(q, L):
    # Three single-movie statistics in a carrier-following region and over the full image.
    v = q.astype(np.int16)
    out = []
    for t in (10, 13, 16, 19):
        x, y = centers(L, t, 0)
        diff = np.max(abs(v[:, t] - v[:, 0]), -1) > 12
        moving = np.max(abs(v[:, t] - v[:, t - 1]), -1) > 12
        intensity = abs(v[:, t] - v[:, 0]).mean(-1)
        local = (
            slice(None),
            slice(y - 17, y + 22),
            slice(max(0, x - 22), min(128, x + 22)),
        )
        out.append(
            [
                diff.sum((1, 2)),
                moving.sum((1, 2)),
                diff[local].sum((1, 2)),
                moving[local].sum((1, 2)),
                intensity[local].sum((1, 2)),
            ]
        )
    return np.mean(out, axis=0).T  # movie, statistic


NAMES = (
    "global_area",
    "global_motion",
    "carrier_area",
    "carrier_motion",
    "carrier_contrast",
)


def fit_rules(rows):
    x = np.asarray(rows)
    y = np.broadcast_to([0, 1], x.shape[:2])
    rules = []
    for j in range(x.shape[-1]):
        v = x[:, :, j]
        u = np.unique(v)
        thr = np.r_[u[0] - 1, (u[1:] + u[:-1]) / 2, u[-1] + 1]
        vals = (v[:, :, None] > thr) == y[:, :, None]
        hit = vals.mean((0, 1))
        both = np.stack([hit, 1 - hit])
        a, b = np.unravel_index(both.argmax(), both.shape)
        rules.append(
            dict(name=NAMES[j], threshold=float(thr[b]), larger_loaded=bool(a == 0))
        )
    return rules


def rule_hits(rows, rules):
    x = np.asarray(rows)
    y = np.broadcast_to([0, 1], x.shape[:2])
    return np.stack(
        [
            ((x[:, :, j] > r["threshold"]) == r["larger_loaded"]) == y
            for j, r in enumerate(rules)
        ],
        axis=-1,
    )


def bank_area(q, b, roi):
    # Can a single movie win by matching foreground area to the two candidate classes?
    mask = np.isin(np.arange(256), roi).reshape(16, 16).repeat(8, 0).repeat(8, 1)
    bg = q[0, 0].astype(np.int16)

    def areas(fr):
        return ((abs(fr.astype(np.int16) - bg).max(-1) > 12) * mask).sum((-2, -1))

    obs = areas(q[:, 19]).reshape(2, 1, 1)
    end = areas(b).mean(-1)
    d = abs(obs - end[None]).mean(1)
    return np.sign(d[:, 0] - d[:, 1]) * np.array([-1.0, 1.0]) * 0.5 + 0.5
