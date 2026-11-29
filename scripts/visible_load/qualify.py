import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from controls import bank_area, fit_rules, observed, rule_hits
from PIL import Image, ImageDraw
from scenes import PANELS, sample


def qualify(split, n, out):
    dev = split == "dev"
    result = {}
    sheet = Image.new("RGB", (900, 3 * 215), (249, 248, 243))
    draw = ImageDraw.Draw(sheet)
    locked = {} if dev else json.loads((out / "dev.json").read_text())
    for panel, name in enumerate(PANELS):
        raw = []
        areas = []
        sizes = []
        digest = hashlib.sha256()
        for i in range(n):
            q, b, roi, L = sample(split, panel, i)
            assert (q[0, :4] == q[1, :4]).all()
            diff = np.max(abs(q[0].astype(int) - q[1].astype(int)), axis=-1) > 12
            sizes.append(int(diff[4:].sum((1, 2)).min()))
            assert len(roi) > 0
            for arr in (q, b, roi):
                digest.update(arr.tobytes())
            raw.append(observed(q, L))
            areas.append(bank_area(q, b, roi))
            if i == 2 and dev:
                start = panel * 215
                draw.text(
                    (12, start + 2),
                    name.replace("_", " ").upper()
                    + "  |  observed at the same instant, before release",
                    fill="black",
                )
                for j, (im, cap) in enumerate(
                    [
                        (q[0, 0], "Common prefix"),
                        (q[0, 16], "Empty carrier"),
                        (q[1, 16], "Loaded carrier"),
                        (b[0, 0, 2], "Empty continuation"),
                        (b[0, 1, 2], "Loaded continuation"),
                    ]
                ):
                    sheet.paste(
                        Image.fromarray(im).resize(
                            (153, 153), Image.Resampling.NEAREST
                        ),
                        (12 + 176 * j, start + 22),
                    )
                    draw.text((12 + 176 * j, start + 180), cap, fill="black")
        rules = fit_rules(raw) if dev else locked[name]["rules"]
        hits = rule_hits(raw, rules)
        scores = dict(zip([r["name"] for r in rules], hits.mean((0, 1)).tolist()))
        scores["bank_area"] = float(np.mean(areas))
        winner = max(scores, key=scores.get) if dev else locked[name]["winner"]
        result[name] = dict(
            layouts=n,
            pixels_min=min(sizes),
            pixels_median=float(np.median(sizes)),
            rules=rules,
            scores=scores,
            winner=winner,
            valid=bool(
                min(sizes) >= 12 and (not panel or max(scores.values()) <= 0.70)
            ),
            digest=digest.hexdigest(),
        )
        print(name, min(sizes), scores, flush=True)
    (out / f"{split}.json").write_text(json.dumps(result, indent=2))
    if dev:
        sheet.save(out / "contact.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("out", type=Path)
    a = p.parse_args()
    qualify(a.split, 24 if a.split == "dev" else 256, a.out)
