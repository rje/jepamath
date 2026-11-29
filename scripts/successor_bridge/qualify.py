from pathlib import Path
import hashlib, json, sys
import numpy as np
from scipy.ndimage import label
from PIL import Image, ImageDraw
from scenes import scene, sides, specs, OP, START, CORRECT


def run(out):
    summary = {}
    seen = set()
    h = hashlib.sha256()
    examples = []
    for split, i, seed, style, k in specs():
        assert seed not in seen
        seen.add(seed)
        cards, masks, clips = scene(seed, style, k, i, split == "fit")
        counts = np.array([label(m)[1] for m in masks])
        assert np.array_equal(counts, [k - 1, k, k + 1, k, k + 1])
        assert (counts[START] + OP == counts[3 + CORRECT]).all()
        assert (counts[START] + OP != counts[3 + 1 - CORRECT]).all()
        areas = masks.sum((1, 2))
        if (i // 2) % 2 == 0:
            assert np.ptp(areas) == 0
        else:
            assert np.ptp(areas / counts) == 0
        side = sides(i)
        truth = CORRECT ^ side
        if clips is not None:
            assert (clips[0, :, :3] == clips[1, :, :3]).all()
            assert (clips[1, :, -1] == clips[1, :1, -1]).all()
            assert (clips[0, 0, 0] == clips[0, 3, 0]).all()
            # The carrier moves either way. The extra payload is unique to the loaded middle-start movie.
            assert np.any(clips[1, 0, 4] != clips[1, 3, 4])
            h.update(clips.tobytes())
        h.update(cards.tobytes())
        summary.setdefault(split, []).append(truth.tolist())
        if split in ("tray_near", "depot_far") and i == 1:
            examples.append((style, cards, k))
    tables = {}
    for split, labels in summary.items():
        v = np.asarray(labels)
        assert (v.mean(0) == 0.5).all()
        tables[split] = dict(
            layouts=len(v),
            queries=4 * len(v),
            correct_left_by_trial=(1 - v).sum(0).tolist(),
        )
    w = Image.new("RGB", (750, 390), "white")
    d = ImageDraw.Draw(w)
    for j, (style, cards, k) in enumerate(examples):
        d.text(
            (12, 6 + j * 190),
            f"{style.upper()}   |   Starting stock {k}. Same choices for both signs.",
            fill="black",
        )
        for t, (idx, lab) in enumerate(
            [(1, "Start"), (3, "Ending A"), (4, "Ending B")]
        ):
            w.paste(Image.fromarray(cards[idx]), (12 + t * 246, 32 + j * 190))
            d.text((12 + t * 246, 162 + j * 190), lab, fill="black")
    w.save(out / "examples.png")
    result = dict(layouts=len(seen), input_digest=h.hexdigest(), panels=tables)
    (out / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
