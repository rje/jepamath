"""Stage tracked views of stable printed cards for self-supervised visual matching."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dense_motion.quantity_printed_signs import encode

FACES = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
]
TOKENS = list('1245689ABCDEFGHIJKLMNOPQRSTUVWXYZ+−')
HELD = {'3', '7', '10', '×'}


def render_board(index):
    rng = np.random.default_rng(876_000_000 + index)
    face = index % len(FACES)
    cards = rng.choice(TOKENS, 8, replace=False).tolist()
    normalized = np.empty((8, 5, 28, 28), dtype=np.uint8)
    sample = np.empty((8, 5, 48, 56), dtype=np.uint8) if index == 0 else None
    for track, glyph in enumerate(cards):
        font = ImageFont.truetype(FACES[face], int(rng.integers(25, 33)))
        card = Image.new('L', (56, 48), 255)
        ImageDraw.Draw(card).text((28, 24), glyph, font=font, anchor='mm', fill=0)
        angles = np.linspace(rng.uniform(-7, -2), rng.uniform(2, 7), 5)
        if rng.random() < .5:
            angles = angles[::-1]
        offsets = np.linspace(rng.uniform(-3, 3, 2), rng.uniform(-3, 3, 2), 5)
        for t, (angle, offset) in enumerate(zip(angles, offsets)):
            view = card.rotate(angle, resample=Image.Resampling.BICUBIC,
                               translate=tuple(offset), fillcolor=255)
            normalized[track, t] = np.rint(encode(view) * 255).astype(np.uint8)
            if sample is not None:
                sample[track, t] = np.asarray(view)
    return normalized, cards, face, sample


def stage(dest):
    dest.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as workers:
        rows = list(workers.map(render_board, range(512), chunksize=8))
    patches = np.stack([row[0] for row in rows])
    actual = {card for _, cards, _, _ in rows for card in cards}
    different = (patches[:, :, 0] != patches[:, :, -1]).any(axis=(-2, -1))
    empty = (patches.max(axis=(-2, -1)) == 0).sum()
    independent = all(len(set(cards)) == 8 for _, cards, _, _ in rows)
    if not independent or actual & HELD or different.mean() < .95 or empty:
        raise ValueError('The tracked views failed the registered source checks.')
    fit_path = dest / 'tracks.npz'
    np.savez_compressed(fit_path, patches=patches)
    np.savez_compressed(dest / 'sample.npz', views=rows[0][3])
    audit = dict(sha256=hashlib.sha256(fit_path.read_bytes()).hexdigest(),
                 shape=list(patches.shape), changed_endpoint_fraction=float(different.mean()),
                 empty_views=int(empty), distinct_cards_per_board=independent,
                 fonts=FACES, boards_per_font=np.bincount([r[2] for r in rows]).tolist(),
                 seen_tokens=sorted(actual), withheld_tokens=sorted(HELD))
    (dest / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dest', type=Path)
    stage(p.parse_args().dest)
