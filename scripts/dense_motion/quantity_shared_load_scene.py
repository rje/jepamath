"""Build closed-box movies from opened, cue-matched co-moving tile silhouettes."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import label

CONNECTED = np.ones((3, 3), dtype=bool)
WIDTH = 320
CHANNEL_X = 96


def sprites(picture, background):
    components, count = label(np.any(picture != background, axis=-1), CONNECTED)
    pieces = []
    for index in range(1, count + 1):
        rows, cols = np.where(components == index)
        pieces.append((rows - rows.min(), cols - cols.min(), picture[rows, cols]))
    return pieces


def sample_slots(layout):
    rng = np.random.default_rng(layout)
    locations = [(y, x) for y in (12, 53, 94) for x in (10, 53)]
    rng.shuffle(locations)
    return [(y + rng.integers(-3, 4), x + rng.integers(-3, 4)) for y, x in locations]


def stock(background, pieces, slots, items):
    image = background.copy()
    for index, piece in items:
        y, x = slots[index]
        dy, dx, color = pieces[piece]
        image[y + dy, x + dx] = color
    return image


def make_clips(layout, movies, bg):
    single, double = [sprites(movie[2], bg) for movie in movies]
    assert len(single) == 1 and len(double) == 2
    pieces = single + double
    occupied = np.any(movies != bg, axis=(0, 1, 4))
    x = np.where(occupied)[1]
    left_gate, right_gate = CHANNEL_X + x.min() - 1, CHANNEL_X + x.max() + 2
    slots = sample_slots(layout)
    assert left_gate > max(x + int(dx.max()) for _, x in slots for _, dx, _ in pieces)

    empty = np.broadcast_to(bg, (128, WIDTH, 3)).copy()
    cover_color = np.where(bg > 127, bg.astype(int) - 36, bg.astype(int) + 36).astype('u1')
    empty[:, right_gate:] = cover_color
    # Persistent target marking remains visible before, during and after occlusion.
    empty[:4, :left_gate] = [37, 119, 171]
    closed = empty.copy()
    closed[4:, :left_gate] = cover_color
    for starting, target_right, arriving, amount in product((3, 4), (False, True), (False, True), (1, 2)):
        initial = [(0, 0), (1, 1), (2, 2), (3, 0)][:starting]
        cargo = [0] if amount == 1 else [1, 2]
        if arriving:
            ending = initial + [(starting + j, piece) for j, piece in enumerate(cargo)]
        else:
            ending = [(slot, piece) for slot, piece in initial if slot not in cargo]
        transit = movies[amount - 1]
        if arriving:
            transit = transit[::-1]
        frames = [empty, stock(empty, pieces, slots, initial), closed]
        for frame in transit:
            visible = closed.copy()
            visible[:, left_gate:right_gate] = frame[:, left_gate-CHANNEL_X:right_gate-CHANNEL_X]
            frames.append(visible)
        frames.extend([closed, stock(empty, pieces, slots, ending)])
        clip = np.stack(frames)
        if target_right:
            clip = clip[:, :, ::-1].copy()
        yield clip, dict(start=starting, target_right=target_right, arriving=arriving,
                         load=amount, final=len(ending))


def measured_count(image, reference):
    return label(np.any(image != reference, axis=-1), CONNECTED)[1]


def validate(clips, rows):
    for clip, row in zip(clips, rows, strict=True):
        assert measured_count(clip[1], clip[0]) == row['start']
        assert measured_count(clip[-1], clip[0]) == row['final']
        assert np.array_equal(clip[2], clip[8])
        centers = []
        for frame in clip[3:8]:
            assert measured_count(frame, clip[2]) == row['load']
            centers.append(np.where(np.any(frame != clip[2], axis=-1))[1].mean())
        towards_right = row['target_right'] == row['arriving']
        assert np.all(np.diff(centers) * (1 if towards_right else -1) > 0)
        assert row['final'] == row['start'] + (1 if row['arriving'] else -1) * row['load']
    for start, right in product((3, 4), (False, True)):
        variants = [c for c, r in zip(clips, rows) if r['start'] == start and r['target_right'] == right]
        assert len(variants) == 4
        assert all(np.array_equal(c[:3], variants[0][:3]) for c in variants)
        assert np.array_equal(variants[0][3:8], variants[2][7:2:-1])
        assert np.array_equal(variants[1][3:8], variants[3][7:2:-1])
        for a, b in (variants[:2], variants[2:]):
            def cues(clip):
                frames = clip[2:9].astype(int)
                mask = np.any(frames != frames[0], axis=-1)
                padded = np.pad(mask, ((0, 0), (1, 1), (1, 1)))
                perimeter = (padded[:, 1:] != padded[:, :-1]).sum((1, 2))
                perimeter += (padded[:, :, 1:] != padded[:, :, :-1]).sum((1, 2))
                box = [np.ptp(np.argwhere(m), axis=0) for m in mask[1:-1]]
                return [mask.sum((1, 2)), perimeter, np.array(box),
                        abs(frames - frames[0]).sum((1, 2, 3)), abs(np.diff(frames, axis=0)).sum((1, 2, 3))]
            assert all(np.array_equal(u, v) for u, v in zip(cues(a), cues(b)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('opened', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = json.loads((args.opened / 'quality.json').read_text())['layouts']
    accepted = [r for r in rows if r['qualified'] and len(set(r['perimeter'])) == 1]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for row in accepted:
        layout = row['layout']
        with np.load(args.opened / 'films' / f'{layout}.npz') as f:
            clips, keys = zip(*make_clips(layout, f['movies'], f['background']))
        validate(clips, keys)
        for folder, frames in [('prefix', np.stack(clips)[:, :-1]), ('reveal', np.stack(clips)[:, -1])]:
            destination = args.output / folder
            destination.mkdir(exist_ok=True)
            np.savez_compressed(destination / f'{layout}.npz', rgb=frames)
        manifest.append(dict(layout=layout, palette=row['palette'], trials=keys))
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{len(manifest)} opened layouts, {sum(len(m["trials"]) for m in manifest)} qualified movies')


if __name__ == '__main__':
    main()
