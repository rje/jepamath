"""Count and ground persistent object records on fixed real tabletop frame sequences."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label, median_filter

from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_scene_stock_data import groups
from dense_motion.quantity_temporal_real_units import residual


def components(field, size):
    ids, count = label(median_filter(field, 3, mode='constant'), np.ones((3, 3)))
    items = []
    for index, area in enumerate(np.bincount(ids.ravel(), minlength=count + 1)[1:], 1):
        if area < size:
            continue
        region = ids == index
        distances = distance_transform_edt(region)
        point = tuple(map(int, np.unravel_index(distances.argmax(), region.shape)))
        items.append((point, region))
    return items


def update(before, after, background, records, threshold, size):
    now = residual(after, background)
    visible = median_filter(now >= threshold, 3, mode='constant')
    retained = [point for point in records if visible[point]]
    added = (residual(after, before) >= threshold) & (now - residual(before, background) >= 8)
    for point, region in components(added, size):
        if visible[point] and not any(region[old] for old in retained):
            retained.append(point)
    return retained


def calibrate(bank, data):
    pairs = [(read(data / paths[0]), read(data / paths[1]))
             for views in bank.values() for paths in views.values()]
    trials = []
    for threshold in (24, 16, 32):
        for size in (6, 12, 24, 48):
            correct = sum(len(update(a, b, a, [], threshold, size)) == 1 for a, b in pairs)
            trials.append(dict(threshold=threshold, size=size, correct=correct, total=len(pairs)))
    return max(trials, key=lambda trial: trial['correct']), trials


def score(points, target, background_ids, count):
    h, w = target.shape
    labels = [int(target[int((y + .5) * h / 96), int((x + .5) * w / 128)]) for y, x in points]
    expected = set(np.unique(target)) - background_ids
    assert len(expected) == count
    return dict(points=points, labels=labels, count=len(points), exact=len(points) == count,
                grounded=len(points) == count and set(labels) == expected)


def run(bank, data, threshold, size):
    rows = []
    for scene, views in sorted(bank.items()):
        for view, paths in views.items():
            files = [data / p for p in paths[:3]]
            frames = [read(p) for p in files]
            masks = [np.array(Image.open(p.parent.parent / 'label' / p.name)) for p in files]
            background_ids = set(np.unique(masks[0]))
            # The uniform-light intervention accumulates from the previous endpoint.
            bright = np.clip(frames[2].astype(int) + 8, 0, 255).astype('u1')
            standard = [('one', 1, frames[1]), ('two', 2, frames[2]), ('repeat', 2, frames[2]),
                        ('light', 2, bright), ('remove_one', 1, frames[1]), ('remove_all', 0, frames[0])]
            for path in (standard, [('jump_two', 2, frames[2])]):
                before = frames[0]
                records = []
                for step, count, after in path:
                    records = update(before, after, frames[0], records, threshold, size)
                    direct = [point for point, _ in components(residual(after, frames[0]) >= threshold, size)]
                    result = {name: score(points, masks[count], background_ids, count)
                              for name, points in [('records', records), ('direct', direct)]}
                    rows.append(dict(scene=scene, view=view, step=step, photo=paths[count], **result))
                    before = after
    summary = {}
    for view in ('top', 'bottom'):
        summary[view] = {}
        for step in ('one', 'two', 'repeat', 'light', 'remove_one', 'remove_all', 'jump_two'):
            items = [r for r in rows if r['view'] == view and r['step'] == step]
            summary[view][step] = {name: sum(r[name]['grounded'] for r in items)
                                   for name in ('records', 'direct')}
    return dict(layouts=len(bank), rows=rows, summary=summary)


def passes(result, minimum):
    return all(stats[step]['records'] >= minimum for stats in result['summary'].values()
               for step in ('one', 'two', 'repeat', 'light'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('data', 'source', 'panel', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source = groups(json.loads(args.source.read_text()), 'train')
    panel = json.loads(args.panel.read_text())
    config, trials = calibrate(source, args.data)
    result = dict(config=config, trials=trials)
    for split, minimum in [('validation', 5), ('test', 17)]:
        bank = groups(panel, split)
        assert set(bank).isdisjoint(source)
        experiment = run(bank, args.data, config['threshold'], config['size'])
        experiment['passed'] = passes(experiment, minimum)
        result[split] = experiment
        print(split, experiment['passed'], experiment['summary'], flush=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        if not experiment['passed']:
            break
