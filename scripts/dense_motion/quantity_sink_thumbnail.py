"""Test whether the photographed endpoints reveal the intended sink action."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def read_clip(path):
    data = subprocess.check_output(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path),
                                    '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1'])
    return np.frombuffer(data, dtype='uint8').reshape(-1, 256, 256, 3)


def features(frames):
    images = np.array([cv2.resize(im, (16, 16), interpolation=cv2.INTER_AREA)
                       for im in frames], dtype=np.float32)
    first, last = images[0], images[-1]
    return {'first': first, 'last': last, 'pair': np.stack([first,last]),
            'unsigned': np.abs(last-first)}


def nearest(query, bank, index, labels):
    distance = np.mean((bank-query).reshape(len(bank), -1)**2, axis=1)
    distance[index] = np.inf
    return int(labels[np.argmin(distance)])


def main(dataset, output):
    eps = json.loads((dataset/'selected.json').read_text())
    review = json.loads((dataset/'review.json').read_text())
    labels = np.array([e['delta'] for e in eps])
    pairs = []
    for ep in eps:
        frames = read_clip(dataset/f"ep{ep['episode_index']}.mp4")
        assert len(frames) == ep['length']
        pairs.append([features(frames), features(frames[::-1])])
    comparison = {}
    for method in pairs[0][0]:
        bank = np.stack([p[0][method] for p in pairs])
        pred = np.array([[nearest(p[rev][method], bank, i, labels) for rev in (0,1)]
                         for i,p in enumerate(pairs)])
        joint = np.all(pred == np.stack([labels,-labels], axis=1), axis=1)
        scores = {}
        for y in (-1,0,1):
            subset = labels == y
            scores[y] = dict(n=int(subset.sum()), forward=int((pred[subset,0]==y).sum()),
                             reversed=int((pred[subset,1]==-y).sum()), both=int(joint[subset].sum()))
        comparison[method] = dict(scores=scores, predictions=pred.tolist())
    output.write_text(json.dumps(dict(review=review, episodes=eps, comparison=comparison,
                                      thumbnail_pixels=16), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.dataset, args.output)
