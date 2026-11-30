"""Attribute familiar motion-only performance changes across the four completed lesson arms."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from dense_motion.chain_length_score import BindingModel, batch_scores, describe, draws, read_clips, tally
from dense_motion.turn_nudge_fit import ARMS


@torch.inference_mode()
def score(root):
    summaries = {}
    rd = draws(4, 16, 417439)
    final = json.loads((root / 'final.json').read_text())
    for seed in (0, 1):
        models = {}
        for arm in ('start', *ARMS):
            path = root/'start'/f'{seed}-mixed.pt' if arm=='start' else root/'results'/f'{seed}-{arm}.pt'
            net = BindingModel('raw').eval()
            net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['motion'])
            models[arm] = net
        for motion, n in product(('outward','inward','opposed'), (2,3)):
            _, blocks, tracks = read_clips(root.parent/'binding-curves/held'/motion, False, seed, n, 417)
            truth = n + np.array(list(product((0,1), repeat=n))).sum(1)
            hits = {a:(tally(batch_scores(m,tracks),blocks,n)==truth).all(1) for a,m in models.items()}
            for arm, hit in hits.items():
                key = f'{seed}_{motion}_{n}_{arm}'
                prior = hit.astype(float)-hits['start']
                summaries[key] = dict(joint=describe(hit,rd), vs_start=describe(prior,rd),
                                      vs_baseline=describe(hit.astype(float)-hits['baseline'],rd))
                if arm=='both':
                    assert summaries[key]['vs_start'][0]==final['retention'][f'{seed}_motion_{motion}_{n}'][0]
    (root/'motion-retention.json').write_text(json.dumps(summaries,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    score(p.parse_args().root)
