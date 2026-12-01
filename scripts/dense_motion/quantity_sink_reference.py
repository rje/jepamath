"""Compare sparse and full RGB playback against three calibrated real action clips."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def movie(folder, spec):
    image = []
    for fname in spec['frames']:
        frame = cv2.imread(str(folder / fname))
        if frame is None:
            raise FileNotFoundError(folder/fname)
        image.append(cv2.resize(frame, (16,16), interpolation=cv2.INTER_AREA))
    raw = np.stack(image).astype('float32')
    t = np.linspace(0, len(raw)-1, 16)
    w = (t-np.floor(t))[:,None,None,None]
    return (1-w)*raw[np.floor(t).astype(int)] + w*raw[np.ceil(t).astype(int)]


def classify(clip, bank, labels, times):
    error = ((bank[:,times] - clip[times])**2).reshape(len(bank), -1).mean(axis=1)
    return int(labels[error.argmin()])


def run(dataset, output, second_kitchen=False):
    pilots = json.loads((dataset/'raw-selected.json').read_text())
    prefix = 'transfer' if second_kitchen else 'balanced'
    test = json.loads((dataset/f'{prefix}.json').read_text())
    review = 'transfer-review.json' if second_kitchen else 'raw-review.json'
    verified = json.loads((dataset/review).read_text())
    bank, labels = [], []
    for i, value in [(3,1), (2,-1), (4,0)]:
        ref = movie(dataset/f'raw{i}', pilots[i])
        bank.extend([ref,ref[::-1]])
        labels.extend([value,-value])
    bank = np.stack(bank)
    rows = []
    for i,c in enumerate(test):
        filmed = movie(dataset/f'{prefix}{i}', c)
        nominal = 0 if c['name'].startswith('flip_') else (1 if c['name'].endswith('_to_sink') or c['name'].endswith('_into_sink') else -1)
        if second_kitchen:
            nominal = {'put_pan_in_sink':1, 'pick_up_pot_from_sink_distractors':-1,
                       'flip_pot_upright_in_sink_distractors':0}[c['name']]
        predictions = {kind:[classify(clip,bank,labels,times) for clip in [filmed,filmed[::-1]]]
                       for kind,times in [('first',[0]),('last',[-1]),('pair',[0,-1]),('movie',list(range(16)))]}
        rows.append(dict(i=i, expected=nominal, confirmed=verified[i], source=c['uri'],
                         predictions=predictions))
    summary = {}
    for target in ['expected','confirmed']:
        stats = {}
        for kind in rows[0]['predictions']:
            scores = {}
            for y in (-1,0,1):
                cases = [r['predictions'][kind] for r in rows if r[target]==y]
                scores[y] = dict(n=len(cases), forward=sum(a==y for a,b in cases),
                                 reversed=sum(b==-y for a,b in cases),
                                 both=sum(a==y and b==-y for a,b in cases))
            stats[kind] = scores
        summary[target] = stats
    output.write_text(json.dumps(dict(calibration=[pilots[i]['uri'] for i in [3,2,4]],
                                      summary=summary, queries=rows), indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--second-kitchen', action='store_true')
    args=p.parse_args()
    run(args.dataset,args.output,args.second_kitchen)
