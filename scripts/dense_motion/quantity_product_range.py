"""Measure the frozen numeric mapping beyond the visually grounded answer deck."""
import argparse
from itertools import product as pairs
import json
from pathlib import Path

import numpy as np
import torch

from dense_motion.quantity_product_transfer import product


@torch.inference_mode()
def run(home):
    source=home/'quantity-product-836'
    if not json.loads((source/'exam.json').read_text())['qualified']:return
    with np.load(source/'source.npz') as z:ids,values=z['ids'],z['decks']
    cells=ids%1000000//10000
    j,k=np.where(cells[:,None]!=cells[None,:])
    rows=[]
    for a,b in pairs(range(3,6),repeat=2):
        row=dict(a=a,b=b,reference=a*b,means=[],errors=[],nearest_integer_credit=[])
        for s in (0,1):
            x,y=values[j,s,a-1],values[k,s,b-1]
            pred=product(home/'quantity-product-head',s,'observed')(x,y)
            err=pred-a*b
            row['means'].append(float(pred.mean()))
            row['errors'].append(float(err.mean()))
            row['nearest_integer_credit'].append(float(np.mean(((abs(err)<.5)+.5*(abs(err)==.5))*(x>0)*(y>0))))
        rows.append(row)
    (source/'range.json').write_text(json.dumps(dict(rows=rows,layout_ids=ids.tolist(),reference='numeric product'),indent=2)+'\n')
    for r in rows:print(r['a'],r['b'],r['reference'],r['means'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);run(p.parse_args().home.resolve())
