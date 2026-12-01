import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.quantity_sink_membership_fit import model,pixels

parser=argparse.ArgumentParser(description="Diagnose cross-kitchen ranking and the effect of one known-empty exposure.")
parser.add_argument('study',type=Path)
root=parser.parse_args().study
a=np.load(root/'eval.npz');keys=json.loads((root/'key.json').read_text());y=a['y'];source=a['reference']
ids=np.flatnonzero(~source&(y==0));occ=np.flatnonzero(~source&(y==1))
def summary(scores):
 scores=np.array(scores,dtype=float)
 ref=float(np.median(scores[source&(y==0)]))
 d=scores[occ,None]-scores[ids]
 runs=[]
 for i in ids:
  keep=np.array([r['clip']!=keys[i]['clip'] for r in keys])&~source&(y>=0)
  p=(scores-scores[i]+ref)>0
  rates=[[int(np.sum(keep&(y==j)&(p==j))),int(np.sum(keep&(y==j)))] for j in (0,1)]
  runs.append(dict(empty_image=int(i),counts=rates))
 return dict(rank_fraction=float(np.mean((d>0)+.5*(d==0))),paired_images=int(d.size),source_empty_median=ref,reference_trials=runs,pass_all=all(c>=.75*n for r in runs for c,n in r['counts']))
results={}
for s in [0,1]:
 for arm,v in enumerate(['full','rim']):
  k=f'{s}-{v}-aligned';net=model();net.load_state_dict(torch.load(root/'results'/(k+'.pt'),map_location='cpu',weights_only=True))
  with torch.no_grad():m=net(pixels(a['x'][:,arm],'cpu'))[:,0].numpy()
  results[k]=summary(m)
f=root.parent/'quantity-sink-pretrained/results/scores.json'
if f.exists():
 for k,scores in json.loads(f.read_text()).items():
  if k.endswith('aligned'):results[k]=summary(scores)
(root/'calibration.json').write_text(json.dumps(results,indent=2)+'\n')
for k,r in results.items():
 print(k,round(r['rank_fraction'],3),r['pass_all'],[p['counts'] for p in r['reference_trials']])
