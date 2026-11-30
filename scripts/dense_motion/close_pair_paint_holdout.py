"""Matched six-paint endpoint observations for independent detector transfer."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from dense_motion.color_permutation_detection import PAINTS,build,window,Reject
from dense_motion.close_pair_paint_data import HELD


def pack(root,c):
    colors=dict(PAINTS,teal=(*HELD[2],1.),coral=(*HELD[3],1.))
    ids=[];frames=[];truth=[];empty=[];keep=[];bad=Counter()
    for rank in range(16):
        for at in range(1800):
            ident=450000000+c*200000+rank*1000+(at//1000)*65000+at%1000
            try:
                scenes=[build(ident,c,rank,direction=1,balanced=True,all_poses=True,paint_override=p) for p in colors.values()]
                break
            except Reject as ex:bad[str(ex)]+=1
        else:raise RuntimeError((c,rank,bad))
        ids.append(ident)
        frames.append([z['movies3'][-1,[0,4]] for z in scenes])
        truth.append([z['all_physical3'][-1,[0,4]] for z in scenes])
        empty.append(scenes[0]['empty']);keep.append(window(scenes[0]))
        for z in scenes:np.testing.assert_array_equal(z['empty'],empty[-1])
        print(c,rank,ident,sum(bad.values()),flush=True)
    np.savez_compressed(root/'held'/f'{c}.npz',ids=ids,paints=list(colors),frames=frames,truth=truth,empty=empty,keep=keep)
    (root/f'held-{c}.json').write_text(json.dumps(dict(ids=ids,rejected=bad))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cell',type=int)
    a=p.parse_args();pack(a.root,a.cell)
