"""Verify complete RGB-derived teaching sets on two locked physical-scene simulations."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from dense_motion.quantity_pulse_movies import backgrounds,movie,assess


def run(package,out):
    out.mkdir(exist_ok=True,parents=True);bgs=backgrounds(package);draws=[]
    for draw,seed in enumerate((23143,71408)):
        rng=np.random.default_rng(seed);rows=[]
        for i,k in enumerate([6+j%5 for j in range(30)]+[0]*6+[1,2,3,4,5]*2):
            clip,empty,ids,order=movie(rng,bgs,k)
            row=assess(clip,empty,ids,order);rows.append(row)
            if i in (3,30,36):
                ims=[Image.fromarray(f).resize((384,288),Image.Resampling.NEAREST) for f in clip]
                ims[0].save(out/f'draw-{draw}-stock-{k}.gif',save_all=True,append_images=ims[1:],duration=410,loop=0)
                poster=ims[0].copy();d=ImageDraw.Draw(poster)
                for y,x in row['points']:d.ellipse((12*x-6,12*y-6,12*x+6,12*y+6),outline='yellow',width=2)
                poster.save(out/f'draw-{draw}-stock-{k}.png')
        def group(part):return [sum(r['complete'] for r in part),len(part)]
        crowded=rows[:30]
        scores=dict(crowded=group(crowded),contact=group([r for r in crowded if r['touch']]),
                    repeats=group([r for r in rows if r['repeated']]),empty=group(rows[30:36]),sparse=group(rows[36:]))
        draws.append(dict(seed=seed,scores=scores,rows=rows))
    ok=all(d['scores']['crowded'][0]>=27 and d['scores']['empty'][0]==6 and d['scores']['contact'][1]>0 for d in draws)
    # A repeated pulse must not add another mark. Count duplicate target IDs separately.
    duplicate=sum(len([x for x in r['ids'] if x])!=len(set(r['ids'])-{0}) for d in draws for r in d['rows'])
    ok=ok and duplicate==0
    report=dict(qualified=ok,duplicate_scenes=duplicate,draws=draws)
    (out/'source.json').write_text(json.dumps(report,indent=2))
    print(ok,duplicate,[d['scores'] for d in draws])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('package',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    run(a.package,a.out)
