"""Evaluate fixed real geometries with independently substituted object and background pixels."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from dense_motion.quantity_real_vote_exam import labels
from dense_motion.quantity_real_vote_fit import peaks
from dense_motion.quantity_removal_vote_exam import load
from dense_motion.quantity_real_insert_source import read


def paint(mask,color,phase):
    yy,xx=np.where(mask)
    x=(xx-xx.min())/max(1,np.ptp(xx))*2-1;y=(yy-yy.min())/max(1,np.ptp(yy))*2-1
    shading=3*np.sin(x*phase+y*3)-4*x-3*y
    return (color+shading[:,None]).clip(0,255).astype('u1')


@torch.inference_mode()
def run(data,out):
    exam=json.loads((out/'exam.json').read_text())
    if 'aligned' in exam['eligible']:raise ValueError('Proceed to the independent evaluation instead')
    r=exam['rendered']
    totals=[sum(f['correct'] for f in group if f['k']) for group in r]
    if not all(totals[i]-totals[i+1]>=8 for i in (0,2)):raise ValueError('Rendered-teaching contrast missed')
    torch.set_num_threads(1);nets=[load(out/'results'/f'{s}-aligned.pt') for s in (0,1)]
    manifest=json.loads((out.parent/'quantity-real-stock/verified-table-files.json').read_text());rows=[]
    for j,rec in enumerate(manifest):
        if rec['split']!='validation':continue
        paths=[data/p for p in rec['frames']]
        bg=np.array(Image.open(paths[0]).convert('RGB'));m0=labels(paths[0])
        ref=torch.tensor(read(paths[0])).permute(2,0,1)[None].float()/255
        for draw in (73621,29118):
            rng=np.random.default_rng(draw+j);materials={}
            for k,path in enumerate(paths[1:],1):
                real=np.array(Image.open(path).convert('RGB'));mask=labels(path)
                items=np.setdiff1d(np.unique(mask),np.unique(m0));assert len(items)==k
                fg=np.isin(mask,items);colored=real.copy()
                for item in items:
                    reg=mask==item
                    if int(item) not in materials:
                        if (len(materials)%3)==0:
                            col=bg[reg].mean(0)+rng.choice([-1.,1.])*rng.uniform(8,23)
                        else:col=rng.uniform(25,231,3)
                        materials[int(item)]=(col,rng.uniform(3,10))
                    colored[reg]=paint(reg,*materials[int(item)])
                images=[real,np.where(fg[:,:,None],real,bg),colored,np.where(fg[:,:,None],colored,bg)]
                snapshots=np.stack([np.array(Image.fromarray(im).resize((128,96),Image.Resampling.LANCZOS)) for im in images])
                assert np.array_equal(snapshots[0],read(path))
                x=torch.tensor(snapshots).permute(0,3,1,2).float()/255
                metrics=[]
                for net in nets:
                    scores=net(x,ref.expand_as(x)).numpy();result=[]
                    for score in scores:
                        pts=peaks(score);ids=[int(mask[2+20*y,2+20*x]) for y,x in pts]
                        valid=[q for q in ids if q in items];hit=len(set(valid))
                        result.append(dict(complete=len(ids)==hit==k,exact=len(ids)==k,hits=hit,
                                           duplicate=len(valid)-hit,background=len(ids)-len(valid)))
                    metrics.append(result)
                rows.append(dict(group=rec['group'],draw=draw,k=k,metrics=metrics))
                if j==next(v for v,t in enumerate(manifest) if t['split']=='validation') and draw==73621 and k==5:
                    np.savez_compressed(out/'appearance-example.npz',images=snapshots)
    summary={}
    for v in ('top','bottom'):
        summary[v]={}
        for draw in (73621,29118):
            rr=[r for r in rows if r['group'].split('/')[2]==v and r['draw']==draw]
            summary[v][draw]={key:np.sum([[[cell[key] for cell in arm] for arm in r['metrics']] for r in rr],axis=0).tolist()
                              for key in ('complete','exact','hits','duplicate','background')}
    (out/'appearance.json').write_text(json.dumps(dict(order=['photo','objects on empty','painted on photo','painted on empty'],summary=summary,rows=rows),separators=(',',':')))
    print({v:{i:r['complete'] for i,r in d.items()} for v,d in summary.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    run(a.data,a.out)
