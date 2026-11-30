"""Check actual count reads under exact observed area and perimeter ties on single releases."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.appearance_lesson_fit import model
from dense_motion.connector_coat_score import scores
from dense_motion.direct_connection_held import components
from dense_motion.marked_lift import render
from dense_motion.repaint_center_data import settings,coatings


@torch.inference_mode()
def collect(root,c):
    bank=root.parent/'visible-counts-491'
    files=sorted(bank.glob(f'491{2*c}*.npz'));assert len(files)==32
    nets=[]
    for s in (0,1):
        net=model().eval();net.load_state_dict(torch.load(root.parent/'direct-connection-489/results'/f'{s}-colift-8000.pt',map_location='cpu',weights_only=True));nets.append(net)
    rows=[];materials=[]
    for rank,file in enumerate(files):
        ident=int(file.stem);n=3+(rank//4+c)%2;paint=settings(c+101,rank,n,True)
        with np.load(file) as z:
            for q,coat in enumerate(coatings(ident,c,rank,True)):
                film=render(ident,c,rank,n,paint,coat)
                materials.append(float(np.ptp(film['area'])))
                fg=abs(film['movies'].astype(np.int16)-film['empty']).max(-1)>10
                area=fg.sum((-2,-1))
                pad=np.pad(fg,((0,0),(0,0),(1,1),(1,1)))
                per=(pad[...,1:,:]!=pad[...,:-1,:]).sum((-2,-1))+(pad[...,:,1:]!=pad[...,:,:-1]).sum((-2,-1))
                for s,net in enumerate(nets):
                    for d in (0,1):
                        entries=[]
                        for w in range(len(area)):
                            key=f'{s}_{q}_{d}_{w}_'
                            entries.append({k:z[key+k] for k in ('rgb','avail','pair','ov','truth')})
                        raw=np.concatenate([r['rgb'] for r in entries]);av=np.concatenate([r['avail'] for r in entries]);prob=np.zeros(av.shape)
                        if av.any():prob[av]=np.clip(scores(net,raw[av],'full'),1/(1+np.exp(12)),1/(1+np.exp(-12)))
                        votes=(prob[:,0]<.5,prob.sum(1)/av.sum(1)<.5);pred=[];truth=[];off=0
                        for r in entries:
                            end=off+len(r['pair']);pred.append([components(len(r['ov']),r['pair'][v[off:end]])[0] for v in votes]);off=end
                            truth.append(len(set(r['truth'])) if np.all(r['truth']>=0) else -1)
                        for w in range(len(area)):
                            for b in range(n-1):
                                w2=w|(1<<b)
                                if w2==w:continue
                                assert truth[w2]==truth[w]+1 and truth[w]>=1
                                da=area[w2]-area[w];dp=per[w2]-per[w]
                                flags=[da[4*d]==0,da[4*d]==dp[4*d]==0,np.all(da==0),np.all(da==0)&np.all(dp==0),np.all(da<=0)]
                                rows.append([ident,s,q,d,w,w2,*flags,truth[w],truth[w2],*pred[w],*pred[w2]])
        print(c,rank,ident,flush=True)
    np.savez_compressed(root/f'{c}.npz',rows=rows,material_range=materials)


def summarize(root):
    files=[np.load(root/f'{c}.npz') for c in range(4)]
    a=np.concatenate([z['rows'] for z in files]);ids=np.unique(a[:,0]);assert len(ids)==128
    output={}
    for s,q in np.ndindex(2,2):
        v=a[(a[:,1]==s)&(a[:,2]==q)]
        for name,col,single in [('all_single',None,True),('pose_area',6,True),('pose_area_perimeter',7,True),('all_pooled',None,False),('five_areas',8,False),('five_areas_perimeters',9,False),('five_areas_nonincreasing',10,False)]:
            sel=v if single else v[v[:,3]==0]
            if col is not None:sel=sel[sel[:,col]==1]
            ix=13 if single else 14
            yes=(sel[:,ix]==sel[:,11])&(sel[:,ix+2]==sel[:,12]);rise=sel[:,ix+2]-sel[:,ix]==1
            layouts=np.unique(sel[:,0])
            result=dict(comparisons=len(sel),layouts=len(layouts),both_correct=int(yes.sum()),rise_by_one=int(rise.sum()))
            if len(layouts):
                rate=np.array([[yes[sel[:,0]==i].mean(),rise[sel[:,0]==i].mean()] for i in layouts]);rd=np.random.default_rng(491106).integers(len(layouts),size=(10000,len(layouts)))
                result.update(layout_rates=rate.mean(0).tolist(),intervals=np.quantile(rate[rd].mean(1),[.025,.975],axis=0).T.tolist())
            output[f'{s}_{q}_{name}']=result
    (root/'final.json').write_text(json.dumps(dict(layouts=128,max_physical_area_range=float(max(z['material_range'].max() for z in files)),scores=output),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);a=p.parse_args()
    if a.cell is None:summarize(a.root)
    else:collect(a.root,a.cell)
