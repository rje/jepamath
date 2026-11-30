"""Pair the same native edge across a one-join change before component counting."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.chain_length_score import read,model,BindingModel,batch_scores,patch_scores,draws,describe
from dense_motion.rigid_distance import variation


def conditional(values,valid,rd):
    numer=np.where(valid,values,0.).sum((1,2))
    denom=valid.sum((1,2))
    if denom.sum()==0:return None
    n=numer[rd].sum(1);d=denom[rd].sum(1)
    return [float(numer.sum()/denom.sum()),*np.quantile(n[d>0]/d[d>0],[.025,.975]).tolist()]


def trace(root,arm):
    turn=root.parent/'turn-nudge';rd=draws(4,16,441453);out={};rec={}
    lock=json.loads((root.parent/'approaching-caps/distance-lock.json').read_text())
    for s in (0,1):
        bank=read(root/'held',s);ids=bank['ids'];idx={v:i for i,v in enumerate(ids)};assert len(idx)==64
        folder,file=('start','mixed') if arm=='start' else ('results','both')
        w=torch.load(turn/folder/f'{s}-{file}.pt',map_location='cpu',weights_only=True)
        m=BindingModel('raw').eval();a=model().eval();m.load_state_dict(w['motion']);a.load_state_dict(w['appearance'])
        motion=batch_scores(m,bank['x']);appearance=patch_scores(a,bank['patch'],'full')
        pred=dict(motion=motion,appearance=appearance,combined=np.maximum(motion,appearance),distance=variation(bank['x']))
        edge_idx=np.full((64,2,5,8,3),-1,int);offset=0
        for j,(ident,q,setting,world,n,k,_) in enumerate(bank['rows']):
            # Cap queries resolve native region indices. Membership only enters the audit.
            anchors=bank['anchors'][j];pairs={tuple(p):offset+i for i,p in enumerate(bank['pair'][offset:offset+k])}
            for edge,parent in enumerate((0,1,1 if setting in (2,3) else 2)):
                p=sorted((anchors[parent],anchors[edge+1]))
                pos=pairs.get(tuple(p),-1)
                if pos>=0:
                    assert bank['y'][pos]==((world>>(2-edge))&1)
                    edge_idx[idx[ident],q,setting,world,edge]=pos
            offset+=k
        assert offset==len(motion)
        for q,setting in product((0,1),range(5)):
            by_edge=edge_idx[:,q,setting];rows=[];opens=[]
            for edge in range(3):
                bit=1<<(2-edge);low=np.array([w for w in range(8) if not w&bit]);high=low+bit
                rows.append(by_edge[:,low,edge]);opens.append(by_edge[:,high,edge])
            ix0,ix1=np.stack(rows,axis=1),np.stack(opens,axis=1)
            available=(ix0>=0)&(ix1>=0)
            for name,p in pred.items():
                lo=p[ix0];hi=p[ix1];valid=available&np.isfinite(lo)&np.isfinite(hi)
                threshold=lock[str(s)]['threshold'] if name=='distance' else .5
                both=(lo<=threshold)&(hi>threshold) if name=='distance' else (lo<threshold)&(hi>=threshold)
                order=(hi>lo).astype(float)+.5*(hi==lo)
                key=f'{s}_{q}_{setting}_{name}';out[key]=dict(coverage=describe(valid.mean((1,2)),rd),
                    ordered=conditional(order,valid,rd),both=conditional(both,valid,rd),
                    open_score=conditional(hi,valid,rd),closed_score=conditional(lo,valid,rd))
                rec[key]=np.stack([np.where(valid,lo,np.nan),np.where(valid,hi,np.nan)],axis=-1)
    np.savez_compressed(root/f'{arm}-toggle-layouts.npz',**rec)
    (root/f'{arm}-toggle.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('arm',choices=('start','both'))
    a=p.parse_args();trace(a.root,a.arm)
