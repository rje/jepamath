"""Score fixed camera continuations on original, trained, and novel camera poses."""
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import torch
from dense_motion.assembly_score import components
from dense_motion.appearance_lesson_score import count as appearance_counts,scores as patch_scores
from dense_motion.appearance_lesson_fit import model
from dense_motion.camera_exposure_fit import read,BindingModel,ARMS
from dense_motion.direction_curriculum_score import read_clips,batch_scores,tally
from dense_motion.common_motion_score import TOTALS,draws,describe
from dense_motion.connector_viewpoint import SETTINGS


def group(z,join):
    offset=pos=0;pred=[];errors=[]
    for ident,i,q,t,m,w,n,num in z['rows']:
        sel=slice(offset,offset+num);keys=z['key'][sel]
        assert (keys[:,:6]==[ident,i,q,t,m,w]).all()
        edges=keys[join[sel],-2:];total,parts=components(n,edges)
        anchors=z['anchor'][pos:pos+n];known=np.flatnonzero(anchors>=0)
        complete=len(known)==len(set(anchors[known]))==n==3;owners=[0,w//2,w//2+w%2]
        wrong=any(owners[anchors[a]]!=owners[anchors[b]] for a,b in edges if anchors[a]>=0 and anchors[b]>=0)
        split=not complete or any(owners[anchors[a]]==owners[anchors[b]] and parts[a]!=parts[b] for a in known for b in known)
        pred.append(total);errors.append((wrong,split))
        offset+=num;pos+=n
    assert offset==len(join) and pos==len(z['anchor'])
    return np.array(pred).reshape(64,4,2,2,4),np.array(errors).reshape(64,4,2,2,4,2)


def retention(home,s,mot,app,arm):
    prior=np.load(home/'assembly-lesson/retention-layouts.npz')
    effects={}
    for mode,n in product(('outward','inward','opposed'),(2,3)):
        _,blocks,x=read_clips(home/'binding-curves/held'/mode,False,s,n,417)
        truth=n+np.array(list(product((0,1),repeat=n))).sum(1)
        pred=tally(batch_scores(mot,x),blocks,n)
        before=(prior[f'{s}_observed_{mode}_{n}']==truth).all(1)
        effects[f'{s}_{arm}_motion_{mode}_{n}']=describe((pred==truth).all(1).astype(float)-before,draws(4,16,417633))
    bank=read(home/'connector-appearance/held',s);prior=np.load(home/'connector-appearance/final-layouts.npz')
    pred,_=appearance_counts(bank,patch_scores(app,bank['x'],'full')<.5)
    pred=pred.reshape(64,2,3,4)
    for q,pr in product((0,1),range(3)):
        before=(prior[f'held_{s}_{q}_{pr}_full']==TOTALS).all(1)
        effects[f'{s}_{arm}_appearance_{q}_{pr}']=describe((pred[:,q,pr]==TOTALS).all(1).astype(float)-before,draws(4,16,425633))
    return effects


def score(root,finished):
    systems={};records={};effects={};gates={};retained={}
    rd=draws(4,16,430733)
    for s in (0,1):
        z=read(root/'held',s);ids=z['ids'];assert len(set(ids))==len(ids)==64 and np.all(ids//1000000==430)
        if 'ids' in records:np.testing.assert_array_equal(records['ids'],ids)
        records['ids']=ids
        rows=z['rows'].reshape(64,4,2,2,4,8)
        for rank,i,q,j,w in np.ndindex(rows.shape[:5]):
            t,m=SETTINGS[j]
            assert (rows[rank,i,q,j,w,:6]==[ids[rank],i,q,t,m,w]).all()
        methods={'oracle':z['y']==0}
        for arm in (('start',*ARMS) if finished else ('start',)):
            mot=BindingModel('raw').eval();app=model().eval()
            if arm=='start':
                load=lambda name:torch.load(root/'start'/f'{s}-{name}.pt',map_location='cpu',weights_only=True)
                mot.load_state_dict(load('motion'));app.load_state_dict(load('appearance'))
            else:
                params=torch.load(root/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True)
                mot.load_state_dict(params['motion']);app.load_state_dict(params['appearance'])
                retained.update(retention(root.parent,s,mot,app,arm))
            a=batch_scores(mot,z['x'])<.5;b=patch_scores(app,z['patch'],'full')<.5
            methods.update({arm:a&b,arm+'_motion':a,arm+'_appearance':b})
        for name,mask in methods.items():
            counts,errors=group(z,mask)
            for i,q,j in product(range(4),(0,1),(0,1)):
                k=f'{s}_{i}_{q}_{j}_{name}';p=records[k]=counts[:,i,q,j];hit=p==TOTALS;trace=errors[:,i,q,j]
                units=[describe(p[:,b]-p[:,a]==1,rd) for a,b in ((0,1),(0,2),(1,3),(2,3))]
                v=systems[k]=dict(joint=describe(hit.all(1),rd),direct=describe(hit.mean(1),rd),units=units,
                                  false_join=describe(trace[:,:,0].mean(1),rd),split_or_unmapped=describe(trace[:,:,1].mean(1),rd))
                gates[k]=bool(v['joint'][0]>=.75 and v['direct'][0]>=.85 and all(u[0]>=.75 for u in units))
        if finished:
            for i in range(4):
                delta=[]
                for q,j in product((0,1),repeat=2):
                    k=f'{s}_{i}_{q}_{j}_'
                    def correct(a):return (records[k+a]==TOTALS).all(1).astype(float)
                    d=correct('mixed')-correct('reference');delta.append(d)
                    effects[k+'gain']=describe(d,rd)
                    effects[k+'versus_start']=describe(correct('mixed')-correct('start'),rd)
                    if i==0:gates[k+'retention']=bool(effects[k+'versus_start'][0]>=-.05)
                k=f'{s}_{i}_average_gain';effects[k]=describe(np.mean(delta,axis=0),rd)
                if i==1:gates[k]=bool(effects[k][0]>=.10 and effects[k][1]>0)
    tag='final' if finished else 'baseline'
    np.savez_compressed(root/f'{tag}-layouts.npz',**records)
    (root/f'{tag}-results.json').write_text(json.dumps(dict(systems=systems,effects=effects,gates=gates,retention=retained),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--finished',action='store_true')
    a=p.parse_args();score(a.root,a.finished)
