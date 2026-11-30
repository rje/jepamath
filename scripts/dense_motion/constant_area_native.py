"""Apply frozen clean-display relations to fully observed native RGB tracks."""
import argparse,json
from pathlib import Path
import numpy as np
import torch

from dense_motion.constant_area_lessons import describe_vectors
from dense_motion.constant_area_fit import ARMS,PairReader
from dense_motion.group_consistency import correct
from dense_motion.learn_directional_motion import features
from dense_motion.localized_probes import read
from dense_motion.passive_contact_score import load_reader


def encode(current,other,i,j):
    select=current['ok'][i].all(1)&other['ok'][j].all(1)
    i=i[select];j=j[select]
    if not len(i):return i,np.empty((0,17),np.float32),np.empty((0,17),np.float32),np.empty(0)
    rev=(abs(current['pos'][i]-other['pos'][j,::-1])<.0001).all((1,2))
    a=current['native_xy'][i];b=other['native_xy'][j].copy();b[rev]=b[rev,:,::-1]
    np.testing.assert_allclose(a[:,0],b[:,0],atol=.00015)
    xy=np.rint(2*np.stack((a,b))).astype(float)
    vec=xy[:,:,:,0]-xy[:,:,:,1];usable=np.linalg.norm(vec[0,:,0],axis=-1)>0
    if not usable.any():return i[usable],np.empty((0,17),np.float32),np.empty((0,17),np.float32),np.empty(0)
    v=vec[:,usable].transpose(0,2,1,3)[:,None]
    x,dist,score=describe_vectors(v)
    return i[usable],x[0],dist[0],score[0]


@torch.inference_mode()
def assess(root):
    home=root.parent;clean=home/'constant-area-learning'
    primary=json.loads((clean/'534-score.json').read_text());candidate=1 if primary['qualifies'] else 4
    assert candidate==1 or all(v['complete'][3]>=48 for v in primary['systems'].values())
    threshold=json.loads((clean/'quality.json').read_text())['threshold'];nets={}
    for s in (0,1):
        nets[s,'native']=load_reader(home/'additional-removal-lessons/results'/f'{s}-extra-8000.pt')
        for name in ARMS:
            net=PairReader();net.load_state_dict(torch.load(clean/'results'/f'{s}-{name}.pt',map_location='cpu',weights_only=True));nets[s,name]=net.eval()
    arr=np.zeros((64,2,2,2,5),bool);cov=np.zeros((2,2,2,2),int);verified=np.zeros(2,int);matched=0
    for k in range(64):
        cell,rank=divmod(k,16);ident=534000000+cell*200000+rank*1000;banks=[]
        for m,motion in enumerate(('radial','lateral')):
            p=home/f'native-transfer-534-{motion}'/f'{ident}.pkl.gz'
            if not p.exists():
                assert p.with_name(f'{ident}.rejected').exists();banks.append(None);continue
            bank=read(p);rows=bank['rows']
            if any((v['tr']<0).any() or not np.array_equal(v['tr'],rows[s,1-q,t,d,w]['tr']) for (s,q,t,d,w),v in rows.items()):
                banks.append(None);continue
            banks.append(bank);verified[m]+=1;arr[k,m]=True
            for (s,q,t,d,w),v in rows.items():
                raw=nets[s,'native'](torch.from_numpy(features(v))).numpy()>0
                ix,x,dist,score=v['clean_transfer'];cov[m,s,q]+=[len(ix),len(raw)]
                answers=[raw]
                for name in (*ARMS,'threshold'):
                    alt=raw.copy()
                    if len(ix):
                        alt[ix]=score<=threshold if name=='threshold' else nets[s,name](torch.from_numpy(dist if name=='distance' else x)).numpy()>0
                    answers.append(alt)
                arr[k,m,s,q]&=[correct(v,edge) for edge in answers]
        if all(v is not None for v in banks):
            a,b=banks;assert a['starts']==b['starts'] and a['scale_choices']==b['scale_choices'] and a['rows'].keys()==b['rows'].keys()
            for j in a['pixels']:np.testing.assert_array_equal(a['pixels'][j],b['pixels'][j])
            for j,v in a['rows'].items():np.testing.assert_array_equal(v['tr'],b['rows'][j]['tr'])
            matched+=1
    practical=matched>=61 and min(verified)>=61 and (cov[:,:,:,0]>=.7*cov[:,:,:,1]).all()
    bs=np.random.default_rng(534).integers(64,size=(10000,64));results={}
    for m,s,q in np.ndindex(2,2,2):
        v=arr[:,m,s,q].astype(int);z=dict(complete=v.sum(0).tolist(),coverage=cov[m,s,q].tolist())
        for j,name in ((0,'native'),(2,'distance')):
            diff=v[:,candidate]-v[:,j];z['vs_'+name]=[int(diff.sum()),*np.quantile(diff[bs].sum(1),[.025,.975]).tolist()]
        if m==q==1:practical &= min(z['vs_native'][0],z['vs_distance'][0])>=6 and z['vs_native'][1]>0
        if (m,q) in ((0,1),(1,0)):practical &= z['vs_native'][0]>=-3
        results[f'{m}_{s}_{q}']=z
    absolute=bool((arr[:,:,:,:,candidate].sum(0)>=48).all())
    return dict(panel=534,verified=verified.tolist(),matched=matched,order=['native',*ARMS,'threshold'],candidate=candidate,
                systems=results,practical=bool(practical),absolute=absolute,qualifies=bool(practical and absolute))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    (a.root/'final.json').write_text(json.dumps(assess(a.root),indent=2)+'\n')
