from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,numpy as np,torch
from torch.nn.utils.rnn import pad_sequence
from dense_motion.quantity_card_binding import load,credit
from dense_motion.quantity_pairing_replay import readers
from dense_motion.shared_ownership_predict import predict
from dense_motion.repaint_folded_predict import regions
from dense_motion.original_count_transfer import assess
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features
from metric_geometry.score import vectors

@torch.inference_mode()
def extract(args):
    root,p=args;home=root.parent;torch.set_num_threads(1);out=root/'vectors'/p.name
    if out.exists():return
    with np.load(p) as z:
        frames=z['frames'];reason=z['reason'];info={k:z[k] for k in ('empty','box','hopper','ring')}
    keep=info['box'].repeat(8,0).repeat(8,1)&~info['hopper']
    emb=np.zeros((6,3,2,32));one=[]
    for s in (0,1):
        nets,final,heads=readers(home,s)
        grid,_=scene_partitions(frames[:,:,0].reshape(-1,128,128,3),info,nets,final);groups=[]
        for i,j in np.ndindex(6,3):
            if reason[i]:
                groups.append(np.empty((0,128,128),bool));continue
            clip=frames[i,j];im=clip[0]
            ans=predict(home/'shared-ownership',clip,info['empty'],keep,s)[0]
            mask,_=regions(home,clip,info['empty'],keep,s);ids=np.asarray(ans['region_groups'])
            groups.append(np.asarray([mask[0][ids==g].any(0) for g in np.unique(ids)]).reshape(-1,128,128))
            if i//2==0 and j==0:one.append([s,int(assess(im,info['empty'],keep,ans,1)[0])])
        rows=region_features(grid,groups);length=torch.tensor([len(v) for v in rows])
        x=pad_sequence(rows,batch_first=True);mask=torch.arange(x.shape[1])<length[:,None]
        emb[:,:,s]=vectors(heads[2],(x,mask)).numpy().reshape(6,3,32)
    tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,emb=emb,one=one,valid=reason=='');tmp.replace(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);a=parser.parse_args();root=a.root.resolve();home=root.parent
    assert json.loads((root/'admission.json').read_text())['adequate']
    (root/'vectors').mkdir(exist_ok=True);paths=sorted((root/'films').glob('*.npz'))
    with ProcessPoolExecutor(4) as pool:list(pool.map(extract,[(root,p) for p in paths]))
    ids,d=load(home/'quantity-sign-held-demos')
    lessons=json.loads((home/'quantity-sign-confirmation/assignments.json').read_text())
    sums=np.zeros((4,2));den=np.zeros(4,int);hits=np.zeros(2);total=np.zeros(2)
    for p in paths:
        with np.load(root/'vectors'/p.name) as z:
            emb,valid,one=z['emb'],z['valid'],z['one']
        for s,v in one:hits[s]+=v;total[s]+=1
        for row in lessons:
            a,b=[np.flatnonzero(ids==row[k])[0] for k in ('first','second')]
            if (ids[a]%1000000)//10000==(int(p.stem)%1000000)//10000:continue
            rank=row['rank'];mem=(d[a,rank::2,0,:,2]+d[b,rank::2,0,:,2])/2
            for i in np.flatnonzero(valid):
                for j in range(3):
                    n=i//2+1+j
                    if n<2:continue
                    scores=credit(((mem-emb[i,j])**2).sum(-1),0)
                    sums[n-2]+=scores[n-2];den[n-2]+=1
    rate=sums/den[:,None]
    (root/'retrieval.json').write_text(json.dumps(dict(qualified=bool((rate>=.8).all()),accuracy=rate.tolist(),decisions=den.tolist(),one_groups=hits.astype(int).tolist(),one_total=total.astype(int).tolist()),indent=2)+'\n')
