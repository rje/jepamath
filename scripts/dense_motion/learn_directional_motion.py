"""Disentangle training movement direction from observable pair-direction features."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dense_motion.passive_contact_fit import PassiveReader,save,verify

ARMS=('radial_old','radial_vector','mixed_old','mixed_vector')


def features(r):
    return np.column_stack((r['x'],r['direction']))


def indexed(film,contact,cuts,sign,k):
    from dense_motion.passive_contact_data import accepted_contacts
    s,q,t,d,w=k;r=film['rows'][k]
    y,use=accepted_contacts(film,contact,cuts,sign,s,q,w,r)
    seen={};duplicates=set()
    for i,ab in enumerate(r['start']):
        if ab.min()<0 or ab[0]==ab[1]:continue
        key=tuple(sorted(ab))
        if key in seen:duplicates.add(key)
        seen[key]=i
    return {k:(i,int(y[i]),int(1-r['y'][i])) for k,i in seen.items() if k not in duplicates and use[i]},int(use.sum())


def prepare(root,panel=509):
    from dense_motion.localized_probes import read
    home=root.parent;dest=root/'upload';dest.mkdir(exist_ok=True,parents=True)
    pilot=home/'contact-unscreened-507';held=home/'contact-unscreened-508'
    assert all(json.loads((held/'first-calibrated.json').read_text())['gates'].values())
    assert all(json.loads((held/'repeat.json').read_text())['gates'].values())
    cuts=json.loads((pilot/'first-cuts.json').read_text())['all']
    banks=[dict(xs=[],ys=[],lift=[],ids=[],offered=np.zeros(2,int)) for _ in range(2)]
    for c in range(4):
        for rank in range(24):
            ident=panel*1000000+c*200000+rank*1000;name=f'{ident}.pkl.gz'
            files=[home/f'passive-directions-{panel}-{a}'/name for a in ('radial','lateral')]
            cp=home/f'contact-training-{panel}'/name
            if not all(f.is_file() for f in files+[cp]):
                assert all(f.is_file() or f.with_name(f'{ident}.rejected').is_file() for f in files+[cp]);continue
            fa,fb=map(read,files);assert fa['starts']==fb['starts'] and fa['rows'].keys()==fb['rows'].keys()
            old=read(home/f'contact-passive-{panel}'/name);_,contact=read(cp);sign=(-1,1)[(rank+c)%2]
            for k,ra in fa['rows'].items():
                s,q,t,d,w=k;rb=fb['rows'][k];bank=banks[s]
                np.testing.assert_array_equal(ra['x'],old['rows'][k]['x'])
                aa,nr=indexed(fa,contact,cuts,sign,k);bb,nl=indexed(fb,contact,cuts,sign,k)
                bank['offered']+=[nr,nl]
                common=sorted(aa.keys()&bb.keys())
                if not common:continue
                ar,br=(np.array([d[key] for key in common]) for d in (aa,bb))
                np.testing.assert_array_equal(ar[:,1],br[:,1])
                bank['xs'].append(np.stack((features(ra)[ar[:,0]],features(rb)[br[:,0]]),1))
                bank['ys'].append(ar[:,1]);bank['lift'].append(np.stack((ar[:,2],br[:,2]),1))
                bank['ids'].extend([ident]*len(common))
    quality={}
    for s,bank in enumerate(banks):
        x=np.concatenate(bank['xs']);y=np.concatenate(bank['ys']).astype(np.float32);lift=np.concatenate(bank['lift'])
        ids=np.array(bank['ids']);unique=np.unique(ids);count=np.array([(ids==i).sum() for i in unique]);table=np.zeros((len(count),max(count)),np.int32)
        for j,i in enumerate(unique):table[j,:count[j]]=np.flatnonzero(ids==i)
        archive=torch.load(home/'contact-passive-509/results'/f'{s}-contact-8000.pt',map_location='cpu',weights_only=True)
        width=len(archive['center']);assert x.shape[2]==width+12 and np.isfinite(x).all()
        center=np.r_[archive['center'].numpy(),x[:,0,width:].mean(0)];scale=np.r_[archive['scale'].numpy(),x[:,0,width:].std(0).clip(.01)]
        counts=np.bincount(y.astype(int),minlength=2);agree=(y[:,None]==lift).mean(0)
        from dense_motion.directional_motion_diagnostic import quantile
        qualified=(y==1)&(x[:,0,-4:].sum(1)>=2)
        veto=quantile(x[qualified,0,-12:-8].max(1),ids[qualified])
        quality[s]=dict(veto=veto,layouts=len(unique),paired_rows=len(y),classes=counts.tolist(),before_alignment=bank['offered'].tolist(),lift_agreement=agree.tolist(),base_width=width,
                        qualified=bool(len(unique)>=90 and counts.min()>=100 and agree.min()>=.95))
        np.savez_compressed(dest/f'{s}.npz',x=x,y=y,table=table,count=count,center=center,scale=scale)
    (root/'quality.json').write_text(json.dumps(quality,indent=2)+'\n')
    if not all(q['qualified'] for q in quality.values()):raise RuntimeError('Training bank failed qualification')
    lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.glob('*.npz'))}
    (Path(__file__).with_name('directional-motion-lock.json') if panel==509 else root/'bank-lock.json').write_text(json.dumps(lock,indent=2)+'\n')


def train(root,out,*,lock='directional-motion-lock.json',arms=ARMS):
    verify(root,lock);out.mkdir(exist_ok=True,parents=True)
    for s in (0,1):
        with np.load(root/f'{s}.npz') as z:
            x=torch.from_numpy(z['x']).cuda();y=torch.from_numpy(z['y']).cuda();count=z['count'];table=z['table']
            center=torch.from_numpy(z['center']).cuda();scale=torch.from_numpy(z['scale']).cuda()
        for j,arm in enumerate(arms):
            path=out/f'{s}-{arm}-8000.pt'
            if path.exists():continue
            torch.manual_seed(517100+s);rng=np.random.default_rng(517201+s)
            net=PassiveReader(len(center)).cuda();net.center.copy_(center);net.scale.copy_(scale)
            opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            for step in range(1,8001):
                layout=rng.integers(len(count),size=96);indices=table[layout,rng.integers(count[layout])]
                direction=rng.permutation(np.repeat([0,1],48))
                if arm.startswith('radial'):direction[:]=0
                batch=x[indices,direction]
                if arm.endswith('old'):batch[:,-12:]=center[-12:]
                logits=net(batch);loss=nn.functional.binary_cross_entropy_with_logits(logits,y[indices])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%1000==0:
                    assert torch.isfinite(loss)
                    print('directional_step',(s*len(arms)+j)*8000+step,s,arm,float(loss.detach()),flush=True)
            save(path,net.state_dict())


def frozen_readers(root,weights):
    from dense_motion.passive_contact_score import load_reader
    home=root.parent;models={}
    for s,cut in enumerate((2.,1.)):
        net=load_reader(home/'passive-scale-513/results'/f'{s}-288-8000.pt')
        models[s,'calibrated']=lambda x,net=net,cut=cut:net(x[:,:-12])-cut
        limit=json.loads((root/'quality.json').read_text())[str(s)]['veto']
        def with_veto(x,net=net,cut=cut,limit=limit):
            pred=net(x[:,:-12])-cut
            use=(x[:,-4:].sum(1)>=2)&(x[:,-12:-8].amax(1)>limit)
            return pred.masked_fill(use,-100.)
        models[s,'motion_veto']=with_veto
        for a in ARMS:
            net=load_reader(weights/f'{s}-{a}-8000.pt')
            if a.endswith('old'):
                models[s,a]=lambda x,net=net:net(torch.cat((x[:,:-12],net.center[-12:].expand(len(x),12)),1))
            else:models[s,a]=net
    return models


def assess(root,weights):
    from dense_motion.passive_contact_score import evaluate
    home=root.parent;models=frozen_readers(root,weights)
    names=(*ARMS,'calibrated','motion_veto');results={};comp={}
    for regime in ('radial','lateral'):
        dest=root/regime;dest.mkdir(exist_ok=True)
        scores,data,known,failed,iv=evaluate(home/f'passive-directions-517-{regime}',models,names,517,dest,input_features=features)
        results[regime]=dict(verified=sum(known),failures=[p.stem for p in failed],systems=scores)
        for s,q in np.ndindex(2,2):
            k=f'{s}_{q}_'
            for a,b in [('mixed_vector','mixed_old'),('mixed_vector','radial_vector'),('mixed_old','radial_old'),('radial_vector','radial_old'),('mixed_vector','calibrated'),('motion_veto','calibrated')]:
                d=np.array(data[k+a])[:,0]-np.array(data[k+b])[:,0]
                comp[f'{regime}_{k}{a}_minus_{b}']=iv(d)
    from dense_motion.localized_probes import read
    first=home/'passive-directions-517-radial';second=home/'passive-directions-517-lateral'
    both=0
    for left in first.glob('517*.pkl.gz'):
        right=second/left.name
        if not right.exists():
            assert (second/(left.name.split('.')[0]+'.rejected')).exists()
            continue
        a,b=read(left),read(right)
        assert a['starts']==b['starts'] and a['rows'].keys()==b['rows'].keys()
        for key,r in a['rows'].items():
            other=b['rows'][key]['tr']
            if min(r['tr'].min(),other.min())>=0:np.testing.assert_array_equal(r['tr'],other)
        both+=1
    eligible=all(r['verified']>=.95*64 for r in results.values())
    absolute={name:bool(eligible and min(results[m]['systems'][f'{s}_{q}_{name}']['complete'][0]
              for m in results for s,q in np.ndindex(2,2))>=.75) for name in names}
    tests={}
    for b in ('mixed_old','radial_vector'):
        tests[b]=all(eligible and comp[f'lateral_{s}_1_mixed_vector_minus_{b}'][0]>=6/64
                     and comp[f'lateral_{s}_1_mixed_vector_minus_{b}'][1]>0
                     and comp[f'radial_{s}_1_mixed_vector_minus_{b}'][0]>=-3/64 for s in (0,1))
    (root/'final.json').write_text(json.dumps(dict(results=results,contrasts=comp,matched_starts=both,absolute=absolute,component_tests=tests),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','train','assess']);p.add_argument('root',type=Path);p.add_argument('extra',type=Path,nargs='?');a=p.parse_args()
    if a.mode=='prepare':prepare(a.root)
    elif a.mode=='train':train(a.root,a.extra)
    else:assess(a.root,a.extra)
