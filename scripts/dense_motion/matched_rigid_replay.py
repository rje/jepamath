"""Compare weak motion with the single, filmed rigid replay of its common starting pose."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.localized_probes import read,source,LocalCenter
from dense_motion.two_weak_probes import load_movies,score,ranges,pair_up,components


def matched_reference(a,b,vector=False):
    one,valid=ranges(a['dist'],a['ok'])
    result=one.copy();links=np.full(len(one),-1,int)
    if len(one) and len(b['pair']):
        match=np.zeros((len(one),len(b['pair'])),bool)
        for d in (1,-1):
            match|=(abs(a['pos'][:,None]-b['pos'][None,:,::d])<.0001).all((2,3))
        match&=a['ok'][:,0,None]&b['ok'][None,:,0]
        match&=(match.sum(0)==1)[None]&(match.sum(1)==1)[:,None]
        i,j=np.where(match)
        vis=a['ok'][i]&b['ok'][j];enough=vis.sum(1)>=3
        if vector:
            forward=(abs(a['pos'][i]-b['pos'][j])<.0001).all((1,2))
            reverse=(abs(a['pos'][i]-b['pos'][j,::-1])<.0001).all((1,2))
            assert (forward^reverse).all()
            av=a['vector'][i];bv=b['vector'][j]*np.where(forward,1.,-1.)[:,None,None]
            residual=av-bv
            change=np.linalg.norm(residual-residual[:,:1],axis=-1)
        else:
            delta=a['dist'][i]-b['dist'][j];change=abs(delta-delta[:,0,None])
        result[i[enough]]=np.where(vis,change,-np.inf).max(1)[enough]
        links[i[enough]]=j[enough]
    return one,result,valid,links


@torch.inference_mode()
def run(root,geometry=False,reference=False):
    cache=root.parent/'localized-probes'
    identity_root=root.parent/'matched-rigid-replay'
    identity={k:v for c in range(4) for k,v in json.loads((identity_root/f'identity-{c}.json').read_text()).items()}
    assert len(identity)==32 and all(len(obs)==4 and all(row[2]==0 for row in obs) for obs in identity.values())
    ck=root.parent/'precise-centers-505/results';models=[]
    for s in (0,1):
        net=LocalCenter()
        net.load_state_dict(torch.load(ck/f'{s}-fractional-8000.pt',map_location='cpu',weights_only=True))
        models.append(net.eval())
    panels=load_movies(source(cache,501),501)
    audit=dict(load_movies(root.parent/'rigid-track-tails',501))
    for ident,rows in panels:
        z=read(cache/f'{ident}.pkl.gz');points=z['origin'].astype(float)
        for s in (0,1):
            take=np.flatnonzero(z['seed']==s)
            for batch in np.array_split(take,(len(take)+255)//256):
                points[batch]+=models[s](torch.from_numpy(z['x'][batch])).numpy()
        if reference:
            points=np.where(np.isfinite(z['actual']),z['actual'],points)
        by={}
        for k,v in z['rows'].items():
            ind=v['indices'];xy=np.where((ind>=0)[...,None],points[ind],v['native'])
            relative=xy[:,:,0]-xy[:,:,1]
            by[k]=dict(v,vector=relative,dist=np.linalg.norm(relative,axis=-1))
        for k,v in rows.items():
            s,q,j,t,d,w=k
            a=by[k];refkey=(s,q,0,t,0,0)
            single,other,ok,links=matched_reference(a,by[refkey])
            one,valid,opp,match=pair_up(a,by[s,q,j,1-t,0,w])
            np.testing.assert_array_equal(ok,v['valid']);np.testing.assert_array_equal(ok,valid)
            np.testing.assert_allclose(single,one);np.testing.assert_array_equal(match,v['match'])
            good=links>=0;stable=np.zeros(len(links),bool)
            stable[good]=audit[ident][k]['stable'][good]&audit[ident][refkey]['stable'][links[good]]
            v['single']=single
            v['arms']={'opposite':(opp,match,audit[ident][k]['both_stable']),'rigid':(other,good,stable)}
            if geometry:
                _,value,_,vlinks=matched_reference(a,by[refkey],vector=True)
                np.testing.assert_array_equal(links,vlinks)
                v['arms']['vector']=(value,good,stable)
    original=json.loads((root.parent/'directed-separation/final.json').read_text())['thresholds']['range']
    compare={};cuts={}
    for mode in (('opposite','rigid','vector') if geometry else ('opposite','rigid')):
        folds=[]
        for c in (0,1,2,3,None):
            values=[[],[]];single_values=[[],[]]
            for ident,rows in panels:
                if (ident-501000000)//200000==c:continue
                for k,v in rows.items():
                    s,q,j,t,d,w=k
                    if reference:
                        negative=(v['known']&~v['target']&(v['y']==0)) if j else np.ones(len(v['y']),bool)
                        single_values[s].extend(v['single'][negative&v['valid']&audit[ident][k]['stable']])
                    if not j:continue
                    # Use exactly the same qualified negative candidate set for both paired calibrations.
                    ok=v['known']&~v['target']&(v['y']==0)
                    for _,match,stable in v['arms'].values():ok&=match&stable
                    values[s].extend(v['arms'][mode][0][ok])
            anchor=original['folds'][c] if c is not None else original['locked']
            folds.append({str(s):[float(np.quantile(single_values[s],.95,method='higher')) if reference else anchor[str(s)][0],float(np.quantile(vals,.95,method='higher'))] for s,vals in enumerate(values)})
        cuts[mode]=folds
        for _,rows in panels:
            for v in rows.values():v['paired'],v['match'],_=v['arms'][mode]
        dest=root/mode;dest.mkdir(exist_ok=True);score(dest,501,panels,folds[:4])
        counts={}
        for ident,rows in panels:
            cell=(ident-501000000)//200000;all_ok={}
            for (s,q,j,t,d,w),v in rows.items():
                if not j:continue
                lo,hi=folds[cell][str(s)]
                veto=np.where(v['match'],v['paired']>hi,v['valid']&(v['single']>lo))
                group_count=components(v['n'],v['pair'][(v['app']<.5)&~veto])[0]
                key=f'{s}_{q}';all_ok[key]=all_ok.get(key,True) and bool((v['tr']>=0).all() and group_count==len(set(v['tr'])))
            for key,val in all_ok.items():counts[key]=counts.get(key,0)+int(val)
        compare[mode]=dict(score=json.loads((dest/'final.json').read_text()),count_only=counts)
    previous=json.loads((root.parent/'directed-separation/range/final.json').read_text());gates={}
    for s in (0,1):
        passed=True
        for q in (0,1):
            k=f'{s}_{q}_two';new=compare['vector' if geometry else 'rigid']['score'];signal=new['signals'][k]
            for control in ([compare['rigid']['score'],compare['opposite']['score']] if geometry and q else [compare['opposite']['score']] if geometry else [previous,compare['opposite']['score']]):
                gain=round(32*(new['systems'][k]['joint'][0]-control['systems'][k]['joint'][0]))
                passed &= gain>=(3 if q else -1)
            passed &= signal[1]/signal[0]>=.85
        gates[s]=passed
    (root/'final.json').write_text(json.dumps(dict(gates=gates,cuts=cuts,results=compare),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--geometry',action='store_true');p.add_argument('--reference',action='store_true')
    args=p.parse_args();args.root.mkdir(exist_ok=True);run(args.root,args.geometry,args.reference)
