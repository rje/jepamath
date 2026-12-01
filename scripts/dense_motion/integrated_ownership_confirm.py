"""Independently test eligible frozen ownership readers on the preregistered three panels."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from dense_motion.integrated_confirm_mixed import film
from dense_motion.integrated_ownership_pack import observe_evidence
from dense_motion.integrated_ownership_fit import ARMS,predict_logits as retained_logits
from dense_motion.shared_ownership_fit import partition
from dense_motion.repaint_folded_predict import predict_tracked
from dense_motion.repaint_folded_teaching import stage as folded
from dense_motion.repaint_folded_transfer import load_rows
from dense_motion.connector_coat_data import label_graph
from dense_motion.shared_ownership_pack import clips
from dense_motion.original_count_transfer import stage as cylinders
from dense_motion.three_cap_assembly import Reject


def mixed_source(folder,c,k):
    torch.set_num_threads(1);ident=664000000+10000*c+k
    p=folder/f'{ident}.npz';bad=p.with_suffix('.rejected')
    if p.exists() or bad.exists():return
    try:data=film(ident,c,k)
    except Reject as exc:bad.write_text(str(exc));return
    tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);tmp.replace(p)


def mixed_movies(path):
    with np.load(path) as z:
        im,ids,empty,keep=(z[k] for k in ('clips','owners','empty','keep'))
        for a,w in np.ndindex(im.shape[:2]):
            yield (a,w,-1,-1),im[a,w],empty,keep,ids[a,w],2+w.bit_count()


def score(root,f,path,complete_units=False):
    torch.set_num_threads(1);home=root.parent
    if complete_units:
        from dense_motion.complete_unit_fit import ARMS as arms,predict_logits
        integrated=home/'complete-ownership'
    else:arms=ARMS;predict_logits=retained_logits;integrated=home/'integrated-ownership'
    out=root/'scored'/f/(path.stem+'.npz')
    if out.exists():return
    if f=='folded668':
        rows=load_rows(root/'668'/(path.stem+'.pkl.gz'));sizes=(2,2,2,8)
    elif f=='mixed':
        with np.load(path) as z:sizes=(2,2**(int(z['parts'])-1))
    else:sizes=(8,2)
    counts=np.full((*sizes,2,1+len(arms),2),-1,int);exact=np.zeros(counts.shape,bool);truth=np.zeros(sizes,int)
    movies=mixed_movies(path) if f=='mixed' else clips(home,f,path,held_paint=True)
    for key,movie,empty,keep,witness,ntrue in movies:
        ix=key if f=='folded668' else key[:2];truth[ix]=ntrue
        for s in (0,1):
            earlier=predict_tracked(home,movie,empty,keep,s,(612,614),'movie')
            evidence=observe_evidence(home,movie,empty,keep,s,(612,614))
            for d,(pos,pairs,x,legacy,shared) in enumerate(evidence):
                xy=np.rint(pos).astype(int).reshape(-1,2)
                ids=witness[d][tuple(xy.T)]
                old=np.asarray(earlier[d]['region_groups'])
                if f=='folded668':
                    g,q,t,w=key;r=rows[g,0,q,t,s,d,w];assert r['n']==len(pos) and len(set(r['tr']))==ntrue
                groups=[old]
                for arm in arms:
                    v=predict_logits(integrated,(612,614),s,arm,x,legacy,shared.astype(np.float16))
                    groups.append(partition(len(pos),v))
                for j,v in enumerate(groups):
                    n=len(set(v));counts[ix+(s,j,d)]=n
                    if f=='folded668':members=label_graph(len(v),pairs,v[pairs[:,0]]==v[pairs[:,1]],r['anchor'],r['ov'],r['area'],r['tr'])
                    else:members=set(ids)==set(range(1,ntrue+1)) and len(set(zip(ids,v,strict=True)))==ntrue
                    exact[ix+(s,j,d)]=members and n==ntrue
    assert (counts>=0).all() and (truth>0).all()
    tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,exact=exact,counts=counts,truth=truth);tmp.replace(out)


def bounded(values,rng):
    # Leave each physical layout and all its paired movies together in each bootstrap draw.
    draw=rng.integers(len(values),size=(5000,len(values)))
    ci=np.quantile(values[draw].mean(1),[.025,.975],axis=0)
    return dict(total=values.sum(0).tolist(),fraction=values.mean(0).tolist(),interval=ci.tolist())


def run(root,complete_units=False):
    if complete_units:
        from dense_motion.complete_unit_fit import ARMS as arms
    else:arms=ARMS
    study=root.parent/('complete-ownership' if complete_units else 'integrated-ownership')
    decision=json.loads((study/'training.json').read_text());eligible=decision['eligible']
    if not eligible:return
    root.mkdir(exist_ok=True)
    for f in ('mixed','cylinders','668'):(root/f).mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        tasks=[pool.submit(mixed_source,root/'mixed',c,k) for c,k in np.ndindex(4,16)]
        tasks.extend(pool.submit(cylinders,root/'cylinders',c,k,666) for c,k in np.ndindex(4,8))
        tasks.extend(pool.submit(folded,root,668,c,k,True) for c,k in np.ndindex(4,16))
        for t in tasks:t.result()
    files={};admission={};part_paths={2:[],3:[]}
    for f,folder,num in [('mixed','mixed',64),('cylinders','cylinders',32),('folded668','668',64)]:
        paths=sorted((root/folder).glob('*.pkl.gz' if f=='folded668' else '[0-9]*.npz'))
        rejected={p.name:p.read_text() for p in (root/folder).glob('*.rejected')};assert len(paths)+len(rejected)==num
        admission[f]=dict(attempted=num,accepted=len(paths),rejected=rejected)
        files[f]=[p.with_name(p.name.split('.')[0]+'.npz') for p in paths]
        (root/'scored'/f).mkdir(parents=True,exist_ok=True)
    for p in files['mixed']:
        with np.load(p) as z:part_paths[int(z['parts'])].append(p)
    admission['mixed']['by_parts']={k:len(v) for k,v in part_paths.items()}
    adequate=min(map(len,part_paths.values()))>=24 and len(files['cylinders'])>=24 and len(files['folded668'])>=48
    (root/'admission.json').write_text(json.dumps(dict(adequate=adequate,sets=admission),indent=2)+'\n')
    if not adequate:return
    with ProcessPoolExecutor(8) as pool:
        tasks=[pool.submit(score,root,f,p,complete_units) for f in files for p in files[f]]
        for t in tasks:t.result()
    rng=np.random.default_rng(664);report={};checks={a:{} for a in eligible};margins={}
    for f,paths in [(f'mixed{n}',pp) for n,pp in part_paths.items()]+[(k,files[k]) for k in ('cylinders','folded668')]:
        actual='mixed' if f.startswith('mixed') else f
        data=[]
        for p in paths:
            with np.load(root/'scored'/actual/p.name) as z:data.append(tuple(z[k] for k in ('exact','counts','truth')))
        hits,counts,truth=(np.stack(v) for v in zip(*data,strict=True))
        right=counts==truth[...,None,None,None]
        if actual=='mixed':
            layout=hits.all((1,2,-1));tally=bounded(layout,rng)
            release=np.ones_like(layout,bool)
            for w in range(hits.shape[2]):
                for bit in range(int(np.log2(hits.shape[2]))):
                    v=w|(1<<bit)
                    if v!=w:release&=((counts[:,:,v]-counts[:,:,w])==1).all((1,-1))
            report[f]=dict(n=len(paths),complete=tally,count=bounded(right.all((1,2,-1)),rng),all_releases=bounded(release,rng),growth=bounded((counts[:,0]==counts[:,1]).all((1,-1)),rng))
            for a in eligible:checks[a][f]=bool((layout.mean(0)[:,1+arms.index(a)]>=.75).all())
            margins[f]=(layout.sum(0)[:,1]-layout.sum(0)[:,2]).tolist()
        elif f=='cylinders':
            stocks=hits.all((2,-1)).reshape(len(paths),2,4,2,1+len(arms)).sum(2)
            report[f]=dict(n=len(paths),total_stocks_per_count=4*len(paths),complete_stocks=stocks.sum(0).tolist(),stock_rate=bounded(stocks/4.,rng),complete_layouts=bounded(hits.all((1,2,-1)),rng))
            for a in eligible:
                j=1+arms.index(a);nums=stocks.sum(0);checks[a][f]=bool((nums[...,j]>=.8*len(paths)*4).all() and (nums[...,j]>=nums[...,0]-2).all())
        else:
            layout=hits.all((3,4,-1)).transpose(0,1,3,2,4)
            report[f]=dict(n=len(paths),complete=bounded(layout,rng),count=bounded(right.all((3,4,-1)).transpose(0,1,3,2,4),rng))
            for a in eligible:
                j=1+arms.index(a);nums=layout.sum(0);checks[a][f]=bool((nums[1,:,1,j]>=.75*len(paths)).all() and (nums[...,j]>=nums[...,0]-2).all())
            if complete_units:
                margins[f]={str(q):(layout.sum(0)[1,:,q,1]-layout.sum(0)[1,:,q,2]).tolist() for q in (0,1)}
            else:margins[f]=(layout.sum(0)[1,:,1,1]-layout.sum(0)[1,:,1,3]).tolist()
    out=dict(eligible=eligible,arms=['original',*arms],scores=report,checks=checks,control_margins=margins,confirmed=[a for a in eligible if all(checks[a].values())])
    (root/'confirmation.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--complete-units',action='store_true');a=p.parse_args();run(a.root,a.complete_units)
