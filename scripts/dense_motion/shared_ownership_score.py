"""Score all three ownership readers in each registered development scene family."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json
import numpy as np
import torch
from dense_motion.connector_coat_data import label_graph
from dense_motion.repaint_folded_transfer import load_rows
from dense_motion.shared_ownership_fit import ARMS,logits,partition


def readout(root,family,path,integrated=False,complete=False):
    torch.set_num_threads(1)
    out=root/'evaluation'/family/path.name
    if out.exists():return
    folded=family.startswith('folded')
    banks=(1226-int(family[-3:]),) if folded else (612,614)
    ref=load_rows(root.parent/'repaint-folded-teaching'/family[-3:]/(path.stem+'.pkl.gz')) if folded else {}
    if complete:
        from dense_motion.complete_unit_fit import ARMS as arms,predict_logits
    elif integrated:
        from dense_motion.integrated_ownership_fit import ARMS as arms,predict_logits
    else:arms=ARMS
    shape=(2,2,2,8) if folded else ((8,2) if family=='cylinder_dev' else (2,2))
    correct=np.zeros((*shape,2,len(arms),2),bool);counts=np.full(correct.shape,-1,int)
    truth=np.zeros(shape,int)
    with np.load(path) as z:
        x,key,meta,physical=(z[k] for k in ('x','key','meta','owners'))
    by_seed=np.repeat(key[:,-2],np.diff(meta[:,0],prepend=0))
    if integrated or complete:
        with np.load(path) as z:
            assert tuple(z['banks'])==banks
            legacy,shared=z['legacy'],z['shared']
    scores=np.empty((len(arms),len(x)),np.float32)
    for s in (0,1):
        mask=by_seed==s
        for a,arm in enumerate(arms):
            if integrated or complete:scores[a,mask]=predict_logits(root,banks,s,arm,x[mask],legacy[mask],shared[mask])
            else:scores[a,mask]=logits(root,banks,s,arm,x[mask])
    lo=offset=0
    for (g,q,t,w,s,d),(hi,end,ntrue) in zip(key,meta,strict=True):
        ix=(g,q,t,w) if folded else (g,q)
        target=physical[offset:end];n=end-offset
        if folded:
            row=ref[g,0,q,t,s,d,w]
            assert row['n']==n and len(set(row['tr']))==ntrue
            pairs=np.transpose(np.triu_indices(n,1))
        truth[ix]=ntrue
        for a,values in enumerate(scores[:,lo:hi]):
            groups=partition(n,values);count=len(set(groups))
            if folded:
                pick=groups[pairs[:,0]]==groups[pairs[:,1]]
                members=label_graph(n,pairs,pick,row['anchor'],row['ov'],row['area'],row['tr'])
            else:
                members=set(target)==set(range(1,ntrue+1)) and len(set(zip(target,groups,strict=True)))==ntrue
            idx=ix+(s,a,d)
            counts[idx]=count;correct[idx]=(count==ntrue and members)
        offset=end;lo=hi
    assert (counts>=0).all() and (truth>0).all()
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,exact=correct,counts=counts,truth=truth)
    tmp.replace(out)


def run(root,integrated=False,complete=False):
    if complete:
        from dense_motion.complete_unit_fit import ARMS as arms
    elif integrated:
        from dense_motion.integrated_ownership_fit import ARMS as arms
    else:arms=ARMS
    families=('mixed_dev','cylinder_dev','folded612','folded614')
    source=root.parent/'integrated-ownership/evidence' if complete else root/('evidence' if integrated else 'packed')
    files={f:sorted((source/f).glob('*.npz')) for f in families}
    assert [len(files[f]) for f in families]==[16,32,55,63]
    for f in families:(root/'evaluation'/f).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(readout,root,f,p,integrated,complete) for f in families for p in files[f]]
        for j in jobs:j.result()
    report=dict(arms=arms);checks={}
    for family in families:
        exact=[];counts=[];truth=[]
        for path in files[family]:
            with np.load(root/'evaluation'/family/path.name) as z:
                exact.append(z['exact']);counts.append(z['counts']);truth.append(z['truth'])
        hits,num,actual=(np.stack(v) for v in (exact,counts,truth))
        count_ok=num==actual[...,None,None,None]
        if family=='mixed_dev':
            full=hits.all((1,2,-1)).sum(0)
            checks['mixed_absolute']=bool((full[:,0]>=12).all())
            checks['mixed_controls']=bool((full[:,0,None]-full[:,1:]>=2).all())
            report[family]=dict(layouts=len(hits),complete=full.tolist(),both_counts=count_ok.all((1,2,-1)).sum(0).tolist(),
                release=((num[:,:,1]-num[:,:,0])==1).all((1,-1)).sum(0).tolist(),
                growth=(num[:,0]==num[:,1]).all((1,-1)).sum(0).tolist(),by_release=hits.all((1,-1)).sum(0).tolist())
        elif family=='cylinder_dev':
            joint=hits.all((2,-1)).reshape(len(hits),2,4,2,len(arms));stock=joint.sum((0,2))
            baseline=np.array(json.loads((root.parent/'mixed-whole-bodies/pilot.json').read_text())['cylinders'])[...,0]
            checks['cylinder_absolute']=bool((stock[:,:,0]>=.80*128).all())
            checks['cylinder_retention']=bool((stock[:,:,0]>=baseline-2).all())
            report[family]=dict(layouts=len(hits),stocks_per_count=128,stock=stock.tolist(),baseline=baseline.tolist(),
                                complete=joint.all((1,2)).sum(0).tolist())
        else:
            full=hits.all((3,4,-1)).sum(0).transpose(0,2,1,3)
            source=json.loads((root.parent/'repaint-forecast-pixels/training.json').read_text())
            previous=np.asarray(source['banks'][family[-3:]]['complete'])[...,3]
            checks[family+'_absolute']=bool((full[1,:,1,0]>=.75*len(hits)).all())
            checks[family+'_retention']=bool((full[...,0]>=previous-2).all())
            report[family]=dict(layouts=len(hits),complete=full.tolist(),previous=previous.tolist())
    report.update(checks=checks,qualified=all(checks.values()))
    if integrated or complete:
        mix=np.array(report['mixed_dev']['complete']);cyl=np.array(report['cylinder_dev']['stock'])
        base=np.array(report['cylinder_dev']['baseline'])
        per_arm={}
        for a,arm in enumerate(arms):
            criteria=dict(mixed=bool((mix[:,a]>=12).all()),
                cylinders=bool((cyl[...,a]>=.8*128).all() and (cyl[...,a]>=base-2).all()))
            for f in ('folded612','folded614'):
                b=report[f];z=np.array(b['complete'])[...,a]
                criteria[f]=bool((z>=np.array(b['previous'])-2).all() and (z[1,:,1]>=.75*b['layouts']).all())
            per_arm[arm]=criteria
        if complete:
            incremental=dict(tray_gain=all((np.array(report[f]['complete'])[1,:,0,0]>=np.array(report[f]['complete'])[1,:,0,1]+4).all() for f in ('folded612','folded614')),
                prominent_retention=all((np.array(report[f]['complete'])[1,:,1,0]>=np.array(report[f]['complete'])[1,:,1,1]-2).all() for f in ('folded612','folded614')))
        else:incremental=dict(mixed_over_earlier=bool((mix[:,0]>=mix[:,1]+2).all()),
            folds_over_newer=all((np.array(report[f]['complete'])[1,:,1,0]>=np.array(report[f]['complete'])[1,:,1,2]+2).all()
                                 for f in ('folded612','folded614')))
        eligible=[arm for arm in arms if all(per_arm[arm].values()) and (arm!='integrated' or all(incremental.values()))]
        report.update(checks=per_arm,incremental=incremental,eligible=eligible,qualified=bool(eligible))
    (root/'training.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);mode=p.add_mutually_exclusive_group();mode.add_argument('--integrated',action='store_true');mode.add_argument('--complete-units',action='store_true');a=p.parse_args();run(a.root,a.integrated,a.complete_units)
