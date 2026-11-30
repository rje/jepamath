"""Compare calibrated local peaks and weighted connected-region centroids on locked center heatmaps."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import center_of_mass,label
import torch
from dense_motion.repaint_center_score import counts,describe,draws,peaks,model

CUTS=(.15,.30,.50,.70,.85,.95)


def locations(prob,keep,rule,cut):
    if rule=='peak':return peaks(prob,keep,cut)[:,::-1]
    regions,n=label((prob>=cut)&keep,structure=np.ones((3,3),bool))
    if not n:return np.empty((0,2))
    return np.array(center_of_mass(prob,regions,np.arange(1,n+1)))


@torch.inference_mode()
def measure(home,panel,c,s):
    study=home/'center-readout-481'
    root=(home/'repaint-centers') if panel==477 else home/f'center-readout-{panel}'
    dest=root/'readout';dest.mkdir(exist_ok=True)
    if panel==481:rules={f'{rule}_{v:.2f}':(rule,v) for rule in ('peak','centroid') for v in CUTS}
    else:
        locked=json.loads((study/'thresholds.json').read_text())[str(s)]
        rules={'fixed':('peak',.50),**{rule:(rule,locked[rule]['threshold']) for rule in ('peak','centroid')}}
    z=np.load(root/'held'/f'{c}.npz')
    ids=z['ids'];expected=8 if panel==481 else 16
    assert len(set(ids))==len(ids)==expected and (ids//1000000==panel).all()
    net=model().eval()
    net.load_state_dict(torch.load(home/'repaint-centers/results'/f'{s}-varied-2000.pt',weights_only=True,map_location='cpu'))
    rgb=z['rgb'];nlen=rgb.shape[1];obs=rgb.reshape(-1,128,128,3);true=z['actual'].reshape(-1,5,2)
    result={'ids':ids};keeps=z['keep']
    for name in rules:result[name]=[]
    for off in range(0,len(obs),32):
        probs=net(torch.from_numpy(obs[off:off+32]))[:,0].sigmoid().numpy()
        for j,p in enumerate(probs,off):
            truth=true[j];truth=truth[truth[:,0]>=0]
            for name,(rule,cut) in rules.items():
                result[name].append(counts(locations(p,keeps[j//(nlen*8)],rule,cut),truth,2))
    blanks=net(torch.from_numpy(z['empty']))[:,0].sigmoid().numpy()
    for name,(rule,cut) in rules.items():
        result[name]=np.asarray(result[name]).reshape(len(ids),nlen,2,4,2)
        result[name+'_blank']=np.array([len(locations(p,k,rule,cut)) for p,k in zip(blanks,keeps,strict=True)])
    if panel==477:
        old=np.load(root/'score'/f'{c}-{s}-final.npz')
        np.testing.assert_array_equal(result['fixed'],old['assembly_varied-2000'])
    np.savez_compressed(dest/f'{c}-{s}.npz',**result)


def complete(a,n):
    return ((a[...,0]==n)&(a[...,1]==0)).all(-1)


def calibrate(root):
    thresholds={}
    for s in (0,1):
        data=[np.load(root/'readout'/f'{c}-{s}.npz') for c in range(4)]
        thresholds[s]={}
        for rule in ('peak','centroid'):
            curve={}
            for cut in CUTS:
                a=np.concatenate([z[f'{rule}_{cut:.2f}'] for z in data])
                curve[cut]=float(np.mean([complete(a[:,i],n).mean() for i,n in enumerate((3,4))]))
            chosen=max(CUTS,key=lambda c:(curve[c],-abs(c-.5),c))
            thresholds[s][rule]=dict(threshold=chosen,dev_curve=curve)
    (root/'thresholds.json').write_text(json.dumps(thresholds,indent=2)+'\n')


def score(home,panel):
    root=home/('repaint-centers' if panel==477 else f'center-readout-{panel}')
    stats,archive,delta,gates={},{},{},{}
    rd=draws(4,16,panel*1000+845)
    for s in (0,1):
        cells=[np.load(root/'readout'/f'{c}-{s}.npz') for c in range(4)]
        for arm in ('fixed','peak','centroid'):
            a=np.concatenate([z[arm] for z in cells]);zeros=np.concatenate([z[arm+'_blank'] for z in cells])
            stats[f'{s}_{arm}_blank']=describe(zeros==0,rd)
            for q in (0,1):
                for i,n in enumerate((3,4,5)):
                    b=a[:,i,q];hit=complete(b,n);k=f'{s}_{arm}_{q}_{n}'
                    archive[k]=hit;stats[k]=dict(complete=describe(hit,rd),recall=describe(b[:,:,0].mean(1)/n,rd),extras=describe(b[:,:,1].mean(1),rd))
                k=f'{s}_{arm}_{q}';v=archive[k]=(archive[k+'_3'].astype(float)+archive[k+'_4'])/2
                stats[k]=describe(v,rd)
                for ref in (('fixed','peak') if arm=='centroid' else ('fixed',) if arm=='peak' else ()):
                    delta[k+'_vs_'+ref]=describe(v-archive[f'{s}_{ref}_{q}'],rd)
        cut=delta[f'{s}_centroid_1_vs_peak']
        gates[s]=dict(calibrated_peak=all(stats[f'{s}_peak_{q}'][0]>=.75 for q in (0,1)),
                      centroid=bool(stats[f'{s}_centroid_1'][0]>=.75 and cut[0]>=.10 and cut[1]>0 and delta[f'{s}_centroid_0_vs_peak'][0]>=-.05))
    dest=root/'readout';np.savez_compressed(dest/'layouts.npz',**archive)
    (dest/'final.json').write_text(json.dumps(dict(systems=stats,effects=delta,gates=gates),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);p.add_argument('panel',type=int,choices=(477,481,482));p.add_argument('--cell',type=int);p.add_argument('--seed',type=int)
    a=p.parse_args()
    if a.cell is not None:measure(a.home,a.panel,a.cell,a.seed)
    elif a.panel==481:calibrate(a.home/'center-readout-481')
    else:score(a.home,a.panel)
