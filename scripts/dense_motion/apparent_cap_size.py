"""Select a marker scale once using observed region size in the common starting image."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.passive_contact_data import settings,coatings,fixed_film,networks
from dense_motion.motion_evidence_held import window,locations,changed_masks
from dense_motion.localized_probes import read
from dense_motion.passive_proposal_ceiling import outcome


@torch.inference_mode()
def measure(root,panel,c):
    import hashlib
    nets=networks(root.parent);stats=[]
    for rank in range(24 if panel==509 else 16):
        ident=panel*1000000+c*200000+rank*1000;n=3+(rank//4+c)%2
        folder=root.parent/('contact-passive-509' if panel==509 else f'passive-directions-{panel}-lateral')
        p=folder/f'{ident}.pkl.gz'
        if not p.exists():
            assert (folder/f'{ident}.rejected').exists();continue
        saved=read(p)
        for q,coat in enumerate(coatings(ident,c,rank,panel!=509)):
            f=fixed_film(ident,c,rank,n,settings(101+c,rank,n,panel!=509),coat,sign=0)
            frame=f['movies'][0,0];keep=window(f)
            if 'starts' in saved:
                assert hashlib.sha256(frame.tobytes()).hexdigest()==saved['starts'][q]
            for s,(net,cut,_) in enumerate(nets):
                heat=net(torch.from_numpy(frame[None]))[0,0].sigmoid().numpy()
                ms=changed_masks(frame,f['empty'],keep,locations(heat,keep,'centroid',cut))
                assert len(ms)==saved['rows'][s,q,0,0,0]['n']
                stats.append([ident,s,q,float(np.median(ms.sum((1,2)))) if len(ms) else 0.])
    (root/f'{panel}-{c}.json').write_text(json.dumps(stats)+'\n')


def rows(root,panel):
    return np.array(sum((json.loads((root/f'{panel}-{c}.json').read_text()) for c in range(4)),[]))


def calibrate(root):
    a=rows(root,509)
    assert len(set(a[:,0]))==96
    cut=[float(np.median(a[(a[:,1]==s)&(a[:,3]>0),3])) for s in (0,1)]
    (root/'locked.json').write_text(json.dumps(dict(threshold=cut,layouts=96,missing=int((a[:,3]==0).sum())),indent=2)+'\n')


def assess(root,panel):
    sizes=rows(root,panel);cut=json.loads((root/'locked.json').read_text())['threshold'];home=root.parent
    if panel==517:base=home/'directional-lesson-517/lateral'
    else:base=home/f'native-marker-{panel}'
    pyr=home/f'marker-scale-{panel}';za=np.load(base/'layouts.npz');zb=np.load(pyr/'layouts.npz')
    oa=np.argsort(za['ids']);ob=np.argsort(zb['ids']);ids=za['ids'][oa];np.testing.assert_array_equal(ids,zb['ids'][ob])
    if panel==517:
        old=np.load(home/'directional-lesson-517/lateral-limits.npz');cap=old['possible'][np.argsort(old['ids'])];np.testing.assert_array_equal(np.sort(old['ids']),ids)
    else:cap=None
    pcap=np.zeros((64,2,2),bool);native=np.zeros_like(pcap)
    for j,ident in enumerate(ids):
        for arm,folder in [('pyramid',pyr),('native',home/f'passive-directions-{panel}-lateral')]:
            if arm=='native' and cap is not None:continue
            path=folder/f'{ident}.pkl.gz'
            if not path.exists():
                assert (folder/f'{ident}.rejected').exists();continue
            ok=np.ones((2,2),bool)
            for (s,q,t,d,w),r in read(path)['rows'].items():
                if ok[s,q]:ok[s,q]=(r['tr']>=0).all() and outcome(r)=='possible'
            (native if arm=='native' else pcap)[j]=ok
    if cap is None:cap=native
    cell,rem=np.divmod(ids-panel*1000000,200000);big=(rem//2000+cell)%2
    out={};gate=True;prom_gain=[];boot=np.random.default_rng(panel).integers(64,size=(8000,64))
    for s,q in np.ndindex(2,2):
        lookup={int(i):v for i,_,_,v in sizes[(sizes[:,1]==s)&(sizes[:,2]==q)]};choose=np.array([lookup.get(i,0)<=cut[s] for i in ids])
        key=f'{s}_{q}_mixed_vector';base=za[key][oa,0];allp=zb[key][ob,0]
        final=np.where(choose,allp,base);possible=np.where(choose,pcap[:,s,q],cap[:,s,q])
        assert (final<=possible).all()
        d=final-base;dc=possible.astype(int)-cap[:,s,q].astype(int)
        out[f'{s}_{q}']=dict(native=int(base.sum()),pyramid=int(allp.sum()),selected=int(final.sum()),possible=[int(cap[:,s,q].sum()),int(pcap[:,s,q].sum()),int(possible.sum())],
            selected_per_size=[int(choose[big==j].sum()) for j in (0,1)],per_size=[[int(a[big==j].sum()) for a in (base,allp,final)] for j in (0,1)],
            gain=[d.sum(),*np.quantile(d[boot].sum(1),[.025,.975]).tolist()],proposal_gain=[int(dc.sum()),*np.quantile(dc[boot].sum(1),[.025,.975]).tolist()])
        if q==1:gate&=dc.sum()>0 and d.sum()>=0;prom_gain.append(d.sum())
        else:gate&=d.sum()>=-3
    (root/f'{panel}-final.json').write_text(json.dumps(dict(systems=out,qualifies=bool(gate and max(prom_gain)>=4)),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int);p.add_argument('--cell',type=int);a=p.parse_args();a.root.mkdir(exist_ok=True)
    if a.cell is not None:measure(a.root,a.panel,a.cell)
    elif a.panel==509:calibrate(a.root)
    else:assess(a.root,a.panel)
