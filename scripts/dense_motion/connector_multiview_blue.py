"""Compare repeated visual reads and the frozen motion signal in genuinely ambiguous initial pictures."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.cap_support_probe import changed_masks,locations
from dense_motion.center_proposal_transfer import BLUE,build_chain,model,networks,queries,scene,window
from dense_motion.connector_coat_data import label_graph
from dense_motion.connector_coat_score import system,bounds
from dense_motion.temporal_connection_data import freeze_scene


@torch.inference_mode()
def run(root,c,reader='start'):
    ids=json.loads((root.parent/'connector-contrast/bank'/f'audit-{c}.json').read_text())['ids']
    cuts=json.loads((root.parent/'center-readout-481/thresholds.json').read_text())
    nets=[]
    for s in (0,1):
        det,mot,_=networks(root.parent/'mixed-paint-lesson',s,False)
        mark=model().eval()
        mark.load_state_dict(torch.load(root.parent/'repaint-centers/results'/f'{s}-varied-2000.pt',map_location='cpu',weights_only=True))
        if reader=='start':
            net=system(root,s,'varied')
        else:
            from dense_motion.appearance_lesson_fit import model as appearance_model
            net=appearance_model().eval()
            net.load_state_dict(torch.load(root.parent/'direct-connection-489/results'/f'{s}-{reader}-8000.pt',weights_only=True,map_location='cpu'))
        nets.append((det,mot,mark,cuts[str(s)]['centroid']['threshold'],net))
    rows=[]
    for rank,ident in enumerate(ids):
        gray=.98 if np.dot(scene(ident,c).scene.box.color[:3],[.2126,.7152,.0722])<.5 else .02
        for t,q in np.ndindex(2,2):
            z=build_chain(ident,c,rank,(.85,1.15)[rank%2],bool(t),4,graph='branch',nudge_scale=(.48,1.)[(rank//2+c)%2],
                          cap_evidence=True,track_evidence=True,paint_override=BLUE,link_paint=(gray,gray,gray,1.) if q else None)
            ref=[queries(z,w) for w in range(8)]
            frames=z['movies'].reshape(-1,128,128,3);keep=window(z)
            for s,(det,mot,mark,cut,net) in enumerate(nets):
                heat=mark(torch.from_numpy(frames))[:,0].sigmoid().numpy()
                masks=[changed_masks(f,z['empty'],keep,locations(h,keep,'centroid',cut)) for f,h in zip(frames,heat)]
                for arm,ms in enumerate((masks,z['track_masks'].reshape(-1,4,128,128))):
                    for w,(k,pairs,m,y,_,mask,avail,features) in enumerate(freeze_scene(z,det,mot,net,proposal_masks=ms)):
                        motion=np.asarray(m)<.5
                        if pairs:
                            prob=1/(1+np.exp(-4*features[:,:,0]))
                            first=prob[:,0]<.5
                            pooled=(prob*avail).sum(1)/avail.sum(1)<.5
                        else:first=pooled=np.empty(0,bool)
                        coords,owner,_=ref[w];ys,xs=coords.T;cap=z['cap_masks'][w]
                        anc=np.max(np.where(mask[:,ys,xs],np.arange(k)[:,None],-1),axis=0,initial=-1)
                        args=(anc,(mask[:,None]&cap).sum((2,3)),cap.sum((1,2)),owner)
                        hits=[label_graph(k,np.asarray(pairs,int).reshape(-1,2),join,*args) for join in (first,pooled,motion,first&motion,pooled&motion,y==0)]
                        rows.append([ident,s,q,t,arm,w,*hits])
        print(c,rank,ident,flush=True)
    np.savez_compressed(root/f'{c}.npz',rows=rows)


def score(root,reader='start'):
    a=np.concatenate([np.load(root/f'{c}.npz')['rows'] for c in range(4)]);ids=np.unique(a[:,0]);assert len(ids)==64
    rd=np.random.default_rng(466488).integers(64,size=(10000,64));stats={};bank={}
    for s,q,t,m in np.ndindex(2,2,2,2):
        sub=a[(a[:,1]==s)&(a[:,2]==q)&(a[:,3]==t)&(a[:,4]==m)]
        for j,name in enumerate(('single','pooled','motion','single_veto','pooled_veto','removal'),6):
            k=f'{s}_{q}_{t}_{m}_{name}';v=np.array([sub[sub[:,0]==i,j].all() for i in ids])
            bank[k]=v;stats[k]=bounds(v,rd)
            if reader!='start' and name in ('motion','removal'):
                baseline=json.loads((root.parent/'connector-multiview-blue/final.json').read_text())
                assert baseline[k][0]==stats[k][0]
            if reader=='start' and m==1 and name in ('single','motion','removal'):
                prev=json.loads((root.parent/'connector-coat-transfer'/f'final-{s}.json').read_text())
                ref=prev[f'{t}_{q}_1_{"varied" if name=="single" else name}'][0]
                assert ref==stats[k][0]
    (root/'final.json').write_text(json.dumps(stats,indent=2)+'\n');np.savez_compressed(root/'layouts.npz',ids=ids,**bank)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--cell',type=int);p.add_argument('--reader',choices=('start','colift','direct'),default='start');a=p.parse_args()
    score(a.root,a.reader) if a.cell is None else run(a.root,a.cell,a.reader)
