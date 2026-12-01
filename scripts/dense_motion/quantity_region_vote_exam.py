"""Decode predicted foreground and pairwise links, score locations and isolate their errors."""
import argparse,json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch
from dense_motion.quantity_region_vote_fit import RegionReader,DIRECTIONS,relation_targets
from dense_motion.quantity_real_vote_fit import peaks
from dense_motion.quantity_real_vote_exam import evaluate
from dense_motion.quantity_removal_vote_exam import load as load_point


def components(occupied,links):
    nodes=np.full(occupied.shape,-1);nodes[occupied]=np.arange(occupied.sum())
    n=int(occupied.sum())
    if not n:return [],np.zeros(occupied.shape,'i2')
    sources=[];ends=[]
    for (dy,dx),field in zip(DIRECTIONS,links):
        y,x=np.where(occupied&field);ty,tx=y+dy,x+dx
        valid=(ty>=0)&(ty<occupied.shape[0])&(tx>=0)&(tx<occupied.shape[1])
        src=nodes[y[valid],x[valid]];dest=nodes[ty[valid],tx[valid]]
        sources.extend(src[dest>=0]);ends.extend(dest[dest>=0])
    matrix=coo_matrix((np.ones(len(sources),bool),(sources,ends)),shape=(n,n))
    total,ids=connected_components(matrix,directed=False)
    regions=np.zeros(occupied.shape,'i2');regions[occupied]=ids+1;points=[]
    for k in range(1,total+1):
        depth=distance_transform_edt(regions==k)
        points.append(list(map(int,np.unravel_index(depth.argmax(),depth.shape))))
    return points,regions


def read_maps(net,x,bg,variant='graph'):
    _,scores=net.fields(x,bg)
    fg=scores[:,0]>=0 if variant=='graph' else ((x-bg).abs().amax(1)[:,:,::4][:,::4]*255>4.001)
    return [components(f,l)[0] for f,l in zip(fg.numpy(),(scores[:,1:]>=0).numpy())]


def score(points,mask,k):
    ids=[int(mask[4*y,4*x]) for y,x in points];hits=len(set(ids)-{0})
    return dict(complete=sorted(ids)==list(range(1,k+1)),exact=len(ids)==k,hits=hits,
                duplicate=sum(v!=0 for v in ids)-hits,background=ids.count(0),points=points)


def summary(rows):
    full=[r for r in rows if r['k']];empty=[r for r in rows if not r['k']]
    common={'scenes':len(full),'object_instances':sum(r['k'] for r in full)}
    for mode in rows[0]['modes']:
        stats={k:sum(r['modes'][mode][k] for r in full) for k in ('complete','exact','hits','duplicate','background')}
        stats['false_empty_scene_marks']=sum(bool(r['modes'][mode]['points']) for r in empty)
        common[mode]=stats
    return common


@torch.inference_mode()
def draw(path,nets,references):
    with np.load(path) as f:
        raw=f['images'];empty=f['empty'];masks=f['ids']
    x=torch.tensor(raw).permute(0,3,1,2).float()/255;bg=torch.tensor(empty).permute(0,3,1,2).float()/255
    true_fg,true_pairs,true_link=(z.numpy() for z in relation_targets(torch.tensor(masks[:,::4,::4].copy())))
    rgb=(abs(raw.astype('i2')-empty).max(-1)>4)[:,::4,::4];all_rows=[]
    for net in nets:
        points,fields=net.fields(x,bg);fields=fields.numpy()>=0;rows=[]
        for i,mask in enumerate(masks):
            k=6+i%5 if i<40 else 0
            assert set(np.unique(mask))==set(range(k+1))
            fg=fields[i,0];lk=fields[i,1:];gt=true_fg[i];truth=true_link[i]
            comparisons=[('graph',fg,lk),('given_foreground',gt,lk),('given_links',fg,truth),
                         ('given_both',gt,truth),('rgb_foreground',rgb[i],lk)]
            modes={name:score(components(occ,link)[0],mask,k) for name,occ,link in comparisons}
            modes['point']=score(peaks(points[i].numpy()),mask,k)
            errors=dict(missed_fg=int((gt&~fg).sum()),extra_fg=int((fg&~gt).sum()),true_fg=int(gt.sum()),
                        missed_join=int((truth&~lk).sum()),true_join=int(truth.sum()),
                        wrong_join=int((true_pairs[i]&~truth&lk).sum()),true_boundary=int((true_pairs[i]&~truth).sum()))
            rows.append(dict(k=k,modes=modes,errors=errors))
        all_rows.append(rows)
    for net in references:
        rows=[]
        for i,(z,mask) in enumerate(zip(net(x,bg).numpy(),masks)):
            k=6+i%5 if i<40 else 0
            rows.append(dict(k=k,modes={'point':score(peaks(z),mask,k)}))
        all_rows.append(rows)
    return dict(summary=[summary(r) for r in all_rows],rows=all_rows)


def qualifies(draws,mode):
    for d in draws.values():
        for s in (0,2):
            a=d['summary'][s][mode];control=d['summary'][s+1][mode]
            if a['complete']<36 or a['false_empty_scene_marks'] or a['complete']-control['complete']<4:return False
    return True


def real(out,data,nets,mode):
    records=json.loads((out.parent/'quantity-real-stock/verified-table-files.json').read_text())
    def reader(net,x,bg):return read_maps(net,x,bg,mode)
    dev=evaluate(data,[r for r in records if r['split']=='validation'],nets,reader)
    report=dict(development=dev)
    if all(r['exact'][i]>=.8 and r['correct'][i]>=.8*r['n'] and r['signed'][i]>=.9 and r['inverse_sign'][i] is not None and r['inverse_sign'][i]>=.8
           for r in dev['views'].values() for i in (0,2)):
        report['independent']=evaluate(data,[r for r in records if r['split']=='test'],[nets[0],nets[2]],reader)
    return report


def networks(out):
    nets=[]
    for s in (0,1):
        for arm in ('aligned','shuffled'):
            net=RegionReader().eval();net.load_state_dict(torch.load(out/'results'/f'{s}-{arm}.pt',map_location='cpu',weights_only=True));nets.append(net)
    prior=[load_point(out.parent/'quantity-pulse-votes/results'/f'{s}-aligned.pt') for s in (0,1)]
    return nets,prior


def run(data,out):
    torch.set_num_threads(1);nets,prior=networks(out)
    draws={s:draw(out/f'test-{s}.npz',nets,prior) for s in (86121,65139)}
    report=dict(order=['aligned0','shuffled0','aligned1','shuffled1','previous0','previous1'],
                draws=draws,qualified=qualifies(draws,'graph'),rgb_pass=qualifies(draws,'rgb_foreground'))
    if report['qualified']:report['real']=real(out,data,nets,'graph')
    (out/'exam.json').write_text(json.dumps(report,separators=(',',':')))
    for s,d in draws.items():
        print(s,[[j[mode]['complete'] for j in d['summary'] if mode in j] for mode in ('graph','point','given_foreground','given_links','given_both','rgb_foreground')],flush=True)
    print('qualified',report['qualified'],'rgb',report['rgb_pass'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.data,a.out)
