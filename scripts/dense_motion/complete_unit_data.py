"""Index complete physically witnessed teaching units in the frozen ownership arrays."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from dense_motion.connector_coat_data import label_graph
from dense_motion.integrated_ownership_fit import FAMILIES
from dense_motion.repaint_folded_transfer import load_rows


def scene_units(path,family):
    with np.load(path) as z:key,meta,y,owners=(z[k] for k in ('key','meta','y','owners'))
    rows=load_rows(path.parents[2]/'658'/(path.stem+'.pkl.gz')) if family=='folded658' else None
    seed=np.repeat(key[:,-2],np.diff(meta[:,0],prepend=0));index=np.full((2,len(y)),-1,int)
    for s in (0,1):
        ok=(seed==s)&(y>=0);index[s,ok]=np.arange(ok.sum())
    units=[{},{}];off=lo=0
    for (g,q,t,w,s,d),(hi,end,num) in zip(key,meta,strict=True):
        unit=(g,q) if rows is not None else ((g,) if family=='cylinder_train' else (0,))
        owner=owners[off:end];n=len(owner);pairs=np.transpose(np.triu_indices(n,1))
        full=(owner>0).all() and len(set(owner))==num
        if full and rows is not None:
            r=rows[g,0,q,t,s,d,w]
            full=label_graph(n,pairs,owner[pairs[:,0]]==owner[pairs[:,1]],r['anchor'],r['ov'],r['area'],r['tr'])
        current=units[s].setdefault(unit,dict(valid=True,indices=[]))
        current['valid'] &= bool(full)
        use=index[s,lo:hi];current['indices'].extend(use[use>=0].tolist())
        off=end;lo=hi
    return units,[y[(seed==s)&(y>=0)] for s in (0,1)]


def run(root):
    root.mkdir(exist_ok=True);src=root.parent/'integrated-ownership';assert (src/'folded-audit.json').exists()
    dest=root/'upload';dest.mkdir(exist_ok=True)
    stats={};hashes={};qual=True
    for family in FAMILIES:
        paths=sorted((src/'evidence'/family).glob('[0-9]*.npz'))
        samples=[scene_units(p,family) for p in paths]
        for s in (0,1):
            inds=[];counts=[];layout=[];clean=[];ids=[];unit_ids=[];offset=0;target=[]
            for p,(units,labels) in zip(paths,samples,strict=True):
                if not len(labels[s]):continue
                for key,unit in sorted(units[s].items()):
                    idx=np.asarray(unit['indices'],int)
                    if not len(idx):continue
                    inds.append(offset+idx);counts.append(len(idx));layout.append(len(ids));clean.append(unit['valid']);unit_ids.append(key)
                ids.append(int(p.stem));target.append(labels[s]);offset+=len(labels[s])
            idx=np.concatenate(inds);keys=np.array(unit_ids);flags=np.array(clean);labels=np.concatenate(target);layout=np.array(layout)
            np.testing.assert_array_equal(np.sort(idx),np.arange(len(labels)))
            for bank in (612,614):
                with np.load(src/'upload'/f'{family}-{bank}-{s}.npz') as z:
                    np.testing.assert_array_equal(labels,z['y']);np.testing.assert_array_equal(ids,z['ids'])
                    np.testing.assert_array_equal([len(v) for v in target],z['count'])
            chosen=flags.copy()
            if family=='folded658':chosen &= (keys==[1,0]).all(1)
            n=len(np.unique(layout[chosen]));qual &= n>=(24 if family=='cylinder_train' else 32)
            file=dest/f'{family}-{s}.npz'
            np.savez_compressed(file,index=idx.astype(np.int32),count=counts,layout=layout,clean=flags,ids=ids,unit=keys)
            hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
            stats[file.name]=dict(usable_layouts=len(ids),units=len(flags),fully_witnessed_units=int(flags.sum()),
                                  qualifying_layouts=n,labeled_pairs=len(labels),unit_pairs_range=[min(counts),max(counts)])
    (root/'unit-quality.json').write_text(json.dumps(dict(qualified=bool(qual),sets=stats),indent=2)+'\n')
    if qual:Path(__file__).with_name('complete-unit-lock.json').write_text(json.dumps(hashes,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
