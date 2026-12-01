"""Fresh triple-family physical sources for a correction that can change individual pair decisions."""
import argparse,hashlib,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from dense_motion.shared_ownership_data import mixed
from dense_motion.original_count_transfer import stage as cylinders
from dense_motion.repaint_folded_teaching import stage as folded
from dense_motion.sideways_contact_transfer import settings,coatings,render
from dense_motion.shared_ownership_pack import pack


def film_hash(ident,bank):
    c,k=divmod((ident-bank*1000000)//1000,200)
    f=render(ident,c,k,4,settings(101+c,k,4,False),coatings(ident,c,k,False)[1],
             sign=0,strength=.48,early_rotation=True,chain_arrangement='open',fold_clearance=True)
    return str(ident),hashlib.sha256(f['movies'].tobytes()).hexdigest()


def run(root):
    root.mkdir(exist_ok=True);home=root.parent
    result=json.loads((home/'ownership-choice/ceiling.json').read_text())
    assert not result['attainable'] and result['checks']['mixed_dev'] and result['checks']['cylinder_dev']
    for name in ('mixed','cylinders','658'):(root/name).mkdir(exist_ok=True)
    families=('mixed_train','cylinder_train','folded658')
    for f in families:(root/'packed'/f).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        jobs=[pool.submit(mixed,root,c,k,654) for c,k in np.ndindex(4,16)]
        jobs.extend(pool.submit(cylinders,root/'cylinders',c,k,656) for c,k in np.ndindex(4,8))
        jobs.extend(pool.submit(folded,root,658,c,k) for c,k in np.ndindex(4,16))
        for job in jobs:job.result()
    paths={};stats={}
    with ProcessPoolExecutor(8) as pool:
        jobs=[]
        for family,dir_,attempted in zip(families,['mixed','cylinders','658'],[64,32,64],strict=True):
            raw=root/dir_
            files=sorted(raw.glob('*.pkl.gz' if dir_=='658' else '[0-9]*.npz'))
            rejected={p.name:p.read_text() for p in raw.glob('*.rejected')}
            assert len(files)+len(rejected)==attempted
            # The packing interface uses the numeric layout stem only for the folded movies.
            paths[family]=[p.with_name(p.name.split('.')[0]+'.npz') for p in files]
            stats[family]=dict(attempted=attempted,admitted=len(files),rejected=rejected)
            jobs.extend(pool.submit(pack,root,family,p) for p in paths[family])
        for job in jobs:job.result()
    known=json.loads((home/'shared-ownership/source-quality.json').read_text())['sets']
    hashes={k:v for v in known.values() for k,v in v['hashes'].items()}
    with ProcessPoolExecutor(8) as pool:
        jobs=[]
        for bank,folder in [(612,home/'repaint-forecast-pixels'),(614,home/'repaint-forecast-pixels'),
                            (630,home/'repaint-pixel-scale'),(632,home/'repaint-pixel-scale')]:
            jobs.extend(pool.submit(film_hash,int(p.stem),bank) for p in (folder/str(bank)).glob('[0-9]*.npz') if p.stem.isdigit())
        for job in jobs:
            k,h=job.result();assert k not in hashes;hashes[k]=h
        jobs=[pool.submit(film_hash,int(p.stem),658) for p in paths['folded658']]
        fresh_fold=dict(j.result() for j in jobs)
    seen=set(hashes.values());assert len(seen)==len(hashes)
    for family,files in paths.items():
        positives=[];counts=[];matches={}
        for raw in files:
            if family=='folded658':digest=fresh_fold[raw.stem]
            else:
                with np.load(raw) as z:digest=hashlib.sha256(z['clips'].tobytes()).hexdigest()
            if raw.stem in hashes or digest in seen:raise ValueError('Duplicate layout or RGB input')
            hashes[raw.stem]=digest;seen.add(digest);matches[raw.stem]=digest
            with np.load(root/'packed'/family/raw.name) as z:
                y=z['y'];seed=np.repeat(z['key'][:,-2],np.diff(z['meta'][:,0],prepend=0))
                per=[[int(((y==q)&(seed==s)).sum()) for q in (-1,0,1)] for s in (0,1)]
                counts.append(per);positives.append(np.all(np.array(per)[:,1:]>0,axis=1))
        stats[family].update(hashes=matches,pair_counts=(np.sum(counts,axis=0).tolist() if counts else [[0]*3]*2),
            both_classes=(np.sum(positives,axis=0).tolist() if positives else [0,0]))
    ok=all(stats[f]['admitted']>=n for f,n in zip(families,[48,24,48],strict=True)) and all(min(stats[f]['both_classes'])>=32 for f in (families[0],families[2]))
    (root/'source-quality.json').write_text(json.dumps(dict(qualified=ok,families=stats),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
