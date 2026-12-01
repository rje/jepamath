"""Build replay and expanded slot maps with identical camera, seed and exposure schedules."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dense_motion.direction_curriculum_fit import verify
from dense_motion.repaint_pixel_fit import LOCK, SCALE_LOCK, training_rows


def prepare(root):
    quality=json.loads((root/'quality.json').read_text())
    if not quality['qualified']:
        raise ValueError('Additional layouts did not pass the registered quality criteria')
    ids=[];hashes=[]
    for bank in quality['banks'].values():
        for cohort in ('original','new'):
            ids.extend(bank[cohort])
            hashes.extend(row['digest'] for row in bank[cohort].values())
    if len(ids)!=len(set(ids)) or len(hashes)!=len(set(hashes)):
        raise ValueError('Duplicated source or evaluation layout')
    prev=root.parent/'repaint-forecast-pixels'/'upload'
    verify(prev,LOCK)
    upload=root/'upload';upload.mkdir(exist_ok=True)
    digests={};summary={}
    for panel,b in quality['banks'].items():
        for s in (0,1):
            orig=sorted(int(i) for i,v in b['original'].items() if sum(v['labels'][s]))
            loc={i:j for j,i in enumerate(orig)}
            matches=b['matched'];fresh=[i for _,i in matches]
            orig_replay=[loc[i] for i,_ in matches]
            assert len(set(orig_replay))==len(set(fresh))==len(matches)
            with np.load(prev/f'{panel}-{s}.npz') as z:
                counts=z['count'].tolist()
                assert counts==[sum(b['original'][str(i)]['labels'][s]) for i in orig]
                original=tuple(z[k] for k in ('raw','other','y','logit'))
            chunks=[original]
            for old,new in matches:
                assert (new-old)==(b['new_bank']-int(panel))*1000000
                chunk=training_rows(root/str(b['new_bank'])/f'{new}.npz',s)
                label=np.bincount(chunk[2].astype(int),minlength=2).tolist()
                assert label==b['new'][str(new)]['labels'][s]
                counts.append(len(chunk[2]));chunks.append(chunk)
            replay=np.asarray([*range(len(orig)),*orig_replay],int)
            x,other,y,logit=(np.concatenate(items) for items in zip(*chunks,strict=True))
            assert len(replay)==len(counts) and sum(counts)==len(x)==len(y)
            dest=upload/f'{panel}-{s}.npz'
            np.savez_compressed(dest,raw=x,other=other,y=y,logit=logit,count=counts,replay=replay,
                                ids=np.array(orig+fresh),replayed_ids=np.asarray(orig)[replay])
            digests[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
            summary[f'{panel}-{s}']=dict(slots=len(counts),repeated_distinct=len(orig),expanded_distinct=len(counts),
                repeated_distinct_labels=sum(counts[:len(orig)]),replay_slot_labels=int(np.asarray(counts)[replay].sum()),
                expanded_distinct_labels=len(y),sampled_labels_per_arm=3000*96)
    (root/'exposure.json').write_text(json.dumps(summary,indent=2)+'\n')
    Path(__file__).with_name(SCALE_LOCK).write_text(json.dumps(digests,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    prepare(parser.parse_args().root)
