"""Score every training configuration with the same whole-layout criterion as on held films."""
import argparse,json
from pathlib import Path
import numpy as np

from dense_motion.learn_directional_motion import features
from dense_motion.passive_contact_score import evaluate,load_reader
from dense_motion.passive_proposal_ceiling import outcome
from dense_motion.localized_probes import read
from dense_motion.selected_contact_lessons import folder


def assess(root,motion):
    home=root.parent
    fit=home/'selected-contact-lessons'
    names=('original','adapted','uncertain','matched');nets={}
    for s in (0,1):
        for a in names:
            d=home/'directional-lesson-517/results' if a=='original' else fit/'results'
            stem='mixed_vector' if a in ('original','adapted') else a
            nets[s,a]=load_reader(d/f'{s}-{stem}-8000.pt')
    dest=root/motion;dest.mkdir(exist_ok=True);source=folder(home,motion)
    scores,data,verified,failed,_=evaluate(source,nets,names,509,dest,input_features=features,expected_layouts=96)
    possible=np.zeros((96,2,2),bool)
    with np.load(dest/'layouts.npz') as z:
        for j,ident in enumerate(z['ids']):
            if not verified[j]:continue
            possible[j]=True
            for (s,q,t,d,w),r in read(source/f'{ident}.pkl.gz')['rows'].items():
                if possible[j,s,q]:possible[j,s,q]=outcome(r)=='possible'
    result={}
    for s,q in np.ndindex(2,2):
        key=f'{s}_{q}';v={}
        for a in names:
            x=np.array(data[key+'_'+a])
            assert (x[:,0]<=possible[:,s,q]).all()
            z=scores[key+'_'+a]
            v[a]=dict(complete=int(x[:,0].sum()),count_only=int(x[:,1].sum()),per_query=z['per_world'],
                      by_size=z['by_size'])
        result[key]=dict(possible=int(possible[:,s,q].sum()),heads=v)
    return dict(layouts=96,verified=sum(verified),failed=[p.stem for p in failed],systems=result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('motion',choices=('radial','lateral'))
    a=p.parse_args();(a.root/f'{a.motion}.json').write_text(json.dumps(assess(a.root,a.motion),indent=2)+'\n')
