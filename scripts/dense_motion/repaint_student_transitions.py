"""Attribute each net grouping gain to a formerly feasible or impossible layout."""
import argparse,json
from pathlib import Path
import numpy as np
from dense_motion.repaint_student_fit import ARMS


def score(root,panel):
    source=root.parent/'native-repaint-student'
    with np.load(source/f'{panel}-layouts.npz') as saved:
        flags=saved['flags'][saved['valid']]
    assert not (flags[...,0] & ~flags[...,1]).any()
    report={}
    for a,s,q in np.ndindex(2,2,2):
        old,possible=flags[:,a,s,q,0].T
        methods={}
        for j,arm in enumerate(ARMS,1):
            new,can=flags[:,a,s,q,j].T
            recovered_impossible=int((~possible & new).sum())
            recovered_feasible=int((possible & ~old & new).sum())
            lost=int((old & ~new).sum())
            net=int(new.sum()-old.sum())
            assert net==recovered_impossible+recovered_feasible-lost
            methods[arm]=dict(original_impossible=int((~possible).sum()),newly_attainable=int((~possible & can).sum()),
                              newly_impossible=int((possible & ~can).sum()),recovered_from_impossible=recovered_impossible,
                              recovered_from_feasible=recovered_feasible,lost_correct=lost,net=net)
        report[f'{a}_{s}_{q}']=methods
    (root/f'{panel}.json').write_text(json.dumps(dict(verified=len(flags),systems=report),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('panel',type=int)
    a=p.parse_args();score(a.root,a.panel)
