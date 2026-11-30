"""Pair fresh assembly outcomes and previous crowded-scene outcomes over search radii."""
import argparse
import json
from pathlib import Path
import numpy as np
from learned_contributions.evaluate import draws
from motion_grouping.analyze import describe


def summarize(root,tag):
    out={}
    for radius in ('16','inf'):
        scores={}
        for size in ('small','large'):
            path=root/size
            base=np.load(path/f'{tag}-radius-12-layouts.npz')
            wide=np.load(path/f'{tag}-radius-{radius}-layouts.npz')
            for key in base:
                if key.endswith('_ids'):
                    np.testing.assert_array_equal(base[key],wide[key])
                    continue
                panel='assembly' if key.startswith('assembly_') else 'crowded'
                if size=='large' and panel=='crowded':continue
                rd=draws(4,16,420883 if panel=='assembly' else 410883)
                truth=np.array([1,2,2,3])+(0 if panel=='assembly' else 1)
                b=base[key]==truth
                w=wide[key]==truth
                gap=w.all(1).astype(float)-b.all(1)
                scores[(size if panel=='assembly' else 'retention')+'_'+key]=dict(
                    joint=describe(w.all(1),rd),direct=describe(w.mean(1),rd),joint_gain=describe(gap,rd))
        gates={}
        for key in scores:
            if not key.startswith('small_assembly_'):continue
            method=key.removeprefix('small_assembly_')
            small=scores[key];large=scores['large_assembly_'+method]
            if method.endswith('departures_graph'):
                gates[method]=bool(large['joint'][0]>=.95 and large['joint_gain'][0]>=.15 and small['joint_gain'][0]>=-.05)
            if 'departures' in method or 'physical' in method:continue
            retain=[scores['retention_crowded_'+d+'_'+method] for d in ('close','distant')]
            gates[method]=bool(all(z['joint'][0]>=.75 and z['direct'][0]>=.85 for z in [small,large])
                               and all(z['joint_gain'][0]>=-.05 for z in retain))
        out[radius]=dict(scores=scores,gates=gates)
    (root/f'{tag}-radius-summary.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tag')
    a=p.parse_args();summarize(a.root,a.tag)
