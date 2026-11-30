"""Matched held-layout estimates for the preregistered coordinate comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np

from dense_motion.localized_probes import ARMS


def interval(mean, rep):
    return [float(mean), *np.quantile(rep,[.025,.975]).tolist()]


def assess(root):
    data = {a:np.load(root/a/'layouts.npz') for a in ARMS}
    summaries = {a:json.loads((root/a/'final.json').read_text()) for a in ARMS}
    err = np.load(root/'errors.npy')
    ids = data['native']['ids']
    assert len(np.unique(ids)) == 64
    for v in data.values():
        np.testing.assert_array_equal(v['ids'],ids)
    boot = np.random.default_rng(506).integers(len(ids),size=(10000,len(ids)))
    def coord(total,num):
        return interval(total.sum()/num.sum(),total[boot].sum(1)/num[boot].sum(1))
    def joint(a,b):
        d = a.astype(float)-b
        return interval(d.mean(),d[boot].mean(1))
    metrics,gates = {},{}
    for s in (0,1):
        for q in (0,1):
            k = f'{s}_{q}'
            rows = err[(err[:,1]==s)&(err[:,2]==q)]
            np.testing.assert_array_equal(rows[:,0],ids)
            matched, opportunities = rows[:,3:5].T
            m = {'coverage':coord(matched,opportunities)}
            metrics[k] = m
            for j,a in enumerate(ARMS):
                v = summaries[a]
                sig = v['signals'][k+'_two']
                m[a] = dict(center_error=coord(rows[:,5+j],matched),
                            single=v['systems'][k+'_one']['joint'],
                            paired=v['systems'][k+'_two']['joint'],
                            distinct_veto=sig[3]/sig[2], same_veto=sig[5]/sig[4],
                            matched_probes=sig[1]/sig[0])
            for a,b in [('fractional','rounded'),('fractional','native'),('rounded','native'),('marker','native')]:
                m[a+'_vs_'+b] = dict(
                    error_reduction=coord(rows[:,5+ARMS.index(b)]-rows[:,5+ARMS.index(a)],matched),
                    single_gain=joint(data[a][k+'_one'][:,0],data[b][k+'_one'][:,0]),
                    paired_gain=joint(data[a][k+'_two'][:,0],data[b][k+'_two'][:,0]))
        prom = metrics[f'{s}_1']
        tray = metrics[f'{s}_0']
        f = prom['fractional_vs_rounded']
        native = prom['fractional_vs_native']['paired_gain']
        audit = summaries['native']
        o,correct = audit['quality'][s]
        good = audit['verified']>=.95*64 and correct>=.95*o
        gates[s] = dict(witness=good,
                        fractional=good and f['error_reduction'][0]>=.03 and f['paired_gain'][0]>=.05 and f['paired_gain'][1]>0,
                        practical=good and native[0]>=.10 and native[1]>0 and tray['fractional_vs_native']['paired_gain'][0]>=-.05,
                        absolute=good and min(x['fractional']['paired'][0] for x in (tray,prom))>=.75)
    report = dict(layouts=len(ids), verified=summaries['native']['verified'], gates=gates, metrics=metrics)
    (root/'final.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    assess(p.parse_args().root)
