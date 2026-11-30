"""Save held branch and two-location movies independently of the appearance fit."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from dense_motion.close_pair_paint_data import HELD
from dense_motion.conditional_image_data import BLUE
from dense_motion.departure_forecast_data import build_chain, queries, Reject
from dense_motion.painted_stock_memory import pack as pack_memory


def branch(root, cell):
    folder = root / 'branches' / f'cell-{cell}'
    folder.mkdir(exist_ok=True, parents=True)
    ids = []
    rejects = Counter()
    for rank in range(16):
        for attempt in range(1000):
            ident = 457000000 + cell * 200000 + rank * 1000 + attempt
            try:
                rows = {}
                for color, paint in enumerate((None, BLUE, (*HELD[2], 1.))):
                    for touching in (0, 1):
                        z = build_chain(ident, cell, rank, .85 if rank%2 == 0 else 1.15,
                                        bool(touching), 4, graph='branch', cap_evidence=True, paint_override=paint)
                        key = f'{color}_{touching}_'
                        coords, owner, events = zip(*(queries(z, w) for w in range(8)))
                        for k in ('movies', 'cap_masks', 'empty', 'box', 'hopper'):
                            rows[key+k] = z[k]
                        for k, value in [('coords', coords), ('owner', owner), ('events', events)]:
                            rows[key+k] = np.stack(value)
                        if color:
                            np.testing.assert_array_equal(rows[key+'owner'], rows[f'0_{touching}_owner'])
                        for w, frames in enumerate(z['departures']):
                            rows[key+f'depart{w}'] = frames
                break
            except Reject as err:
                rejects[str(err)] += 1
        else:
            raise RuntimeError((cell, rank, rejects))
        ids.append(ident)
        np.savez_compressed(folder / f'{ident}.npz', **rows)
        print(cell, rank, ident, flush=True)
    (folder / 'manifest.json').write_text(json.dumps(dict(ids=ids, rejected=rejects))+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('kind', choices=('branches','memory'))
    p.add_argument('cell', type=int)
    a = p.parse_args()
    if a.kind == 'branches':
        branch(a.root, a.cell)
    else:
        pack_memory(a.root/'memory', a.cell, panel=458)
