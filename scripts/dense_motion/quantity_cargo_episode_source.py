"""Generate fresh size-crossed layouts for learning cargo presence through time."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json
from dense_motion.quantity_uniform_delivery_source import cell_job

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    r=parser.parse_args().root;r.mkdir(parents=True,exist_ok=True)
    args=[(r,Path('configs/v4b_small.yaml'),'train',i) for i in range(4)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(partial(cell_job,namespace=1812000000,quota=16),args))
    rows=[row for entry in results for row in entry['rows']]
    assert len(rows)==len({r['seed'] for r in rows})==64
    (r/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
