"""Build source-only matched relocation and duplication lessons from photographed single arrivals."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_fill_holes
from dense_motion.quantity_real_insert_source import read
from dense_motion.quantity_scene_stock_data import groups
from dense_motion.quantity_temporal_real_units import residual
from dense_motion.quantity_visible_records import components


def build(source, data, out):
    bank=groups(json.loads(source.read_text()),'train')
    rgb=[];records=[];failures=[]
    for scene,views in sorted(bank.items()):
        for view,paths in sorted(views.items()):
            empty,single=[read(data/path) for path in paths[:2]]
            regions=components(residual(empty,single)>=24,6)
            if not regions:
                failures.append([scene,view,'no region']);continue
            _,region=max(regions,key=lambda proposal:proposal[1].sum())
            region=binary_fill_holes(region)
            y,x=np.where(region);h,w=region.shape
            # Choose the shorter legal translation that separates the supports.
            offsets=[(0,int(np.ptp(x)+5)),(0,-int(np.ptp(x)+5)),
                     (int(np.ptp(y)+5),0),(-int(np.ptp(y)+5),0)]
            chosen=None
            for dy,dx in sorted(offsets,key=lambda off:abs(off[0])+abs(off[1])):
                if min(y+dy)>=0 and max(y+dy)<h and min(x+dx)>=0 and max(x+dx)<w:
                    chosen=dy,dx;break
            if chosen is None:
                failures.append([scene,view,'no full separated destination']);continue
            dy,dx=chosen
            start=empty.copy();start[region]=single[region]
            move=empty.copy();move[y+dy,x+dx]=single[region]
            copy=move.copy();copy[region]=single[region]
            assert np.array_equal(move[~region],copy[~region]) and np.any(move!=copy)
            rgb.append([start,move,copy]);records.append(dict(scene=scene,view=view,dy=dy,dx=dx,pixels=len(y)))
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'pairs.npz',rgb=np.asarray(rgb))
    (out/'manifest.json').write_text(json.dumps(dict(records=records,failures=failures),indent=2))
    print('Matched source pairs:',len(records),'across',len(set(q['scene'] for q in records)),'layouts; exclusions:',len(failures))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source','data','out'):p.add_argument(key,type=Path)
    a=p.parse_args();build(a.source,a.data,a.out)
