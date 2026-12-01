"""Stage real foregrounds before and after physical removal at matched crop coordinates."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from dense_motion.quantity_density_inputs import patch


def stage(home):
    before=[];after=[];audit=[]
    previous=home/'quantity-mixed-density/upload/patches.npz'
    with np.load(previous) as z:crops=z['patches'];centers=z['centers']
    source=home/'quantity-successor-source';red=home/'quantity-successor-reduced'
    all_ids=np.ravel(json.loads((red/'admission.json').read_text())['ids'])
    cylinder_ids=np.concatenate([all_ids[all_ids%1000000//10000==c][:12] for c in range(4)])
    tile=home/'quantity-tile-removals-778'
    tile_ids=[r['ident'] for r in json.loads((tile/'preflight.json').read_text())['rows']]
    for family,ids in enumerate((cylinder_ids,tile_ids)):
        full_crops=[];reduced_crops=[];near_count=0;near_layouts=0
        for i in ids:
            if family:
                with np.load(tile/f'{i}.npz') as z:full,reduced,empty=z['full'],z['reduced'],z['empty']
                keep=np.ones((128,128),bool)
            else:
                with np.load(source/'films'/f'{i}.npz') as a,np.load(red/'films'/f'{i}.npz') as b:
                    full,reduced,empty=a['clips'],b['clips'],a['empty'];keep=a['box'].repeat(8,0).repeat(8,1)&~a['hopper']
            nearby=0
            for k,t in [(k,t) for k in range(8) for t in (0,4)]:
                im=full[k,t];rm=reduced[k,t]
                diff=abs(im.astype('i2')-rm).max(-1)*keep
                yy,xx=np.where(diff>10);y=int(round(yy.mean()));x=int(round(xx.mean()))
                isolated,center=patch(im,rm,keep)
                idx=len(full_crops)
                np.testing.assert_array_equal(crops[family,idx],isolated)
                np.testing.assert_allclose(center,centers[family,idx],atol=1e-5)
                views=[]
                for v in (im,rm):
                    c=abs(v.astype('i2')-empty).max(-1)*keep
                    views.append(np.pad(c,16)[y:y+32,x:x+32].clip(0,48).astype('u1'))
                full_crops.append(views[0]);reduced_crops.append(views[1])
                assert np.array_equal(views[0][isolated==0],views[1][isolated==0])
                neighbor=(views[1]>10)&(isolated<=10)
                nearby+=int(np.any(neighbor&(distance_transform_edt(isolated<=10)<=12)))
            near_count+=nearby;near_layouts+=int(nearby>0)
        before.append(full_crops);after.append(reduced_crops)
        audit.append(dict(nearby=near_count,layouts_with_neighbors=near_layouts,layouts=len(ids)))
    out=home/'quantity-context-density';dest=out/'upload';dest.mkdir(parents=True,exist_ok=True)
    dat=dest/'contexts.npz'
    np.savez_compressed(dat,patches=crops,centers=centers,before=np.array(before),after=np.array(after))
    digest=hashlib.sha256(dat.read_bytes()).hexdigest()
    passed=audit[0]['nearby']>=100 and audit[0]['layouts_with_neighbors']>=12
    d=dict(qualified=passed,affected=audit,sha256=digest)
    (out/'preflight.json').write_text(json.dumps(d,indent=2)+'\n')
    if passed:Path(__file__).with_name('context-inputs.sha256').write_text(digest+'\n')
    print(d)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('home',type=Path);stage(p.parse_args().home.resolve())
