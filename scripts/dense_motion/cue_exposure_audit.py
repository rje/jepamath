"""Audit the distribution of cue conflicts and physical labels behind fusion transfer."""
import argparse
from pathlib import Path
import json
import numpy as np
from dense_motion.conditional_image_model import features,readers,votes,read


def audit(root):
    result={};home=root.parent;source=home/'conditional-image'
    for s in (0,1):
        b=np.load(source/'upload'/f'{s}.npz')
        data=[('training_'+str(panel),b['x'][b['family']==i],b['y'][b['family']==i]) for i,panel in enumerate((435,439,445))]
        mot,app=readers(home,s)
        for title,folder in [('crowd',source/'crowd/held'),('shapes',source/'assemblies/held')]:
            bank=read(folder,s);x=features(bank,mot,app);labels=bank['y']
            if title=='crowd':data.append((title,x,labels));continue
            rows=bank['rows'];kind=np.repeat(rows[:,2],rows[:,-2])
            for g,t in enumerate(('branch_tabs','branch_touch','weak','matched')):
                data.append((t,x[kind==g],labels[kind==g]))
        for name,x,y in data:
            valid=np.isfinite(y);x=x[valid];bound=y[valid]==0;heads=votes(source,x,s)
            m=x[:,0]<0;a=x[:,1]<0;old=heads['fixed'];new=heads['image']
            for mi,ai in ((1,1),(1,0),(0,1),(0,0)):
                sel=(m==mi)&(a==ai);k=f'{s}_{name}_m{mi}a{ai}'
                good=old==bound;now=new==bound
                result[k]=dict(n=int(sel.sum()),bound=int((sel&bound).sum()),split=int((sel&~bound).sum()),heads_correct=int((sel&now).sum()),
                    errors_fixed=int((sel&~good&now).sum()),errors_created=int((sel&good&~now).sum()))
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);audit(p.parse_args().root)
