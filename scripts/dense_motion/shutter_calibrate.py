"""Lock the allowed score change at a site using the original full-view training examples."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dense_motion.shutter_completion_fit import model,inputs


@torch.inference_mode()
def run(root):
    source=root.parent/'shutter-completion'
    tolerances={}
    for seed in (0,1):
        net=model().eval()
        net.load_state_dict(torch.load(source/'results'/f'{seed}-future.pt',map_location='cpu',weights_only=True))
        scores=[]
        for c in range(4):
            bank=np.load(source/'upload'/f'{c}.npz')
            assert (bank['ids']//1000000==404).all()
            full=bank['crops'][:,3::4]
            scores.extend(net(inputs(full,'cpu')).numpy().reshape(-1,4,2))
        tolerances[str(seed)]=float(np.quantile(abs(np.diff(scores,axis=-1)),.95))
    path=root/'tolerance.json'
    if path.exists():np.testing.assert_allclose(list(json.loads(path.read_text()).values()),list(tolerances.values()))
    path.write_text(json.dumps(tolerances,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
