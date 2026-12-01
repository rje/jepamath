"""Count independently annotated sustained crossings of a fixed image region."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def crossings(folder, cam):
    meta = yaml.safe_load((folder/'meta.yaml').read_text())
    count = len(meta['object_ids'])
    stable = np.zeros(count, int)
    candidate = stable.copy()
    length = stable.copy()
    last = np.full(count, -1)
    last_visible = np.zeros(count, bool)
    events = []
    for t in range(meta['num_frames']):
        with np.load(folder/cam/f'label_{t:06d}.npz') as label:
            mask = label['seg_mask']
            width, height = mask.shape[::-1]
            image = label['obj_poses'][:, :3, 3] @ label['cam_K'].T
            x, y = (image[:, :2]/image[:, 2:]).T
        margin = np.min([x-.25*width, .75*width-x, y-.25*height, .75*height-y], axis=0)
        state = np.where(margin>=10, 1, np.where(margin<=-10, -1, 0))
        visible = np.bincount(mask.ravel(), minlength=count+1)[1:count+1] >= 100
        length = np.where(state==candidate, length+1, 1)
        candidate = state.copy()
        for j in range(count):
            if state[j]==0:
                continue
            if length[j]>=5 and stable[j]!=state[j]:
                if stable[j]:
                    events.append(dict(obj=meta['object_ids'][j], old_frame=int(last[j]), new_frame=t,
                                       delta=int(state[j]), visible=bool(last_visible[j] and visible[j])))
                stable[j] = state[j]
            if stable[j]==state[j] and length[j]>=5:
                last[j], last_visible[j] = t, visible[j]
    return dict(clip=folder.name, events=events)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('dataset', type=Path)
    a.add_argument('output', type=Path)
    args = a.parse_args()
    choices = json.loads((args.dataset/'selected.json').read_text())
    result = [crossings(args.dataset/seq, cam) for seq,cam in choices]
    args.output.write_text(json.dumps(result, indent=2)+'\n')
