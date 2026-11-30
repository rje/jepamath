"""Group the predicted foreground by fixed-threshold label or learned affinities."""

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from motion_affinity.features import edge_inputs


def components(pred, src, dst):
    valid = pred != 0
    if not valid.any():
        return np.zeros((0, *pred.shape), bool)
    nodes = np.full(pred.shape, -1, dtype=int)
    nodes[valid] = np.arange(valid.sum())
    graph = coo_matrix(
        (np.ones(len(src), bool), (nodes.ravel()[src], nodes.ravel()[dst])),
        shape=(int(valid.sum()),) * 2,
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    kept = np.flatnonzero(np.bincount(labels) >= 8)
    out = np.zeros((len(kept), *pred.shape), bool)
    out[:, valid] = labels[None, :] == kept[:, None]
    return out


@torch.inference_mode()
def group(im, pred, models):
    pairs = list(edge_inputs(im, pred, np.zeros_like(pred)))
    coords = [b[0] for b in pairs]
    x = np.concatenate([b[1] for b in pairs])
    src = np.concatenate([ay * pred.shape[1] + ax for ay, ax, _, _ in coords])
    dst = np.concatenate([by * pred.shape[1] + bx for _, _, by, bx in coords])
    masks = {"membership": x[:, 27] > 0}
    t = torch.from_numpy(x)
    for name, net in models.items():
        masks[name] = (net(t, name == "structure") >= 0).numpy()
    return {name: components(pred, src[m], dst[m]) for name, m in masks.items()}
