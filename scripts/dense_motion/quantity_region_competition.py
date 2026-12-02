"""Train an inventory reader with one allowable region for each photographed removal."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dense_motion.quantity_partial_stock_fit import StockReader, loss_for


def region_likelihood(scores, members, exactly_one):
    """One positive Bernoulli cell or any positive cell, conditional on region membership."""
    active = members.flatten(2).any(2)
    summed = (F.softplus(scores[:, None]) * members).sum((-2, -1))
    if exactly_one:
        # Empty bags have no term. Keep their logsumexp finite for backpropagation.
        logits = scores[:, None].masked_fill(~members, -1e4)
        terms = summed - logits.flatten(2).logsumexp(-1)
    else:
        terms = -torch.log((-torch.expm1(-summed)).clamp_min(1e-12))
    return (terms * active).sum() / active.sum().clamp_min(1)


def object_loss(field, labels, target_offsets, exactly_one):
    scores = field[:, 0]
    ids = torch.arange(1, 7, device=field.device)[None, :, None, None]
    members = labels[:, None] == ids
    likelihood = region_likelihood(scores, members, exactly_one)
    active = members.flatten(2).any(-1)
    negatives = F.softplus(scores).masked_fill(labels > 0, 0).flatten(1).sort(descending=True).values
    counts = (8 * active.sum(1)).clamp_min(8).minimum((labels == 0).sum((1, 2)))
    ranks = torch.arange(negatives.shape[1], device=field.device)
    background = ((negatives * (ranks[None] < counts[:, None])).sum(1) / counts.clamp_min(1)).mean()

    # Stop the offset term from choosing which site wins a region.
    logits = scores.detach()[:, None].masked_fill(~members, -1e4)
    weights = torch.softmax(logits.flatten(2), -1).reshape_as(logits) * members
    errors = F.smooth_l1_loss(field[:, 1:], target_offsets, reduction='none').mean(1)
    offset = (weights * errors[:, None]).sum() / active.sum().clamp_min(1)
    return likelihood + background + offset


def fit(photos, extra, output, arms=('point','presence','one'), updates=2400, checkpoint_steps=(), progress=0):
    with np.load(photos/'lessons.npz') as archive:
        synthetic = archive['partial']
        ns = archive['n']
        data = {k: torch.from_numpy(archive[k]).cuda() for k in ('images','films','masks','offsets','background')}
    with np.load(extra/'regions.npz') as archive:
        bags = torch.from_numpy(archive['regions']).cuda()
        offsets = torch.from_numpy(archive['offsets']).cuda().float()
    core = np.flatnonzero(~synthetic)
    supplement = np.flatnonzero(synthetic)
    assert len(supplement) == len(bags)
    rgb = data['images'].permute(0,3,1,2).float()/255
    output.mkdir(parents=True,exist_ok=True)
    for seed in (0,1):
        for arm in arms:
            torch.manual_seed(20500+seed)
            rng = np.random.default_rng(20500+seed)
            net = StockReader().cuda()
            opt = torch.optim.Adam(net.parameters(),lr=.001)
            for step in range(1,updates+1):
                which = rng.integers(len(bags),size=12)
                idx = np.r_[rng.choice(core,12),supplement[which]]
                n = ns[idx]
                mid = 1+(rng.random(24)*(n-1)).astype(int)
                flip = torch.as_tensor(rng.integers(2,size=24),device=rgb.device)
                gain = torch.as_tensor(rng.uniform(.8,1.2,size=(24,1,1,1)),dtype=rgb.dtype,device=rgb.device)
                def view(t):
                    v = rgb[data['films'][idx,t]]
                    return (torch.where(flip[:,None,None,None].bool(),v.flip([-1]),v)*gain).clamp(0,1)
                field = net(view(0),view(mid),view(n))
                mask = data['masks'][idx,0,flip]
                off = data['offsets'][idx,0,flip]
                bg = data['background'][idx,flip]
                real = loss_for(field[:12],mask[:12],off[:12],bg[:12])
                if arm == 'point':
                    additional = loss_for(field[12:],mask[12:],off[12:],bg[12:])
                else:
                    labels = bags[which]
                    targets = offsets[which]
                    mirror = targets.flip([-1]).clone()
                    mirror[:,1] = .5-mirror[:,1]
                    labels = torch.where(flip[12:,None,None].bool(),labels.flip([-1]),labels)
                    targets = torch.where(flip[12:,None,None,None].bool(),mirror,targets)
                    additional = object_loss(field[12:],labels,targets,arm=='one')
                opt.zero_grad()
                (.5*(real+additional)).backward()
                opt.step()
                progress += 1
                if step%200==0: print('operator_step',progress,flush=True)
                if step in checkpoint_steps:
                    torch.save(net.state_dict(),output/f'{seed}-{arm}-{step}.pt')
            if checkpoint_steps:
                torch.save(dict(step=updates,model=net.state_dict(),optimizer=opt.state_dict(),
                                numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state()),output/f'{seed}-{arm}-resume.pt')
            torch.save(net.cpu().state_dict(),output/f'{seed}-{arm}.pt')
    return progress


if __name__ == '__main__':
    fit(*map(Path,sys.argv[1:]))
