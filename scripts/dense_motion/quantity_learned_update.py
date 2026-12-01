"""Learn an inventory forecast from a visible start, continuous cargo evidence, and a reveal."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class InventoryReader(nn.Module):
    def __init__(self, carry_start=False):
        super().__init__()
        self.carry_start = carry_start
        self.initial = nn.Linear(1,32)
        self.recurrent = nn.GRU(3,32,batch_first=True)
        self.quantity = nn.Linear(32,1)

    def start_state(self, count):
        return self.initial(count[:,None]).tanh()

    def end_state(self, start, sequence):
        recurrent_start = torch.zeros_like(start) if self.carry_start else start
        initial = self.start_state(recurrent_start)[None].contiguous()
        _, hidden = self.recurrent(sequence,initial)
        return hidden[0]

    def forward(self, start, sequence):
        change = self.quantity(self.end_state(start,sequence))[:,0]
        return start+change if self.carry_start else change


def training_arrays(arrays, seed, arm, two_transfers=False):
    x, start, target = [torch.as_tensor(arrays[key][:,seed],device='cuda',dtype=torch.float32) for key in ('x','start','target')]
    if arm=='blind':
        x = x.clone()
        x[:,:,:,1:] = 0
    if arm=='shuffled':
        perm_rng = np.random.default_rng(77011+seed)
        if two_transfers:
            perm = np.argsort(perm_rng.random((len(x),4)),axis=1)
        else:
            flip = perm_rng.integers(0,2,size=(len(x),x.shape[1]//2)).repeat(2,axis=1)
            perm = np.arange(x.shape[1])[None,:]^flip
        target = target.gather(1,torch.as_tensor(perm,device='cuda'))
    return x,start,target


def fit(arrays, seed, arm, dest, vary_delay=False, reversals=None, arrivals=None, higher_starts=None, carry_start=False, step_offset=0, state_lesson=None, empty_starts=None, continuations=None, carry_across=False, reader_factory=None, size_examples=None):
    torch.manual_seed(40981+seed)
    batch_rng = torch.Generator(device='cuda').manual_seed(90176+seed)
    delay_rng = np.random.default_rng(98211+seed)
    single = training_arrays(arrays,seed,arm)
    double = training_arrays(reversals,seed,arm,True) if reversals is not None else None
    repeated = training_arrays(arrivals,seed,arm,True) if arrivals is not None else None
    higher = training_arrays(higher_starts,seed,arm) if higher_starts is not None else None
    empty = training_arrays(empty_starts,seed,arm) if empty_starts is not None else None
    replays = {}
    rate_rng = np.random.default_rng(62039+seed)
    for examples, group in ((arrays,single),(higher_starts,higher),(empty_starts,empty)):
        if examples is not None and 'rates' in examples:
            variants = []
            for movie in examples['rates']:
                v = torch.as_tensor(movie[:,seed],device='cuda',dtype=torch.float32)
                if arm=='blind':
                    v = v.clone()
                    v[:,:,:,1:] = 0
                variants.append(v)
            replays[id(group[0])] = variants
    size_practice = training_arrays(size_examples,seed,arm) if size_examples is not None else None
    if continuations is not None:
        clips, starts, ends = (torch.cat([a,b]) for a,b in zip(single,higher))
        records = continuations[continuations[:,0] == seed,1:]
        # Each batch contains eight examples for each route/load combination.
        pools = [torch.as_tensor(records[(records[:,1]==a) & (records[:,3]==b)],
                                 device='cuda') for a in (0,1) for b in range(4)]
        pair_rng = torch.Generator(device='cuda').manual_seed(70131+seed)
    reader = (reader_factory() if reader_factory else InventoryReader(carry_start=carry_start)).cuda()
    optim = torch.optim.AdamW(reader.parameters(),lr=.001,weight_decay=.001)
    for step in range(1,3001):
        use_reversal = double is not None and step%2==0
        x,start,target = double if use_reversal else single
        if repeated is not None and step%4==0:
            x,start,target = repeated
        if higher is not None and step%8==1:
            x,start,target = higher
        if empty is not None and step%16==3:
            x,start,target = empty
        if size_practice is not None and step%8==5:
            x,start,target = size_practice
        layout = torch.randint(len(x),(64,),device='cuda',generator=batch_rng)
        case = torch.randint(x.shape[1],(64,),device='cuda',generator=batch_rng)
        if id(x) in replays:
            variants = replays[id(x)]
            x = variants[int(rate_rng.integers(len(variants)))]
        sequence = x[layout,case]
        if vary_delay and not use_reversal:
            total = int(delay_rng.integers(33))
            before = int(delay_rng.integers(total+1))
            after = total-before
            lead = sequence[:,:3].repeat(1,(before+2)//3,1)[:,:before]
            tail = sequence[:,-3:].repeat(1,(after+2)//3,1)[:,:after]
            sequence = torch.cat([lead,sequence,tail],dim=1)
        observed_start = start[layout,case]
        observed_end = target[layout,case]
        if continuations is not None and step % 8 == 5:
            selected = torch.cat([pool[torch.randint(len(pool),(8,),generator=pair_rng,device='cuda')]
                                  for pool in pools])
            a, first_case, b, second_case = selected.T
            hidden = reader.end_state(starts[a,first_case], clips[a,first_case])
            first = reader.quantity(hidden)[:,0]
            second_start = hidden if carry_across else reader.start_state(starts[b,second_case])
            _, second_hidden = reader.recurrent(clips[b,second_case], second_start[None].contiguous())
            second = reader.quantity(second_hidden[0])[:,0]
            loss = (F.smooth_l1_loss(first, ends[a,first_case]) +
                    F.smooth_l1_loss(second, ends[b,second_case])) * .5
        elif state_lesson and not use_reversal:
            final_state = reader.end_state(observed_start,sequence)
            loss = F.smooth_l1_loss(reader.quantity(final_state)[:,0],observed_end)
            quantities = torch.cat([observed_start,observed_end])
            canonical = reader.start_state(quantities)
            loss = loss + F.smooth_l1_loss(reader.quantity(canonical)[:,0],quantities)
            if state_lesson == 'aligned':
                loss = loss + F.mse_loss(final_state,canonical[len(observed_start):].detach())
        else:
            pred = reader(observed_start,sequence)
            loss = F.smooth_l1_loss(pred,observed_end)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(),1.)
        optim.step()
        if step%500==0:
            print('update_step', step_offset+(seed*3+('paired','shuffled','blind').index(arm))*3000+step, seed,arm,float(loss.detach()),flush=True)
    torch.save(reader.cpu().state_dict(),dest/f'{arm}{seed}.pt')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--vary-delay',action='store_true')
    p.add_argument('--reversals',type=Path)
    p.add_argument('--arrivals',type=Path)
    a=p.parse_args()
    a.destination.mkdir(parents=True,exist_ok=True)
    with np.load(a.source) as source:
        arrays={key:source[key] for key in source.files}
    assert set(arrays)=={'x','start','target'} and arrays['x'].shape==(1024,2,4,27,3)
    assert all(np.isfinite(arr).all() for arr in arrays.values())
    def load_pairs(path):
        if path is None:
            return None
        with np.load(path) as source:
            pairs={key:source[key] for key in source.files}
        assert set(pairs)=={'x','start','target'} and pairs['x'].shape==(128,2,4,51,3)
        assert all(np.isfinite(arr).all() for arr in pairs.values())
        return pairs
    reversals=load_pairs(a.reversals)
    arrivals=load_pairs(a.arrivals)
    if arrivals is not None and reversals is None:
        p.error('--arrivals requires the one-order reversal lesson')
    for seed in (0,1):
        for arm in ('paired','shuffled','blind'):
            fit(arrays,seed,arm,a.destination,a.vary_delay,reversals,arrivals)
    (a.destination/'fit.json').write_text(json.dumps(dict(layouts=len(arrays['x']),steps=3000,seeds=2,arms=3))+'\n')
