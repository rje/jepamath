"""Compare printed-address readers on the same complete grounded questions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import normalize
from dense_motion.quantity_print_fit import encoder
from dense_motion.quantity_printed_signs import NUM, SIGNS, encode, patch, reference
from dense_motion.quantity_sign_compare import logits
from dense_motion.quantity_sign_exam import compare_heads, winners
from dense_motion.quantity_three_signs import DEMOS, SETS, QUERY, one, frozen_operations

METHODS = ['tracked','shuffled','pixel','canonical with tracked addresses','given addresses',
           'canonical with given addresses','given operation and addresses']
HELD = {'3','7','10','×'}
NEW_QUERY = [(3,2),(6,1)]


def net(root, seed, name):
    model = encoder().eval()
    state = torch.load(root/f'{seed}-{name}.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    return model


def matching(ref, query, model):
    if model is None:
        sim = -((query[:, None] - ref[None])**2).mean((2,3))
    else:
        imgs = torch.tensor(np.concatenate([query, ref])[:,None], dtype=torch.float32)
        emb = normalize(model(imgs), dim=1).numpy()
        sim = emb[:len(query)] @ emb[len(query):].T
    ix = sim.argmax(1)
    ix[(sim == sim.max(1,keepdims=True)).sum(1) != 1] = -1
    return ix


def printed(rng, face, maps, queries, order):
    labels = [[],[],[],[]]
    truth = [[],[],[],[]]
    images = [[],[],[],[]]
    for n in order:
        glyph = NUM[maps[3][n]]
        images[3].append(encode(patch(rng,glyph,face)))
        labels[3].append(glyph)
        truth[3].append(n)
    for _ in SETS:
        for a,b in queries:
            for m in range(3):
                strip = Image.new('L',(168,48),255)
                for r,(role,idx) in enumerate(zip((NUM,SIGNS,NUM),(a-1,m,b-1))):
                    glyph = role[maps[r][idx]]
                    labels[r].append(glyph)
                    truth[r].append(idx)
                    strip.paste(patch(rng,glyph,face),(r*56,0))
                for r in range(3):
                    images[r].append(encode(strip.crop((r*56,0,(r+1)*56,48))))
    return list(map(np.stack,images)),list(map(np.array,labels)),list(map(np.array,truth))


def score(read, order, queries, routes, table, values, left, right, *, canonical=None, given=False):
    n = len(read[0])
    pos = np.arange(n)
    op = pos % 3
    contrast = pos // (len(queries)*3)
    indices = [np.maximum(x,0) for x in read]
    x,m,y,av = indices
    if canonical is not None:
        m = canonical[m]
    worked = np.array(SETS)[contrast,m]
    route = np.eye(3)[op] if given else routes[worked]
    pred = table[x,y]
    options = values[av]
    dist = abs(pred[:,:,None] - options[None,None,:])
    nearest = (dist == dist.min(-1,keepdims=True)).astype(float)
    nearest /= np.maximum(1,nearest.sum(-1,keepdims=True))
    targets = np.tile([t for a,b in queries for t in (a+b,a-b,a*b)],len(SETS))
    credit = (nearest * (order[None,None,:] == targets[:,None,None]-1) * route[:,:,None]).sum((1,2))
    valid = (read[0]>=0)&(read[1]>=0)&(read[2]>=0)&(left[x]>0)&(right[y]>0)
    credit *= valid & (read[3]>=0).all() & (options>0).all() & (values>0).all()
    return credit.reshape(len(SETS),len(queries),3)


@torch.inference_mode()
def run(home, bank):
    dest = home/f'quantity-sign-{bank}'
    dest.mkdir(exist_ok=True)
    if bank == 880 and not json.loads((home/'quantity-sign-878/decision.json').read_text())['qualified']:
        return
    cache = dest/'material.npz'
    if not cache.exists():
        if bank in (882,883,886,887):
            raise ValueError('Whole-problem films pending')
        with ProcessPoolExecutor(4) as pool:
            rows = list(pool.map(one,[(home,c,k,bank) for c in range(4) for k in range(6)]))
        ids,obs,decks = map(np.array,zip(*rows))
        np.savez_compressed(cache,ids=ids,obs=obs,decks=decks)
    with np.load(cache) as z:
        ids,obs,decks = (z[k] for k in ('ids','obs','decks'))
    cells = ids % 1000000 // 10000
    queries = NEW_QUERY if bank in (882,883,886,887) else QUERY
    rng = np.random.default_rng(bank-1 if bank in (883,887) else bank)
    all_hits,all_units = [],[]
    counts = np.zeros((2,2,3,4,2,2),int) # font, seed, reader, role, held, correct/total
    readers = [[net(home/'quantity-print-fit/results',s,v) for v in METHODS[:2]]+[None] for s in (0,1)]
    heads = [compare_heads(home/'quantity-sign-compare',s,'shared-risk')[0] for s in (0,1)]
    experts = [frozen_operations(home,s) for s in (0,1)]
    for i,c in enumerate(cells):
        j,k,l = [rng.choice(np.where(cells==z)[0]) for z in rng.permutation([v for v in range(4) if v!=c])]
        refs = [reference(rng,tokens) for tokens in (NUM,SIGNS,NUM,NUM)]
        maps = [rng.permutation(n) for n in (10,3,10,10)]
        meanings = [np.argsort(mp)[idx] for mp,(idx,_) in zip(maps,refs)]
        order = rng.permutation(10)
        hits,units = [],[]
        for face in (0,1):
            images,labels,truth = printed(rng,face,maps,queries,order)
            per_seed = []
            for s in (0,1):
                left,right,cal = decks[j,s],decks[k,s],decks[l,s]
                e = obs[i,:,s]
                cs = experts[s](np.tile(cal,(len(e),1)),e[:,0],e[:,1])
                route = winners(logits(heads[s],'shared-risk',torch.tensor(e,dtype=torch.float32),
                                torch.tensor(cs,dtype=torch.float32)).numpy()) * (e>0).all(1)[:,None]
                table = experts[s](np.tile(cal,(100,1)),left.repeat(10),np.tile(right,10)).reshape(10,10,3)
                def evaluate(read, **kw):
                    return score(read,order,queries,route,table,cal,left,right,**kw)
                controls = []
                for mi,model in enumerate(readers[s]):
                    predicted = []
                    for r in range(4):
                        ix = matching(refs[r][1],images[r],model)
                        mapped = np.where(ix>=0,meanings[r][ix],-1)
                        predicted.append(mapped)
                        held = np.isin(labels[r],list(HELD))
                        for h in (0,1):
                            mask = held == bool(h)
                            counts[face,s,mi,r,h] += [(mapped[mask] == truth[r][mask]).sum(),mask.sum()]
                    controls.append(evaluate(predicted))
                    if mi == 0:
                        canonical = evaluate(predicted,canonical=maps[1])
                controls.extend([canonical,evaluate(truth),evaluate(truth,canonical=maps[1]),evaluate(truth,given=True)])
                per_seed.append(np.stack(controls,-1))
            units.append(np.stack(per_seed,axis=-2))
            hits.append(units[-1].prod(axis=2))
        all_hits.append(hits)
        all_units.append(units)
    h = np.array(all_hits)
    v = h.mean(0)
    pal = np.stack([h[cells==c].mean(0) for c in range(4)])
    def floor(ix):
        return bool(v[...,ix].min()>=.75 and pal[[1,3],...,ix].min()>=.75)
    def margin(a,b):
        return float((v[...,a]-v[...,b]).min())
    worse = v[...,0].min((0,1,2)) - v[...,2].min((0,1,2))
    supplied = floor(4) and margin(4,5)>=.25
    full = floor(0) and margin(0,3)>=.25
    primary = full and floor(4) and margin(0,1)>=.25 and bool((worse>=.10).all())
    result = dict(qualified=primary if bank in (878,880) else supplied, supplied_address_pass=supplied,
                  fully_printed_pass=full, queries=queries,methods=METHODS,layouts=ids.tolist(),
                  axes='font, worked contrast, query, seed, method',joint=v.tolist(),by_palette=pal.tolist(),
                  worse_font_gain=worse.tolist(),tokens_axes='font, seed, reader, role, withheld, [correct,total]',
                  token_counts=counts.tolist(), per_operation=np.mean(all_units,0).tolist(),
                  deck_accuracy=(decks==np.arange(1,11)).mean(0).tolist(),
                  worked_accuracy=(obs==np.array([[a,b,{'plus':a+b,'minus':a-b,'times':a*b}[op]] for op,a,b in DEMOS])[None,:,None,:]).all(-1).mean(0).tolist())
    np.savez_compressed(dest/'scores.npz',layout=h,per_operation=all_units,counts=counts)
    (dest/'decision.json').write_text(json.dumps(result,indent=2))
    print(bank,result['qualified'], 'minimum by method',v.min((0,1,2)).round(3),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    p.add_argument('banks',type=int,nargs='+')
    args = p.parse_args()
    for bank in args.banks:
        run(args.home.resolve(),bank)
