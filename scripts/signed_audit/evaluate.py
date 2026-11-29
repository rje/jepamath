"""Replay the original forecast against its fitted visual target and jittered candidates."""
from pathlib import Path
import argparse
import numpy as np
import torch
from paired_future_train import atomic_json
from parent_crosscheck import sha
from payload_history_cache import read
from signed_visual.evaluate import score_layout
from signed_visual.forecast import VisualUpdate, network_files
from signed_payload_choices import choices
from jepatrain.placement_eval import intervals

SOURCE = Path("/mnt/data/jepamath/signed-learning/results")


def run(stage, data, weights, refs, out):
    m = read(data/"manifest.json")
    pin = sha(data/"manifest.json")
    if pin != read(Path(__file__).with_name("identity.json"))["manifest"] or sha(weights/"models.json") != m["weights"]:
        raise ValueError("Audit inputs changed")
    bind = read(weights/"models.json")
    summary = {}
    for i,parent in enumerate(("plain0","plain1")):
        if stage == "score":
            nets = network_files(weights, refs, bind, parent)
            heads = {}
            for name,digest in m["models"][parent].items():
                p = data/name
                if sha(p) != digest:
                    raise ValueError("Checkpoint identity mismatch")
                d = torch.load(p, map_location="cpu", weights_only=True)
                if (name, d["parent"], d["stamp"]) != (f"{parent}-{d['arm']}-{d['step']}.pt",parent,bind["fit"][parent]["stamp"]):
                    raise ValueError("Unexpected checkpoint")
                h = VisualUpdate()
                h.load_state_dict(d["head"])
                heads[f"{d['arm']}-{d['step']}"] = h.eval().cuda()
        rows = []
        for n in range(0,512,16):
            block = m["rows"][n:n+16]
            path = out/f"{parent}-{n:03}.json"
            if stage == "score" and not path.exists():
                items = []
                for r in block:
                    p = data/r["file"]
                    if sha(p) != r["sha256"]:
                        raise ValueError("Changed movie")
                    with np.load(p) as z:
                        items.append(dict(seed=r["seed"], methods=score_layout(z,nets,heads,teacher_choices=True)))
                atomic_json(path,dict(manifest=pin,parent=parent,rows=items))
            v = read(path)
            if (v["manifest"],v["parent"],[r["seed"] for r in v["rows"]]) != (pin,parent,[r["seed"] for r in block]):
                raise ValueError("Invalid result block")
            rows.extend(v["rows"])
            if stage == "score":
                print("scenes_done",i*512+n+16,flush=True)
        if stage == "audit":
            for start in range(0,256,16):
                old = read(SOURCE / f"{parent}-{start:03}.json")["rows"]
                new = rows[256+start:256+start+16]
                for a,b in zip(old,new,strict=True):
                    if a["seed"] != b["seed"]:
                        raise ValueError("Retired scene mismatch")
                    for arm in ("true","swapped","base"):
                        key = arm if arm=="base" else arm+"-100000"
                        if not np.allclose(a["late"][arm],b["methods"][key]["bank"],rtol=0,atol=5e-6):
                            raise ValueError("Original 99M forecast failed replay")
        view = {}
        for split,items in (("fit",rows[:256]),("test",rows[256:])):
            method_results = {}
            for arm in items[0]["methods"]:
                measures = {}
                for bank in ("teacher","bank"):
                    d = [r["methods"][arm][bank] for r in items]
                    measures[bank] = {k:intervals(x) for k,x in choices(d).items()}
                method_results[arm] = measures
            view[split] = method_results
        summary[parent] = view
    if stage == "score":
        atomic_json(out/"summary.json",summary)
    elif summary != read(out/"summary.json"):
        raise ValueError("Recomputed report differs")
    print("Verified both parents on 256 fit and 256 held-out layouts",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("score","audit"))
    for k in ("data","weights","refs","out"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    run(a.stage,a.data,a.weights,a.refs,a.out)
