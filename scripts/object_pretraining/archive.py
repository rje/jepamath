"""Compare ordered original RGB clip payloads and bind adjacent archived JEPA weights."""

import hashlib
import json
import os
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from paired_future_train import atomic_json
from parent_crosscheck import sha

r = Path("/mnt/data/jepamath/object-pretraining")
base = r.parent
p1, p2 = (base / x for x in ("v4b_128", "v4b_128s"))


def read(p):
    return json.loads(p.read_text())


def compare(name):
    def inventory(root):
        h = hashlib.sha256()
        count = 0
        labels = 0
        with tarfile.open(root / "train/possible" / name) as t:
            for member in t:
                if member.name.endswith(".tokseg.npy"):
                    labels += 1
                if not member.name.endswith(".clip.npz"):
                    continue
                h.update(member.name.encode() + b"\0")
                h.update(hashlib.sha256(t.extractfile(member).read()).digest())
                count += 1
        return (count, h.hexdigest()), labels

    a, ap = inventory(p1)
    b, bp = inventory(p2)
    if a != b or ap != 0 or bp != a[0]:
        raise ValueError(f"Different frames, key order or label coverage in {name}")
    return dict(shard=name, clips=a[0], clip_digest=a[1], object_label_files=bp)


if __name__ == "__main__":
    m, n = (read(x / "manifest-train-possible.json") for x in (p1, p2))
    if m["source"] != n["source"] or m["shards"] != n["shards"]:
        raise ValueError("Pretraining archive metadata differs")
    with ThreadPoolExecutor(3) as pool:
        result = list(pool.map(compare, sorted(m["shards"])))
    if sum(x["clips"] for x in result) != 91556:
        raise ValueError("Wrong pretraining inventory")
    parents = {}
    differences = {}
    plain = read(base / "visible-rearrangements/train/inputs/manifest.json")["parents"]
    for i, suffix in enumerate(("", "-seed1")):
        src = base / "trackb" / f"cloud-v4b-128-mask05-100k{suffix}"
        ref = base / "trackb" / f"cloud-v4b-128-cw50-100k{suffix}"
        a, b = (read(x / "args.json") for x in (ref, src))
        diff = {
            k: [a.get(k), b.get(k)]
            for k in sorted(set(a) | set(b))
            if a.get(k) != b.get(k)
        }
        if (
            set(diff)
            - {"data", "mask_weight", "mask_negatives", "mask_tau", "mask_tokens"}
            or a["seed"] != b["seed"]
            or b["mask_weight"] != 0.5
        ):
            raise ValueError("Unexpected recipe changes")
        name = f"object{i}"
        dest = r / "refs" / name
        dest.mkdir(exist_ok=True, parents=True)
        parents[name] = {}
        for f in ("weights_100000.pt", "args.json"):
            if sha(ref / f) != plain[f"plain{i}"][f]:
                raise ValueError("Unmatched plain parent")
            if not (dest / f).exists():
                os.link(src / f, dest / f)
            parents[name][f] = sha(dest / f)
        differences[name] = diff
    atomic_json(
        r / "archive-audit.json",
        dict(
            clips=91556, shards=result, recipe_differences=differences, parents=parents
        ),
    )
    atomic_json(
        Path(__file__).with_name("parents.json"),
        dict(
            parents=parents,
            archive=sha(r / "archive-audit.json"),
            protocol=sha(r / "frozen-protocol.md"),
        ),
    )
    print("91,556 clip payloads checked in order; two privileged parents bound")
