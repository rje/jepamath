"""Pin inherited frozen forecasters and matched true futures before any 77M evaluation."""

import argparse
import hashlib
import json
import shutil
import tarfile
import time
from pathlib import Path
import numpy as np
import torch
from paired_future_train import atomic_json
from parent_crosscheck import sha

ROUTER = "8d1d6c4b215fa2f5c9527e7dee9743614defc416d3037377a80b150aba5547c0"


def read(f):
    return json.loads(f.read_text())


def package(r):
    prev = r.parent / "phase-routing"
    p = r / "payload"
    p.mkdir(exist_ok=True)
    rp = prev / "payload/manifest.json"
    if sha(rp) != ROUTER:
        raise ValueError("Inherited router data changed")
    base = read(rp)
    m = {k: base[k] for k in ("parents", "anchors", "located", "varied")}
    m.update(source_router=ROUTER, protocol_sha256=sha(r / "frozen-protocol.md"))
    for i, arm in enumerate(("plain0", "plain1")):
        for t in ("anchor", "located", "varied"):
            meta = m["anchors" if t == "anchor" else t][arm]
            pth = prev / f"payload/{arm}-{t}.pt"
            state = torch.load(pth, map_location="cpu", weights_only=True)
            if (
                sha(pth) != meta["sha256"]
                or state["step"] != 100000
                or state["stamp"] != meta["stamp"]
            ):
                raise ValueError("Inherited checkpoint identity")
            if t != "anchor":
                study = r.parent / (
                    "phase-coverage" if t == "varied" else "patch-focus"
                )
                cp = study / f"s{i}/{t}-100000-provenance.json"
                if (
                    sha(cp) != meta["certificate_sha256"]
                    or read(cp)["sha256"]["head"] != meta["sha256"]
                ):
                    raise ValueError("Inherited certificate changed")
            shutil.copyfile(pth, p / pth.name)
    mixed = r.parent / "mixed-motion/payload"
    patch = r.parent / "patch-focus/payload"
    m["fit_manifest_sha256"] = sha(mixed / "manifest.json")
    pm = read(patch / "manifest.json")
    if m["fit_manifest_sha256"] != pm["mixed_manifest_sha256"]:
        raise ValueError("Incorrect training-set identity")
    m["weights_sha256"] = sha(patch / "weights.npz")
    if m["weights_sha256"] != pm["weights_sha256"]:
        raise ValueError("Wrong fit-only patch weights")
    shutil.copyfile(patch / "weights.npz", p / "weights.npz")
    fit = [
        v
        for v in read(mixed / "manifest.json")["rows"]
        if v["split"] == "fit" and v["family"] == "ordinary"
    ]
    if len(fit) != 2048 or fit != [
        v for v in pm["rows"] if v["split"] == "fit" and v["family"] == "ordinary"
    ]:
        raise ValueError("Mismatch with original ordinary fit movies")
    m["rows"] = fit.copy()
    known = {v["seed"] for v in fit + base["rows"] + pm["rows"]}
    rejects = {}
    cells = {}
    paths = {v["file"]: v for v in fit}
    tmp = p / "scenes.tmp"
    with tarfile.open(tmp, "w") as tar:
        with tarfile.open(mixed / "scenes.tar", "r|") as old:
            for ent in old:
                item = paths.pop(ent.name, None)
                if item is None:
                    continue
                import io

                b = old.extractfile(ent).read()
                if hashlib.sha256(b).hexdigest() != item["sha256"]:
                    raise ValueError("Changed fit scene")
                ent.name = "scenes/" + ent.name
                tar.addfile(ent, io.BytesIO(b))
                if not paths:
                    break
        if paths:
            raise ValueError("Missing fit scenes")
        print("Matched all 2,048 archived true-future groups", flush=True)
        for c in range(4):
            folder = r / "ordinary-confirm"
            path = folder / f"test-{c}/manifest.json"
            while not path.is_file():
                time.sleep(3)
            part = read(path)
            cells[c] = sha(path)
            rejects[c] = part["rejects"]
            if len(part["rows"]) != 128:
                raise ValueError("Bad fresh cell")
            for v in part["rows"]:
                seed = v["seed"]
                source = folder / v["file"]
                if (
                    not 77000000 + 10000 * c <= seed < 77000512 + 10000 * c
                    or seed in known
                    or v["start"] != 1 + c // 2
                    or v["hopper"] != ("left", "right")[c % 2]
                    or v["shadows"] != "both"
                    or min(v["approach_gaps_m"]) <= 0.02
                    or sha(source) != v["sha256"]
                ):
                    raise ValueError("Invalid fresh scene or physics")
                known.add(seed)
                with np.load(source) as z:
                    for light in ("lit", "unshadowed"):
                        q = z[light + "_queries"]
                        h = z[light + "_hopper"]
                        if (
                            q.shape != (3, 32, 128, 128, 3)
                            or z[light + "_alternatives"].shape != (12, 4, 128, 128, 3)
                            or not all(np.array_equal(q[0, :12], s[:12]) for s in q[1:])
                        ):
                            raise ValueError("Unexpected ordinary histories")
                        if (
                            max(
                                ((q[1, [15, 16]] != q[2, [15, 16]]).any(-1) & ~h).sum(
                                    (1, 2)
                                )
                            )
                            < 6
                        ):
                            raise ValueError("No visible route difference")
                dest = "confirm/" + v["file"]
                m["rows"].append(dict(v, cell=c, file=dest, split="confirm"))
                tar.add(source, arcname="scenes/" + dest)
    tmp.replace(p / "scenes.tar")
    atomic_json(p / "manifest.json", m)
    atomic_json(
        r / "qualification.json",
        dict(
            cells=[128] * 4,
            fit=2048,
            test=512,
            rejects=rejects,
            cell_hashes=cells,
            protocol=m["protocol_sha256"],
            archive_sha256=sha(p / "scenes.tar"),
            manifest_sha256=sha(p / "manifest.json"),
        ),
    )
    print(
        "Verified 512 fresh layouts, 2,048 fit scenes, weights and frozen experts",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    package(parser.parse_args().root)
