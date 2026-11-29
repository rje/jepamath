"""Release 75M weights only after independently rechecking both complete 74M absolute gates."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import torch
from parent_crosscheck import sha
from screen_experience import read, identity
from screen_experience_results import analyze


def bind(study):
    p = study / "payload/manifest.json"
    m = read(p)
    held = study / "held/manifest.json"
    rows = read(held)["rows"]
    if (
        len(rows) != 256
        or len({r["seed"] for r in rows}) != 256
        or any(r["seed"] // 1_000_000 != 75 for r in rows)
        or sha(held.parent / "confirm.tar")
        != read(held)["qualification"]["archive_sha256"]
    ):
        raise ValueError("Invalid held panel")
    fit = set(r["seed"] for r in m["fit"] + m["ordinary"])
    if (
        fit.intersection(r["seed"] for r in rows)
        or sha(study / "frozen-protocol.md") != m["protocol"]
    ):
        raise ValueError("Protocol or split identity")
    info = {k: m[k] for k in ("parents", "anchors", "located", "varied")}
    info.update(
        held_manifest=sha(held),
        manifest=sha(p),
        protocol=m["protocol"],
        ordinary_passes={},
        intact={},
        permuted={},
        ordinary_reports={},
    )
    files = {}
    for i, arm in enumerate(("plain0", "plain1")):
        folder = study / f"s{i}"
        results = folder / "results"
        rp = folder / "analysis-100000.json"
        if not rp.is_file():
            raise ValueError(f"{arm} final 74M ordinary report unavailable")
        published = read(rp)
        expected = identity(p, arm)
        if published.get("ordinary_visible_pass") is not True:
            raise ValueError(f"{arm} missed the 74M gate")
        checked = analyze(p, results, arm, 100000)
        if published != checked or not all(
            checked["criteria"][f"{phase}/{light}"][k] is True
            for phase in ("early", "late")
            for light in ("lit", "unshadowed")
            for k in ("revealed", "site", "incoming", "return")
        ):
            raise ValueError(
                "Score evidence does not establish the complete absolute gate"
            )
        cert = read(results / "certificates.json")
        if cert["stamp"] != expected or cert["step"] != 100000 or cert["parent"] != arm:
            raise ValueError("Run certificate mismatch")
        for method in ("permuted", "intact"):
            src = results / f"head-{method}-100000.pt"
            score = results / f"{method}-100000.json"
            if cert["methods"][method] != {"scores": sha(score), "head": sha(src)}:
                raise ValueError("Checkpoint and scores not from the validated run")
            state = torch.load(src, map_location="cpu", weights_only=True)
            if (state["stamp"], state["step"], state["parent"], state["treatment"]) != (
                expected,
                100000,
                arm,
                method,
            ):
                raise ValueError("Wrong trained head")
            info[method][arm] = {"sha256": sha(src), "stamp": expected}
            files[f"{arm}-{method}.pt"] = src
        for name, section in (
            ("anchor", "anchors"),
            ("located", "located"),
            ("varied", "varied"),
        ):
            name = f"{arm}-{name}.pt"
            src = study / "payload" / name
            if sha(src) != m[section][arm]["sha256"]:
                raise ValueError("Original head identity")
            files[name] = src
        info["ordinary_passes"][arm] = True
        info["ordinary_reports"][arm] = sha(rp)
    dest = study / "qualified"
    if dest.exists():
        if read(dest / "weights.json") != info or any(
            sha(dest / n) != sha(f) for n, f in files.items()
        ):
            raise ValueError("Different existing frozen release")
        return
    with TemporaryDirectory(dir=study) as temp:
        work = Path(temp) / "bound"
        work.mkdir()
        for n, src in files.items():
            shutil.copyfile(src, work / n)
        (work / "weights.json").write_text(json.dumps(info, indent=1))
        work.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    bind(p.parse_args().study.resolve())
