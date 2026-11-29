"""Apply the preregistered count trigger and replay the original 110M forecasts on 118M."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
import tempfile

import numpy as np


def read(file):
    return json.loads(file.read_text())


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def compare(action, data, weights, historical, refs, results, sources):
    sys.path[:0] = [str(sources / "scripts"), str(sources / "src")]
    from jepatrain.placement_eval import intervals
    from paired_future_train import atomic_json
    from two_trip_choices import choices
    from two_trip_confirmation.run import networks
    from two_trip_confirmation.scoring import raw_score
    from windowed_memory.report import report

    root = results / "comparators"
    root.mkdir(exist_ok=True)
    complete = read(results / "complete.json")
    m = read(data / "manifest.json")
    pin = read(Path(__file__).with_name("test-identity.json"))["manifest"]
    if (
        complete["panel"] != pin
        or digest(data / "manifest.json") != pin
        or digest(weights / "models.json") != complete["models"]
    ):
        raise ValueError("Changed sequence learned results or test")
    original = read(historical / "models.json")
    expected = read(Path(__file__).with_name("baseline-identity.json"))
    if digest(historical / "models.json") != expected["original_models"]:
        raise ValueError("Historical models differ")
    parents = ("plain0", "plain1")
    gates = {}
    for p in parents:
        summary = results / f"{p}-summary.json"
        if digest(summary) != complete["parents"][p]["summary"]:
            raise ValueError("Changed primary count test")
        gates[p] = read(summary)["arms"]["true"]["criteria"]["count"]["four_way"]
    trigger = any(gates.values())
    info = dict(
        count_gate=gates,
        trigger=trigger,
        original_models=expected["original_models"],
        results={},
    )
    ids = [r["seed"] for r in m["rows"]]
    if trigger:
        for i, p in enumerate(parents):
            if action == "score":
                args = networks(historical, original, p, refs)
            allrows = []
            recurrent = []
            for start in range(0, 256, 16):
                part = m["rows"][start : start + 16]
                dest = root / f"{p}-{start:03}.json"
                if action == "score" and not dest.exists():
                    rows = []
                    for r in part:
                        path = data / r["file"]
                        if digest(path) != r["sha256"]:
                            raise ValueError("Changed held-out video")
                        with np.load(path) as z:
                            rows.append(
                                dict(
                                    seed=r["seed"],
                                    **raw_score(z, *args, eventwise=True),
                                )
                            )
                    atomic_json(
                        dest,
                        dict(
                            panel=pin,
                            weights=expected["original_models"],
                            parent=p,
                            rows=rows,
                        ),
                    )
                b = read(dest)
                seq = read(results / f"{p}-{start:03}.json")
                if (
                    (b["panel"], b["parent"], b["weights"])
                    != (pin, p, expected["original_models"])
                    or [v["seed"] for v in b["rows"]] != ids[start : start + 16]
                    or [v["seed"] for v in seq["rows"]] != ids[start : start + 16]
                ):
                    raise ValueError("Changed matched panel or weights")
                allrows += b["rows"]
                recurrent.extend(r["true"]["late"] for r in seq["rows"])
                if action == "score":
                    print("scenes_done", 512 + 256 * i + len(allrows), flush=True)
            learned = choices(recurrent)
            gains = {}
            for method in ("late", "sum"):
                baseline = choices([r["scores"][method] for r in allrows])
                gains[method] = {
                    name: intervals(learned[name] - baseline[name]) for name in learned
                }
            info["results"][p] = dict(
                original=report(allrows, ids), learned_minus_baseline=gains
            )
    file = root / "complete.json"
    if action == "score":
        atomic_json(file, info)
    elif read(file) != info:
        raise ValueError("Local baseline replay disagrees")
    print("Historical comparator trigger", trigger, gates, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["score", "audit"])
    for k in ("data", "weights", "historical", "refs", "results"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    archive = a.weights / "baseline-source.tar.gz"
    if (
        digest(archive)
        != read(Path(__file__).with_name("baseline-identity.json"))["source"]
    ):
        raise ValueError("Changed original scoring code")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(archive) as f:
            f.extractall(tmp, filter="data")
        compare(a.action, a.data, a.weights, a.historical, a.refs, a.results, Path(tmp))
