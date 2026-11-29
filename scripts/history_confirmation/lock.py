"""Freeze both held-out panels, raw formats, canonical target ledgers, and fit separation."""

import argparse
from pathlib import Path
from postlanding_score import read
from parent_crosscheck import sha
from paired_future_train import atomic_json
from history_confirmation.common import verify_rows
from postlanding_rules import identity


def lock(base):
    paths = {
        "payload": base / "history-82m/reserved/manifest.json",
        "open": base / "history-83m/open/manifest.json",
        "opaque": base / "history-83m/opaque/manifest.json",
    }
    ids = {
        k: verify_rows(read(p)["rows"], 82 if k == "payload" else 83)
        for k, p in paths.items()
    }
    assert ids["open"] == ids["opaque"] and not set(ids["open"]) & set(ids["payload"])
    source = {}
    for stage, root in [
        ("payload", base / "history-82m"),
        ("open", base / "history-83m"),
        ("opaque", base / "history-83m"),
    ]:
        gitfile = root / "frozen-protocol.md"
        q = read(root / "canonical-qualification.json")
        assert (
            q["layouts"] == 256
            and q["protocol"] == sha(gitfile)
            and q["source_qualification"] == sha(root / "qualification.json")
            and q["clean_ledger"] == sha(root / "canonical-inputs.json")
        )
        source[stage] = dict(
            qa=sha(root / "canonical-qualification.json"),
            clean_ledger=q["clean_ledger"],
            archive=sha(paths[stage].parent / "scenes.tar"),
        )
    fit = {}
    for p, name in [
        (base / "payload-fit-81m/manifest.json", "81M"),
        (base / "late-experience/payload/manifest.json", "73M"),
    ]:
        m = read(p)
        layouts = m.get("rows", m.get("fit"))
        observed = {x["seed"] for x in layouts}
        assert len(observed) == len(layouts) == 1024 and not observed & (
            set(ids["open"]) | set(ids["payload"])
        )
        fit[name] = sha(p)
    out = dict(
        panels={k: sha(p) for k, p in paths.items()},
        ordered_layouts={k: identity(v) for k, v in ids.items()},
        source=source,
        fit_manifests=fit,
        protocol=sha(base / "history-82m/frozen-protocol.md"),
        starting_rule=sha(
            base / "history-confirm/code/docs/2026-11-29-history-start.md"
        ),
    )
    destination = base / "history-confirm/frozen-inputs.json"
    if destination.exists() and read(destination) != out:
        raise ValueError("Frozen input ledger changed")
    atomic_json(destination, out)
    print(
        "Confirmed: 256 loaded/empty and 256 matched conventional layouts with zero overlap with each other or the two 1024-layout fit sets; all raw/canonical artifacts pinned.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    a = p.parse_args()
    lock(a.base)
