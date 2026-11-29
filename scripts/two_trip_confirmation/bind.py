"""Verify replicated precursor gates from raw distances and bind the single frozen family."""

import sys
from pathlib import Path
import hashlib
import shutil
from tempfile import TemporaryDirectory
from paired_future_train import atomic_json
from parent_crosscheck import sha
from postlanding_rules import PARENTS, identity, verify_block
from postlanding_score import read
from postlanding_staging.audit import audit as eighty
from history_confirmation.empty_results import summarize as single_payload
from history_confirmation.run import run as history_run
from two_trip_confirmation.rules import verify_rows

ROOT = Path("/mnt/data/jepamath/two-trip-score")
STIM = ROOT.parent / "two-trip-confirm"
DIRECT = ROOT.parent / "postlanding-80m"
CLAW = ROOT.parent / "empty-claw-confirm"
HISTORY = ROOT.parent / "history-confirm"
PROTOCOL = hashlib.sha256(
    (ROOT / "code/docs/2026-11-29-two-trip-confirmation.md").read_bytes()
).hexdigest()


def prior79():
    """Independent paired bootstrap and native absolute checks on all 512 model-layout matrices."""
    result = CLAW / "results"
    if not (result / "complete.json").exists():
        raise SystemExit("Direct 79M has no final decision")
    source = DIRECT / "weights"
    spec = read(source / "weights.json")
    # An unsupported remote result never substitutes for the original signed local open/opaque bytes.
    if not all(eighty(DIRECT, s) for s in ("open", "opaque")):
        raise SystemExit("Direct 80M gate is closed")
    panel = CLAW / "manifest.json"
    manifest = read(panel)
    ids = [x["seed"] for x in manifest["rows"]]
    if (
        sha(panel) != "851257ada56ace10e0800f1325cffd81eb8a0170886d1ad24b47592ea069d783"
        or len(set(ids)) != 256
    ):
        raise ValueError("Wrong 79M inventory")
    release = read(CLAW / "release/release.json")
    if release["models"] != identity(spec) or any(
        release[s] != read(DIRECT / f"{s}-audit.json") for s in ("open", "opaque")
    ):
        raise ValueError("Different 80M qualified models")
    answers = {}
    evidence = {}
    for arm in PARENTS:
        proof = identity(
            dict(
                panel=sha(panel),
                protocol=manifest["protocol_sha256"],
                model=identity(spec),
                release=identity(release),
                parent=arm,
            )
        )
        rows = []
        for begin in range(0, 256, 16):
            b = read(result / f"{arm}-{begin:03}.json")
            verify_block(b, proof, arm, "payload", ids[begin : begin + 16])
            rows += b["rows"]
        stats = single_payload(
            {
                w: [r["scores"][w] for r in rows]
                for w in ("visible", "pre", "early", "late", "still_late")
            }
        )
        summary = result / f"{arm}-summary.json"
        if read(summary) != dict(proof=proof, parent=arm, summary=stats):
            raise ValueError("Direct payload replay differs")
        answers[arm] = stats["passed"]
        evidence[arm] = sha(summary)
    complete = read(result / "complete.json")
    if (
        complete["models"] != identity(spec)
        or complete["passed"] != answers
        or complete["both_pass"] != all(answers.values())
        or complete["panel"] != sha(panel)
    ):
        raise ValueError("Direct 79M final gate mismatch")
    if not all(answers.values()):
        raise SystemExit("Direct 79M replicated fixed-path requirement failed")
    evidence.update(
        qualification=sha(result / "complete.json"),
        open80=sha(DIRECT / "open-audit.json"),
        opaque80=sha(DIRECT / "opaque-audit.json"),
    )
    return source, spec, evidence


def prior81():
    source = HISTORY / "weights"
    if not (source / "models.json").exists():
        raise SystemExit("81M coherent heads and their qualifications are pending")
    specs = read(source / "models.json")
    evidence = {}
    for stage in ("payload", "open", "opaque"):
        output = HISTORY / f"{stage}-results"
        if not (output / "complete.json").exists():
            raise SystemExit(f"81M {stage} outcome is pending")
        raw = ROOT.parent / (
            "history-82m/reserved" if stage == "payload" else f"history-83m/{stage}"
        )
        done = history_run(
            "audit",
            stage,
            source,
            raw,
            ROOT.parent / "site-choice-s0/payload",
            output,
            HISTORY / "release",
        )
        if (
            not done["intact_both_pass"]
            or stage == "payload"
            and not done["attribution_both_pass"]
        ):
            raise SystemExit(f"81M {stage} precursor failed")
        evidence[stage] = sha(output / "complete.json")
    return source, specs, evidence


def bind(family):
    if family not in ("direct", "history"):
        raise ValueError("Unknown frozen family")
    source, s, evidence = (prior79 if family == "direct" else prior81)()
    pinfile = Path(__file__).with_name("frozen-90m.json")
    if not pinfile.exists():
        raise SystemExit("90M physical panel fingerprint is pending")
    pin = read(pinfile)
    panel = STIM / "reserved/manifest.json"
    m = read(panel)
    ids = verify_rows(m["rows"])
    if (
        pin["manifest"] != sha(panel)
        or pin["archive"] != sha(STIM / "reserved/scenes.tar")
        or sha(STIM / "frozen-protocol.md") != PROTOCOL
        or pin["protocol"] != PROTOCOL
        or pin["ids"] != identity(ids)
    ):
        raise ValueError("Wrong 90M physical inputs")
    out = dict(
        family=family,
        step=100000,
        source_models=identity(s),
        eligibility=evidence,
        panels=pin,
        registration="8b1c51a",
        parents=s["parents"],
    )
    for t in ["anchors", "located"]:
        out[t] = s[t]
    out["rest"] = s["intact" if family == "direct" else "rest"]
    if family == "history":
        out.update(true=s["true"], code_sha256=s["code_sha256"])
    files = {}
    for arm in PARENTS:
        for role, key in [
            ("anchor", "anchors"),
            ("located", "located"),
            ("rest", "rest"),
        ] + ([("true", "true")] if family == "history" else []):
            name = "intact" if family == "direct" and role == "rest" else role
            path = source / f"{arm}-{name}.pt"
            if sha(path) != out[key][arm]["sha256"]:
                raise ValueError("Source head changed")
            files[f"{arm}-{role}.pt"] = path
    dest = ROOT / f"weights-{family}"
    if dest.exists():
        if read(dest / "models.json") != out or any(
            sha(dest / n) != sha(p) for n, p in files.items()
        ):
            raise ValueError("Existing qualified family changed")
    else:
        with TemporaryDirectory(dir=ROOT) as temp:
            d = Path(temp) / "models"
            d.mkdir()
            for n, p in files.items():
                shutil.copyfile(p, d / n)
            atomic_json(d / "models.json", out)
            d.rename(dest)
    print(
        f"Qualified {family} 100k heads, prerequisite raw scores and held panel provenance",
        flush=True,
    )


if __name__ == "__main__":
    bind(sys.argv[1])
