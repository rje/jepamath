"""Bind 82M/83M test data exclusively to the two trained 81M 100k residual comparisons."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from parent_crosscheck import sha
from paired_future_train import atomic_json
from postlanding_rules import PARENTS
from postlanding_score import read
from postlanding_staging.audit import audit as direct_audit
from history_confirmation.lock import lock
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
from payload_history import HistoryCorrection

ROOT = Path("/mnt/data/jepamath/history-confirm")
FIT = ROOT.parent / "payload-history"
DATA = FIT / "payload"
SOURCES = "05cc1a0c4bb62626bd487ffaab7b36124a34e74e9abe7f2b29f599eea65bdec6"
CODE = {
    "payload_history.py": "b67959c9ee68533711e9042e30bf9664b02df0960ed98f906a788c17ee54f380",
    "spatial_motion.py": "9e3baffdec94123986e383475feed58287b3ad4dadc74e4a4f682f01d3130a2e",
}


def sha_stamp(digest, seed):
    return hashlib.sha256((digest + seed).encode()).hexdigest()


def check(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Identity mismatch for {path.name}")


def training_release(m):
    loc = ROOT.parent / "postlanding-80m"
    if not (loc / "open-audit.json").exists():
        raise SystemExit("80M open gate is pending")
    opened = direct_audit(loc, "open")
    family = "intact" if opened else "varied"
    required = {"80M-open"}
    if opened:
        if not (loc / "opaque-audit.json").exists():
            raise SystemExit("80M opaque gate is pending")
        qualified = direct_audit(loc, "opaque")
        required.add("80M-opaque")
        if qualified:
            claw = ROOT.parent / "empty-claw-confirm/results"
            if not (claw / "complete.json").exists():
                raise SystemExit("Direct 79M is pending")
            end = read(claw / "complete.json")
            each = {
                p: read(claw / f"{p}-summary.json")["summary"]["passed"]
                for p in PARENTS
            }
            if (
                end["passed"] != each
                or all(each.values())
                or end["both_pass"] is not False
            ):
                raise ValueError("81M training release is closed")
            check(claw / "complete.json", m["decision"]["79M-direct"]["complete"])
            required.add("79M-direct")
    if set(m["decision"]) != required or m["rest_family"] != family:
        raise ValueError("Incorrect starting family or source release")
    for key, stage in [("80M-open", "open"), ("80M-opaque", "opaque")]:
        if key in required:
            check(loc / f"{stage}-audit.json", m["decision"][key]["audit"])
            check(
                loc / f"{stage}-results/complete.json", m["decision"][key]["complete"]
            )
    return family


def bind():
    mp = DATA / "manifest.json"
    for i in range(2):
        if not (FIT / f"s{i}/results/complete.json").exists():
            raise SystemExit(f"81M parent {i} has no final checkpoint certificate")
    lock(ROOT.parent)
    pin = read(Path(__file__).with_name("frozen-inputs.json"))
    if pin != read(ROOT / "frozen-inputs.json"):
        raise ValueError("Held-out input digest changed")
    m = read(mp)
    full = sha(mp)
    if full != "8e83fc051d120ca3613674a87684a52a0d907f362adc1190b2b288822b515306":
        raise ValueError("Different preregistered 81M training manifest")
    if m["study"] != "81M-history-and-73M-rehearsal":
        raise ValueError("Wrong fitting dataset")
    family = training_release(m)
    check(DATA / "frozen-sources.json", SOURCES)
    frozen = read(DATA / "frozen-sources.json")
    if (
        m["draws"] != frozen["draws"]
        or m["rest"] != frozen[family]
        or any(m[k] != frozen[k] for k in ("anchors", "located", "parents"))
    ):
        raise ValueError("Altered training assignments or common source")
    for f, d in m["files"].items():
        check(DATA / f, d)
    for k, f in [("81M", "manifest-81.json"), ("73M", "manifest-73.json")]:
        check(DATA / f, pin["fit_manifests"][k])
    for name, k in [
        ("2026-11-29-history-confirm.md", "protocol"),
        ("2026-11-29-history-start.md", "starting_rule"),
    ]:
        check(DATA / name, pin[k])
    for f, d in CODE.items():
        check(ROOT / "code/scripts" / f, d)
        check(FIT / "code/scripts" / f, d)
    spec = {
        k: m[k]
        for k in ("parents", "rest", "located", "anchors", "rest_family", "decision")
    }
    spec.update(
        study="81M-loaded-history",
        step=100000,
        panels=pin["panels"],
        input_lock=sha(ROOT / "frozen-inputs.json"),
        fit_manifest=full,
        code_sha256=CODE,
        true={},
        swapped={},
        certificates={},
    )
    paths = {}
    for i, arm in enumerate(PARENTS):
        result = FIT / f"s{i}/results"
        cp = result / "certificate.json"
        c = read(cp)
        tag = sha_stamp(full, arm)
        expected = dict(
            study=m["study"],
            parent=arm,
            step=100000,
            stamp=tag,
            manifest_sha256=full,
            rest_family=family,
            models={k: m[k][arm] for k in ("parents", "anchors", "located", "rest")},
            files=m["files"],
            draws=m["draws"],
        )
        if any(c[k] != v for k, v in expected.items()) or read(
            result / "complete.json"
        ) != dict(stamp=tag, steps=100000, parent=arm, certificate_sha256=sha(cp)):
            raise ValueError("Wrong paired fit identity")
        spec["certificates"][arm] = sha(cp)
        refs = ROOT.parent / "site-choice-s0/payload" / arm
        for f, d in m["parents"][arm].items():
            check(refs / f, d)
        dim = read(refs / "args.json")["dim"]
        anchor = ContextResidual(dim)
        for key, stem in [
            ("anchors", "anchor"),
            ("located", "located"),
            ("rest", "rest"),
            ("true", "true"),
            ("swapped", "swapped"),
        ]:
            learned = key in ("true", "swapped")
            if learned:
                p = result / f"head-{key}-100000.pt"
                v = dict(sha256=c["methods"][key]["heads"]["100000"], stamp=tag)
                spec[key][arm] = v
            else:
                p = DATA / f"{arm}-{stem}.pt"
                v = m[key][arm]
            check(p, v["sha256"])
            state = torch.load(p, map_location="cpu", weights_only=True)
            if (
                state["step"] != 100000
                or state["stamp"] != v["stamp"]
                or learned
                and (state["arm"], state["parent"]) != (key, arm)
            ):
                raise ValueError("Wrong primary checkpoint")
            net = (
                HistoryCorrection(dim)
                if learned
                else (anchor if key == "anchors" else MotionForecast(dim, anchor))
            )
            net.load_state_dict(state["head"], strict=True)
            if any(not a.isfinite().all() for a in net.parameters()):
                raise ValueError("Nonfinite parameters")
            paths[f"{arm}-{stem}.pt"] = p
    dest = ROOT / "weights"
    if dest.exists():
        if read(dest / "models.json") != spec:
            raise ValueError("Previously bound models do not match")
        for name, path in paths.items():
            check(dest / name, sha(path))
    else:
        with TemporaryDirectory(dir=ROOT) as t:
            d = Path(t) / "binding"
            d.mkdir()
            for name, path in paths.items():
                shutil.copyfile(path, d / name)
            atomic_json(d / "models.json", spec)
            d.rename(dest)
    print(
        "Both primary 81M arms and starting heads bound; held panels remain separate.",
        flush=True,
    )


if __name__ == "__main__":
    bind()
