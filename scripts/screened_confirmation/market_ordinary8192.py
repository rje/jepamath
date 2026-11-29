"""Cost comparison on previously successful machines, including requested disk and transfer."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import argparse, dataclasses, json
from urllib.parse import quote
from cloudrun import cli
from cloudrun.config import load_job, load_project
from cloudrun.creds import vast_key
from cloudrun.vast import Vast, eligible, episode_cost, rank

r = Path("/mnt/data/jepamath/hidden-one")
# A machine is eligible only if one of our cloud-supervised episodes on it has exited 0.
jobs = [json.loads(p.read_text()) for p in (r.parent / "cloud/state").glob("*.json")]
known = sorted(
    {
        e["machine"]
        for j in jobs
        for e in j["episodes"]
        if e.get("end_reason") == "job exited 0"
        and e.get("gpu") in ("RTX 3090", "RTX 4090")
        and e.get("machine")
        and e.get("start", 0) > datetime.now(timezone.utc).timestamp() - 48 * 3600
    }
)


def query(mode, gpu, known_hosts, storage):
    return dict(
        type=mode,
        machine_id={"in": known_hosts},
        gpu_name={"eq": gpu},
        num_gpus={"eq": 1},
        verified={"eq": True},
        rentable={"eq": True},
        rented={"eq": False},
        allocated_storage=storage,
        limit=250,
        order=[["dph_total", "asc"]],
    )


def offered(vast, q):
    return vast.call("GET", "/bundles/?q=" + quote(json.dumps(q))).get("offers", [])


def compare(profile="ordinary8192"):
    m = load_job(f"cloud/jobs/hidden-one-{profile}.toml").machine
    if profile.startswith("two-trip-"):
        family = profile.split("-")[-1]
        sources = [r.parent / "two-trip-confirm/reserved", r / f"weights-{family}"]
    elif profile.startswith("history-"):
        stage = profile.split("-")[-1]
        folder = r.parent / ("history-82m" if stage == "payload" else "history-83m")
        sources = [
            folder / ("reserved" if stage == "payload" else stage),
            r / "weights",
        ]
        if stage == "opaque":
            sources.append(r / "release")
    elif profile.startswith("postlanding-"):
        stage = profile.split("-")[-1]
        sources = [r / stage, r / "weights"]
        if stage == "opaque":
            sources.append(r / "release")
    else:
        sources = [r / "reserved", r / f"qualified-{profile}"]
    sources.extend(
        [
            r.parent / "site-choice-s0/payload/plain0",
            r.parent / "site-choice-s0/payload/plain1",
        ]
    )
    incoming = (
        sum(p.stat().st_size for d in sources for p in d.glob("*") if p.is_file()) / 1e9
    )
    api = Vast(vast_key(load_project("cloud/cloudrun.toml").vast_env))

    def search(v):
        mode, gpu = v
        rows = []
        for o in eligible(offered(api, query(mode, gpu, known, m.min_disk_gb)), m):
            if o.get("machine_id") not in known:
                continue
            floor = float(o.get("min_bid") or 0)
            disk = float(o["storage_total_cost"])
            if mode == "bid":
                if floor <= 0 or floor > m.max_price_per_gpu:
                    continue
                bid = min(round(floor * m.bid_multiplier, 4), m.max_price_per_gpu)
                rate = bid + disk
            else:
                bid = None
                rate = float(o["dph_total"])
                if rate > m.max_price_per_gpu:
                    continue
            total = (
                m.episode_hours * rate
                + incoming * o["inet_down_cost"]
                + m.upload_gb * o["inet_up_cost"]
            )
            rows.append(
                dict(
                    mode=mode,
                    gpu=gpu,
                    offer=o["id"],
                    machine=o["machine_id"],
                    location=o.get("geolocation"),
                    bid=bid,
                    floor=floor,
                    rate=rate,
                    disk=disk,
                    estimated=total,
                )
            )
        return rows

    with ThreadPoolExecutor(4) as pool:
        rows = sorted(
            sum(
                pool.map(
                    search,
                    [
                        (m, g)
                        for m in ("bid", "on-demand")
                        for g in ("RTX 3090", "RTX 4090")
                    ],
                ),
                [],
            ),
            key=lambda row: row["estimated"],
        )
    best = {
        mode: next((o for o in rows if o["mode"] == mode), None)
        for mode in ("bid", "on-demand")
    }
    path = r / f"quote-{profile}.json"
    path.write_text(
        json.dumps(
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                incoming_gb=incoming,
                estimated_hours=m.episode_hours,
                successful_machines=known,
                best=best,
                offers=rows,
            ),
            indent=1,
        )
    )
    print(json.dumps(best, indent=1), flush=True)


def launch(mode, allow, act, profile="ordinary8192", max_estimate=None):
    if not set(allow) <= set(known):
        raise ValueError("Unverified host requested.")

    if mode == "bid":
        import cloudrun.vast as vast_module

        def strict_bid(o, machine):
            floor = float(o.get("min_bid") or 0)
            cap = machine.max_price_per_gpu * machine.num_gpus
            if not 0 < floor <= cap:
                return None
            return round(min(floor * machine.bid_multiplier, cap), 4), False

        vast_module.planned_rate = strict_bid

    class ProvenHost(Vast):
        def instances(self):
            listing = super().instances()
            for item in listing:
                if (
                    str(item.get("label", "")).startswith(
                        f"cloudrun:hidden-one-{profile}:"
                    )
                    and item.get("is_bid") is not None
                    and item.get("dph_total") is not None
                ):
                    result = dict(
                        instance=item["id"],
                        machine=item.get("machine_id"),
                        mode="bid" if item["is_bid"] else "on-demand",
                        rate=item.get("dph_total"),
                        base_rate=item.get("dph_base"),
                        bid_floor=item.get("min_bid"),
                        utc=datetime.now(timezone.utc).isoformat(),
                    )
                    if result["mode"] != mode:
                        # Use the unwrapped client to avoid recursive checks while closing the unexpected rental.
                        wrong = r / f"contract-mismatch-{profile}.json"
                        wrong.write_text(json.dumps(result, indent=1))
                        Vast(self._key).destroy(result["instance"])
                        raise ValueError(
                            f"Live contract mode differs from the authorized request: {result}"
                        )
                    receipt = r / f"contract-{profile}.json"
                    if not receipt.exists():
                        receipt.write_text(json.dumps(result, indent=1))
            return listing

        def rent(self, offer_id, body):
            if mode == "bid" and not (body.get("price") or 0) > 0:
                raise ValueError(
                    "Interruptible contract requires an explicit positive bid"
                )
            if mode == "on-demand" and "price" in body:
                raise ValueError("Unexpected price bid for an on-demand contract")
            print(
                f"verified rent request mode={mode} offer={offer_id} explicit_bid={body.get('price')}",
                flush=True,
            )
            return super().rent(offer_id, body)

        def search(self, m, gpu):
            rows = offered(self, query(mode, gpu, allow, m.min_disk_gb))
            rows = [o for o in rows if o.get("machine_id") in allow]
            if max_estimate is None:
                return rows
            down = json.loads((r / f"quote-{profile}.json").read_text())["incoming_gb"]
            return [
                o
                for rate, on_demand, o in rank(rows, m, down)
                if episode_cost(
                    rate + (0 if on_demand else o["storage_total_cost"]), o, m, down
                )
                <= max_estimate
            ]

    orig = cli.load_job

    def adjusted(path):
        j = orig(path)
        return dataclasses.replace(
            j, machine=dataclasses.replace(j.machine, interruptible=mode == "bid")
        )

    cli.Vast = ProvenHost
    cli.load_job = adjusted
    return cli.main(
        ["launch", f"hidden-one-{profile}", "--yes"]
        if act
        else ["plan", f"hidden-one-{profile}"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("bid", "on-demand"))
    p.add_argument("--machines", type=int, nargs="+")
    p.add_argument("--launch", action="store_true")
    p.add_argument("--max-estimate", type=float)
    p.add_argument(
        "--profile",
        choices=(
            "ordinary8192",
            "patch-focus",
            "phase",
            "routing",
            "postlanding-open",
            "postlanding-opaque",
            "history-payload",
            "history-open",
            "history-opaque",
            "two-trip-direct",
            "two-trip-history",
        ),
        default="ordinary8192",
    )
    a = p.parse_args()
    if a.profile == "phase":
        r = Path("/mnt/data/jepamath/screen-phase")
    if a.profile == "routing":
        r = Path("/mnt/data/jepamath/screen-routing")
    if a.profile.startswith("two-trip-"):
        r = Path("/mnt/data/jepamath/two-trip-score")
    if a.profile.startswith("history-"):
        r = Path("/mnt/data/jepamath/history-confirm")
    if a.profile.startswith("postlanding-"):
        r = Path("/mnt/data/jepamath/postlanding-80m")
    if a.mode:
        if not a.machines:
            raise SystemExit("Specify approved machines")
        raise SystemExit(
            launch(a.mode, a.machines, a.launch, a.profile, a.max_estimate)
        )
    if a.launch:
        raise SystemExit("Select mode for launch")
    compare(a.profile)
