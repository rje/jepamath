"""Cost comparison on previously successful machines, including requested disk and transfer."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import argparse, dataclasses, json
from urllib.parse import quote
from cloudrun import cli
from cloudrun.config import load_job, load_project
from cloudrun.creds import vast_key
from cloudrun.vast import Vast, eligible, rank, episode_cost

r = Path("/mnt/data/jepamath/spatial-motion")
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


def compare(seed, *, job=None, sources=None, quote_path=None):
    job = job or f"{r.name}-s{seed}"
    m = load_job(f"cloud/jobs/{job}.toml").machine
    if sources is None:
        sources = (r / "payload", r.parent / f"site-choice-s0/payload/plain{seed}")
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
    path = quote_path or r / f"quote-s{seed}.json"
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


def launch(seed, mode, allow, act, max_estimate, *, job=None, quote_path=None):
    job = job or f"{r.name}-s{seed}"
    quote_path = quote_path or r / f"quote-s{seed}.json"
    if not set(allow) <= set(known):
        raise ValueError("Unverified host requested.")

    class ProvenHost(Vast):
        def rent(self, offer_id, body):
            if (body.get("price") is not None) != (mode == "bid"):
                raise ValueError("Rental contract type differs from the selected quote")
            return super().rent(offer_id, body)

        def search(self, m, gpu):
            rows = offered(self, query(mode, gpu, allow, m.min_disk_gb))
            rows = [o for o in rows if o.get("machine_id") in allow]
            size = json.loads(quote_path.read_text())["incoming_gb"]
            return [
                o
                for rate, on_demand, o in rank(rows, m, size)
                if episode_cost(
                    rate + (0 if on_demand else o["storage_total_cost"]), o, m, size
                )
                <= max_estimate
            ]

    orig = cli.load_job

    def adjusted(path):
        j = orig(path)
        return dataclasses.replace(
            j, machine=dataclasses.replace(j.machine, interruptible=mode == "bid", allow_on_demand_fallback=False)
        )

    cli.Vast = ProvenHost
    cli.load_job = adjusted
    return cli.main(["launch", job, "--yes"] if act else ["plan", job])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=(0, 1))
    p.add_argument("--mode", choices=("bid", "on-demand"))
    p.add_argument("--machines", type=int, nargs="+")
    p.add_argument("--launch", action="store_true")
    p.add_argument("--max-estimate", type=float, default=0.60)
    a = p.parse_args()
    if a.mode:
        if not a.machines:
            raise SystemExit("Specify proven machines")
        raise SystemExit(launch(a.seed, a.mode, a.machines, a.launch, a.max_estimate))
    if a.launch:
        raise SystemExit("Select mode for launch")
    compare(a.seed)


if __name__ == "__main__":
    main()
