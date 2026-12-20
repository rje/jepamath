"""C10-Move scoring & shortcut audit (Workstream D, Gate V3-G4).

Fits a frozen 5-fold group-CV ridge count probe on `c10_move_fit_128` (disjoint moving-camera scenes)
and evaluates within-scene endpoints (E1_same_route, E2_route_opposed, E3_start_opposed, E4_size_opposed)
plus E5_equal_count_spread on `c10_move_eval_128` with 10,000 shape-stratified block bootstrap resamples.

Includes simulation readers (state, net, start, radius_sum, area, volume) AND empirical shortcut readers
(reader:pixel on hopper-masked context RGB, reader:motor on claw+camera proprioception alone) to guarantee
zero count leakage from pixels or motor telemetry on E1_same_route / E4_size_opposed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from c9_score import SCALARS, final_objects  # noqa: E402
from c10_score import ENDPOINTS, bootstrap, edges, scene_info  # noqa: E402
from jepatrain.model import Encoder, Predictor  # noqa: E402
from locate_surprise import MEAN, STD  # noqa: E402
from p1_count_probe import ridge_cv  # noqa: E402
from p2_controls import pixel_feat  # noqa: E402

TUBELET = 4


def mask_hopper_moving(frames: np.ndarray, hopper_px_frames: np.ndarray, hopper_ring_frames: np.ndarray, ctx: int) -> np.ndarray:
    """Replace moving hopper region in context frames [:ctx] with per-frame ring median color."""
    out = frames.copy()
    if out.ndim == 4:
        for t in range(ctx):
            m, r = hopper_px_frames[t], hopper_ring_frames[t]
            if m.any() and r.any():
                out[t, m] = np.median(out[t, r], axis=0).astype(np.uint8)
        return out
    for t in range(ctx):
        m, r = hopper_px_frames[t], hopper_ring_frames[t]
        if m.any() and r.any():
            fill = np.median(out[:, t, r], axis=1).astype(np.uint8)
            out[:, t, m] = fill[:, None, :]
    return out


def load_c10_move_model(run_dir: str, weights_name: str, device: str = "cuda"):
    """Load Encoder, EMA Target Encoder, and Predictor (supporting optional motor_dim / num_actions)."""
    a = json.load(open(os.path.join(run_dir, "args.json")))
    ck = torch.load(os.path.join(run_dir, weights_name), map_location="cpu", weights_only=True)
    dim = int(a.get("dim", 384))
    pred_dim = int(a.get("pred_dim", 256))
    enc = Encoder(img=int(a["res"]), patch=int(a.get("patch", 8)), frames=int(a.get("frames", 32)),
                  tubelet=int(a.get("tubelet", 4)), dim=dim, depth=int(a.get("depth", 8)),
                  heads=int(a.get("heads", dim // 64)))
    tgt = Encoder(img=int(a["res"]), patch=int(a.get("patch", 8)), frames=int(a.get("frames", 32)),
                  tubelet=int(a.get("tubelet", 4)), dim=dim, depth=int(a.get("depth", 8)),
                  heads=int(a.get("heads", dim // 64)))
    num_actions = int(ck.get("num_actions", a.get("num_actions", 0)))
    motor_dim = int(ck.get("motor_dim", a.get("motor_dim", 0)))
    pred = Predictor(enc, dim=pred_dim, depth=int(a.get("pred_depth", 4)),
                     heads=int(a.get("pred_heads", pred_dim // 32)),
                     num_actions=num_actions, motor_dim=motor_dim)
    enc.load_state_dict(ck["enc"])
    tgt.load_state_dict(ck["tgt"])
    pred.load_state_dict(ck["pred"])
    enc.to(device).eval()
    tgt.to(device).eval()
    pred.to(device).eval()
    return enc, tgt, pred, int(ck.get("step", -1))


def motor_feat(motor: np.ndarray, ctx: int) -> np.ndarray:
    """Context-only motor proprioception feature [n, ctx_slots * motor_dim] for shortcut audit."""
    n_ctx_slots = ctx // TUBELET
    # Pad/truncate to 6 slots so probe dimension is fixed across scenes
    out = np.zeros((motor.shape[0], 6, motor.shape[2]), dtype=np.float32)
    k = min(6, n_ctx_slots)
    out[:, :k] = motor[:, :k]
    return out.reshape(motor.shape[0], -1)


@torch.no_grad()
def predict_post_box_feats(
    masked: np.ndarray,
    motor: np.ndarray | None,
    ctx: int,
    first: int,
    box_slots: np.ndarray,
    enc: Encoder,
    pred: Predictor,
    device: str,
) -> np.ndarray:
    """Mean-pooled predicted post-reveal box-token features [n, D] under moving camera."""
    mean = MEAN.to(device)
    std = STD.to(device)
    xm = (torch.from_numpy(masked).permute(0, 4, 1, 2, 3).to(device=device, dtype=torch.float32) / 255.0 - mean) / std
    G = enc.grid * enc.grid
    slots = xm.shape[2] // TUBELET
    n_ctx_s = ctx // TUBELET
    n_ctx, N = n_ctx_s * G, slots * G
    n = len(masked)

    ctx_idx = torch.arange(n_ctx, device=device).unsqueeze(0).expand(n, -1)
    tgt_idx = torch.arange(n_ctx, N, device=device).unsqueeze(0).expand(n, -1)
    mot_t = None
    if getattr(pred, "motor_dim", 0) > 0 and motor is not None:
        mot_t = torch.from_numpy(motor).to(device=device, dtype=torch.float32)

    dev_t = torch.device(device).type
    with torch.amp.autocast(device_type=dev_t, dtype=torch.bfloat16, enabled=(dev_t in ("cuda", "tpu"))):
        z = enc(xm[:, :, :ctx])
        P = pred(z, ctx_idx, tgt_idx, motor=mot_t).float()  # [n, (slots - n_ctx_s)*G, D]

    s0 = n_ctx_s + first
    keep_parts = []
    for s in range(s0, slots):
        tok = np.flatnonzero(box_slots[s].ravel())
        if len(tok) == 0:
            tok = np.arange(G)
        keep_parts.append(torch.from_numpy(s * G + tok).to(device=device, dtype=torch.long))
    keep = torch.cat(keep_parts)
    return P[:, keep - n_ctx].mean(1).cpu().numpy()


def _load_split(items_dir: str, limit: int = 0):
    recs = [json.loads(l) for l in open(os.path.join(items_dir, "items.jsonl"))]
    if limit:
        recs = recs[:limit]
    infos = [scene_info(r) for r in recs]
    for r, inf in zip(recs, infos):
        bad = [n for n in r["names"] if inf[n]["final"] != r["meta"][n]["final"]]
        if bad:
            raise SystemExit(f"scene {r['seed']}: simulated final differs from schedule for {bad}")
    return recs, infos


def _collect_feature_matrix(items_dir: str, recs: list[dict], infos: list[dict], fn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, y, g = [], [], []
    for r, inf in zip(recs, infos):
        z = np.load(os.path.join(items_dir, f"source_{r['seed']:09d}.npz"))
        f = fn(r, z)
        X.append(f)
        y.append(np.array([inf[n]["final"] for n in r["names"]], dtype=np.float64))
        g += [r["seed"]] * len(r["names"])
    return np.concatenate(X), np.concatenate(y), np.array(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-dir", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--weights", action="append", default=[])
    ap.add_argument("--name", action="append", default=[])
    ap.add_argument("--device", default="")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--zero-motor", action="store_true", help="ablate motor telemetry at eval time (pass zeros)")
    a = ap.parse_args()
    if not a.device:
        if torch.cuda.is_available():
            a.device = "cuda"
        elif hasattr(torch, "accelerator") and torch.accelerator.is_available():
            acc = torch.accelerator.current_accelerator()
            a.device = acc.type if (acc is not None and acc.type != "cpu") else "cpu"
        else:
            a.device = "cpu"

    if not a.audit_only and not (len(a.run) == len(a.weights) == len(a.name)):
        raise SystemExit("--run/--weights/--name must pair up")

    fit_recs, fit_infos = _load_split(a.fit_dir, a.limit)
    ev_recs, ev_infos = _load_split(a.eval_dir, a.limit)
    strata = np.array([r["meta"][r["names"][0]]["shape"] for r in ev_recs])

    per: dict[str, list[dict]] = {}
    res: dict = {
        "fit_dir": a.fit_dir, "eval_dir": a.eval_dir,
        "n_fit_scenes": len(fit_recs), "n_eval_scenes": len(ev_recs),
        "models": {},
    }

    # 1. Simulation readers (shortcut validity audit)
    readers = {
        "state": lambda i: i["final"], "net": lambda i: i["net"], "start": lambda i: i["n0"],
        "radius_sum": lambda i: i["radius_sum"], "area": lambda i: i["area"], "volume": lambda i: i["volume"],
    }
    for rn, fn in readers.items():
        per[f"reader:{rn}"] = [edges(inf, {n: float(fn(inf[n])) for n in inf}) for inf in ev_infos]
    res["edge_counts"] = {e: int(sum(r["_n"][e] for r in per["reader:state"])) for e in ENDPOINTS}
    res["scenes_with_E4"] = int(sum(r["_n"]["E4_size_opposed"] > 0 for r in per["reader:state"]))

    # 2. Empirical shortcut probes: raw hopper-masked pixels & raw context motor telemetry
    def _px_fn(r, z):
        m = mask_hopper_moving(z["frames"], z["hopper_px_frames"], z["hopper_ring_frames"], r["ctx"])
        return pixel_feat(m, r["ctx"])

    def _mot_fn(r, z):
        return motor_feat(z["motor"], r["ctx"])

    for rname, feat_fn in (("pixel", _px_fn), ("motor", _mot_fn)):
        Xf, yf, gf = _collect_feature_matrix(a.fit_dir, fit_recs, fit_infos, feat_fn)
        probe, pinfo = ridge_cv(Xf, yf, gf)
        rows = []
        for r, inf in zip(ev_recs, ev_infos):
            z = np.load(os.path.join(a.eval_dir, f"source_{r['seed']:09d}.npz"))
            c = dict(zip(r["names"], map(float, probe.predict(feat_fn(r, z)))))
            rows.append(edges(inf, c))
        per[f"reader:{rname}"] = rows
        res["models"][f"reader:{rname}"] = {"fit": pinfo}

    # 3. Evaluated JEPA models
    if not a.audit_only:
        for run, w, name in zip(a.run, a.weights, a.name):
            enc, tgt, pred, step = load_c10_move_model(run, w, device=a.device)

            def _mod_fn(r, z, _enc=enc, _pred=pred):
                m = mask_hopper_moving(z["frames"], z["hopper_px_frames"], z["hopper_ring_frames"], r["ctx"])
                mot = None if a.zero_motor else z["motor"]
                return predict_post_box_feats(m, mot, r["ctx"], r["first_post_slot"],
                                              z["box_tokens_slots"].astype(bool), _enc, _pred, a.device)

            Xf, yf, gf = _collect_feature_matrix(a.fit_dir, fit_recs, fit_infos, _mod_fn)
            probe, pinfo = ridge_cv(Xf, yf, gf)
            rows, cs = [], []
            for r, inf in zip(ev_recs, ev_infos):
                z = np.load(os.path.join(a.eval_dir, f"source_{r['seed']:09d}.npz"))
                c = dict(zip(r["names"], map(float, probe.predict(_mod_fn(r, z)))))
                rows.append(edges(inf, c))
                cs.append(c)
            per[name] = rows
            e5 = float(np.nanmean([x["_eq"] for x in rows]) / max(1e-9, float(np.nanmean([x["_gap1"] for x in rows]))))
            by_final = {
                int(k): float(np.mean([c[n] for c, inf in zip(cs, ev_infos) for n in inf if inf[n]["final"] == k]))
                for k in (1, 2, 3)
            }
            res["models"][name] = {
                "run": run, "weights": w, "step": step, "fit": pinfo,
                "motor_dim": int(getattr(pred, "motor_dim", 0)),
                "E5_equal_count_spread": e5, "mean_c_by_final": by_final,
            }

    pairs = []
    mnames = list(a.name) if not a.audit_only else []
    for i in range(len(mnames)):
        for j in range(i + 1, len(mnames)):
            pairs.append((mnames[i], mnames[j]))

    boot_res = bootstrap(per, strata, a.boot, pairs, seed=0)
    res["bootstrap"] = boot_res

    for k in [*mnames, *[f"reader:{rn}" for rn in (*readers, "pixel", "motor")]]:
        est = boot_res[k]
        line = "  ".join(f"{e}={est[e]['est']:.3f} [{est[e]['ci'][0]:.3f},{est[e]['ci'][1]:.3f}]" for e in ENDPOINTS)
        print(f"[{k:18s}] {line}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"Saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
