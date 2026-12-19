"""B2-backed Google Colab job runner matching cloudrun's TOML job specs.

Uses the official `google-colab-cli` (`colab run`) to execute existing `cloud/jobs/<job>.toml`
jobs on Colab GPU/TPU VMs while keeping Backblaze B2 as the durable dataset & checkpoint store.

Quota & Teardown Safety:
  - Always runs `colab run` WITHOUT `--keep` and WITH an explicit unique session name (`-s`).
  - Wraps live execution in `try ... finally` + SIGINT/SIGTERM handlers that ALWAYS run
    `colab stop -s <session>` and verify with `colab sessions` so an idle VM cannot linger.
  - Enforces a hard remote wall-clock cap (`--max-hours`, default from TOML `budget.max_hours`)
    so a hung process terminates, flushes B2 checkpoints, and tears down the VM automatically.
  - Prints `colab usage` before and after `--live` runs to track compute-unit balance.

Security:
  - B2 credentials are loaded locally from `cloudrun.toml`'s `b2_env` (mode 600) and passed to the
    remote VM only in `--live` mode via `colab run --env KEY=VALUE`.
  - Secrets are NEVER hardcoded, written into generated scripts, or printed.

Usage:
  python scripts/colab_run.py <job_name> [--gpu T4|L4|G4|A100|H100] [--dry-run | --live] [--max-hours H]
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cloudrun import b2, config, creds  # noqa: E402


def _git_commit_and_origin_check(repo_dir: str) -> str:
    sha = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", repo_dir, "status", "--porcelain"], text=True).strip()
    if dirty:
        print(f"WARNING: working tree has uncommitted changes; remote will clone pushed SHA {sha[:8]}", flush=True)
    # Verify commit exists on origin
    branches = subprocess.check_output(["git", "-C", repo_dir, "branch", "-r", "--contains", sha], text=True).strip()
    if not branches:
        raise SystemExit(f"ERROR: commit {sha[:8]} is not reachable from any remote branch. Push before running.")
    return sha


def _build_remote_python(
    project: config.Project,
    job: config.Job,
    sha: str,
    sync_every: int,
    max_hours: float,
) -> str:
    """Build a self-contained Python entrypoint executed by `colab run` on the remote VM.

    Reads B2 credentials from environment variables (`CLOUDRUN_B2_KEY_ID`, `CLOUDRUN_B2_APPLICATION_KEY`,
    `CLOUDRUN_B2_ENDPOINT`) at runtime; contains zero secrets.
    """
    data_pairs = [(project.key(d.remote), d.local) for d in job.data]
    run_prefix = project.key("runs", job.name, "run")
    setup_cmds = list(job.setup)
    env_dict = {str(k): str(v) for k, v in job.env.items()}

    # Embedded Python script with zero secrets and safe trap/finally B2 sync + wall-clock timeout
    return f'''"""Auto-generated remote runner for Colab job: {job.name} @ {sha[:8]}."""
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

BUCKET = {project.bucket!r}
REPO = {project.repo!r}
COMMIT = {sha!r}
RUN_PREFIX = {run_prefix!r}
DATA_PAIRS = {data_pairs!r}
SETUP_CMDS = {setup_cmds!r}
JOB_CMD = {job.command!r}
JOB_ENV = {env_dict!r}
ROLLING_PAT = {job.rolling!r}
KEEP_ROLLING = {job.keep_rolling!r}
SYNC_EVERY = {int(sync_every)}
MAX_WALL_S = {float(max_hours) * 3600.0:.1f}

WORK = Path("/content")
CODE = WORK / "code"
DATA = WORK / "data"
RUN_DIR = WORK / "run"
RUN_DIR.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

def _run(cmd, cwd=None, env=None):
    print(f"[colab_run] $ {{cmd}}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd, env=env)

def _make_s3():
    import boto3
    from botocore.config import Config
    key_id = os.environ["CLOUDRUN_B2_KEY_ID"]
    app_key = os.environ["CLOUDRUN_B2_APPLICATION_KEY"]
    endpoint = os.environ["CLOUDRUN_B2_ENDPOINT"]
    base = dict(retries={{"max_attempts": 10, "mode": "adaptive"}}, max_pool_connections=16)
    try:
        cfg = Config(request_checksum_calculation="when_required", **base)
    except TypeError:
        cfg = Config(**base)
    return boto3.client(
        "s3",
        endpoint_url=endpoint if endpoint.startswith("http") else f"https://{{endpoint}}",
        aws_access_key_id=key_id,
        aws_secret_access_key=app_key,
        config=cfg,
    )

def _pull_prefix(s3, prefix: str, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    pfx = prefix.rstrip("/") + "/"
    paginator = s3.get_paginator("list_objects_v2")
    n = 0
    for page in paginator.paginate(Bucket=BUCKET, Prefix=pfx):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(pfx):]
            if not rel:
                continue
            out = dest / rel
            if out.exists() and out.stat().st_size == obj["Size"]:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(BUCKET, key, str(out))
            n += 1
    print(f"[colab_run] pulled {{n}} new file(s) from s3://{{BUCKET}}/{{pfx}} -> {{dest}}", flush=True)

def _sync_run_dir(s3, uploaded: dict[str, tuple[int, int]]):
    for p in sorted(RUN_DIR.rglob("*")):
        if not p.is_file():
            continue
        if p.name.endswith(".tmp"):
            continue
        rel = p.relative_to(RUN_DIR).as_posix()
        st = p.stat()
        sig = (st.st_size, int(st.st_mtime))
        if uploaded.get(rel) == sig:
            continue
        key = f"{{RUN_PREFIX}}/{{rel}}"
        s3.upload_file(str(p), BUCKET, key)
        uploaded[rel] = sig
    # Prune old rolling checkpoints locally? Keep remote pruning matching cloudrun
    if ROLLING_PAT and KEEP_ROLLING > 0:
        ckpts = sorted(p for p in RUN_DIR.glob(ROLLING_PAT) if p.is_file())
        for old in ckpts[:-KEEP_ROLLING]:
            try:
                old.unlink()
            except OSError:
                pass

def main():
    _run("python3 -m pip install -q boto3")
    for cmd in SETUP_CMDS:
        _run(cmd)

    if not (CODE / ".git").exists():
        _run(f"git clone --no-checkout https://github.com/{{REPO}}.git {{CODE}}")
    _run(f"git fetch origin {{COMMIT}} || true", cwd=CODE)
    _run(f"git checkout --force {{COMMIT}}", cwd=CODE)

    s3 = _make_s3()
    for remote_pfx, local_name in DATA_PAIRS:
        _pull_prefix(s3, remote_pfx, DATA / local_name)
    _pull_prefix(s3, RUN_PREFIX, RUN_DIR)

    uploaded: dict[str, tuple[int, int]] = {{}}
    stop_evt = threading.Event()

    def _sync_loop():
        while not stop_evt.wait(SYNC_EVERY):
            try:
                _sync_run_dir(s3, uploaded)
            except Exception as exc:
                print(f"[colab_run] sync warning: {{exc}}", flush=True)

    sync_thread = threading.Thread(target=_sync_loop, daemon=True)
    sync_thread.start()

    env = os.environ.copy()
    env.update(JOB_ENV)
    env["RUN_DIR"] = str(RUN_DIR)
    env["DATA"] = str(DATA)
    env["WORK"] = str(WORK)
    env["PYTHONPATH"] = f"{{CODE}}/src" + (f":{{env['PYTHONPATH']}}" if env.get("PYTHONPATH") else "")

    def _handle_term(signum, frame):
        print(f"[colab_run] caught signal {{signum}}; flushing B2 sync...", flush=True)
        stop_evt.set()
        try:
            _sync_run_dir(s3, uploaded)
        finally:
            sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_term)

    rc = 1
    try:
        print(f"[colab_run] starting job command in {{CODE}} (max_wall={{MAX_WALL_S/3600:.2f}}h)", flush=True)
        try:
            proc = subprocess.run(JOB_CMD, shell=True, cwd=CODE, env=env, timeout=MAX_WALL_S)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            print(f"[colab_run] wall-clock cap {{MAX_WALL_S/3600:.2f}}h reached; stopping job cleanly", flush=True)
            rc = 124
    finally:
        stop_evt.set()
        sync_thread.join(timeout=10)
        try:
            _sync_run_dir(s3, uploaded)
            print("[colab_run] final B2 sync complete", flush=True)
        except Exception as exc:
            print(f"[colab_run] final B2 sync error: {{exc}}", flush=True)
    sys.exit(rc)

if __name__ == "__main__":
    main()
'''


def _validate_b2_data(project: config.Project, job: config.Job) -> None:
    b2_path = project.path(project.b2_env)
    bc = creds.b2_from_file(b2_path)
    s3 = b2.client(bc)
    for d in job.data:
        pfx = project.key(d.remote).rstrip("/") + "/"
        sizes = b2.remote_sizes(s3, project.bucket, pfx)
        if not sizes:
            raise SystemExit(f"ERROR: B2 prefix s3://{project.bucket}/{pfx} is empty or missing")
        tot_mb = sum(sizes.values()) / (1024 * 1024)
        print(f"  data ok: s3://{project.bucket}/{pfx} ({len(sizes)} objects, {tot_mb:.1f} MiB)", flush=True)


def _force_stop_session(session_name: str) -> None:
    """Belt-and-suspenders teardown: always stop the Colab session and verify none lingers."""
    print(f"[colab_run] ensuring Colab session '{session_name}' is stopped...", flush=True)
    subprocess.run(["colab", "stop", "-s", session_name], check=False)
    res = subprocess.run(["colab", "sessions"], capture_output=True, text=True, check=False)
    out = (res.stdout or "").strip()
    if session_name in out:
        print(f"[colab_run] WARNING: session '{session_name}' still listed; retrying stop...", flush=True)
        subprocess.run(["colab", "stop", "-s", session_name], check=False)
    else:
        print(f"[colab_run] verified: session '{session_name}' is stopped.", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Run a cloudrun TOML job on Google Colab backed by Backblaze B2.")
    ap.add_argument("job_name", help="Job name under cloud/jobs/<job_name>.toml")
    ap.add_argument("--gpu", default="A100", choices=("T4", "L4", "G4", "A100", "H100"))
    ap.add_argument("--high-mem", action="store_true", help="Pass --high-mem to colab run")
    ap.add_argument("--project", default=os.path.join(ROOT, "cloud", "cloudrun.toml"))
    ap.add_argument("--sync-every", type=int, default=180, help="Seconds between background B2 checkpoint syncs")
    ap.add_argument("--max-hours", type=float, default=0.0,
                    help="Hard remote wall-clock cap in hours (default: job TOML budget.max_hours, capped at 23.0)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate and print plan only (default)")
    mode.add_argument("--live", action="store_true", help="Provision a Colab GPU VM and run the job live")
    a = ap.parse_args()

    project = config.load_project(a.project)
    job_path = os.path.join(ROOT, "cloud", "jobs", f"{a.job_name}.toml")
    if not os.path.isfile(job_path):
        raise SystemExit(f"ERROR: job file not found: {job_path}")
    job = config.load_job(job_path)

    max_hours = min(23.0, a.max_hours if a.max_hours > 0 else float(job.budget.max_hours))
    session_name = f"jm-{job.name[:18]}-{int(time.time()) % 100000}"

    sha = _git_commit_and_origin_check(ROOT)
    print(f"JOB {job.name} @ {sha[:8]} -> Colab GPU={a.gpu} (high_mem={a.high_mem}, session={session_name})", flush=True)
    print(f"  B2 run prefix: s3://{project.bucket}/{project.key('runs', job.name, 'run')}/", flush=True)
    print(f"  Wall-clock   : hard cap {max_hours:.2f}h | B2 sync every {a.sync_every}s + EXIT/SIGTERM trap", flush=True)
    print(f"  Teardown     : auto-stop via `colab run` (no --keep) + explicit `finally: colab stop -s {session_name}`", flush=True)
    _validate_b2_data(project, job)

    remote_py = _build_remote_python(project, job, sha, a.sync_every, max_hours)

    with tempfile.NamedTemporaryFile("w", suffix=f"_{job.name}_colab.py", delete=False) as tf:
        tf.write(remote_py)
        script_path = tf.name

    base_cmd = ["colab", "run", "-s", session_name, "--gpu", a.gpu, "--timeout", "0"]
    if a.high_mem:
        base_cmd.append("--high-mem")

    if not a.live:
        display_cmd = base_cmd + [
            "--env", "CLOUDRUN_B2_KEY_ID=<from b2_env>",
            "--env", "CLOUDRUN_B2_APPLICATION_KEY=<redacted>",
            "--env", "CLOUDRUN_B2_ENDPOINT=<from b2_env>",
            "<ephemeral_runner.py>",
        ]
        print(f"\nDRY RUN CLI command:\n  {shlex.join(display_cmd)}", flush=True)
        print("--- BEGIN REMOTE RUNNER PREVIEW (first 35 lines) ---", flush=True)
        for line in remote_py.splitlines()[:35]:
            print(line)
        print("--- END PREVIEW ---", flush=True)
        try:
            os.unlink(script_path)
        except OSError:
            pass
        print("\ndry run: no Colab VM provisioned, no temp file left behind, no secrets printed.", flush=True)
        print("Before first --live run, authenticate once via `colab sessions` (or `colab usage`).", flush=True)
        return

    print("[colab_run] checking Colab compute-unit balance before launch...", flush=True)
    subprocess.run(["colab", "usage"], check=False)

    b2_path = project.path(project.instance_b2_env or project.b2_env)
    bc = creds.b2_from_file(b2_path)
    env_flags = []
    for k, v in bc.as_instance_env().items():
        env_flags.extend(["--env", f"{k}={v}"])
    live_cmd = base_cmd + env_flags + [script_path]
    print(f"Launching live Colab session '{session_name}' for {job.name} on {a.gpu} (secrets redacted)...", flush=True)

    def _on_signal(signum, frame):
        print(f"\n[colab_run] interrupted (signal {signum}); tearing down '{session_name}'...", flush=True)
        _force_stop_session(session_name)
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    rc = 1
    try:
        rc = subprocess.call(live_cmd)
    finally:
        _force_stop_session(session_name)
        print("[colab_run] post-run Colab compute-unit balance:", flush=True)
        subprocess.run(["colab", "usage"], check=False)
        try:
            os.unlink(script_path)
        except OSError:
            pass
    sys.exit(rc)


if __name__ == "__main__":
    main()
