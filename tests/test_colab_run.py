"""Unit tests for scripts/colab_run.py (shared bootstrap.sh runner, zero secrets, dry-run hygiene)."""

from __future__ import annotations

import base64
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "colab_run.py"


def _load_colab_run():
    spec = importlib.util.spec_from_file_location("colab_run", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_parse_usage_balance():
    mod = _load_colab_run()
    assert mod.parse_usage_balance("Current balance: 2591.18 compute units\nUsage rate: 0.00/hr") == 2591.18
    assert mod.parse_usage_balance("Current balance: 42 compute units") == 42.0
    assert mod.parse_usage_balance("no balance line here") is None


def test_build_remote_python_uses_shared_bootstrap_and_has_no_secrets():
    mod = _load_colab_run()
    from cloudrun import config

    proj = config.Project(
        bucket="test-bucket",
        b2_env="/nonexistent/b2.env",
        vast_env="/nonexistent/vast.env",
        repo="rje/jepamath",
        state_dir="/tmp/state",
        root="jepamath",
    )
    job = config.Job(
        name="demo-job",
        command="python -m jepatrain.train --auto-resume --steps 10",
        progress_regex=r'"step": (\d+)',
        machine=config.Machine(gpus=["RTX 5090"], max_price_per_gpu=0.5),
        budget=config.Budget(max_spend=1.0, max_hours=0.5),
        setup=["echo setup"],
        data=[config.Data(remote="data/c10_move_train_128", local="c10_move_train_128")],
        env={"FOO": "bar"},
    )
    src = mod._build_remote_python(proj, job, "deadbeef" * 5, sync_every=60, max_hours=0.5, episode=2)
    compile(src, "<remote_colab_launcher>", "exec")
    assert "bootstrap.sh" in src
    assert "codeload.github.com" in src
    assert "MAX_WALL_S = 1800.0" in src
    assert "os.killpg" in src
    assert "CLOUDRUN_EPISODE" in src and "'2'" in src
    assert base64.b64encode(job.command.encode()).decode() in src
    assert base64.b64encode(b"jepamath/data/c10_move_train_128 c10_move_train_128").decode() in src
    # Never embed secret env values or keys into the generated script
    for bad in ("CLOUDRUN_B2_KEY_ID", "CLOUDRUN_B2_APPLICATION_KEY", "AWS_SECRET"):
        assert bad not in src


def test_colab_run_dry_run_exits_cleanly_and_leaves_no_temp_file(tmp_path, monkeypatch):
    # Test dry-run with a synthetic fake job + mocked B2 validation & git check
    mod = _load_colab_run()
    from cloudrun import config

    proj = config.Project(
        bucket="test-bucket",
        b2_env="/nonexistent/b2.env",
        vast_env="/nonexistent/vast.env",
        repo="rje/jepamath",
        state_dir=str(tmp_path),
        root="jepamath",
    )
    job = config.load_job(ROOT / "cloud" / "jobs" / "c10move-d5-lsteacher-30k-s0.toml")
    monkeypatch.setattr(mod.config, "load_project", lambda _: proj)
    monkeypatch.setattr(mod.config, "load_job", lambda _: job)
    monkeypatch.setattr(mod, "_git_commit_and_origin_check", lambda _: "a" * 40)
    monkeypatch.setattr(mod, "_validate_b2_data", lambda p, j: None)
    monkeypatch.setattr(mod.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["colab_run.py", "c10move-d5-lsteacher-30k-s0", "--gpu", "A100", "--dry-run"])

    mod.main()
    leftovers = list(tmp_path.glob("*_colab.py"))
    assert leftovers == []
