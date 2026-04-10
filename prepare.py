"""
Run once before starting an experiment.

Checks required environment variables, validates BENCH_DATA_DIR, and
initializes workspace/ files (suite.json, learnings.md, results.tsv).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional; set env vars manually or via docker --env-file

WORKSPACE = "workspace"
SUITE_FILE = os.path.join(WORKSPACE, "suite.json")
LEARNINGS_FILE = os.path.join(WORKSPACE, "learnings.md")
RESULTS_FILE = os.path.join(WORKSPACE, "results.tsv")
TRAIN_RESULTS_FILE = os.path.join(WORKSPACE, "train_results.json")
CONFIG_FILE = "experiment_config.yaml"


def load_config() -> dict:
    if not os.path.exists(CONFIG_FILE):
        return {}
    with open(CONFIG_FILE) as f:
        return yaml.safe_load(f) or {}


def _has_api_key() -> bool:
    """Return True if at least one recognised LLM API key is set."""
    providers = [
        "OPENAI_API_KEY",
        "AZURE_API_KEY",
        "ANTHROPIC_API_KEY",
        "TOGETHER_API_KEY",
        "GROQ_API_KEY",
    ]
    return any(os.getenv(k) for k in providers)


def check_env() -> bool:
    ok = True

    if not _has_api_key():
        print(
            "[prepare] ERROR: no LLM API key found.\n"
            "          Set one of: OPENAI_API_KEY, AZURE_API_KEY, ANTHROPIC_API_KEY, etc.\n"
            "          Copy .env.example to .env and fill in the values."
        )
        ok = False

    # Azure users also need base + version
    if os.getenv("AZURE_API_KEY"):
        for var in ("AZURE_API_BASE", "AZURE_API_VERSION"):
            if not os.getenv(var):
                print(f"[prepare] ERROR: AZURE_API_KEY is set but {var} is missing.")
                ok = False

    if not os.getenv("BENCH_DATA_DIR"):
        print(
            "[prepare] ERROR: BENCH_DATA_DIR is not set.\n"
            "          Set BENCH_DATA_DIR to the path where benchmark data should be stored.\n"
            "          prepare.py will auto-clone the data here on first run."
        )
        ok = False

    return ok


BENCH_DATA_REPO = "https://github.com/sierra-research/tau2-bench.git"
# Benchmark data lives under data/tau2/domains/ inside the cloned repo.
# BENCH_DATA_DIR should point at that data/ directory.
BENCH_DATA_SUBDIR = "tau2"  # sentinel: data is present when tau2/ exists under BENCH_DATA_DIR


def fetch_bench_data(bench_data_dir: str) -> bool:
    """Clone benchmark data into bench_data_dir if not already present."""
    sentinel = os.path.join(bench_data_dir, BENCH_DATA_SUBDIR)
    if os.path.isdir(sentinel):
        return True

    print(f"[prepare] benchmark data not found at {bench_data_dir} — fetching ...")
    os.makedirs(bench_data_dir, exist_ok=True)
    tmp = os.path.join(bench_data_dir, "_bench-tmp")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", BENCH_DATA_REPO, tmp],
            check=True,
        )
        src = os.path.join(tmp, "data", "tau2")
        if not os.path.isdir(src):
            print(f"[prepare] ERROR: expected data/tau2 inside cloned repo but not found.")
            return False
        os.rename(src, sentinel)
        subprocess.run(["rm", "-rf", tmp], check=True)
        print(f"[prepare] benchmark data ready at {bench_data_dir}")
    except subprocess.CalledProcessError as e:
        print(f"[prepare] ERROR: failed to fetch benchmark data: {e}")
        return False
    return True


def check_bench_data() -> bool:
    """Ensure BENCH_DATA_DIR has the configured domain's task file, fetching if needed."""
    bench_data_dir = os.getenv("BENCH_DATA_DIR", "")

    if not bench_data_dir:
        print("[prepare] ERROR: BENCH_DATA_DIR is not set.")
        print("          Set BENCH_DATA_DIR to the path where benchmark data should live.")
        return False

    if not fetch_bench_data(bench_data_dir):
        return False

    if not os.path.isdir(bench_data_dir):
        print(f"[prepare] ERROR: BENCH_DATA_DIR={bench_data_dir!r} is not a directory.")
        return False

    cfg = load_config()
    if "domain" not in cfg:
        print(f"[prepare] ERROR: 'domain' not set in {CONFIG_FILE}.")
        print(f"          Add 'domain: <your-domain>' to {CONFIG_FILE}.")
        return False
    domain = cfg["domain"]
    required_path = f"tau2/domains/{domain}/tasks.json"
    full_path = os.path.join(bench_data_dir, required_path)

    if not os.path.exists(full_path):
        print(f"[prepare] ERROR: BENCH_DATA_DIR is set but missing expected file:")
        print(f"          {full_path}")
        print(f"          Ensure BENCH_DATA_DIR points to a valid benchmark data directory")
        print(f"          and that domain={domain!r} is correct in {CONFIG_FILE}.")
        return False

    print(f"[prepare] BENCH_DATA_DIR OK: {bench_data_dir} (domain={domain})")
    return True


def init_workspace() -> None:
    os.makedirs(WORKSPACE, exist_ok=True)

    if not os.path.exists(SUITE_FILE):
        with open(SUITE_FILE, "w") as f:
            json.dump({"tasks": [], "threshold": 0.8, "last_results": {}}, f, indent=2)
        print(f"[prepare] created {SUITE_FILE}")
    else:
        print(f"[prepare] {SUITE_FILE} already exists — skipping")

    if not os.path.exists(LEARNINGS_FILE):
        with open(LEARNINGS_FILE, "w") as f:
            f.write("# Learnings\n\n")
        print(f"[prepare] created {LEARNINGS_FILE}")
    else:
        print(f"[prepare] {LEARNINGS_FILE} already exists — skipping")

    if not os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "w") as f:
            f.write("iteration\tval_score\tcommit\tevals_passed\tevals_total\ttimestamp\n")
        print(f"[prepare] created {RESULTS_FILE}")
    else:
        print(f"[prepare] {RESULTS_FILE} already exists — skipping")

    if not os.path.exists(TRAIN_RESULTS_FILE):
        with open(TRAIN_RESULTS_FILE, "w") as f:
            json.dump({"split": None, "timestamp": None, "results": {}}, f, indent=2)
        print(f"[prepare] created {TRAIN_RESULTS_FILE}")
    else:
        print(f"[prepare] {TRAIN_RESULTS_FILE} already exists — skipping")

    print("[prepare] workspace ready.")


def run_baseline(cfg: dict) -> None:
    """Run test benchmark once to establish baseline val_score in results.tsv."""
    with open(RESULTS_FILE) as f:
        rows = [l for l in f if l.strip() and not l.startswith("iteration")]
    if rows:
        print("[prepare] baseline already recorded — skipping")
        return

    from datetime import datetime, timezone
    from benchmark import TauBenchRunner

    print("[prepare] running baseline benchmark (this may take a few minutes)...")
    runner = TauBenchRunner(
        domain=cfg["domain"],
        agent_model=cfg.get("agent_model"),
        split=cfg.get("gate_split", "test"),
        max_concurrency=cfg.get("max_concurrency", 3),
    )
    results = runner.run()
    val = runner.val_score(results)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with open(RESULTS_FILE, "a") as f:
        f.write(f"0\t{val:.4f}\tbaseline\t0\t0\t{ts}\n")

    passed = sum(v >= 0.5 for v in results.values())
    print(f"[prepare] baseline val_score={val:.4f} ({passed}/{len(results)} passed) — recorded as iteration 0")


if __name__ == "__main__":
    if not check_env():
        sys.exit(1)
    if not check_bench_data():
        sys.exit(1)
    cfg = load_config()
    init_workspace()
    run_baseline(cfg)
