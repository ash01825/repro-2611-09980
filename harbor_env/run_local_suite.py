"""Local ($0 Modal) baseline sweep runner for the Harbor RL dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HARBOR_ROOT = Path(__file__).resolve().parent
REPO_ROOT = HARBOR_ROOT.parent
TASKS_DIR = HARBOR_ROOT / "tasks"
BASELINES_DIR = HARBOR_ROOT / "baselines"

CPU_TASKS = [
    "train-01-gauss-pimla-mh",
    "train-02-gauss-pimla-mismatch",
    "train-03-tv-prox-admm",
    "train-04-jp-imla-standard",
    "train-05-jp-imla-strong-tv",
    "train-06-jp-imla-mismatch",
    "eval-01-gauss-48-mismatch",
    "eval-02-tv-48-unseen",
    "eval-03-pimla-picard-moreau",
]

ALL_BASELINES = ["oracle", "nop", "map_deterministic", "map_plus_noise", "sp_myula"]


def run_single(task_slug: str, baseline: str) -> dict[str, object]:
    task_dir = TASKS_DIR / task_slug
    env_dir = task_dir / "environment"
    verify_py = task_dir / "tests" / "verify.py"

    with tempfile.TemporaryDirectory(prefix=f"harbor_local_{task_slug}_{baseline}_") as tmp:
        tmp_path = Path(tmp)
        app_dir = tmp_path / "app"
        app_dir.mkdir(parents=True, exist_ok=True)
        reward_path = tmp_path / "reward.txt"

        # Copy environment files (never phantoms.py)
        for fname in ("operators.py", "metrics.py"):
            shutil.copy2(env_dir / fname, app_dir / fname)

        if baseline == "oracle":
            shutil.copy2(task_dir / "solution" / "sampler.py", app_dir / "sampler.py")
        else:
            shutil.copy2(BASELINES_DIR / f"{baseline}.py", app_dir / "sampler.py")

        env = os.environ.copy()
        env["HARBOR_APP_DIR"] = str(app_dir)
        env["HARBOR_REWARD_PATH"] = str(reward_path)
        env["PYTHONPATH"] = str(app_dir)

        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(verify_py)],
            cwd=str(app_dir),
            env=env,
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - t0

        reward = 0.0
        if reward_path.exists():
            try:
                reward = float(reward_path.read_text(encoding="utf-8").strip())
            except ValueError:
                reward = 0.0

        report = {}
        try:
            report = json.loads(proc.stdout)
        except Exception:
            report = {"raw_stdout": proc.stdout[-500:], "raw_stderr": proc.stderr[-500:]}
        if isinstance(report, dict) and "traceback" in report and isinstance(report["traceback"], str):
            tb = report["traceback"].replace(str(REPO_ROOT), ".").replace(str(tmp_path), "<tmp>")
            report["traceback"] = tb

        return {
            "task": task_slug,
            "baseline": baseline,
            "reward": round(reward, 6),
            "elapsed_sec": round(elapsed, 3),
            "returncode": proc.returncode,
            "report": report,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 5 baselines across Harbor suite locally.")
    parser.add_argument("--include-gpu-negatives", action="store_true", help="Also run CPU-feasible negative baselines on eval-04")
    parser.add_argument("--modal-eval04-report", type=str, default="", help="Optional path to Modal eval-04 oracle verifier test-stdout.txt JSON")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "logs" / "suite_baselines.json"))
    args = parser.parse_args()

    tasks = list(CPU_TASKS)
    if args.include_gpu_negatives:
        tasks.append("eval-04-imaging-256-gpu")

    results: list[dict[str, object]] = []
    matrix: dict[str, dict[str, float]] = {}

    for t in tasks:
        matrix[t] = {}
        for b in ALL_BASELINES:
            if t == "eval-04-imaging-256-gpu" and b in ("oracle", "sp_myula"):
                continue
            res = run_single(t, b)
            results.append(res)
            matrix[t][b] = res["reward"]
            print(f"[{t:30s}] [{b:18s}] reward={res['reward']:.6f} ({res['elapsed_sec']:.2f}s)", flush=True)

    if args.modal_eval04_report:
        rep_path = Path(args.modal_eval04_report)
        if rep_path.exists():
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            rew = float(rep.get("reward", 0.0))
            matrix.setdefault("eval-04-imaging-256-gpu", {})["oracle"] = rew
            results.append({
                "task": "eval-04-imaging-256-gpu",
                "baseline": "oracle",
                "reward": round(rew, 6),
                "env": "modal-L4",
                "report": rep,
            })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary_matrix": matrix,
        "runs": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
