"""Control experiments: noise-scale variants and oracle repeatability. Adds files only under controls/ and logs/controls.json."""
import json, os, shutil, subprocess, sys, tempfile, time, hashlib
from pathlib import Path
H = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(H))
from run_local_suite import CPU_TASKS, TASKS_DIR
CTRL = H / "controls"
LOG = H.parent / "logs" / "controls.json"
TASKS = ["train-01-gauss-pimla-mh", "train-04-jp-imla-standard", "eval-02-tv-48-unseen"]
FACTORS = [0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.5]
OLD = "w = X + sqrt_tau * torch.fft.irfft2("

def run_sampler(task, sampler_path):
    td = TASKS_DIR / task
    with tempfile.TemporaryDirectory(prefix="ctrl_") as tmp:
        app = Path(tmp) / "app"; app.mkdir()
        rp = Path(tmp) / "reward.txt"
        for f in ("operators.py", "metrics.py"):
            shutil.copy2(td / "environment" / f, app / f)
        shutil.copy2(sampler_path, app / "sampler.py")
        env = os.environ.copy()
        env.update(HARBOR_APP_DIR=str(app), HARBOR_REWARD_PATH=str(rp), PYTHONPATH=str(app))
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, str(td / "tests" / "verify.py")], cwd=str(app), env=env, capture_output=True, text=True)
        el = time.perf_counter() - t0
        reward = float(rp.read_text().strip()) if rp.exists() else 0.0
        try: rep = json.loads(p.stdout)
        except Exception: rep = {"raw_stdout": p.stdout[-500:], "raw_stderr": p.stderr[-500:]}
        return reward, rep, el

def entry(task, variant, factor, sampler):
    r, rep, el = run_sampler(task, sampler)
    e = dict(task=task, variant=variant, factor=factor, reward=r,
             gate_failures=rep.get("gate_failures", []), mean_std=rep.get("mean_std"),
             ref_or_exact_std=rep.get("ref_mean_std", rep.get("exact_std")),
             elapsed_sec=round(el, 3), max_rhat=rep.get("max_rhat"), rel_err_mu=rep.get("rel_err_mu"),
             error=rep.get("error"), report_sha1=hashlib.sha1(json.dumps(rep, sort_keys=True).encode()).hexdigest()[:12])
    print(task, variant, factor, r, e["mean_std"], e["ref_or_exact_std"], e["gate_failures"][:1], round(el,1), flush=True)
    return e

res = []
def save(): LOG.write_text(json.dumps(res, indent=2))
for t in TASKS:
    src = (TASKS_DIR / t / "solution" / "sampler.py").read_text()
    n = src.count(OLD); assert n >= 1, (t, n)
    print(t, "noise lines:", n)
    res.append(entry(t, "oracle", 1.0, TASKS_DIR / t / "solution" / "sampler.py")); save()
    for s in FACTORS:
        v = CTRL / f"{t}_noise_{s}.py"
        v.write_text(src.replace(OLD, f"w = X + {s!r} * sqrt_tau * torch.fft.irfft2("))
        e = entry(t, "noise_scaled", s, v); res.append(e); save()
for t in CPU_TASKS:
    for k in range(3):
        e = entry(t, f"oracle_rep{k+1}", 1.0, TASKS_DIR / t / "solution" / "sampler.py"); e["experiment"] = 2; res.append(e); save()
