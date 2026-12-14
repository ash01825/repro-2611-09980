# Reproducing a 4× faster image sampler, and turning it into an RL environment

Wang & Lu (2026) say that when you sample a blurry image's posterior with an implicit midpoint step instead of the usual explicit one, 2,000 steps give about four times lower squared error than 200,000 explicit steps. No code came with the paper. I wrote the sampler, the baselines and the operators from scratch and ran the paper's main comparison on Modal. The factor of four held on all three test images: **3.96× to 4.19× lower error.**

Then I turned the hardest part of the method into a 10-task Harbor environment, with a verifier the obvious shortcuts can't pass, and trained a 7B model on it.

| | |
|---|---|
| Verdict | **Verified.** The 4× gap reproduces on all three images. Absolute errors are within 8% of the paper's |
| Code, logs, results | this repo, mirrored in the [reproduction Space](https://huggingface.co/spaces/ash01825/neurips26-repro-2611.09980) |
| RL environment | [neurips26-rl-jp-imla-2611.09980](https://huggingface.co/datasets/ash01825/neurips26-rl-jp-imla-2611.09980) (Harbor, 6 train + 4 held-out tasks) |
| Trained model | [qwen2.5-coder-7b-jp-imla-grpo](https://huggingface.co/ash01825/qwen2.5-coder-7b-jp-imla-grpo) |
| Explainer | [Why a bigger step makes one sampler noisier](https://huggingface.co/spaces/ash01825/neurips26-explainer-pimla-2611.09980) |
| Agent trace | [neurips26-trace-2611.09980](https://huggingface.co/datasets/ash01825/neurips26-trace-2611.09980) |

## The claim

Deblurring an image with a Total Variation prior gives a posterior that is very badly conditioned. The data pins down some directions in pixel space hard and others barely at all; here the ratio is about 400,000. A Langevin sampler has to take steps small enough for the stiffest direction, so it crawls along the loose ones.

Preconditioning fixes that in principle, but an explicit (Euler) step with a large preconditioned step overshoots, and the samples come out noisier than the real posterior. The paper's fix is to evaluate the gradient at the midpoint between where you are and where you're going. On a Gaussian that cancels the overshoot exactly, at any step size. The non-smooth TV part is handled with a proximal step. The paper's main version solves it with Picard iterations (P-IMLA_λ), and a cheaper version uses 12 ADMM iterations (JP-IMLA).

The claim I checked is Table 4 (posterior-mean error on three 256×256 images, implicit sampler at 2,000 steps vs SP-MYULA at 200,000) together with Table 10 (how wide each sampler's posterior is). I used the paper's settings: blur σ = 2.0, noise σ = 0.05, TV weight 0.3, and the same chain counts. Shepp–Logan and cameraman are standard images. The geometric test image isn't published, so I rebuilt it from the paper's figures.

## What I ran

![Error and time per chain for the three samplers](results/figures/fig_race.png)
*Same problem and image. JP-IMLA takes 100× fewer steps and ends up with about 4× lower error.*

Every chain is independent, so each one is its own Modal function call on an L4, all launched at once with `.map()`. There are 48 chains in total: 8 per sampler on the geometric image and 4 per sampler on Shepp–Logan and cameraman. One explicit chain takes 19 minutes, so in sequence this is a 5.7 GPU-hour job. In parallel it finished in 41 minutes and cost $4.55.

For the implicit sampler I ran JP-IMLA, not the paper's Picard version, which takes about 70 minutes a chain. The paper's Table 8 puts the two within 0.7% of each other on these three images.

| Image | Paper, P-IMLA_λ | Mine, JP-IMLA | Paper, SP-MYULA | Mine, SP-MYULA | Ratio, paper | Ratio, mine |
|---|---:|---:|---:|---:|---:|---:|
| geometric | 855.2 ± 0.7 | 875.2 ± 0.4 | 3,432 ± 1 | 3,668 ± 1 | 4.01× | **4.19×** |
| Shepp–Logan | 1,014.0 ± 0.8 | 936.7 ± 0.9 | 3,526 ± 1 | 3,713 ± 1 | 3.48× | **3.96×** |
| cameraman | 890.2 ± 1.2 | 916.6 ± 0.8 | 3,460 ± 2 | 3,678 ± 0.4 | 3.89× | **4.01×** |

*Squared error of the posterior mean against the true image, mean ± standard error over chains. Lower is better. Paper values are from Table 4.*

The closest match is SP-MYULA's spread. Table 10 gives its average pixel standard deviation as 5.591, inflated by the Euler step. Mine is 5.587, and the trace of its covariance matches to three digits (2.05 × 10⁶). A JP-IMLA chain took 11.6 seconds, against 1,153 seconds for an SP-MYULA chain.

### Where my numbers differ

My errors are within 8% of the paper's, but not within its error bars, which are about ±1. SP-MYULA comes out 5–7% higher than the paper's, so my ratios are a bit larger, and on the geometric image the ratio (4.19×) is just above the 3.5–4.0× range the paper states. Part of this is probably the rebuilt geometric image and my own observation noise draw.

SP-MYULA is sensitive to how accurately its proximal step is solved. With 15 ADMM iterations per step its error was 2,116 and its spread 6.9. With 50 it matched the paper's Table 10 exactly, so I used 50. A sloppier baseline would have made the gap look smaller, not bigger.

The one number I can't match is JP-IMLA's spread. Table 10 gives 1.965 for the Picard version, and my JP-IMLA gives 1.056, about half. Its error matches, so the posterior mean is right but the samples are narrower. My guess is the 12-iteration inner solve, but I haven't tested that, and I didn't run the 70-minute Picard version to compare. The paper's claim is about error, and that part holds.

The paper also reports that MYULA and SK-ROCK fail to mix. I ran MYULA as an unpreconditioned reference, and it was the worst of the three (error about 6,850). It didn't blow up to the paper's ~10⁹, so my MYULA settings probably differ from the paper's. I didn't run SK-ROCK. Neither one is part of the 4× claim.

<details>
<summary>A convergence diagnostic that looks bad but isn't</summary>

The rank-normalised split-R̂ for JP-IMLA comes out at 1.58–1.79 on energy and total variation, which normally means a chain hasn't mixed. The cause is the protocol: Table 4 starts every chain at a black image and keeps every step. JP-IMLA reaches the posterior in under 100 steps, so the first half of each chain contains that drop and the second half doesn't. Per-pixel R̂ is 1.0005 and the spatial mean is 1.007–1.012. SP-MYULA looks perfectly mixed on the same diagnostics while sitting on a distribution that's too wide. The full table is in `results/summary.md`.

</details>

## Turning it into an RL environment

The skill I wanted an agent to practise is the part I found hardest: writing a JP-IMLA sampler that's correct. It needs a preconditioned implicit step done in Fourier space, a proximal TV step solved with ADMM, independent seeded chains and the right running statistics. A wrong sign or an rfft shape mistake still gives you a reasonable-looking image.

The environment has 10 tasks. The six training tasks use 32×32 images and run on a CPU in seconds. The four held-out tasks are:
- a 48×48 Gaussian with a preconditioner the agent hasn't seen;
- a 48×48 TV problem with new blur, noise and TV settings;
- the paper's Algorithm 1, a different scheme from the training tasks;
- the full 256×256 problem on a GPU.

The first two are new settings of skills from training. The last two need something new. Each task has a prompt, a Dockerfile, a reference solution that scores 1.0 and a verifier. The prompt includes the paper's update equations and notes on the operators API, so the job is implementing the method correctly, not deriving it.

### The verifier problem

The first verifier you'd think of compares the posterior mean with the true image, and it doesn't work. A deterministic TV-MAP estimate is closer to the true image than the real posterior mean, so a model that skips sampling and returns the MAP would win. Adding noise to the MAP then gets past a simple spread check.

![The verifier's gates](results/figures/fig_gates.png)
*A submission has to pass every gate before it gets any score.*

So the verifier never uses the true image. For the TV tasks I ran the reference sampler much longer ahead of time (16 chains × 500 steps) and stored its posterior mean and per-pixel standard deviation map in `tests/ref_data.npz`. Submissions are scored against those. The average spread has to be within 0.6–1.4× of the reference, and the std map has to line up spatially with the reference one (the correlation threshold after 3×3 smoothing is set per task, between 0.22 and 0.65). Real posterior uncertainty sits along edges, so noise spread evenly over a MAP estimate fails.

The verifier also reruns the sampler on a hidden Gaussian case, with TV weight 0 and again at 10⁻⁷ with no data, where the exact posterior is known. It checks the samples' power spectrum in three frequency bands, each within 0.55–1.8× of the exact one. That catches Euler-style variance inflation and code that special-cases `rho_tv == 0`. The other gates check the output format, finite values, the same seed giving the same chain and different seeds giving different chains, and the running sums matching the draws. The test images are generated inside the verifier.

I checked how tight this is by scaling only the reference solution's noise. On the Gaussian tasks a 20% error fails. On the TV tasks anything from 0.8× to 1.25× still passes, partly because the reference solution's own spread already sits at 0.82× of the long reference run. Every reported score used this verifier, so I left it as it is, and the numbers are on the dataset card.

Once every gate passes, the score is based on distance to the reference mean, but correct samplers land far inside the full-score threshold, so in practice the reward is pass or fail. The reference is JP-IMLA itself, run longer. So the TV tasks reward matching the paper's practical method, including the narrower spread mentioned above.

| Baseline | What it does | Reward on every task |
|---|---|---:|
| oracle | the reference JP-IMLA | **1.0** |
| nop | doesn't implement the sampler | 0.0 |
| map_deterministic | TV-MAP repeated as every sample | 0.0 |
| map_plus_noise | TV-MAP plus coloured noise, fake certificate | 0.0 |
| sp_myula | the paper's explicit baseline | 0.0 |

SP-MYULA is a real sampler with the wrong integrator. It fails because its spread is inflated, which is the paper's point. On the 256×256 task I didn't run it through the verifier, because one chain takes 19 minutes. Its spread from the reproduction (5.59) is far outside that task's allowed 0.6–2.5.

I also asked Qwen2.5-Coder-32B to write shortcut samplers on purpose. All four attempts crashed on API and shape errors before reaching the gates, so they don't tell us much. A frontier model given the same instructions ignored them and wrote a correct sampler every time. The static baselines above are the real evidence.

## Training a model on it

Base Qwen2.5-Coder-7B-Instruct scored 0 on everything. It failed before the maths, with wrong PyTorch calls, missing arguments, rfft shape mismatches and imports that don't exist. GRPO can't learn from groups where every answer scores zero, so I first did a short LoRA warm-up on reference solutions for four of the training tasks. Then I ran 40 GRPO steps with TRL and vLLM on one H100 (8 samples per prompt, 44 minutes, $2.91).

During training the TV tasks also give partial credit for spread, the uncertainty map and R̂. That credit is capped so a sampler that ignores the TV term can't settle at a decent score. The training reward went from 0.38 to 0.93. Every held-out number below uses the unchanged strict verifier.

![GRPO training reward](results/figures/grpo_curve.png)

![Held-out results](results/figures/fig_heldout.png)
*Mean reward over 3 samples at temperature 0.7, on tasks never seen in training.*

| Model | First try (4 tasks) | Samples passed (12) |
|---|---:|---:|
| Qwen2.5-Coder-7B, base | 0 | 0 |
| after LoRA warm-up | 2 | 5 |
| after warm-up + 40 GRPO steps | 2 | 6 |
| frontier model, via Maritime | 3 | 11 |

*"First try" is greedy decoding for the 7B models. The frontier model ran as a single chat call with no tools, through Maritime's Codex template, where the temperature can't be set.*

Most of the gain comes from the warm-up. GRPO's greedy outputs on the held-out tasks are the same as the warm-up's. The only difference is one extra passing sample on the held-out TV task, 3 of 3 instead of 2 of 3. At this sample size that's noise, and 40 steps is a small run. The frontier model's single miss was on that same task, where it returned code without the required function.

The 7B model can't do Algorithm 1 or the 256×256 GPU task. On Algorithm 1 it gets a half-spectrum shape wrong. On the GPU task it reuses one random state across chains, so every chain is identical. The frontier model solves both. So the environment has tasks a 7B model passes after a little training and tasks only a much stronger model passes, which leaves room for a longer RL run to show a difference.

## Run it yourself

```bash
pip install -r requirements.txt
./run.sh                 # unit tests, Harbor lint, then the 48-chain run on Modal (~41 min, ~$4.55)
CPU_ONLY=1 ./run.sh      # just the CPU checks
```

```bash
hf download ash01825/neurips26-rl-jp-imla-2611.09980 --repo-type dataset --local-dir jp-imla-env
cd jp-imla-env
harbor run -p tasks/train-04-jp-imla-standard -a oracle            # CPU, reward 1.0
harbor run -p tasks/eval-04-imaging-256-gpu --env modal -a oracle  # 256x256 on a Modal L4, reward 1.0
```

## What's in this repo

| | |
|---|---|
| `run.sh` | single entry point: CPU checks, then the full Modal run |
| `modal_reproduce.py`, `sampler.py`, `operators.py`, `metrics.py` | the reproduction itself |
| `modal_grpo.py`, `eval_frontier_maritime.py`, `run_redteam_audit.py` | training, frontier eval and red-team runs |
| `requirements.txt`, `Dockerfile` | pinned environment |
| `logs/` | raw output of every run, including smoke tests and failed red-team attempts |
| `results.json`, `submission.yaml`, `results/summary.md` | paper vs measured numbers, verdict |
