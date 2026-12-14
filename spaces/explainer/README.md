---
title: Why a bigger step makes one sampler noisier
emoji: 🎯
colorFrom: red
colorTo: green
sdk: static
pinned: false
license: apache-2.0
short_description: Drag the step size, watch Euler inflate the variance
tags:
  - explainer
  - mcmc
  - bayesian-imaging
  - neurips-2026
  - arxiv:2611.09980
---

# Why a bigger step makes one sampler noisier and leaves the other exact

An interactive explainer for Wang & Lu (2026), *Preconditioned Implicit Midpoint Langevin Sampling for Non-Smooth Bayesian Imaging* ([arXiv:2611.09980](https://arxiv.org/abs/2611.09980v1)). One slider controls the step size, and two columns show the same posterior sampled with an explicit step and with the paper's implicit midpoint step.

## Why I chose this concept

I reproduced the paper's main table, where 2,000 midpoint steps beat 200,000 explicit steps by about 4×. Getting the code to run was fine. What I couldn't get my head around was the reason. The paper keeps saying the explicit sampler "inflates the variance" at big step sizes, while the midpoint one is "exact on Gaussians at any step size". I didn't see why a bigger step would make the samples *wider*. Less accurate, sure, but wider? I also didn't see how measuring the slope somewhere else could fix it completely instead of just making it smaller.

It clicked when I wrote out one step on a 1D bowl by hand. Every step keeps some fraction of where you were and adds fresh noise. The explicit step keeps (1 − δ). Once δ is past 1 that's negative, so you jump over the middle, and the kept part plus the noise only balance out at a spread wider than the truth: 3.65× too wide at δ = 1.85, and past δ = 2 it never settles at all. The midpoint step keeps (1 − δ/2)/(1 + δ/2), and that squared plus the noise is exactly 1 for every δ. Then I looked at my real 256×256 run: SP-MYULA's pixel spread was 5.587, against 5.591 in the paper. Same effect, just at full size. That's the thing I wanted someone else to be able to see in a minute instead of a day.

## How the page explains it

- **One slider, two columns.** Nothing changes between the columns except how the step is aimed, so whatever difference you see comes from that.
- **The bowl** shows one step with no noise: where the slope is measured and where the step lands. As δ grows you can watch the explicit step overshoot further than it started.
- **The histograms** are 4,000 copies of each sampler running live against the true posterior (dashed). The explicit one spreads out as δ grows and runs off the chart past 2. The midpoint one stays on the curve.
- **The pixel strip** is the same thing shown as a picture: one sampled row of an image with a sharp edge. The explicit sampler's extra variance looks like snow.
- **The sentence under each column** does the arithmetic live: how much of the old spread is kept, how much noise is added, and what they add up to.

The real problem also has a TV prior handled by a proximal step, and a preconditioner that makes every direction look like this bowl. The fold-out at the bottom explains both, but the page stays on the one idea I found confusing.

## Links

- Reproduction (Table 4 verified on Modal): [Space](https://huggingface.co/spaces/ash01825/neurips26-repro-2611.09980)
- RL environment built from the same sampler: [dataset](https://huggingface.co/datasets/ash01825/neurips26-rl-jp-imla-2611.09980)
- Code: [GitHub](https://github.com/ash01825/repro-2611-09980)
