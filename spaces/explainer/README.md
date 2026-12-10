---
title: The Variance Trap (P-IMLA Explainer)
emoji: 📊
colorFrom: indigo
colorTo: green
sdk: static
pinned: false
license: apache-2.0
short_description: Why explicit Langevin blows up & how P-IMLA cancels it
tags:
  - explainer
  - mcmc
  - bayesian-imaging
  - neurips-2026
  - arxiv:2611.09980
---

# The Variance Trap: Why Explicit Langevin Blows Up & How Implicit Midpoint Cancels It

An interactive, single-page visual explainer for **Preconditioned Implicit Midpoint Langevin Sampling for Non-Smooth Bayesian Imaging** (Wang & Lu, [arXiv:2611.09980v1](https://arxiv.org/abs/2611.09980v1)), built for the [NeurIPS 2026 ML Intern Reproduction Hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro).

## Why I chose this concept, what was confusing, and how this Space explains it

When I first read the paper, the main headline looked almost suspicious: their sampler (`P-IMLA` / `JP-IMLA`) takes **2,000** steps and gets 4× lower error than `SP-MYULA` taking **200,000** steps—while `SP-MYULA` already uses the exact same preconditioner $M = H$!

My naive intuition was: *"Once you precondition an ill-conditioned Gaussian so every direction has curvature 1, shouldn't plain explicit Langevin (`P-ULA`) already be easy and fast?"*

The confusing piece in **Proposition 1 & Theorem 2** of the paper is that **preconditioning alone does not fix explicit Euler**:
- Even after preconditioning to unit curvature, explicit Euler adds discretization variance equal to $\frac{1}{1 - \delta/2}$ of the true target variance. At $\delta = 1.8$, it looks stable and mixes fast, yet its sample cloud is **10× too wide** ($\mathrm{VR} = 10$). At $\delta \ge 2.0$, it explodes.
- Implicit midpoint evaluates the gradient at the midpoint $\frac{X_n + X_{n+1}}{2}$. That turns the update contraction into the Cayley transform $r = \frac{1 - \delta/2}{1 + \delta/2}$ and scales the injected noise by $\frac{2\sqrt{\delta/2}}{1 + \delta/2}$. Because $(1 - a)^2 + 4a \equiv (1 + a)^2$ for **every** $a = \delta/2 > 0$, the stationary variance ratio is **identically 1.000** at any step size—and at $\delta = 2.0$, $r = 0$, giving exact i.i.d. draws in a single step.

This Space puts **Explicit Euler (`ULA` / `P-ULA`)** and **Implicit Midpoint (`P-IMLA`)** side by side on a live 2D stretched valley so you can drag $\delta$ toward $2.0$ and watch the red ellipse inflate and explode on the left while the green ellipse stays locked onto the dashed target on the right.
