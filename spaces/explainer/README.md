---
title: Where the Blur Hides (P-IMLA Explainer)
emoji: 📊
colorFrom: gray
colorTo: green
sdk: static
pinned: false
license: apache-2.0
short_description: 1D pixel-row microscope for explicit vs implicit sampling
tags:
  - explainer
  - mcmc
  - bayesian-imaging
  - neurips-2026
  - arxiv:2611.09980
---

# Where the Blur Hides: Explicit vs. Implicit Deblurring Samplers

An interactive single-page explainer for Wang & Lu (2026), *Preconditioned Implicit Midpoint Langevin Sampling for Non-Smooth Bayesian Imaging* ([arXiv:2611.09980v1](https://arxiv.org/abs/2611.09980v1)).

- **Code & reproduction logs:** [ash01825/repro-2611-09980](https://github.com/ash01825/repro-2611-09980)
- **Harbor RL environment:** [ash01825/neurips26-rl-jp-imla-2611.09980](https://huggingface.co/datasets/ash01825/neurips26-rl-jp-imla-2611.09980)

## Why a 1D Pixel-Row Microscope?

Most papers on Bayesian image deblurring illustrate their samplers with abstract 2D Gaussian dot clouds. Looking at a cloud of dots, it is hard to see what "ill-conditioned Hessian" or "explicit Euler variance inflation" actually does to an image, or why preconditioning alone is not enough to fix a standard Langevin sampler.

This page replaces the abstract dot cloud with **one 64-pixel horizontal row from an image** (`Step Edge`, `Two Bars`, or `Narrow Slit`) that has been blurred and corrupted with sensor noise:

- **Plain Explicit (`ULA`):** Can only move as fast as the sharpest curvature allows. Average brightness updates right away, while blurred edge details barely budge.
- **Preconditioned Explicit (`P-ULA`):** Rescales every frequency so edges move fast, but aiming only by the slope at the start of a step overshoots. At `δ = 1.85`, the pixel strip fills with artificial snow (**`13.3×` inflated variance**, `3.65×` pixel standard deviation) before blowing up at `δ ≥ 2.0`.
- **Implicit Midpoint (`P-IMLA`):** Evaluates the slope at the midpoint between the current guess and the next guess. Overshoot cancels out, so carryover and fresh noise always sum to `100%` of the true posterior uncertainty at any step size—and at `δ = 2.0`, every single step produces an exact independent sample.

*Note: The live simulation uses an exact Fourier-diagonal 1D Gaussian smoothness prior (`κ = 259`) so Theorem 2 and Proposition 1 hold without inner optimization overhead in the browser.*
