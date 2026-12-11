---
title: Deblur & Doubt (JP-IMLA Workflow)
emoji: 🧩
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: '3.12'
pinned: false
license: apache-2.0
short_description: Compare deblurring solvers & doubt maps on blurry scans
tags:
  - gradio-workflow
  - bayesian-imaging
  - mcmc
  - neurips-2026
  - arxiv:2611.09980
---

# Deblur & Doubt: Multi-Draw Consensus Workflow (`arXiv:2611.09980v1`)

A `gr.Workflow` pipeline built around Wang & Lu (2026), *Preconditioned Implicit Midpoint Langevin Sampling for Non-Smooth Bayesian Imaging* ([arXiv:2611.09980v1](https://arxiv.org/abs/2611.09980v1)).

## Why I built this workflow and why it helps the ML community

Most image restoration pipelines give you a single sharpened picture (`TV-MAP`) and hide how much the algorithm had to guess. When a blurred sign or medical scan loses fine details, you want two things from a solver: a clean restoration and an honest map of which edges are uncertain.

This workflow runs three solvers side by side on the exact same blurry input—Wang & Lu's **Implicit Midpoint (`JP-IMLA`)**, earlier **Explicit Euler (`SP-MYULA`)**, and deterministic **Standard Deblurrer (`TV-MAP`)**—and then passes all three into a downstream **Doubt & Consensus Auditor**:

- **4 Possible Originals (Contact Sheets):** Because `JP-IMLA` and `SP-MYULA` are posterior samplers, each solver outputs 4 separate plausible sharp images so you can see directly what stays solid and what fluctuates.
- **Doubt Overlay & Shared-Scale Uncertainty Maps:** Highlights pixels whose posterior spread exceeds a sensitivity threshold (`Strict`, `Balanced`, or `Lenient`). `TV-MAP` flags nothing (`0%` warning even on errors); `SP-MYULA` floods almost the entire frame in red because explicit Euler inflates variance; `JP-IMLA` keeps spread calibrated and concentrates red doubt marks around ambiguous boundaries.
- **Centerline ±2σ Profile:** Plots a 1D slice through the middle of the image against each method's `±2σ` confidence band (matching Figure 3 of the paper).
