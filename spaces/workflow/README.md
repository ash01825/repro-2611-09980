---
title: Bayesian Deconvolution Workflow (JP-IMLA vs SP-MYULA)
emoji: 🧩
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: '3.12'
pinned: false
license: apache-2.0
short_description: Side-by-side Bayesian deconvolution JP-IMLA vs SP-MYULA
tags:
  - gradio-workflow
  - bayesian-imaging
  - mcmc
  - neurips-2026
  - arxiv:2611.09980
---

# Bayesian Deconvolution Workflow: `JP-IMLA` vs. `SP-MYULA` vs. `TV-MAP`

A `gr.Workflow` built around Wang & Lu (2026), *Preconditioned Implicit Midpoint Langevin Sampling for Non-Smooth Bayesian Imaging* ([arXiv:2611.09980v1](https://arxiv.org/abs/2611.09980v1)), for the [NeurIPS 2026 ML Intern Reproduction Hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro).

## Why I built this workflow and why it helps the ML community

Most image deblurring demos only show a single restored picture. In inverse problems like medical imaging or microscopy, a sharp point estimate (`TV-MAP`) is not enough—you also want a calibrated pixelwise uncertainty map $\hat{\sigma}(i, j)$ showing *which* edges and features are genuinely supported by the noisy measurements and which ones are ambiguous.

Prior preconditioned explicit samplers like `SP-MYULA` give you an uncertainty map, but explicit Euler discretization inflates pixelwise variance across flat regions unless you take hundreds of thousands of tiny steps. `JP-IMLA` fixes that discretization bias with an implicit midpoint step, concentrating posterior uncertainty cleanly along object boundaries where blur actually destroys information.

Wiring `JP-IMLA`, explicit `SP-MYULA`, and deterministic `TV-MAP` onto the same degraded input inside a visual `gr.Workflow` canvas makes that trade-off concrete in seconds: you can upload any image, tune the blur and noise levels, inspect each solver's output and runtime node-by-node, and compare both the restored images and their uncertainty maps side by side.
