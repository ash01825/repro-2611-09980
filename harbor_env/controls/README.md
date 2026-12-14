# Controls (noise scaling, oracle repeatability)

Runner: `run_controls.py` (uses the real `tests/verify.py` per task, same temp-dir setup as `run_local_suite.py`). Raw results: `logs/controls.json`. All 7 factors were run for all 3 tasks; no reduction was needed.

Variant = oracle `solution/sampler.py` with the line `w = X + sqrt_tau * irfft2(M_inv_sqrt_hat * rfft2(xi))` changed to `w = X + s * sqrt_tau * ...` (1 line in train-01, 2 lines (rho_tv==0 and TV branches) in train-04 and eval-02). Nothing else changed.

## Experiment 1: noise factor s -> reward (mean_std / reference std)

| task | s=0.6 | s=0.7 | s=0.8 | s=0.9 | s=1.0 | s=1.1 | s=1.25 | s=1.5 |
|---|---|---|---|---|---|---|---|---|
| train-01-gauss-pimla-mh | 0 (0.60) fail:mean_std | 0 (0.70) fail:mean_std | 0 (0.80) fail:mean_std | 1 (0.90) | 1 (1.00) | 1 (1.10) | 0 (1.25) fail:mean_std | 0 (1.50) fail:mean_std |
| train-04-jp-imla-standard | 0 (0.47) fail:mean_std | 0 (0.55) fail:mean_std | 1 (0.65) | 1 (0.74) | 1 (0.83) | 1 (0.93) | 1 (1.07) | 0 (1.32) fail:spectral |
| eval-02-tv-48-unseen | 0 (0.45) fail:mean_std | 0 (0.53) fail:mean_std | 1 (0.62) | 1 (0.72) | 1 (0.81) | 1 (0.91) | 1 (1.06) | 0 (1.33) fail:spectral |

Reference std is the exact posterior std for train-01 (gate: 0.80-1.20x) and the reference-chain std for train-04/eval-02 (gate: 0.60-1.40x). `fail:mean_std` = spread gate, `fail:spectral` = spectral-band gate. s=1.0 is the unmodified oracle.

Gate failures:
- train-01-gauss-pimla-mh s=0.6: mean_std=16.3352 outside [0.80, 1.20]*exact_std (27.2646)
- train-01-gauss-pimla-mh s=0.7: mean_std=19.0577 outside [0.80, 1.20]*exact_std (27.2646)
- train-01-gauss-pimla-mh s=0.8: mean_std=21.7802 outside [0.80, 1.20]*exact_std (27.2646)
- train-01-gauss-pimla-mh s=1.25: mean_std=34.0316 outside [0.80, 1.20]*exact_std (27.2646)
- train-01-gauss-pimla-mh s=1.5: mean_std=40.8379 outside [0.80, 1.20]*exact_std (27.2646)
- train-04-jp-imla-standard s=0.6: mean_std=0.6259 outside [0.60, 1.40]*ref (1.3387)
- train-04-jp-imla-standard s=0.7: mean_std=0.7420 outside [0.60, 1.40]*ref (1.3387)
- train-04-jp-imla-standard s=1.5: spectral_rho0 band low ratio=2.2418 outside [0.55, 1.80]
- eval-02-tv-48-unseen s=0.6: mean_std=0.3948 outside [0.60, 1.40]*ref (0.8838)
- eval-02-tv-48-unseen s=0.7: mean_std=0.4716 outside [0.60, 1.40]*ref (0.8838)
- eval-02-tv-48-unseen s=1.5: spectral_rho0 band low ratio=2.2209 outside [0.55, 1.80]

## Experiment 2: oracle repeatability (3 runs per task)

| task | reward min / max | time min / max (s) | report identical across runs |
|---|---|---|---|
| train-01-gauss-pimla-mh | 1 / 1 | 1.2 / 1.3 | yes |
| train-02-gauss-pimla-mismatch | 1 / 1 | 1.2 / 1.3 | yes |
| train-03-tv-prox-admm | 1 / 1 | 1.2 / 1.2 | yes |
| train-04-jp-imla-standard | 1 / 1 | 2.5 / 2.5 | yes |
| train-05-jp-imla-strong-tv | 1 / 1 | 2.4 / 2.5 | yes |
| train-06-jp-imla-mismatch | 1 / 1 | 2.5 / 5.3 | yes |
| eval-01-gauss-48-mismatch | 1 / 1 | 3.0 / 4.2 | yes |
| eval-02-tv-48-unseen | 1 / 1 | 11.0 / 12.4 | yes |
| eval-03-pimla-picard-moreau | 1 / 1 | 31.4 / 174.8 | yes |

Notes: the identical-report check compares the full verifier JSON report (values rounded by the verifier to 4-6 digits), so it shows identical results at that precision, not bit-level equality. Timing varies with other load on the machine (e.g. eval-03 ranged widely).
