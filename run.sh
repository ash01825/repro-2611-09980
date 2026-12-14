#!/usr/bin/env bash
# One entry point for the whole reproduction.
#   ./run.sh              CPU checks, then the full 48-chain Table 4 / Table 10 run on Modal (~41 min, ~$4.55)
#   CPU_ONLY=1 ./run.sh   CPU checks only (no Modal account needed)
set -euo pipefail

echo "[1/3] Unit tests: phantoms, operators, certificates, diagnostics"
python test_unit.py

echo "[2/3] Lint the 10 Harbor tasks"
if command -v harbor >/dev/null 2>&1; then
  harbor lint harbor_env/tasks/train-* harbor_env/tasks/eval-*
else
  echo "  harbor not installed, skipping (uv tool install harbor)"
fi

if [ "${CPU_ONLY:-0}" = "1" ]; then
  echo "[3/3] CPU_ONLY=1, skipping the GPU run"
  exit 0
fi

echo "[3/3] Full reproduction on Modal: 48 chains in parallel on L4 GPUs"
modal run modal_reproduce.py --mode full
echo "Results: logs/full_results.json (compare with results.json)"
