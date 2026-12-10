#!/usr/bin/env bash
set -euo pipefail

echo "[1/3] Running local unit tests (phantoms, operators, certificates, diagnostics)..."
python test_unit.py

echo "[2/3] Linting all 10 Harbor RL tasks..."
harbor lint harbor_env/tasks/train-* harbor_env/tasks/eval-*

echo "[3/3] Local checks passed."
echo ""
echo "Optional GPU runs (require Modal auth):"
echo "  Full Table 4 & Table 10 reproduction (48 chains on L4, ~\$4.55):"
echo "    modal run modal_reproduce.py --mode full"
echo "  Flagship 256x256 Harbor RL oracle canary (Modal L4):"
echo "    harbor run -p harbor_env/tasks/eval-04-imaging-256-gpu --env modal --agent oracle"
