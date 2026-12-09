#!/bin/bash
set -u

mkdir -p /logs/verifier
echo "0.0" > /logs/verifier/reward.txt

if ! python3 /tests/verify.py; then
    echo "0.0" > /logs/verifier/reward.txt
    exit 0
fi
