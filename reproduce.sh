#!/usr/bin/env bash
set -e
python -m pytest -m "not market_data"
for e in exp1 exp2 exp3 exp4 exp5 exp6 exp7; do
  python -m exp.$e
done
