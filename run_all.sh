#!/usr/bin/env bash
# Reproduces every result and figure of the revised manuscript (about 15 minutes on one CPU core).
set -e
cd "$(dirname "$0")/code"
python3 ../synthetic_data_package/scripts/generate_synthetic_data.py   # regenerates the Model A dataset (seed 20261121)
python3 analysis.py            # Model A statistics, closed-form verification, one-at-a-time sensitivity
python3 exp_a.py               # Model A: 30 independent seeds, convergence, latency effect sizes
python3 des_verify.py          # Model B verification against M/M/1, Cobham, retry-chain and collision laws
python3 exp_b1.py E2           # Model B scenarios x configurations (30 seeds)
python3 exp_b1.py E3           # correlated outages
python3 exp_b1.py E4           # 2^5 factorial ablation
python3 exp_b2.py E5           # load, priorities, overflow
python3 exp_b2.py E6           # restarts and persistence
python3 exp_b2.py E7           # imperfect deduplication
python3 exp_b2.py E8           # alternative strategies
python3 exp_b3.py C1           # global (Sobol) sensitivity, configuration C1
python3 exp_b3.py C2           # global (Sobol) sensitivity, configuration C2
python3 figs.py && python3 figs2.py
