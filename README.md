# Supplementary material (version 2.0) — Reliability assessment of a Raspberry Pi–Arduino–SIM800L SMS gateway for hospital maintenance notifications

Software-emulation **proof of concept** using **synthetic data only**. No hardware, GSM network, hospital or patient data were used.
Every number produced by this repository is a simulation result conditional on assumed parameters; none is a measurement of a physical gateway.

Manuscript: *Reliability Assessment of a Raspberry Pi–Arduino–SIM800L SMS Gateway for Hospital Maintenance Notifications: A Software-Emulation Proof of Concept Using Synthetic Data* (IJEEEMI, revised version).

## Contents

| Path | Description |
|---|---|
| `synthetic_data_package/` | Original synthetic dataset (21,000 message records, 29,195 arrival records), scenario parameters, facility profiles, data dictionary and generator (Model A, seed 20261121). |
| `code/model_a.py` | Model A: exact copy of the stochastic abstraction used to generate the dataset (reproduces all 21 cell summaries). |
| `code/gateway_des.py` | Model B: discrete-event emulation (priority queue, finite capacity, single-server modem, Markov ON/OFF channel, acknowledgement-triggered retransmission, restarts, persistent/volatile queue, imperfect deduplication, alternative strategies). |
| `code/analysis.py`, `code/figs.py` | Model A statistics (Wilson, Newcombe, Fisher, Holm), closed-form verification, one-at-a-time sensitivity, Figures 3–6, 10. |
| `code/exp_a.py` | Model A: 30 independent seeds, convergence study, latency effect sizes (bootstrap, probability of superiority). |
| `code/des_verify.py` | Model B verification against M/M/1, non-preemptive priority queue (Cobham), retry-chain and identifier-collision formulas. |
| `code/exp_b1.py`, `exp_b2.py`, `exp_b3.py` | Model B experiments: scenarios, correlated outages, 2^5 factorial ablation, load, restarts, deduplication, strategies, Sobol global sensitivity. |
| `code/figs2.py` | Figures 1, 3, 7–9 of the revised manuscript (state diagram, seeds, Model B panels, strategies, factorial and Sobol). |
| `results/` | All tables (CSV/JSON) behind the manuscript. |
| `figures/` | All figures (PNG, 300 dpi). |
| `requirements.txt`, `run_all.sh` | Dependency versions and one-command reproduction. |
| `SEEDS.md` | Random-seed conventions. |

## Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy==2.5.4 pandas==3.0.6 scipy==1.18.1 matplotlib==3.11.2
bash run_all.sh        # about 15 minutes on a single core
```

Individual experiments can be run separately, e.g. `python3 code/exp_b1.py E3` (correlated outages).
Model A files regenerate bit-for-bit from the seed; the supplied script verifies this. Model B results are fully determined by the seeds listed in `SEEDS.md`.

## What is and is not modelled

* Modelled: Poisson arrivals, priorities, finite queue, single modem with exponential service, Markov ON/OFF availability, per-attempt success, transit and acknowledgement delays, acknowledgement loss, bounded retransmission with fixed/exponential backoff, fixed/adaptive timeout, store-and-forward, restarts with volatile or persistent queue (record loss, record corruption, in-flight ambiguity), receiver deduplication with finite identifier length, time-to-live and receiver restarts.
* Not modelled: GSM radio stack, SIM registration, operator scheduling, AT-command timing, modem firmware behaviour, memory or flash-write mechanics, security events, human response time.
* Hypothetical delivery/confirmation deadlines (120/300/900/3600 s and 300/600/1800/7200 s) are illustrative operational thresholds, not clinical or regulatory standards.

## Citation and licence

See `CITATION.cff`. Code: MIT licence. Data and figures: CC BY 4.0. (Authors: confirm the licence choice before release.)
A persistent identifier (Zenodo DOI) is to be minted from a tagged release (v2.0) and added to the final manuscript.
