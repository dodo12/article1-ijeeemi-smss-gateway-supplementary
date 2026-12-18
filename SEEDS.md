# Random seeds

* Model A dataset: base seed 20261121; cell (scenario s, configuration c) uses seed 20261121 + 100 s + c (s = 0..6, c = 0..2).
* Model A multi-seed study: replicate r = 1..30 uses 20261121 + 100003 r + 100 s + c. Convergence study: 555000 + 17 k + N (k = 0..99).
* Model A one-at-a-time sensitivity: 777+k, 888+k, 999+k, 1111+k (see `analysis.py`).
* Model B: replicate k of a cell uses seed0 + 1009 k, with seed0 = 7000 + 31 i (scenarios), 9000 (correlated outages), 11000 (factorial), 21000 (load), 31000 (restart), 41000 (deduplication), 51000 (strategies).
* Model B global sensitivity: common random numbers 5000 + 7 r (r = 0..3) for every parameter set; Sobol sequence scrambled with seed 20261215; noise replicates 900000 + 13 r.
* Bootstrap (latency effects): seed 424242, 2,000 resamples.
All generators are NumPy `default_rng` (PCG64).
