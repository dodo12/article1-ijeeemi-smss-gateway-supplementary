import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "synthetic_data_package", "data") + os.sep
OUT = os.path.join(ROOT, "results") + os.sep
import sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import model_a as ma
O = OUT
NREP = 30
rows = []
for r in range(1, NREP + 1):
    for si, s in enumerate(ma.SC):
        for ci, c in enumerate(ma.CF):
            o = ma.simulate(ma.scen(s), ma.CFG[c], 1000, 20261121 + 100003 * r + si * 100 + ci, name=s)
            rows.append(dict(rep=r, scenario=s, config=c, **o))
RP = pd.DataFrame(rows); RP.to_csv(O + "modelA_replicates.csv", index=False)
g = RP.groupby(["scenario", "config"])
SUM = g.agg(ACR_mean=("ACR", "mean"), ACR_sd=("ACR", "std"), DR_mean=("DR", "mean"), DR_sd=("DR", "std"),
            mean_delay=("mean", "mean"), mean_delay_sd=("mean", "std"), p95=("p95", "mean"), p95_sd=("p95", "std"),
            dup_mean=("dup", "mean"), dup_sd=("dup", "std")).reset_index()
tq = stats.t.ppf(.975, NREP - 1)
SUM["ACR_lo"] = SUM.ACR_mean - tq * SUM.ACR_sd / math.sqrt(NREP); SUM["ACR_hi"] = SUM.ACR_mean + tq * SUM.ACR_sd / math.sqrt(NREP)
SUM["binom_sd"] = [100 * math.sqrt(p / 100 * (1 - p / 100) / 1000) for p in SUM.ACR_mean]
SUM.to_csv(O + "modelA_multiseed_summary.csv", index=False)
# pooled by config across seeds
pool = RP.groupby(["config", "rep"]).agg(ACR=("ACR", "mean"), DR=("DR", "mean"), mean=("mean", "mean")).reset_index()
PS = pool.groupby("config").agg(ACR_mean=("ACR", "mean"), ACR_sd=("ACR", "std"), DR_mean=("DR", "mean"), DR_sd=("DR", "std")).reset_index()
PS["ACR_lo"] = PS.ACR_mean - tq * PS.ACR_sd / math.sqrt(NREP); PS["ACR_hi"] = PS.ACR_mean + tq * PS.ACR_sd / math.sqrt(NREP)
PS.to_csv(O + "modelA_multiseed_pooled.csv", index=False)
print(PS.round(2).to_string())

# ---- convergence: SD of ACR across 100 replicates vs N
conv = []
for (s, c) in [("S2_intermittent", "C1_retry"), ("S4_delayed_ack", "C1_retry"), ("S3_transmission_failure", "C0_baseline")]:
    for n in [100, 250, 500, 1000, 2000, 5000]:
        v = [ma.simulate(ma.scen(s), ma.CFG[c], n, 555000 + 17 * k + n, name=s)["ACR"] for k in range(100)]
        p = np.mean(v) / 100
        conv.append(dict(scenario=s, config=c, n=n, mean=np.mean(v), sd=np.std(v, ddof=1), binom_sd=100 * math.sqrt(p * (1 - p) / n),
                         halfwidth=1.96 * np.std(v, ddof=1)))
CV = pd.DataFrame(conv); CV.to_csv(O + "modelA_convergence.csv", index=False)
print(CV.round(2).to_string())

# ---- effect sizes for latency (original single-seed data): bootstrap CIs, A12, MWU
ev = pd.read_csv(DATA + "synthetic_message_events.csv")
rng = np.random.default_rng(424242)
def holm(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj
res = []
B = 2000
for s in ma.SC:
    for a, b in [("C0_baseline", "C1_retry"), ("C1_retry", "C2_reliable"), ("C0_baseline", "C2_reliable")]:
        xa = ev[(ev.scenario == s) & (ev.configuration == a)].end_to_end_delay_s.values
        xb = ev[(ev.scenario == s) & (ev.configuration == b)].end_to_end_delay_s.values
        ia = rng.integers(0, len(xa), (B, len(xa))); ib = rng.integers(0, len(xb), (B, len(xb)))
        A_ = xa[ia]; B_ = xb[ib]
        d_mean = B_.mean(1) - A_.mean(1); d_med = np.median(B_, 1) - np.median(A_, 1)
        d_p95 = np.percentile(B_, 95, axis=1) - np.percentile(A_, 95, axis=1)
        u = stats.mannwhitneyu(xb, xa, alternative="two-sided")
        a12 = u.statistic / (len(xa) * len(xb))
        res.append(dict(scenario=s, a=a, b=b, d_mean=xb.mean() - xa.mean(), d_mean_lo=np.percentile(d_mean, 2.5), d_mean_hi=np.percentile(d_mean, 97.5),
                        d_med=np.median(xb) - np.median(xa), d_med_lo=np.percentile(d_med, 2.5), d_med_hi=np.percentile(d_med, 97.5),
                        d_p95=np.percentile(xb, 95) - np.percentile(xa, 95), d_p95_lo=np.percentile(d_p95, 2.5), d_p95_hi=np.percentile(d_p95, 97.5),
                        A12=a12, p_mwu=u.pvalue))
ES = pd.DataFrame(res); ES["p_mwu_holm"] = holm(ES.p_mwu.values); ES.to_csv(O + "modelA_latency_effects.csv", index=False)
print(ES.round(3).head(9).to_string())
