import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "synthetic_data_package", "data") + os.sep
OUT = os.path.join(ROOT, "results") + os.sep
"""Model A (original stochastic abstraction): exact copy of the logic used to generate the distributed dataset."""
import numpy as np, pandas as pd
D = DATA
par = pd.read_csv(D + "scenario_parameters.csv").set_index("scenario")
SC = list(par.index); CF = ["C0_baseline", "C1_retry", "C2_reliable"]
CFG = {"C0_baseline": dict(K=1, B=0, T=30, dedup=0, pq=0),
       "C1_retry": dict(K=3, B=15, T=30, dedup=0, pq=0),
       "C2_reliable": dict(K=4, B=12, T=35, dedup=1, pq=1)}
def scen(s):
    return dict(A=par.loc[s, "network_availability"], q=par.loc[s, "base_success"], delay=par.loc[s, "mean_delay_s"],
                load=par.loc[s, "load_per_min"], outage=par.loc[s, "outage_mean_s"])
PROFILES_W = [.34, .27, .18, .13, .08]

def simulate(sc, cfg, n, seed, name="SX", gain_pq_s2=None):
    rng = np.random.default_rng(seed)
    K, dedup, pq, T, B = cfg["K"], cfg["dedup"], cfg["pq"], cfg["T"], cfg["B"]
    res = dict(deliv=0, conf=0, delays=[], att=0, dup=0)
    for i in range(n):
        rng.choice(5, p=PROFILES_W)
        pr = int(rng.choice([1, 2, 3, 4], p=[.12, .28, .42, .18]))
        rng.uniform(0, 86400)
        qd = max(0, float(rng.gamma(1.8, (sc["load"] / 7.0) * 2.2)))
        if pr == 1: qd *= .65
        rp = 0.
        if name == "S7_gateway_restart" and rng.random() < .025:
            rp = float(rng.uniform(45, 180))
            if pq: rp *= .35
        dr = .055 if name == "S5_duplicate_delivery" else .008
        ep = sc["q"]
        if name == "S2_intermittent" and pq:
            g = .055 if gain_pq_s2 is None else gain_pq_s2
            ep = min(.995, ep + g)
        if name == "S3_transmission_failure" and K > 1: ep = min(.995, ep + .025)
        if name == "S6_high_load": ep -= .035 if K == 1 else .012
        ep = max(.45, min(.995, ep))
        att, deliv, tot, dups = 0, False, qd + rp, 0
        for a in range(1, K + 1):
            att = a
            un = rng.random() > sc["A"]
            if un:
                mo = sc["outage"] if sc["outage"] > 0 else 8
                rng.exponential(mo); ok = False
            else:
                ok = rng.random() < ep
            tot += float(rng.exponential(sc["delay"]))
            if ok:
                deliv = True
                if name in ("S4_delayed_ack", "S5_duplicate_delivery") and a > 1 and rng.random() < dr: dups += 1
                break
            if a < K: tot += B
        mu_ack = 28 if name == "S4_delayed_ack" else sc.get("mu_ack", 5)
        ackd = float(rng.exponential(mu_ack)) if deliv else np.nan
        ack = bool(deliv and ackd <= T)
        if deliv and not ack and K > 1:
            if rng.random() < .35 and not dedup: dups += 1
        if dedup: dups = 0
        if not deliv: tot += T * max(0, K - 1)
        res["deliv"] += deliv; res["conf"] += (deliv and ack); res["delays"].append(tot); res["att"] += att; res["dup"] += dups
    d = np.array(res["delays"])
    return dict(DR=100 * res["deliv"] / n, ACR=100 * res["conf"] / n, mean=d.mean(), p95=np.quantile(d, .95), att=res["att"] / n,
                dup=res["dup"])

