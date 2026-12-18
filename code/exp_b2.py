import sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from exp_b1 import reps, summ, SCEN, CFG, O
which = sys.argv[1]

if which == "E5":      # load sweep, FIFO vs priority scheduling, C1 vs C2
    rows = []
    base = dict(A=.98, q=.96, mu_transit=5., lam_min=4, D_off=10)
    for lam in [5, 10, 20, 30, 35, 40, 50, 60]:
        for c in ["C1", "C2"]:
            for pr in (0, 1):
                cfg = dict(CFG[c]); cfg["prio"] = pr
                sc = dict(base); sc["lam_min"] = lam
                df = reps(sc, cfg, 20, 1000, 21000)
                rows.append(dict(lam=lam, config=c, prio=pr, **summ(df, ["shown", "conf", "wait", "lat_p95", "overflow", "att", "util", "dmiss_d", "dmiss_d_p1", "unresolved"])))
    E = pd.DataFrame(rows); E.to_csv(O + "B_load.csv", index=False)
    print(E[["lam", "config", "prio", "util", "att", "wait", "lat_p95", "overflow", "conf", "dmiss_d_p1", "dmiss_d"]].round(2).to_string())

if which == "E6":      # restart / persistence
    rows = []
    base = dict(SCEN["S7"])
    for rate in [0, 1, 2, 4, 8]:
        for label, cfg, pc, pq_ in [("volatile", dict(CFG["C2"], pq=0), .05, .01), ("persistent", dict(CFG["C2"], pq=1), 0., 0.),
                                    ("persistent", dict(CFG["C2"], pq=1), .05, .01), ("persistent", dict(CFG["C2"], pq=1), .20, .10)]:
            sc = dict(base); sc["restart_per_h"] = rate; sc["p_corrupt"] = pc; sc["p_qcorrupt"] = pq_
            df = reps(sc, cfg, 30, 1000, 31000)
            tag = label if label == "volatile" else f"persistent (p_corrupt={pc}, p_qcorrupt={pq_})"
            rows.append(dict(rate=rate, queue=tag, **summ(df, ["shown", "conf", "lost_restart", "unresolved", "dup", "lat_p95", "att", "restarts"])))
    E = pd.DataFrame(rows); E.to_csv(O + "B_restart.csv", index=False)
    print(E[["rate", "queue", "restarts", "shown", "conf", "lost_restart", "unresolved", "dup", "lat_p95"]].round(2).to_string())

if which == "E7":      # imperfect deduplication
    rows = []
    base = dict(SCEN["S5"])
    def go(tag, val, **kw):
        sc = dict(base); sc.update(kw)
        for c in ("C1", "C2"):
            df = reps(sc, CFG[c], 30, 1000, 41000)
            rows.append(dict(factor=tag, value=val, config=c, **summ(df, ["shown", "conf", "dup", "false_supp", "silent", "att"])))
    for b in [6, 8, 10, 12, 16, 32]: go("id_bits", b, id_bits=b, lam_min=4)
    for r in [0, 1, 4, 12, 30]: go("rx_restart_per_h", r, rx_restart_per_h=r)
    for p in [.02, .10, .30]: go("p_ackloss", p, p_ackloss=p)
    for ttl in [30, 120, 900, 3600]: go("ttl", ttl, ttl=ttl, p_ackloss=.3, A=.9, D_off=60)
    E = pd.DataFrame(rows); E.to_csv(O + "B_dedup.csv", index=False)
    print(E[["factor", "value", "config", "dup", "false_supp", "silent", "shown", "conf"]].round(2).to_string())

if which == "E8":      # alternative strategies
    strategies = {
        "Bounded retry K=3 (C1-like, fixed backoff)": dict(CFG["C1"], pq=1, dedup=1),
        "Bounded retry K=4 (C2)": dict(CFG["C2"]),
        "Bounded retry K=6": dict(CFG["C2"], K=6),
        "Exponential backoff (K=4)": dict(CFG["C2"], backoff="exp"),
        "Exponential backoff (K=6)": dict(CFG["C2"], K=6, backoff="exp"),
        "Adaptive ACK timeout (K=4)": dict(CFG["C2"], tmode="adaptive"),
        "Priority-aware (K=4)": dict(CFG["C2"], prio=1),
        "Store-and-forward (K=4)": dict(CFG["C2"], saf=1),
        "Store-and-forward + exp. backoff (K=6)": dict(CFG["C2"], K=6, saf=1, backoff="exp"),
    }
    chans = {"Correlated outages (A=0.82, D=90 s)": dict(SCEN["S2"]), "Harsh channel (A=0.94, q=0.78, D=20 s)": dict(SCEN["S3"]),
             "Slow ACK (mean 28 s)": dict(SCEN["S4"]), "High load (35/min)": dict(SCEN["S6"])}
    rows = []
    for ch, sc in chans.items():
        for name, cfg in strategies.items():
            df = reps(sc, cfg, 30, 1000, 51000)
            rows.append(dict(channel=ch, strategy=name, **summ(df, ["shown", "conf", "att", "lat_p95", "dup", "dmiss_d", "dmiss_d_p1", "escal", "unresolved", "util"])))
    E = pd.DataFrame(rows); E.to_csv(O + "B_strategies.csv", index=False)
    pd.set_option("display.width", 250)
    print(E[["channel", "strategy", "conf", "att", "lat_p95", "dup", "dmiss_d", "dmiss_d_p1"]].round(2).to_string())
