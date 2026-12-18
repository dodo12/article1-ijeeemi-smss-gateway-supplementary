import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "synthetic_data_package", "data") + os.sep
OUT = os.path.join(ROOT, "results") + os.sep
import sys, json, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from gateway_des import run, SCEN, CFG, BASE
O = OUT
TQ = lambda n: stats.t.ppf(.975, n - 1)

def reps(sc, cfg, n=30, N=1000, seed0=7000):
    return pd.DataFrame([run(sc, cfg, N, seed0 + 1009 * k) for k in range(n)])

def summ(df, cols):
    out = {}
    for c in cols:
        v = df[c].dropna().values
        out[c] = v.mean(); out[c + "_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
        out[c + "_lo"] = v.mean() - TQ(len(v)) * out[c + "_sd"] / math.sqrt(len(v)); out[c + "_hi"] = v.mean() + TQ(len(v)) * out[c + "_sd"] / math.sqrt(len(v))
    return out

COLS = ["shown", "conf", "lat_p50", "lat_p95", "conf_p95", "att", "dup", "silent", "false_supp", "lost_restart", "overflow", "escal", "unresolved",
        "dmiss_d", "dmiss_c", "dmiss_d_p1", "dmiss_d_p2", "dmiss_d_p3", "dmiss_d_p4", "wait", "util"]
which = sys.argv[1]

if which == "E2":      # scenarios x configs, Markov channel, 30 seeds
    rows = []
    for s, sc in SCEN.items():
        for c in ["C0", "C1", "C2"]:
            df = reps(sc, CFG[c], 30, 1000, 7000 + 31 * int(s[1]))
            rows.append(dict(scenario=s, config=c, **summ(df, COLS)))
    E2 = pd.DataFrame(rows); E2.to_csv(O + "B_scenarios.csv", index=False)
    print(E2[["scenario", "config", "shown", "conf", "lat_p95", "att", "dup", "lost_restart", "escal", "dmiss_d", "wait"]].round(2).to_string())

if which == "E3":      # correlated outages
    rows = []
    for A in (.82, .94):
        for D in ["iid", 5, 30, 90, 300, 900]:
            for c in ["C1", "C2"]:
                sc = dict(A=A, q=.965, mu_transit=9.5, lam_min=4, p_ackloss=.02)
                sc["channel"] = "iid" if D == "iid" else "markov"
                if D != "iid": sc["D_off"] = D
                df = reps(sc, CFG[c], 30, 1000, 9000)
                rows.append(dict(A=A, D=str(D), config=c, **summ(df, ["shown", "conf", "unresolved", "att", "lat_p95", "dmiss_d", "escal"])))
    E3 = pd.DataFrame(rows); E3.to_csv(O + "B_correlated.csv", index=False)
    print(E3[["A", "D", "config", "shown", "conf", "unresolved", "att", "lat_p95", "dmiss_d"]].round(2).to_string())

if which == "E4":      # 2^5 factorial: K, B, T, PQ, DD
    levels = dict(K=(3, 4), B=(15., 12.), T=(30., 35.), pq=(0, 1), dedup=(0, 1))
    names = list(levels)
    scen_f = {"S2": SCEN["S2"], "S4": SCEN["S4"], "S5": SCEN["S5"], "S7": SCEN["S7"]}
    runs = []
    for s, sc in scen_f.items():
        for combo in itertools.product([0, 1], repeat=5):
            cfg = dict(CFG["C2"]); cfg.update({n: levels[n][l] for n, l in zip(names, combo)})
            df = reps(sc, cfg, 30, 1000, 11000)
            df["scenario"] = s
            for n, l in zip(names, combo): df[n] = 2 * l - 1
            runs.append(df)
    F = pd.concat(runs, ignore_index=True); F.to_csv(O + "B_factorial_runs.csv", index=False)
    eff = []
    for s in scen_f:
        d = F[F.scenario == s]
        X = np.column_stack([np.ones(len(d))] + [d[n].values for n in names] + [d[a].values * d[b].values for a, b in itertools.combinations(names, 2)])
        lab = ["Intercept"] + names + [f"{a}x{b}" for a, b in itertools.combinations(names, 2)]
        for out in ["conf", "shown", "dup", "lat_p95", "unresolved", "att"]:
            y = d[out].values
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            res = y - X @ beta; dfree = len(y) - X.shape[1]; s2 = res @ res / dfree
            se = np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
            for k, l in enumerate(lab):
                if k == 0: continue
                eff.append(dict(scenario=s, outcome=out, term=l, effect=2 * beta[k], lo=2 * (beta[k] - 1.96 * se[k]), hi=2 * (beta[k] + 1.96 * se[k])))
    E = pd.DataFrame(eff); E.to_csv(O + "B_factorial_effects.csv", index=False)
    for s in scen_f:
        for out in ["conf", "dup"]:
            e = E[(E.scenario == s) & (E.outcome == out)]
            e = e.reindex(e.effect.abs().sort_values(ascending=False).index).head(5)
            print(s, out, [(r.term, round(r.effect, 2)) for r in e.itertuples()])
