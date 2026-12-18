import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "synthetic_data_package", "data") + os.sep
OUT = os.path.join(ROOT, "results") + os.sep
import sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import qmc
from gateway_des import run, CFG
O = OUT
cfgname = sys.argv[1]
NB, NMSG, NSEED = 256, 1000, 4
names = ["A", "q", "mu_ack", "lam_min", "D_off", "p_ackloss", "restart_per_h", "p_corrupt"]
lo = np.array([.70, .80, 3., np.log(2.), np.log(5.), 0., 0., 0.])
hi = np.array([.995, .995, 40., np.log(40.), np.log(300.), .20, 6., .20])
def scale(u):
    x = lo + u * (hi - lo)
    x[:, 3] = np.exp(x[:, 3]); x[:, 4] = np.exp(x[:, 4])
    return x
sob = qmc.Sobol(d=2 * len(names), scramble=True, seed=20261215).random(NB)
Aa, Bb = scale(sob[:, :len(names)]), scale(sob[:, len(names):])
def evalrow(x, seed):
    sc = dict(zip(names, x)); sc["mu_transit"] = 8.
    sc["D_off"] = float(sc["D_off"])
    rs = [run(sc, CFG[cfgname], NMSG, 5000 + 7 * r) for r in range(NSEED)]     # common random numbers across rows
    return tuple(float(np.mean([o[k] for o in rs])) for k in ("conf", "lat_p95", "dmiss_d", "shown"))
def evalmat(X, base):
    return np.array([evalrow(x, base + k) for k, x in enumerate(X)])
fA = evalmat(Aa, 100000); fB = evalmat(Bb, 200000)
fAB = []
for i in range(len(names)):
    ABi = Aa.copy(); ABi[:, i] = Bb[:, i]
    fAB.append(evalmat(ABi, 300000 + 1000 * i))
fAB = np.array(fAB)           # (d, NB, 4)
outs = ["conf", "lat_p95", "dmiss_d", "shown"]
rng = np.random.default_rng(1)
rows = []
for j, o in enumerate(outs):
    a, b = fA[:, j], fB[:, j]; ab = fAB[:, :, j]
    ok = np.isfinite(a) & np.isfinite(b) & np.all(np.isfinite(ab), axis=0)
    a, b, ab = a[ok], b[ok], ab[:, ok]
    def idx(a, b, ab):
        v = np.var(np.concatenate([a, b]), ddof=1)
        s1 = 1 - 0.5 * np.mean((b - ab) ** 2, axis=1) / v; st = 0.5 * np.mean((a - ab) ** 2, axis=1) / v
        return s1, st
    s1, st = idx(a, b, ab)
    bs1, bst = [], []
    for _ in range(300):
        k = rng.integers(0, len(a), len(a)); x, y = idx(a[k], b[k], ab[:, k]); bs1.append(x); bst.append(y)
    bs1, bst = np.array(bs1), np.array(bst)
    for i, n in enumerate(names):
        rows.append(dict(config=cfgname, output=o, param=n, S1=s1[i], S1_lo=np.percentile(bs1[:, i], 2.5), S1_hi=np.percentile(bs1[:, i], 97.5),
                         ST=st[i], ST_lo=np.percentile(bst[:, i], 2.5), ST_hi=np.percentile(bst[:, i], 97.5)))
S = pd.DataFrame(rows); S.to_csv(O + f"B_sobol_{cfgname}.csv", index=False)
# parameter-space samples (all evaluated rows) for requirement maps and uncertainty propagation
allX = np.vstack([Aa, Bb] + [np.where(np.arange(len(names)) == i, Bb[:, [i]], Aa) for i in range(len(names))])
allF = np.vstack([fA, fB] + [fAB[i] for i in range(len(names))])
D = pd.DataFrame(allX, columns=names); D["conf"], D["lat_p95"], D["dmiss_d"], D["shown"] = allF.T
D["config"] = cfgname; D.to_csv(O + f"B_param_space_{cfgname}.csv", index=False)
# Monte Carlo noise (between-seed) variance measured directly at 48 random parameter points x 8 independent seeds
pts = Aa[:48]; nv = []
for x in pts:
    sc = dict(zip(names, x)); sc["mu_transit"] = 8.; sc["D_off"] = float(sc["D_off"])
    nv.append(np.var([run(sc, CFG[cfgname], NMSG, 900000 + 13 * r)["conf"] for r in range(8)], ddof=1))
noise_var = float(np.mean(nv)) / NSEED
json.dump(dict(config=cfgname, total_var=float(D.conf.var()), noise_var_single=float(np.mean(nv)), noise_var_avg=noise_var,
               share=noise_var / float(D.conf.var()), pct=np.percentile(D.conf, [5, 25, 50, 75, 95]).tolist(),
               p_req=float(np.mean((D.conf >= 95) & (D.dmiss_d <= 5))), n=len(D)), open(O + f"B_noise_{cfgname}.json", "w"))
print(cfgname, "total var of conf %.1f ; MC-noise var (binomial approx) %.2f ; share %.3f" % (D.conf.var(), noise_var, noise_var / D.conf.var()))
print("conf percentiles 5/50/95:", np.percentile(D.conf, [5, 50, 95]).round(1), "| P(conf>=95 & dmiss<=5): %.3f" % np.mean((D.conf >= 95) & (D.dmiss_d <= 5)))
print(S[S.output == "conf"].round(3).to_string())
print(S[S.output == "dmiss_d"][["param", "S1", "ST"]].round(3).to_string())
