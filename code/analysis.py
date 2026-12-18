import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "synthetic_data_package", "data") + os.sep
OUT = os.path.join(ROOT, "results") + os.sep
import json, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
D = Path(DATA)
OUT = Path(OUT); OUT.mkdir(exist_ok=True)

ev = pd.read_csv(D / "synthetic_message_events.csv")
arr = pd.read_csv(D / "synthetic_maintenance_event_arrivals.csv")
par = pd.read_csv(D / "scenario_parameters.csv").set_index("scenario")
Z = 1.959963984540054

def wilson(k, n, z=Z):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h

def newcombe(k1, n1, k2, n2):
    """Newcombe hybrid-score CI for p1 - p2."""
    l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2)
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, lo, hi

def holm(pvals):
    p = np.asarray(pvals); m = len(p)
    order = np.argsort(p); adj = np.empty(m); run = 0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]; run = max(run, val); adj[idx] = min(1, run)
    return adj

SC = list(par.index); CF = ["C0_baseline", "C1_retry", "C2_reliable"]
CFG = {"C0_baseline": dict(K=1, B=0, T=30, dedup=0, pq=0),
       "C1_retry": dict(K=3, B=15, T=30, dedup=0, pq=0),
       "C2_reliable": dict(K=4, B=12, T=35, dedup=1, pq=1)}

# ---------------------------------------------------------------- 1. descriptive
rows = []
for s in SC:
    for c in CF:
        g = ev[(ev.scenario == s) & (ev.configuration == c)]
        n = len(g)
        kd, ka = int(g.delivered.sum()), int(g.application_confirmed.sum())
        dl, dh = wilson(kd, n); al, ah = wilson(ka, n)
        d = g.end_to_end_delay_s
        rows.append(dict(scenario=s, config=c, n=n, DR=100 * kd / n, DR_lo=100 * dl, DR_hi=100 * dh,
                         ACR=100 * ka / n, ACR_lo=100 * al, ACR_hi=100 * ah,
                         mean_delay=d.mean(), sd_delay=d.std(), median_delay=d.median(), p95=d.quantile(.95),
                         attempts=g.attempts.mean(), dups=int(g.duplicate_count.sum()),
                         dup_msgs=int((g.duplicate_count > 0).sum()), queue=g.queue_delay_s.mean(),
                         ack_gap=100 * (kd - ka) / n))
R = pd.DataFrame(rows); R.to_csv(OUT / "table_results.csv", index=False)

pool = []
for c in CF:
    g = ev[ev.configuration == c]; n = len(g)
    kd, ka = int(g.delivered.sum()), int(g.application_confirmed.sum())
    dl, dh = wilson(kd, n); al, ah = wilson(ka, n)
    pool.append(dict(config=c, n=n, DR=100 * kd / n, DR_lo=100 * dl, DR_hi=100 * dh, ACR=100 * ka / n,
                     ACR_lo=100 * al, ACR_hi=100 * ah, mean_delay=g.end_to_end_delay_s.mean(),
                     p95=g.end_to_end_delay_s.quantile(.95), attempts=g.attempts.mean(),
                     dups=int(g.duplicate_count.sum())))
P = pd.DataFrame(pool); P.to_csv(OUT / "table_pooled.csv", index=False)

# ---------------------------------------------------------------- 2. pairwise tests
pairs = [("C0_baseline", "C1_retry"), ("C1_retry", "C2_reliable"), ("C0_baseline", "C2_reliable")]
pw = []
for s in SC:
    for a, b in pairs:   # difference = b - a
        ga = ev[(ev.scenario == s) & (ev.configuration == a)]
        gb = ev[(ev.scenario == s) & (ev.configuration == b)]
        ka, kb = int(ga.application_confirmed.sum()), int(gb.application_confirmed.sum())
        d, lo, hi = newcombe(kb, len(gb), ka, len(ga))
        pf = stats.fisher_exact([[kb, len(gb) - kb], [ka, len(ga) - ka]])[1]
        kda, kdb = int(ga.delivered.sum()), int(gb.delivered.sum())
        dd, dlo, dhi = newcombe(kdb, len(gb), kda, len(ga))
        pfd = stats.fisher_exact([[kdb, len(gb) - kdb], [kda, len(ga) - kda]])[1]
        u = stats.mannwhitneyu(gb.end_to_end_delay_s, ga.end_to_end_delay_s, alternative="two-sided")
        rbc = 2 * u.statistic / (len(ga) * len(gb)) - 1   # rank-biserial (b vs a)
        pw.append(dict(scenario=s, a=a, b=b, dACR=100 * d, dACR_lo=100 * lo, dACR_hi=100 * hi, p_acr=pf,
                       dDR=100 * dd, dDR_lo=100 * dlo, dDR_hi=100 * dhi, p_dr=pfd,
                       d_median=gb.end_to_end_delay_s.median() - ga.end_to_end_delay_s.median(),
                       d_mean=gb.end_to_end_delay_s.mean() - ga.end_to_end_delay_s.mean(),
                       p_delay=u.pvalue, rbc=rbc))
PW = pd.DataFrame(pw)
for col in ["p_acr", "p_dr", "p_delay"]:
    PW[col + "_holm"] = holm(PW[col].values)
PW.to_csv(OUT / "table_pairwise.csv", index=False)

# Kruskal-Wallis across 3 configs per scenario (delay)
kw = {}
for s in SC:
    gs = [ev[(ev.scenario == s) & (ev.configuration == c)].end_to_end_delay_s for c in CF]
    kw[s] = stats.kruskal(*gs).pvalue
# paired site-balance (negative control): chi-square of site vs application_confirmed per scenario/config pooled
ctab = pd.crosstab(ev.synthetic_site_id, ev.application_confirmed)
site_chi = stats.chi2_contingency(ctab)
site_p = site_chi[1]
# site share
site_share = ev.drop_duplicates("message_id").synthetic_site_id.value_counts(normalize=True).sort_index().to_dict()
# priority effect on queue delay (S6, C0)
pr = ev[(ev.scenario == "S6_high_load")].groupby("priority_level").queue_delay_s.mean().to_dict()

# ---------------------------------------------------------------- 3. analytic verification
def analytic(s, c):
    g = ev[(ev.scenario == s) & (ev.configuration == c)]
    A = float(g.network_availability_assumption.iloc[0]); q = float(g.per_attempt_success_probability_assumption.iloc[0])
    cf = CFG[c]; K = cf["K"]; p = A * q
    pdel = 1 - (1 - p) ** K
    mu_ack = 28.0 if s == "S4_delayed_ack" else 5.0
    pack = 1 - math.exp(-cf["T"] / mu_ack)
    pconf = pdel * pack
    en = (1 - (1 - p) ** K) / p
    lam = par.loc[s, "load_per_min"]; mu_d = par.loc[s, "mean_delay_s"]
    EQ = 1.8 * (lam / 7.0) * 2.2 * (1 - .12 * .35)
    ER = (0.025 * 112.5 * (0.35 if cf["pq"] else 1)) if s == "S7_gateway_restart" else 0
    ED = EQ + ER + mu_d * en + cf["B"] * (en - 1) + (1 - pdel) * cf["T"] * (K - 1)
    return dict(scenario=s, config=c, p_attempt=p, pdel=pdel, pconf=pconf, E_n=en, E_D=ED)
AN = pd.DataFrame([analytic(s, c) for s in SC for c in CF])
M = R.merge(AN, on=["scenario", "config"])
M["z_del"] = [(r.DR / 100 - r.pdel) / math.sqrt(max(r.pdel * (1 - r.pdel), 1e-6) / r.n) for r in M.itertuples()]
M["z_conf"] = [(r.ACR / 100 - r.pconf) / math.sqrt(max(r.pconf * (1 - r.pconf), 1e-6) / r.n) for r in M.itertuples()]
M["z_delay"] = [(r.mean_delay - r.E_D) / (r.sd_delay / math.sqrt(r.n)) for r in M.itertuples()]
M["in_ci_conf"] = [(r.ACR_lo <= 100 * r.pconf <= r.ACR_hi) for r in M.itertuples()]
M["in_ci_del"] = [(r.DR_lo <= 100 * r.pdel <= r.DR_hi) for r in M.itertuples()]
M["absdiff_conf"] = (M.ACR - 100 * M.pconf).abs()
M["absdiff_att"] = (M.attempts - M.E_n).abs()
M["rel_delay_err"] = 100 * (M.mean_delay - M.E_D) / M.E_D
M.to_csv(OUT / "table_verification.csv", index=False)

# ---------------------------------------------------------------- 4. arrival-process checks
arrs = []
for s in SC:
    g = arr[arr.scenario == s].sort_values("arrival_time_s")
    ia = np.diff(g.arrival_time_s.values)
    lam = par.loc[s, "load_per_min"]
    ks = stats.kstest(ia, "expon", args=(0, 60 / lam))
    pc = g.priority_level.value_counts().reindex([1, 2, 3, 4]).values
    ch = stats.chisquare(pc, f_exp=np.array([.12, .28, .42, .18]) * pc.sum())
    arrs.append(dict(scenario=s, n=len(g), expected=lam * 480, obs_rate=len(g) / 480, ks_p=ks.pvalue, prio_p=ch.pvalue,
                     p1=pc[0] / pc.sum()))
AR = pd.DataFrame(arrs); AR.to_csv(OUT / "table_arrivals.csv", index=False)

# ---------------------------------------------------------------- 5. faithful re-implementation for sensitivity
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

# faithfulness check: reproduce S2/C1 (s_idx=1, c_idx=1) exactly? original draws site via choice(len,p) etc. same order
chk = {}
for si, s in enumerate(SC):
    for ci, c in enumerate(CF):
        sc = dict(A=par.loc[s, "network_availability"], q=par.loc[s, "base_success"], delay=par.loc[s, "mean_delay_s"],
                  load=par.loc[s, "load_per_min"], outage=par.loc[s, "outage_mean_s"])
        r = simulate(sc, CFG[c], 1000, 20261121 + si * 100 + ci, name=s)
        ref = R[(R.scenario == s) & (R.config == c)].iloc[0]
        chk[f"{s}|{c}"] = (r["ACR"] - ref.ACR, r["mean"] - ref.mean_delay, r["dup"] - ref.dups)
faith_ok = all(abs(v[0]) < 1e-9 and abs(v[1]) < 1e-3 and v[2] == 0 for v in chk.values())
print("re-implementation reproduces all 21 summaries exactly:", faith_ok)
if not faith_ok:
    print({k: v for k, v in chk.items() if abs(v[0]) > 1e-9 or abs(v[1]) > 1e-6 or v[2] != 0})

# ---------------------------------------------------------------- 6. sensitivity sweeps
N = 8000
SX = dict(A=.82, q=.965, delay=11., load=4, outage=90.)     # generic, no scenario-specific bonuses (name="SX")
sens = {}
# (a) availability sweep
avs = [.55, .65, .75, .85, .95, 1.0]
sens["avail"] = {c: [] for c in CF}
for c in CF:
    for k, a in enumerate(avs):
        sc = dict(SX); sc["A"] = a
        r = simulate(sc, CFG[c], N, 777 + k, name="SX"); sens["avail"][c].append(r["ACR"])
sens["avail_x"] = avs
# (b) ack timeout sweep, S4-like (mu_ack = 28)
Ts = [10, 20, 30, 45, 60, 90, 120]
sens["tack"] = {c: [] for c in CF}
for c in CF:
    for k, t in enumerate(Ts):
        cfg = dict(CFG[c]); cfg["T"] = t
        sc = dict(A=.97, q=.94, delay=18., load=4, outage=10.)
        r = simulate(sc, cfg, N, 888 + k, name="S4_delayed_ack"); sens["tack"][c].append(r["ACR"])
sens["tack_x"] = Ts
# (c) K sweep (C2-like mechanisms on, generic S3 channel)
Ks = [1, 2, 3, 4, 5, 6]
sens["K"] = dict(DR=[], mean=[], p95=[], ACR=[])
for k, K in enumerate(Ks):
    cfg = dict(K=K, B=12, T=35, dedup=1, pq=1)
    sc = dict(A=.94, q=.78, delay=13., load=4, outage=20.)
    r = simulate(sc, cfg, N, 999 + k, name="SX")
    for key, kk in (("DR", "DR"), ("mean", "mean"), ("p95", "p95"), ("ACR", "ACR")): sens["K"][key].append(r[kk])
sens["K_x"] = Ks
# (d) persistent-queue recovery gain in S2
gains = [0, .01, .02, .03, .04, .055, .07]
sens["gain"] = dict(C1=[], C2=[])
sc = dict(A=.82, q=.965, delay=11., load=4, outage=90.)
for k, g in enumerate(gains):
    sens["gain"]["C2"].append(simulate(sc, CFG["C2_reliable"], N, 1111 + k, name="S2_intermittent", gain_pq_s2=g)["ACR"])
    sens["gain"]["C1"].append(simulate(sc, CFG["C1_retry"], N, 1111 + k, name="S2_intermittent")["ACR"])
sens["gain_x"] = gains
# (e) closed-form lines for plotting
json.dump(sens, open(OUT / "sensitivity.json", "w"), indent=1)

# ---------------------------------------------------------------- 7. summary json for the text
summary = dict(
    kw={k: float(v) for k, v in kw.items()}, site_p=float(site_p), site_share=site_share, prio_s6=pr,
    faith_ok=bool(faith_ok),
    ver=dict(n=len(M), in_ci_conf=int(M.in_ci_conf.sum()), in_ci_del=int(M.in_ci_del.sum()),
             max_absdiff_conf=float(M.absdiff_conf.max()), mean_absdiff_conf=float(M.absdiff_conf.mean()),
             max_abs_z_conf=float(M.z_conf.abs().max()), max_abs_z_del=float(M.z_del.abs().max()),
             max_att_diff=float(M.absdiff_att.max()), max_rel_delay_err=float(M.rel_delay_err.abs().max()),
             mean_rel_delay_err=float(M.rel_delay_err.abs().mean()), max_abs_z_delay=float(M.z_delay.abs().max()),
             in_2se_delay=int((M.z_delay.abs() <= 1.96).sum())),
)
json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=float)
print(json.dumps(summary, indent=1, default=float))
print(P.round(2).to_string())
print(R.round(2).to_string())
