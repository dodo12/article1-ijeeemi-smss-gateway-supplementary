import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "synthetic_data_package", "data") + os.sep
OUT = os.path.join(ROOT, "results") + os.sep
import numpy as np, pandas as pd, math
from gateway_des import run, PRIO_P
O=OUT
rows=[]
def sdse(v): return np.std(v,ddof=1)/math.sqrt(len(v))
# M/M/1 FIFO and Cobham priority, 5 seeds x 60k messages
s=1.5
for lam_min in (24.,30.,36.):
    lam=lam_min/60; mu=1/s; rho=lam/mu
    sc=dict(A=1.,q=1.,channel="iid",mu_transit=.01,mu_ack=.01,p_ackloss=0,lam_min=lam_min,s_m=s,qcap=10**9)
    w=[np.mean([m["wait"] for m in run(sc,dict(K=1,pq=0,dedup=0,prio=0,T=1e6),60000,10+k,ret=True)[1]]) for k in range(5)]
    rows.append(dict(check=f"M/M/1 mean wait, rho={rho:.2f}", sim=np.mean(w), se=sdse(w), theory=rho/(mu-lam), unit="s"))
lam_min=30.; lam=.5; mu=1/s; rho=lam/mu; sig=np.cumsum(PRIO_P)*rho; W0=lam/mu**2
sc=dict(A=1.,q=1.,channel="iid",mu_transit=.01,mu_ack=.01,p_ackloss=0,lam_min=lam_min,s_m=s,qcap=10**9)
res={p:[] for p in (1,2,3,4)}
for k in range(5):
    M=run(sc,dict(K=1,pq=0,dedup=0,prio=1,T=1e6),60000,100+k,ret=True)[1]
    for p in res: res[p].append(np.mean([m["wait"] for m in M if m["p"]==p]))
for p in (1,2,3,4):
    th=W0/((1-(sig[p-2] if p>1 else 0))*(1-sig[p-1]))
    rows.append(dict(check=f"Priority class {p} wait (Cobham), rho=0.75", sim=np.mean(res[p]), se=sdse(res[p]), theory=th, unit="s"))
# retry chain: delivery and attempts
for A,q,K in [(.82,.965,3),(.82,.965,4),(.94,.78,3),(.94,.78,4)]:
    sc=dict(A=A,q=q,channel="iid",s_m=.001,mu_transit=.01,mu_ack=.01,p_ackloss=0,lam_min=1,qcap=10**9)
    o=[run(sc,dict(K=K,B=.5,T=30.,pq=0,dedup=0),20000,300+k) for k in range(5)]
    p=A*q
    rows.append(dict(check=f"Delivery rate, A={A}, q={q}, K={K}", sim=np.mean([x["shown"] for x in o]), se=sdse([x["shown"] for x in o]), theory=100*(1-(1-p)**K), unit="%"))
    rows.append(dict(check=f"Mean attempts, A={A}, q={q}, K={K}", sim=np.mean([x["att"] for x in o]), se=sdse([x["att"] for x in o]), theory=(1-(1-p)**K)/p, unit=""))
# identifier collisions: P = 1-(1-2^-b)^n_w, n_w = lam*ttl
for b in (8,12,16):
    sc=dict(A=.98,q=.96,mu_transit=7.5,lam_min=4,D_off=10,id_bits=b,channel="iid")
    o=[run(sc,dict(CFG:=dict(K=4,B=12.,T=35.,pq=0,dedup=1)),20000,500+k) for k in range(5)]
    nw=4/60*900
    rows.append(dict(check=f"False suppression, {b}-bit identifiers", sim=np.mean([x["false_supp"] for x in o]), se=sdse([x["false_supp"] for x in o]), theory=100*(1-(1-2.0**-b)**nw), unit="%"))
V=pd.DataFrame(rows); V["z"]=(V.sim-V.theory)/V.se; V.to_csv(O+"B_verification.csv",index=False)
print(V.round(3).to_string())
