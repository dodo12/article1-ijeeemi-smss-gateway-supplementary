"""Discrete-event emulation (Model B) of the SMS maintenance-notification gateway.

All inputs are illustrative assumptions; every output is a simulation result, not a measurement.
Message life cycle: QUEUED -> SUBMIT (modem service) -> [rejected: BACKOFF | accepted: WAITACK]
WAITACK -> CONFIRMED (ACK received, even late) | timeout -> BACKOFF (retransmit) | ESCALATED (K reached).
"""
import heapq, math, bisect
import numpy as np

PRIO_P = [.12, .28, .42, .18]
DEADLINE_DELIV = {1: 120., 2: 300., 3: 900., 4: 3600.}     # hypothetical operational thresholds (s)
DEADLINE_CONF = {1: 300., 2: 600., 3: 1800., 4: 7200.}

BASE = dict(A=.98, q=.96, mu_transit=5., mu_ack=5., p_ackloss=0.02, lam_min=4., D_off=10., s_m=1.5, qcap=100,
            channel="markov", restart_per_h=0., rec_lo=45., rec_hi=180., p_inflight_sent=.5, p_corrupt=.05, p_qcorrupt=.01,
            id_bits=32, ttl=900., rx_restart_per_h=0., H=3600.)
CFG = {"C0": dict(K=1, B=0., T=30., pq=0, dedup=0, backoff="fixed", tmode="fixed", prio=0, saf=0),
       "C1": dict(K=3, B=15., T=30., pq=0, dedup=0, backoff="fixed", tmode="fixed", prio=0, saf=0),
       "C2": dict(K=4, B=12., T=35., pq=1, dedup=1, backoff="fixed", tmode="fixed", prio=0, saf=0)}

def run(sc, cfg, N, seed, ret=False):
    P = {**BASE, **sc}; G = {**CFG["C2"], **cfg}
    rng = np.random.default_rng(seed)
    lam = P["lam_min"] / 60.
    # ---------------- arrivals
    t_arr = np.cumsum(rng.exponential(1 / lam, N))
    prios = rng.choice([1, 2, 3, 4], size=N, p=PRIO_P)
    horizon = t_arr[-1] + P["H"] + 600.
    # ---------------- channel (alternating ON/OFF intervals)
    A, D = P["A"], P["D_off"]
    bounds, states = [], []
    if P["channel"] == "markov" and A < 1:
        on_mean = A * D / (1 - A)
        t, on = 0., rng.random() < A
        while t < horizon * 1.5:
            states.append(on); dur = rng.exponential(on_mean if on else D); t += dur; bounds.append(t); on = not on
    def chan_on():
        if P["channel"] == "iid": return rng.random() < A
        if A >= 1: return True
        return states[bisect.bisect_right(bounds, now[0])] if now[0] < bounds[-1] else True
    now = [0.]
    # ---------------- messages
    M = [dict(i=i, p=int(prios[i]), t0=float(t_arr[i]), att=0, st="NEW", gen=0, shown=0, first_shown=None, conf=None, supp=0,
              false_supp=False, lost="", esc=None, last_sub=None, ids=int(rng.integers(0, 2 ** P["id_bits"])),
              copies=0, inq=None, wait=0.) for i in range(N)]
    ev, seq = [], [0]
    def push(t, typ, *a):
        seq[0] += 1; heapq.heappush(ev, (t, seq[0], typ, a))
    for m in M: push(m["t0"], "ARR", m["i"])
    if P["restart_per_h"] > 0:
        t = 0.
        while True:
            t += rng.exponential(3600. / P["restart_per_h"])
            if t > horizon: break
            push(t, "RST")
    if P["rx_restart_per_h"] > 0:
        t = 0.
        while True:
            t += rng.exponential(3600. / P["rx_restart_per_h"])
            if t > horizon: break
            push(t, "RXR")
    queue, qs = [], [0]
    up, busy, cur, epoch = True, False, None, 0
    held, poll_pending = [], False
    seen = {}                                     # receiver dedup table: id -> last time
    srtt = [None, None, G["T"]]                   # SRTT, RTTVAR, current RTO (adaptive mode)
    busy_time, nsub, nover, nrestart = 0., 0, 0, 0
    def Kp(m):
        if not G["prio"]: return G["K"]
        return max(1, G["K"] + {1: 1, 2: 0, 3: 0, 4: -1}[m["p"]])
    def Tcur():
        return srtt[2] if G["tmode"] == "adaptive" else G["T"]
    def backoff(m):
        b = G["B"] * (0.5 if (G["prio"] and m["p"] == 1) else 1.)
        if G["backoff"] == "exp": b = min(b * 2 ** (m["att"] - 1), 300.)
        return b
    def enqueue(m, t):
        key = (m["p"] if G["prio"] or True else 0, t) if G.get("prio") else (0, t)
        qs[0] += 1; heapq.heappush(queue, (key, qs[0], m["i"])); m["st"] = "QUEUED"; m["inq"] = t
    def start(t):
        nonlocal busy, cur, poll_pending
        if busy or not up: return
        while queue:
            key, _, i = queue[0]; m = M[i]
            if m["st"] != "QUEUED": heapq.heappop(queue); continue
            now[0] = t
            if G["saf"] and not chan_on():
                if not poll_pending: poll_pending = True; push(t + 10., "POLL")
                return
            heapq.heappop(queue)
            on = chan_on()
            acc = on and (rng.random() < P["q"])
            m["att"] += 1; m["st"] = "SUBMIT"; m["wait"] += t - m["inq"]; busy, cur = True, (m, acc)
            s = rng.exponential(P["s_m"]); busy_time_add(s)
            push(t + s, "SEND_END", m["i"], epoch, acc)
            return
    def busy_time_add(s):
        nonlocal busy_time, nsub
        busy_time += s; nsub += 1
    def deliver_schedule(m, t):
        x = rng.exponential(P["mu_transit"]); push(t + x, "DELIV", m["i"])
        if rng.random() >= P["p_ackloss"]: push(t + x + rng.exponential(P["mu_ack"]), "ACK", m["i"])
    def fail_or_retry(m, t):
        if m["att"] < Kp(m):
            m["st"] = "BACKOFF"; m["gen"] += 1; push(t + backoff(m), "RETRY", m["i"], m["gen"], epoch)
        else:
            m["st"] = "ESC"; m["esc"] = t
    while ev:
        t, _, typ, a = heapq.heappop(ev)
        now[0] = t
        if typ == "ARR":
            m = M[a[0]]
            if not up: held.append(m["i"]); continue
            if len(queue) >= P["qcap"]: m["st"] = "LOST"; m["lost"] = "overflow"; nover += 1; continue
            enqueue(m, t); start(t)
        elif typ == "SEND_END":
            i, ep, acc = a; m = M[i]
            if ep != epoch: continue
            busy, cur = False, None
            if acc:
                deliver_schedule(m, t); m["last_sub"] = t; m["st"] = "WAITACK"; m["gen"] += 1
                push(t + Tcur(), "TMO", i, m["gen"], epoch)
            else:
                fail_or_retry(m, t)
            start(t)
        elif typ == "DELIV":
            m = M[a[0]]; m["copies"] += 1
            key = m["ids"]
            if G["dedup"]:
                tprev = seen.get(key)
                if tprev is not None and t - tprev <= P["ttl"]:
                    m["supp"] += 1
                    if m["shown"] == 0 and m["copies"] == 1: m["false_supp"] = True   # first copy suppressed: ID collision with another message
                else:
                    m["shown"] += 1
                    if m["first_shown"] is None: m["first_shown"] = t
                seen[key] = t
            else:
                m["shown"] += 1
                if m["first_shown"] is None: m["first_shown"] = t
        elif typ == "ACK":
            m = M[a[0]]
            if not up or m["st"] in ("DONE", "LOST") or m["conf"] is not None: continue
            if m["st"] in ("WAITACK", "BACKOFF", "ESC", "QUEUED", "RECOV"):
                m["conf"] = t; m["st"] = "DONE"; m["gen"] += 1
                if G["tmode"] == "adaptive" and m["att"] == 1 and m["last_sub"] is not None:
                    r = t - m["last_sub"]
                    if srtt[0] is None: srtt[0], srtt[1] = r, r / 2
                    else:
                        srtt[1] = .75 * srtt[1] + .25 * abs(srtt[0] - r); srtt[0] = .875 * srtt[0] + .125 * r
                    srtt[2] = min(300., max(10., srtt[0] + 4 * srtt[1]))
        elif typ == "TMO":
            i, gen, ep = a; m = M[i]
            if ep != epoch or gen != m["gen"] or m["st"] != "WAITACK": continue
            if G["tmode"] == "adaptive": srtt[2] = min(300., srtt[2] * 2)
            fail_or_retry(m, t)
        elif typ == "RETRY":
            i, gen, ep = a; m = M[i]
            if ep != epoch or gen != m["gen"] or m["st"] != "BACKOFF": continue
            enqueue(m, t); start(t)
        elif typ == "POLL":
            poll_pending = False; start(t)
        elif typ == "RXR":
            seen.clear()
        elif typ == "RST":
            if not up: continue
            nrestart += 1; up = False; epoch += 1
            if busy and cur is not None:
                m, acc = cur; busy, cur = False, None
                if acc and rng.random() < P["p_inflight_sent"]:
                    deliver_schedule(m, t); m["last_sub"] = t
                m["st"] = "UNKNOWN"
            outstanding = [m for m in M if m["st"] in ("QUEUED", "BACKOFF", "WAITACK", "ESC", "UNKNOWN") ]
            queue.clear()
            if G["pq"] and rng.random() >= P["p_qcorrupt"]:
                for m in outstanding:
                    if m["st"] == "UNKNOWN" and rng.random() < P["p_corrupt"]:
                        m["st"] = "LOST"; m["lost"] = "corrupt"
                    elif m["st"] != "ESC": m["st"] = "RECOV"
            else:
                for m in outstanding: m["st"] = "LOST"; m["lost"] = "restart"
            push(t + rng.uniform(P["rec_lo"], P["rec_hi"]), "REC")
        elif typ == "REC":
            up = True
            for m in M:
                if m["st"] == "RECOV":
                    if m["att"] < Kp(m) or m["att"] == 0: enqueue(m, t)
                    else: m["st"] = "ESC"; m["esc"] = t
            for i in held:
                if len(queue) >= P["qcap"]: M[i]["st"] = "LOST"; M[i]["lost"] = "overflow"; nover += 1
                else: enqueue(M[i], t)
            held = []; start(t)
    # ---------------- summary
    Hh = P["H"]
    shown = np.array([m["first_shown"] is not None for m in M])
    ls = np.array([(m["first_shown"] - m["t0"]) if m["first_shown"] is not None else np.nan for m in M])
    conf = np.array([(m["conf"] is not None and m["conf"] - m["t0"] <= Hh) for m in M])
    lc = np.array([(m["conf"] - m["t0"]) if m["conf"] is not None else np.nan for m in M])
    dup_vis = sum(max(0, m["shown"] - 1) for m in M)
    esc = np.array([(m["st"] == "ESC" and m["conf"] is None) or (m["st"] == "LOST") for m in M])
    dm_d = np.array([(not shown[k]) or ls[k] > DEADLINE_DELIV[M[k]["p"]] for k in range(N)])
    dm_c = np.array([(not conf[k]) or lc[k] > DEADLINE_CONF[M[k]["p"]] for k in range(N)])
    pr = np.array([m["p"] for m in M])
    out = dict(shown=shown.mean() * 100, conf=conf.mean() * 100,
               lat_mean=np.nanmean(ls) if shown.any() else np.nan, lat_p50=np.nanmedian(ls) if shown.any() else np.nan,
               lat_p95=np.nanpercentile(ls, 95) if shown.any() else np.nan,
               conf_p95=np.nanpercentile(lc, 95) if conf.any() else np.nan,
               att=np.mean([m["att"] for m in M]), dup=dup_vis / N * 1000,
               silent=np.mean([m["false_supp"] and m["conf"] is not None for m in M]) * 100,
               false_supp=np.mean([m["false_supp"] for m in M]) * 100,
               lost_restart=np.mean([m["lost"] in ("restart", "corrupt") for m in M]) * 100,
               overflow=np.mean([m["lost"] == "overflow" for m in M]) * 100,
               escal=esc.mean() * 100, unresolved=np.mean([m["conf"] is None for m in M]) * 100,
               dmiss_d=dm_d.mean() * 100, dmiss_c=dm_c.mean() * 100,
               wait=np.mean([m["wait"] / max(1, m["att"]) for m in M]),
               util=busy_time / max(float(t_arr[-1]), 1.), restarts=nrestart)
    for p in (1, 2, 3, 4):
        s = pr == p
        out[f"dmiss_d_p{p}"] = dm_d[s].mean() * 100 if s.any() else np.nan
        out[f"dmiss_c_p{p}"] = dm_c[s].mean() * 100 if s.any() else np.nan
    return (out, M) if ret else out

SCEN = {  # Model B counterparts of S1-S7 (A, q, transit/ack means, load, mean outage) plus structural extras
    "S1": dict(A=.995, q=.985, mu_transit=5.5, lam_min=4, D_off=10),
    "S2": dict(A=.82, q=.965, mu_transit=9.5, lam_min=4, D_off=90),
    "S3": dict(A=.94, q=.78, mu_transit=11.5, lam_min=4, D_off=20),
    "S4": dict(A=.97, q=.94, mu_transit=16.5, lam_min=4, D_off=10, mu_ack=28.),
    "S5": dict(A=.98, q=.96, mu_transit=7.5, lam_min=4, D_off=10, p_ackloss=.10),
    "S6": dict(A=.96, q=.93, mu_transit=8.5, lam_min=35, D_off=10),
    "S7": dict(A=.95, q=.94, mu_transit=10.5, lam_min=6, D_off=30, restart_per_h=2.),
}
