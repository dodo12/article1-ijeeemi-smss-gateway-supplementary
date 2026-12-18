import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "synthetic_data_package", "data") + os.sep
OUT = os.path.join(ROOT, "results") + os.sep
import json, math
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 300})
O = OUT
C0, C1, C2 = "#6E6E6E", "#D55E00", "#2F5496"

# ------------------------------------------------------------ Fig: state-transition diagram
def box(ax, x, y, w, h, t, fc="#DEEAF6", ec="#2F5496", ls="-", fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=.8, ls=ls))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.15)
def arr(ax, p, q, txt=None, tp=(0, 0), col="#333", rad=0., ls="-", fs=5.8, ha="center", at=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=.8, color=col, ls=ls, connectionstyle=f"arc3,rad={rad}"))
    if txt:
        x, y = at if at else ((p[0] + q[0]) / 2 + tp[0], (p[1] + q[1]) / 2 + tp[1])
        ax.text(x, y, txt, fontsize=fs, color=col, ha=ha, va="center", linespacing=1.05, bbox=dict(fc="white", ec="none", pad=.4))
fig, ax = plt.subplots(figsize=(7.2, 4.4)); ax.set_xlim(0, 14.4); ax.set_ylim(0, 8.6); ax.axis("off")
W, H = 2.3, 1.15
X = [.1, 3.9, 7.7, 11.7]; Y = [6.7, 4.0, 1.3]
box(ax, X[0], Y[0], W, H, "QUEUED\n(durable record\nif persistent)", fs=6.0)
box(ax, X[1], Y[0], W, H, "SUBMITTING\n(modem service,\nAT+CMGS)", fs=6.0)
box(ax, X[2], Y[0], W, H, "SENT\n(modem success,\nSMSC accepted)", fs=6.0)
box(ax, X[3], Y[0], 2.5, H, "DELIVERED\n(copy at handset;\ndedup at receiver)", fc="#E2F0D9", ec="#538135", fs=6.0)
box(ax, X[0], Y[1], W, H, "RECOVERY\n(after gateway\nrestart)", fc="#EDE7F6", ec="#5E35B1", fs=6.0)
box(ax, X[1], Y[1], W, H, "BACKOFF\n(delay B, then\nre-enqueue)", fc="#FFF2CC", ec="#BF9000", fs=6.0)
box(ax, X[2], Y[1], W, H, "WAIT-ACK\n(timer T running)", fc="#FFF2CC", ec="#BF9000", fs=6.0)
box(ax, X[3], Y[1], 2.5, H, "CONFIRMED\n(application ACK\nreceived)", fc="#E2F0D9", ec="#538135", fs=6.0)
box(ax, X[2], Y[2], W, H, "ESCALATED\n(n = K, no ACK;\nfallback channel)", fc="#FBE5D6", ec="#C55A11", fs=6.0)
box(ax, X[3], Y[2], 2.5, H, "Technician response\n(not modelled)", fc="#F2F2F2", ec="#8C8C8C", ls="--", fs=6.0)
yc = Y[0] + H / 2
arr(ax, (X[0] + W, yc), (X[1], yc), "dequeue", (0, .0))
arr(ax, (X[1] + W, yc), (X[2], yc), "modem\naccepts", (0, .0))
arr(ax, (X[2] + W, yc), (X[3], yc), "network\ntransit", (0, .0))
arr(ax, (X[2] + 1.15, Y[0]), (X[2] + 1.15, Y[1] + H), "start\ntimer T", (.0, 0))
arr(ax, (X[3] + 1.25, Y[0]), (X[3] + 1.25, Y[1] + H), "ACK (delayed\nor lost)", (0, 0), col="#538135")
arr(ax, (X[2] + W, Y[1] + .6), (X[3], Y[1] + .6), "ACK, even\nif after T", (0, .0), col="#538135")
arr(ax, (X[2], Y[1] + .6), (X[1] + W, Y[1] + .6), "T expires,\nn < K", (0, .0), col="#BF9000")
arr(ax, (X[1] + .6, Y[0]), (X[1] + .6, Y[1] + H), "rejected,\nn < K", (0, 0), col="#BF9000")
arr(ax, (X[1] + 1.4, Y[1] + H), (X[0] + 1.9, Y[0]), "retransmit", (0, 0), col="#BF9000", rad=-.12, at=(3.3, 5.85))
arr(ax, (X[1] + W - .1, Y[0]), (X[2] + .35, Y[2] + H), "rejected,\nn = K", col="#C55A11", at=(6.55, 5.9))
arr(ax, (X[2] + 1.15, Y[1]), (X[2] + 1.15, Y[2] + H), "T expires,\nn = K", (0, 0), col="#C55A11")
arr(ax, (X[2] + W, Y[2] + .8), (X[3] + .6, Y[1]), "late ACK\naccepted", col="#538135", ls=":", rad=-.12, at=(11.0, 2.85))
arr(ax, (X[3] + 1.25, Y[1]), (X[3] + 1.25, Y[2] + H), "outside\nthe model", (0, 0), col="#8C8C8C", ls="--")
arr(ax, (X[0] + .6, Y[1] + H), (X[0] + .6, Y[0]), "reload\nrecord", (0, 0), col="#5E35B1")
arr(ax, (X[1], Y[1] + .3), (X[0] + W, Y[1] + .3), "restart", (0, -.3), col="#5E35B1", ls="--")
ax.text(.1, 8.35, "Gateway restart: persistent queue \u2192 RECOVERY and retransmission if n < K; volatile queue \u2192 unconfirmed messages are lost", fontsize=6.2, color="#5E35B1", va="center")
fig.savefig(O + "fig_states.png", bbox_inches="tight", pad_inches=.03); plt.close(fig)

# ------------------------------------------------------------ Fig: Model A multi-seed + convergence
RP = pd.read_csv(O + "modelA_replicates.csv"); CV = pd.read_csv(O + "modelA_convergence.csv"); R1 = pd.read_csv(O + "table_results.csv")
SC = ["S1_nominal", "S2_intermittent", "S3_transmission_failure", "S4_delayed_ack", "S5_duplicate_delivery", "S6_high_load", "S7_gateway_restart"]
SL = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.5, 1]))
ax = axs[0]
for k, (c, col) in enumerate(zip(["C0_baseline", "C1_retry", "C2_reliable"], [C0, C1, C2])):
    data = [RP[(RP.scenario == s) & (RP.config == c)].ACR.values for s in SC]
    pos = np.arange(7) + (k - 1) * .27
    bp = ax.boxplot(data, positions=pos, widths=.22, patch_artist=True, showfliers=False, medianprops=dict(color="k", lw=.8),
                    boxprops=dict(lw=.5), whiskerprops=dict(lw=.5), capprops=dict(lw=.5))
    for b in bp["boxes"]: b.set_facecolor(col); b.set_alpha(.75)
    ax.plot(pos, [R1[(R1.scenario == s) & (R1.config == c)].ACR.iloc[0] for s in SC], "kD", ms=2.6, mfc="white", mew=.6)
ax.set_xticks(range(7)); ax.set_xticklabels(SL); ax.set_ylabel("Confirmation rate (%)"); ax.set_title("(a) 30 independent seeds (diamond: original seed)", fontsize=7.5, loc="left", fontweight="bold")
ax.plot([], [], "s", color=C0, label="C0"); ax.plot([], [], "s", color=C1, label="C1"); ax.plot([], [], "s", color=C2, label="C2"); ax.legend(ncol=3, fontsize=6.5, loc="lower left", handletextpad=.2, columnspacing=.8)
ax.grid(axis="y", lw=.3, color="#DDD")
ax = axs[1]
for (s, c), col, mk in zip([("S2_intermittent", "C1_retry"), ("S4_delayed_ack", "C1_retry"), ("S3_transmission_failure", "C0_baseline")], [C2, C1, C0], "os^"):
    d = CV[(CV.scenario == s) & (CV.config == c)]
    ax.loglog(d.n, d.sd, mk + "-", color=col, ms=3.5, lw=.9, label=f"{s[:2]} {c[:2]} simulated")
    ax.loglog(d.n, d.binom_sd, "--", color=col, lw=.6)
ax.set_xlabel("Messages per replicate N"); ax.set_ylabel("SD of confirmation rate (pp)"); ax.set_title("(b) Convergence (dashed: binomial)", fontsize=7.5, loc="left", fontweight="bold")
ax.legend(fontsize=6.2); ax.grid(lw=.3, color="#DDD", which="both")
fig.tight_layout(w_pad=1.2); fig.savefig(O + "fig_seeds.png", bbox_inches="tight", pad_inches=.03); plt.close(fig)

# ------------------------------------------------------------ Fig: Model B 2x2 (correlated outage, load, restart, dedup)
E3 = pd.read_csv(O + "B_correlated.csv"); E5 = pd.read_csv(O + "B_load.csv"); E6 = pd.read_csv(O + "B_restart.csv"); E7 = pd.read_csv(O + "B_dedup.csv")
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9))
ax = axs[0, 0]
Dv = ["iid", "5", "30", "90", "300", "900"]; xs = np.arange(6)
for A_, ls in ((.82, "-"), (.94, "--")):
    for c, col in (("C1", C1), ("C2", C2)):
        d = E3[(E3.A == A_) & (E3.config == c)].set_index("D").loc[Dv]
        ax.errorbar(xs, d.conf, yerr=[d.conf - d.conf_lo, d.conf_hi - d.conf], color=col, ls=ls, marker="os"[c == "C1"], ms=3.5, lw=.9, capsize=1.5, label=f"{c}, A={A_}")
ax.set_xticks(xs); ax.set_xticklabels(["i.i.d.", "5", "30", "90", "300", "900"]); ax.set_xlabel("Mean outage duration (s)"); ax.set_ylabel("Confirmation rate (%)")
ax.legend(fontsize=6.2, loc="lower left"); ax.set_title("(a)", loc="left", fontweight="bold", fontsize=8)
ax = axs[0, 1]
d = E5[(E5.config == "C2")]
for pr, col, lab in ((0, C1, "FIFO"), (1, C2, "Priority")):
    q = d[d.prio == pr]
    ax.plot(q.lam, q.lat_p95, "o-", color=col, ms=3, lw=.9, label=f"P95 delay, {lab}")
ax.set_yscale("log"); ax.set_xlabel("Arrival rate (messages/min)"); ax.set_ylabel("P95 delivery delay (s)")
ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
q = d[d.prio == 0]; ax2.plot(q.lam, q.overflow, "k:", marker="^", ms=3, lw=.9, label="Overflow (%)"); ax2.set_ylabel("Queue overflow (%)")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=6.0, loc="upper left")
ax.axvline(40, color="#999", lw=.5, ls="--"); ax.set_title("(b)", loc="left", fontweight="bold", fontsize=8)
ax = axs[1, 0]
for lab, col, mk in (("volatile", C0, "o"), ("persistent (p_corrupt=0.0, p_qcorrupt=0.0)", C2, "s"), ("persistent (p_corrupt=0.05, p_qcorrupt=0.01)", "#5E35B1", "^"), ("persistent (p_corrupt=0.2, p_qcorrupt=0.1)", C1, "v")):
    q = E6[E6.queue == lab]
    ax.errorbar(q.rate, q.conf, yerr=[q.conf - q.conf_lo, q.conf_hi - q.conf], color=col, marker=mk, ms=3.5, lw=.9, capsize=1.5,
                label=lab.replace("persistent", "persist.").replace("p_corrupt", "pc").replace("p_qcorrupt", "pq"))
ax.set_xlabel("Gateway restarts per hour"); ax.set_ylabel("Confirmation rate (%)"); ax.legend(fontsize=5.8, loc="lower left"); ax.set_title("(c)", loc="left", fontweight="bold", fontsize=8)
ax = axs[1, 1]
q = E7[(E7.factor == "id_bits") & (E7.config == "C2")]
ax.plot(q.value, q.silent, "o-", color=C1, ms=3.5, lw=.9, label="Silent loss by ID collision (%)"); ax.set_xscale("log", base=2); ax.set_yscale("symlog", linthresh=.1)
ax.set_xlabel("Identifier length (bits)"); ax.set_ylabel("Silent loss (%)")
ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
r = E7[(E7.factor == "rx_restart_per_h") & (E7.config == "C2")]
ax2.plot(r.value.where(r.value > 0), r.dup, "s--", color=C2, ms=3.5, lw=.9, label="Visible duplicates / 1000 (vs receiver restarts per h, top axis)")
ax2.set_ylabel("Visible duplicates per 1000")
ax.set_title("(d)", loc="left", fontweight="bold", fontsize=8); h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1, l1, fontsize=6.0, loc="upper right")
# second x axis for receiver restart (separate small inset)
ins = ax.inset_axes([.12, .12, .42, .4]); ins.plot(r.value, r.dup, "s--", color=C2, ms=3, lw=.8); ins.set_xlabel("Receiver restarts/h", fontsize=6, labelpad=1); ins.set_ylabel("Visible dup./1000", fontsize=6, labelpad=1)
ins.tick_params(labelsize=5.5); ax2.set_visible(False)
for a in axs.ravel(): a.grid(lw=.3, color="#DDD")
fig.tight_layout(h_pad=1.3, w_pad=1.3); fig.savefig(O + "fig_modelB_2x2.png", bbox_inches="tight", pad_inches=.03); plt.close(fig)

# ------------------------------------------------------------ Fig: strategies trade-off
ST = pd.read_csv(O + "B_strategies.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
short = {"Bounded retry K=3 (C1-like, fixed backoff)": "K=3", "Bounded retry K=4 (C2)": "K=4 (C2)", "Bounded retry K=6": "K=6", "Exponential backoff (K=4)": "Exp K=4",
         "Exponential backoff (K=6)": "Exp K=6", "Adaptive ACK timeout (K=4)": "Adaptive T", "Priority-aware (K=4)": "Priority", "Store-and-forward (K=4)": "S&F",
         "Store-and-forward + exp. backoff (K=6)": "S&F+Exp K=6"}
for ax, ch, tag in zip(axs, ["Correlated outages (A=0.82, D=90 s)", "Harsh channel (A=0.94, q=0.78, D=20 s)"], ["(a) Correlated outages (A=0.82, D=90 s)", "(b) Harsh channel (A=0.94, q=0.78)"]):
    d = ST[ST.channel == ch]
    sc = ax.scatter(d.lat_p95, d.conf, c=d.att, cmap="viridis", s=26, edgecolor="k", linewidth=.4, vmin=1.0, vmax=1.8, zorder=3)
    for r_ in d.itertuples(): ax.annotate(short[r_.strategy], (r_.lat_p95, r_.conf), fontsize=5.6, xytext=(3, -6 if "K=4" in short[r_.strategy] else 2), textcoords="offset points")
    ax.set_xlabel("P95 delivery delay (s)"); ax.set_ylabel("Confirmation rate (%)"); ax.set_title(tag, fontsize=7.5, loc="left", fontweight="bold"); ax.grid(lw=.3, color="#DDD")
cb = fig.colorbar(sc, ax=axs, fraction=.025, pad=.02); cb.set_label("Mean attempts per message", fontsize=6.5); cb.ax.tick_params(labelsize=6)
fig.savefig(O + "fig_strategies.png", bbox_inches="tight", pad_inches=.03); plt.close(fig)

# ------------------------------------------------------------ Fig: factorial effects + Sobol
FE = pd.read_csv(O + "B_factorial_effects.csv"); S1_ = pd.read_csv(O + "B_sobol_C1.csv"); S2_ = pd.read_csv(O + "B_sobol_C2.csv")
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
terms = ["K", "B", "T", "pq", "dedup"]; tl = ["K", "B", "T", "Persist.", "Dedup."]
for ax, out, ylab, tag in zip(axs[:2], ["conf", "dup"], ["Main effect on confirmation (pp)", "Main effect on duplicates (per 1000)"], ["(a)", "(b)"]):
    for k, (s, col) in enumerate(zip(["S2", "S4", "S5", "S7"], [C0, C1, C2, "#5E35B1"])):
        e = FE[(FE.scenario == s) & (FE.outcome == out)].set_index("term").loc[terms]
        ax.errorbar(np.arange(5) + (k - 1.5) * .15, e.effect, yerr=[e.effect - e.lo, e.hi - e.effect], fmt="o", color=col, ms=3, lw=.8, capsize=1.2, label=s)
    ax.axhline(0, color="k", lw=.5); ax.set_xticks(range(5)); ax.set_xticklabels(tl, fontsize=7); ax.set_ylabel(ylab, fontsize=7); ax.set_title(tag, loc="left", fontweight="bold", fontsize=8)
    ax.grid(axis="y", lw=.3, color="#DDD")
axs[1].set_yscale("symlog", linthresh=5)
axs[0].legend(fontsize=6, ncol=2, loc="upper right")
ax = axs[2]; names = ["A", "q", "mu_ack", "lam_min", "D_off", "p_ackloss", "restart_per_h", "p_corrupt"]; nl = ["A", "q", "μ_ack", "λ", "D_off", "p_ackloss", "restarts/h", "p_corrupt"]
for k, (S, col, lab) in enumerate(((S1_, C1, "C1"), (S2_, C2, "C2"))):
    s = S[S.output == "conf"].set_index("param").loc[names]
    ax.barh(np.arange(8) + (k - .5) * .38, s.ST, .36, xerr=[s.ST - s.ST_lo, s.ST_hi - s.ST], color=col, label=lab, error_kw=dict(lw=.6, capsize=1))
ax.set_yticks(range(8)); ax.set_yticklabels(nl, fontsize=6.5); ax.invert_yaxis(); ax.set_xlabel("Total-order Sobol index (confirmation)"); ax.legend(fontsize=6.5)
ax.set_title("(c)", loc="left", fontweight="bold", fontsize=8); ax.grid(axis="x", lw=.3, color="#DDD")
fig.tight_layout(w_pad=1.0); fig.savefig(O + "fig_factorial_sobol.png", bbox_inches="tight", pad_inches=.03); plt.close(fig)
print("ok")
