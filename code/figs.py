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

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": .6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False,
                     "savefig.dpi": 300, "figure.dpi": 150})
OUT = OUT
R = pd.read_csv(OUT + "table_results.csv")
M = pd.read_csv(OUT + "table_verification.csv")
S = json.load(open(OUT + "sensitivity.json"))
CF = ["C0_baseline", "C1_retry", "C2_reliable"]
COL = {"C0_baseline": "#6E6E6E", "C1_retry": "#D55E00", "C2_reliable": "#2F5496"}
MK = {"C0_baseline": "o", "C1_retry": "s", "C2_reliable": "^"}
LAB = {"C0_baseline": "C0 baseline", "C1_retry": "C1 retry", "C2_reliable": "C2 reliable"}
SCN = ["S1_nominal", "S2_intermittent", "S3_transmission_failure", "S4_delayed_ack", "S5_duplicate_delivery",
       "S6_high_load", "S7_gateway_restart"]
SL = ["S1\nNominal", "S2\nInterm.", "S3\nTx fail.", "S4\nDelayed\nACK", "S5\nDuplic.", "S6\nHigh\nload", "S7\nRestart"]

def panel_tag(ax, t):
    ax.text(-0.02, 1.08, t, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="right")

# ------------------------------------------------------------------ Fig 1 architecture
def box(ax, x, y, w, h, text, fc="#DEEAF6", ec="#2F5496", ls="-", fs=7, bold=False, tc="black"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=.8, ls=ls)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=tc,
            linespacing=1.15)

def arrow(ax, x1, y1, x2, y2, ls="-", col="#333333", rad=0, lw=.9):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=lw, color=col, ls=ls,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)

fig, ax = plt.subplots(figsize=(7.2, 3.7))
ax.set_xlim(0, 14.4); ax.set_ylim(0, 7.1); ax.axis("off")
# physical row
ax.text(0.05, 6.85, "Physical architecture of the target gateway (not evaluated in this study)", fontsize=7.5, fontweight="bold", color="#555555", va="center")
px = [0.1, 3.0, 5.9, 8.8, 11.7]
pt = ["Hospital devices /\nCMMS event source", "Raspberry Pi\n(gateway logic)", "Arduino\n(UART / AT bridge)", "SIM800L\nGSM modem", "GSM network →\nstaff phone"]
for x, t in zip(px, pt):
    box(ax, x, 5.35, 2.55, 1.0, t, fc="#F2F2F2", ec="#8C8C8C", ls="--", fs=7, tc="#444444")
for i in range(4):
    arrow(ax, px[i] + 2.6, 5.85, px[i + 1] - 0.04, 5.85, ls="--", col="#8C8C8C")
# dividing line
ax.plot([0, 14.4], [4.95, 4.95], color="#BBBBBB", lw=.6, ls=":")
ax.text(0.05, 4.62, "Software emulation used in this study (stochastic model, seed 20261121)", fontsize=7.5, fontweight="bold", color="#2F5496", va="center")
ex = [0.1, 3.0, 5.9, 8.8, 11.7]
et = ["Event generator\nPoisson arrivals (λ)\npriority 1–4", "Gateway model\nqueue · retry/backoff\ndedup (C0 / C1 / C2)",
      "Modem model\nattempt service time\nExp(μd)", "GSM channel model\navailability A\nsuccess prob. q", "Recipient + ACK\nACK delay Exp(μack)\ntimeout T"]
for x, t in zip(ex, et):
    box(ax, x, 2.95, 2.55, 1.2, t, fs=6.8)
for i in range(4):
    arrow(ax, ex[i] + 2.6, 3.55, ex[i + 1] - 0.04, 3.55)
# ack return
arrow(ax, 13.0, 2.9, 4.3, 2.9, col="#2F5496", rad=0)
ax.text(8.65, 2.55, "application acknowledgement (confirmed if received within T)", ha="center", va="center", fontsize=6.4, color="#2F5496", bbox=dict(fc="white", ec="none", pad=0.6))
# scenario injection
box(ax, 5.35, 0.2, 5.5, 1.15, "Fault-injection scenarios S1–S7\nnominal · intermittent · Tx failure\ndelayed ACK · duplicate delivery\nhigh load · gateway restart",
    fc="#FBE5D6", ec="#C55A11", fs=6.2)
arrow(ax, 8.1, 1.4, 8.1, 2.9, col="#C55A11")
# metrics
box(ax, 11.4, 0.2, 2.9, 1.15, "Outputs per message\ndelivered · ACK · confirmed\ndelay · attempts\nduplicates", fc="#E2F0D9", ec="#538135", fs=6.2)
arrow(ax, 13.0, 2.9, 13.0, 1.4, col="#538135")
box(ax, 0.1, 0.2, 5.0, 1.15, "Configurations\nC0: single attempt\nC1: ≤3 attempts, backoff 15 s\nC2: ≤4 attempts, 12 s, queue + dedup",
    fc="#FFF2CC", ec="#BF9000", fs=6.2)
arrow(ax, 3.9, 1.4, 4.3, 2.9, col="#BF9000")
fig.savefig(OUT + "fig1_architecture.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# ------------------------------------------------------------------ Fig 2 DR/ACR
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75), sharey=True)
x = np.arange(7)
for ax, (key, lo, hi, title, tag) in zip(axs, [("DR", "DR_lo", "DR_hi", "Delivery rate (%)", "(a)"), ("ACR", "ACR_lo", "ACR_hi", "Application confirmation rate (%)", "(b)")]):
    for k, c in enumerate(CF):
        d = R[R.config == c].set_index("scenario").loc[SCN]
        off = (k - 1) * 0.22
        ax.errorbar(x + off, d[key], yerr=[d[key] - d[lo], d[hi] - d[key]], fmt=MK[c], color=COL[c], ms=4.2, lw=.9, capsize=1.6,
                    label=LAB[c], mfc=COL[c] if c != "C0_baseline" else "white")
    ax.set_xticks(x); ax.set_xticklabels(SL, fontsize=6.4)
    ax.set_ylim(54, 102.5); ax.set_title(tag + " " + title, fontsize=8, loc="left", pad=3, fontweight="bold")
    ax.grid(axis="y", lw=.3, color="#DDDDDD"); ax.set_axisbelow(True)
axs[0].set_ylabel("%")
axs[0].legend(loc="lower left", fontsize=6.8, ncol=1, handletextpad=.3, borderaxespad=.2)
fig.tight_layout(w_pad=1.2)
fig.savefig(OUT + "fig2_rates.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# ------------------------------------------------------------------ Fig 3 delays
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
w = 0.26
for ax, (key, ylab, tag) in zip(axs, [("mean_delay", "Mean end-to-end delay (s)", "(a)"), ("p95", "95th-percentile delay (s)", "(b)")]):
    for k, c in enumerate(CF):
        d = R[R.config == c].set_index("scenario").loc[SCN]
        err = 1.96 * d.sd_delay / np.sqrt(d.n) if key == "mean_delay" else None
        ax.bar(x + (k - 1) * w, d[key], w, color=COL[c], label=LAB[c], yerr=err, error_kw=dict(lw=.6, capsize=1))
    ax.set_xticks(x); ax.set_xticklabels(SL, fontsize=6.4); ax.set_ylabel(ylab)
    ax.grid(axis="y", lw=.3, color="#DDDDDD"); ax.set_axisbelow(True); ax.set_title(tag, fontsize=8, loc="left", pad=3, fontweight="bold")
axs[0].legend(loc="upper left", fontsize=6.8, handlelength=1.2, borderaxespad=.2)
fig.tight_layout(w_pad=1.5)
fig.savefig(OUT + "fig3_delay.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# ------------------------------------------------------------------ Fig 4 sensitivity
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9))
ax = axs[0, 0]
for c in CF:
    ax.plot(np.array(S["avail_x"]) * 100, S["avail"][c], marker=MK[c], color=COL[c], ms=4, lw=1, label=LAB[c], mfc=COL[c] if c != "C0_baseline" else "white")
ax.set_xlabel("Network availability A (%)"); ax.set_ylabel("Confirmation rate (%)"); ax.legend(fontsize=6.8, loc="lower right"); panel_tag(ax, "(a)")
ax = axs[0, 1]
for c in CF:
    ax.plot(S["tack_x"], S["tack"][c], marker=MK[c], color=COL[c], ms=4, lw=1, label=LAB[c], mfc=COL[c] if c != "C0_baseline" else "white")
ax.set_xlabel("ACK timeout T (s), S4 channel (mean ACK delay 28 s)"); ax.set_ylabel("Confirmation rate (%)"); panel_tag(ax, "(b)")
ax = axs[1, 0]
ax.plot(S["K_x"], S["K"]["ACR"], marker="s", color="#2F5496", ms=4, lw=1, label="Confirmation rate")
ax.set_xlabel("Maximum attempts K, S3-type channel"); ax.set_ylabel("Confirmation rate (%)", color="#2F5496")
ax.tick_params(axis="y", colors="#2F5496")
ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
ax2.plot(S["K_x"], S["K"]["p95"], marker="o", color="#C55A11", ms=4, lw=1, label="P95 delay")
ax2.set_ylabel("P95 delay (s)", color="#C55A11"); ax2.tick_params(axis="y", colors="#C55A11"); ax.set_xticks(S["K_x"]); panel_tag(ax, "(c)")
ax = axs[1, 1]
for c, key in (("C1_retry", "C1"), ("C2_reliable", "C2")):
    ax.plot(np.array(S["gain_x"]) * 100, S["gain"][key], marker=MK[c], color=COL[c], ms=4, lw=1, label=LAB[c])
ax.set_xlabel("Assumed recovery gain of persistent queue δ (pp), S2"); ax.set_ylabel("Confirmation rate (%)"); ax.set_ylim(97.5, 100.2)
ax.legend(fontsize=6.8, loc="lower right"); panel_tag(ax, "(d)")
for a in axs.ravel(): a.grid(lw=.3, color="#DDDDDD"); a.set_axisbelow(True)
fig.tight_layout(h_pad=1.4, w_pad=1.6)
fig.savefig(OUT + "fig4_sensitivity.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# ------------------------------------------------------------------ Fig 5 verification
fig, ax = plt.subplots(figsize=(3.45, 3.2))
ax.plot([50, 100], [50, 100], color="#999999", lw=.7, ls="--", zorder=0)
for c in CF:
    d = M[M.config == c]
    ax.errorbar(100 * d.pconf, d.ACR, yerr=[d.ACR - d.ACR_lo, d.ACR_hi - d.ACR], fmt=MK[c], color=COL[c], ms=4, lw=.7, capsize=1.2,
                label=LAB[c], mfc=COL[c] if c != "C0_baseline" else "white")
ax.set_xlabel("Closed-form confirmation probability (%)"); ax.set_ylabel("Simulated confirmation rate (%)")
ax.set_xlim(55, 101.5); ax.set_ylim(55, 101.5); ax.legend(fontsize=6.8, loc="lower right"); ax.grid(lw=.3, color="#DDDDDD")
fig.tight_layout()
fig.savefig(OUT + "fig5_verification.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)
print("figures done")
