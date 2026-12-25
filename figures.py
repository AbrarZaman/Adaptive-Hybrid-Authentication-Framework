"""Draw the paper's figures from the run data. Usage: python figures.py DATADIR FIGDIR"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import sim

D, F = sys.argv[1], sys.argv[2]
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
bench = json.load(open(f"{D}/bench.json"))["modes"]
COST = {k: (v["server_ms"] / 1e3, v["latency_ms"]) for k, v in bench.items()}
models = json.load(open(f"{D}/models.json"))
raw = json.load(open(f"{D}/eval_raw.json"))
summ = json.load(open(f"{D}/eval_summary.json"))
STYLE = {"qkd_greedy": ("Greedy QKD", "#999999", "//"), "rule": ("Tuned rule", "#E69F00", ""),
         "rl": ("Q-learning", "#0072B2", "..")}

# Shows: coverage_by_scenario.pdf: Coverage by scenario: grouped bars, four active attack scenarios across, attack sessions using QKD up; greedy QKD, tuned rule, Q-learning. Handshake tamper: 56.2, 88.9, 79.6 percent.
# Methods: coverage_by_scenario.pdf
# 1. Each policy run on 30 seeded episodes per scenario.
# 2. Coverage is the share of sessions during active attacks that used a QKD key.
# 3. Bars are means over seeds; error bars are 95% t intervals.
scen = [("quantum_tap", "Quantum\ntap"), ("handshake_tamper", "Handshake\ntamper"),
        ("mixed", "Mixed"), ("decoy_then_tamper", "Decoy then\ntamper")]
fig, ax = plt.subplots(figsize=(3.5, 2.1), layout="constrained")
for j, (n, (lab, col, hatch)) in enumerate(STYLE.items()):
    xs = [i + (j - 1) * 0.27 for i in range(len(scen))]
    ax.bar(xs, [summ[n][s]["coverage_pct"][0] for s, _ in scen], 0.26, color=col, hatch=hatch,
           edgecolor="black", linewidth=0.4, label=lab,
           yerr=[summ[n][s]["coverage_pct"][1] for s, _ in scen],
           error_kw=dict(lw=0.7, capsize=1.5))
ax.set_xticks(range(len(scen)), [l for _, l in scen])
ax.set_ylabel("Attack sessions covered (%)")
ax.set_ylim(0, 105)
fig.legend(loc="outside upper center", ncols=3)
fig.savefig(f"{F}/coverage_by_scenario.pdf")
plt.close(fig)

# Shows: policy_map.pdf: Policy map: heat map, estimated QBER across, threat score up, shade is the share of five Q-learning agents choosing QKD; dashed lines are the tuned rule thresholds, 0.5 and 0.045.
# Methods: policy_map.pdf
# 1. Query each of the five trained agents over a grid of threat score and QBER.
# 2. Key buffer fixed at 50,000 bits, no DoS load, previous mode hybrid PQC.
# 3. Shade shows the share of agents choosing QKD; lines show the tuned rule thresholds.
nx = 200
grid = [[0.0] * nx for _ in range(nx)]
pols = [sim.qpolicy(q) for q in models["Q"]]
for i in range(nx):
    s = (i + 0.5) / nx
    for j in range(nx):
        q = 0.15 * (j + 0.5) / nx
        grid[i][j] = sum(p(s, q, 50_000, 0, 0) == "qkd" for p in pols) / len(pols)
fig, ax = plt.subplots(figsize=(3.5, 2.3), layout="constrained")
cmap = LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#0072B2"])
im = ax.imshow(grid, origin="lower", extent=[0, 0.15, 0, 1], aspect="auto", cmap=cmap,
               vmin=0, vmax=1, interpolation="nearest")
th_s, th_q = models["rule"][0], models["rule"][1]
ax.axhline(th_s, color="black", ls="--", lw=1)
ax.axvline(th_q, color="black", ls="--", lw=1)
ax.axvline(sim.QBER_ABORT, color="#D55E00", ls=":", lw=1.4)
ax.text(sim.QBER_ABORT + 0.003, 0.06, "key abort", fontsize=7)
ax.set_xlabel("Estimated QBER")
ax.set_ylabel("Threat score")
fig.colorbar(im, ax=ax, label="Share of agents choosing QKD")
fig.savefig(f"{F}/policy_map.pdf")
plt.close(fig)

# Shows: timeline.pdf: One decoy then tamper episode: top, threat score over time; bottom, QKD key buffer over time for greedy QKD, tuned rule and Q-learning.
# Methods: timeline.pdf
# 1. One seeded decoy-then-tamper episode (seed 200), same trace for all policies.
# 2. Top: smoothed sensor score as the policies see it. Bottom: key buffer under each policy.
# 3. Grey band marks the true attack; hatched band marks the decoy period.
ep = sim.make_episode("decoy_then_tamper", 200)
atk = [t for t, k in enumerate(ep["kind"]) if k]
fig, (a0, a1) = plt.subplots(2, 1, figsize=(3.5, 2.7), sharex=True, layout="constrained")
sm = ep["score"]
minutes = [t / 60 for t in range(sim.EPISODE_S)]
a0.plot(minutes, sm, color="black", lw=0.7)
a0.set_ylabel("Threat score")
a0.set_ylim(0, 1)
lines = {"qkd_greedy": sim.static("qkd"), "rule": sim.make_rule(*models["rule"]),
         "rl": sim.qpolicy(models["Q"][0])}
for (n, p), ls in zip(lines.items(), [":", "--", "-"]):
    log = []
    sim.run(ep, p, COST, log=log)
    a1.plot(minutes, [r["buf"] / 1000 for r in log], color=STYLE[n][1], ls=ls, lw=1.2,
            label=STYLE[n][0])
a1.set_ylabel("Key buffer (kbit)")
a1.set_xlabel("Time (min)")
a1.set_ylim(0, 104)
for a in (a0, a1):
    a.axvspan(atk[0] / 60, atk[-1] / 60, color="#D0D0D0", zorder=0, lw=0)
# decoy span is where the sensor stays high before the true attack
hi = [t for t in range(atk[0]) if sm[t] > 0.5]
a0.axvspan(hi[0] / 60, hi[-1] / 60, facecolor="none", edgecolor="#BBBBBB", hatch="///", lw=0, zorder=0)
a0.text((hi[0] + hi[-1]) / 120, 0.08, "decoy", ha="center", fontsize=7)
a0.text((atk[0] + atk[-1]) / 120, 0.08, "attack", ha="center", fontsize=7)
fig.legend(loc="outside lower center", ncols=3)
fig.savefig(f"{F}/timeline.pdf")
plt.close(fig)
