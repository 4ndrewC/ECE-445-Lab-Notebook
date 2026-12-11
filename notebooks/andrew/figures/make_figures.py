import re, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
OUT = os.path.dirname(os.path.abspath(__file__)) + "/"  # figures are written next to this script
ROOT = os.path.abspath(OUT + "../../..")  # project root, if the script is run inside the project
G = "blues classical country disco hiphop jazz metal pop reggae rock".split()
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3})

# Fig 2: baseline training curve (2026-10-31, baseline_filtered, per epoch, from ml/REPORT.md)
ep = np.arange(1, 22)
tr = [.402,.548,.594,.623,.652,.687,.712,.717,.736,.763,.766,.764,.757,.802,.808,.825,.822,.820,.813,.856,.836]
vs = [.360,.299,.503,.533,.604,.503,.462,.579,.553,.497,.579,.497,.655,.589,.650,.624,.538,.487,.558,.543,.497]
f, a = plt.subplots(figsize=(6.4, 3.6))
a.plot(ep, np.array(tr)*100, "o-", ms=3, label="train accuracy (3 s windows)")
a.plot(ep, np.array(vs)*100, "s-", ms=3, label="validation accuracy (songs)")
a.axvline(13, ls="--", c="gray"); a.text(13.2, 32, "best epoch (13)", color="gray")
a.set_xlabel("epoch"); a.set_ylabel("accuracy (%)"); a.set_title("Baseline 393K-parameter CNN, artist-separated GTZAN split")
a.legend(); f.tight_layout(); f.savefig(OUT + "fig2_baseline_curve.png", dpi=130)

# Fig 3: size vs accuracy (2026-10-31, float, test song acc)
p = [393450, 15000, 9674, 5000]; acc = [62.1, 52.8, 53.4, 50.7]; lab = ["32-64-128-256 (standard conv)", "ds16-32-64-128", "ds16-32-64-64", "ds8-16-32-64"]
f, a = plt.subplots(figsize=(6.4, 3.6)); a.semilogx(p, acc, "o")
for x, y, l in zip(p, acc, lab): a.annotate(l, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
a.axvline(12500, ls="--", c="r"); a.text(12500*1.05, 58, "STM32 limit\n12.5K params", color="r", fontsize=8)
a.set_xlabel("parameters (log scale)"); a.set_ylabel("GTZAN test song accuracy (%)"); a.set_xlim(3e3, 1e6); a.set_ylim(48, 66)
a.set_title("Model size vs accuracy (float, old recipe, 2026-10-31)"); f.tight_layout(); f.savefig(OUT + "fig3_size_vs_acc.png", dpi=130)

# Fig 4: quantization (ds16-32-64-64, 2026-10-31)
bits = ["float", "8/8/8/8", "4/8/8/4", "4/4/4/4", "2/4/4/4"]; size = [38.7, 10.3, 6.4, 5.8, 4.1]; ta = [53.4, 54.1, 53.4, 52.1, 49.0]
f, a = plt.subplots(figsize=(6.4, 3.6)); x = np.arange(len(bits))
a.bar(x, size, color="tab:blue", alpha=.7); a.set_ylabel("model size (KB)", color="tab:blue"); a.set_xticks(x, bits)
a.set_xlabel("weight bits: pointwise / depthwise / first conv / head")
b = a.twinx(); b.plot(x, ta, "o-", c="tab:red"); b.set_ylabel("GTZAN test song accuracy (%)", color="tab:red"); b.set_ylim(40, 60); b.grid(False)
a.set_title("Quantization of ds16-32-64-64 (float size = 9,674 x 4 B)"); f.tight_layout(); f.savefig(OUT + "fig4_quantization.png", dpi=130)

# Fig 5: GTZAN test accuracy over the semester
d = ["10-31\nbaseline\n393K", "10-31\ntiny\n10K", "11-02\ntuned 10K\n(4-bit)", "11-29\nreference\nrecipe", "11-30\nnew recipe\n(float, 5 seeds)", "12-01\nnew recipe\n(8-bit)"]
v = [62.1, 53.4, 65.5, 62.4, 72.8, 75.5]; e = [np.nan, np.nan, np.nan, 1.2, 1.9, np.nan]
f, a = plt.subplots(figsize=(7.2, 3.8)); a.bar(range(6), v, yerr=e, capsize=4, color=["gray", "gray", "tab:blue", "gray", "tab:green", "tab:green"])
for i, y in enumerate(v): a.text(i, y + 1.5, f"{y:.1f}", ha="center")
a.axhline(70, ls="--", c="r"); a.text(-0.4, 71, "target 70 %", color="r", fontsize=8); a.axhline(10, ls=":", c="k"); a.text(-.4, 11, "chance", fontsize=8)
a.set_xticks(range(6), d, fontsize=8); a.set_ylabel("GTZAN test song accuracy (%)"); a.set_ylim(0, 85)
a.set_title("Genre accuracy over time (290 artist-separated test songs)"); f.tight_layout(); f.savefig(OUT + "fig5_progress.png", dpi=130)

# Fig 6: per-genre recall, old deployed (2026-11-02) vs new (2026-12-01)
old = [.68, 1.0, .47, .69, .74, .52, .89, .67, .69, .25]
z = np.load(ROOT + "/ml/results/deploy/ae40c69fb1/pred.npz"); pr = z["gtzan_test_p"].argmax(1); y = z["gtzan_test_y"]
new = [(pr[y == c] == c).mean() for c in range(10)]
f, a = plt.subplots(figsize=(7.2, 3.6)); x = np.arange(10)
a.bar(x - .2, np.array(old)*100, .4, label="Nov 2 model (65.5 %)"); a.bar(x + .2, np.array(new)*100, .4, label="Dec 1 model (75.5 %)")
a.set_xticks(x, G, rotation=30); a.set_ylabel("recall (%)"); a.set_ylim(0, 105); a.legend(loc="lower right")
a.set_title("Per-genre recall, GTZAN test songs"); f.tight_layout(); f.savefig(OUT + "fig6_recall.png", dpi=130)

# Fig 7: confusion matrix of the deployed model
cm = np.zeros((10, 10), int)
for t, p_ in zip(y, pr): cm[t, p_] += 1
f, a = plt.subplots(figsize=(5.6, 5)); im = a.imshow(cm, cmap="Blues")
for i in range(10):
    for j in range(10):
        if cm[i, j]: a.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="w" if cm[i, j] > 15 else "k")
a.set_xticks(range(10), G, rotation=60); a.set_yticks(range(10), G); a.grid(False)
a.set_xlabel("predicted genre"); a.set_ylabel("true genre"); a.set_title("Deployed model, GTZAN test (counts of songs)")
f.colorbar(im, fraction=.046); f.tight_layout(); f.savefig(OUT + "fig7_confusion.png", dpi=130)

# Fig 8: round 2 effects (from ml/results/SEARCH2.md)
rows = []
for l in open(ROOT + "/ml/results/SEARCH2.md"):
    m = re.match(r"\| (.+?) \| 3 \| ([\d.]+) ± ([\d.]+) \| ([+-][\d.]+)", l)
    if m and m.group(1) not in ("center",): rows.append((m.group(1), float(m.group(4)) * 100))
rows.sort(key=lambda r: r[1])
f, a = plt.subplots(figsize=(6.4, 8)); a.barh(range(len(rows)), [r[1] for r in rows], color=["tab:red" if r[1] < -1.5 else "tab:gray" for r in rows])
a.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7); a.axvspan(-1.5, 1.5, color="y", alpha=.2, label="about the seed noise (sd 1.5 points)")
a.set_xlabel("change in validation score vs the recipe (points, mean of 3 seeds)"); a.legend(loc="lower right", fontsize=8)
a.set_title("Round 2: one change at a time"); f.tight_layout(); f.savefig(OUT + "fig8_round2.png", dpi=130)
print("ok", len(rows), [round(n, 2) for n in new])
