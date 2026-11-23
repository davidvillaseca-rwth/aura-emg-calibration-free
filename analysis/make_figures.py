"""Regenerate the README figures into docs/figures/ (run from the repo root after run_all.py --cv).
Every figure shows aggregates or one example session; no raw competition data is written out."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

OUT = "docs/figures"
_os.makedirs(OUT, exist_ok=True)

# palette: validated categorical slots (light mode) + text/surface tokens
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "axes.axisbelow": True,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=160)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------ 1. score progression
versions = ["v1", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16"]
cv = [0.657, 0.733, 0.741, 0.7545, 0.753, 0.7589, 0.7657, 0.7798, 0.7830, 0.7838, 0.8029, 0.8051, 0.8071, 0.8048, 0.8076]   # network run A
lb = [0.585, 0.7675, 0.80, 0.8279, 0.86467, 0.84888, 0.81652, 0.85407, 0.86123, 0.86971, 0.90763, 0.90763, 0.92437, 0.92437, 0.92437]
x = np.arange(len(versions))
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(x, lb, color=ORANGE, marker="o", ms=5, label="Public leaderboard (~118 actions)")
ax.plot(x, cv, color=BLUE, marker="o", ms=5, label="Validation (whole sessions held out)")
ax.text(x[-1] + 0.15, lb[-1], f"{lb[-1]:.3f}", color=INK2, va="center")
ax.text(x[-1] + 0.15, cv[-1], f"{cv[-1]:.3f}", color=INK2, va="center")
for i, txt, dx in [(1, "Riemannian\nalignment", 30), (3, "signal\ncleaning", 0), (7, "CovNet", 0),
                   (10, "per-file\nprototypes", 0)]:
    ax.annotate(txt, (x[i], cv[i]), xytext=(dx, -42), textcoords="offset points", ha="center",
                fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set_xticks(x, versions)
ax.set_ylim(0.5, 1.0)
ax.set_xlim(-0.4, len(x) - 0.2)
ax.set_ylabel("macro F1")
ax.set_title("Score by submission version")
ax.legend(loc="upper left")
save(fig, "score_progression.png")

# ------------------------------------------------------------ data shared by the next figures
G = json.load(open("cache/groups.json"))
import lgbm  # noqa: E402
import transduce  # noqa: E402
from common import LABELS, feature_cols  # noqa: E402

tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
tl = lgbm.testlike_mask(tr)
d = lgbm.norm_by(tr, cols, tl)[tl].reset_index(drop=True)
y = d.label.map(LABELS.index).to_numpy()
sess = d.session.to_numpy()
grp = np.array([G[s] for s in sess])
rmcols = [c for c in cols if c.startswith("rm_")]
rm = d[rmcols].to_numpy(float)
P = np.load("cache/final_oof.npy")[tl]                    # written by `final.py cv` (current recipe, v16)
pred = transduce.by_file(P, rm, sess, groups=G)            # held-out sessions, with the prototype step

# ------------------------------------------------------------ 2. noise structure
X = np.load("cache/raw_train.npz")["X"][:, :8].astype(float)
meta = pd.read_pickle("cache/raw_train_meta.pkl")
mtl = (((meta.label == "rest") & (meta.offset == 0.1)) | ((meta.label != "rest") & (meta.offset == 0.8))).to_numpy()
X, meta = X[mtl], meta[mtl].reset_index(drop=True)
rest = (meta.label == "rest").to_numpy()
shares, ratios = [], []
for s, i in meta.groupby("session").indices.items():
    r, g = i[rest[i]], i[~rest[i]]
    C = np.einsum("nct,ndt->cd", X[r], X[r]) / (len(r) * X.shape[-1])
    w, V = np.linalg.eigh(C)
    w, V = w[::-1], V[:, ::-1]
    shares.append(w / w.sum())
    pr = np.array([np.mean(np.einsum("c,nct->nt", V[:, k], X[r]) ** 2) for k in range(7)])
    pg = np.array([np.mean(np.einsum("c,nct->nt", V[:, k], X[g]) ** 2) for k in range(7)])
    ratios.append(pg / pr)
share = np.mean(shares, 0)[:7] * 100
ratio = np.nanmean(ratios, 0)
comp = np.arange(1, 8)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
a1.bar(comp, share, color=BLUE, width=0.6)
a1.set_title("Share of resting EMG power")
a1.set_ylabel("% of power")
a1.set_xlabel("spatial component (largest first)")
for c, v in zip(comp[:3], share[:3]):
    a1.text(c, v + 1.5, f"{v:.0f}%", ha="center", color=INK2, fontsize=9)
a2.bar(comp, ratio, color=BLUE, width=0.6)
a2.axhline(1, color=MUTED, lw=1, ls="--")
a2.text(7.4, 1.08, "no change", color=MUTED, ha="right", fontsize=8.5)
a2.set_title("Power during gestures vs rest")
a2.set_ylabel("ratio")
a2.set_xlabel("spatial component (largest first)")
for ax in (a1, a2):
    ax.set_xticks(comp)
    ax.grid(axis="x", visible=False)
save(fig, "noise_components.png")

# ------------------------------------------------------------ 3. prototype clusters in one session
s_ex = "train_19"
i = np.where(sess == s_ex)[0]
Z = rm[i]
Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
U, S_, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
pc = U[:, :2] * S_[:2]
fig, ax = plt.subplots(figsize=(7.6, 5))
ax.scatter(pc[y[i] == LABELS.index("rest"), 0], pc[y[i] == LABELS.index("rest"), 1], s=36,
           color="#c9c8c2", edgecolor=SURF, linewidth=1.5, label="rest", zorder=2)
cols5 = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
for c, lab in zip(cols5, [l for l in LABELS if l != "rest"]):
    k = y[i] == LABELS.index(lab)
    ax.scatter(pc[k, 0], pc[k, 1], s=52, color=c, edgecolor=SURF, linewidth=1.5, label=lab, zorder=3)
    cx, cy = pc[k].mean(0)
    off = {"thumb-up": (12, 18), "point": (12, -20)}.get(lab, (8, 8))
    ax.annotate(lab, (cx, cy), xytext=off, textcoords="offset points", color=INK, fontsize=9, fontweight="bold")
ax.set_title("One person's windows in covariance space")
ax.set_xlabel("principal component 1")
ax.set_ylabel("principal component 2")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
save(fig, "prototype_clusters.png")

# ------------------------------------------------------------ 4. per-session scores
per = pd.DataFrame({"session": np.unique(sess)})
per["f1"] = [f1_score(y[sess == s], pred[sess == s], average="macro") for s in per.session]
per["group"] = per.session.map(G)
per = per.sort_values("f1").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 3.8))
colors = [BLUE if g == 50 else ORANGE for g in per.group]
ax.bar(np.arange(len(per)), per.f1, color=colors, width=0.7)
ax.set_xticks(np.arange(len(per)), [s.replace("train_", "") for s in per.session], fontsize=8)
ax.set_xlabel("training session (held out)")
ax.set_ylabel("macro F1")
ax.set_ylim(0, 1)
ax.grid(axis="x", visible=False)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=BLUE, label=f"50 Hz sessions (mean {per[per.group == 50].f1.mean():.2f})"),
                   Patch(color=ORANGE, label=f"60 Hz sessions (mean {per[per.group == 60].f1.mean():.2f})")],
          loc="upper left")
ax.set_title("Validation score per held-out session (v16 recipe)")
save(fig, "session_scores.png")

# ------------------------------------------------------------ 5. confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
short = ["fist", "open", "pinch", "point", "rest", "thumb"]
for ax, g in zip(axes, (50, 60)):
    k = grp == g
    cm = confusion_matrix(y[k], pred[k], labels=range(6)).astype(float)
    cm /= cm.sum(1, keepdims=True)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for a in range(6):
        for b in range(6):
            ax.text(b, a, f"{cm[a, b]:.2f}" if cm[a, b] >= 0.01 else "", ha="center", va="center",
                    fontsize=8, color="white" if cm[a, b] > 0.55 else INK)
    ax.set_xticks(range(6), short, fontsize=8.5)
    ax.set_yticks(range(6), short, fontsize=8.5)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    ax.set_title(f"{g} Hz sessions: macro F1 {f1_score(y[k], pred[k], average='macro'):.2f}")
save(fig, "confusion.png")

# ------------------------------------------------------------ 6. live mode
rows = [("Warm-up: 5 rest windows (~7 s)", 0.673), ("Warm-up: 10 rest windows (~14 s)", 0.711),
        ("Warm-up: 30 rest windows (~45 s)", 0.737), ("10-window warm-up + self-calibration", 0.727),
        ("Whole file at once (leaderboard mode)", 0.807)]
fig, ax = plt.subplots(figsize=(8.6, 3.2))
yy = np.arange(len(rows))[::-1]
for yv, (_, v), c in zip(yy, rows, [BLUE, BLUE, BLUE, AQUA, MUTED]):     # dot plot: axis need not start at 0
    ax.plot([0.6, v], [yv, yv], color=GRID, lw=2, zorder=1)
    ax.scatter([v], [yv], s=90, color=c, edgecolor=SURF, linewidth=2, zorder=3)
    ax.text(v + 0.006, yv, f"{v:.3f}", va="center", color=INK2, fontsize=9)
ax.set_yticks(yy, [r for r, _ in rows])
ax.set_xlim(0.6, 0.84)
ax.set_xlabel("macro F1 on people not seen in training")
ax.grid(axis="y", visible=False)
ax.set_title("Live mode: one window at a time")
save(fig, "live_mode.png")
