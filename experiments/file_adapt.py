"""Per-file network adaptation (transductive, no labels). RESULT: does not help.
CovNet alone jumps 0.709 -> 0.796 after adaptation, but only because it learns to copy the
pipeline's own labels; blended back in it scores 0.798 vs 0.805 for v13 (worse in 7 of 28 sessions).

Each test file is one person. After the pipeline has labelled a file (blend + pseudo-labels +
prototype EM), fine-tune a copy of CovNet on that file's own windows using those labels (only
windows where the label agrees with the model's own top class), mixed with replayed windows from
the training sessions of the same recording group so the network cannot drift. The adapted
CovNet's probabilities are blended back in and prototype EM runs again.

python experiments/file_adapt.py cv     -> held-out validation: adapted vs unadapted CovNet, same blend
python experiments/file_adapt.py test   -> adapt on the test files, write submission_latest_adapted.csv
"""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import copy
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import cnn
import lgbm
import transduce
from common import LABELS, feature_cols

cnn.ARCH, cnn.AUG_ROT = "cov", 0.0
GROUPS = json.load(open("cache/groups.json"))
ADAPT_EPOCHS = int(os.environ.get("ADAPT_EPOCHS", 30))
ADAPT_LR = float(os.environ.get("ADAPT_LR", 3e-4))
REPLAY = int(os.environ.get("ADAPT_REPLAY", 2))      # replayed source windows per file window
W_ADAPT = float(os.environ.get("W_ADAPT", 0.35))     # blend weight of the CovNet probabilities


def blend(parts):
    L = sum(w * np.log(P + 1e-9) for P, w in parts)
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def group_models(Xtr, ytr, wtr, Ctr, sess_tr, groups_needed, seed=0):
    base = cnn.train_model(Xtr, ytr, wtr, seed=seed, C=Ctr)
    gtr = np.array([GROUPS[s] for s in sess_tr])
    out = {}
    for g in groups_needed:
        k = gtr == g
        out[g] = (cnn.train_model(Xtr[k], ytr[k], wtr[k], epochs=cnn.FT_EPOCHS, seed=100 + seed, C=Ctr[k],
                                  init=base, lr=cnn.FT_LR), np.where(k)[0])
    return out


def adapt(net, Xf, lab, P_model, Xsrc, ysrc, seed=0):
    """Fine-tune a copy of `net` on one file (labels `lab`, kept where they agree with the model)."""
    keep = lab == P_model.argmax(1)
    if keep.sum() < 10:
        keep = np.ones(len(lab), bool)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net.z = None
    a = copy.deepcopy(net)
    opt = torch.optim.AdamW(a.parameters(), lr=ADAPT_LR, weight_decay=1e-2)
    Xk, yk = Xf[keep], lab[keep]
    for _ in range(ADAPT_EPOCHS):
        r = rng.choice(len(Xsrc), REPLAY * len(Xk), replace=False)
        X = torch.tensor(np.concatenate([Xk, Xsrc[r]]), device=cnn.DEV)
        y = torch.tensor(np.concatenate([yk, ysrc[r]]), device=cnn.DEV)
        a.train()
        for b in torch.randperm(len(X), device=cnn.DEV).split(64):
            loss = F.cross_entropy(a(cnn.augment(X[b])), y[b], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
    return a


def cv(seed=0):
    X, m, tl = cnn.load("train")
    y = m.label.map(LABELS.index).to_numpy()
    sess = m.session.to_numpy()
    C = np.load("cache/curl_train.npy")
    tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
    cols = feature_cols(tr)
    d = lgbm.norm_by(tr, cols, tl)
    rm = d[[c for c in cols if c.startswith("rm_")]].to_numpy(float)
    Pv11 = np.load("cache/final_oof_v11.npy")
    P0, P1 = np.zeros((len(m), 6)), np.zeros((len(m), 6))       # unadapted / adapted CovNet
    for fold, (trn, val) in enumerate(GroupKFold(7).split(X, y, sess)):
        val = val[tl[val]]
        w = cnn.weights(m.iloc[trn])
        models = group_models(X[trn], y[trn], w, C[trn], sess[trn], {GROUPS[s] for s in sess[val]}, seed)
        for s in np.unique(sess[val]):
            i = val[sess[val] == s]
            net, src = models[GROUPS[s]]
            P0[i] = cnn.predict(net, X[i])
            lab = transduce.by_file(Pv11[i], rm[i], np.full(len(i), s))      # current pipeline labels
            a = adapt(net, X[i], lab, Pv11[i], X[trn][src], y[trn][src], seed)
            P1[i] = cnn.predict(a, X[i])
        print(f"fold {fold} done", flush=True)
    np.save("cache/adapt_cov_oof_P0.npy", P0); np.save("cache/adapt_cov_oof_P1.npy", P1)
    yt, st, gt = y[tl], sess[tl], np.array([GROUPS[s] for s in sess[tl]])
    f1 = lambda p, msk=None: f1_score(yt if msk is None else yt[msk], p if msk is None else p[msk], average="macro")
    print(f"\nCovNet alone   unadapted {f1(P0[tl].argmax(1)):.4f}   adapted {f1(P1[tl].argmax(1)):.4f}")
    for name, Pc in (("unadapted", P0), ("adapted", P1)):
        Pb = blend([(Pv11, 1 - W_ADAPT), (Pc, W_ADAPT)])[tl]
        pp = transduce.by_file(Pb, rm[tl], st)
        print(f"pipeline + {name:9s} CovNet + prototypes: {f1(pp):.4f}  "
              f"50 Hz {f1(pp, gt == 50):.3f}  60 Hz {f1(pp, gt == 60):.3f}")
    v13 = transduce.by_file(Pv11[tl], rm[tl], st)
    print(f"reference v13 (no extra CovNet)              : {f1(v13):.4f}")
    S = np.unique(st)
    for name, Pc in (("adapted", P1),):
        pp = transduce.by_file(blend([(Pv11, 1 - W_ADAPT), (Pc, W_ADAPT)])[tl], rm[tl], st)
        dif = np.array([f1_score(yt[st == s], pp[st == s], average="macro") -
                        f1_score(yt[st == s], v13[st == s], average="macro") for s in S])
        print(f"  {name} vs v13 per session: {dif.mean():+.4f} +/- {dif.std() / np.sqrt(len(S)):.4f}, "
              f"better {int((dif > 0).sum())}, worse {int((dif < 0).sum())} of {len(S)}")


def test(seeds=3):
    X, m, _ = cnn.load("train")
    Xte, mt, _ = cnn.load("test")
    y = m.label.map(LABELS.index).to_numpy()
    sess, ste = m.session.to_numpy(), mt.session.to_numpy()
    C = np.load("cache/curl_train.npy")
    w = cnn.weights(m)
    tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
    te = pd.concat([pd.read_pickle("cache/feat_test.pkl"), pd.read_pickle("cache/rm_test.pkl")], axis=1)
    cols = feature_cols(tr)
    t = lgbm.norm_by(te, cols, np.ones(len(te), bool))
    rm = t[[c for c in cols if c.startswith("rm_")]].to_numpy(float)
    P = np.load("cache/final_test_proba.npy")                    # v12/v13 pipeline probabilities
    Pa = np.zeros((len(mt), 6))
    for sd in range(seeds):
        models = group_models(X, y, w, C, sess, {GROUPS[s] for s in ste}, sd)
        for s in np.unique(ste):
            i = np.where(ste == s)[0]
            net, src = models[GROUPS[s]]
            lab = transduce.by_file(P[i], rm[i], np.full(len(i), s))
            Pa[i] += cnn.predict(adapt(net, Xte[i], lab, P[i], X[src], y[src], sd), Xte[i]) / seeds
        print(f"seed {sd} done", flush=True)
    np.save("cache/adapt_cov_test.npy", Pa)
    pred = transduce.by_file(blend([(P, 1 - W_ADAPT), (Pa, W_ADAPT)]), rm, ste)
    ss = pd.read_csv("data/sample_submission.csv")
    t["gesture"] = np.array(LABELS)[pred]
    sub = ss[["action_id"]].merge(t[["action_id", "gesture"]], on="action_id", how="left")
    assert len(sub) == 348 and sub.gesture.notna().all() and sub.action_id.is_unique
    sub.to_csv("submission_latest_adapted.csv", index=False)
    print(t.groupby("session").gesture.value_counts().unstack(fill_value=0))


if __name__ == "__main__":
    {"cv": cv, "test": test}[sys.argv[1]]()
