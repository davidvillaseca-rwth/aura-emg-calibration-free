"""Within-file prototype EM (transductive step, no labels).

Each test file is one recording of one person: 30 rest windows plus 6 of each gesture. Windows of the
same gesture from the same person sit close together in Riemannian covariance space (nearest-neighbour
label purity 0.87 inside a session, vs 0.82 for the model's own predictions). So inside each file we
alternate:
  1. class prototypes = mean (PCA-reduced) tangent vector of the windows currently assigned to the class
  2. reassign under the protocol counts with cost = -log P_model - beta * log-likelihood(prototypes)
Validated on held-out sessions (experiments/prototypes.py): +0.013 macro F1 over v11.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from common import LABELS

DIMS, BETA, ITERS = 10, 0.8, 10


def counts_for(n):
    prior = np.array([0.1 if l != "rest" else 0.5 for l in LABELS])
    c = np.floor(prior * n).astype(int)
    for k in np.argsort(-(prior * n - c))[: n - c.sum()]:
        c[k] += 1
    return c


def _assign(cost, counts):
    slots = np.repeat(np.arange(len(counts)), counts)
    r, c = linear_sum_assignment(cost[:, slots])
    out = np.empty(len(cost), int)
    out[r] = slots[c]
    return out


def proto_em(P, Z, dims=DIMS, beta=BETA, iters=ITERS, shrink=0.5):
    """P: model probabilities (n, 6) for one file; Z: that file's rm_* tangent features (n, d)."""
    Z = np.nan_to_num((Z - Z.mean(0)) / (Z.std(0) + 1e-9))
    U, s, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    Z = U[:, :dims] * s[:dims]
    Z /= Z.std(0) + 1e-9
    logP = np.log(P + 1e-9)
    counts = counts_for(len(P))
    lab = _assign(-logP, counts)
    for _ in range(iters):
        mu = np.stack([Z[lab == k].mean(0) if (lab == k).any() else Z.mean(0) for k in range(len(counts))])
        var = shrink * (Z - mu[lab]).var(0) + (1 - shrink)
        ll = -0.5 * (((Z[:, None] - mu[None]) ** 2) / var).sum(-1)
        new = _assign(-(logP + beta * ll), counts)
        if (new == lab).all():
            break
        lab = new
    return lab


# v13: majority vote over several settings (experiments/proto_ens.py: +0.002 macro F1 over the single
# v12 setting, better in 3 of 28 held-out sessions and worse in none).
VOTE_SETTINGS = [(8, 0.6), (10, 0.8), (10, 1.2), (12, 0.8), (12, 1.2)]


def vote(P, Z, settings=VOTE_SETTINGS):
    V = np.zeros_like(P)
    for dims, beta in settings:
        V[np.arange(len(P)), proto_em(P, Z, dims, beta)] += 1
    V /= len(settings)
    return _assign(-(np.log(V + 1e-3) + 0.1 * np.log(P + 1e-9)), counts_for(len(P)))


# v14: prototype strength per recording group. 50 Hz files have tighter clusters and gain from
# stronger prototypes (x1.5: +0.0026 per session, better in 3 of 21, worse in none); 60 Hz files are
# hurt by it (x1.5: -0.015), so they keep x1.
GROUP_STRENGTH = {50: 1.5, 60: 1.0}


def by_file(P, Z, files, voting=True, groups=None):
    out = np.zeros(len(P), int)
    for f in np.unique(files):
        i = np.where(files == f)[0]
        k = GROUP_STRENGTH.get(groups[f], 1.0) if groups else 1.0
        if voting:
            out[i] = vote(P[i], Z[i], [(dm, b * k) for dm, b in VOTE_SETTINGS])
        else:
            out[i] = proto_em(P[i], Z[i], beta=BETA * k)
    return out
