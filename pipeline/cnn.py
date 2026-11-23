"""1D CNN on raw windows (EMG high-passed + IMU), per-session channel scaling,
augmentation for gain / electrode-placement shifts.

python pipeline/cnn.py prep    -> build cache/raw_train.npz, cache/raw_test.npz
python pipeline/cnn.py cv      -> session-held-out OOF (saved to cache/cnn_oof.npy)
python pipeline/cnn.py test    -> fit on all train, predict test (cache/cnn_test.npy)
"""
import glob
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from features import ACC, CH, GYR, test_windows, train_windows
from common import LABELS, constrained

from features import CLEAN, FS_TRUE, denoise

L = int(__import__("os").environ.get("CROP_L", 280)) if CLEAN else 256   # CLEAN: centre 280 samples at the true 250 Hz (1.12 s)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data
IMU_INTERP = __import__("os").environ.get("IMU_INTERP", "0") == "1"   # interpolate real IMU samples
RAW_TAG = __import__("os").environ.get("RAW_TAG", "")                  # suffix for cache/raw_*.npz variants
NOTCH120 = __import__("os").environ.get("NOTCH120", "0")   # "60": extra 120 Hz notch on 60 Hz-mains files (2nd harmonic, +11 dB)
_N120 = signal.iirnotch(120, 25, 250.0)


def to_array(w, n120=False):
    X = w[CH].to_numpy(float)
    n = len(X)
    fs = FS_TRUE if CLEAN else n / max(w.t.iloc[-1] - w.t.iloc[0], 0.5)
    X = signal.detrend(X - X.mean(0), axis=0)
    if CLEAN:
        X = denoise(X)
    if n120:
        X = signal.filtfilt(*_N120, X, axis=0)
    X = signal.sosfiltfilt(signal.butter(4, 20, "high", fs=fs, output="sos"), X, axis=0)
    I = w[ACC + GYR].to_numpy(float)
    if IMU_INTERP and "imu_new" in w:   # IMU updates on ~40% of rows; others repeat the last reading
        new = w.imu_new.to_numpy() == 1
        if new.sum() >= 4:
            k = np.arange(n)
            I = np.stack([np.interp(k, k[new], I[new, j]) for j in range(I.shape[1])], 1)
    I = I - I.mean(0)
    A = np.concatenate([X, I], 1)
    if CLEAN:                       # no resampling: keep true time base, centre crop / pad
        if n < L:
            p = L - n
            A = np.pad(A, ((p // 2, p - p // 2), (0, 0)), mode="reflect")
        a = (len(A) - L) // 2
        return A[a:a + L].T.astype(np.float32)
    src = np.linspace(0, 1, n)
    dst = np.linspace(0, 1, L)
    return np.stack([np.interp(dst, src, A[:, j]) for j in range(A.shape[1])]).astype(np.float32)


def _n120(f):
    import json, os
    s = os.path.basename(f)[:-4]
    return NOTCH120 == "60" and json.load(open("cache/groups.json")).get(s) == 60


def prep():
    meta, arrs = [], []
    for f in sorted(glob.glob("cache/train/*.pkl")):
        for d in train_windows(f):
            arrs.append(to_array(d.pop("w"), _n120(f)))
            meta.append(d)
    np.savez_compressed(f"cache/raw_train{RAW_TAG}.npz", X=np.stack(arrs))
    pd.DataFrame(meta).to_pickle("cache/raw_train_meta.pkl")
    meta, arrs = [], []
    for f in sorted(glob.glob("cache/test/*.pkl")):
        for d in test_windows(f):
            arrs.append(to_array(d.pop("w"), _n120(f)))
            meta.append(d)
    np.savez_compressed(f"cache/raw_test{RAW_TAG}.npz", X=np.stack(arrs))
    pd.DataFrame(meta).to_pickle("cache/raw_test_meta.pkl")


def session_scale(X, sess, ref):
    """Divide each channel by its RMS over the session's reference windows."""
    X = X.copy()
    for s in np.unique(sess):
        i = np.where(sess == s)[0]
        r = i[ref[i]]
        sc = np.sqrt((X[r] ** 2).mean(axis=(0, 2))) + 1e-6
        X[i] /= sc[None, :, None]
    return np.clip(X, -20, 20)


def load(kind):
    X = np.load(f"cache/raw_{kind}{RAW_TAG}.npz")["X"]
    m = pd.read_pickle(f"cache/raw_{kind}_meta.pkl")
    if kind == "train":
        ref = (((m.label == "rest") & (m.offset == 0.1)) |
               ((m.label != "rest") & (m.offset == 0.8))).to_numpy()
    else:
        ref = np.ones(len(m), bool)
    X = session_scale(X, m.session.to_numpy(), ref)
    if ALIGN:
        X = euclid_align(X, m.session.to_numpy(), ref)
    return X, m, ref


ALIGN = True


def euclid_align(X, sess, ref):
    """Euclidean alignment: whiten EMG channels by the session's mean covariance."""
    X = X.copy()
    for s in np.unique(sess):
        i = np.where(sess == s)[0]
        E = X[i[ref[i]], :8].astype(np.float64)
        R = np.einsum("nct,ndt->cd", E, E) / (E.shape[0] * E.shape[2])
        w, V = np.linalg.eigh(R + 1e-6 * np.trace(R) * np.eye(8))
        Wi = (V / np.sqrt(w)) @ V.T
        X[i, :8] = np.einsum("cd,ndt->nct", Wi, X[i, :8]).astype(np.float32)
    return np.clip(X, -20, 20)


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, cin=14, w=64, ncls=6, p=0.3):
        super().__init__()
        def blk(a, b, s):
            return nn.Sequential(nn.Conv1d(a, b, 7, s, 3, bias=False), nn.BatchNorm1d(b), nn.GELU(),
                                 nn.Conv1d(b, b, 5, 1, 2, bias=False), nn.BatchNorm1d(b), nn.GELU())
        self.emg = nn.Sequential(blk(8, w, 1), blk(w, w, 2), blk(w, 2 * w, 2), blk(2 * w, 2 * w, 2))
        self.imu = nn.Sequential(blk(6, 32, 2), blk(32, 32, 2), blk(32, 64, 2))
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(4 * w + 128, 128), nn.GELU(),
                                  nn.Dropout(p), nn.Linear(128, ncls))
        # auxiliary head: predict the camera's 8 finger-curl values from the same embedding
        self.curl_head = nn.Sequential(nn.Dropout(p), nn.Linear(4 * w + 128, 64), nn.GELU(), nn.Linear(64, 8))
        self.z = None

    def forward(self, x):
        e = self.emg(x[:, :8])
        e2 = F.avg_pool1d(e * e, e.shape[-1]).squeeze(-1)          # power-like pooling
        e = torch.cat([e.mean(-1), torch.log1p(e2)], 1)
        i = self.imu(x[:, 8:])
        i = torch.cat([i.mean(-1), i.amax(-1)], 1)
        self.z = torch.cat([e, i], 1)
        return self.head(self.z)


AUG_ROT = float(__import__("os").environ.get("AUG_ROT", 0.0 if __import__("os").environ.get("ARCH") == "cov" else 0.3))  # electrode rotation prob: hurts CovNet (off), helps deep net 60 Hz


_aenv = __import__("os").environ
AUG_CG = float(_aenv.get("AUG_CG", 0.2))        # per-channel gain jitter (log-sd)
AUG_DROP = float(_aenv.get("AUG_DROP", 0.1))    # channel dropout probability
AUG_NOISE = float(_aenv.get("AUG_NOISE", 0.05)) # additive noise sd
AUG_MIX = float(_aenv.get("AUG_MIX", 0.0))      # smooth random channel-space rotation strength


def augment(x):
    B = x.shape[0]
    g = torch.exp(0.25 * torch.randn(B, 1, 1, device=x.device))
    cg = torch.exp(AUG_CG * torch.randn(B, 8, 1, device=x.device))
    x = x.clone()
    x[:, :8] = x[:, :8] * g * cg
    x[:, 8:] = x[:, 8:] * torch.exp(0.2 * torch.randn(B, 6, 1, device=x.device))
    # small cyclic electrode rotation for 30% of samples
    rot = torch.randint(-1, 2, (B,), device=x.device) * (torch.rand(B, device=x.device) < AUG_ROT)
    for r in (-1, 1):
        m = rot == r
        if m.any():
            x[m, :8] = torch.roll(x[m, :8], r, dims=1)
    sh = int(torch.randint(-16, 17, (1,)))
    x = torch.roll(x, sh, dims=2)
    if AUG_MIX > 0:   # orthogonal matrix near identity: exp of a small random skew-symmetric matrix
        A = AUG_MIX * torch.randn(B, 8, 8, device=x.device)
        Q = torch.linalg.matrix_exp(A - A.transpose(1, 2))
        x[:, :8] = torch.einsum("bij,bjt->bit", Q, x[:, :8])
    x = x + AUG_NOISE * torch.randn_like(x)
    drop = (torch.rand(B, 8, 1, device=x.device) < AUG_DROP)
    x[:, :8] = x[:, :8] * (~drop)
    return x


class ShallowNet(nn.Module):
    """ShallowConvNet-style: temporal filter bank -> spatial mixing across the 8 electrodes
    -> square -> average pool -> log (i.e. learned band-power of learned spatial filters),
    plus a small IMU branch. Different inductive bias from the deep `Net`."""
    def __init__(self, F1=40, ncls=6, p=0.5):
        super().__init__()
        self.temporal = nn.Conv2d(1, F1, (1, 25), bias=False)
        self.spatial = nn.Conv2d(F1, F1, (8, 1), bias=False)
        self.bn = nn.BatchNorm2d(F1)
        self.pool = nn.AvgPool2d((1, 75), (1, 15))
        self.imu = nn.Sequential(nn.Conv1d(6, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.GELU(),
                                 nn.Conv1d(32, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.GELU())
        self.drop = nn.Dropout(p)
        self.head = nn.LazyLinear(ncls)

    def forward(self, x):
        e = self.bn(self.spatial(self.temporal(x[:, None, :8])))
        e = torch.log(torch.clamp(self.pool(e * e), 1e-6)).flatten(1)
        i = self.imu(x[:, 8:])
        i = torch.cat([i.mean(-1), i.amax(-1)], 1)
        return self.head(self.drop(torch.cat([e, i], 1)))


def _spd_logm(C, eye_dim):
    """Matrix log of a batch of SPD matrices (trace-normalised + shrunk), returns upper triangle."""
    n = eye_dim
    I = torch.eye(n, device=C.device)
    tr = C.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)[..., None] / n
    C = 0.9 * C / (tr + 1e-6) + 0.1 * I
    C = torch.nan_to_num(0.5 * (C + C.transpose(-1, -2))).double()
    C = C + 1e-5 * torch.eye(n, device=C.device, dtype=C.dtype) * (1 + 0.01 * torch.arange(n, device=C.device))
    w, V = torch.linalg.eigh(C.cpu())                      # small batched eigh: faster/robust on CPU
    w, V = w.to(C.device), V.to(C.device)
    Lg = (V * torch.log(w.clamp_min(1e-6))[..., None, :]) @ V.transpose(-1, -2)
    iu = torch.triu_indices(n, n, device=C.device)
    return Lg.float()[..., iu[0], iu[1]]


class CovNet(nn.Module):
    """Covariance front-end (a trainable version of the Riemannian features):
    per-channel learnable FIR filter bank at the full 250 Hz rate (no early downsampling)
    -> per-band learnable spatial mixing (BiMap, init identity) -> per-band covariance
    -> matrix log (tangent space) -> MLP.  Plus log-power of 4 time slices per band/channel
    (activation dynamics) and the IMU branch.  Same aux finger-curl head as `Net`.
    Options (env): COV_BANDS=4|7, COV_NTAP, COV_TSPLIT=1 (half-window covariances),
    COV_IMU=1 (IMU 6x6 log-covariance)."""
    BAND_SETS = {"4": [(20, 45), (45, 75), (75, 115), (20, 115)],
                 "7": [(20, 35), (35, 50), (50, 65), (65, 85), (85, 105), (105, 122), (20, 122)]}

    def __init__(self, ncls=6, p=0.3):
        super().__init__()
        env = __import__("os").environ
        self.BANDS = self.BAND_SETS[env.get("COV_BANDS", "4")]
        ntap = int(env.get("COV_NTAP", 31))
        self.tsplit = env.get("COV_TSPLIT", "0") == "1"
        self.imucov = env.get("COV_IMU", "0") == "1"
        p = float(env.get("COV_P", p))
        D = int(env.get("COV_DIM", 8))                    # spatial filters per band (BiMap 8 -> D)
        self.D = D
        K = len(self.BANDS)
        self.K, self.edge = K, ntap // 2 - 3
        self.fir = nn.Conv1d(8, 8 * K, ntap, padding=ntap // 2, groups=8, bias=False)
        t = np.arange(ntap) - ntap // 2
        win = np.hamming(ntap)
        taps = []
        for lo, hi in self.BANDS:                         # windowed-sinc band-pass init
            h = (2 * hi / 250 * np.sinc(2 * hi / 250 * t) - 2 * lo / 250 * np.sinc(2 * lo / 250 * t)) * win
            taps.append(h / np.abs(np.fft.rfft(h, 512)).max())
        w0 = np.tile(np.stack(taps), (8, 1))[:, None, :]  # (8K, 1, ntap): channel-major
        self.fir.weight.data = torch.tensor(w0, dtype=torch.float32)
        W0 = torch.zeros(D, 8)
        W0[: min(D, 8), : min(D, 8)] = torch.eye(min(D, 8))
        if D > 8:
            W0[8:] = 0.1 * torch.randn(D - 8, 8)
        self.bimap = nn.Parameter(W0.repeat(K, 1, 1))
        nt = D * (D + 1) // 2
        nfeat = K * nt + K * D * 4 + (2 * K * nt if self.tsplit else 0) + (2 * 21 if self.imucov else 0)
        self.norm = nn.LayerNorm(nfeat)
        self.imu = nn.Sequential(nn.Conv1d(6, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.GELU(),
                                 nn.Conv1d(32, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.GELU(),
                                 nn.Conv1d(32, 64, 7, 2, 3), nn.BatchNorm1d(64), nn.GELU())
        d = nfeat + 128
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(d, 128), nn.GELU(), nn.Dropout(p), nn.Linear(128, ncls))
        self.curl_head = nn.Sequential(nn.Dropout(p), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 8))
        self.z = None

    def forward(self, x):
        B = x.shape[0]
        y = self.fir(x[:, :8])[..., self.edge:-self.edge]          # drop filter edges
        y = y.view(B, 8, self.K, -1).transpose(1, 2)               # (B, K, 8, T')
        y = torch.einsum("kij,bkjt->bkit", self.bimap, y)
        T = y.shape[-1] - y.shape[-1] % 4
        y = y[..., :T]
        feats = [_spd_logm(torch.einsum("bkit,bkjt->bkij", y, y) / T, self.D).flatten(1)]
        if self.tsplit:                                             # how the spatial pattern evolves
            full = feats[0]
            for h in (y[..., : T // 2], y[..., T // 2:]):
                feats.append(_spd_logm(torch.einsum("bkit,bkjt->bkij", h, h) / h.shape[-1], self.D).flatten(1) - full)
        q = y.view(B, self.K, self.D, 4, -1)                        # 4 time slices
        lp = torch.log((q ** 2).mean(-1) + 1e-6)
        feats.append((lp - lp.mean(-1, keepdim=True)).flatten(1))  # relative dynamics
        if self.imucov:                                             # tremor co-variation, raw + derivative
            I = x[:, 8:] - x[:, 8:].mean(-1, keepdim=True)
            dI = torch.diff(x[:, 8:], dim=-1)
            for Z in (I, dI):
                feats.append(_spd_logm(torch.einsum("bit,bjt->bij", Z, Z) / Z.shape[-1], 6))
        e = self.norm(torch.cat(feats, 1))
        i = self.imu(x[:, 8:])
        i = torch.cat([i.mean(-1), i.amax(-1)], 1)
        self.z = torch.cat([e, i], 1)
        return self.head(self.z)


_env = __import__("os").environ
ARCH = _env.get("ARCH", "deep")
TAG = _env.get("CNN_TAG", {"deep": "", "shallow": "2", "cov": "3"}[ARCH])   # cache file suffix
AUX = float(_env.get("AUX", 0.3))          # finger-curl auxiliary loss weight (0.3: +0.018 constrained CV)
FT_EPOCHS = int(_env.get("FT_EPOCHS", 10)) # fine-tune on same-recording-group sessions (10: 60 Hz +0.03 network-alone)
FT_LR = float(_env.get("FT_LR", 5e-4))
GROUPS = __import__("json").load(open("cache/groups.json"))
ADABN = _env.get("ADABN", "0") == "1"      # AdaBN per file: tested, hurts (-0.016) -> off


def make_net():
    net = {"shallow": ShallowNet, "cov": CovNet}.get(ARCH, Net)().to(DEV)
    if ARCH == "shallow":
        with torch.no_grad():
            net(torch.zeros(2, 14, L, device=DEV))   # materialise LazyLinear
    return net


DANN = float(_env.get("DANN", 0.0))        # domain-adversarial weight (0 = off)
MIXUP = float(_env.get("MIXUP", 0.0))       # mixup Beta(a, a) parameter (0 = off)
DANN_DOM = _env.get("DANN_DOM", "session")   # adversary predicts the "session" (person) or the "group" (50/60 Hz)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def train_model(X, y, w, epochs=None, seed=0, bs=128, C=None, init=None, lr=2e-3, dom=None, Xu=None, dom_u=None):
    """Train from scratch, or fine-tune a copy of `init` (e.g. on one recording group).
    Domain-adversarial (DANN > 0, with `dom` = integer domain of each training window and unlabelled
    windows `Xu` with domains `dom_u`): an adversary head reads the embedding net.z through a
    gradient-reversal layer and tries to tell the domains apart; the network learns to hide them."""
    epochs = epochs or int(__import__("os").environ.get("EPOCHS", 40))
    torch.manual_seed(seed); np.random.seed(seed)
    if init is None:
        net = make_net()
    else:
        import copy
        init.z = None
        net = copy.deepcopy(init)
    adv = DANN > 0 and dom is not None and Xu is not None and hasattr(net, "z")
    params = list(net.parameters())
    if adv:
        nd = int(max(dom.max(), dom_u.max())) + 1
        with torch.no_grad():
            net.eval(); net(torch.tensor(X[:2], device=DEV)); zd = net.z.shape[1]
        dhead = nn.Sequential(nn.Linear(zd, 64), nn.GELU(), nn.Linear(64, nd)).to(DEV)
        params += list(dhead.parameters())
        Xut = torch.tensor(Xu, device=DEV)
        dt = torch.tensor(dom, device=DEV).long(); dut = torch.tensor(dom_u, device=DEV).long()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    nb = int(np.ceil(len(X) / bs))
    steps = epochs * nb
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.2)
    Xt = torch.tensor(X, device=DEV); yt = torch.tensor(y, device=DEV)
    use_aux = AUX > 0 and C is not None and hasattr(net, "curl_head")
    if use_aux:
        Ct = torch.tensor(np.nan_to_num(C), device=DEV)
        Cm = torch.tensor(~np.isnan(C), device=DEV).float()
    p = torch.tensor(w / w.sum(), dtype=torch.float)
    step = 0
    for _ in range(epochs):
        net.train()
        idx = torch.multinomial(p, len(X), replacement=True).to(DEV)   # class/offset-balanced
        for b in range(0, len(X), bs):
            j = idx[b:b + bs]
            if adv:
                u = torch.randint(0, len(Xu), (len(j) // 2,), device=DEV)
                logits = net(augment(torch.cat([Xt[j], Xut[u]])))
                z = net.z
                loss = F.cross_entropy(logits[: len(j)], yt[j], label_smoothing=0.1)
                lam = DANN * (2 / (1 + np.exp(-10 * step / steps)) - 1)       # standard DANN ramp-up
                dl = dhead(_GradReverse.apply(z, lam))
                loss = loss + F.cross_entropy(dl, torch.cat([dt[j], dut[u]]))
                zs = z[: len(j)]
            elif MIXUP > 0:      # mixup: blend pairs of augmented windows and their targets
                mlam = float(np.random.beta(MIXUP, MIXUP))
                k = j[torch.randperm(len(j), device=DEV)]
                out = net(mlam * augment(Xt[j]) + (1 - mlam) * augment(Xt[k]))
                loss = (mlam * F.cross_entropy(out, yt[j], label_smoothing=0.1)
                        + (1 - mlam) * F.cross_entropy(out, yt[k], label_smoothing=0.1))
                zs = getattr(net, "z", None)
                if use_aux:
                    pc = net.curl_head(zs)
                    for wgt, jj in ((mlam, j), (1 - mlam, k)):
                        err = (pc - Ct[jj]) ** 2 * Cm[jj]
                        loss = loss + wgt * AUX * err.sum() / (Cm[jj].sum() + 1)
            else:
                loss = F.cross_entropy(net(augment(Xt[j])), yt[j], label_smoothing=0.1)
                zs = getattr(net, "z", None)
            if use_aux and not (MIXUP > 0 and not adv):
                err = (net.curl_head(zs) - Ct[j]) ** 2 * Cm[j]
                loss = loss + AUX * err.sum() / (Cm[j].sum() + 1)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            step += 1
    return net


@torch.no_grad()
def adapt_bn(net, X):
    """AdaBN: copy of `net` whose BatchNorm running stats are re-estimated on X (one file)."""
    import copy
    if hasattr(net, "z"):
        net.z = None                      # drop cached activation (not deep-copyable)
    a = copy.deepcopy(net)
    for mod in a.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats(); mod.momentum = None   # cumulative average
    a.train()
    for mod in a.modules():
        if isinstance(mod, nn.Dropout):
            mod.eval()
    Xt = torch.tensor(X, device=DEV)
    for b in range(0, len(X), 256):
        a(Xt[b:b + 256])
    a.eval()
    return a


@torch.no_grad()
def predict(net, X, sess=None, shifts=(-12, -6, 0, 6, 12)):
    """Softmax averaged over small time shifts (test-time augmentation); with ADABN,
    BatchNorm statistics are re-estimated separately for each file in `sess`."""
    if ADABN and sess is not None:
        out = np.zeros((len(X), 6), np.float32)
        for s in np.unique(sess):
            i = np.where(sess == s)[0]
            out[i] = predict(adapt_bn(net, X[i]), X[i], None, shifts)
        return out
    net.eval()
    Xt = torch.tensor(X, device=DEV)
    acc = 0
    for sh in shifts:
        out = [F.softmax(net(torch.roll(Xt[b:b + 512], sh, dims=2)), 1) for b in range(0, len(X), 512)]
        acc = acc + torch.cat(out)
    return (acc / len(shifts)).cpu().numpy()


def weights(m, sigma=0.4):
    from lgbm import sample_weights
    return sample_weights(m, sigma)


def pseudo_set(P, sess, frac=0.6):
    """Count-constrained labels, keep top `frac` per (file, class)."""
    lab = constrained(P, sess)
    conf = P[np.arange(len(P)), lab]
    keep = np.zeros(len(P), bool)
    for s in np.unique(sess):
        for k in range(6):
            i = np.where((sess == s) & (lab == k))[0]
            if len(i):
                keep[i[np.argsort(-conf[i])[: max(1, int(round(frac * len(i))))]]] = True
    return keep, lab


LAST_EMB = None   # embeddings of Xte from the first seed's model(s), filled by fit_predict


@torch.no_grad()
def embed(net, X):
    """Penultimate embedding (net.z) of each window, no augmentation."""
    net.eval()
    Xt = torch.tensor(X, device=DEV)
    out = []
    for b in range(0, len(X), 512):
        net(Xt[b:b + 512])
        out.append(net.z.float().cpu())
    return torch.cat(out).numpy()


def fit_predict(Xtr, ytr, wtr, Xte, seeds, P_prior=None, sess_te=None, Ctr=None, sess_tr=None):
    """Train `seeds` CNNs (optionally + pseudo-labelled test rows) and average predictions.
    With FT_EPOCHS > 0, each base model is fine-tuned on the training sessions of the same
    recording group (50/60 Hz mains) before predicting that group's files."""
    if P_prior is not None:
        keep, lab = pseudo_set(P_prior, sess_te)
        Xtr = np.concatenate([Xtr, Xte[keep]])
        ytr = np.concatenate([ytr, lab[keep]])
        wtr = np.concatenate([wtr, np.full(keep.sum(), wtr.mean())])
        if Ctr is not None:
            Ctr = np.concatenate([Ctr, np.full((keep.sum(), 8), np.nan, np.float32)])
        if sess_tr is not None:
            sess_tr = np.concatenate([sess_tr, sess_te[keep]])
    global LAST_EMB
    out = np.zeros((len(Xte), 6))
    dkw = {}
    if DANN > 0 and sess_tr is not None and sess_te is not None:
        # domains: every training session and every target file (unlabelled) is its own domain,
        # or just the recording group of each
        key = (lambda s: GROUPS[s]) if DANN_DOM == "group" else (lambda s: s)
        names = sorted({key(s) for s in sess_tr} | {key(s) for s in sess_te}, key=str)
        code = {n: i for i, n in enumerate(names)}
        dkw = dict(dom=np.array([code[key(s)] for s in sess_tr]), Xu=Xte,
                   dom_u=np.array([code[key(s)] for s in sess_te]))
    off = int(__import__("os").environ.get("SEED_OFFSET", 0))   # independent seed sets for repeat runs
    for s in range(seeds):
        net = train_model(Xtr, ytr, wtr, seed=s + off, C=Ctr, **dkw)
        if FT_EPOCHS and sess_tr is not None:
            gtr = np.array([GROUPS[x] for x in sess_tr]); gte = np.array([GROUPS[x] for x in sess_te])
            for g in np.unique(gte):
                k, i = gtr == g, np.where(gte == g)[0]
                ft = train_model(Xtr[k], ytr[k], wtr[k], epochs=FT_EPOCHS, seed=100 + s + off,
                                 C=None if Ctr is None else Ctr[k], init=net, lr=FT_LR)
                out[i] += predict(ft, Xte[i], sess_te[i])
                if s == 0:
                    e = embed(ft, Xte[i])
                    if LAST_EMB is None or len(LAST_EMB) != len(Xte):
                        LAST_EMB = np.zeros((len(Xte), e.shape[1]), np.float32)
                    LAST_EMB[i] = e
        else:
            out += predict(net, Xte, sess_te)
            if s == 0:
                LAST_EMB = embed(net, Xte)
    return out / seeds


def report(name, oof, y, sess, tl):
    P, yy, ss = oof[tl], y[tl], sess[tl]
    print(name, "test-like argmax", round(f1_score(yy, P.argmax(1), average="macro"), 4),
          "constrained", round(f1_score(yy, constrained(P, ss), average="macro"), 4), flush=True)


if __name__ == "__main__":
    import os
    mode = sys.argv[1]
    seeds = int(os.environ.get("CNN_SEEDS", 3))
    if mode == "prep":
        prep()
    elif mode in ("cv", "cvpseudo"):
        X, m, tl = load("train")
        y = m.label.map(LABELS.index).to_numpy()
        sess = m.session.to_numpy()
        prior = np.load("cache/final_oof.npy") if mode == "cvpseudo" else None
        C = np.load("cache/curl_train.npy")
        oof = np.zeros((len(m), 6))
        emb = None
        for k, (trn, val) in enumerate(GroupKFold(7).split(X, y, sess)):
            val = val[tl[val]]
            LAST_EMB = None
            oof[val] = fit_predict(X[trn], y[trn], weights(m.iloc[trn]), X[val], seeds,
                                   None if prior is None else prior[val], sess[val], C[trn], sess[trn])
            if emb is None:
                emb = np.zeros((len(m), LAST_EMB.shape[1]), np.float32)
            emb[val] = LAST_EMB
            print("fold", k, round(f1_score(y[val], oof[val].argmax(1), average="macro"), 4), flush=True)
        np.save(f"cache/cnn{TAG}_oof.npy" if mode == "cv" else f"cache/cnn{TAG}_pl_oof.npy", oof)
        np.save(f"cache/cnn{TAG}_emb_oof.npy", emb)
        report(mode, oof, y, sess, tl)
    elif mode in ("test", "testpseudo"):
        X, m, _ = load("train")
        Xte, mt, _ = load("test")
        y = m.label.map(LABELS.index).to_numpy()
        prior = np.load("cache/final_test_proba.npy") if mode == "testpseudo" else None
        P = fit_predict(X, y, weights(m), Xte, seeds, prior, mt.session.to_numpy(),
                        np.load("cache/curl_train.npy"), m.session.to_numpy())
        np.save(f"cache/cnn{TAG}_test.npy" if mode == "test" else f"cache/cnn{TAG}_pl_test.npy", P)
        np.save(f"cache/cnn{TAG}_emb_test.npy", LAST_EMB)
        print("saved", mode, P.shape)
