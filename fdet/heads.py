import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


class Scaler:
    def fit(self, x):
        self.mu = x.mean(0, keepdims=True)
        self.sd = x.std(0, keepdims=True) + 1e-6
        return self

    def __call__(self, x):
        return ((x - self.mu) / self.sd).astype(np.float32)


class SoftmaxHead:
    def __init__(self, l2=1e-2, max_iter=150):
        self.l2, self.max_iter = l2, max_iter

    def fit(self, x, y, k):
        torch.manual_seed(0)
        x = torch.from_numpy(x)
        y = torch.from_numpy(y).long()
        w = torch.zeros(x.shape[1], k, requires_grad=True)
        b = torch.zeros(k, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=self.max_iter, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(x @ w + b, y) + 0.5 * self.l2 * (w ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.w, self.b = w.detach().numpy(), b.detach().numpy()
        return self

    def logits(self, x):
        return x @ self.w + self.b


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(z, y):
    return float(-(z[np.arange(len(y)), y] - logsumexp(z, axis=1)).mean())


def fit_temperature(z, y):
    lt = torch.zeros(1, requires_grad=True)
    zt, yt = torch.from_numpy(z.astype(np.float32)), torch.from_numpy(y).long()
    opt = torch.optim.LBFGS([lt], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(zt / lt.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(lt.exp().item())


def ece(p, y, bins=15):
    conf = p.max(1)
    pred = p.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(out)


def brier(p, y):
    oh = np.eye(p.shape[1])[y]
    return float(((p - oh) ** 2).sum(1).mean())


def tpr_at_fpr(y_true, score, fpr_target=0.01):
    fpr, tpr, _ = roc_curve(y_true, score)
    return float(np.interp(fpr_target, fpr, tpr))


def fpr_at_tpr(y_true, score, tpr_target=0.95):
    fpr, tpr, _ = roc_curve(y_true, score)
    return float(np.interp(tpr_target, tpr, fpr))


def macro_f1(y, pred):
    return float(f1_score(y, pred, average="macro"))


class Mahalanobis:
    def __init__(self, n_components=128):
        self.nc = n_components

    def fit(self, x, y, k):
        self.pca = PCA(self.nc, random_state=0, svd_solver="randomized").fit(x)
        z = self.pca.transform(x)
        self.mu = np.stack([z[y == c].mean(0) for c in range(k)])
        centred = z - self.mu[y]
        self.prec = np.linalg.inv(LedoitWolf().fit(centred).covariance_)
        return self

    def score(self, x):
        z = self.pca.transform(x)
        d = np.stack([np.einsum("ij,jk,ik->i", z - m, self.prec, z - m) for m in self.mu], 1)
        return -d.min(1)


def energy_score(z, T=1.0):
    return T * logsumexp(z / T, axis=1)


def threshold_for_accept(score_known_val, accept=0.95):
    return float(np.quantile(score_known_val, 1 - accept))
