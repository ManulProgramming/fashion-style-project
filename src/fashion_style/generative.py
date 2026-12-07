"""Generative models (VAE and conditional GAN) plus the evaluation used in the report."""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg
from sklearn.neighbors import NearestNeighbors

from .config import SEED

DIM = 784


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loader(X, y=None, batch=128, seed=SEED):
    Xt = torch.as_tensor(X, dtype=torch.float32)
    tensors = (Xt,) if y is None else (Xt, torch.as_tensor(y, dtype=torch.long))
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*tensors),
                                       batch_size=batch, shuffle=True, generator=g)


# ---------- VAE ----------

class VAE(nn.Module):
    def __init__(self, latent=16):
        super().__init__()
        self.latent = latent
        self.enc = nn.Sequential(nn.Linear(DIM, 256), nn.ReLU(), nn.Linear(256, 2 * latent))
        self.dec = nn.Sequential(nn.Linear(latent, 256), nn.ReLU(), nn.Linear(256, DIM), nn.Sigmoid())

    def encode(self, x):
        return self.enc(x.view(-1, DIM)).chunk(2, dim=1)

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


def vae_loss(xhat, x, mu, logvar, beta=1.0):
    rec = F.binary_cross_entropy(xhat, x.view(-1, DIM), reduction="sum") / x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return rec + beta * kl, rec, kl


def train_vae(X, beta=1.0, latent=16, epochs=10, lr=1e-3, seed=SEED):
    set_seed(seed)
    model = VAE(latent)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for (xb,) in _loader(X, seed=seed):
            opt.zero_grad()
            xh, mu, lv = model(xb)
            loss, _, _ = vae_loss(xh, xb, mu, lv, beta)
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def vae_metrics(model, X):
    x = torch.as_tensor(X, dtype=torch.float32)
    mu, lv = model.encode(x)
    rec = F.mse_loss(model.decode(mu), x.view(-1, DIM)).item()
    kl = (-0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp(), dim=1)).mean().item()
    return {"test_recon_mse": rec, "test_kl": kl}


def beta_sweep(X_tr, X_te, betas=(0.5, 1.0, 4.0), seed=SEED, epochs=10):
    rows = []
    for b in betas:
        m = train_vae(X_tr, beta=b, epochs=epochs, seed=seed)
        rows.append({"beta": b, **vae_metrics(m, X_te)})
    return rows


@torch.no_grad()
def latent_means(model, X):
    mu, _ = model.encode(torch.as_tensor(X, dtype=torch.float32))
    return mu.numpy()


@torch.no_grad()
def vae_interpolate(model, x_a, x_b, steps=8):
    mu_a, _ = model.encode(torch.as_tensor(x_a[None], dtype=torch.float32))
    mu_b, _ = model.encode(torch.as_tensor(x_b[None], dtype=torch.float32))
    alphas = torch.linspace(0, 1, steps).view(-1, 1)
    return model.decode((1 - alphas) * mu_a + alphas * mu_b).numpy()


# ---------- Conditional GAN ----------

class Generator(nn.Module):
    def __init__(self, latent=64, n_classes=10):
        super().__init__()
        self.latent, self.n_classes = latent, n_classes
        self.net = nn.Sequential(nn.Linear(latent + n_classes, 256), nn.LeakyReLU(0.2),
                                 nn.Linear(256, 512), nn.LeakyReLU(0.2),
                                 nn.Linear(512, DIM), nn.Sigmoid())

    def forward(self, z, y):
        return self.net(torch.cat([z, F.one_hot(y, self.n_classes).float()], 1))


class Discriminator(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.n_classes = n_classes
        self.net = nn.Sequential(nn.Linear(DIM + n_classes, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
                                 nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Linear(256, 1))

    def forward(self, x, y):
        return self.net(torch.cat([x.view(-1, DIM), F.one_hot(y, self.n_classes).float()], 1)).squeeze(1)


def train_cgan(X, y, latent=64, epochs=20, lr=2e-4, seed=SEED):
    set_seed(seed)
    G, D = Generator(latent), Discriminator()
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for xb, yb in _loader(X, y, seed=seed):
            ones, zeros = torch.ones(len(xb)), torch.zeros(len(xb))
            fake = G(torch.randn(len(xb), latent), yb)
            optD.zero_grad()
            (bce(D(xb, yb), ones) + bce(D(fake.detach(), yb), zeros)).backward()
            optD.step()
            optG.zero_grad()
            bce(D(fake, yb), ones).backward()
            optG.step()
    return G.eval()


@torch.no_grad()
def sample_cgan(G, n_per_class=100, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(G.n_classes).repeat_interleave(n_per_class)
    z = torch.randn(len(y), G.latent, generator=g)
    return G(z, y).numpy(), y.numpy()


# ---------- Evaluation helpers ----------

class Classifier(nn.Module):
    """Small classifier used as the feature extractor and as the 'train on synthetic' test model."""

    def __init__(self, n_classes=10):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(DIM, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
        self.head = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.head(self.body(x.view(-1, DIM)))


def train_classifier(X, y, epochs=5, seed=SEED):
    set_seed(seed)
    clf = Classifier()
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    for _ in range(epochs):
        for xb, yb in _loader(X, y, seed=seed):
            opt.zero_grad()
            F.cross_entropy(clf(xb), yb).backward()
            opt.step()
    return clf.eval()


@torch.no_grad()
def predict(clf, X):
    return clf(torch.as_tensor(X, dtype=torch.float32)).argmax(1).numpy()


@torch.no_grad()
def features(clf, X):
    return clf.body(torch.as_tensor(X, dtype=torch.float32).view(-1, DIM)).numpy()


def frechet_distance(f_real, f_gen):
    """Frechet distance between Gaussians fitted to feature sets (FID-style, on classifier features)."""
    mu1, mu2 = f_real.mean(0), f_gen.mean(0)
    s1, s2 = np.cov(f_real, rowvar=False), np.cov(f_gen, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def _mean_pairwise(A, rng, m=300):
    if len(A) > m:
        A = A[rng.choice(len(A), m, replace=False)]
    sq = (A ** 2).sum(1)
    d = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * A @ A.T, 0))
    return float(d[np.triu_indices(len(A), 1)].mean())


def mode_collapse_test(clf, X_gen, y_gen, X_real, y_real, n_classes=10, seed=SEED):
    """(a) Conditional accuracy: does a request for class c produce a class-c item?
    (b) Within-class diversity relative to real data, per class. Collapse if either is severe."""
    cond_acc = float((predict(clf, X_gen) == y_gen).mean())
    rng = np.random.default_rng(seed)
    ratios = {c: _mean_pairwise(X_gen[y_gen == c], rng) /
              max(_mean_pairwise(X_real[y_real == c], rng), 1e-8) for c in range(n_classes)}
    worst = min(ratios.values())
    return {"conditional_accuracy": cond_acc, "min_class_diversity_ratio": float(worst),
            "per_class_diversity_ratio": {int(k): float(v) for k, v in ratios.items()},
            "collapsed": bool(worst < 0.5 or cond_acc < 0.5)}


def tstr_accuracy(X_gen, y_gen, X_te, y_te, seed=SEED):
    """Train on synthetic, test on real."""
    clf = train_classifier(X_gen, y_gen, seed=seed)
    return float((predict(clf, X_te) == y_te).mean())


def nn_privacy_check(X_gen, X_train, X_holdout):
    """Distance from each synthetic item to its closest training item, compared with held-out real items.
    Synthetic items much closer to training data than held-out items suggests memorisation."""
    nn_ = NearestNeighbors(n_neighbors=1).fit(X_train)
    d_gen = nn_.kneighbors(X_gen)[0].ravel()
    d_hold = nn_.kneighbors(X_holdout)[0].ravel()
    return {"median_dcr_synthetic": float(np.median(d_gen)),
            "median_dcr_holdout": float(np.median(d_hold)),
            "dcr_ratio": float(np.median(d_gen) / np.median(d_hold)),
            "share_synthetic_below_holdout_5th_pct": float((d_gen < np.percentile(d_hold, 5)).mean())}
