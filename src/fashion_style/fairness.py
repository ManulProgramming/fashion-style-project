"""Fairness audit: a constructed tone attribute, group metrics with bootstrap 95% intervals,
intersectional cells, a proxy check and a reweighting trade-off curve.

Fashion-MNIST has no demographic attributes, so the protected attribute is a constructed
'tone' group (light or dark garment, by mean intensity). The model card states this limit.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .config import N_CI_BOOTSTRAP, SEED


def tone_group(X):
    m = X.reshape(len(X), -1).mean(1)
    return np.where(m > np.median(m), "light", "dark")


def ink_coverage(X):
    """Candidate proxy: share of pixels with visible ink."""
    return (X.reshape(len(X), -1) > 0.1).mean(1)


def tpr_by_group(y_true, y_pred, groups, g):
    m = (groups == g) & (y_true == 1)
    return float((y_pred[m] == 1).mean()) if m.any() else float("nan")


def equal_opportunity_gap(y_true, y_pred, groups, a="light", b="dark"):
    return tpr_by_group(y_true, y_pred, groups, a) - tpr_by_group(y_true, y_pred, groups, b)


def demographic_parity_gap(y_pred, groups, a="light", b="dark"):
    return float((y_pred[groups == a] == 1).mean() - (y_pred[groups == b] == 1).mean())


def bootstrap_ci(metric, y_true, y_pred, groups, n_boot=N_CI_BOOTSTRAP, seed=SEED, alpha=0.05):
    rng = np.random.default_rng(seed)
    n, vals = len(y_true), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        v = metric(y_true[i], y_pred[i], groups[i])
        if np.isfinite(v):
            vals.append(v)
    vals = np.asarray(vals)
    return {"point": float(metric(y_true, y_pred, groups)),
            "ci95": [float(np.percentile(vals, 100 * alpha / 2)),
                     float(np.percentile(vals, 100 * (1 - alpha / 2)))],
            "n_valid": int(len(vals))}


def intersectional_table(y_true, y_pred, groups, families, min_n=30):
    rows = []
    for fam in np.unique(families):
        for tone in ("light", "dark"):
            m = (families == fam) & (groups == tone)
            n = int(m.sum())
            rows.append({"family": str(fam), "tone": tone, "n": n,
                         "accuracy": float((y_true[m] == y_pred[m]).mean()) if n >= min_n else None,
                         "reliable": bool(n >= min_n)})
    return rows


def proxy_auc(feature, groups):
    """AUC of predicting the protected group from one candidate feature alone."""
    return float(roc_auc_score((groups == "light").astype(int), feature))


def group_weights(groups, lam):
    """Inverse-frequency weights raised to lam (0 = none, 1 = full), normalised to mean 1."""
    vals, counts = np.unique(groups, return_counts=True)
    inv = {v: (len(groups) / c) ** lam for v, c in zip(vals, counts)}
    w = np.array([inv[g] for g in groups])
    return w / w.mean()


def tradeoff_curve(F_tr, y_tr, g_tr, F_te, y_te, g_te, lambdas=(0.0, 0.25, 0.5, 0.75, 1.0), seed=SEED):
    rows = []
    for lam in lambdas:
        clf = LogisticRegression(max_iter=2000, random_state=seed)
        clf.fit(F_tr, y_tr, sample_weight=group_weights(g_tr, lam))
        pred = clf.predict(F_te)
        rows.append({"lambda": float(lam), "accuracy": float((pred == y_te).mean()),
                     "abs_equal_opportunity_gap": abs(equal_opportunity_gap(y_te, pred, g_te))})
    return rows
