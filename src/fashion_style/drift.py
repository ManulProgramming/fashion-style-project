"""Drift monitoring: Population Stability Index (PSI), two-sample KS test, and a simulated brightness shift."""
import numpy as np
from scipy.stats import ks_2samp


def psi(expected, actual, bins=10, eps=1e-6):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks(expected, actual):
    r = ks_2samp(expected, actual)
    return {"ks_stat": float(r.statistic), "p_value": float(r.pvalue)}


def simulate_drift(X_ref, X_eval, shifts=(0.0, 0.02, 0.05, 0.1, 0.2), psi_alert=0.2, alpha=0.01):
    """Monitor mean intensity per image while brightness is shifted by increasing amounts."""
    ref = X_ref.mean(axis=1)
    rows = []
    for s in shifts:
        cur = np.clip(X_eval + s, 0, 1).mean(axis=1)
        p, k = psi(ref, cur), ks(ref, cur)
        rows.append({"shift": float(s), "psi": p, **k,
                     "alert": bool(p > psi_alert or k["p_value"] < alpha)})
    return rows
