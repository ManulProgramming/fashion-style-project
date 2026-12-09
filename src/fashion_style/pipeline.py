"""Reproduce every number in the report:

    PYTHONPATH=src python -m fashion_style.pipeline --n-samples 10000 --gen-runs 5 --epochs 10

Writes results/results.json, results/latent_space.png, results/interpolation.npy,
models/style_model.joblib and, if mlflow is installed, an MLflow run under mlruns/.
"""
import argparse
import json

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from . import clustering as C
from . import drift as D
from . import fairness as F
from . import generative as G
from .config import CLASS_NAMES, FAMILY_OF_CLASS, MODEL_PATH, N_RUNS, RESULTS_DIR, ROOT, SEED
from .data import load_fashion_mnist, make_synthetic, train_test_split_fixed

FOOTWEAR = [5, 7, 9]


def mean_std(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "runs": len(a)}


def _leaves(d, prefix=""):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from _leaves(v, key + ".")
        elif isinstance(v, (int, float, bool)):
            yield key, float(v)


def aggregate(rows):
    buckets = {}
    for row in rows:
        for k, v in _leaves(row):
            buckets.setdefault(k, []).append(v)
    return {k: mean_std(v) for k, v in buckets.items()}


def _jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


def run(args):
    if args.synthetic:
        X, y = make_synthetic(args.n_samples, seed=SEED)
    else:
        X, y = load_fashion_mnist(args.n_samples, seed=SEED)
    Xtr, Xte, ytr, yte = train_test_split_fixed(X, y, seed=SEED)
    out = {"config": vars(args)}

    # Stage 1: clustering on PCA features
    pca = PCA(n_components=50, random_state=SEED).fit(Xtr)
    Ztr = pca.transform(Xtr)
    n = min(args.cluster_n, len(Ztr))
    Zc, yc = Ztr[:n], ytr[:n]
    k_info = C.choose_k(Zc)
    k = k_info["chosen"]["silhouette"]
    km_labels = C.kmeans_labels(Zc, k)
    ag_labels = C.agglomerative_labels(Zc, k)
    out["k_selection"], out["k_chosen"] = k_info, k
    out["silhouette"] = {"kmeans": C.silhouette(Zc, km_labels), "agglomerative": C.silhouette(Zc, ag_labels)}
    out["stability_kmeans"] = C.bootstrap_stability(Zc, km_labels, lambda Z: C.kmeans_labels(Z, k))
    out["stability_agglomerative"] = C.bootstrap_stability(Zc, ag_labels, lambda Z: C.agglomerative_labels(Z, k))
    out["null_model"] = C.null_model_check(Zc, k, n_runs=N_RUNS)
    out["profiles"] = [dict(p, description=C.describe_profile(p))
                       for p in C.cluster_profiles(km_labels, yc, CLASS_NAMES)]
    sub = min(2000, n)
    out["tsne_perplexity"] = {}
    for p, E in C.tsne_perplexity_sweep(Zc[:sub]).items():
        lab = C.kmeans_labels(E, k)
        out["tsne_perplexity"][str(p)] = {
            "silhouette": C.silhouette(E, lab),
            "ari_vs_pca_clusters": float(adjusted_rand_score(km_labels[:sub], lab))}

    # Stage 2: generative models, repeated over seeds
    rows = []
    for r in range(args.gen_runs):
        s = SEED + r
        vae = G.train_vae(Xtr, epochs=args.epochs, seed=s)
        gen = G.train_cgan(Xtr, ytr, epochs=args.epochs, seed=s)
        Xg, yg = G.sample_cgan(gen, n_per_class=args.n_per_class, seed=s)
        clf = G.train_classifier(Xtr, ytr, seed=s)
        rows.append({
            "vae": G.vae_metrics(vae, Xte),
            "cgan": {
                "frechet": G.frechet_distance(G.features(clf, Xte), G.features(clf, Xg)),
                "tstr_accuracy": G.tstr_accuracy(Xg, yg, Xte, yte, seed=s),
                "trtr_accuracy": float((G.predict(clf, Xte) == yte).mean()),
                "mode_collapse": G.mode_collapse_test(clf, Xg, yg, Xtr, ytr, seed=s),
                "privacy": G.nn_privacy_check(Xg, Xtr, Xte),
            },
        })
    out["generative"] = aggregate(rows)
    out["generative_per_run"] = rows
    out["beta_sweep"] = G.beta_sweep(Xtr, Xte, epochs=args.epochs, seed=SEED)

    vae = G.train_vae(Xtr, epochs=args.epochs, seed=SEED)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    z2 = PCA(2, random_state=SEED).fit_transform(G.latent_means(vae, Xte))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(z2[:, 0], z2[:, 1], c=yte, cmap="tab10", s=4)
    ax.set_title("VAE latent space (PCA of mu), colour = class")
    fig.savefig(RESULTS_DIR / "latent_space.png", dpi=120)
    a = 0
    b = int(np.argmax(yte != yte[0]))
    np.save(RESULTS_DIR / "interpolation.npy", G.vae_interpolate(vae, Xte[a], Xte[b]))
    out["interpolation"] = {"from": CLASS_NAMES[yte[a]], "to": CLASS_NAMES[yte[b]]}

    # Stage 3: fairness on the real test set
    clf = G.train_classifier(Xtr, ytr, seed=SEED)
    fam_te = np.isin(yte, FOOTWEAR).astype(int)
    fam_tr = np.isin(ytr, FOOTWEAR).astype(int)
    fam_pred = np.isin(G.predict(clf, Xte), FOOTWEAR).astype(int)
    tone_te = F.tone_group(Xte)
    families = np.array([FAMILY_OF_CLASS[int(c)] for c in yte])
    out["fairness"] = {
        "footwear_accuracy": float((fam_pred == fam_te).mean()),
        "equal_opportunity_gap_light_minus_dark": F.bootstrap_ci(F.equal_opportunity_gap, fam_te, fam_pred, tone_te),
        "demographic_parity_gap_light_minus_dark": F.bootstrap_ci(
            lambda yt, yp, g: F.demographic_parity_gap(yp, g), fam_te, fam_pred, tone_te),
        "proxy_auc_ink_coverage_for_tone": F.proxy_auc(F.ink_coverage(Xte), tone_te),
        "intersectional_family_tone": F.intersectional_table(fam_te, fam_pred, tone_te, families),
    }
    Ftr, Fte = pca.transform(Xtr), pca.transform(Xte)
    out["mitigation_tradeoff"] = F.tradeoff_curve(Ftr, fam_tr, F.tone_group(Xtr), Fte, fam_te, tone_te)

    # Stage 4: drift simulation and the serving artifact
    out["drift"] = D.simulate_drift(Xtr, Xte)
    serving_km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Zc)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pca": pca, "kmeans": serving_km, "version": "1.0.0"}, MODEL_PATH)

    with open(RESULTS_DIR / "results.json", "w") as f:
        json.dump(out, f, indent=2, default=_jsonable)
    log_mlflow(out, args.n_samples)
    print(f"wrote {RESULTS_DIR / 'results.json'}")


def log_mlflow(out, n_samples):
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri(f"file:{ROOT / 'mlruns'}")
    with mlflow.start_run(run_name="pipeline"):
        mlflow.log_params({"n_samples": n_samples, "seed": SEED, "k": out["k_chosen"]})
        mlflow.log_metric("kmeans_ari_mean", out["stability_kmeans"]["ari_mean"])
        mlflow.log_artifact(str(RESULTS_DIR / "results.json"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-samples", type=int, default=10000)
    p.add_argument("--cluster-n", type=int, default=5000)
    p.add_argument("--gen-runs", type=int, default=N_RUNS)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--n-per-class", type=int, default=200)
    p.add_argument("--synthetic", action="store_true", help="offline smoke run on synthetic data")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
