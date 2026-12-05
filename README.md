# Fashion Without a Designer (Generative Style)

An online shop wants to discover style groups in its catalogue and generate new design ideas.
This repository uses Fashion-MNIST (public, 70k greyscale product images, 10 classes) as the catalogue.

## What is in here

| Stage | Where | What it does |
|---|---|---|
| 1 Clustering | `src/fashion_style/clustering.py` | PCA, KMeans and Ward clustering, k chosen by elbow/silhouette/Davies-Bouldin, bootstrap ARI stability (20 resamples), t-SNE perplexity sweep, Gaussian null-model trap |
| 2 Generative | `src/fashion_style/generative.py` | VAE with beta sweep, latent plot, interpolation; conditional GAN; mode-collapse test, Frechet distance on classifier features, train-on-synthetic/test-on-real, nearest-neighbour privacy check |
| 3 Bias | `src/fashion_style/fairness.py`, `MODEL_CARD.md` | Equal-opportunity and demographic-parity gaps with 95% bootstrap intervals, intersectional cells, proxy check, reweighting trade-off curve |
| 4 MLOps | `src/fashion_style/api.py`, `drift.py`, `Dockerfile`, `.github/workflows/ci.yml` | FastAPI `/predict` and `/health` with Pydantic validation, PSI and KS drift simulation, Docker, CI (lint, test, build), MLflow logging |
| 5 Case study | `docs/REPORT.md` | Stage 5 case study and the essay "My project in 2030" |

## Reproducing every number

Every number in the report comes from `results/results.json`, written by one command with fixed seeds (`SEED=42`).
Results that depend on randomness are reported as mean and standard deviation over 5 runs (`SEED..SEED+4`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # 17 tests, offline (synthetic data, no download)
PYTHONPATH=src python -m fashion_style.pipeline --n-samples 10000 --cluster-n 5000 --gen-runs 5 --epochs 10
```

The first pipeline run downloads Fashion-MNIST through OpenML and caches it in `data/`.
The pipeline writes `results/results.json`, `results/latent_space.png`, `results/interpolation.npy`,
`models/style_model.joblib` and an MLflow run under `mlruns/`.

A quick smoke run without downloading anything:

```bash
PYTHONPATH=src python -m fashion_style.pipeline --synthetic --n-samples 800 --cluster-n 500 --gen-runs 2 --epochs 1
```

## Serving the style recommender

```bash
PYTHONPATH=src uvicorn fashion_style.api:app --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d "{\"pixels\": $(python -c 'print([0.0]*784)')}"
```

`/predict` takes 784 pixel values in [0, 1] and returns the style group (cluster) and the distance to its centroid.
Recommendations are the other catalogue items in the same style group.

With Docker (run the pipeline first, so the model artifact exists):

```bash
docker build -t fashion-style .
docker run -p 8000:8000 fashion-style
```

## Rollback plan

Model artifacts are versioned by `MODEL_VERSION` (in `api.py`) and by the Docker image tag (the git SHA in CI).

1. Trigger. Drift monitoring raises an alert when PSI > 0.2 or the KS test gives p < 0.01 on the mean-intensity feature, for 3 consecutive daily batches. The same triggers apply if `/predict` error rate exceeds 2% over 15 minutes.
2. Stop the bad version. `docker stop <container>`.
3. Roll back the image. `docker run -p 8000:8000 fashion-style:<previous-git-sha>`. Each CI build pushes an image tagged with its SHA, so the previous one is still available.
4. Or roll back the artifact only. Point `MODEL_PATH` at the previous `style_model.joblib` and restart. `GET /health` reports `model_artifact_present` and `model_version`.
5. Verify. `curl /health` returns `"status": "ok"`, and a fixed smoke-test image gets the same cluster id as before the incident.
6. Record. Note the alert, the version restored and the time in the model card's change log.

## Data and ethics

- Only public data is used (Fashion-MNIST, OpenML). Nothing about customers is stored.
- Fashion-MNIST has no demographic attributes. The fairness audit therefore uses a constructed "tone" attribute (light or dark garment) and states this limit in `MODEL_CARD.md`.

## Limitations

Images are 28x28 greyscale, so colour, fabric and fit are invisible. Results on Fashion-MNIST do not transfer to real catalogue photos without re-running every stage on that data.
