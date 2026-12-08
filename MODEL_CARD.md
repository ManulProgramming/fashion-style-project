# Model Card: Fashion Style Recommender v1.0.0

Numbers below are filled from `results/results.json` after running the pipeline. Nothing here is typed by hand.

## Model details
- Style groups: PCA (50 components) then KMeans. k is chosen by the silhouette criterion; elbow and Davies-Bouldin are reported alongside.
- Generative models for design ideas: VAE (latent 16) with a beta sweep, and a conditional GAN (latent 64).
- Audit classifier: a small MLP on pixels, used for the fairness and generative evaluations.
- Served by FastAPI: `/predict` returns a style group; `/health` reports status.
- Owner, licence and contact: to be filled in by the team.

## Intended use
Discovering style groups in a catalogue and suggesting items from the same group. Research and demonstration use.

## Out-of-scope use
Pricing, hiring, credit or any decision about a person. Profiling customers. Use on real product photos without re-running every stage on that data.

## Training data
Fashion-MNIST (Xiao et al., 2017): public, 70,000 greyscale 28x28 images in 10 classes. The pipeline uses a seeded subsample and an 80/20 stratified split. The data has no demographic attributes.

## Metrics
Fill from `results.json` (mean and standard deviation over 5 seeds where stochastic):
- Silhouette and ARI stability: `silhouette`, `stability_kmeans`, `stability_agglomerative`.
- Null-model verdict: `null_model`.
- VAE reconstruction and beta sweep: `generative.vae.test_recon_mse`, `beta_sweep`.
- Generator quality: `generative.cgan.frechet`.
- Train-on-synthetic, test-on-real: `generative.cgan.tstr_accuracy` against `generative.cgan.trtr_accuracy`.
- Mode collapse: `generative.cgan.mode_collapse.*`.
- Privacy: `generative.cgan.privacy.dcr_ratio`.

## Fairness
- Protected attribute: a constructed tone group (light or dark garment, by median mean intensity). It is not a real demographic attribute.
- Metrics: equal-opportunity gap and demographic-parity gap for the footwear decision, each with a 95% bootstrap interval (`fairness`).
- Intersectional cells: family by tone, with cells under 30 items marked unreliable (`fairness.intersectional_family_tone`).
- Proxy: ink coverage is checked as a proxy for the tone group (`fairness.proxy_auc_ink_coverage_for_tone`).
- Mitigation: inverse-frequency reweighting. Its accuracy versus gap trade-off is in `mitigation_tradeoff`. The chosen operating point must be stated in the report.

## Generative risks
- Mode collapse is tested by conditional accuracy and per-class diversity against real data.
- Memorisation is tested by distance to the nearest training item, compared with held-out items. A ratio well below 1 is a warning sign.

## Limitations
- Greyscale 28x28 images. Colour, fabric and fit are not represented.
- The tone attribute is constructed, so fairness findings describe this constructed attribute only and cannot be generalised to people.
- Results come from one dataset and a small set of models.

## Monitoring and rollback
Drift alerts use PSI above 0.2 or KS p below 0.01, for 3 consecutive batches. The rollback steps are in the README.

## Change log
- 1.0.0: initial release from the pipeline run recorded in `results/results.json`.
