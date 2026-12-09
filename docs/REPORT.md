# Fashion Without a Designer: Report

Every value in {{double braces}} is filled from `results/results.json` by the pipeline. Do not type numbers by hand.

## 1. Problem
An online shop wants to find style groups in its catalogue and generate new design ideas. The thesis to defend is that a generator's creativity is interpolation inside its training set.

## 2. Data
Fashion-MNIST: 70,000 public greyscale images, 10 classes. A seeded subsample of {{config.n_samples}} items is used, with an 80/20 stratified split. The data has no demographic attributes.

## 3. Methods
- Stage 1, clustering: PCA to 50 components. KMeans and Ward clustering. k chosen by elbow, silhouette and Davies-Bouldin, which gave {{k_selection.chosen}}. Stability is the mean ARI over 20 bootstrap resamples. t-SNE perplexity is swept over 5, 30 and 50.
- Stage 2, generative: a VAE (latent 16) with beta sweep, and a conditional GAN (latent 64). Evaluation uses a Frechet distance on classifier features, train-on-synthetic/test-on-real accuracy, mode-collapse checks and a nearest-neighbour privacy check.
- Stage 3, bias: a constructed tone attribute. Equal-opportunity and demographic-parity gaps with 95% bootstrap intervals, an intersectional table, a proxy check on ink coverage, and a reweighting trade-off curve.
- Stage 4, MLOps: FastAPI service, Pydantic validation, Docker, CI, PSI and KS drift simulation, rollback plan in the README.

All stochastic results are reported as mean ± standard deviation over 5 seeds.

## 4. Results with uncertainty
- Clustering. Silhouette {{silhouette.kmeans}} for KMeans. Stability ARI {{stability_kmeans.ari_mean}} ± {{stability_kmeans.ari_std}}.
- Null model. Real silhouette {{null_model.real_silhouette_mean}} against null {{null_model.null_silhouette_mean}}. Verdict: {{null_model.verdict}}. If the verdict is "indistinguishable from null", say so plainly: the clusters look good but do not prove structure.
- t-SNE. Silhouette and agreement with PCA clusters at each perplexity are in `tsne_perplexity`. Describe how the picture changes with perplexity.
- Generative. Frechet {{generative.cgan.frechet.mean}} ± {{generative.cgan.frechet.std}}. Train-on-synthetic accuracy {{generative.cgan.tstr_accuracy.mean}} against train-on-real {{generative.cgan.trtr_accuracy.mean}}. Conditional accuracy and diversity ratio are in `mode_collapse`. Privacy DCR ratio {{generative.cgan.privacy.dcr_ratio.mean}}.
- Fairness. Equal-opportunity gap {{fairness.equal_opportunity_gap_light_minus_dark.point}} with 95% CI {{fairness.equal_opportunity_gap_light_minus_dark.ci95}}. Demographic-parity gap {{fairness.demographic_parity_gap_light_minus_dark.point}} with CI {{fairness.demographic_parity_gap_light_minus_dark.ci95}}.

## 5. Limitations
Greyscale 28x28 images with no colour or fit. The tone attribute is constructed and tells us nothing about real people. A single dataset and small models mean the results will not transfer to catalogue photos without repeating every stage on that data.

## 6. Stage 5 case study: artists and Getty Images against Stability AI
Artists filed a class action against Stability AI and other companies in the US in 2023 (Andersen v. Stability AI, N.D. Cal.). They argue that training image generators on copyrighted work without permission infringes their rights. Getty Images brought proceedings against Stability AI in the UK and in the US, arguing that its photographs were copied for training and that generated images carry its watermarks.

Status: these cases were still developing when this report was prepared, and the positions above may be out of date. Check current filings and judgments before the report is submitted.

Tie to our results: a generator that reproduces its training items (privacy DCR ratio well below 1) or collapses onto a few styles (low diversity ratio) raises the same questions these cases ask. Our generator's privacy and diversity numbers are {{generative.cgan.privacy.dcr_ratio.mean}} and {{generative.cgan.mode_collapse.min_class_diversity_ratio.mean}}. Explain what these numbers would mean if the training data were copyrighted photographs rather than public greyscale images.

## 7. Essay: My project in 2030
Foundation models will probably be the default starting point for this kind of work by 2030. A shop like ours would fine-tune a large general model on its own catalogue rather than train a small VAE from scratch. The question this project answers still holds in that world: whether generated designs are new, or interpolations inside the data the model was trained on. Our results suggest they mostly are the latter, so the thesis would still need testing against the larger models of 2030.

Regulation will shape where and how models like this run. Copyright disputes like those in Section 6 may push data sourcing toward licensed or synthetic data, which makes provenance records as important as accuracy. Rules on automated decisions and transparency will require the kind of model card and drift monitoring this repository already includes.

Edge AI will move style recommendation onto phones and in-store devices, where the 784-pixel input and the small PCA and KMeans model are cheap to run. That also means fewer central logs, so drift monitoring has to work on sampled, aggregated statistics such as PSI and KS.

Explainability should be routine. The tone and intersectional audits here are a first step. In 2030 I would expect a shop to show, for each recommendation, which catalogue items drove it, and to test whether recommendations differ by group. The honest answer is that this project explains its clusters through class composition only, and that is a limitation I would fix first.
