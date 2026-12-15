# Changelog 📋

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Next release]

### ✨ Added
- "Getting help" section in `README.md` and `CONTRIBUTING.md` pointing to [GitHub Discussions](https://github.com/EmertonData/glide/discussions).

### 🔄 Changed
- Documentation is built in GitHub Actions and published with Read the Docs direct upload: the scientific validation pages of the PTD estimators now display their figures, tables and printed values.
- Documentation of the proxy convention of prediction-powered estimators and of the validation scope of the monitors.
- Dropped Python 3.12 support. Minimum supported versions now follow SPEC 0: Python 3.13, `numpy>=2.3.0` and `scipy>=1.16.0`.

### 🐛 Fixed

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad

## [0.13.0] – 2026-11-20

### ✨ Added
- Drift monitoring on actively sampled data streams, where human labels are drawn with known, non-uniform probabilities (e.g. with `ActiveSampler`): `AsymptoticActivePPRM` (human labels combined with proxy predictions) and `AsymptoticIPWClassicalRM` (labels only, using inverse probability weighting), plus a new tutorial and user guide sections.
- `generate_batched_binary_dataset_with_oracle_sampling` simulator: a stream of binary datasets with oracle uncertainty scores, one per batch, with per-batch parameters to inject a drift in actively sampled data.

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad

## [0.12.0] – 2026-10-30

### ✨ Added
- Drift monitoring on stratified data streams: `AsymptoticStratifiedPPRM` (human labels combined with proxy predictions) and `AsymptoticStratifiedClassicalRM` (labels only), the synthetic dataset generator `generate_batched_stratified_binary_dataset` (a production stream as successive batches, each independently partitioned into strata), and a new tutorial.
- Drift monitoring on clustered data streams: `AsymptoticClusteredPPRM` (human labels combined with proxy predictions) and `AsymptoticClusteredClassicalRM` (labels only), the synthetic dataset generator `generate_batched_clustered_binary_dataset` (a production stream as successive batches, each independently partitioned into clusters), and a new tutorial.

### 🔄 Changed
- Renamed the `pi` parameter of `ASIMeanEstimator.estimate` and `IPWPTDMeanEstimator.estimate` to `sampling_probability`, consistent with `IPWClassicalMeanEstimator.estimate`. Callers passing `pi=` by keyword must update; positional calls are unaffected.
- `StratifiedClassicalMeanEstimator` now weights strata by their share of all rows by default, labeled or not (previously, only labeled rows were counted).
- `UniformSampler.sample` now takes `y_proxy` instead of `n_total`, consistent with the other samplers.

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad, @pravallikamavilla

## [0.11.0] – 2026-09-18

### ✨ Added
- `AsymptoticMultiPPRM`: a new anytime-valid drift monitor that combines human labels with multiple proxy predictors (plus a matching synthetic dataset generator, `generate_stratified_multi_binary_dataset`, for testing it).
- Interactive prediction-powered inference (PPI) simulator on the landing page, letting visitors explore the method interactively.
- New user guide sections covering the classical baseline estimators.
- New RAG answer faithfulness (MEMERAG) case study in the documentation.

### 🔄 Changed
- Renamed `AsymptoticClassicalMeanMonitor` to `AsymptoticClassicalRM`, and removed the older `EmpiricalPPRM` and `EmpiricalClassicalMeanMonitor` monitors along with their underlying confidence sequence, in favor of the newer asymptotic monitors.
- Simplified the drift monitors' `detect` methods by removing the `metric_lower_bound` and `metric_upper_bound` parameters.
- Renamed the `n_total` parameter to `n_samples` across dataset generators for consistency.
- Reorganized the tutorials: split into `estimators/` and `monitors/` subfolders, and added a monitoring section to the tutorials overview.

### 🐛 Fixed
- Fixed a color inconsistency in the landing page PPI simulator sliders.

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad, @pravallikamavilla

## [0.10.0] – 2026-07-27

### ✨ Added
- `MultiPTDMeanEstimator`: generalizes `PTDMeanEstimator` to combine multiple proxy predictors via a bootstrap-tuned weight vector.
- `AsymptoticPPRM` and `AsymptoticClassicalMeanMonitor`, new drift monitors (prediction-powered and label-only) built on `AsymptoticConfidenceSequence`, an anytime-valid confidence sequence whose width scales with the known standard errors of per-batch estimates.

### 🔄 Changed
- Renamed `PPIMeanMonitor` to `EmpiricalPPRM` and `ClassicalMeanMonitor` to `EmpiricalClassicalMeanMonitor` for consistency with the new asymptotic monitors.
- `ConfidenceSequence` is now a concrete base class instead of a structural protocol.

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad

## [0.9.0] – 2026-07-16

### ✨ Added
- Drift monitoring: `glide.monitors` module with `ClassicalMeanMonitor` and `PPIMeanMonitor`, detecting drift of a metric across batches of labeled and proxy-labeled production data.
- `glide.confidence_sequences` module with the `ConfidenceSequence` protocol and `EmpiricalBernsteinConfidenceSequence`, an anytime-valid empirical-Bernstein confidence sequence powering the drift monitors.
- `glide.mean_monitoring_results` module with `MeanMonitoringResult`, `ClassicalMeanMonitoringResult` and `PredictionPoweredMeanMonitoringResult`: result objects for drift-monitoring procedures over batched datasets.
- GitHub Pages landing page at [emertondata.github.io/glide](https://emertondata.github.io/glide).

### 🔄 Changed
- Reorganized deep dive docs into a `Case Studies` section and a `Scientific Validation` section with `Estimators` and `Monitors` subsections.

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad

## [0.8.0] – 2026-06-26

### ✨ Added
- `MultiPPIMeanEstimator` for prediction-powered inference with multiple proxy models, with `generate_multi_binary_dataset` for generating matching synthetic datasets.
- `ClusteredPTDMeanEstimator`: cluster-robust Predict-Then-Debias estimator for clustered data.
- Spider Text-to-SQL case study in the documentation.

### 🔄 Changed
- Renamed cluster estimators and sampler for naming consistency: `ClusterPPIMeanEstimator` → `ClusteredPPIMeanEstimator`, `ClusterClassicalMeanEstimator` → `ClusteredClassicalMeanEstimator`, `UniformClusterSampler` → `UniformClusteredSampler`.
- Updated the estimator decision tree and tutorials to cover Multi-PPI++ for multiple proxy sources.

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad

## [0.7.0] – 2026-06-12

### ✨ Added
- Cluster-level inference support: `ClusterPPIMeanEstimator`, `ClusterClassicalMeanEstimator`, `UniformClusterSampler`, and `generate_clustered_binary_dataset` for end-to-end prediction-powered inference on clustered data.
- Diagrams in the README and user guide illustrating prediction-powered inference and GLIDE's three-step workflow.

### 🔄 Changed
- `generate_gaussian_dataset` now accepts `n_total` instead of `n_labeled` and `n_unlabeled`.
- Renamed sampler parameters for clarity: `budget` → `n_samples` in `UniformSampler`, `StratifiedSampler`, and `ActiveSampler`; `budget` → `max_cost` in `CostOptimalSampler` and `CostOptimalRandomSampler`.

### 🐛 Fixed
- Fixed broken quickstart link in README.

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad

## [0.6.0] – 2026-06-01

### ✨ Added
- `scientific_validation.md` deep-dive page covering shared validation methodology
- `CostOptimalSampler` for uncertainty-based cost-optimal annotation strategy

### 🔄 Changed
- Centralised input validation logic into `glide.core.validation`
- Deep-dive validation notebooks use shared utilities from `glide.scientific_validation`
- Binary dataset generators now take `n_total` instead of `n_labeled` + `n_unlabeled`, and return fully populated oracle arrays.
- Improved `ActiveSampler` to compute probabilities that always sum to the budget.

### 🐛 Fixed
- Fixed effective sample size computation to use the correct classical baseline for each sampling design
- Invalid inputs/outputs in `StratifiedSampler` with no raised errors

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad, @mraki-ed

## [0.5.0] – 2026-05-18

### ✨ Added
- `simulate_annotation` for simulating annotation in the simulation lifecycle
- `UniformSampler` for uniform random sampling
- `IPWPTDMeanEstimator` for inverse probability weighted PTD mean estimation
- `CostOptimalRandomSampler` for cost-optimal annotation strategy
- `StratifiedPTDMeanEstimator` stratified extension of `PTDMeanEstimator`

### 🔄 Changed
- Moved `glide.core.mean_inference_result` to `glide.mean_inference_results` and removed `glide.core`
- "Which estimator to choose" decision tree updated with samplers
- `StratifiedSampler` now returns sampling indicators only
- Refactored `glide.core.simulated_datasets` into dedicated `glide.simulators` module with separate files for each generator function
- Replaced "semi-supervised" with "prediction-powered" everywhere in the docs and code

### 🐛 Fixed
- Handling of NaN values in `StratifiedClassicalMeanEstimator`

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad, @mraki-ed

---

## [0.4.0] – 2026-04-20

### ✨ Added
- Examples section in the documentation
- Section on which estimator to use in the user guide
- `PTDMeanEstimator` for mean estimation with Predict-Then-Debias (bootstrap)
- `BootStrapConfidenceInterval` and `ConfidenceInterval` Protocol
- `IPWClassicalMeanEstimator` for inverse probability weighted classical mean estimation
- `StratifiedClassicalMeanEstimator` for Stratified classical mean estimation
- `StratifiedSampler` for optimal per-stratum annotation budget allocation with Neyman and proportional strategies
- Tutorial for Stratified PPI
- Tutorial for ASI
- Code of conduct
- Issue templates
- Doctest for `glide.io.to_json`

### 🔄 Changed
- Removed dataset container object `Dataset`
- Improved efficiency of `BootstrapConfidenceInterval.test_null_hypothesis()` from O(n) to O(log n) using binary search on sorted bootstrap samples
- Refactored ASI to use numpy arrays only
- Refactored stratified PPI to accept numpy arrays as input
- Restructured "User guide" into three pages "Evaluation Workflow", "Samplers" and "Estimators"
- Logo
- `CONTRIBUTING.md` now explains how to setup pre-commits
- Image in the user guide explaining the control sample

### 🐛 Fixed
- CI for notebooks execution

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @imerad, @mraki-ed

---

## [0.3.0] – 2026-04-03

### ✨ Added
- Section about Stratified PPI into user guide
- Stratified PPI scientific validation notebook
- `StratifiedPPIMeanEstimator` for Stratified PPI-based mean estimation
- Section about ASI into user guide
- ASI scientific validation notebook
- `ActiveSampler` in `glide/samplers/` for uncertainty-proportional active sampling
- `generate_binary_dataset_with_oracle_sampling` function to simulate ASI-like data
- `generate_stratified_binary_dataset` function for generating synthetic stratified binary-label datasets
- Overload for the __getitem__ method for Dataset to support `int`, `slice`, `str`, and `list[str]` keys

### 🔄 Changed
- Raise exception in `PPIMeanEstimator` and `ASIMeanEstimator` when the proxy is constant
- `generate_binary_dataset` now outputs a tuple of labeled/unlabeled dataset
- User guide table of contents and structure
- Getting started section with improved structure
- PPI tutorial improved readability

### 🐛 Fixed
- Useless `EstimatorProtocol` removed

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @gherouville-ed, @imerad, @mraki-ed, @awolf-ed, @iben-ed, @msoro-ed

---

## [0.2.0] – 2026-03-19

### ✨ Added
- `ASIMeanEstimator` for Active Statistical Inference-based mean estimation
- `ClassicalMeanEstimator` as a standard baseline estimator
- Power-tuning support (`λ`) to `PPIMeanEstimator` for narrower confidence intervals
- `to_json()` method on inference result objects for easy serialisation
- Quickstart guide to the documentation

### 🔄 Changed
- Refactored `InferenceResult` into dedicated result objects with clearer structure
- Switched documentation layout to full-page width for better readability

### 🐛 Fixed
- Fixed broken badge links in the README

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @gherouville-ed, @imerad, @mraki-ed, @vwoelffel-ed

---

## [0.1.1] – 2026-03-12

### ✨ Added
- Implemented `PPIMeanEstimator` — the core Prediction-Powered Inference estimator for mean estimation
- Added synthetic dataset generators, including binary data generation, for testing and examples
- Set up MkDocs-based documentation with Read the Docs deployment
- Added a code-quality CI workflow covering linting, type checking, and coverage reporting
- Set up CI/CD pipelines for automated TestPyPI and PyPI publishing
- Added Apache 2.0 licence

### 💛 Contributors
Thank you to everyone who contributed to this release: @gmartinon-ed, @gherouville-ed, @mraki-ed, @vwoelffel-ed, @imerad