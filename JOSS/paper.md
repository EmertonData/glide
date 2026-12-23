---
title: 'GLIDE: A Python library for prediction-powered evaluation of GenAI systems'
tags:
  - Python
  - prediction-powered inference
  - statistical inference
  - AI evaluation
  - LLM-as-judge
  - confidence intervals
  - anytime-valid inference
authors:
  - name: Grégoire Martinon
    orcid: 0009-0000-6035-460X
    corresponding: true
    affiliation: 1
  - name: Ibrahim Merad
    orcid: 0000-0003-0907-9096
    affiliation: 1
  - name: Mohammed Raki
    orcid: 0009-0008-1767-6919
    affiliation: 1
affiliations:
  - name: Emerton Data, France
    index: 1
date: 23 October 2026
bibliography: paper.bib
---

# Summary

Deciding whether a generative AI (GenAI) system behaves acceptably is a measurement problem: what fraction of answers contain hallucinations, or what fraction of an agent's trajectories are unsafe? Human expert annotation answers such questions reliably but slowly and at high cost, while the popular LLM-as-judge paradigm is cheap but yields biased proxy annotations [@NEURIPS2023_91f18a12]. Prediction-powered inference (PPI) dissolves that trade-off: it combines a small human-labeled sample (taken as ground truth) with a large pool of proxy-labeled observations into a debiased metric, whose confidence interval remains valid however poor the proxy is [@angelopoulos2023prediction; @angelopoulos2023ppiplusplus].

`GLIDE` (Generated Label Inference & Debiasing Engine) brings that literature into a unified library, specialized in risk and performance estimation of complex AI systems that produce large amounts of unstructured data, such as AI agents. Most such metrics, be they accuracy, hallucination rate or unsafe-trajectory rate, are population means estimated on samples of generated outputs. Since human annotation is scarce, their estimation borrows from survey theory, where a small sample estimates a population statistic: it requires both choosing which observations humans should label and combining the resulting ground-truth labels with proxy labels.

`GLIDE` addresses both needs and exposes multiple sampling designs and performance estimators behind a scikit-learn-style API. Every estimator returns a result object carrying the point estimate and the confidence interval. Prediction-powered estimators additionally report the effective sample size, i.e., the number of human labels a classical survey estimator would have needed to reach the same precision. Whenever the LLM-as-judge correlates with human annotators, the effective sample size translates into direct savings in human annotations.

`GLIDE` also addresses monitoring, which consists of repeated evaluations on a stream of batches, each carrying a few human labels and many proxy labels. Naively repeating an evaluation inflates the false alarm rate, so monitoring requires dedicated statistical control of multiple testing. `GLIDE` monitors return the running metric together with an anytime-valid bound (lower for a risk metric, upper for a performance metric).

The library is documented through runnable tutorials, a mathematical user guide, a scientific validation notebook for every prediction-powered estimator and for the shared monitoring logic, and several end-to-end case studies on public benchmarks.

![The evaluation workflow `GLIDE` implements. Left: prediction-powered inference debiases a cheap proxy metric using a small human-annotated control sample. Right: the resulting three-step decomposition around which the API is organized.\label{fig:workflow}](glide-workflow.png)

# Statement of need

Evaluating a deployed GenAI system under a fixed annotation budget raises several complications, each addressed by a separate strand of the literature.

- **Heterogeneous strata.** LLM-as-judge quality varies across axes known in advance: domain, language, query type. Stratified sampling tunes evaluation per stratum [@NEURIPS2024_c9fcd02e; @fogliato2024framework].
- **Small labeled sets.** Below a few dozen labels per stratum, the central-limit approximation degrades. Bootstrap intervals stay valid [@kluger2025prediction].
- **Correlated units.** For granular metrics (e.g., the proportion of hallucinated sentences), evaluation units may not be independent (think of sentences within a paragraph). Treating them as independent understates the variance, so clustered inference, which works on group means, is needed.
- **Multiple judges.** Modern evaluation stacks accumulate LLM judges of differing cost and skill. Multi-proxy aggregation weights them optimally, so an extra judge can only narrow the interval [@shan2025sada; @cowen2026multiple].
- **Judge uncertainty.** LLM judges can expose per-observation uncertainty scores that reveal where a human label pays off. Active sampling concentrates the budget there [@pmlr-v235-zrnic24a; @gligoric2025can].
- **Cost asymmetry.** Expert review costs dollars per unit, an LLM-as-judge call cents. Cost-aware sampling targets human annotations at the most promising observations under a monetary budget [@angelopoulos2025cost].
- **Continuous monitoring.** Re-estimating a metric batch after batch inevitably produces false alarms. Anytime-valid confidence sequences make peeking safe under a single budget [@podkopaev2022tracking; @waudbysmith2024time; @zhang2026prediction].

These methods share one template: a few reliable annotations combined with a large set of proxy annotations. However, they and their extensions are scattered across papers with heterogeneous notation and partial reference implementations [@song2026demystifying], some in R and some in Python, none covering more than a slice of the design space.

`GLIDE` closes that gap by treating sampling, estimation and monitoring as one consistent family.

# State of the field

`ppi_py` [@angelopoulos2023prediction] has long been the reference implementation of the PPI family. This open-source Python package covers means, generalized linear models, M-estimators, cross-prediction [@zrnic2024crossppi] and a prediction-powered bootstrap [@zrnic2024ppboot]. The remaining methods above live in single-paper repositories: `ssepy` for stratified sampling and estimation [@fogliato2024framework], `active-inference` and `confidence-driven-inference` for active designs [@pmlr-v235-zrnic24a; @gligoric2025can], `PTDBoot` for the predict-then-debias bootstrap [@kluger2025prediction], and `sada` for multi-proxy aggregation [@shan2025sada]. In R, `ipd` [@salerno2025ipd] unifies PPI, PPI++, post-prediction inference and related corrections in one wrapper for the mean, quantiles and a few regression estimands, with no stratified, clustered or multi-proxy design. Each repository is self-consistent, but has its own data conventions, no shared sampling layer and no monitoring counterpart.

Evaluation orchestration frameworks such as RAGAS [@es-etal-2024-ragas], DeepEval [@Ip_deepeval_2026], TruLens [@trulens] and Inspect [@UK_AI_Security_Institute_Inspect_AI_Framework_2024] solve the engineering problem of running an LLM-as-judge evaluation. `GLIDE` can thus consume the outputs of such pipelines, combine them with ground-truth labels, and supply the downstream rigorous statistical estimation layer.

We built a new library rather than contributing these methods upstream for two reasons.

The first is audience and scope. `ppi_py` is the reference implementation of the seminal PPI work and remains the right tool for inference on general estimands (e.g., quantiles, regression coefficients). It starts from an already-labeled set, so sampling design falls outside its scope. `GLIDE` addresses the broader community of engineers and evaluation teams, and buys that accessibility by narrowing the estimand to the mean, the workhorse of system evaluation. The narrowing also buys breadth: `ppi_py` predates most of the extensions listed above, whereas `GLIDE` brings them into one consistent framework, several of them in their first public implementation (e.g., cost-optimal sampling, anytime-valid monitoring).

The second reason follows from the first. Serving that audience requires an API that reconciles sampling, estimation and monitoring in one modular architecture. `GLIDE` provides a unified API that lets users switch easily between methods, and lets contributors add a new estimator, sampler or monitor without having to understand or modify the rest of the code base.

# Software design

`GLIDE` organizes evaluation around three sequential steps inherited from survey theory (\autoref{fig:workflow}): sampling, which selects which observations deserve a human label; annotation, which only domain experts can perform; and estimation, which combines the labels and the proxy predictions into a debiased estimate with a confidence interval. Monitoring is a fourth component that wraps per-batch estimates in an anytime-valid bound.

Two design decisions carry most of the library's behavior.

The first is the data contract: each class method takes as inputs one aligned array per collection of labels, following the conventions scikit-learn established across the data science community [@Pedregosa_Scikit-learn_Machine_Learning_2011].

The second is a middle layer of abstraction: most estimator families factor their computation into a `MeanEstimationEngine`, which an estimator calls once over the whole dataset and a monitor calls once per batch. This shared layer lets contributors readily extend an engine-based estimator into its anytime-valid monitor counterpart without reimplementing its statistics.

In terms of quality gates, every new component passes two lines of defense, run in continuous integration: unit tests with 100% code coverage and executed docstring examples, and functional tests of statistical properties (e.g., a stratified estimator on a single stratum must equal the uniform one). A third line of defense applies to prediction-powered components: a Monte Carlo validation notebook assessing statistical coverage, interval width, false-alarm and miscoverage rates.

Regarding maintenance philosophy, `scipy` [@2020SciPy-NMeth] and `numpy` [@harris2020array] are the only runtime dependencies, our dependency support windows follow SPEC 0, and releases follow semantic versioning.

# Research impact statement

The statistical framework behind the library is described in a companion methods paper presented at the ICML 2026 workshop on statistical frameworks for uncertainty in agentic systems [@martinon2026industrializing]. Three reproducible case studies in the documentation run full workflows on public benchmarks, whose proxy-labeled versions we release as documented datasets: agentic safety evaluation on R-Judge [@yuan-etal-2024-r], text-to-SQL accuracy on Spider [@yu-etal-2018-spider], and multilingual retrieval-augmented generation faithfulness on MEMERAG [@cruz-blandon-etal-2025-memerag]. Each released dataset carries the license of its upstream source.

`GLIDE` has reached practitioner and research audiences alike. It was the subject of a tutorial at PyData Amsterdam 2026 [@martinon2026pydata], was presented at Compute! Paris 2026 [@martinon2026compute], and at the AI4Good workshop at NeurIPS 2026 in Paris [@merad2026industrializing].

`GLIDE` has been developed in public since its first commit in March 2026, shipping 14 releases, and has attracted more than a hundred stars. A team of six people has contributed to the repository. It is disseminated through a monthly newsletter. Beyond the open-source community, the package has already been used in several missions delivered by Emerton Data, a consulting firm, to evaluate industrialized GenAI systems with limited human annotation budgets.

# Code availability

The package can be installed from PyPI with `pip install glide-py`. The source is on GitHub (https://github.com/EmertonData/glide).

# AI usage disclosure

Generative AI was used to develop the software, write its documentation, and prepare this manuscript, through Anthropic's Claude models (Claude Code, Claude Opus and Claude Sonnet, current generations throughout the project). Development tasks are co-designed by the tech lead with Claude Code. Developers co-implement with Claude Code, including the tutorials, user guide and validation notebooks. Each pull request is co-reviewed: Claude's code-review first, then a tech lead's review. For the manuscript, Claude was used to brainstorm, format, and audit the draft against the journal's guidelines. Every AI-assisted output, in the software and in the manuscript, was read and validated by a human author before being kept, and the authors take full responsibility for all design decisions and for the result.

# Acknowledgements

We thank Anastasios Angelopoulos, Stephen Bates, Dan Kluger and Adam Fisch for useful discussions and guidance at the beginning of the project, and for their encouragement at ICML 2026. We are grateful to Pravallika Mavilla, Guillaume D'Hérouville, Victor Woelffel and all other contributors to the repository, and to Emerton Data for its financial support of the library as an open-source project. Finally, we thank the authors of the methods and reference implementations `GLIDE` builds upon.

# References