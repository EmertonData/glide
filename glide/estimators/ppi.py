from math import floor

from numpy.typing import NDArray

from glide.confidence_intervals import CLTConfidenceInterval
from glide.core.validation import _validate_non_constant
from glide.engines.classical import ClassicalMeanEngine
from glide.engines.ppi import PPIMeanEngine
from glide.mean_inference_results import PredictionPoweredMeanInferenceResult


class PPIMeanEstimator:
    """Estimator for population mean using Prediction-Powered Inference (PPI).

    This class implements the PPI method which combines a small set of labeled samples
    with a large set of unlabeled samples whose labels are approximated by a proxy model.
    The method provides consistent estimates even when the proxy is imperfect. An optional
    power-tuning mode (enabled by default) applies the optimal weight λ from PPI++,
    ensuring the confidence interval is never wider than the one obtained without the proxy.

    References
    ----------
    Angelopoulos, Anastasios N., Stephen Bates, Clara Fannjiang, Michael I. Jordan, and Tijana
    Zrnic. "Prediction-powered inference." Science 382, no. 6671 (2023): 669-674.

    Angelopoulos, Anastasios N., John C. Duchi, and Tijana Zrnic. "PPI++: Efficient
    prediction-powered inference." arXiv preprint arXiv:2311.01453 (2023).

    Examples
    --------
    >>> import numpy as np
    >>> from glide.estimators import PPIMeanEstimator
    >>> y_true = np.array([5.0, 6.0, np.nan, np.nan])
    >>> y_proxy = np.array([4.9, 6.1, 5.2, 6.1])
    >>> estimator = PPIMeanEstimator()
    >>> result = estimator.estimate(y_true, y_proxy)
    >>> print(result)
    Metric: Metric
    Point Estimate: 5.618
    Confidence Interval (95%): [4.923, 6.312]
    Estimator : PPIMeanEstimator
    n_true: 2
    n_proxy: 4
    Effective Sample Size: 3
    """

    def __init__(self) -> None:
        self._engine = PPIMeanEngine()
        self._classical_engine = ClassicalMeanEngine()

    def estimate(
        self,
        y_true: NDArray,
        y_proxy: NDArray,
        metric_name: str = "Metric",
        confidence_level: float = 0.95,
        *,
        power_tuning: bool = True,
    ) -> PredictionPoweredMeanInferenceResult:
        """Estimate the population mean using Prediction-Powered Inference (PPI).

        Combines a small set of labeled samples with a large set of unlabeled samples whose
        labels are approximated by a proxy (e.g. a pretrained model). The rectifier
        ``mean(y_true) - λ·mean(y_proxy_labeled)`` corrects the bias of the proxy, yielding
        a consistent estimate even when the proxy is imperfect.

        The weight λ scales the contribution of the proxy: λ = 0 relies only on ``y_true``, and
        λ = 1 is the standard PPI estimate that leverages both ``y_true`` and ``y_proxy`` with equal weights.
        When ``power_tuning=True`` (default), the optimal λ is computed via the PPI++
        closed-form formula to minimise the confidence interval width. When
        ``power_tuning=False``, λ = 1 and the estimator reduces to the classic PPI estimator.

        Parameters
        ----------
        y_true : NDArray
            Array of labeled observations, shape ``(n_samples,)``.
            Labeled entries are finite; unlabeled entries are ``np.nan``.
        y_proxy : NDArray
            Array of proxy predictions, shape ``(n_samples,)``.
            Must be fully populated (no NaN). Must have nonzero variance when
            ``power_tuning=True``.
        metric_name : str, optional
            Human-readable label for the metric. Defaults to ``"Metric"``.
        confidence_level : float, optional
            Target coverage for the confidence interval, e.g. ``0.95``
            for a 95 % CI. Defaults to ``0.95``.
        power_tuning : bool, optional
            If ``True`` (default), compute the optimal λ via the PPI++ formula
            to minimise CI width. If ``False``, use λ = 1 (classic PPI).

        Returns
        -------
        PredictionPoweredMeanInferenceResult
            Contains the CLT-based confidence interval, the metric name,
            the estimator name (``"PPIMeanEstimator"``), and the counts
            ``n_true`` (labeled observations) and ``n_proxy`` (all observations
            with a proxy prediction).

        Raises
        ------
        ValueError
            - If ``y_true`` and ``y_proxy`` have different lengths.
            - If any proxy value is NaN.
            - If proxy values are constant (with ``power_tuning=True``).
            - If labeled ``y_true`` values are constant.
            - If there are fewer than 2 labeled or fewer than 2 unlabeled samples.
            - If ``confidence_level`` is not in ``(0, 1)``.

        Notes
        -----
        The rectifier uses the proxy of the labeled rows only and the proxy mean uses the proxy of
        the unlabeled rows only; ``n_proxy`` nevertheless counts all rows because, with ``power_tuning=True``,
        the proxy variance used to tune λ is pooled over all of them. The tuned λ normalises the label-proxy covariance
        by ``n_true - 1`` and is not clipped to ``[0, 1]``.
        """
        ppi_dataset = self._engine._preprocess(y_true, y_proxy)
        y_true_labeled, _, y_proxy_unlabeled = ppi_dataset
        _validate_non_constant(y_true_labeled, "'y_true' labeled values are constant.")

        tuning_parameter = self._engine._fit_tuning_parameter(ppi_dataset, power_tuning=power_tuning)
        mean, std = self._engine._compute_mean_and_std(ppi_dataset, tuning_parameter)
        confidence_interval = CLTConfidenceInterval(
            mean=mean,
            std=std,
            confidence_level=confidence_level,
        )

        _, classical_std = self._classical_engine._compute_mean_and_std(y_true_labeled, None)
        n_labeled, n_unlabeled = len(y_true_labeled), len(y_proxy_unlabeled)
        effective_sample_size = floor(n_labeled * classical_std**2 / std**2)

        result = PredictionPoweredMeanInferenceResult(
            confidence_interval=confidence_interval,
            metric_name=metric_name,
            estimator_name=self.__class__.__name__,
            n_true=n_labeled,
            n_proxy=n_labeled + n_unlabeled,
            effective_sample_size=effective_sample_size,
        )
        return result
