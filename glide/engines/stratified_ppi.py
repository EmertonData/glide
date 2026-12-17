from collections.abc import Hashable

import numpy as np
from numpy.typing import NDArray

from glide.engines.ppi_core import _compute_mean_estimate, _compute_std_estimate, _compute_tuning_parameter
from glide.engines.stratified_core import _preprocess
from glide.engines.stratified_core import _StratifiedDataset as _StratifiedPPIDataset

_StratifiedTuningParameter = dict[Hashable, float]


class _StratifiedPPIMeanEngine:
    def _preprocess(self, y_true: NDArray, y_proxy: NDArray, groups: NDArray) -> _StratifiedPPIDataset:
        return _preprocess(y_true, y_proxy, groups)

    def _fit_tuning_parameter(
        self, dataset: _StratifiedPPIDataset, *, power_tuning: bool
    ) -> _StratifiedTuningParameter:
        tuning_parameter = {}
        for stratum_id, (y_true, y_proxy_labeled, y_proxy_unlabeled) in dataset.items():
            try:
                tuning_parameter[stratum_id] = _compute_tuning_parameter(
                    y_true, y_proxy_labeled, y_proxy_unlabeled, power_tuning=power_tuning
                )
            except ValueError as error:
                raise ValueError(f"{error} (stratum '{stratum_id}').") from error
        return tuning_parameter

    def _compute_mean_and_std(
        self, dataset: _StratifiedPPIDataset, tuning_parameter: _StratifiedTuningParameter
    ) -> tuple[float, float]:
        stratum_sizes = {
            stratum_id: len(y_true) + len(y_proxy_unlabeled)
            for stratum_id, (y_true, _, y_proxy_unlabeled) in dataset.items()
        }
        n_samples = sum(stratum_sizes.values())

        weighted_mean = 0.0
        weighted_var = 0.0
        for stratum_id, (y_true, y_proxy_labeled, y_proxy_unlabeled) in dataset.items():
            lambda_k = tuning_parameter.get(stratum_id, 1.0)
            mean_k = _compute_mean_estimate(y_true, y_proxy_labeled, y_proxy_unlabeled, lambda_k)
            std_k = _compute_std_estimate(y_true, y_proxy_labeled, y_proxy_unlabeled, lambda_k)
            w_k = stratum_sizes[stratum_id] / n_samples
            weighted_mean += w_k * mean_k
            weighted_var += w_k**2 * std_k**2

        std = np.sqrt(weighted_var)
        return weighted_mean, std
