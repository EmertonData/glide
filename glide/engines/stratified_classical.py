from collections.abc import Hashable

import numpy as np
from numpy.typing import NDArray

from glide.core.validation import _validate_equal_lengths, _validate_has_no_nan, _validate_min_samples
from glide.engines.classical import _ClassicalMeanEngine

_StratifiedClassicalDataset = dict[Hashable, tuple[NDArray, float]]


class _StratifiedClassicalMeanEngine:
    def __init__(self) -> None:
        self._classical_engine = _ClassicalMeanEngine()

    def _preprocess(
        self, y: NDArray, groups: NDArray, stratum_weights: NDArray | None = None
    ) -> _StratifiedClassicalDataset:
        _validate_has_no_nan(groups, "groups")
        _validate_equal_lengths(y, groups, names=["y", "groups"])
        unique_strata, stratum_codes = np.unique(groups, return_inverse=True)
        if stratum_weights is None:
            stratum_weights = np.bincount(stratum_codes) / len(groups)
        not_nan_mask = ~np.isnan(y)
        stratified_dataset = {}
        for stratum_code, stratum_id in enumerate(unique_strata):
            stratum_mask = (stratum_codes == stratum_code) & not_nan_mask
            y_stratum = y[stratum_mask]
            _validate_min_samples(y_stratum, "y", stratum_id)
            stratified_dataset[stratum_id] = (y_stratum, stratum_weights[stratum_code])
        return stratified_dataset

    def _fit_tuning_parameter(self, dataset: _StratifiedClassicalDataset, *, power_tuning: bool) -> None:
        return None

    def _compute_mean_and_std(
        self, dataset: _StratifiedClassicalDataset, tuning_parameter: None
    ) -> tuple[float, float]:
        weighted_mean = 0.0
        weighted_var = 0.0
        for y_stratum, stratum_weight in dataset.values():
            mean_k, std_k = self._classical_engine._compute_mean_and_std(y_stratum, tuning_parameter)
            weighted_mean += stratum_weight * mean_k
            weighted_var += stratum_weight**2 * std_k**2
        std = np.sqrt(weighted_var)
        return weighted_mean, std
