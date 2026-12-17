from numpy.typing import NDArray

from glide.engines.clustered_core import _ClusteredDataset as _ClusteredPPIDataset
from glide.engines.clustered_core import _preprocess
from glide.engines.ppi import _PPIMeanEngine


class _ClusteredPPIMeanEngine:
    def __init__(self) -> None:
        self._ppi_engine = _PPIMeanEngine()

    def _preprocess(self, y_true: NDArray, y_proxy: NDArray, clusters: NDArray) -> _ClusteredPPIDataset:
        return _preprocess(y_true, y_proxy, clusters)

    def _fit_tuning_parameter(self, dataset: _ClusteredPPIDataset, *, power_tuning: bool) -> float:
        return self._ppi_engine._fit_tuning_parameter(dataset, power_tuning=power_tuning)

    def _compute_mean_and_std(self, dataset: _ClusteredPPIDataset, tuning_parameter: float) -> tuple[float, float]:
        mean, std = self._ppi_engine._compute_mean_and_std(dataset, tuning_parameter)
        return mean, std
