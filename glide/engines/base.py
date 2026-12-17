from collections.abc import Callable
from typing import Protocol, TypeVar

DatasetT = TypeVar("DatasetT")
TuningParameterT = TypeVar("TuningParameterT")


class MeanEstimationEngine(Protocol[DatasetT, TuningParameterT]):
    """Structural contract an engine must satisfy to back an estimator or a monitor."""

    _preprocess: Callable[..., DatasetT]

    def _fit_tuning_parameter(self, dataset: DatasetT, *, power_tuning: bool) -> TuningParameterT: ...

    def _compute_mean_and_std(self, dataset: DatasetT, tuning_parameter: TuningParameterT) -> tuple[float, float]: ...
