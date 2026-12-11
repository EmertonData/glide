from unittest.mock import patch

import numpy as np
import pytest
from numpy.typing import NDArray

import glide.samplers.active as active_module
from glide.samplers import ActiveSampler


@pytest.fixture
def uncertainties() -> NDArray:
    return np.arange(1, 10) * 0.1


@pytest.fixture
def sampler() -> ActiveSampler:
    return ActiveSampler()


# --- _compute_probabilities ---


def test_compute_probabilities_warns_on_extreme_ratio(sampler):
    with pytest.warns(UserWarning, match="Extreme uncertainty ratio"):
        sampler._compute_probabilities(np.array([0.001, 1.001]), n_samples=1)


def test_compute_probabilities_no_saturation(sampler):
    pi = sampler._compute_probabilities(np.array([0.1, 1.0]), n_samples=1)
    np.testing.assert_allclose(pi, np.array([0.090909, 0.90909]), atol=1e-5)


def test_compute_probabilities_with_saturation(sampler):
    pi = sampler._compute_probabilities(np.array([0.01, 1.0, 9.0]), n_samples=2)
    np.testing.assert_allclose(pi, np.array([1 / 101, 100 / 101, 1.0]), atol=1e-5)


# --- sample ---


def test_sample_invalid_n_samples_negative(sampler, uncertainties):
    with pytest.raises(ValueError, match="'n_samples' must be strictly positive"):
        sampler.sample(uncertainties, n_samples=-1, random_seed=0)


@pytest.mark.parametrize("bad_n_samples", [0.0, True, 1.5])
def test_sample_invalid_n_samples_type(sampler, uncertainties, bad_n_samples):
    with pytest.raises(TypeError, match="'n_samples' must be an integer"):
        sampler.sample(uncertainties, n_samples=bad_n_samples, random_seed=0)


def test_sample_n_samples_exceeds_length(sampler, uncertainties):
    with pytest.raises(ValueError, match="n_samples"):
        sampler.sample(uncertainties, n_samples=len(uncertainties) + 1, random_seed=0)


def test_sample_valid_output(sampler, uncertainties):
    pi, xi = sampler.sample(uncertainties, n_samples=5, random_seed=42)
    expected_pi = np.array(
        [0.11111111, 0.22222222, 0.33333333, 0.44444444, 0.55555556, 0.66666667, 0.77777778, 0.88888889, 0.0]
    )
    np.testing.assert_allclose(pi, expected_pi, atol=1e-10)
    expected_xi = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, np.nan])
    np.testing.assert_array_equal(xi, expected_xi)


def test_sample_is_reproducible(sampler, uncertainties):
    pi1, xi1 = sampler.sample(uncertainties, n_samples=5, random_seed=42)
    pi2, xi2 = sampler.sample(uncertainties, n_samples=5, random_seed=42)
    np.testing.assert_array_equal(pi1, pi2)
    np.testing.assert_array_equal(xi1, xi2)


def test_sample_different_seeds_results_differ(sampler, uncertainties):
    pi1, xi1 = sampler.sample(uncertainties, n_samples=5, random_seed=0)
    pi2, xi2 = sampler.sample(uncertainties, n_samples=5, random_seed=1)
    np.testing.assert_array_equal(pi1, pi2)
    assert not np.array_equal(xi1, xi2)


def test_sample_delegates_to_validation(sampler, uncertainties):
    with (
        patch.object(active_module, "_validate_is_integer") as mock_validate_is_integer,
        patch.object(active_module, "_validate_strictly_positive") as mock_validate_strictly_positive,
        patch.object(active_module, "_validate_n_samples_bound") as mock_validate_n_samples_bound,
        patch.object(active_module, "_validate_uncertainties") as mock_validate_uncertainties,
    ):
        sampler.sample(uncertainties, n_samples=5, random_seed=0)

        mock_validate_is_integer.assert_called_once_with(5, "n_samples")
        mock_validate_strictly_positive.assert_called_once_with(5, "n_samples")
        mock_validate_n_samples_bound.assert_called_once_with(5, len(uncertainties))
        mock_validate_uncertainties.assert_called_once()
        np.testing.assert_array_equal(mock_validate_uncertainties.call_args[0][0], uncertainties)
