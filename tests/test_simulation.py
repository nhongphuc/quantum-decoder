"""Tests for the CSS-aware, code-capacity surface-code simulator."""

import numpy as np
import pytest

from simulation import SurfaceCodeSimulator


def test_zero_noise_produces_no_errors_or_logical_failure():
    simulator = SurfaceCodeSimulator(distance=3, seed=11)
    error_x, error_z = simulator.sample_depolarizing_errors(0.0)
    assert not error_x.any()
    assert not error_z.any()
    result = simulator.run_round(0.0)
    assert not result["syndrome_x"].any()
    assert not result["syndrome_z"].any()
    assert not result["logical_failure"]


def test_depolarizing_noise_samples_only_valid_pauli_masks():
    simulator = SurfaceCodeSimulator(distance=3, seed=7)
    error_x, error_z = simulator.sample_depolarizing_errors(1.0)
    assert error_x.shape == (9,)
    assert error_z.shape == (9,)
    assert np.all(error_x | error_z)
    assert set(np.unique(error_x)) <= {0, 1}
    assert set(np.unique(error_z)) <= {0, 1}


def test_run_round_reports_real_css_syndromes_and_recoveries():
    simulator = SurfaceCodeSimulator(distance=5, seed=123)
    decoder = simulator.decoder
    result = simulator.run_round(0.12)
    assert result["syndrome_x"].shape == (decoder.n_x_stabilizers,)
    assert result["syndrome_z"].shape == (decoder.n_z_stabilizers,)
    assert result["recovery_x"].shape == (decoder.n_physical_qubits,)
    assert result["recovery_z"].shape == (decoder.n_physical_qubits,)
    assert isinstance(result["logical_failure"], bool)


def test_benchmark_returns_one_rate_per_probability():
    simulator = SurfaceCodeSimulator(distance=3, seed=5)
    rates = simulator.benchmark_threshold([0.0, 0.1], rounds_per_point=10)
    assert rates.shape == (2,)
    assert rates[0] == 0.0
    assert np.all((0.0 <= rates) & (rates <= 1.0))


@pytest.mark.parametrize("probability", [-0.1, 1.1, np.nan, np.inf])
def test_noise_probability_must_be_valid(probability):
    simulator = SurfaceCodeSimulator(distance=3, seed=1)
    with pytest.raises(ValueError):
        simulator.sample_depolarizing_errors(probability)


def test_benchmark_rejects_non_positive_round_count():
    simulator = SurfaceCodeSimulator(distance=3, seed=1)
    with pytest.raises(ValueError):
        simulator.benchmark_threshold([0.1], rounds_per_point=0)
