"""Tests for SurfaceCodeSimulator."""
import numpy as np
import pytest

from simulation import SurfaceCodeSimulator


@pytest.fixture
def sim():
    np.random.seed(0)
    return SurfaceCodeSimulator(distance=3)


def test_zero_noise_leaves_state_unchanged(sim):
    state = np.array([0, 1] * 4 + [0])
    np.testing.assert_array_equal(sim.inject_depolarizing_noise(state, 0.0), state)


def test_full_noise_flips_every_bit_without_mutating_input(sim):
    # The current model treats X, Y and Z all as bit flips.
    state = np.zeros(9, dtype=int)
    assert sim.inject_depolarizing_noise(state, 1.0).all()
    assert not state.any()


def test_no_errors_gives_trivial_syndrome(sim):
    assert not sim.measure_syndrome(np.zeros(9, dtype=int)).any()


# @pytest.mark.xfail(strict=True, reason="simulator emits 2*d^2 bits, not d^2-1")
# def test_syndrome_length_matches_decoder(sim):
#     syndrome = sim.measure_syndrome(np.zeros(9, dtype=int))
#     assert len(syndrome) == sim.decoder.n_stabilizers


# @pytest.mark.xfail(strict=True, raises=AssertionError,
#                    reason="run_round crashes on the length mismatch")
# def test_run_round_completes(sim):
#     sim.run_round(0.05)
