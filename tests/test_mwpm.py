
"""Tests for MWPM and the shared simulation interface."""

import numpy as np
import pytest

pytest.importorskip("pymatching")

from mwpm_decoder import MWPMDecoder
from simulation import SurfaceCodeSimulator
from union_find_decoder import UnionFindDecoder


@pytest.mark.parametrize("distance", [3, 5, 7])
def test_mwpm_geometry_matches_union_find(distance):
    uf = UnionFindDecoder(distance)
    mwpm = MWPMDecoder(distance)

    assert np.array_equal(mwpm.H_X, uf.H_X)
    assert np.array_equal(mwpm.H_Z, uf.H_Z)
    assert np.array_equal(mwpm.logical_x, uf.logical_x)
    assert np.array_equal(mwpm.logical_z, uf.logical_z)


@pytest.mark.parametrize("distance", [3, 5, 7])
def test_mwpm_corrects_single_qubit_paulis(distance):
    decoder = MWPMDecoder(distance)
    simulator = SurfaceCodeSimulator(
        distance, decoder=decoder
    )

    n = decoder.n_physical_qubits

    for qubit in range(n):
        for x_component, z_component in (
            (1, 0), (0, 1), (1, 1)
        ):
            error_x = np.zeros(n, dtype=np.uint8)
            error_z = np.zeros(n, dtype=np.uint8)

            error_x[qubit] = x_component
            error_z[qubit] = z_component

            result = simulator.run_errors(error_x, error_z)
            assert not result["logical_failure"]


def test_mwpm_recovery_reproduces_syndrome():
    decoder = MWPMDecoder(5)
    rng = np.random.default_rng(42)
    n = decoder.n_physical_qubits

    error_x = rng.integers(0, 2, n, dtype=np.uint8)
    error_z = rng.integers(0, 2, n, dtype=np.uint8)

    syndrome_x = (decoder.H_X @ error_z) & 1
    syndrome_z = (decoder.H_Z @ error_x) & 1

    recovery_x, recovery_z = decoder.decode_pauli(
        syndrome_x, syndrome_z
    )

    assert np.array_equal(
        (decoder.H_Z @ recovery_x) & 1,
        syndrome_z,
    )
    assert np.array_equal(
        (decoder.H_X @ recovery_z) & 1,
        syndrome_x,
    )


@pytest.mark.parametrize(
    "noise_model", ["depolarizing", "independent"]
)
def test_both_noise_models_at_zero_probability(noise_model):
    simulator = SurfaceCodeSimulator(
        3, seed=123, noise_model=noise_model
    )

    result = simulator.run_round(0.0)

    assert not result["logical_failure"]
    assert not result["syndrome_x"].any()
    assert not result["syndrome_z"].any()


def test_simulator_accepts_both_decoders():
    decoders = [
        UnionFindDecoder(3),
        MWPMDecoder(3),
    ]

    for decoder in decoders:
        simulator = SurfaceCodeSimulator(
            3, seed=7, decoder=decoder
        )
        result = simulator.run_round(0.1)
        assert isinstance(result["logical_failure"], bool)


def test_same_errors_can_be_decoded_by_both():
    rng = np.random.default_rng(19)
    uf = SurfaceCodeSimulator(
        5, decoder=UnionFindDecoder(5)
    )
    mwpm = SurfaceCodeSimulator(
        5, decoder=MWPMDecoder(5)
    )

    for _ in range(30):
        error_x = rng.integers(0, 2, 25, dtype=np.uint8)
        error_z = rng.integers(0, 2, 25, dtype=np.uint8)

        uf_result = uf.run_errors(error_x, error_z)
        mwpm_result = mwpm.run_errors(error_x, error_z)

        assert isinstance(uf_result["logical_failure"], bool)
        assert isinstance(mwpm_result["logical_failure"], bool)


def test_invalid_noise_model_is_rejected():
    with pytest.raises(ValueError):
        SurfaceCodeSimulator(3, noise_model="unknown")
