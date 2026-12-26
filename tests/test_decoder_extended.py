from itertools import combinations, product

import numpy as np
import pytest

from union_find_decoder import UnionFindDecoder


def gf2_row_space_contains(matrix, vector):
    augmented = np.vstack([matrix, np.asarray(vector, dtype=np.uint8)])
    return UnionFindDecoder._gf2_rank(augmented) == UnionFindDecoder._gf2_rank(matrix)


@pytest.mark.parametrize("distance", [3, 5, 7, np.int64(5)])
def test_code_parameters_and_css_geometry(distance):
    decoder = UnionFindDecoder(distance)
    expected = (distance**2 - 1) // 2
    assert decoder.n_physical_qubits == distance**2
    assert decoder.n_x_stabilizers == expected
    assert decoder.n_z_stabilizers == expected
    assert decoder.n_stabilizers == distance**2 - 1
    assert decoder.H_X.shape == (expected, distance**2)
    assert decoder.H_Z.shape == (expected, distance**2)
    assert not np.any((decoder.H_X @ decoder.H_Z.T) & 1)
    assert UnionFindDecoder._gf2_rank(decoder.H_X) == expected
    assert UnionFindDecoder._gf2_rank(decoder.H_Z) == expected
    assert set(np.unique(decoder.H_X.sum(axis=1))) <= {2, 4}
    assert set(np.unique(decoder.H_Z.sum(axis=1))) <= {2, 4}
    assert set(np.unique(decoder.H_X.sum(axis=0))) <= {1, 2}
    assert set(np.unique(decoder.H_Z.sum(axis=0))) <= {1, 2}


@pytest.mark.parametrize("distance", [-3, 0, 1, 2, 4])
def test_rejects_invalid_distance(distance):
    with pytest.raises(ValueError):
        UnionFindDecoder(distance)


@pytest.mark.parametrize("distance", [3.0, "3", None, True])
def test_rejects_non_integer_distance(distance):
    with pytest.raises(TypeError):
        UnionFindDecoder(distance)


def test_logical_operators_have_distance_d_and_anticommute():
    decoder = UnionFindDecoder(5)
    assert np.count_nonzero(decoder.logical_x) == decoder.distance
    assert np.count_nonzero(decoder.logical_z) == decoder.distance
    assert not np.any((decoder.H_Z @ decoder.logical_x) & 1)
    assert not np.any((decoder.H_X @ decoder.logical_z) & 1)
    assert int(np.dot(decoder.logical_x, decoder.logical_z) % 2) == 1
    assert not gf2_row_space_contains(decoder.H_X, decoder.logical_x)
    assert not gf2_row_space_contains(decoder.H_Z, decoder.logical_z)


def test_single_defect_is_corrected():
    decoder = UnionFindDecoder(3)
    syndrome_x = np.zeros(decoder.n_x_stabilizers, dtype=np.uint8)
    syndrome_x[0] = 1
    recovery_z = decoder.decode_z(syndrome_x)
    assert recovery_z.any()
    np.testing.assert_array_equal((decoder.H_X @ recovery_z) & 1, syndrome_x)


def test_distant_pair_is_corrected():
    decoder = UnionFindDecoder(3)
    syndrome_x = np.zeros(decoder.n_x_stabilizers, dtype=np.uint8)
    syndrome_x[[0, 3]] = 1
    recovery_z = decoder.decode_z(syndrome_x)
    assert recovery_z.any()
    np.testing.assert_array_equal((decoder.H_X @ recovery_z) & 1, syndrome_x)


@pytest.mark.parametrize("distance", [3, 5, 7, 9])
def test_random_syndromes_have_exact_recovery(distance):
    decoder = UnionFindDecoder(distance)
    rng = np.random.default_rng(1234)
    for _ in range(100):
        syndrome_x = rng.integers(0, 2, decoder.n_x_stabilizers, dtype=np.uint8)
        syndrome_z = rng.integers(0, 2, decoder.n_z_stabilizers, dtype=np.uint8)
        recovery_x, recovery_z = decoder.decode_pauli(syndrome_x, syndrome_z)
        np.testing.assert_array_equal((decoder.H_X @ recovery_z) & 1, syndrome_x)
        np.testing.assert_array_equal((decoder.H_Z @ recovery_x) & 1, syndrome_z)
        assert recovery_x.shape == (distance**2,)
        assert recovery_z.shape == (distance**2,)
        assert set(np.unique(recovery_x)) <= {0, 1}
        assert set(np.unique(recovery_z)) <= {0, 1}


def test_decode_does_not_modify_inputs():
    decoder = UnionFindDecoder(5)
    syndrome_x = np.zeros(decoder.n_x_stabilizers, dtype=np.uint8)
    syndrome_z = np.zeros(decoder.n_z_stabilizers, dtype=np.uint8)
    syndrome_x[[0, 2, 7]] = 1
    syndrome_z[[1, 4]] = 1
    original_x = syndrome_x.copy()
    original_z = syndrome_z.copy()
    decoder.decode_pauli(syndrome_x, syndrome_z)
    np.testing.assert_array_equal(syndrome_x, original_x)
    np.testing.assert_array_equal(syndrome_z, original_z)


@pytest.mark.parametrize("dtype", [bool, float, np.uint8])
def test_syndrome_dtype_does_not_matter(dtype):
    decoder = UnionFindDecoder(5)
    syndrome = np.zeros(decoder.n_x_stabilizers, dtype=np.uint8)
    syndrome[[0, 3]] = 1
    np.testing.assert_array_equal(
        decoder.decode_z(syndrome.astype(dtype)), decoder.decode_z(syndrome)
    )


@pytest.mark.parametrize("bad", [[0, 2, 0, 0], [0, -1, 0, 0], [0.5, 0, 0, 0]])
def test_rejects_non_binary_syndromes(bad):
    decoder = UnionFindDecoder(3)
    with pytest.raises(ValueError):
        decoder.decode_z(bad)


def test_rejects_wrong_syndrome_shape_or_length():
    decoder = UnionFindDecoder(3)
    with pytest.raises(ValueError):
        decoder.decode_z(np.zeros(decoder.n_x_stabilizers + 1))
    with pytest.raises(ValueError):
        decoder.decode_x(np.zeros((decoder.n_z_stabilizers, 1)))


@pytest.mark.parametrize("distance", [3, 5])
def test_all_errors_up_to_correctable_weight_are_fixed_up_to_stabilizers(distance):
    decoder = UnionFindDecoder(distance)
    max_weight = (distance - 1) // 2
    for weight in range(max_weight + 1):
        for support in combinations(range(distance**2), weight):
            error = np.zeros(distance**2, dtype=np.uint8)
            error[list(support)] = 1
            syndrome_x = (decoder.H_X @ error) & 1
            recovery_z = decoder.decode_z(syndrome_x)
            assert gf2_row_space_contains(decoder.H_Z, error ^ recovery_z)
            syndrome_z = (decoder.H_Z @ error) & 1
            recovery_x = decoder.decode_x(syndrome_z)
            assert gf2_row_space_contains(decoder.H_X, error ^ recovery_x)


def test_decode_pauli_returns_x_then_z_recoveries():
    decoder = UnionFindDecoder(3)
    syndrome_x = np.array([1, 0, 1, 0], dtype=np.uint8)
    syndrome_z = np.array([0, 1, 0, 1], dtype=np.uint8)
    recovery_x, recovery_z = decoder.decode_pauli(syndrome_x, syndrome_z)
    np.testing.assert_array_equal((decoder.H_Z @ recovery_x) & 1, syndrome_z)
    np.testing.assert_array_equal((decoder.H_X @ recovery_z) & 1, syndrome_x)


def test_simulator_uses_real_css_syndromes_and_logical_check():
    from simulation import SurfaceCodeSimulator
    simulator = SurfaceCodeSimulator(distance=3, seed=7)
    result = simulator.run_round(0.15)
    decoder = simulator.decoder
    assert result["syndrome_x"].shape == (decoder.n_x_stabilizers,)
    assert result["syndrome_z"].shape == (decoder.n_z_stabilizers,)
    assert isinstance(result["logical_failure"], bool)


def test_zero_noise_has_zero_syndrome_and_no_logical_failure():
    from simulation import SurfaceCodeSimulator
    simulator = SurfaceCodeSimulator(distance=3, seed=11)
    result = simulator.run_round(0.0)
    assert not result["syndrome_x"].any()
    assert not result["syndrome_z"].any()
    assert not result["logical_failure"]
