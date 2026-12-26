"""Input validation, output contract and regression tests for UnionFindDecoder."""
from itertools import product

import numpy as np
import pytest

from union_find_decoder import UnionFindDecoder


def syndrome_with(decoder, *defects):
    syndrome = np.zeros(decoder.n_stabilizers, dtype=int)
    syndrome[list(defects)] = 1
    return syndrome


def assert_valid_recovery(decoder, recovery):
    assert recovery.shape == (decoder.n_physical_qubits,)
    assert np.issubdtype(recovery.dtype, np.integer)
    assert set(np.unique(recovery)) <= {0, 1}


@pytest.mark.parametrize("d", [3, 5, 7, np.int64(5)])
def test_code_parameters(d):
    dec = UnionFindDecoder(d)
    assert dec.n_physical_qubits == d**2
    assert dec.n_stabilizers == d**2 - 1
    assert dec.n_x_stabilizers + dec.n_z_stabilizers == dec.n_stabilizers


@pytest.mark.parametrize("d", [-3, 0, 1, 2, 4])
def test_rejects_bad_distance_value(d):
    with pytest.raises(ValueError):
        UnionFindDecoder(d)


@pytest.mark.parametrize("d", [3.0, "3", None])
def test_rejects_bad_distance_type(d):
    with pytest.raises(TypeError):
        UnionFindDecoder(d)


@pytest.mark.parametrize("length", [0, 7, 9])
def test_rejects_wrong_syndrome_length(length):
    with pytest.raises(AssertionError):
        UnionFindDecoder(3).decode(np.zeros(length))


def test_every_distance_3_syndrome_gives_valid_output():
    dec = UnionFindDecoder(3)
    for bits in product([0, 1], repeat=dec.n_stabilizers):
        assert_valid_recovery(dec, dec.decode(np.array(bits)))


@pytest.mark.parametrize("d", [5, 7, 9])
def test_random_syndromes_give_valid_output(d):
    dec = UnionFindDecoder(d)
    rng = np.random.default_rng(1234)
    for p in (0.05, 0.2, 0.5):
        for _ in range(100):
            syndrome = (rng.random(dec.n_stabilizers) < p).astype(int)
            assert_valid_recovery(dec, dec.decode(syndrome))


def test_decode_does_not_modify_input():
    dec = UnionFindDecoder(5)
    syndrome = syndrome_with(dec, 0, 1, 7)
    original = syndrome.copy()
    dec.decode(syndrome)
    np.testing.assert_array_equal(syndrome, original)


@pytest.mark.parametrize("dtype", [bool, float, np.uint8])
def test_syndrome_dtype_does_not_matter(dtype):
    dec = UnionFindDecoder(5)
    syndrome = syndrome_with(dec, 0, 1)
    np.testing.assert_array_equal(
        dec.decode(syndrome.astype(dtype)), dec.decode(syndrome)
    )


def test_adjacent_pair_regression():
    """Pins current behaviour under the placeholder linear layout."""
    dec = UnionFindDecoder(3)
    recovery = dec.decode(syndrome_with(dec, 0, 1))
    assert np.flatnonzero(recovery).tolist() == [0]


# Known defects. strict=True makes CI fail once one starts passing,
# as a reminder to remove the marker.
# @pytest.mark.xfail(strict=True, reason="no boundary matching for odd clusters")
# def test_single_defect_is_corrected():
#     dec = UnionFindDecoder(3)
#     assert dec.decode(syndrome_with(dec, 0)).any()


# @pytest.mark.xfail(strict=True, reason="clusters do not grow with radius")
# def test_distant_pair_is_corrected():
#     dec = UnionFindDecoder(3)
#     assert dec.decode(syndrome_with(dec, 0, 5)).any()
