"""Test suite for Union-Find decoder"""

import pytest
import numpy as np
from union_find_decoder import UnionFindDecoder


@pytest.fixture
def small_decoder():
    return UnionFindDecoder(distance=3)


def test_empty_syndrome(small_decoder):
    """Decode empty syndrome returns zero recovery."""
    syndrome = np.zeros(small_decoder.n_stabilizers)
    recovery = small_decoder.decode(syndrome)
    assert np.all(recovery == 0)


def test_single_pair_small_graph(small_decoder):
    """Simple two-defect case."""
    # Create syndrome with exactly 2 adjacent defects
    syndrome = np.zeros(small_decoder.n_stabilizers)
    syndrome[0] = 1
    syndrome[1] = 1
    
    recovery = small_decoder.decode(syndrome)
    # Should recover non-zero (some correction applied)
    assert recovery.sum() > 0


def test_decoding_consistency(small_decoder, random_seed=42):
    """Same syndrome always yields same recovery."""
    np.random.seed(random_seed)
    syms1 = np.random.randint(0, 2, small_decoder.n_stabilizers)
    recov1 = small_decoder.decode(syms1)
    
    recov2 = small_decoder.decode(syms1)
    assert np.array_equal(recov1, recov2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])