![Union-Find decoder visualization](https://raw.githubusercontent.com/nhongphuc/quantum-decoder/main/images/union_find_code_capacity.png)

# Rotated planar surface-code Union-Find decoder

A NumPy-only, code-capacity decoder for the odd-distance rotated planar surface code. It constructs the CSS stabilizer matrices, builds the two decoding graphs, performs half-edge Union-Find growth, and peels a spanning forest to produce a recovery with the requested syndrome.

## Install

Install NumPy and pytest:

    pip install numpy pytest

## API

    import numpy as np
    from union_find_decoder import UnionFindDecoder

    decoder = UnionFindDecoder(distance=5)

    # X-stabilizer syndrome caused by Z errors.
    syndrome_x = np.zeros(decoder.n_x_stabilizers, dtype=np.uint8)
    recovery_z = decoder.decode_z(syndrome_x)
    assert np.array_equal((decoder.H_X @ recovery_z) % 2, syndrome_x)

    # Z-stabilizer syndrome caused by X errors.
    syndrome_z = np.zeros(decoder.n_z_stabilizers, dtype=np.uint8)
    recovery_x = decoder.decode_x(syndrome_z)
    assert np.array_equal((decoder.H_Z @ recovery_x) % 2, syndrome_z)

    # Combined decode returns (recovery_x, recovery_z).
    recovery_x, recovery_z = decoder.decode_pauli(syndrome_x, syndrome_z)

## Conventions

- There are distance squared data qubits, indexed row-major on a square grid.
- H_X and H_Z are binary parity-check matrices whose rows are X- and Z-stabilizer supports, respectively.
- decode_z(syndrome_x) returns a Z recovery; decode_x(syndrome_z) returns an X recovery.
- decode_pauli returns (recovery_x, recovery_z).
- logical_x is a representative X logical operator along the first row; logical_z is a representative Z logical operator along the first column.
- H_X @ H_Z.T is zero modulo two, and both matrices have full row rank.

## Scope

This is a perfect-syndrome, code-capacity decoder for independent CSS decoding. It is not a circuit-level or phenomenological-noise decoder: measurement faults require a three-dimensional space-time decoding graph. The unweighted growth rule is intended for uniform data-qubit error probabilities; weighted decoding requires a weighted Union-Find growth policy.

## Tests

Run the full test suite with:

    pytest -q

The tests check stabilizer commutation and rank, boundary matching, syndrome reproduction, random syndromes, and exhaustive correction of all errors up to the guaranteed correctable weight for distances 3, 5, and 7.

## API migration

The old ambiguous decode(syndrome) method is replaced by decode_x, decode_z, and decode_pauli. A single flat syndrome cannot safely identify whether its bits are X- or Z-stabilizer outcomes.

## Simulator

simulation.py samples I/X/Y/Z errors with probabilities 1-p, p/3, p/3, p/3, computes the actual X- and Z-stabilizer syndromes, and measures logical failure by checking the residual against the conjugate logical operators. This remains a code-capacity simulation with perfect syndrome measurements.
