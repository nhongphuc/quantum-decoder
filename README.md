![Union-Find decoder visualization](https://raw.githubusercontent.com/nhongphuc/quantum-decoder/main/images/union_find_code_capacity.png)

# Rotated planar surface-code decoders

A NumPy-based implementation of two decoders for the odd-distance rotated planar surface code:

- **Union-Find (UF)** decoder, implemented with half-edge growth and spanning-forest peeling.
- **Minimum-weight perfect matching (MWPM)** decoder, implemented with [PyMatching](https://github.com/oscarhiggott/PyMatching).

Both decoders use the same CSS stabilizer geometry and expose the same decoding API. The repository also includes a code-capacity Monte Carlo simulator that can use either decoder.

## Features and scope

- Constructs the binary X- and Z-stabilizer matrices for the rotated planar code.
- Supports separate X- and Z-error decoding, as well as combined Pauli decoding.
- Provides Union-Find and MWPM implementations behind a common interface.
- Includes code-capacity simulations with depolarizing and independent X/Z noise models.

This is a **code-capacity** implementation with perfect syndrome measurements. It is not a circuit-level or phenomenological-noise decoder; measurement faults require a space-time decoding graph.

## Install

Python dependencies are listed in `requirements.txt`. Install the runtime dependencies with:

```bash
pip install -r requirements.txt
```

This installs NumPy, PyMatching, and Matplotlib. To run the tests as well:

```bash
pip install -r requirements-test.txt
```

## Decoder API

Both decoder classes accept the code distance and provide the same methods:

- `decode_z(syndrome_x)`: returns a Z recovery from the X-stabilizer syndrome.
- `decode_x(syndrome_z)`: returns an X recovery from the Z-stabilizer syndrome.
- `decode_pauli(syndrome_x, syndrome_z)`: returns `(recovery_x, recovery_z)`.

### Union-Find decoder

```python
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

# Decode both Pauli components. The return order is (X recovery, Z recovery).
recovery_x, recovery_z = decoder.decode_pauli(syndrome_x, syndrome_z)
```

The Union-Find implementation grows clusters until each cluster has even parity or reaches a boundary, then peels a spanning forest to construct a recovery.

### MWPM decoder

```python
import numpy as np
from mwpm_decoder import MWPMDecoder

decoder = MWPMDecoder(distance=5)

# X-stabilizer syndrome caused by Z errors.
syndrome_x = np.zeros(decoder.n_x_stabilizers, dtype=np.uint8)
recovery_z = decoder.decode_z(syndrome_x)
assert np.array_equal((decoder.H_X @ recovery_z) % 2, syndrome_x)

# Z-stabilizer syndrome caused by X errors.
syndrome_z = np.zeros(decoder.n_z_stabilizers, dtype=np.uint8)
recovery_x = decoder.decode_x(syndrome_z)
assert np.array_equal((decoder.H_Z @ recovery_x) % 2, syndrome_z)

recovery_x, recovery_z = decoder.decode_pauli(syndrome_x, syndrome_z)
```

The MWPM implementation builds two PyMatching graphs from the check matrices: the X-error matching graph is constructed from `H_Z`, and the Z-error matching graph from `H_X`. Each data-qubit column defines an error mechanism connecting its adjacent checks (or a check to a boundary). The current implementation uses the unweighted matching model supplied by `pymatching.Matching.from_check_matrix`.

## Choosing a decoder

| Decoder | Implementation | Dependency | Notes |
| --- | --- | --- | --- |
| Union-Find | `union_find_decoder.py` | NumPy | Cluster growth followed by peeling. |
| MWPM | `mwpm_decoder.py` | NumPy, PyMatching | Minimum-weight perfect matching on the two CSS decoding graphs. |

Both decoders share the same code geometry and method signatures, so they can be used interchangeably by the simulator. This repository does not claim that one decoder is universally faster or more accurate; performance depends on the code distance, noise model, and workload.

## Conventions

- There are `distance ** 2` data qubits, indexed row-major on a square grid.
- `H_X` and `H_Z` are binary parity-check matrices whose rows are X- and Z-stabilizer supports, respectively.
- `decode_z(syndrome_x)` returns a Z recovery; `decode_x(syndrome_z)` returns an X recovery.
- `decode_pauli(syndrome_x, syndrome_z)` returns `(recovery_x, recovery_z)`.
- `logical_x` is a representative X logical operator along the first row; `logical_z` is a representative Z logical operator along the first column.
- `H_X @ H_Z.T` is zero modulo two, and both matrices have full row rank.

## Code-capacity simulation

`SurfaceCodeSimulator` accepts either decoder through its `decoder` argument. If omitted, it uses `UnionFindDecoder`.

```python
from mwpm_decoder import MWPMDecoder
from simulation import SurfaceCodeSimulator

simulator = SurfaceCodeSimulator(
    distance=5,
    seed=1234,
    decoder=MWPMDecoder(distance=5),
    noise_model="depolarizing",
)

result = simulator.run_round(p_error=0.05)
print("Logical failure:", result["logical_failure"])
```

Available noise models:

- `"depolarizing"`: each data qubit receives I with probability `1-p`, and X, Y, or Z with probability `p/3` each.
- `"independent"`: X and Z components are sampled independently, each with probability `p`.

The simulator also provides `run_errors(error_x, error_z)` for decoding a supplied pair of binary error masks, and `benchmark_threshold(p_range, rounds_per_point=1000, noise_model=None)` for estimating logical failure rates over a range of physical error probabilities.

## Tests

Run the full test suite with:

```bash
pytest -q
```

The tests cover stabilizer commutation and rank, boundary matching, syndrome reproduction, random syndromes, single-qubit Pauli correction, simulator compatibility with both decoders, and exhaustive correction checks for supported distances.

## API migration

The old ambiguous `decode(syndrome)` method is replaced by `decode_x`, `decode_z`, and `decode_pauli`. A single flat syndrome cannot identify whether its bits are X- or Z-stabilizer outcomes, so the explicit methods make the error type and corresponding recovery unambiguous.

## Related files

- `union_find_decoder.py`: Union-Find decoder and shared code geometry.
- `mwpm_decoder.py`: PyMatching-based MWPM decoder.
- `simulation.py`: code-capacity noise sampling and logical-failure simulation for either decoder.
- `code_capacity_threshold.py`: standalone Union-Find code-capacity threshold study and plotting script.
- `tests/`: decoder and simulator tests.
