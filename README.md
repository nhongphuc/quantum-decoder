# Union-Find Quantum Error Correction Decoder

A Python implementation of the Delfosse-Nickerson Union-Find decoder for surface codes, demonstrating fundamental concepts in fault-tolerant quantum computing.

[![tests](https://github.com/nhongphuc/quantum-decoder/actions/workflows/tests.yml/badge.svg)](https://github.com/nhongphuc/quantum-decoder/actions/workflows/tests.yml)

## Features

- Clean, modular implementation suitable for teaching and experimentation
- Benchmarking infrastructure for threshold estimation
- Unit tests with pytest

##Usage 
```python
from union_find_decoder import UnionFindDecoder
import numpy as np

decoder = UnionFindDecoder(distance=5)
syndrome = np.random.randint(0, 2, decoder.n_stabilizers)
recovery = decoder.decode(syndrome)
```
