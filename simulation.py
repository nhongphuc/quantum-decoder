"""Code-capacity Monte Carlo simulation for the rotated planar code.

The simulator samples independent depolarizing Pauli noise, computes the
actual CSS syndromes from the decoder's stabilizer matrices, decodes both
sectors, and counts logical failures modulo stabilizers.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from union_find_decoder import UnionFindDecoder


class SurfaceCodeSimulator:
    """Monte Carlo simulator for perfect-syndrome depolarizing noise."""

    def __init__(self, distance: int, seed: Optional[int] = None):
        self.decoder = UnionFindDecoder(distance)
        self.distance = self.decoder.distance
        self.rng = np.random.default_rng(seed)

    def sample_depolarizing_errors(self, p: float) -> tuple[np.ndarray, np.ndarray]:
        """Sample independent depolarizing noise and return (error_x, error_z).

        Each data qubit receives I with probability 1-p and each of X, Y,
        or Z with probability p/3. Y is represented by both binary masks.
        """
        if not np.isscalar(p) or not np.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError("p must be a finite probability in [0, 1]")
        paulis = self.rng.choice(
            4,
            size=self.decoder.n_physical_qubits,
            p=[1.0 - float(p), float(p) / 3.0, float(p) / 3.0, float(p) / 3.0],
        )
        error_x = np.isin(paulis, (1, 2)).astype(np.uint8)
        error_z = np.isin(paulis, (2, 3)).astype(np.uint8)
        return error_x, error_z

    def run_round(self, p_error: float) -> dict[str, np.ndarray | bool]:
        """Run one perfect-syndrome round and report recovery and logical failure."""
        error_x, error_z = self.sample_depolarizing_errors(p_error)
        syndrome_x = (self.decoder.H_X @ error_z) & 1
        syndrome_z = (self.decoder.H_Z @ error_x) & 1

        recovery_x, recovery_z = self.decoder.decode_pauli(
            syndrome_x, syndrome_z
        )
        residual_x = error_x ^ recovery_x
        residual_z = error_z ^ recovery_z

        logical_failure = bool(
            (int(np.dot(residual_x, self.decoder.logical_z)) & 1)
            or (int(np.dot(residual_z, self.decoder.logical_x)) & 1)
        )
        return {
            "syndrome_x": syndrome_x,
            "syndrome_z": syndrome_z,
            "recovery_x": recovery_x,
            "recovery_z": recovery_z,
            "logical_failure": logical_failure,
        }

    def benchmark_threshold(
        self, p_range: Iterable[float], rounds_per_point: int = 1000
    ) -> np.ndarray:
        """Return logical failure rates for each physical error probability."""
        if isinstance(rounds_per_point, bool) or not isinstance(
            rounds_per_point, (int, np.integer)
        ) or rounds_per_point <= 0:
            raise ValueError("rounds_per_point must be a positive integer")

        rates = []
        for probability in p_range:
            failures = 0
            for _ in range(int(rounds_per_point)):
                result = self.run_round(float(probability))
                failures += int(result["logical_failure"])
            rates.append(failures / int(rounds_per_point))
        return np.asarray(rates, dtype=float)


if __name__ == "__main__":
    simulator = SurfaceCodeSimulator(distance=5, seed=1234)
    probabilities = np.linspace(0.01, 0.15, 15)
    logical_rates = simulator.benchmark_threshold(
        probabilities, rounds_per_point=500
    )
    print("p_phys    p_logical")
    for physical, logical in zip(probabilities, logical_rates):
        print(f"{physical:6.3f}   {logical:.4f}")
