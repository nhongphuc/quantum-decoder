
"""Code-capacity Monte Carlo simulation for CSS surface-code decoders.

Noise models:
- depolarizing: I with probability 1-p; X, Y, Z each with p/3.
- independent: X and Z components independently occur with probability p.

The simulator accepts any decoder implementing decode_pauli().
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from union_find_decoder import UnionFindDecoder


NOISE_MODELS = ("depolarizing", "independent")


class SurfaceCodeSimulator:
    """Monte Carlo simulator for perfect-syndrome code-capacity noise."""

    def __init__(
        self,
        distance: int,
        seed: Optional[int] = None,
        decoder=None,
        noise_model: str = "depolarizing",
    ):
        self.decoder = (
            decoder if decoder is not None
            else UnionFindDecoder(distance)
        )

        if self.decoder.distance != distance:
            raise ValueError(
                "decoder distance does not match simulator distance"
            )

        self.distance = int(distance)
        self.rng = np.random.default_rng(seed)
        self.set_noise_model(noise_model)

    def set_noise_model(self, noise_model: str) -> None:
        if noise_model not in NOISE_MODELS:
            raise ValueError(
                f"noise_model must be one of {', '.join(NOISE_MODELS)}"
            )
        self.noise_model = noise_model

    @staticmethod
    def _validate_probability(p: float) -> float:
        if (
            not np.isscalar(p)
            or not np.isfinite(p)
            or not 0.0 <= p <= 1.0
        ):
            raise ValueError("p must be a finite probability in [0, 1]")
        return float(p)

    def sample_errors(
        self,
        p: float,
        noise_model: Optional[str] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample and return binary (error_x, error_z) masks."""
        probability = self._validate_probability(p)
        model = noise_model or self.noise_model

        if model not in NOISE_MODELS:
            raise ValueError(
                f"noise_model must be one of {', '.join(NOISE_MODELS)}"
            )

        n = self.decoder.n_physical_qubits

        if model == "depolarizing":
            # 0=I, 1=X, 2=Y, 3=Z
            paulis = self.rng.choice(
                4,
                size=n,
                p=[
                    1.0 - probability,
                    probability / 3.0,
                    probability / 3.0,
                    probability / 3.0,
                ],
            )
            error_x = np.isin(paulis, (1, 2)).astype(np.uint8)
            error_z = np.isin(paulis, (2, 3)).astype(np.uint8)
            return error_x, error_z

        error_x = (
            self.rng.random(n) < probability
        ).astype(np.uint8)
        error_z = (
            self.rng.random(n) < probability
        ).astype(np.uint8)

        return error_x, error_z

    def sample_depolarizing_errors(
        self, p: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Backward-compatible depolarizing sampler."""
        return self.sample_errors(p, noise_model="depolarizing")

    def run_errors(
        self,
        error_x: Iterable[int],
        error_z: Iterable[int],
    ) -> dict[str, np.ndarray | bool]:
        """Decode supplied errors; useful for paired decoder comparisons."""
        n = self.decoder.n_physical_qubits

        error_x = UnionFindDecoder._validate_syndrome(
            error_x, n, "error_x"
        )
        error_z = UnionFindDecoder._validate_syndrome(
            error_z, n, "error_z"
        )

        syndrome_x = (self.decoder.H_X @ error_z) & 1
        syndrome_z = (self.decoder.H_Z @ error_x) & 1

        recovery_x, recovery_z = self.decoder.decode_pauli(
            syndrome_x, syndrome_z
        )

        residual_x = error_x ^ recovery_x
        residual_z = error_z ^ recovery_z

        logical_failure = bool(
            (int(np.dot(
                residual_x, self.decoder.logical_z
            )) & 1)
            or
            (int(np.dot(
                residual_z, self.decoder.logical_x
            )) & 1)
        )

        return {
            "syndrome_x": syndrome_x,
            "syndrome_z": syndrome_z,
            "recovery_x": recovery_x,
            "recovery_z": recovery_z,
            "logical_failure": logical_failure,
        }

    def run_round(
        self,
        p_error: float,
        noise_model: Optional[str] = None,
    ) -> dict[str, np.ndarray | bool]:
        """Sample and decode one round."""
        error_x, error_z = self.sample_errors(
            p_error, noise_model=noise_model
        )
        return self.run_errors(error_x, error_z)

    def benchmark_threshold(
        self,
        p_range: Iterable[float],
        rounds_per_point: int = 1000,
        noise_model: Optional[str] = None,
    ) -> np.ndarray:
        """Return logical failure rates for each physical error rate."""
        if (
            isinstance(rounds_per_point, bool)
            or not isinstance(rounds_per_point, (int, np.integer))
            or rounds_per_point <= 0
        ):
            raise ValueError(
                "rounds_per_point must be a positive integer"
            )

        rates = []

        for probability in p_range:
            failures = 0

            for _ in range(int(rounds_per_point)):
                result = self.run_round(
                    float(probability),
                    noise_model=noise_model,
                )
                failures += int(result["logical_failure"])

            rates.append(failures / int(rounds_per_point))

        return np.asarray(rates, dtype=float)


if __name__ == "__main__":
    simulator = SurfaceCodeSimulator(
        distance=5,
        seed=1234,
        noise_model="depolarizing",
    )

    probabilities = np.linspace(0.01, 0.15, 15)
    rates = simulator.benchmark_threshold(
        probabilities,
        rounds_per_point=500,
    )

    print("p_phys    p_logical")
    for physical, logical in zip(probabilities, rates):
        print(f"{physical:6.3f}   {logical:.4f}")
