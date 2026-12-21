"""
Surface Code Simulator for Testing Decoders

Enables benchmarking decoder threshold performance under depolarizing noise.
"""

from typing import Tuple, List
import numpy as np
from union_find_decoder import UnionFindDecoder


class SurfaceCodeSimulator:
    """Simulates surface code experiments with various noise models."""
    
    def __init__(self, distance: int):
        self.distance = distance
        self.decoder = UnionFindDecoder(distance)
        
    def inject_depolarizing_noise(self, state: np.ndarray, p: float) -> np.ndarray:
        """Apply depolarizing channel to physical qubits."""
        noisy_state = state.copy()
        for i in range(len(state)):
            if np.random.rand() < p:
                # Randomly apply X, Y, or Z error
                error_type = np.random.choice([0, 1, 2])  # X=0, Y=1, Z=2
                # Simplified: track as bit flips for demonstration
                noisy_state[i] = (noisy_state[i] + 1) % 2
        return noisy_state
    
    def measure_syndrome(self, error_pattern: np.ndarray) -> np.ndarray:
        """Measure stabilizer syndrome given error pattern."""
        n_stabilizers = 2 * self.distance * self.distance
        syndrome = np.zeros(n_stabilizers, dtype=int)
        
        # Simplified: flip syndrome bits proportional to local errors
        for stab_idx in range(n_stabilizers):
            involved_qubits = self._stab_gets_affected_by(stab_idx)
            syndrome[stab_idx] = sum(error_pattern[q] for q in involved_qubits) % 2
            
        return syndrome
    
    def _stab_gets_affected_by(self, stab_idx: int) -> List[int]:
        """Return list of physical qubits measured by this stabilizer."""
        # Simplified mapping; real implementation depends on specific lattice geometry
        base_idx = (stab_idx % (self.distance * self.distance)) * 4
        return [base_idx + i for i in range(4) if base_idx + i < self.decoder.n_physical_qubits]
    
    def run_round(self, p_error: float) -> Tuple[np.ndarray, np.ndarray]:
        """Run single QEC round with error rate p."""
        true_errors = np.zeros(self.decoder.n_physical_qubits, dtype=int)
        noisy_errors = self.inject_depolarizing_noise(true_errors, p_error)
        syndrome = self.measure_syndrome(noisy_errors)
        
        recovered = self.decoder.decode(syndrome)
        
        return syndrome, recovered
    
    def benchmark_threshold(self, p_range: np.ndarray, rounds_per_point: int = 1000) -> np.ndarray:
        """Measure logical error rate across physical error rates."""
        logical_error_rates = []
        
        for p in p_range:
            failures = 0
            total_logical_weight = 0
            
            for _ in range(rounds_per_point):
                syndrome, recovery = self.run_round(p)
                
                # Logical failure occurs when net effect is logical operator
                residual = (recovery + syndrome.sum()) % 2  # Simplified logic
                if residual > 0:
                    failures += 1
                    
            logical_err_rate = failures / rounds_per_point
            logical_error_rates.append(logical_err_rate)
            
        return np.array(logical_error_rates)


if __name__ == "__main__":
    # Demo run
    sim = SurfaceCodeSimulator(distance=5)
    
    print("=== Union-Find Decoder Benchmark ===")
    print(f"Testing with code distance d={sim.distance}")
    
    p_values = np.linspace(0.01, 0.15, 15)
    results = sim.benchmark_threshold(p_values, rounds_per_point=500)
    
    print("\np_phys    p_log")
    for p, p_log in zip(p_values, results):
        print(f"{p:6.3f}   {p_log:.4f}")