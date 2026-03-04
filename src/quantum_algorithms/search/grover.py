"""
Grover's Search Algorithm - O(sqrt(N)) unstructured search.

References:
    Grover, L. K. (1996). A fast quantum mechanical algorithm for database search.
"""
import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class GroverResult:
    """Result of Grover's algorithm execution."""
    counts: Dict[str, int]
    most_frequent: str
    success_probability: float
    num_iterations: int


class Grover:
    """
    Grover's search algorithm implementation.

    Finds a marked item in an unstructured database with quadratic speedup.
    Classical: O(N), Quantum: O(sqrt(N))

    Example:
        >>> grover = Grover(num_qubits=3, target_state='101')
        >>> result = grover.run(shots=1000)
        >>> print(result.most_frequent)  # '101'
    """

    def __init__(self, num_qubits: int, target_state: str, num_iterations: Optional[int] = None):
        if not isinstance(num_qubits, int) or num_qubits < 1:
            raise ValueError("num_qubits must be a positive integer")
        self.num_qubits = num_qubits
        self.target_state = target_state

        if len(target_state) != num_qubits:
            raise ValueError(f"Target state length must be {num_qubits}")
        if not all(c in '01' for c in target_state):
            raise ValueError("Target state must be binary string")

        if num_iterations is not None:
            if not isinstance(num_iterations, int) or num_iterations < 1:
                raise ValueError("num_iterations must be a positive integer")

        N = 2 ** num_qubits
        self.num_iterations = num_iterations or max(1, int(np.pi / 4 * np.sqrt(N)))

    def _build_oracle(self) -> np.ndarray:
        """Build oracle that marks target state with phase flip."""
        N = 2 ** self.num_qubits
        oracle = np.eye(N, dtype=np.complex128)
        target_idx = int(self.target_state, 2)
        oracle[target_idx, target_idx] = -1
        return oracle

    def _build_diffuser(self) -> np.ndarray:
        """Build Grover diffusion operator: 2|s><s| - I."""
        N = 2 ** self.num_qubits
        s = np.ones(N, dtype=np.complex128) / np.sqrt(N)
        return 2 * np.outer(s, s.conj()) - np.eye(N)

    def run(self, shots: int = 1024, seed: Optional[int] = None) -> GroverResult:
        """Execute Grover's algorithm."""
        if not isinstance(shots, int) or shots < 1:
            raise ValueError("shots must be a positive integer")

        rng = np.random.default_rng(seed)

        N = 2 ** self.num_qubits

        # Initialize to uniform superposition |s>
        state = np.ones(N, dtype=np.complex128) / np.sqrt(N)

        oracle = self._build_oracle()
        diffuser = self._build_diffuser()

        # Apply Grover iterations
        for _ in range(self.num_iterations):
            state = oracle @ state      # Oracle: flip phase of target
            state = diffuser @ state    # Diffusion: invert about mean

        # Get probabilities
        probs = np.abs(state) ** 2

        # Sample measurements
        indices = rng.choice(N, size=shots, p=probs)
        counts = {}
        for idx in indices:
            bs = format(idx, f'0{self.num_qubits}b')
            counts[bs] = counts.get(bs, 0) + 1

        most_frequent = max(counts, key=counts.get)
        target_idx = int(self.target_state, 2)

        return GroverResult(
            counts=counts,
            most_frequent=most_frequent,
            success_probability=float(probs[target_idx]),
            num_iterations=self.num_iterations
        )
