"""
Quantum Fourier Transform (QFT).

The QFT maps computational basis states to Fourier basis states:
    |j> -> (1/sqrt(N)) sum_k exp(2*pi*i*j*k/N) |k>

References:
    Nielsen & Chuang, Chapter 5.
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class QFTResult:
    """Result of QFT application."""
    input_state: np.ndarray
    output_state: np.ndarray
    num_qubits: int


class QFT:
    """
    Quantum Fourier Transform.

    Example:
        >>> qft = QFT(num_qubits=3)
        >>> result = qft.apply(state)
    """

    def __init__(self, num_qubits: int):
        if not isinstance(num_qubits, int) or num_qubits < 1:
            raise ValueError("num_qubits must be a positive integer")
        if num_qubits > 10:
            raise ValueError("num_qubits must be <= 10")
        self.num_qubits = num_qubits
        self._matrix = self._build_matrix()

    def _build_matrix(self) -> np.ndarray:
        """Build the N x N QFT unitary matrix."""
        N = 2 ** self.num_qubits
        omega = np.exp(2j * np.pi / N)
        j, k = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
        return (omega ** (j * k)) / np.sqrt(N)

    @property
    def matrix(self) -> np.ndarray:
        """Return the QFT matrix."""
        return self._matrix.copy()

    @property
    def inverse_matrix(self) -> np.ndarray:
        """Return the inverse QFT matrix (conjugate transpose)."""
        return self._matrix.conj().T

    def apply(self, state: np.ndarray) -> QFTResult:
        """Apply QFT to a state vector."""
        state = np.asarray(state, dtype=np.complex128)
        N = 2 ** self.num_qubits
        if state.shape != (N,):
            raise ValueError(f"State must have {N} amplitudes, got {state.shape}")
        output = self._matrix @ state
        return QFTResult(
            input_state=state.copy(),
            output_state=output,
            num_qubits=self.num_qubits
        )

    def apply_inverse(self, state: np.ndarray) -> QFTResult:
        """Apply inverse QFT."""
        state = np.asarray(state, dtype=np.complex128)
        N = 2 ** self.num_qubits
        if state.shape != (N,):
            raise ValueError(f"State must have {N} amplitudes, got {state.shape}")
        output = self.inverse_matrix @ state
        return QFTResult(
            input_state=state.copy(),
            output_state=output,
            num_qubits=self.num_qubits
        )


__all__ = ["QFT", "QFTResult"]
