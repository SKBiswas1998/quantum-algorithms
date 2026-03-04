"""Tests for Quantum Fourier Transform."""
import pytest
import numpy as np
from quantum_algorithms.fourier import QFT


class TestQFTCreation:
    def test_create_1_qubit(self):
        qft = QFT(num_qubits=1)
        assert qft.num_qubits == 1

    def test_create_3_qubits(self):
        qft = QFT(num_qubits=3)
        assert qft.matrix.shape == (8, 8)

    def test_invalid_zero_qubits(self):
        with pytest.raises(ValueError):
            QFT(num_qubits=0)

    def test_invalid_negative_qubits(self):
        with pytest.raises(ValueError):
            QFT(num_qubits=-1)


class TestQFTMatrix:
    def test_matrix_is_unitary(self):
        """QFT matrix should be unitary: F @ F^dagger = I."""
        for n in [1, 2, 3]:
            qft = QFT(num_qubits=n)
            F = qft.matrix
            N = 2 ** n
            assert np.allclose(F @ F.conj().T, np.eye(N), atol=1e-10)

    def test_1_qubit_is_hadamard(self):
        """1-qubit QFT should be the Hadamard gate."""
        qft = QFT(num_qubits=1)
        H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        assert np.allclose(qft.matrix, H)

    def test_inverse_matrix(self):
        """F^-1 @ F = I."""
        qft = QFT(num_qubits=2)
        assert np.allclose(qft.inverse_matrix @ qft.matrix, np.eye(4), atol=1e-10)

    def test_matrix_returns_copy(self):
        qft = QFT(num_qubits=1)
        m = qft.matrix
        m[0, 0] = 999
        assert not np.isclose(qft.matrix[0, 0], 999)


class TestQFTApply:
    def test_apply_zero_state(self):
        """QFT|0> should be uniform superposition."""
        qft = QFT(num_qubits=2)
        state = np.array([1, 0, 0, 0], dtype=np.complex128)
        result = qft.apply(state)
        # QFT|0> = (1/sqrt(N)) * [1,1,1,1]
        expected = np.ones(4) / 2.0
        assert np.allclose(np.abs(result.output_state), expected, atol=1e-10)

    def test_apply_inverse_roundtrip(self):
        """QFT^-1(QFT(state)) = state."""
        qft = QFT(num_qubits=2)
        state = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.complex128)
        forward = qft.apply(state)
        back = qft.apply_inverse(forward.output_state)
        assert np.allclose(back.output_state, state, atol=1e-10)

    def test_apply_wrong_size(self):
        qft = QFT(num_qubits=2)
        with pytest.raises(ValueError):
            qft.apply(np.array([1, 0]))

    def test_result_preserves_input(self):
        qft = QFT(num_qubits=1)
        state = np.array([1, 0], dtype=np.complex128)
        result = qft.apply(state)
        assert np.allclose(result.input_state, state)

    def test_apply_preserves_norm(self):
        """QFT should preserve state norm (unitary)."""
        qft = QFT(num_qubits=3)
        rng = np.random.default_rng(42)
        state = rng.random(8) + 1j * rng.random(8)
        state = state / np.linalg.norm(state)
        result = qft.apply(state)
        assert np.isclose(np.linalg.norm(result.output_state), 1.0, atol=1e-10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
