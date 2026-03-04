"""Tests for Grover's algorithm."""
import pytest
import numpy as np
from quantum_algorithms.search import Grover


class TestGroverCreation:
    def test_invalid_target_length(self):
        with pytest.raises(ValueError, match="length"):
            Grover(num_qubits=3, target_state='11')

    def test_invalid_target_chars(self):
        with pytest.raises(ValueError, match="binary"):
            Grover(num_qubits=2, target_state='1a')

    def test_zero_num_qubits(self):
        with pytest.raises(ValueError):
            Grover(num_qubits=0, target_state='')

    def test_negative_num_qubits(self):
        with pytest.raises(ValueError):
            Grover(num_qubits=-1, target_state='0')

    def test_default_iterations_calculated(self):
        """For 2 qubits (N=4), optimal is floor(pi/4 * 2) = 1."""
        g = Grover(num_qubits=2, target_state='11')
        assert g.num_iterations == max(1, int(np.pi / 4 * np.sqrt(4)))

    def test_custom_iterations(self):
        g = Grover(num_qubits=2, target_state='11', num_iterations=5)
        assert g.num_iterations == 5


class TestGroverRun:
    def test_finds_target_2_qubits(self):
        grover = Grover(num_qubits=2, target_state='11')
        result = grover.run(shots=1000, seed=42)
        assert result.most_frequent == '11'
        assert result.success_probability > 0.9

    def test_finds_target_3_qubits(self):
        grover = Grover(num_qubits=3, target_state='101')
        result = grover.run(shots=1000, seed=42)
        assert result.most_frequent == '101'

    def test_all_zeros_target(self):
        grover = Grover(num_qubits=2, target_state='00')
        result = grover.run(shots=1000, seed=42)
        assert result.most_frequent == '00'

    def test_all_ones_target(self):
        grover = Grover(num_qubits=3, target_state='111')
        result = grover.run(shots=1000, seed=42)
        assert result.most_frequent == '111'

    def test_seed_reproducibility(self):
        g = Grover(num_qubits=2, target_state='10')
        r1 = g.run(shots=100, seed=99)
        r2 = g.run(shots=100, seed=99)
        assert r1.counts == r2.counts

    def test_shots_equals_one(self):
        g = Grover(num_qubits=2, target_state='11')
        result = g.run(shots=1, seed=42)
        assert sum(result.counts.values()) == 1

    def test_invalid_shots_zero(self):
        g = Grover(num_qubits=2, target_state='11')
        with pytest.raises(ValueError):
            g.run(shots=0)

    def test_invalid_shots_negative(self):
        g = Grover(num_qubits=2, target_state='11')
        with pytest.raises(ValueError):
            g.run(shots=-5)


class TestGroverResult:
    def test_counts_sum_equals_shots(self):
        g = Grover(num_qubits=2, target_state='11')
        result = g.run(shots=500, seed=42)
        assert sum(result.counts.values()) == 500

    def test_probability_in_range(self):
        g = Grover(num_qubits=2, target_state='11')
        result = g.run(shots=100, seed=42)
        assert 0.0 <= result.success_probability <= 1.0

    def test_num_iterations_in_result(self):
        g = Grover(num_qubits=2, target_state='11')
        result = g.run(shots=100, seed=42)
        assert result.num_iterations == g.num_iterations


class TestGroverInternals:
    def test_oracle_marks_target(self):
        """Oracle should flip sign of target state only."""
        g = Grover(num_qubits=2, target_state='10')
        oracle = g._build_oracle()
        # target '10' = index 2
        assert oracle[2, 2] == -1
        assert oracle[0, 0] == 1
        assert oracle[1, 1] == 1
        assert oracle[3, 3] == 1

    def test_diffuser_is_unitary(self):
        g = Grover(num_qubits=2, target_state='11')
        diff = g._build_diffuser()
        assert np.allclose(diff @ diff.conj().T, np.eye(4), atol=1e-10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
