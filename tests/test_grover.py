"""Tests for Grover's algorithm."""
import pytest
import sys
sys.path.insert(0, 'src')

from quantum_algorithms.search import Grover

class TestGrover:
    def test_finds_target_2_qubits(self):
        """Should find |11> with high probability."""
        grover = Grover(num_qubits=2, target_state='11')
        result = grover.run(shots=1000, seed=42)
        assert result.most_frequent == '11'
        assert result.success_probability > 0.9
    
    def test_finds_target_3_qubits(self):
        """Should find |101> with high probability."""
        grover = Grover(num_qubits=3, target_state='101')
        result = grover.run(shots=1000, seed=42)
        assert result.most_frequent == '101'
    
    def test_invalid_target_length(self):
        """Should raise error for wrong target length."""
        with pytest.raises(ValueError):
            Grover(num_qubits=3, target_state='11')

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
