# Quantum Algorithms

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-32%20passed-brightgreen)](#testing)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

> The algorithms that make quantum computers dangerous — implemented from scratch so you can see exactly why.

Pure-Python implementations of landmark quantum algorithms with no framework dependencies. Every oracle, every diffuser, every Fourier coefficient — exposed and testable.

## Algorithms

### Grover's Search — *O(sqrt(N)) unstructured search*

Find a needle in a haystack quadratically faster than any classical algorithm.

```python
from quantum_algorithms.search import Grover

grover = Grover(num_qubits=3, target_state='101')
result = grover.run(shots=1000, seed=42)

print(result.most_frequent)        # '101'
print(result.success_probability)  # 0.945
print(result.counts)               # {'101': 948, '011': 7, ...}
print(result.num_iterations)       # 2 (auto-calculated optimal)
```

**How it works:**
1. Initialize uniform superposition over all N = 2^n states
2. Repeat `floor(pi/4 * sqrt(N))` times:
   - **Oracle**: Flip the phase of the target state
   - **Diffuser**: Invert all amplitudes about the mean
3. Measure — target state appears with high probability

### Quantum Fourier Transform — *The quantum heart of Shor's algorithm*

```python
from quantum_algorithms.fourier import QFT
import numpy as np

qft = QFT(num_qubits=3)

# Apply to a state vector
state = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=complex)
result = qft.apply(state)
print(np.abs(result.output_state))  # Uniform: [0.354, 0.354, ...]

# Roundtrip: QFT^-1(QFT(x)) = x
back = qft.apply_inverse(result.output_state)
print(np.allclose(back.output_state, state))  # True

# The matrix itself is unitary
F = qft.matrix
print(np.allclose(F @ F.conj().T, np.eye(8)))  # True
```

**Key property:** 1-qubit QFT is exactly the Hadamard gate.

### Coming Soon

- **Shor's Factoring**: Polynomial-time integer factoring using QFT + modular exponentiation
- **Phase Estimation**: Eigenvalue extraction for quantum chemistry

## Quick Start

```bash
git clone https://github.com/SKBiswas1998/quantum-algorithms.git
cd quantum-algorithms
pip install -r requirements.txt
```

## Project Structure

```
quantum-algorithms/
├── src/quantum_algorithms/
│   ├── search/
│   │   └── grover.py        # Grover's search with oracle + diffuser
│   ├── fourier/
│   │   └── __init__.py       # QFT matrix construction + apply/inverse
│   └── factoring/            # Shor's algorithm (coming soon)
├── tests/
│   ├── test_grover.py        # 19 tests — creation, search, results, internals
│   └── test_qft.py           # 13 tests — unitarity, Hadamard equivalence, roundtrip
└── conftest.py               # Pytest configuration
```

## Testing

```bash
python -m pytest tests/ -v
```

```
32 passed in 0.44s
```

**Test coverage highlights:**
- Grover finds target for 2-qubit, 3-qubit, all-zeros, all-ones targets
- Seed reproducibility verified (isolated RNG)
- Oracle correctly marks only the target state with phase -1
- Diffuser matrix is verified unitary
- QFT matrix is unitary for 1, 2, 3 qubits
- 1-qubit QFT == Hadamard (exact)
- QFT inverse roundtrip preserves state
- Norm preservation verified with random complex states
- Full input validation coverage (bad qubits, bad shots, wrong sizes)

## Key Design Decisions

- **Floor, not round**: Iteration count uses `floor(pi/4 * sqrt(N))` — `round()` overshoots for small N
- **Isolated RNG**: `run()` uses `np.random.default_rng(seed)` — no global state mutation
- **Eager matrix construction**: QFT builds the full matrix on init for O(1) repeated applications
- **Defensive**: All inputs validated with descriptive `ValueError` messages

## References

1. Grover, L. K. (1996). *A fast quantum mechanical algorithm for database search.*
2. Shor, P. W. (1994). *Algorithms for quantum computation: discrete logarithms and factoring.*
3. Nielsen & Chuang (2010). *Quantum Computation and Quantum Information*, Chapter 5.

## License

MIT License

---
*Part of the Quantum Computing Portfolio by SK Biswas*
