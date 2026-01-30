# Quantum Algorithms

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Implementation of landmark quantum algorithms with complexity proofs and experimental validation.

## Algorithms

- **Grover's Search**: O(√N) unstructured search
- **Shor's Factoring**: Polynomial-time integer factoring  
- **QFT**: Quantum Fourier Transform
- **Phase Estimation**: Eigenvalue finding

## Quick Start
```bash
git clone https://github.com/SKBiswas1998/quantum-algorithms.git
cd quantum-algorithms
pip install -r requirements.txt
```
```python
from quantum_algorithms.search import Grover

grover = Grover(num_qubits=3, target_state='101')
result = grover.run(shots=1000)
print(result.most_frequent)  # '101'
```

## References

1. Grover, L. K. (1996). A fast quantum mechanical algorithm for database search.
2. Shor, P. W. (1994). Algorithms for quantum computation.

## License

MIT License

---
*Part of the Quantum Computing Portfolio by SK Biswas*
