# Value Iteration & Q-Learning for Grid World

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/downloads/)
[![NumPy](https://img.shields.io/badge/NumPy-1.19%2B-orange.svg)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Implementation of two fundamental reinforcement learning algorithms — **Value Iteration** and **Q-Learning** — for solving a 5×5 grid world navigation problem.

## Overview

This project demonstrates the implementation of:

1. **Value Iteration (Dynamic Programming)**: A model-based algorithm that computes the optimal policy using the Bellman optimality equation when the environment dynamics are known.

2. **Q-Learning (Temporal Difference)**: A model-free algorithm that learns optimal actions through trial-and-error interaction with the environment.

## Environment

The grid world environment has the following specifications:

| Parameter | Value |
|-----------|-------|
| Grid Size | 5 × 5 (25 states) |
| Actions | UP, DOWN, LEFT, RIGHT |
| Start State | (0, 0) - Top-left corner |
| Goal State | (4, 4) - Bottom-right corner |
| Goal Reward | +10 |
| Step Reward | -1 |
| Discount Factor (γ) | 0.9 |

```
┌───┬───┬───┬───┬───┐
│ S │   │   │   │   │  S = Start
├───┼───┼───┼───┼───┤
│   │   │   │   │   │
├───┼───┼───┼───┼───┤
│   │   │   │   │   │
├───┼───┼───┼───┼───┤
│   │   │   │   │   │
├───┼───┼───┼───┼───┤
│   │   │   │   │ G │  G = Goal
└───┴───┴───┴───┴───┘
```

## Getting Started

### Prerequisites

- Python 3.7 or higher
- NumPy

### Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/value-iteration-q-learning.git
cd value-iteration-q-learning
```

2. Install dependencies:
```bash
pip install numpy
```

### Usage

**Run Value Iteration:**
```bash
python value_iteration.py
```

**Run Q-Learning:**
```bash
python q_learning.py
```

## Project Structure

```
value-iteration-q-learning/
│
├── value_iteration.py    # Value Iteration algorithm implementation
├── q_learning.py         # Q-Learning algorithm implementation
├── rl_report.pdf         # Detailed report with theory and results
├── rl_report.tex         # LaTeX source for the report
├── README.md             # This file
└── LICENSE               # MIT License
```

## Results

### Value Iteration

- **Convergence:** 9 iterations
- **Optimal Policy:** Directs agent DOWN then RIGHT to reach goal
- **Optimal Path Length:** 8 steps

**Optimal Policy Visualization:**
```
↓  ↓  ↓  ↓  ↓
↓  ↓  ↓  ↓  ↓
↓  ↓  ↓  ↓  ↓
↓  ↓  ↓  ↓  ↓
→  →  →  →  ★
```

### Q-Learning

- **Training Episodes:** 1000
- **Learning Rate (α):** 0.5
- **Exploration Rate (ε):** 0.1
- **Final Performance:** ~8.91 average steps (optimal is 8)

**Training Progress:**
| Episodes | Avg Reward | Avg Steps |
|----------|------------|-----------|
| 100 | -0.23 | 11.23 |
| 500 | 1.80 | 9.20 |
| 1000 | 2.09 | 8.91 |

## Algorithms

### Value Iteration

Updates state values using the Bellman optimality equation:

```
V(s) = max_a [ R(s,a,s') + γ * V(s') ]
```

### Q-Learning

Updates Q-values using temporal difference learning:

```
Q(s,a) = Q(s,a) + α * [ r + γ * max_a' Q(s',a') - Q(s,a) ]
```

## References

- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.
- Watkins, C. J., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3-4), 279-292.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Author

**Simreteab Mekbib**
- Course: Reinforcement Learning
- Date: January 2026

---

If you found this helpful, please consider giving it a star!