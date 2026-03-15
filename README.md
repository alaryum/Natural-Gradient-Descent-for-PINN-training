# Natural Gradient Descent for PINN Training

An experimental study comparing **Natural Gradient Descent (NGD)** against standard Adam optimization for training **Physics-Informed Neural Networks (PINNs)**. Applied to the 2D Helmholtz equation as a benchmark PDE.

---

## Motivation

PINNs are notoriously hard to train — the loss landscape combines competing PDE residual and boundary condition terms, leading to pathological gradients and slow convergence. Natural Gradient Descent, which preconditions the gradient with the **Fisher Information Matrix**, has been theorized to improve convergence. This project empirically investigates whether that holds for PINN training.

---

## Problem: 2D Helmholtz Equation

The model is trained to solve:

```
Δu + 4.25π²u = 0   on Ω = [0,1]²
u = sin(π/2 · x) · cos(2π · y)   on ∂Ω
```

The boundary condition is known analytically, making it a clean benchmark for comparing optimizers.

---

## Architecture

### `FCN` — Fully Connected Network (baseline PINN)
Standard fully connected network with configurable depth and hidden size, used as the PINN backbone. Takes spatial coordinates `(x, y)` as input, outputs scalar `u(x, y)`.

### `TiledField` — Domain-Decomposed PINN
A domain decomposition approach: the `[0,1]²` domain is split into `L×L` sub-tiles, each with its own small `FCN`. A point `(x, y)` is routed to its corresponding tile's local network.

This serves as a structural inductive bias — each sub-network only needs to learn the solution on a small patch, reducing the effective problem complexity.

---

## Natural Gradient Implementation

The Fisher Information Matrix `F` is approximated from per-layer Jacobians computed via `torch.autograd.grad`. The natural gradient update is:

```
d_theta = F⁻¹ · grad_loss
```

Solved via `torch.linalg.solve(F + λI, grad)` (Tikhonov-regularized inversion) to avoid numerical instability.

Several experiments investigate:
- Cosine similarity between standard gradient and natural gradient
- Computational overhead of Jacobian construction (per-point loop)
- Convergence speed and final loss comparison: NGD vs Adam

---

## Key Finding

Natural Gradient Descent can align better with the loss landscape curvature, but **Jacobian construction per collocation point is computationally expensive** — a `O(n_params × n_points)` operation at each step. The trade-off between convergence quality and wall-clock time is a central result of this study.

---

## Usage

The notebook is organized as a sequence of experiments. Each cell introduces a variation of the training loop:

1. Standard Adam on `FCN`
2. `TiledField` with Adam
3. NGD with Fisher matrix via `build_fisher()`
4. NGD with per-point Jacobian (more accurate, slower)
5. Timing and cosine similarity analysis

Run cells sequentially in a Colab or Jupyter environment.

---

## Requirements

```
pip install -r requirements.txt
```

---

## Background Reading

- Amari (1998) — Natural Gradient Works Efficiently in Learning
- Müller & Zeinhofer (2020) — Notes on Exact Boundary Conditions for PINNs
- Rathore et al. (2024) — Challenges in Training PINNs
