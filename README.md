# Natural gradient updates for a physics-informed network

Do better updates justify the extra work per step? I explored this question with Adam and a damped natural gradient approximation on the two-dimensional Helmholtz equation.

[Run the CPU comparison](helmholtz.py) · [Numerical tests](tests/test_helmholtz.py) · [Research notebook](PINN.ipynb)

## Try it

Python 3.12 and a recent CPU build of PyTorch are enough for the standalone experiment.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python helmholtz.py
python -m unittest discover -s tests -v
```

The script reports the initial and final loss, elapsed time for 12 steps and time spent computing the update direction once the Jacobian is ready. Both runs start from the same weights and use the same 16 interior points and 20 boundary points.

## Why this equation?

On the rectangle [0, 1] × [0, 2], the function

```text
u(x, y) = sin(πx/2) cos(2πy)
```

solves Δu + 4.25π²u = 0. The known answer lets the tests distinguish a bug in the derivatives from poor training. The network sees the equation in the interior and the function values on the boundary.

## Which system should we solve?

The notebook experiments build a matrix in parameter space. The standalone version uses the Jacobian of the weighted residuals to approximate curvature. If the model has more parameters than residuals, the Woodbury identity lets us solve a smaller system in sample space. Otherwise we solve in parameter space. The tests compare both paths to a direct solve in double precision and include a rank-deficient case.

This is a short diagnostic with different fixed step sizes for each method. Timing includes Jacobian construction in the total, but excludes it from the solve time. A single run cannot establish which optimizer is faster at a given accuracy. The [notebook](PINN.ipynb) opens with the same comparison. The archived TorchPhysics and Lightning experiments use [additional packages](requirements-research.txt) and depend on state from the original sessions.
