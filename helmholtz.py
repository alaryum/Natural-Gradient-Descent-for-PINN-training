"""Small, reproducible comparison of two update rules on a Helmholtz problem."""

import math
import time

import torch
from torch import nn
from torch.func import functional_call, hessian, jacrev, vmap


def exact(x):
    return torch.sin(math.pi * x[..., 0] / 2) * torch.cos(2 * math.pi * x[..., 1])


def residual(field, x):
    """Evaluate the two-dimensional Laplacian plus the reaction term."""

    def point(u):
        return torch.trace(hessian(field)(u)) + 4.25 * math.pi**2 * field(u)

    return vmap(point)(x)


def grid(n):
    """Return disjoint interior and edge points on [0,1] x [0,2]."""
    axis = torch.linspace(0, 1, n, dtype=torch.float64)
    pts = torch.cartesian_prod(axis, 2 * axis)
    on_edge = (pts == 0).any(dim=1) | (pts[:, 0] == 1) | (pts[:, 1] == 2)
    return pts[~on_edge], pts[on_edge]


def direction(J, g, damping):
    """Solve (J.T @ J / n + damping * I) d = g using the smaller system."""
    if not math.isfinite(damping) or damping <= 0:
        raise ValueError("Damping must be positive and finite")
    n, p = J.shape
    if not n or not p or g.shape != (p,):
        raise ValueError("Expected a nonempty Jacobian and one gradient per parameter")
    identity = torch.eye(min(n, p), dtype=J.dtype, device=J.device)
    if p <= n:
        return torch.linalg.solve(J.T @ J / n + damping * identity, g)
    # Woodbury identity: work in sample space when the model has more parameters.
    correction = torch.linalg.solve(J @ J.T + n * damping * identity, J @ g)
    return (g - J.T @ correction) / damping


def parameters(model, flat):
    out = {}
    offset = 0
    for name, param in model.named_parameters():
        out[name] = flat[offset : offset + param.numel()].view_as(param)
        offset += param.numel()
    return out


def run(method, steps=12):
    """Use identical initial parameters, sample points and loss in both runs."""
    if method not in ("adam", "natural"):
        raise ValueError(method)
    torch.manual_seed(8)
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)).double()
    theta = nn.Parameter(
        torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    )
    interior, edge = grid(6)

    def errors(weights):
        params = parameters(model, weights)

        def field(x):
            return functional_call(model, params, (x,)).squeeze(-1)

        return torch.cat(
            (
                residual(field, interior) / math.sqrt(len(interior)),
                math.sqrt(10 / len(edge)) * (field(edge) - exact(edge)),
            )
        )

    optimizer = torch.optim.Adam([theta], lr=0.01)
    first = errors(theta).square().sum().item()
    solve_time = 0.0
    start = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = errors(theta).square().sum()
        loss.backward()
        if method == "adam":
            optimizer.step()
        else:
            # The weighted residual already includes its averaging factors.
            jac = jacrev(errors)(theta.detach())
            tick = time.perf_counter()
            delta = direction(jac * math.sqrt(len(jac)), theta.grad, damping=0.1)
            solve_time += time.perf_counter() - tick
            with torch.no_grad():
                theta.add_(delta, alpha=-0.1)
    elapsed = time.perf_counter() - start
    final = errors(theta).square().sum().item()
    return first, final, elapsed, solve_time


if __name__ == "__main__":
    torch.set_num_threads(1)
    for method in ("adam", "natural"):
        first, last, total, solve = run(method)
        print(f"{method:8s}  loss {first:.5f} -> {last:.5f}  loop {total:.3f} s")
        if method == "natural":
            print(
                f"          direction solve {solve:.3f} s ({solve / total:.1%} of loop)"
            )
