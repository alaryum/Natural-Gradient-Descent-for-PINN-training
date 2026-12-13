import math
import unittest

import torch

from helmholtz import direction, exact, grid, residual, run


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_solution_has_zero_residual(self):
        x, _ = grid(6)
        self.assertLess(residual(exact, x).abs().max().item(), 1e-10)

    def test_grid_separates_edges_and_interior(self):
        interior, edge = grid(6)
        self.assertEqual((len(interior), len(edge)), (16, 20))
        self.assertEqual(torch.cat([interior, edge]).unique(dim=0).shape[0], 36)

    def test_both_branches_match_parameter_space_solve(self):
        rng = torch.Generator().manual_seed(5)
        for n, p in ((4, 13), (6, 6), (13, 4)):
            with self.subTest(shape=(n, p)):
                j = torch.randn(n, p, generator=rng, dtype=torch.float64)
                g = torch.randn(p, generator=rng, dtype=torch.float64)
                ref = torch.linalg.solve(
                    j.T @ j / n + 0.1 * torch.eye(p, dtype=j.dtype), g
                )
                torch.testing.assert_close(
                    direction(j, g, 0.1), ref, rtol=1e-10, atol=1e-10
                )

    def test_damping_handles_rank_deficiency(self):
        j = torch.zeros(3, 8)
        g = torch.ones(8)
        torch.testing.assert_close(direction(j, g, 0.25), 4 * g)

    def test_invalid_damping(self):
        for value in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                direction(torch.eye(3), torch.ones(3), value)

    def test_methods_start_together_and_move(self):
        a = run("adam", steps=2)
        b = run("natural", steps=2)
        self.assertEqual(a[0], b[0])
        for before, after, _, _ in (a, b):
            self.assertTrue(math.isfinite(after))
            self.assertNotEqual(before, after)
