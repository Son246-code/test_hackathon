"""Integration unit tests for solve_instance and end-to-end validation."""

import unittest

import checker
from nesting.packer import solve_instance


class TestSolver(unittest.TestCase):
    def test_empty_pieces(self) -> None:
        inp = {"L": 6000, "W": 1500, "pieces": []}
        out = solve_instance(inp, time_limit=5.0)
        res = checker.check_solution(inp, out)
        self.assertTrue(res["valid"], res["errors"])
        self.assertEqual(res["n"], 0)

    def test_oversized_piece_returns_zero_sets(self) -> None:
        inp = {
            "L": 6000,
            "W": 1500,
            "pieces": [{"id": "BIG", "quantity": 1, "vertices": [[0, 0], [2000, 0], [2000, 2000], [0, 2000]]}],
        }
        out = solve_instance(inp, time_limit=5.0)
        res = checker.check_solution(inp, out)
        self.assertTrue(res["valid"], res["errors"])
        self.assertEqual(res["n"], 0)

    def test_concave_pocket_nesting(self) -> None:
        # 105x105 sheet: 100x100 U-shape only leaves room for 40x40 box INSIDE its concave pocket
        u_shape = [[0, 0], [100, 0], [100, 100], [80, 100], [80, 20], [20, 20], [20, 100], [0, 100]]
        box = [[0, 0], [40, 0], [40, 40], [0, 40]]
        inp = {
            "L": 105,
            "W": 105,
            "pieces": [
                {"id": "U", "quantity": 1, "vertices": u_shape},
                {"id": "B", "quantity": 1, "vertices": box},
            ],
        }
        out = solve_instance(inp, time_limit=10.0)
        res = checker.check_solution(inp, out)
        self.assertTrue(res["valid"], res["errors"])
        self.assertEqual(res["n"], 1)

    def test_example_43_rectangles_and_circles(self) -> None:
        inp = {
            "L": 6000,
            "W": 1500,
            "pieces": [
                {"id": "R1", "quantity": 2, "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
                {"id": "C1", "quantity": 1, "radius": 50},
            ],
        }
        out = solve_instance(inp, time_limit=12.0)
        res = checker.check_solution(inp, out)
        self.assertTrue(res["valid"], res["errors"])
        self.assertGreaterEqual(res["n"], 200)


if __name__ == "__main__":
    unittest.main()
