"""Unit tests for checker.py covering Section 4.3 examples and all failure modes."""

import copy
import math
import unittest

import checker


EXAMPLE_43_INPUT = {
    "L": 6000,
    "W": 1500,
    "pieces": [
        {"id": "R1", "quantity": 2, "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
        {"id": "C1", "quantity": 1, "radius": 50},
    ],
}

EXAMPLE_43_N1_OUTPUT = {
    "placements": [
        {"set_id": 1, "piece_id": "R1", "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
        {"set_id": 1, "piece_id": "R1", "vertices": [[180, 0], [180, 60], [100, 60], [100, 0]]},
        {"set_id": 1, "piece_id": "C1", "center": [260, 50]},
    ]
}


class TestChecker(unittest.TestCase):
    def test_example_43_n1_and_n2(self) -> None:
        res1 = checker.check_solution(EXAMPLE_43_INPUT, EXAMPLE_43_N1_OUTPUT)
        self.assertTrue(res1["valid"], res1["errors"])
        self.assertEqual(res1["n"], 1)
        expected_aset = 2 * (60 * 80) + math.pi * 50 * 50
        self.assertAlmostEqual(res1["A_set"], expected_aset, places=6)
        self.assertAlmostEqual(res1["WA"], 6000 * 1500 - expected_aset, places=6)

        n2_placements = copy.deepcopy(EXAMPLE_43_N1_OUTPUT["placements"])
        for pl in EXAMPLE_43_N1_OUTPUT["placements"]:
            pl2 = copy.deepcopy(pl)
            pl2["set_id"] = 2
            if "vertices" in pl2:
                pl2["vertices"] = [[x + 400, y] for x, y in pl2["vertices"]]
            else:
                pl2["center"] = [pl2["center"][0] + 400, pl2["center"][1]]
            n2_placements.append(pl2)

        res2 = checker.check_solution(EXAMPLE_43_INPUT, {"placements": n2_placements})
        self.assertTrue(res2["valid"], res2["errors"])
        self.assertEqual(res2["n"], 2)
        self.assertAlmostEqual(res2["WA"], 6000 * 1500 - 2 * expected_aset, places=6)

    def test_empty_placements_valid(self) -> None:
        res = checker.check_solution(EXAMPLE_43_INPUT, {"placements": []})
        self.assertTrue(res["valid"])
        self.assertEqual(res["n"], 0)
        self.assertEqual(res["WA"], 6000 * 1500)

    def test_concave_pocket_gap_pass_and_fail(self) -> None:
        # U-shape outer 100x100 with pocket [20, 80] x [20, 100]
        u_shape = [[0, 0], [100, 0], [100, 100], [80, 100], [80, 20], [20, 20], [20, 100], [0, 100]]
        small_box = [[0, 0], [50, 0], [50, 50], [0, 50]]
        inp = {
            "L": 1000,
            "W": 1000,
            "pieces": [
                {"id": "U", "quantity": 1, "vertices": u_shape},
                {"id": "B", "quantity": 1, "vertices": small_box},
            ],
        }
        # Pocket is x in [20, 80], y >= 20 -> placing 50x50 box at x=25, y=21.05 gives gap = 1.05 >= 1.0
        out_ok = {
            "placements": [
                {"set_id": 1, "piece_id": "U", "vertices": u_shape},
                {"set_id": 1, "piece_id": "B", "vertices": [[25, 21.05], [75, 21.05], [75, 71.05], [25, 71.05]]},
            ]
        }
        res_ok = checker.check_solution(inp, out_ok)
        self.assertTrue(res_ok["valid"], res_ok["errors"])
        self.assertEqual(res_ok["n"], 1)

        # Placing at y=20.95 gives gap 0.95 < 1.0 -> invalid
        out_bad = {
            "placements": [
                {"set_id": 1, "piece_id": "U", "vertices": u_shape},
                {"set_id": 1, "piece_id": "B", "vertices": [[25, 20.95], [75, 20.95], [75, 70.95], [25, 70.95]]},
            ]
        }
        res_bad = checker.check_solution(inp, out_bad)
        self.assertFalse(res_bad["valid"])
        self.assertEqual(res_bad["n"], 0)
        self.assertEqual(res_bad["WA"], 1000 * 1000)

    def test_reflection_and_scaling_rejected(self) -> None:
        l_shape = [[0, 0], [40, 0], [40, 10], [10, 10], [10, 30], [0, 30]]
        inp = {"L": 500, "W": 500, "pieces": [{"id": "L", "quantity": 1, "vertices": l_shape}]}

        # Mirror across x=0 shifted right
        reflected = [[100 - x, y] for x, y in l_shape]
        res_ref = checker.check_solution(inp, {"placements": [{"set_id": 1, "piece_id": "L", "vertices": reflected}]})
        self.assertFalse(res_ref["valid"])
        self.assertEqual(res_ref["n"], 0)

        # Scaled by 1.001
        scaled = [[x * 1.001, y * 1.001] for x, y in l_shape]
        res_scale = checker.check_solution(inp, {"placements": [{"set_id": 1, "piece_id": "L", "vertices": scaled}]})
        self.assertFalse(res_scale["valid"])

    def test_incomplete_set_rejected(self) -> None:
        out = copy.deepcopy(EXAMPLE_43_N1_OUTPUT)
        out["placements"].pop()  # Remove C1
        res = checker.check_solution(EXAMPLE_43_INPUT, out)
        self.assertFalse(res["valid"])
        self.assertEqual(res["n"], 0)
        self.assertEqual(res["WA"], 6000 * 1500)

    def test_out_of_bounds_by_2e6_rejected(self) -> None:
        inp = {"L": 500, "W": 500, "pieces": [{"id": "B", "quantity": 1, "vertices": [[0, 0], [50, 0], [50, 50], [0, 50]]}]}
        out = {"placements": [{"set_id": 1, "piece_id": "B", "vertices": [[-2e-6, 0], [50 - 2e-6, 0], [50 - 2e-6, 50], [-2e-6, 50]]}]}
        res = checker.check_solution(inp, out)
        self.assertFalse(res["valid"])

    def test_circle_polygon_overlap_and_containment_rejected(self) -> None:
        big_box = [[0, 0], [200, 0], [200, 200], [0, 200]]
        small_box = [[0, 0], [20, 0], [20, 20], [0, 20]]
        inp = {
            "L": 500,
            "W": 500,
            "pieces": [
                {"id": "BIG", "quantity": 1, "vertices": big_box},
                {"id": "SM", "quantity": 1, "vertices": small_box},
                {"id": "C", "quantity": 1, "radius": 10},
            ],
        }
        # SM inside BIG (no edge crossings, strictly contained) -> invalid!
        out_contain = {
            "placements": [
                {"set_id": 1, "piece_id": "BIG", "vertices": big_box},
                {"set_id": 1, "piece_id": "SM", "vertices": [[50, 50], [70, 50], [70, 70], [50, 70]]},
                {"set_id": 1, "piece_id": "C", "center": [300, 300]},
            ]
        }
        res_contain = checker.check_solution(inp, out_contain)
        self.assertFalse(res_contain["valid"])

        # Circle center inside BIG -> invalid!
        out_circ = {
            "placements": [
                {"set_id": 1, "piece_id": "BIG", "vertices": big_box},
                {"set_id": 1, "piece_id": "SM", "vertices": [[300, 0], [320, 0], [320, 20], [300, 20]]},
                {"set_id": 1, "piece_id": "C", "center": [100, 100]},
            ]
        }
        res_circ = checker.check_solution(inp, out_circ)
        self.assertFalse(res_circ["valid"])


if __name__ == "__main__":
    unittest.main()
