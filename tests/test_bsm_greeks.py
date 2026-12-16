"""Unit tests for bsm-greeks verifying textbook fixtures, put-call parity,
expiry handling, implied volatility, CRR binomial bounds, strategy payoffs, and CLI."""

from __future__ import annotations

import io
import json
import math
import unittest
from contextlib import redirect_stdout

from bsm_greeks import (
    DISCLAIMER,
    analyze_strategy,
    bsm_greeks,
    bsm_price,
    covered_call,
    crr_american_price,
    implied_volatility,
    iron_condor,
    vertical_spread,
)
from bsm_greeks.cli import main as cli_main


class TestBsmGreeks(unittest.TestCase):
    def test_hull_and_haug_textbook_benchmarks(self) -> None:
        # Hull BSM call & put (S=42, K=40, T=0.5, r=0.10, q=0, sigma=0.20)
        c = bsm_greeks("call", 42, 40, 0.5, 0.10, 0.0, 0.20)
        p = bsm_greeks("put", 42, 40, 0.5, 0.10, 0.0, 0.20)
        self.assertAlmostEqual(round(c["price"], 2), 4.76, places=2)
        self.assertAlmostEqual(round(p["price"], 2), 0.81, places=2)
        self.assertEqual(c["disclaimer"], DISCLAIMER)

        # Haug first BSM example (S=60, K=65, T=0.25, r=0.08, q=0, sigma=0.30 -> 2.1334)
        haug = bsm_price("call", 60, 65, 0.25, 0.08, 0.0, 0.30)
        self.assertAlmostEqual(round(haug, 4), 2.1334, places=4)

        # Hull index dividend-yield call (S=930, K=900, T=2/12, r=0.08, q=0.03, sigma=0.20 -> 51.83)
        idx_call = bsm_price("call", 930, 900, 2 / 12, 0.08, 0.03, 0.20)
        self.assertAlmostEqual(round(idx_call, 2), 51.83, places=2)

    def test_put_call_parity_and_greeks_relations(self) -> None:
        S, K, T, r, q, v = 105.0, 100.0, 0.75, 0.045, 0.015, 0.28
        c = bsm_greeks("call", S, K, T, r, q, v)
        p = bsm_greeks("put", S, K, T, r, q, v)
        lhs = c["price"] - p["price"]
        rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
        self.assertAlmostEqual(lhs, rhs, places=12)
        self.assertAlmostEqual(c["delta"] - p["delta"], math.exp(-q * T), places=12)
        self.assertAlmostEqual(c["gamma"], p["gamma"], places=12)
        self.assertAlmostEqual(c["vega"], p["vega"], places=12)

    def test_expiry_t_zero_handling(self) -> None:
        itm_call = bsm_greeks("call", 110, 100, 0.0, 0.05, 0.0, 0.25)
        self.assertEqual(itm_call["price"], 10.0)
        self.assertEqual(itm_call["delta"], 1.0)
        self.assertEqual(itm_call["gamma"], 0.0)
        self.assertEqual(itm_call["theta_per_day"], 0.0)

        atm_put = bsm_greeks("put", 100, 100, 0.0, 0.05, 0.0, 0.25)
        self.assertEqual(atm_put["price"], 0.0)
        self.assertEqual(atm_put["delta"], -0.5)

        otm_put = bsm_greeks("put", 110, 100, 0.0, 0.05, 0.0, 0.25)
        self.assertEqual(otm_put["price"], 0.0)
        self.assertEqual(otm_put["delta"], 0.0)

    def test_implied_volatility_round_trip(self) -> None:
        for right in ("call", "put"):
            for target_vol in (0.12, 0.35, 0.85):
                px = bsm_price(right, 100, 105, 45 / 365, 0.04, 0.01, target_vol)
                res = implied_volatility(right, 100, 105, 45 / 365, px, 0.04, 0.01)
                self.assertTrue(res["converged"])
                self.assertLessEqual(res["iterations"], 64)
                self.assertAlmostEqual(res["vol"], target_vol, places=8)
                self.assertEqual(res["disclaimer"], DISCLAIMER)

    def test_crr_american_put_hull_benchmarks_and_bounds(self) -> None:
        # Hull American put: S=50, K=50, T=5/12, r=0.10, q=0, sigma=0.40
        p5 = crr_american_price("put", 50, 50, 5 / 12, 0.10, 0.0, 0.40, steps=5)
        p30 = crr_american_price("put", 50, 50, 5 / 12, 0.10, 0.0, 0.40, steps=30)
        p50 = crr_american_price("put", 50, 50, 5 / 12, 0.10, 0.0, 0.40, steps=50)
        p100 = crr_american_price("put", 50, 50, 5 / 12, 0.10, 0.0, 0.40, steps=100)
        self.assertAlmostEqual(round(p5["price"], 2), 4.49, places=2)
        self.assertAlmostEqual(round(p30["price"], 3), 4.263, places=3)
        self.assertAlmostEqual(round(p50["price"], 3), 4.272, places=3)
        self.assertAlmostEqual(round(p100["price"], 3), 4.278, places=3)
        self.assertGreater(p100["early_exercise_premium"], 0.0)
        self.assertEqual(p100["disclaimer"], DISCLAIMER)

        with self.assertRaises(ValueError):
            crr_american_price("put", 50, 50, 0.5, 0.10, 0.0, 0.40, steps=401)
        with self.assertRaises(ValueError):
            crr_american_price("put", 50, 50, 0.5, 0.10, 0.0, 0.40, steps=0)

    def test_input_validation_bounds(self) -> None:
        with self.assertRaises(ValueError):
            bsm_price("call", 0, 100, 0.5, 0.04, 0.0, 0.2)
        with self.assertRaises(ValueError):
            bsm_price("call", 100, -10, 0.5, 0.04, 0.0, 0.2)
        with self.assertRaises(ValueError):
            bsm_price("call", 100, 100, -0.1, 0.04, 0.0, 0.2)
        with self.assertRaises(ValueError):
            bsm_price("call", 100, 100, 0.5, 0.04, 0.0, 0.0)
        with self.assertRaises(ValueError):
            bsm_price("call", float("nan"), 100, 0.5, 0.04, 0.0, 0.2)
        with self.assertRaises(ValueError):
            implied_volatility("call", 100, 100, 0.0, 2.0)
        with self.assertRaises(ValueError):
            implied_volatility("call", 100, 100, 0.5, 5.0, max_iter=65)

    def test_strategies_covered_call_spread_and_iron_condor(self) -> None:
        cc = covered_call(spot=100, strike=105, premium=2.50, contracts=1, days=30)
        self.assertAlmostEqual(cc["premium_income"], 250.0, places=6)
        self.assertAlmostEqual(cc["breakeven"], 97.50, places=6)
        self.assertAlmostEqual(cc["max_gain"], 750.0, places=6)
        self.assertAlmostEqual(cc["max_loss"], 9750.0, places=6)
        self.assertEqual(cc["disclaimer"], DISCLAIMER)

        vs = vertical_spread("call", "bull", 100, 105, 4.20, 1.80, contracts=1)
        self.assertAlmostEqual(vs["net_debit"], 240.0, places=6)
        self.assertAlmostEqual(vs["max_gain"], 260.0, places=6)
        self.assertAlmostEqual(vs["max_loss"], 240.0, places=6)
        self.assertEqual(vs["breakevens"], [102.4])

        ic = iron_condor(90, 95, 105, 110, net_credit=1.65, contracts=1)
        self.assertAlmostEqual(ic["max_gain"], 165.0, places=6)
        self.assertAlmostEqual(ic["max_loss"], 335.0, places=6)
        self.assertEqual(ic["breakevens"], [93.35, 106.65])

        custom = analyze_strategy(
            legs=[{"right": "call", "strike": 100, "qty": 1, "premium": 3.0}],
            spot_grid=[95, 100, 103, 110],
        )
        self.assertEqual(custom["max_gain"], "unlimited")
        self.assertAlmostEqual(custom["max_loss"], 300.0, places=6)
        self.assertEqual(custom["breakevens"], [103.0])

    def test_cli_json_commands(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                ["bsm", "--right", "call", "--spot", "42", "--strike", "40", "--years", "0.5", "--rate", "0.10", "--vol", "0.20"]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertAlmostEqual(round(data["price"], 2), 4.76, places=2)
        self.assertEqual(data["disclaimer"], DISCLAIMER)


if __name__ == "__main__":
    unittest.main()
