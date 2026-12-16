"""Command-line interface for bsm-greeks.

Simulated mathematical output for education only — not investment, financial, or trading advice.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .pricing import (
    bsm_greeks,
    covered_call,
    crr_american_price,
    implied_volatility,
    iron_condor,
    vertical_spread,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bsm-greeks",
        description=(
            "Textbook Black-Scholes-Merton, CRR American binomial, implied volatility, "
            "and strategy payoff calculator. Simulated mathematical output for education "
            "only — not investment, financial, or trading advice."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bsm = sub.add_parser("bsm", help="European BSM price and 5 Greeks")
    p_bsm.add_argument("--right", required=True, choices=["call", "put"])
    p_bsm.add_argument("--spot", required=True, type=float)
    p_bsm.add_argument("--strike", required=True, type=float)
    p_bsm.add_argument("--years", required=True, type=float)
    p_bsm.add_argument("--rate", type=float, default=0.0)
    p_bsm.add_argument("--yield", dest="div_yield", type=float, default=0.0)
    p_bsm.add_argument("--vol", required=True, type=float)

    p_iv = sub.add_parser("iv", help="Solve European BSM implied volatility")
    p_iv.add_argument("--right", required=True, choices=["call", "put"])
    p_iv.add_argument("--spot", required=True, type=float)
    p_iv.add_argument("--strike", required=True, type=float)
    p_iv.add_argument("--years", required=True, type=float)
    p_iv.add_argument("--rate", type=float, default=0.0)
    p_iv.add_argument("--yield", dest="div_yield", type=float, default=0.0)
    p_iv.add_argument("--price", dest="target_price", required=True, type=float)

    p_crr = sub.add_parser("crr", help="CRR American binomial option price (N <= 400)")
    p_crr.add_argument("--right", required=True, choices=["call", "put"])
    p_crr.add_argument("--spot", required=True, type=float)
    p_crr.add_argument("--strike", required=True, type=float)
    p_crr.add_argument("--years", required=True, type=float)
    p_crr.add_argument("--rate", type=float, default=0.0)
    p_crr.add_argument("--yield", dest="div_yield", type=float, default=0.0)
    p_crr.add_argument("--vol", required=True, type=float)
    p_crr.add_argument("--steps", type=int, default=200)

    p_cc = sub.add_parser("covered-call", help="Covered call payoff and return metrics")
    p_cc.add_argument("--spot", required=True, type=float)
    p_cc.add_argument("--strike", required=True, type=float)
    p_cc.add_argument("--premium", required=True, type=float)
    p_cc.add_argument("--contracts", type=int, default=1)
    p_cc.add_argument("--days", type=float, default=30.0)

    p_vs = sub.add_parser("vertical-spread", help="Vertical spread payoff metrics")
    p_vs.add_argument("--right", required=True, choices=["call", "put"])
    p_vs.add_argument("--direction", required=True, choices=["bull", "bear"])
    p_vs.add_argument("--long-strike", required=True, type=float)
    p_vs.add_argument("--short-strike", required=True, type=float)
    p_vs.add_argument("--long-premium", required=True, type=float)
    p_vs.add_argument("--short-premium", required=True, type=float)
    p_vs.add_argument("--contracts", type=int, default=1)

    p_ic = sub.add_parser("iron-condor", help="Short iron condor payoff metrics")
    p_ic.add_argument("--long-put", required=True, type=float)
    p_ic.add_argument("--short-put", required=True, type=float)
    p_ic.add_argument("--short-call", required=True, type=float)
    p_ic.add_argument("--long-call", required=True, type=float)
    p_ic.add_argument("--net-credit", required=True, type=float)
    p_ic.add_argument("--contracts", type=int, default=1)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "bsm":
            result = bsm_greeks(
                right=args.right,
                spot=args.spot,
                strike=args.strike,
                years=args.years,
                rate=args.rate,
                div_yield=args.div_yield,
                vol=args.vol,
            )
        elif args.command == "iv":
            result = implied_volatility(
                right=args.right,
                spot=args.spot,
                strike=args.strike,
                years=args.years,
                target_price=args.target_price,
                rate=args.rate,
                div_yield=args.div_yield,
            )
        elif args.command == "crr":
            result = crr_american_price(
                right=args.right,
                spot=args.spot,
                strike=args.strike,
                years=args.years,
                rate=args.rate,
                div_yield=args.div_yield,
                vol=args.vol,
                steps=args.steps,
            )
        elif args.command == "covered-call":
            result = covered_call(
                spot=args.spot,
                strike=args.strike,
                premium=args.premium,
                contracts=args.contracts,
                days=args.days,
            )
        elif args.command == "vertical-spread":
            result = vertical_spread(
                right=args.right,
                direction=args.direction,
                long_strike=args.long_strike,
                short_strike=args.short_strike,
                long_premium=args.long_premium,
                short_premium=args.short_premium,
                contracts=args.contracts,
            )
        elif args.command == "iron-condor":
            result = iron_condor(
                long_put_strike=args.long_put,
                short_put_strike=args.short_put,
                short_call_strike=args.short_call,
                long_call_strike=args.long_call,
                net_credit=args.net_credit,
                contracts=args.contracts,
            )
        else:
            parser.error(f"unknown command: {args.command}")
            return 2
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
