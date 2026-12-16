# bsm-greeks

Zero-dependency MIT Python library and CLI implementing textbook **Black-Scholes-Merton (BSM)** option pricing, analytical **Greeks** (delta, gamma, theta, vega, rho), a bounded **Newton-Raphson/bisection implied volatility solver**, a **Cox-Ross-Rubinstein (CRR) American binomial tree** (`N <= 400`), and **options strategy payoff & breakeven analysis** (covered call, vertical spread, iron condor, and arbitrary multi-leg positions).

Published by [Options Trading Simulator](https://optionstradingsimulator.com/) — interactive browser calculators for [Black-Scholes pricing](https://optionstradingsimulator.com/black-scholes-calculator/), [covered calls](https://optionstradingsimulator.com/covered-call-calculator/), [options profit payoffs](https://optionstradingsimulator.com/options-profit-calculator/), and [pricing methodology](https://optionstradingsimulator.com/how-prices-are-calculated/).

> **Educational Disclaimer:** Simulated mathematical output for education only — not investment, financial, or trading advice. All inputs (`S`, `K`, `T`, `r`, `q`, `sigma`, `N`) are strictly caller-supplied. This package performs zero network requests and contains zero live market quotes or option chains.

## Features

- **Zero dependencies:** Uses Python's standard library (`math`) only — works anywhere Python 3.9+ runs.
- **European Black-Scholes-Merton (`bsm_price`, `bsm_greeks`):** Exact double-precision `math.erfc`-backed normal CDF, call & put prices, `d1`/`d2`, `N(d1)`/`N(d2)`, delta, gamma, theta (per year & per calendar day), vega (per 100% & per 1 vol point), rho (per 100% & per 1 rate point), and clean `T == 0` expiry handling.
- **Implied Volatility Solver (`implied_volatility`):** Hybrid safeguarded Newton-Raphson + bisection solver bounded at `<= 64` iterations.
- **CRR American Binomial Tree (`crr_american_price`):** Textbook Cox-Ross-Rubinstein backward induction with early-exercise checks, safely bounded at `1 <= N <= 400` steps.
- **Strategy Payoff & Breakeven Engine:** Ready-made helpers for `covered_call`, `vertical_spread`, `iron_condor`, and general `analyze_strategy`.
- **CLI with JSON output:** `bsm-greeks bsm`, `bsm-greeks iv`, `bsm-greeks crr`, `bsm-greeks covered-call`, `bsm-greeks vertical-spread`, `bsm-greeks iron-condor`.

## Installation

```bash
pip install .
```

## Quick Start (Python)

```python
from bsm_greeks import (
    bsm_greeks,
    crr_american_price,
    implied_volatility,
    covered_call,
    iron_condor,
)

# Hull textbook BSM example: S=42, K=40, T=0.5y, r=10%, q=0%, sigma=20%
res = bsm_greeks(right="call", spot=42, strike=40, years=0.5, rate=0.10, div_yield=0.0, vol=0.20)
print(round(res["price"], 4), round(res["delta"], 4))
# 4.7594 0.7791

# Solve implied volatility back from the theoretical price
iv = implied_volatility(right="call", spot=42, strike=40, years=0.5, rate=0.10, div_yield=0.0, target_price=res["price"])
print(round(iv["vol"], 6))
# 0.2

# Hull American put binomial example (N <= 400)
am = crr_american_price(right="put", spot=50, strike=50, years=5 / 12, rate=0.10, div_yield=0.0, vol=0.40, steps=100)
print(round(am["price"], 3))
# 4.278

# Covered call & iron condor payoff metrics
cc = covered_call(spot=100, strike=105, premium=2.50, days=30)
ic = iron_condor(spot=100, long_put_strike=90, short_put_strike=95, short_call_strike=105, long_call_strike=110, net_credit=1.65)
```

## Quick Start (CLI)

```bash
bsm-greeks bsm --right call --spot 42 --strike 40 --years 0.5 --rate 0.10 --vol 0.20
bsm-greeks iv --right call --spot 42 --strike 40 --years 0.5 --rate 0.10 --price 4.7594
bsm-greeks crr --right put --spot 50 --strike 50 --years 0.4166666667 --rate 0.10 --vol 0.40 --steps 100
bsm-greeks covered-call --spot 100 --strike 105 --premium 2.50 --days 30
bsm-greeks vertical-spread --right call --direction bull --long-strike 100 --short-strike 105 --long-premium 4.10 --short-premium 1.90
bsm-greeks iron-condor --long-put 90 --short-put 95 --short-call 105 --long-call 110 --net-credit 1.65
```

## Disclaimer

Simulated mathematical output for education only — not investment, financial, or trading advice.

## License

MIT — see [LICENSE](LICENSE).
