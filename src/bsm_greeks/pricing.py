"""Pure-Python Black-Scholes-Merton, CRR American binomial, implied volatility,
and options strategy payoff engine.

All inputs are strictly caller-supplied. Zero network calls, zero live market feeds.
Simulated mathematical output for education only — not investment, financial, or trading advice.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple, Union

DISCLAIMER = (
    "Simulated mathematical output for education only — not investment, "
    "financial, or trading advice."
)

DAYS_PER_YEAR = 365.0
MAX_CRR_STEPS = 400
MAX_IV_ITERATIONS = 64
MAX_SPOT_OR_STRIKE = 1e9
MAX_YEARS = 50.0
MAX_VOL = 10.0
MIN_IV_VOL = 1e-4
MAX_IV_VOL = 5.0

_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _check_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    return val


def _validate_right(right: str) -> str:
    if not isinstance(right, str):
        raise ValueError("right must be 'call' or 'put'")
    r = right.strip().lower()
    if r not in ("call", "put"):
        raise ValueError("right must be 'call' or 'put'")
    return r


def _validate_common(
    right: str,
    spot: float,
    strike: float,
    years: float,
    rate: float,
    div_yield: float,
    vol: Optional[float] = None,
) -> Tuple[str, float, float, float, float, float, Optional[float]]:
    r_clean = _validate_right(right)
    s = _check_finite("spot", spot)
    k = _check_finite("strike", strike)
    t = _check_finite("years", years)
    rf = _check_finite("rate", rate)
    q = _check_finite("div_yield", div_yield)

    if s <= 0.0 or s > MAX_SPOT_OR_STRIKE:
        raise ValueError(f"spot must be in (0, {MAX_SPOT_OR_STRIKE:g}]")
    if k <= 0.0 or k > MAX_SPOT_OR_STRIKE:
        raise ValueError(f"strike must be in (0, {MAX_SPOT_OR_STRIKE:g}]")
    if t < 0.0 or t > MAX_YEARS:
        raise ValueError(f"years must be in [0, {MAX_YEARS:g}]")
    if rf < -1.0 or rf > 1.0:
        raise ValueError("rate must be in [-1.0, 1.0]")
    if q < -1.0 or q > 1.0:
        raise ValueError("div_yield must be in [-1.0, 1.0]")

    v: Optional[float] = None
    if vol is not None:
        v = _check_finite("vol", vol)
        if v <= 0.0 or v > MAX_VOL:
            raise ValueError(f"vol must be in (0, {MAX_VOL:g}]")

    return r_clean, s, k, t, rf, q, v


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function N(x)."""
    val = _check_finite("x", x)
    return 0.5 * math.erfc(-val * _INV_SQRT_2)


def norm_pdf(x: float) -> float:
    """Standard normal probability density function n(x)."""
    val = _check_finite("x", x)
    return math.exp(-0.5 * val * val) * _INV_SQRT_2PI


def intrinsic_value(right: str, spot: float, strike: float) -> float:
    """Immediate exercise (expiry) intrinsic value per share."""
    r = _validate_right(right)
    s = _check_finite("spot", spot)
    k = _check_finite("strike", strike)
    if s < 0.0 or k <= 0.0:
        raise ValueError("spot must be >= 0 and strike must be > 0")
    return max(s - k, 0.0) if r == "call" else max(k - s, 0.0)


def bsm_price(
    right: str,
    spot: float,
    strike: float,
    years: float,
    rate: float = 0.0,
    div_yield: float = 0.0,
    vol: float = 0.2,
) -> float:
    """European Black-Scholes-Merton theoretical option price per share."""
    r_clean, s, k, t, rf, q, v = _validate_common(
        right, spot, strike, years, rate, div_yield, vol
    )
    assert v is not None
    if t == 0.0:
        return intrinsic_value(r_clean, s, k)

    sqrt_t = math.sqrt(t)
    sigma_sqrt_t = v * sqrt_t
    d1 = (math.log(s / k) + (rf - q + 0.5 * v * v) * t) / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t
    disc_q = math.exp(-q * t)
    disc_r = math.exp(-rf * t)

    if r_clean == "call":
        return max(0.0, s * disc_q * norm_cdf(d1) - k * disc_r * norm_cdf(d2))
    return max(0.0, k * disc_r * norm_cdf(-d2) - s * disc_q * norm_cdf(-d1))


def bsm_greeks(
    right: str,
    spot: float,
    strike: float,
    years: float,
    rate: float = 0.0,
    div_yield: float = 0.0,
    vol: float = 0.2,
) -> Dict[str, Union[float, str, None]]:
    """European Black-Scholes-Merton theoretical price, d1/d2, and all five Greeks."""
    r_clean, s, k, t, rf, q, v = _validate_common(
        right, spot, strike, years, rate, div_yield, vol
    )
    assert v is not None

    if t == 0.0:
        intr = intrinsic_value(r_clean, s, k)
        call_delta = 1.0 if s > k else (0.5 if s == k else 0.0)
        delta = call_delta if r_clean == "call" else call_delta - 1.0
        return {
            "right": r_clean,
            "style": "european",
            "spot": s,
            "strike": k,
            "years": 0.0,
            "rate": rf,
            "div_yield": q,
            "vol": v,
            "price": intr,
            "intrinsic": intr,
            "time_value": 0.0,
            "d1": None,
            "d2": None,
            "delta": delta,
            "gamma": 0.0,
            "theta_per_year": 0.0,
            "theta_per_day": 0.0,
            "vega": 0.0,
            "vega_per_point": 0.0,
            "rho": 0.0,
            "rho_per_point": 0.0,
            "disclaimer": DISCLAIMER,
        }

    sqrt_t = math.sqrt(t)
    sigma_sqrt_t = v * sqrt_t
    d1 = (math.log(s / k) + (rf - q + 0.5 * v * v) * t) / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t
    disc_q = math.exp(-q * t)
    disc_r = math.exp(-rf * t)
    nd1 = norm_cdf(d1)
    nd2 = norm_cdf(d2)
    n_neg_d1 = norm_cdf(-d1)
    n_neg_d2 = norm_cdf(-d2)
    pdf_d1 = norm_pdf(d1)

    if r_clean == "call":
        price = max(0.0, s * disc_q * nd1 - k * disc_r * nd2)
        delta = disc_q * nd1
        theta_year = (
            -(s * disc_q * pdf_d1 * v) / (2.0 * sqrt_t)
            - rf * k * disc_r * nd2
            + q * s * disc_q * nd1
        )
        rho = k * t * disc_r * nd2
    else:
        price = max(0.0, k * disc_r * n_neg_d2 - s * disc_q * n_neg_d1)
        delta = disc_q * (nd1 - 1.0)
        theta_year = (
            -(s * disc_q * pdf_d1 * v) / (2.0 * sqrt_t)
            + rf * k * disc_r * n_neg_d2
            - q * s * disc_q * n_neg_d1
        )
        rho = -k * t * disc_r * n_neg_d2

    gamma = (disc_q * pdf_d1) / (s * sigma_sqrt_t)
    vega = s * disc_q * pdf_d1 * sqrt_t
    intr = intrinsic_value(r_clean, s, k)

    return {
        "right": r_clean,
        "style": "european",
        "spot": s,
        "strike": k,
        "years": t,
        "rate": rf,
        "div_yield": q,
        "vol": v,
        "price": price,
        "intrinsic": intr,
        "time_value": max(0.0, price - intr),
        "d1": d1,
        "d2": d2,
        "delta": delta,
        "gamma": gamma,
        "theta_per_year": theta_year,
        "theta_per_day": theta_year / DAYS_PER_YEAR,
        "vega": vega,
        "vega_per_point": vega / 100.0,
        "rho": rho,
        "rho_per_point": rho / 100.0,
        "disclaimer": DISCLAIMER,
    }


def implied_volatility(
    right: str,
    spot: float,
    strike: float,
    years: float,
    target_price: float,
    rate: float = 0.0,
    div_yield: float = 0.0,
    tol: float = 1e-9,
    max_iter: int = MAX_IV_ITERATIONS,
) -> Dict[str, Union[float, int, bool, str]]:
    """Solve European Black-Scholes implied volatility using safeguarded Newton-Raphson + bisection.

    Iterations are strictly bounded at <= 64.
    """
    r_clean, s, k, t, rf, q, _ = _validate_common(
        right, spot, strike, years, rate, div_yield, vol=None
    )
    target = _check_finite("target_price", target_price)
    tolerance = _check_finite("tol", tol)
    if target < 0.0:
        raise ValueError("target_price must be >= 0")
    if tolerance <= 0.0:
        raise ValueError("tol must be > 0")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int):
        raise ValueError("max_iter must be an integer")
    if max_iter < 1 or max_iter > MAX_IV_ITERATIONS:
        raise ValueError(f"max_iter must be in [1, {MAX_IV_ITERATIONS}]")
    if t == 0.0:
        raise ValueError("cannot solve implied volatility at expiry (years == 0)")

    lo = MIN_IV_VOL
    hi = MAX_IV_VOL
    p_lo = bsm_price(r_clean, s, k, t, rf, q, lo)
    p_hi = bsm_price(r_clean, s, k, t, rf, q, hi)

    if target < p_lo - 1e-12:
        raise ValueError(
            f"target_price ({target:.6g}) is below minimum BSM bound ({p_lo:.6g})"
        )
    if target > p_hi + 1e-12:
        raise ValueError(
            f"target_price ({target:.6g}) is above maximum BSM bound ({p_hi:.6g})"
        )

    if abs(target - p_lo) <= tolerance:
        return {
            "right": r_clean,
            "target_price": target,
            "vol": lo,
            "iterations": 0,
            "converged": True,
            "price_error": abs(p_lo - target),
            "disclaimer": DISCLAIMER,
        }
    if abs(target - p_hi) <= tolerance:
        return {
            "right": r_clean,
            "target_price": target,
            "vol": hi,
            "iterations": 0,
            "converged": True,
            "price_error": abs(p_hi - target),
            "disclaimer": DISCLAIMER,
        }

    # Initial guess: Brenner-Subrahmanyam clamped inside [lo, hi]
    guess = math.sqrt(2.0 * math.pi / t) * (target / s)
    sigma = min(max(guess, lo + 1e-4), hi - 1e-4)

    iterations = 0
    converged = False
    err = float("inf")

    for i in range(1, max_iter + 1):
        iterations = i
        g = bsm_greeks(r_clean, s, k, t, rf, q, sigma)
        px = float(g["price"])  # type: ignore[arg-type]
        vega = float(g["vega"])  # type: ignore[arg-type]
        diff = px - target
        err = abs(diff)

        if err <= tolerance:
            converged = True
            break

        if diff < 0.0:
            lo = sigma
        else:
            hi = sigma

        if hi - lo <= 1e-13:
            converged = True
            sigma = 0.5 * (lo + hi)
            break

        if vega > 1e-12:
            candidate = sigma - diff / vega
            if lo < candidate < hi:
                sigma = candidate
                continue
        sigma = 0.5 * (lo + hi)

    final_px = bsm_price(r_clean, s, k, t, rf, q, sigma)
    err = abs(final_px - target)
    if err <= tolerance:
        converged = True

    return {
        "right": r_clean,
        "target_price": target,
        "vol": sigma,
        "iterations": iterations,
        "converged": converged,
        "price_error": err,
        "disclaimer": DISCLAIMER,
    }


def crr_american_price(
    right: str,
    spot: float,
    strike: float,
    years: float,
    rate: float = 0.0,
    div_yield: float = 0.0,
    vol: float = 0.2,
    steps: int = 200,
) -> Dict[str, Union[float, int, str]]:
    """Cox-Ross-Rubinstein (CRR) binomial tree theoretical price for an American option.

    Number of binomial steps is strictly bounded at 1 <= steps <= 400.
    """
    r_clean, s, k, t, rf, q, v = _validate_common(
        right, spot, strike, years, rate, div_yield, vol
    )
    assert v is not None
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise ValueError("steps must be an integer")
    if steps < 1 or steps > MAX_CRR_STEPS:
        raise ValueError(f"steps must be in [1, {MAX_CRR_STEPS}]")

    intr = intrinsic_value(r_clean, s, k)
    if t == 0.0:
        return {
            "right": r_clean,
            "style": "american",
            "model": "crr_binomial",
            "spot": s,
            "strike": k,
            "years": 0.0,
            "rate": rf,
            "div_yield": q,
            "vol": v,
            "steps": steps,
            "price": intr,
            "european_price": intr,
            "early_exercise_premium": 0.0,
            "disclaimer": DISCLAIMER,
        }

    dt = t / steps
    u = math.exp(v * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((rf - q) * dt)
    p = (growth - d) / (u - d)
    if not (0.0 <= p <= 1.0):
        raise ValueError(
            "risk-neutral probability outside [0, 1]; increase steps or adjust rate/vol"
        )
    disc = math.exp(-rf * dt)
    disc_p = disc * p
    disc_q = disc * (1.0 - p)
    sign = 1.0 if r_clean == "call" else -1.0

    # Terminal payoffs at step N
    values: List[float] = [
        max(sign * (s * (u ** (steps - 2 * j)) - k), 0.0)
        for j in range(steps + 1)
    ]

    # Backward induction with American early exercise check
    for i in range(steps - 1, -1, -1):
        for j in range(i + 1):
            hold = disc_p * values[j] + disc_q * values[j + 1]
            exercise = sign * (s * (u ** (i - 2 * j)) - k)
            values[j] = exercise if exercise > hold else hold

    am_price = values[0]
    eu_price = bsm_price(r_clean, s, k, t, rf, q, v)
    return {
        "right": r_clean,
        "style": "american",
        "model": "crr_binomial",
        "spot": s,
        "strike": k,
        "years": t,
        "rate": rf,
        "div_yield": q,
        "vol": v,
        "steps": steps,
        "price": am_price,
        "european_price": eu_price,
        "early_exercise_premium": max(0.0, am_price - eu_price),
        "disclaimer": DISCLAIMER,
    }


def analyze_strategy(
    legs: Iterable[Dict[str, Union[str, float, int]]],
    shares: int = 0,
    share_cost: float = 0.0,
    multiplier: int = 100,
    spot_grid: Optional[Iterable[float]] = None,
) -> Dict[str, object]:
    """Compute exact expiry P&L, breakevens, max gain, and max loss for a multi-leg strategy.

    Each leg dict requires:
      - right: 'call' or 'put'
      - strike: float > 0
      - qty: int (positive for long contracts, negative for short contracts)
      - premium: float >= 0 (entry price per share)
    """
    if isinstance(shares, bool) or not isinstance(shares, int):
        raise ValueError("shares must be an integer")
    if isinstance(multiplier, bool) or not isinstance(multiplier, int) or multiplier <= 0:
        raise ValueError("multiplier must be a positive integer")
    sc = _check_finite("share_cost", share_cost)
    if sc < 0.0:
        raise ValueError("share_cost must be >= 0")

    parsed_legs = []
    for idx, leg in enumerate(legs):
        if not isinstance(leg, dict):
            raise ValueError(f"leg {idx} must be a dict")
        r = _validate_right(str(leg["right"]))
        k = _check_finite(f"leg[{idx}].strike", float(leg["strike"]))
        if k <= 0.0 or k > MAX_SPOT_OR_STRIKE:
            raise ValueError(f"leg[{idx}].strike must be in (0, {MAX_SPOT_OR_STRIKE:g}]")
        qty_raw = leg["qty"]
        if isinstance(qty_raw, bool) or not isinstance(qty_raw, int) or qty_raw == 0:
            raise ValueError(f"leg[{idx}].qty must be a non-zero integer")
        prem = _check_finite(f"leg[{idx}].premium", float(leg["premium"]))
        if prem < 0.0:
            raise ValueError(f"leg[{idx}].premium must be >= 0")
        parsed_legs.append({"right": r, "strike": k, "qty": qty_raw, "premium": prem})

    if not parsed_legs and shares == 0:
        raise ValueError("strategy must contain at least one leg or non-zero shares")
    if len(parsed_legs) > 8:
        raise ValueError("strategy supports at most 8 option legs")

    net_option_debit = sum(
        leg["qty"] * multiplier * leg["premium"] for leg in parsed_legs
    )
    total_cost = net_option_debit + shares * sc

    def expiry_pnl(s_exp: float) -> float:
        val = shares * s_exp
        for leg in parsed_legs:
            val += leg["qty"] * multiplier * intrinsic_value(leg["right"], s_exp, leg["strike"])
        return val - total_cost

    # Piecewise linear traversal across sorted strikes (matches site engine/pricing/position.ts)
    slope = float(shares)
    slope_changes: Dict[float, float] = {}
    for leg in parsed_legs:
        units = float(leg["qty"] * multiplier)
        if leg["right"] == "put":
            slope -= units
        slope_changes[leg["strike"]] = slope_changes.get(leg["strike"], 0.0) + units

    left = 0.0
    profit = expiry_pnl(0.0)
    min_pnl = profit
    max_pnl = profit
    breakevens: List[float] = []

    for strike in sorted(slope_changes.keys()):
        change = slope_changes[strike]
        if change == 0.0:
            continue
        nxt = profit + slope * (strike - left)
        if abs(profit) < 1e-12 and strike > left:
            breakevens.append(round(left, 6))
        elif profit * nxt < 0.0:
            breakevens.append(round(left - profit / slope, 6))
        if nxt < min_pnl:
            min_pnl = nxt
        if nxt > max_pnl:
            max_pnl = nxt
        left = strike
        profit = nxt
        slope += change

    if abs(profit) < 1e-12:
        breakevens.append(round(left, 6))
    elif profit * slope < 0.0:
        breakevens.append(round(left - profit / slope, 6))

    # Deduplicate sorted breakevens
    unique_be: List[float] = []
    for b in sorted(breakevens):
        if not unique_be or abs(b - unique_be[-1]) > 1e-6:
            unique_be.append(b)

    max_gain: Union[float, str] = "unlimited" if slope > 0.0 else max(0.0, max_pnl)
    max_loss: Union[float, str] = "unlimited" if slope < 0.0 else max(0.0, -min_pnl)

    result: Dict[str, object] = {
        "legs": parsed_legs,
        "shares": shares,
        "share_cost": sc,
        "multiplier": multiplier,
        "net_option_debit": net_option_debit,
        "net_option_credit": -net_option_debit,
        "max_gain": max_gain,
        "max_loss": max_loss,
        "breakevens": unique_be,
        "disclaimer": DISCLAIMER,
    }
    if spot_grid is not None:
        curve = []
        for sp in spot_grid:
            sp_f = _check_finite("spot_grid item", float(sp))
            if sp_f < 0.0:
                raise ValueError("spot_grid values must be >= 0")
            curve.append({"spot": sp_f, "pnl": expiry_pnl(sp_f)})
        result["payoff_curve"] = curve
    return result


def covered_call(
    spot: float,
    strike: float,
    premium: float,
    contracts: int = 1,
    days: float = 30.0,
    multiplier: int = 100,
) -> Dict[str, object]:
    """Covered call strategy analysis (long 100*contracts shares + short contracts calls)."""
    s = _check_finite("spot", spot)
    k = _check_finite("strike", strike)
    prem = _check_finite("premium", premium)
    d = _check_finite("days", days)
    if s <= 0.0 or k <= 0.0:
        raise ValueError("spot and strike must be > 0")
    if prem < 0.0:
        raise ValueError("premium must be >= 0")
    if d <= 0.0:
        raise ValueError("days must be > 0")
    if isinstance(contracts, bool) or not isinstance(contracts, int) or contracts <= 0:
        raise ValueError("contracts must be a positive integer")

    shares = contracts * multiplier
    base = analyze_strategy(
        legs=[{"right": "call", "strike": k, "qty": -contracts, "premium": prem}],
        shares=shares,
        share_cost=s,
        multiplier=multiplier,
    )
    net_outlay = shares * (s - prem)
    premium_income = shares * prem
    gain_if_unchanged = shares * (min(s, k) - s + prem)
    gain_if_called = shares * (k - s + prem)
    ret_unchanged = gain_if_unchanged / net_outlay if net_outlay > 0.0 else 0.0
    ret_called = gain_if_called / net_outlay if net_outlay > 0.0 else 0.0
    ann_called = ret_called * (DAYS_PER_YEAR / d)

    return {
        "strategy": "covered_call",
        "spot": s,
        "strike": k,
        "premium": prem,
        "contracts": contracts,
        "shares": shares,
        "days": d,
        "premium_income": premium_income,
        "net_debit": net_outlay,
        "breakeven": s - prem,
        "max_gain": base["max_gain"],
        "max_loss": base["max_loss"],
        "return_if_unchanged_pct": ret_unchanged * 100.0,
        "return_if_called_pct": ret_called * 100.0,
        "annualized_return_if_called_pct": ann_called * 100.0,
        "disclaimer": DISCLAIMER,
    }


def vertical_spread(
    right: str,
    direction: str,
    long_strike: float,
    short_strike: float,
    long_premium: float,
    short_premium: float,
    contracts: int = 1,
    multiplier: int = 100,
) -> Dict[str, object]:
    """Vertical option spread (bull/bear call/put debit or credit spread)."""
    r = _validate_right(right)
    dir_clean = direction.strip().lower()
    if dir_clean not in ("bull", "bear"):
        raise ValueError("direction must be 'bull' or 'bear'")
    if isinstance(contracts, bool) or not isinstance(contracts, int) or contracts <= 0:
        raise ValueError("contracts must be a positive integer")
    lk = _check_finite("long_strike", long_strike)
    sk = _check_finite("short_strike", short_strike)
    if lk == sk:
        raise ValueError("long_strike and short_strike must differ")

    base = analyze_strategy(
        legs=[
            {"right": r, "strike": lk, "qty": contracts, "premium": long_premium},
            {"right": r, "strike": sk, "qty": -contracts, "premium": short_premium},
        ],
        multiplier=multiplier,
    )
    return {
        "strategy": f"{dir_clean}_{r}_spread",
        "right": r,
        "direction": dir_clean,
        "long_strike": lk,
        "short_strike": sk,
        "contracts": contracts,
        "net_debit": base["net_option_debit"],
        "net_credit": base["net_option_credit"],
        "max_gain": base["max_gain"],
        "max_loss": base["max_loss"],
        "breakevens": base["breakevens"],
        "disclaimer": DISCLAIMER,
    }


def iron_condor(
    long_put_strike: float,
    short_put_strike: float,
    short_call_strike: float,
    long_call_strike: float,
    net_credit: float,
    contracts: int = 1,
    multiplier: int = 100,
) -> Dict[str, object]:
    """Four-leg short iron condor payoff, breakevens, max gain, and max loss."""
    lp = _check_finite("long_put_strike", long_put_strike)
    sp = _check_finite("short_put_strike", short_put_strike)
    sc = _check_finite("short_call_strike", short_call_strike)
    lc = _check_finite("long_call_strike", long_call_strike)
    nc = _check_finite("net_credit", net_credit)
    if not (0.0 < lp < sp < sc < lc):
        raise ValueError(
            "strikes must satisfy 0 < long_put_strike < short_put_strike < short_call_strike < long_call_strike"
        )
    if nc <= 0.0:
        raise ValueError("net_credit must be > 0")
    if isinstance(contracts, bool) or not isinstance(contracts, int) or contracts <= 0:
        raise ValueError("contracts must be a positive integer")

    # Assign net credit onto short put leg so net option debit equals -nc * contracts * multiplier
    base = analyze_strategy(
        legs=[
            {"right": "put", "strike": lp, "qty": contracts, "premium": 0.0},
            {"right": "put", "strike": sp, "qty": -contracts, "premium": nc},
            {"right": "call", "strike": sc, "qty": -contracts, "premium": 0.0},
            {"right": "call", "strike": lc, "qty": contracts, "premium": 0.0},
        ],
        multiplier=multiplier,
    )
    return {
        "strategy": "iron_condor",
        "strikes": {
            "long_put": lp,
            "short_put": sp,
            "short_call": sc,
            "long_call": lc,
        },
        "net_credit_per_share": nc,
        "contracts": contracts,
        "max_gain": base["max_gain"],
        "max_loss": base["max_loss"],
        "breakevens": base["breakevens"],
        "disclaimer": DISCLAIMER,
    }
