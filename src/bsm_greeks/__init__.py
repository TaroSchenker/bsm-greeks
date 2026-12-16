"""bsm-greeks: zero-dependency textbook Black-Scholes-Merton, CRR American binomial,
implied volatility, and options strategy payoff calculator.

Simulated mathematical output for education only — not investment, financial, or trading advice.
"""

from .pricing import (
    DISCLAIMER,
    MAX_CRR_STEPS,
    MAX_IV_ITERATIONS,
    analyze_strategy,
    bsm_greeks,
    bsm_price,
    covered_call,
    crr_american_price,
    implied_volatility,
    intrinsic_value,
    iron_condor,
    norm_cdf,
    norm_pdf,
    vertical_spread,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "DISCLAIMER",
    "MAX_CRR_STEPS",
    "MAX_IV_ITERATIONS",
    "norm_cdf",
    "norm_pdf",
    "intrinsic_value",
    "bsm_price",
    "bsm_greeks",
    "implied_volatility",
    "crr_american_price",
    "covered_call",
    "vertical_spread",
    "iron_condor",
    "analyze_strategy",
]
