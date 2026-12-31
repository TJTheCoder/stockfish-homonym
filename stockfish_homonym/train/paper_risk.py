"""Hard one-times gross exposure checks for paper entry orders.

The account's reported buying power is intentionally ignored: a paper account
may report 2x buying power even when the configured policy is unlevered.
"""
from __future__ import annotations

import math

from stockfish_homonym.risk_limits import (
    DEFAULT_DAILY_GROSS_ENTRY_CAP_USD,
    MAX_GROSS_LEVERAGE,
)


def one_x_gross_limit(*, equity_usd: float,
                      daily_cap_usd: float = DEFAULT_DAILY_GROSS_ENTRY_CAP_USD) -> float:
    """Return the strict gross-notional ceiling, capped at 1x current equity."""
    if not math.isfinite(equity_usd) or equity_usd <= 0.0:
        raise ValueError("account equity must be finite and positive")
    if not math.isfinite(daily_cap_usd) or daily_cap_usd <= 0.0:
        raise ValueError("daily gross entry cap must be finite and positive")
    return min(float(equity_usd) * MAX_GROSS_LEVERAGE, float(daily_cap_usd))


def remaining_entry_budget(*, equity_usd: float,
                           existing_position_gross_usd: float = 0.0,
                           open_entry_order_gross_usd: float = 0.0,
                           daily_cap_usd: float = DEFAULT_DAILY_GROSS_ENTRY_CAP_USD
                           ) -> float:
    """Return entry notional available after positions and working entries.

    Gross exposure counts long and short absolute notionals together. Callers
    must include all current positions and all live entry orders, regardless
    of the buying-power amount returned by the broker.
    """
    values = (existing_position_gross_usd, open_entry_order_gross_usd)
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("existing positions and open entry orders must be finite and nonnegative")
    limit = one_x_gross_limit(equity_usd=equity_usd, daily_cap_usd=daily_cap_usd)
    committed = math.fsum(values)
    if committed > limit:
        raise ValueError("existing positions and open entry orders already exceed the 1x gross cap")
    return max(0.0, limit - committed)


def require_entry_plan_within_one_x(*, equity_usd: float,
                                    proposed_entry_gross_usd: float,
                                    existing_position_gross_usd: float = 0.0,
                                    open_entry_order_gross_usd: float = 0.0,
                                    daily_cap_usd: float = DEFAULT_DAILY_GROSS_ENTRY_CAP_USD
                                    ) -> dict[str, float]:
    """Reject a paper entry plan that could exceed 1x gross exposure.

    Order gross should be computed from whole-share quantities multiplied by
    each order's worst-case limit price. Market entry orders have no bounded
    worst-case price and should not be passed through this gate.
    """
    if not math.isfinite(proposed_entry_gross_usd) or proposed_entry_gross_usd < 0.0:
        raise ValueError("proposed entry gross must be finite and nonnegative")
    remaining = remaining_entry_budget(
        equity_usd=equity_usd,
        existing_position_gross_usd=existing_position_gross_usd,
        open_entry_order_gross_usd=open_entry_order_gross_usd,
        daily_cap_usd=daily_cap_usd,
    )
    if proposed_entry_gross_usd > remaining:
        raise ValueError("proposed entry plan exceeds the 1x gross exposure cap")
    return {
        "equity_usd": float(equity_usd),
        "gross_limit_usd": one_x_gross_limit(
            equity_usd=equity_usd, daily_cap_usd=daily_cap_usd,
        ),
        "existing_position_gross_usd": float(existing_position_gross_usd),
        "open_entry_order_gross_usd": float(open_entry_order_gross_usd),
        "proposed_entry_gross_usd": float(proposed_entry_gross_usd),
        "gross_after_proposed_usd": math.fsum((
            existing_position_gross_usd,
            open_entry_order_gross_usd,
            proposed_entry_gross_usd,
        )),
        "maximum_gross_leverage": MAX_GROSS_LEVERAGE,
    }
