"""Small, explainable policy families; no simulation or security selection."""

from dataclasses import asdict, dataclass

import numpy as np

from frame.case import MONTHS_TO_RESERVE
from frame.floor import Array, risk_capital


@dataclass(frozen=True)
class Policy:
    """Three parameters, or a static fraction of surplus invested in growth.

    base_growth: initial upper target; time_derisk: decline over six years;
    risk_capacity_target: surplus/Floor ratio at which full risk appetite applies.
    All targets are fractions of RISK CAPITAL, never fractions of total wealth.
    A separate explicit funding rule determines the required current Floor.
    Full-current matching is the default; contribution-aware planning credits
    the future inflow without booking it as assets or secured cash flows.
    """

    name: str
    base_growth: float
    time_derisk: float = 0.0
    risk_capacity_target: float = 0.25
    kind: str = "frame"
    rebalance_months: int = 1  # Execution choice, separate from monthly market observations.
    transaction_cost_bps: float = 0.0  # Per dollar bought OR sold; not per round trip.
    funding_rule: str = "full_current_floor"  # Alternative credits the KNOWN inflow only for planning.
    floor_price_buffer_bps: float = 0.0  # Validation-only extra acquisition-price cost; not a matched asset.

    def __post_init__(self) -> None:
        values = [self.base_growth, self.time_derisk, self.risk_capacity_target]
        if self.kind not in ("frame", "static") or not np.isfinite(values).all():
            raise ValueError("invalid policy kind or nonfinite parameters")
        if self.funding_rule not in ("full_current_floor", "contribution_aware"):
            raise ValueError("unknown operating funding rule")
        if any(value < 0 or value > 1 for value in values):
            raise ValueError("policy parameters must be fractions in [0,1]")
        if self.risk_capacity_target <= 0:
            raise ValueError("risk-capacity target must be positive")
        if type(self.rebalance_months) is not int or self.rebalance_months not in (1, 3, 6, 12):
            raise ValueError("rebalance frequency must be monthly, quarterly, semiannual or annual")
        if not np.isfinite(self.transaction_cost_bps) or not 0 <= self.transaction_cost_bps <= 100:
            raise ValueError("transaction cost must be between 0 and 100 basis points")
        if not np.isfinite(self.floor_price_buffer_bps) or not 0 <= self.floor_price_buffer_bps <= 1000:
            raise ValueError("invalid Floor acquisition-price buffer")

    def parameters(self) -> dict:
        """Readable, rounded parameters for output and Model 2 review."""
        return asdict(self)


def desired_growth(
    policy: Policy,
    wealth: Array,
    pv: Array,
    coverage: Array,
    month: int,
    *,
    required_floor: Array | None = None,
) -> Array:
    """x = fraction of current surplus; time and weak risk capacity reduce x.

    Secured coverage c is distinct from economic capacity W/FloorCost. The
    default reserves the entire current matching cost before calculating x.
    An explicit contribution-aware planning reserve can be supplied separately;
    it can never include capital already locked in Treasury cash flows.
    Static targets are also surplus fractions, enabling a fair common boundary.
    """
    wealth, pv, coverage = np.broadcast_arrays(wealth, pv, coverage)
    if not 0 <= month <= MONTHS_TO_RESERVE:
        raise ValueError("decision month outside accumulation horizon")
    if not all(np.isfinite(x).all() for x in (wealth, pv, coverage)) or np.any(pv <= 0) or np.any(wealth < 0):
        raise ValueError("invalid policy state")
    if np.any((coverage < 0) | (coverage > 1)):
        raise ValueError("invalid locked coverage")
    if policy.kind == "static":
        return np.full(wealth.shape, policy.base_growth)
    progress = month / MONTHS_TO_RESERVE
    raw = policy.base_growth - policy.time_derisk * progress
    required = pv if required_floor is None else required_floor
    capacity = np.minimum(risk_capital(wealth, required) / (policy.risk_capacity_target * pv), 1)
    return np.clip(raw, 0, policy.base_growth) * capacity
