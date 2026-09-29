"""Validated immutable candidate weights; no allocation is recommended here."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType

WEIGHT_TOLERANCE = Decimal("0.000001")


@dataclass(frozen=True)
class PortfolioWeights:
    """Copy and validate weights so callers cannot mutate a checked portfolio."""

    weights: Mapping[str, Decimal]

    def __post_init__(self) -> None:
        if not self.weights:
            raise ValueError("portfolio weights cannot be empty")
        if any(not key or not isinstance(key, str) for key in self.weights):
            raise ValueError("asset identifiers must be nonempty strings")
        if any(
            not isinstance(value, Decimal) or not value.is_finite() or value < 0
            for value in self.weights.values()
        ):
            raise ValueError("portfolio weights must be finite nonnegative Decimals")
        if abs(sum(self.weights.values(), Decimal(0)) - Decimal(1)) > WEIGHT_TOLERANCE:
            raise ValueError("portfolio weights must sum to one")
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
