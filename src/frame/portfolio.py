"""The one active portfolio primitive: validated, immutable candidate weights.

Construction, limits, and risk feedback remain future work; they do not need
empty packages or contracts before their data and decisions are defined.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType

WEIGHT_TOLERANCE = Decimal("0.000001")


@dataclass(frozen=True)
class PortfolioWeights:
    """Copy weights so a caller cannot mutate a portfolio after validation."""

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
        # frozen=True protects the attribute, but a plain nested dict would
        # still be mutable. Copying also detaches us from the caller's dict.
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
