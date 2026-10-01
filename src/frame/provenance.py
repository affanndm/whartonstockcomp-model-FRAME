"""Minimal metadata for future point-in-time financial observations.

No market-data loader exists yet. This schema records when a datum describes
an economic period, when it became public, and when it was retrieved; those
times must not be conflated in a historical research decision.
"""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DataProvenance(BaseModel):
    """Keep source, observation period, and public availability distinct."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_name: str = Field(min_length=1)
    source_identifier: str = Field(min_length=1)  # URL or provider API key, not a credential.
    retrieved_at: datetime
    effective_date: date  # The period a value describes; it may precede publication.
    published_at: datetime | None = None
    available_at: datetime | None = None  # Backtests must respect this timestamp.
    security_identifier: str = Field(min_length=1)
    transformation_version: str = Field(min_length=1)
    transformation_notes: str

    @model_validator(mode="after")
    def validate_timestamps(self) -> "DataProvenance":
        # Naive timestamps have no reliable ordering across source time zones.
        # Actual backtests must also enforce available_at <= decision_at.
        timestamps = (self.retrieved_at, self.published_at, self.available_at)
        if any(value is not None and value.tzinfo is None for value in timestamps):
            raise ValueError("data timestamps must include a timezone")
        return self
