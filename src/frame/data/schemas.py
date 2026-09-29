"""Minimal point-in-time provenance fields for future source observations."""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DataProvenance(BaseModel):
    """Metadata required before a market observation can support research."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_name: str = Field(min_length=1)
    source_identifier: str = Field(min_length=1)
    retrieved_at: datetime
    effective_date: date
    published_at: datetime | None = None
    available_at: datetime | None = None
    security_identifier: str = Field(min_length=1)
    transformation_version: str = Field(min_length=1)
    transformation_notes: str

    @model_validator(mode="after")
    def validate_timestamps(self) -> "DataProvenance":
        timestamps = (self.retrieved_at, self.published_at, self.available_at)
        if any(value is not None and value.tzinfo is None for value in timestamps):
            raise ValueError("data timestamps must include a timezone")
        return self
