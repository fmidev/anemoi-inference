# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from pathlib import Path
from typing import Literal

from anemoi.utils.dates import frequency_to_timedelta
from pydantic import Field
from pydantic import model_validator

from .run import RunConfiguration


class EncodeConfiguration(RunConfiguration):
    """Export independently encoded snapshots on a regular time axis."""

    start: datetime
    end: datetime
    frequency: str = "3h"
    store: Path
    resume: bool = False
    grid_chunk_size: int = Field(default=8192, gt=0)
    statistics_start: datetime | None = None
    statistics_end: datetime | None = None
    output: Literal["none"] = "none"
    runner: Literal["auto"] = "auto"

    @model_validator(mode="after")
    def validate_export(self) -> EncodeConfiguration:
        """Validate the export interval and reject forecast-only processing."""
        interval = frequency_to_timedelta(self.frequency)
        if interval.total_seconds() <= 0 or self.end < self.start:
            raise ValueError("Export requires a positive frequency and end >= start.")
        if interval % timedelta(seconds=1):
            raise ValueError("Export frequency must be a whole number of seconds.")
        if (self.end - self.start) % interval:
            raise ValueError("end must lie on the export time axis.")
        if any(d.tzinfo is not None for d in (self.start, self.end)):
            raise ValueError("Use timezone-naive UTC dates.")
        first = self.statistics_start or self.start
        last = self.statistics_end or self.end
        if first.tzinfo is not None or last.tzinfo is not None:
            raise ValueError("Use timezone-naive UTC statistics dates.")
        if not self.start <= first <= last <= self.end:
            raise ValueError("Statistics dates must lie within the export interval.")
        if self.mid_processors or self.post_processors:
            raise ValueError("Latent export does not apply mid-processors or post-processors.")
        return self
