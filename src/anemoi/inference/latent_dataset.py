# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

LOG = logging.getLogger(__name__)


class LatentDatasetWriter:
    """Write a resumable local Anemoi dataset with one latent vector per mesh node.

    Each store has a single writer. Independent date partitions use separate stores.
    """

    def __init__(
        self,
        path: Path,
        dates: np.ndarray,
        coordinates: np.ndarray,
        channels: int,
        *,
        identity: dict[str, Any],
        frequency: str,
        resume: bool = False,
        grid_chunk_size: int = 8192,
        statistics_start: datetime | None = None,
        statistics_end: datetime | None = None,
    ) -> None:
        import zarr

        self.dates = dates.astype("datetime64[s]")
        self.statistics_mask = (self.dates >= np.datetime64(statistics_start or self.dates[0], "s")) & (
            self.dates <= np.datetime64(statistics_end or self.dates[-1], "s")
        )
        if not self.statistics_mask.any():
            raise ValueError("Statistics interval contains no export dates.")
        contract = {
            **identity,
            "frequency": frequency,
            "statistics_start": str(self.dates[self.statistics_mask][0]),
            "statistics_end": str(self.dates[self.statistics_mask][-1]),
        }
        if path.exists() and not resume:
            raise FileExistsError(f"{path} exists; use resume: true to continue a matching export.")
        exists = path.exists()
        kwargs = {"zarr_format": 2} if int(zarr.__version__.split(".")[0]) >= 3 else {}
        self.group = zarr.open_group(str(path), mode="a" if exists else "w", **kwargs)
        shape = (len(dates), channels, 1, len(coordinates))
        variables = [f"latent_{i:04d}" for i in range(channels)]
        if exists:
            if (
                self.group.attrs.get("latent_encoding") != contract
                or self.group["data"].shape != shape
                or self.group.attrs.get("variables") != variables
                or not np.array_equal(self.group["dates"][:], self.dates)
                or not np.array_equal(self.group["latitudes"][:], coordinates[:, 0])
                or not np.array_equal(self.group["longitudes"][:], coordinates[:, 1])
            ):
                raise ValueError("Existing archive does not match the checkpoint, inputs, grid or export dates.")
            return
        self.group.attrs.update(
            {
                "variables": variables,
                "frequency": frequency,
                "resolution": "latent",
                "start_date": str(self.dates[0]),
                "end_date": str(self.dates[-1]),
                "shape": list(shape),
                "dtype": "float32",
                "missing_dates": [str(d) for d in self.dates],
                "constant_fields": [],
                "allow_nans": [],
                "latent_encoding": contract,
                "latent_export_complete": False,
                "statistics_start_date": contract["statistics_start"],
                "statistics_end_date": contract["statistics_end"],
                "variables_metadata": {v: {"parameter": {"variable": v, "units": "1"}} for v in variables},
            }
        )
        self._create("data", shape=shape, dtype="f4", chunks=(1, channels, 1, min(grid_chunk_size, shape[-1])))
        for name, values in [
            ("dates", self.dates),
            ("latitudes", coordinates[:, 0]),
            ("longitudes", coordinates[:, 1]),
        ]:
            array = self._create(name, shape=values.shape, dtype=values.dtype, chunks=values.shape)
            array[:] = values
        self._create("_completed", shape=(len(dates),), dtype="bool", chunks=(min(1024, len(dates)),))
        self._create("_moments", shape=(len(dates), 4, channels), dtype="f8", chunks=(1, 4, channels))
        for name in ("mean", "stdev", "minimum", "maximum"):
            self._create(name, shape=(channels,), dtype="f8", chunks=(channels,))

    def _create(self, name: str, **kwargs: Any) -> Any:
        import zarr

        if int(zarr.__version__.split(".")[0]) >= 3:
            return self.group.create_array(name, fill_value=0, **kwargs)
        return self.group.create_dataset(name, fill_value=0, **kwargs)

    def completed(self, index: int) -> bool:
        """Return whether the entire snapshot has been committed."""
        return bool(self.group["_completed"][index])

    def write(self, index: int, values: np.ndarray) -> None:
        """Commit a finite float32 snapshot, then mark its date complete."""
        values = np.asarray(values, dtype=np.float32)
        expected = (self.group["data"].shape[1], self.group["data"].shape[-1])
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"Expected finite latent values with shape {expected}, got {values.shape}")
        if self.completed(index):
            raise ValueError(f"Snapshot {index} has already been committed.")
        self.group["data"][index, :, 0, :] = values
        precise = values.astype(np.float64)
        self.group["_moments"][index] = np.stack(
            [precise.sum(axis=1), (precise * precise).sum(axis=1), precise.min(axis=1), precise.max(axis=1)]
        )
        self.group["_completed"][index] = True

    def finalize(self) -> None:
        """Publish statistics and identify dates without a committed snapshot."""
        completed = self.group["_completed"][:]
        missing = self.dates[~completed]
        self.group.attrs["missing_dates"] = [str(d) for d in missing]
        if len(missing):
            raise ValueError(f"Export is incomplete: {len(missing)} snapshots missing; resume to finish.")
        total = np.zeros(self.group["data"].shape[1], dtype=np.float64)
        squares = np.zeros_like(total)
        minimum = np.full_like(total, np.inf)
        maximum = np.full_like(total, -np.inf)
        for index in np.flatnonzero(self.statistics_mask):
            sums, sums2, low, high = self.group["_moments"][int(index)]
            total += sums
            squares += sums2
            minimum = np.minimum(minimum, low)
            maximum = np.maximum(maximum, high)
        count = int(self.statistics_mask.sum()) * self.group["data"].shape[-1]
        mean = total / count
        stdev = np.sqrt(np.maximum(squares / count - mean * mean, 0))
        for name, values in [("mean", mean), ("stdev", stdev), ("minimum", minimum), ("maximum", maximum)]:
            self.group[name][:] = values
        variables = self.group.attrs["variables"]
        self.group.attrs["constant_fields"] = [variables[i] for i in np.flatnonzero(minimum == maximum)]
        self.group.attrs["latent_export_complete"] = True
        LOG.info("Completed latent dataset: %s", self.group.store)
