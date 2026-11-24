# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Read the states written by the ``raw`` output, e.g. to run a temporal downscaler on a forecast.

The producer and the consumer are independent runs: the consumer waits for each ``{date}.npz``
file to appear, so it can run after the producer or at the same time, one state behind::

    # producer (forecaster)
    output:
      raw:
        dir: /data/run/m01
        compress: false
        variables: [2t, msl, ...]

    # consumer (downscaler)
    input:
      raw: /data/run/m01
    constant_forcings:
      dataset: ...
"""

import datetime
import logging
import os
import time
import zipfile
from typing import Any

import numpy as np

from anemoi.inference.context import Context
from anemoi.inference.metadata import Metadata
from anemoi.inference.types import Date
from anemoi.inference.types import State
from anemoi.inference.utils.templating import render_template

from ..decorators import main_argument
from ..input import Input
from . import input_registry

LOG = logging.getLogger(__name__)


@input_registry.register("raw")
@main_argument("dir")
class RawInput(Input):
    """Read states from the ``npz`` files of the ``raw`` output, waiting for files not yet written.

    Parameters
    ----------
    context : Context
        The runner.
    metadata : Metadata
        Metadata of the dataset this input feeds.
    dir : str
        The directory of the ``raw`` output.
    template : str, optional
        File name template, as in the ``raw`` output. Default ``"{date}.npz"``. ``basetime`` is
        this run's reference date and ``step`` the time since it.
    strftime : str, optional
        Date format used in file names, as in the ``raw`` output. Default ``"%Y%m%d%H%M%S"``.
    timeout : float, optional
        Seconds to wait for a file. Default 3600. ``None`` waits forever.
    poll_interval : float, optional
        Seconds between checks for a file. Default 1.
    rename : dict, optional
        ``{name_in_files: name_in_this_checkpoint}`` for variables named differently by the two models.
    grid_tolerance : float, optional
        Maximum difference in degrees between the files' grid and the checkpoint's. Default 1e-4.
    """

    trace_name = "raw"

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        dir: str,
        template: str = "{date}.npz",
        strftime: str = "%Y%m%d%H%M%S",
        timeout: float | None = 3600.0,
        poll_interval: float = 1.0,
        rename: dict[str, str] | None = None,
        grid_tolerance: float = 1e-4,
        **kwargs: Any,
    ) -> None:
        super().__init__(context, metadata, **kwargs)
        self.dir = str(dir)
        self.template = template
        self.strftime = strftime
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.grid_tolerance = grid_tolerance
        to_file = {ours: theirs for theirs, ours in (rename or {}).items()}
        self.file_names = {v: to_file.get(v, v) for v in self.variables}
        self._grid: tuple[np.ndarray, np.ndarray] | None = None

    def __repr__(self) -> str:
        return f"RawInput({self.dir})"

    def path(self, date: datetime.datetime) -> str:
        basetime = self.context.reference_date or date
        name = render_template(
            self.template,
            {"date": date.strftime(self.strftime), "step": date - basetime, "basetime": basetime.strftime(self.strftime)},
        )
        return os.path.join(self.dir, name if name.endswith(".npz") else name + ".npz")

    def _read(self, date: datetime.datetime) -> dict[str, np.ndarray]:
        """Wait for the file of ``date`` and return its arrays."""
        path = self.path(date)
        wanted = set(self.file_names.values())
        start = time.monotonic()
        logged = False
        while True:
            if os.path.exists(path):
                try:
                    with np.load(path) as npz:
                        return {k: npz[k] for k in npz.files if k in ("latitudes", "longitudes") or k.removeprefix("field_") in wanted}
                except (zipfile.BadZipFile, EOFError, ValueError) as e:
                    # Only a writer without the atomic rename leaves partial files: try again
                    LOG.debug("%s: %s not readable yet (%s)", self, path, e)
            if self.timeout is not None and time.monotonic() - start > self.timeout:
                raise TimeoutError(f"{self}: {path} did not appear within {self.timeout} s")
            if not logged:
                LOG.info("%s: waiting for %s", self, path)
                logged = True
            time.sleep(self.poll_interval)

    def _check_grid(self, latitudes: np.ndarray, longitudes: np.ndarray) -> None:
        expected_lat, expected_lon = self.metadata.latitudes, self.metadata.longitudes
        if expected_lat is None or expected_lon is None:
            LOG.warning("%s: the checkpoint has no grid, cannot check the files' grid", self)
            return
        if expected_lat.size != latitudes.size:
            raise ValueError(f"{self}: the files have {latitudes.size} grid points, the checkpoint {expected_lat.size}")
        dlat = np.abs(latitudes - expected_lat).max()
        dlon = np.abs((longitudes - expected_lon + 180) % 360 - 180).max()
        if max(dlat, dlon) > self.grid_tolerance:
            raise ValueError(
                f"{self}: the files' grid differs from the checkpoint's: max |dlat| {dlat:.2e}, |dlon| {dlon:.2e}"
            )

    def create_input_state(self, *, dates: list[Date], ref_date_index: int = -1, **kwargs: Any) -> State:
        """Return the states valid at ``dates`` as one input state, waiting for missing files.

        Parameters
        ----------
        dates : list[Date]
            The dates of the input state.
        ref_date_index : int
            Index in ``dates`` of the state's reference date.
        **kwargs : Any
            Ignored (runner-specific options such as ``select_reference_date``).
        """
        dates = [d if isinstance(d, datetime.datetime) else datetime.datetime.fromisoformat(str(d)) for d in dates]
        arrays = [self._read(d) for d in dates]

        if self._grid is None:
            self._grid = (arrays[0]["latitudes"], arrays[0]["longitudes"])
            self._check_grid(*self._grid)

        fields: dict[str, np.ndarray] = {}
        for variable, name in self.file_names.items():
            missing = [d for d, a in zip(dates, arrays) if f"field_{name}" not in a]
            if missing:
                raise ValueError(f"{self}: variable {name!r} is not in the files for {missing[0]}")
            fields[variable] = np.stack([a[f"field_{name}"] for a in arrays]).astype(np.float32, copy=False)

        typed = self.metadata.typed_variables
        return dict(
            date=dates[ref_date_index],
            latitudes=self._grid[0],
            longitudes=self._grid[1],
            fields=fields,
            _input=self,
            _variables={v: typed[v] for v in fields if v in typed},
        )

    def load_forcings_state(self, *, dates: list[Date], current_state: State) -> State:
        raise NotImplementedError(
            f"{self} only provides the states written by another run. Read the forcings from another input, "
            "e.g. `dynamic_forcings: {dataset: ...}` and `constant_forcings: {dataset: ...}`."
        )
